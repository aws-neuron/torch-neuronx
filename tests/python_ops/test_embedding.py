import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as f

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    assert_raises,
    track_neuron_ops,
)
from torch_neuronx.utils import use_mlir_aten_ops

embedding_dense_backward = torch.ops.aten.embedding_dense_backward

# MLIR path uses aten:: prefix for op names
if use_mlir_aten_ops():
    _EMBEDDING_BACKWARD_OP = "aten::embedding_dense_backward"
else:
    _EMBEDDING_BACKWARD_OP = "embedding_dense_backward"

_NKI_THRESHOLD_ENV = "TORCH_NEURONX_EMBEDDING_BWD_NKI_THRESHOLD"
_NKI_THRESHOLD_DEFAULT = 2**28  # matches the decomposition default


def _assert_dispatched(num_weights, embed_dim, indices_dtype):
    """Assert the decomposition took the path implied by the E*D dispatch threshold:
    E*D > threshold -> NKI kernel (emits neuron::nki_call); otherwise index_add (does not).

    Skipped for int64 indices: Neuron emulates int64 indexing with its own NKI kernel, so
    neuron::nki_call is present regardless of which embedding path ran -- the signal is
    unreliable in both directions. Only asserted for int32 indices."""
    if indices_dtype == torch.int64:
        return
    threshold = int(os.environ.get(_NKI_THRESHOLD_ENV, _NKI_THRESHOLD_DEFAULT))
    expect_nki = num_weights * embed_dim > threshold
    executed = torch_neuronx.get_executed_ops()
    took_nki = any("nki_call" in op or "nki_kernel_global" in op for op in executed)
    if expect_nki:
        assert took_nki, (
            f"E*D={num_weights * embed_dim} > {threshold}: expected NKI path but "
            f"nki_call absent; executed: {executed}"
        )
    else:
        assert not took_nki, (
            f"E*D={num_weights * embed_dim} <= {threshold}: expected index_add path but "
            f"nki_call present; executed: {executed}"
        )


class TestEmbeddingDenseBackward:
    @pytest.mark.parametrize("padding_idx", [None, 3])
    @pytest.mark.parametrize("scale_grad_by_freq", [False, True])
    def test_embedding_dense_backward(self, padding_idx, scale_grad_by_freq):
        """Test embedding backward using padding and scale_grad_by_freq (small E*D ->
        index_add path)."""
        embedding_dim = 4
        num_embeddings = 10

        indices = torch.tensor([[0, 3, 5, 8], [9, 0, 2, 3]])

        embedding_matrix = torch.rand(num_embeddings, embedding_dim)
        embedding_matrix.requires_grad = True

        out = f.embedding(
            indices,
            embedding_matrix,
            padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq,
        )
        loss = out.sum()
        loss.backward()

        indices_neuron = indices.to("neuron")
        embedding_matrix_neuron = embedding_matrix.detach().clone().to("neuron")
        embedding_matrix_neuron.requires_grad = True
        out_neuron = f.embedding(
            indices_neuron,
            embedding_matrix_neuron,
            padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq,
        )
        loss_neuron = out_neuron.sum()
        torch_neuronx.clear_op_tracking()
        with track_neuron_ops():
            loss_neuron.backward()

        torch.testing.assert_close(embedding_matrix_neuron.grad.cpu(), embedding_matrix.grad)
        executed_ops = torch_neuronx.get_executed_ops()
        assert _EMBEDDING_BACKWARD_OP in executed_ops
        _assert_dispatched(num_embeddings, embedding_dim, indices.dtype)

    # threshold=0 forces the NKI path. A distinct num_weights per path keeps the cached
    # kernels apart.
    @pytest.mark.parametrize(
        "threshold,num_weights", [(None, 10), (0, 12)], ids=["index_add", "nki"]
    )
    def test_embedding_dense_backward_nan_at_padding(self, monkeypatch, threshold, num_weights):
        """A NaN gradient at a padding position must not reach the padding row. Aten skips
        these positions, so the padding row stays 0."""
        if threshold is not None:
            monkeypatch.setenv(_NKI_THRESHOLD_ENV, str(threshold))
        padding_idx = 1
        indices = torch.tensor([[0, 1, 2], [1, 3, 1]], dtype=torch.int32)
        grad_output = torch.ones(2, 3, 4)
        grad_output[indices == padding_idx] = float("nan")

        cpu_result = embedding_dense_backward(grad_output, indices, num_weights, padding_idx, False)
        torch_neuronx.clear_op_tracking()
        with track_neuron_ops():
            neuron_result = embedding_dense_backward(
                grad_output.to("neuron"), indices.to("neuron"), num_weights, padding_idx, False
            )
            assert_op_runs_on_neuron("embedding_dense_backward")

        torch.testing.assert_close(neuron_result.cpu(), cpu_result)

    def test_embedding_dense_backward_with_single_elements(self):
        """Test embedding backward using single elements (small E*D -> index_add path)."""
        embedding_dim = 1
        num_embeddings = 1

        indices = torch.tensor([[0]])

        embedding_matrix = torch.rand(num_embeddings, embedding_dim)
        embedding_matrix.requires_grad = True

        out = f.embedding(indices, embedding_matrix)
        loss = out.sum()
        loss.backward()

        indices_neuron = indices.to("neuron")
        embedding_matrix_neuron = embedding_matrix.detach().clone().to("neuron")
        embedding_matrix_neuron.requires_grad = True
        out_neuron = f.embedding(indices_neuron, embedding_matrix_neuron)
        loss_neuron = out_neuron.sum()
        torch_neuronx.clear_op_tracking()
        with track_neuron_ops():
            loss_neuron.backward()

        torch.testing.assert_close(embedding_matrix_neuron.grad.cpu(), embedding_matrix.grad)
        executed_ops = torch_neuronx.get_executed_ops()
        assert _EMBEDDING_BACKWARD_OP in executed_ops
        _assert_dispatched(num_embeddings, embedding_dim, indices.dtype)

    @pytest.mark.parametrize(
        "indices_dtype",
        [
            torch.int32,
            torch.int64,
            pytest.param(
                torch.float32,
                marks=pytest.mark.xfail(
                    condition=not use_mlir_aten_ops(),
                    reason="XLA Implementation does not handle indices_dtype data type of float32.",
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "weight_dtype",
        [
            torch.bfloat16,
            torch.float16,
            torch.float32,
            pytest.param(
                torch.float64,
                marks=pytest.mark.xfail(
                    condition=not use_mlir_aten_ops(),
                    reason="Float64 is cast to float32 due to hardware limitations",
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "scale_grad_by_freq",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.xfail(
                    condition=not use_mlir_aten_ops(),
                    reason="Incorrect compilation for different weight_dtype values.",
                ),
            ),
        ],
    )
    def test_embedding_dense_backward_with_different_dtypes(
        self, indices_dtype, weight_dtype, scale_grad_by_freq
    ):
        """Test embedding backward using different dtypes (small E*D -> index_add path)."""
        embedding_dim = 4
        num_embeddings = 10

        indices = torch.tensor([[0, 3, 5, 8], [9, 0, 2, 3]], dtype=indices_dtype)

        indices_neuron = indices.to("neuron")

        # Clear any previous tracking
        torch_neuronx.clear_op_tracking()

        if indices_dtype == torch.float32:
            # We expect a RuntimeError because float indices are not valid.
            self._test_embedding_dense_backward_float_indices_error(
                embedding_dim, weight_dtype, indices_neuron, num_embeddings
            )
        elif indices_dtype in [torch.int64, torch.int32]:
            # For integer indices, we expect execution on Neuron for both float32 and float64
            with track_neuron_ops():
                grad_weight = embedding_dense_backward(
                    torch.ones((2, 4, embedding_dim), dtype=weight_dtype).to("neuron"),
                    indices_neuron,
                    num_embeddings,
                    -1,
                    scale_grad_by_freq,
                )
                # Verify operation ran on Neuron (not CPU fallback)
                assert_op_runs_on_neuron("embedding_dense_backward")

            assert grad_weight.device.type == "neuron"
            assert grad_weight.dtype == weight_dtype
            _assert_dispatched(num_embeddings, embedding_dim, indices_dtype)
        else:
            raise ValueError(f"Unsupported indices_dtype test: {indices_dtype}")

    def test_embedding_dense_backward_with_one_tensor_not_on_device(self):
        """Test embedding backward with one tensor not on device
        - CPU fallback when one tensor is not on device"""

        embedding_dim = 4
        num_embeddings = 10

        indices = torch.tensor([[0, 3, 5, 8], [9, 0, 2, 3]], dtype=torch.int32)
        indices_neuron = indices.to("neuron")

        with pytest.raises(RuntimeError, match="is on cpu device, expected neuron"):
            embedding_dense_backward(
                torch.ones(2, 4, embedding_dim),
                indices_neuron,
                num_embeddings,  # Fix: swap the order of num_embeddings and padding_idx
                -1,  # Fix: this is padding_idx
                False,
            )

    @assert_raises(
        RuntimeError,
        match="Expected tensor for argument #2 'indices' to have one of the "
        "following scalar types: Long, Int; but got torch.FloatTensor instead",
    )
    def _test_embedding_dense_backward_float_indices_error(
        self, embedding_dim, weight_dtype, indices_neuron, num_embeddings
    ):
        """Helper method to test embedding dense backward float indices error"""
        _ = embedding_dense_backward(
            torch.ones(2, 4, embedding_dim, dtype=weight_dtype).to("neuron"),
            indices_neuron,
            num_embeddings,
            -1,
            False,
        )

    @pytest.mark.needs_process_isolation(
        reason="Pre-allocates ~17GB to force the NKI path, which aborts the xdist worker "
        "when tests share a process."
    )
    @pytest.mark.parametrize("padding_idx", [None, 3])
    @pytest.mark.parametrize("scale_grad_by_freq", [False, True])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("values", ["ones", "randn"])
    def test_embedding_dense_backward_large_vocab(
        self, values, dtype, scale_grad_by_freq, padding_idx
    ):
        """Test embedding backward with large vocab size (Qwen3 case). Large E*D routes to
        the NKI path; parametrized over padding_idx and scale_grad_by_freq so those
        variations are exercised on the NKI kernel too."""
        num_weights = 151936
        embed_dim = 4096
        seq_len = 4096
        # aten::embedding_dense_backward takes an int padding_idx; -1 means "no padding".
        padding_idx_arg = -1 if padding_idx is None else padding_idx

        # Pre-allocate ~17GB
        memory_pressure = torch.empty(
            17 * 1024 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="neuron"
        )
        try:
            torch.manual_seed(42)
            if values == "ones":
                grad_output_cpu = torch.ones(1, seq_len, embed_dim, dtype=dtype)
            else:
                grad_output_cpu = torch.randn(1, seq_len, embed_dim, dtype=dtype)
            indices_cpu = torch.randint(0, num_weights, (1, seq_len), dtype=torch.int64)

            cpu_result = embedding_dense_backward(
                grad_output_cpu, indices_cpu, num_weights, padding_idx_arg, scale_grad_by_freq
            )

            grad_output = grad_output_cpu.to("neuron")
            indices = indices_cpu.to("neuron")

            torch_neuronx.clear_op_tracking()
            with track_neuron_ops():
                # scratchpad usage should be negligible, should not OOM
                grad_weight = embedding_dense_backward(
                    grad_output,
                    indices,
                    num_weights,
                    padding_idx_arg,
                    scale_grad_by_freq,
                )

                assert grad_weight.shape == (num_weights, embed_dim)
                assert grad_weight.dtype == dtype
                assert_op_runs_on_neuron("embedding_dense_backward")

            _assert_dispatched(num_weights, embed_dim, indices_cpu.dtype)
            # Loosened tolerance for randn: same mismatch the baseline matmul shows,
            # from bf16 precision over a large [E, D] output.
            torch.testing.assert_close(grad_weight.cpu(), cpu_result, rtol=1.6e-2, atol=2e-2)
        finally:
            # Free the 17GB pressure on failure so it does not leak and OOM the next test.
            del memory_pressure
            torch_neuronx.empty_cache()

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.bfloat16,
            pytest.param(
                torch.float32,
                marks=pytest.mark.xfail(
                    reason=(
                        "P482391671: compiler lowering omits shard-1 write dependencies "
                        "for this LNC2 shape"
                    )
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("values", ["ones", "randn"])
    def test_embedding_dense_backward_llama(self, values, dtype):
        """Test embedding backward at Llama-3.3-70B vocab/hidden (E=128256, D=8192)."""
        num_weights = 128256
        embed_dim = 8192
        seq_len = 8192

        torch.manual_seed(42)
        if values == "ones":
            grad_output_cpu = torch.ones(1, seq_len, embed_dim, dtype=dtype)
        else:
            grad_output_cpu = torch.randn(1, seq_len, embed_dim, dtype=dtype)
        indices_cpu = torch.randint(0, num_weights, (1, seq_len), dtype=torch.int64)

        cpu_result = embedding_dense_backward(grad_output_cpu, indices_cpu, num_weights, -1, False)

        grad_output = grad_output_cpu.to("neuron")
        indices = indices_cpu.to("neuron")

        torch_neuronx.clear_op_tracking()
        with track_neuron_ops():
            # scratchpad usage should be negligible, should not OOM
            grad_weight = embedding_dense_backward(
                grad_output,
                indices,
                num_weights,
                -1,
                False,
            )

            assert grad_weight.shape == (num_weights, embed_dim)
            assert grad_weight.dtype == dtype
            assert_op_runs_on_neuron("embedding_dense_backward")

        _assert_dispatched(num_weights, embed_dim, indices_cpu.dtype)
        # Loosened tolerance for randn: same mismatch the baseline matmul shows,
        # from bf16 precision over a large [E, D] output.
        torch.testing.assert_close(grad_weight.cpu(), cpu_result, rtol=1.6e-2, atol=2e-2)

    def test_embedding_dense_backward_heavy_collisions(self):
        """Stress the NKI dedup + cross-tile carry: each index repeated across several
        128-row tiles, unaligned to tile boundaries (200 = 128 + 72). reps <= 256 so
        the all-ones counts stay bf16-exact (default tolerance)."""
        num_weights = 65536  # E*D = 536M > 2**28 -> NKI path
        embed_dim = 8192

        torch.manual_seed(42)
        reps = 200
        base = torch.arange(7, dtype=torch.int64).repeat_interleave(reps)
        seq_len = base.shape[0]
        indices_cpu = base[torch.randperm(seq_len)].reshape(1, seq_len)
        grad_output_cpu = torch.ones(1, seq_len, embed_dim, dtype=torch.bfloat16)

        cpu_result = embedding_dense_backward(grad_output_cpu, indices_cpu, num_weights, -1, False)

        grad_output = grad_output_cpu.to("neuron")
        indices = indices_cpu.to("neuron")
        torch_neuronx.clear_op_tracking()
        with track_neuron_ops():
            grad_weight = embedding_dense_backward(grad_output, indices, num_weights, -1, False)
            assert grad_weight.shape == (num_weights, embed_dim)
            assert_op_runs_on_neuron("embedding_dense_backward")

        _assert_dispatched(num_weights, embed_dim, indices_cpu.dtype)
        torch.testing.assert_close(grad_weight.cpu(), cpu_result)


class TestEmbedding:
    @pytest.mark.parametrize("vocab_size,embed_dim", [(5, 3), (10, 8), (100, 64)])
    def test_nn_embedding_basic_sizes(self, vocab_size, embed_dim):
        """Test embedding with different vocabulary and embedding sizes"""
        indices = torch.tensor([0, 1, 2])

        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(vocab_size, embed_dim)
            cpu_embedding.weight.data = torch.randn(vocab_size, embed_dim)
            cpu_result = cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(vocab_size, embed_dim).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size([3, embed_dim])
            assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
            assert cpu_result.numel() == neuron_result.numel()
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
    def test_nn_embedding_dtypes(self, dtype):
        """Test embedding with different dtypes"""
        indices = torch.tensor([0, 1])

        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(3, 4, dtype=dtype)
            cpu_embedding.weight.data = torch.randn(3, 4, dtype=dtype)
            cpu_result = cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(3, 4, dtype=dtype).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size([2, 4])
            assert cpu_result.dtype == neuron_result.dtype == dtype
            assert cpu_result.numel() == neuron_result.numel()
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize("index_dtype", [torch.long, torch.int32, torch.int64])
    def test_nn_embedding_index_dtypes(self, index_dtype):
        """Test embedding with different index dtypes"""
        indices = torch.tensor([0, 1, 2], dtype=index_dtype)

        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(3, 2)
            cpu_embedding.weight.data = torch.randn(3, 2)
            cpu_result = cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(3, 2).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size([3, 2])
            assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
            assert cpu_result.numel() == neuron_result.numel()
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_nn_embedding_rejects_float_indices(self, dtype):
        """Test that embedding raises RuntimeError for non-integer indices."""
        embedding = nn.Embedding(10, 3).to("neuron")
        float_indices = torch.tensor([1.5, 2.5], dtype=dtype).to("neuron")
        with pytest.raises(
            RuntimeError, match="Expected tensor for argument.*indices.*scalar type.*Long.*Int"
        ):
            embedding(float_indices)

    @pytest.mark.parametrize(
        "input_shape,expected_shape",
        [
            ((2,), (2, 3)),  # 1D indices
            ((2, 2), (2, 2, 3)),  # 2D indices
            ((1, 3), (1, 3, 3)),  # Different 2D shape
            ((2, 1, 2), (2, 1, 2, 3)),  # 3D indices
        ],
    )
    def test_nn_embedding_input_shapes(self, input_shape, expected_shape):
        """Test embedding with different input shapes"""
        indices = torch.randint(0, 4, input_shape)

        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(4, 3)
            cpu_embedding.weight.data = torch.randn(4, 3)
            cpu_result = cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(4, 3).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size(expected_shape)
            assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
            assert cpu_result.numel() == neuron_result.numel()
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize(
        "indices_data,expected_shape",
        [
            ([1], (1, 2)),  # Single index
            ([0], (1, 2)),  # First index (boundary)
            ([2], (1, 2)),  # Last index (boundary)
            ([1, 1], (2, 2)),  # Repeated indices
            ([0, 2, 1], (3, 2)),  # Mixed order
        ],
    )
    def test_nn_embedding_edge_cases(self, indices_data, expected_shape):
        """Test embedding edge cases"""
        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(3, 2)
            cpu_embedding.weight.data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

            # Neuron version
            neuron_embedding = nn.Embedding(3, 2).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")

            # Create indices tensor
            indices = torch.tensor(indices_data, dtype=torch.long)
            cpu_result = cpu_embedding(indices)
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size(expected_shape)
            assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
            assert cpu_result.numel() == neuron_result.numel()

            assert_op_runs_on_neuron("aten::embedding")

    def test_nn_embedding_empty_tensor(self):
        """Test embedding empty tensor indices"""
        # CPU version
        cpu_embedding = nn.Embedding(3, 2)
        cpu_embedding.weight.data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        # Neuron version
        neuron_embedding = nn.Embedding(3, 2).to("neuron")
        neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")

        # Create indices tensor
        indices = torch.tensor([], dtype=torch.long)
        cpu_result = cpu_embedding(indices)
        neuron_result = neuron_embedding(indices.to("neuron"))

        torch.testing.assert_close(cpu_result, neuron_result.cpu())
        assert cpu_result.shape == neuron_result.shape == torch.Size([0, 2])
        assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
        assert cpu_result.numel() == neuron_result.numel()

    def test_nn_embedding_large_dimensions(self):
        """Test embedding with large dimensions"""
        indices = torch.tensor([0, 500, 999])

        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(1000, 512)
            cpu_embedding.weight.data = torch.randn(1000, 512)
            cpu_result = cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(1000, 512).to("neuron")
            neuron_embedding.weight.data = cpu_embedding.weight.data.to("neuron")
            neuron_result = neuron_embedding(indices.to("neuron"))

            torch.testing.assert_close(cpu_result, neuron_result.cpu())
            assert cpu_result.shape == neuron_result.shape == torch.Size([3, 512])
            assert cpu_result.dtype == neuron_result.dtype == cpu_embedding.weight.dtype
            assert cpu_result.numel() == neuron_result.numel()
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize(
        "padding_idx, expected_zeros",
        [(0, 0), (2, 2), (-2, 2), (-3, 1)],
    )
    def test_nn_embedding_padding_idx(self, padding_idx, expected_zeros):
        vocab_size = 4
        embed_dim = 3

        with track_neuron_ops():
            indices = torch.tensor([0, 1, 2], dtype=torch.long)

            cpu_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
            print(f"{cpu_embedding}")
            cpu_result = cpu_embedding(indices)

            neuron_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx).to(
                "neuron"
            )
            neuron_result = neuron_embedding(indices.to("neuron"))
            torch.testing.assert_close(
                cpu_result[expected_zeros], neuron_result[expected_zeros].cpu()
            )
            assert_op_runs_on_neuron("aten::embedding")

    @pytest.mark.parametrize("indices", [[-1], [3]])
    @assert_raises((IndexError, RuntimeError))
    def test_nn_embedding_out_of_bounds_error(self, indices):
        """Test that out-of-bounds indices raise errors consistently"""
        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(3, 2)

            # Neuron version
            neuron_embedding = nn.Embedding(3, 2).to("neuron")

            # Index >= vocab_size
            indices = torch.tensor(indices)  # vocab_size is 3, so max valid is 2

            # Both should raise the same type of error
            cpu_embedding(indices)

            neuron_embedding(indices.to("neuron"))
            assert_op_runs_on_neuron("aten::embedding")

    @assert_raises((ValueError, RuntimeError))
    def test_nn_embedding_invalid_index_dtype_error(self):
        """Test that invalid index dtypes raise errors consistently"""
        with track_neuron_ops():
            # CPU version
            cpu_embedding = nn.Embedding(3, 2)

            # Float dtype indices (should be integer)
            indices = torch.tensor([0, 1], dtype=torch.float32)

            cpu_embedding(indices)

            # Neuron version
            neuron_embedding = nn.Embedding(3, 2).to("neuron")

            neuron_embedding(indices.to("neuron"))
            assert_op_runs_on_neuron("aten::embedding")

    @assert_raises((RuntimeError, IndexError))
    def test_nn_embedding_invalid_dim_error(self):
        """Test that invalid weight matrix dimenstion raise errors consistently"""
        with track_neuron_ops():
            indices = torch.tensor([0, 1, 2])
            # CPU embedding
            cpu_embedding = nn.Embedding(100, 4)
            cpu_embedding.weight.data = torch.randn(400)  # Force to 1D

            # Neuron embedding
            neuron_embedding = nn.Embedding(100, 4).to("neuron")
            neuron_embedding.weight.data = torch.randn(400).to("neuron")

            cpu_embedding(indices)
            assert_op_runs_on_neuron("aten::embedding")

            cpu_embedding(indices.to("neuron"))
            assert_op_runs_on_neuron("aten::embedding")


_BAG_CONFIGS = [
    pytest.param(0, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], id="sum"),
    pytest.param(1, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], id="mean"),
    pytest.param(2, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], id="max"),
    pytest.param(0, True, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], id="sum-psw"),
    pytest.param(0, True, True, 30, 4, [1, 2, 3, 4, 5, 6], [0, 3], id="sum-psw-grad"),
]


class TestEmbeddingBag:
    @pytest.mark.parametrize(
        "mode,use_psw,grad_psw,num_weights,embed_dim,indices,offsets", _BAG_CONFIGS
    )
    def test_backward_matches_cpu(
        self, mode, use_psw, grad_psw, num_weights, embed_dim, indices, offsets
    ):
        g = torch.Generator().manual_seed(mode + int(use_psw) + int(grad_psw))
        w = torch.randn(num_weights, embed_dim, generator=g)
        idx = torch.tensor(indices, dtype=torch.long)
        off = torch.tensor(offsets, dtype=torch.long)
        psw = torch.rand(idx.numel(), generator=g) if use_psw else None

        w_cpu = w.detach().clone().requires_grad_(True)
        psw_cpu = psw.detach().clone().requires_grad_(grad_psw) if psw is not None else None
        out_cpu, *_ = torch.ops.aten._embedding_bag(
            w_cpu, idx, off, False, mode, False, psw_cpu, False, -1
        )
        out_cpu.sum().backward()

        w_neu = w.detach().clone().to("neuron").requires_grad_(True)
        psw_neu = None
        if psw is not None:
            psw_neu = psw.detach().clone().to("neuron").requires_grad_(grad_psw)
        with track_neuron_ops():
            out_neu, *_ = torch.ops.aten._embedding_bag(
                w_neu, idx.to("neuron"), off.to("neuron"), False, mode, False, psw_neu, False, -1
            )
            out_neu.sum().backward()
            assert_op_runs_on_neuron("aten::_embedding_bag_backward")
            if grad_psw:
                assert_op_runs_on_neuron("aten::_embedding_bag_per_sample_weights_backward")

        torch.testing.assert_close(w_neu.grad.cpu(), w_cpu.grad, atol=1e-4, rtol=1e-4)
        if grad_psw:
            torch.testing.assert_close(psw_neu.grad.cpu(), psw_cpu.grad, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("off_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("mode", [0, 1, 2])
    def test_empty_indices_returns_zeros(self, idx_dtype, off_dtype, mode):
        w = torch.arange(1, 11, dtype=torch.float32).view(5, 2)
        idx = torch.tensor([], dtype=idx_dtype)
        off = torch.tensor([0, 0, 0, 0, 0], dtype=off_dtype)
        psw = torch.tensor([], dtype=torch.float32) if mode == 0 else None
        w_neu = w.to("neuron").requires_grad_(True)
        out, *_ = torch.ops.aten._embedding_bag(
            w_neu,
            idx.to("neuron"),
            off.to("neuron"),
            False,
            mode,
            False,
            psw.to("neuron") if psw is not None else None,
            False,
            -1,
        )
        torch.testing.assert_close(out.cpu(), torch.zeros(5, 2))
        out.sum().backward()
        torch.testing.assert_close(w_neu.grad.cpu(), torch.zeros_like(w))

    @pytest.mark.parametrize("mode", ["sum", "mean", "max"])
    @pytest.mark.parametrize("bad_idx", [[[-1, 1]], [[11, 8]]])
    def test_out_of_bounds_index_raises(self, mode, bad_idx):
        w = torch.randn(10, 2, device="neuron")
        idx = torch.tensor(bad_idx, device="neuron", dtype=torch.long)
        with pytest.raises(RuntimeError, match=r"Expected idx >= 0 && idx < num_embeddings"):
            torch.nn.functional.embedding_bag(idx, w, mode=mode, padding_idx=0)

    @pytest.mark.parametrize(
        "weight_shape,indices_shape,offsets_shape,match",
        [
            ((2, 2, 2), (1,), (1,), r"weight has to be a 2D Tensor"),
            ((2, 2), (2, 0, 0, 6, 6), (2, 0, 0, 6, 6), r"input has to be a 1D or 2D Tensor"),
            ((2, 2), (2, 3), (2,), r"input has to be a 1D or 2D Tensor"),
            ((2, 2), (1,), (2, 2), r"offsets has to be a 1D Tensor"),
        ],
        ids=["weight-3d", "indices-5d", "indices-2d", "offsets-2d"],
    )
    def test_dimension_errors(self, weight_shape, indices_shape, offsets_shape, match):
        w = torch.zeros(weight_shape, device="neuron")
        idx = torch.zeros(indices_shape, device="neuron", dtype=torch.long)
        off = torch.zeros(offsets_shape, device="neuron", dtype=torch.long)
        with pytest.raises(RuntimeError, match=match):
            torch.ops.aten._embedding_bag(w, idx, off, False, 0, False, None, False, -1)

    def test_forward_only_no_grad(self):
        w = torch.randn(20, 4)
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        off = torch.tensor([0, 2], dtype=torch.long)
        with torch.no_grad():
            cpu = torch.ops.aten._embedding_bag_forward_only(
                w, idx, off, False, 0, False, None, False, -1
            )
            with track_neuron_ops():
                neu = torch.ops.aten._embedding_bag_forward_only(
                    w.to("neuron"),
                    idx.to("neuron"),
                    off.to("neuron"),
                    False,
                    0,
                    False,
                    None,
                    False,
                    -1,
                )
                assert_op_runs_on_neuron("aten::_embedding_bag_forward_only")
        torch.testing.assert_close(neu[0].cpu(), cpu[0], atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("include_last_offset", [False, True])
    def test_bag_size_matches_meta(self, include_last_offset):
        w = torch.randn(10, 4, device="neuron")
        idx = torch.tensor([1, 2, 3, 4, 5, 6], device="neuron")
        off = torch.tensor([0, 2, 4, 6] if include_last_offset else [0, 2, 4], device="neuron")
        args = (False, 0, False, None, include_last_offset, -1)
        neu = torch.ops.aten._embedding_bag(w, idx, off, *args)
        meta = torch.ops.aten._embedding_bag(w.to("meta"), idx.to("meta"), off.to("meta"), *args)
        assert [t.shape for t in neu] == [t.shape for t in meta]

    @pytest.mark.parametrize(
        "dtype,psw,include_last_offset,atol",
        [
            # From the upstream per_sample_weights tests. A low-precision accumulator
            # gives -21.0 for bag 1 (expected -21.125) and 16.984375 for bag 3 (expected 17.0).
            (
                torch.bfloat16,
                [-2.15625, 0.33984375, -1.296875, 1.046875, -0.6640625, -1.4296875],
                False,
                0.1,
            ),
            (
                torch.float16,
                [
                    -0.52099609375,
                    -0.3740234375,
                    2.166015625,
                    1.7607421875,
                    1.05078125,
                    -0.277587890625,
                ],
                True,
                0.01,
            ),
        ],
        ids=["bf16", "fp16-include_last_offset"],
    )
    def test_per_sample_weights_accumulate_in_fp32(self, dtype, psw, include_last_offset, atol):
        w = torch.arange(1, 11, dtype=dtype).view(5, 2)
        idx = torch.tensor([3, 1, 1, 1, 4, 0])
        off = torch.tensor([0, 0, 3, 3, 6, 6] if include_last_offset else [0, 0, 3, 3, 6])
        psw = torch.tensor(psw, dtype=dtype)
        args = (False, 0, False)
        cpu, *_ = torch.ops.aten._embedding_bag(w, idx, off, *args, psw, include_last_offset, -1)
        neu, *_ = torch.ops.aten._embedding_bag(
            w.to("neuron"),
            idx.to("neuron"),
            off.to("neuron"),
            *args,
            psw.to("neuron"),
            include_last_offset,
            -1,
        )
        torch.testing.assert_close(neu.cpu(), cpu, atol=atol, rtol=0)

    def test_empty_sentinel_ops_python_cpp_in_sync(self):
        import pathlib
        import re

        from torch_neuronx.python_ops.shared import EmptySentinelOps

        cpp_src = (
            pathlib.Path(__file__).parents[2] / "torch_neuronx/csrc/core/dispatch/DispatchUtils.cpp"
        ).read_text()
        body = re.search(
            r"IsEmptySentinelOp[^{]*\{[^}]*kEmptySentinelOps\s*=\s*\{([^}]*)\}",
            cpp_src,
            re.DOTALL,
        )
        assert body is not None, "could not locate IsEmptySentinelOp allowlist in DispatchUtils.cpp"
        cpp_names = set(re.findall(r'"([^"]+)"', body.group(1)))
        assert cpp_names == EmptySentinelOps.OPS, (
            f"Python and C++ EmptySentinelOps diverged: "
            f"Python-only={EmptySentinelOps.OPS - cpp_names} "
            f"C++-only={cpp_names - EmptySentinelOps.OPS}"
        )

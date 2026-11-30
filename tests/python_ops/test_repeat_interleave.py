"""Tests for repeat_interleave operation.

Note: repeat_interleave.self_int and repeat_interleave.self_Tensor are NOT registered
because they are CompositeImplicitAutograd ops that decompose naturally:
- self_int decomposes to: unsqueeze -> expand -> clone -> flatten
- self_Tensor decomposes to: index_select
This preserves the autograd chain.
"""

import os

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_does_not_run,
    assert_op_falls_back_on_cpu,
    assert_op_runs_on_neuron,
    force_cold_hlo_cache,
    track_neuron_ops,
)
from torch_neuronx.utils import use_mlir_aten_ops

_FALLBACK_ONLY = os.environ.get("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS") == "1"
# Output sizes 2**24 + 1, 2**24 + 2 and 2**24 + 2**22 + 15.
_ABOVE_2_24 = [[1, (1 << 24) - 1, 1], [1, 1 << 24, 1], [3, (1 << 24) + (1 << 22), 5, 0, 7]]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.skipif(not use_mlir_aten_ops(), reason="MLIR ATen ops not enabled")
class TestRepeatInterleave:
    """Test suite for repeat_interleave operation."""

    @pytest.fixture
    def device(self):
        """Get the neuron device."""
        return torch.device("neuron")

    @pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)])
    def test_repeat_interleave_basic_shapes(self, device, shape):
        """Test repeat_interleave with various tensor shapes."""
        with track_neuron_ops():
            x = torch.randn(shape, device=device)
            neuron_result = torch.repeat_interleave(x, 3)
            cpu_result = torch.repeat_interleave(x.cpu(), 3)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_autograd_self_int(self, device):
        """Test that repeat_interleave.self_int preserves autograd."""
        x = torch.randn(3, 4, device=device, requires_grad=True)
        result = torch.repeat_interleave(x, 2, dim=0)

        # Should have grad_fn from decomposed ops
        assert result.grad_fn is not None
        assert "Backward" in str(type(result.grad_fn))

    def test_repeat_interleave_autograd_self_tensor(self, device):
        """Test that repeat_interleave.self_Tensor preserves autograd."""
        x = torch.randn(3, device=device, requires_grad=True)
        repeats = torch.tensor([1, 2, 3], device=device)
        result = torch.repeat_interleave(x, repeats)

        # Should have grad_fn from index_select (IndexSelectBackward0)
        assert result.grad_fn is not None
        assert "Backward" in str(type(result.grad_fn))

    @pytest.mark.parametrize("repeats", [1, 2, 3, 5])
    def test_repeat_interleave_different_repeats(self, device, repeats):
        """Test repeat_interleave with different repeat counts."""
        with track_neuron_ops():
            x = torch.randn(4, device=device)
            neuron_result = torch.repeat_interleave(x, repeats)
            cpu_result = torch.repeat_interleave(x.cpu(), repeats)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_repeat_interleave_with_dim(self, device, dim):
        """Test repeat_interleave with specified dimension."""
        with track_neuron_ops():
            x = torch.randn(3, 4, device=device)
            neuron_result = torch.repeat_interleave(x, 2, dim=dim)
            cpu_result = torch.repeat_interleave(x.cpu(), 2, dim=dim)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.float16,
            torch.int32,
            pytest.param(
                torch.int64,
                marks=pytest.mark.xfail(
                    reason=(
                        "int64 repeat_interleave triggers contiguous on non-lowerable view"
                        " (CPU fallback)"
                    ),
                ),
            ),
        ],
    )
    def test_repeat_interleave_different_dtypes(self, device, dtype):
        """Test repeat_interleave with different data types."""
        with track_neuron_ops():
            x = torch.tensor([1, 2, 3], dtype=dtype, device=device)
            neuron_result = torch.repeat_interleave(x, 2)
            cpu_result = torch.repeat_interleave(x.cpu(), 2)

            assert neuron_result.device.type == "neuron"
            assert neuron_result.dtype == dtype
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_tensor_repeats(self, device):
        """Test repeat_interleave with tensor repeats (self_Tensor variant)."""
        with track_neuron_ops():
            x = torch.randn(3, device=device)
            repeats = torch.tensor([1, 2, 3], device=device)
            neuron_result = torch.repeat_interleave(x, repeats)
            cpu_result = torch.repeat_interleave(x.cpu(), repeats.cpu())

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_Tensor decomposes to: index_select(input, repeat_interleave.Tensor(repeats))
            assert_op_runs_on_neuron("aten::index_select")
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_one_tensor_repeat(self, device):
        """One repeat value (one image in a Qwen-style vision tower). The lowering's
        offsets used a roll of a length-1 tensor, which lowered to an invalid concatenate."""
        grid_thw = torch.tensor([[1, 4, 4]])
        counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
        cpu_result = torch.repeat_interleave(grid_thw[:, 1], counts)
        with track_neuron_ops():
            grid_neuron = grid_thw.to(device)
            counts_neuron = grid_neuron[:, 0] * grid_neuron[:, 1] * grid_neuron[:, 2]
            neuron_result = torch.repeat_interleave(grid_neuron[:, 1], counts_neuron)
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")
        bare = torch.repeat_interleave(torch.tensor([16], device=device))
        torch.testing.assert_close(bare.cpu(), torch.repeat_interleave(torch.tensor([16])))

    def test_repeat_interleave_empty_tensor(self, device):
        """Test repeat_interleave with empty tensor."""
        with track_neuron_ops():
            x = torch.tensor([], device=device)
            neuron_result = torch.repeat_interleave(x, 3)
            cpu_result = torch.repeat_interleave(x.cpu(), 3)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_single_element(self, device):
        """Test repeat_interleave with single element tensor."""
        with track_neuron_ops():
            x = torch.tensor([5.0], device=device)
            neuron_result = torch.repeat_interleave(x, 4)
            cpu_result = torch.repeat_interleave(x.cpu(), 4)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_with_output_size(self, device):
        """Test repeat_interleave.self_Tensor with output_size parameter."""
        with track_neuron_ops():
            x = torch.randn(3, device=device)
            repeats = torch.tensor([2, 3, 4], device=device)  # sum = 9
            neuron_result = torch.repeat_interleave(x, repeats, output_size=9)
            cpu_result = torch.repeat_interleave(x.cpu(), repeats.cpu(), output_size=9)

            assert neuron_result.device.type == "neuron"
            assert neuron_result.shape[0] == 9
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_Tensor decomposes to: index_select(input, repeat_interleave.Tensor(repeats))
            assert_op_runs_on_neuron("aten::index_select")
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_method(self, device):
        """Test x.repeat_interleave method."""
        with track_neuron_ops():
            x = torch.randn(4, device=device)
            neuron_result = x.repeat_interleave(3)
            cpu_result = x.cpu().repeat_interleave(3)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_method_with_dim(self, device):
        """Test x.repeat_interleave method with dimension."""
        with track_neuron_ops():
            x = torch.randn(3, 4, device=device)
            neuron_result = x.repeat_interleave(2, dim=1)
            cpu_result = x.cpu().repeat_interleave(2, dim=1)

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_int decomposes to clone
            assert_op_runs_on_neuron("aten::clone")

    def test_repeat_interleave_method_tensor_repeats(self, device):
        """Test x.repeat_interleave method with tensor repeats (self_Tensor variant)."""
        with track_neuron_ops():
            x = torch.randn(3, device=device)
            repeats = torch.tensor([1, 3, 2], device=device)
            neuron_result = x.repeat_interleave(repeats)
            cpu_result = x.cpu().repeat_interleave(repeats.cpu())

            assert neuron_result.device.type == "neuron"
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            # self_Tensor decomposes to: index_select(input, repeat_interleave.Tensor(repeats))
            assert_op_runs_on_neuron("aten::index_select")
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_tensor_variant(self, device):
        """Test repeat_interleave.Tensor variant (standalone repeats tensor)."""
        with track_neuron_ops():
            # This calls the .Tensor variant: repeat_interleave(repeats, output_size=None)
            repeats = torch.tensor([2, 3, 1, 4], device=device)
            neuron_result = torch.repeat_interleave(repeats)
            cpu_result = torch.repeat_interleave(repeats.cpu())

            assert neuron_result.device.type == "neuron"
            # Expected result: [0, 0, 1, 1, 1, 2, 3, 3, 3, 3]
            expected = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 3, 3], device="cpu")
            torch.testing.assert_close(neuron_result.cpu(), expected)
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_tensor_stale_neff_regression(self, device):
        """Two repeat_interleave.Tensor calls with the same repeats shape but
        different sum(repeats) must not share a cached NEFF.

        The output length is sum(repeats), baked in as a static arg. The raw
        dispatch args are identical for both calls (same-shape int64 repeats), so
        the lowering must key on the preprocessed output_size; otherwise the
        second call returns the first call's length.
        """
        with track_neuron_ops():
            # First call: sum(repeats) = 6 -> output length 6.
            repeats_a = torch.tensor([1, 2, 3], device=device)
            result_a = torch.repeat_interleave(repeats_a)
            assert result_a.shape == torch.Size([6])
            torch.testing.assert_close(result_a.cpu(), torch.repeat_interleave(repeats_a.cpu()))

            # Second call: same repeats shape, sum = 12 -> output length 12. A
            # stale output_size would return length 6.
            repeats_b = torch.tensor([3, 4, 5], device=device)
            result_b = torch.repeat_interleave(repeats_b)
            assert result_b.shape == torch.Size([12])
            torch.testing.assert_close(result_b.cpu(), torch.repeat_interleave(repeats_b.cpu()))
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_tensor_variant_with_output_size(self, device):
        """Test repeat_interleave.Tensor variant with output_size."""
        with track_neuron_ops():
            repeats = torch.tensor([2, 3, 1, 4], device=device)
            output_size = torch.sum(repeats).item()  # 10
            neuron_result = torch.repeat_interleave(repeats, output_size=output_size)
            cpu_result = torch.repeat_interleave(repeats.cpu(), output_size=output_size)

            assert neuron_result.device.type == "neuron"
            assert neuron_result.shape[0] == output_size
            torch.testing.assert_close(neuron_result.cpu(), cpu_result)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    def test_repeat_interleave_incorrect_output_size(self, device):
        """Test repeat_interleave with incorrect output_size raises RuntimeError."""
        x = torch.randn(3, device=device)
        repeats = torch.tensor([2, 3, 4], device=device)  # sum = 9

        with pytest.raises(RuntimeError, match="allocated size does not match required size"):
            torch.repeat_interleave(x, repeats, output_size=5)  # incorrect size

        # Verify same behavior on CPU
        with pytest.raises(RuntimeError, match="allocated size does not match required size"):
            torch.repeat_interleave(x.cpu(), repeats.cpu(), output_size=5)

    def test_repeat_interleave_tensor_repeats_with_trailing_zeros(self, device):
        """Test repeat_interleave with trailing zeros in repeats tensor."""
        x = torch.randn(3, device=device)
        repeats = torch.tensor([0, 2, 0], device=device)
        neuron_result = torch.repeat_interleave(x, repeats)
        cpu_result = torch.repeat_interleave(x.cpu(), repeats.cpu())

        assert neuron_result.device.type == "neuron"
        torch.testing.assert_close(neuron_result.cpu(), cpu_result)

    def test_repeat_interleave_tensor_out_variant(self, device):
        """Test aten::repeat_interleave.Tensor_out dispatches to Neuron."""
        repeats = torch.tensor([2, 3, 1, 4], device=device)
        output_size = int(torch.sum(repeats).item())  # 10
        out = torch.empty(output_size, dtype=torch.int64, device=device)

        with track_neuron_ops():
            result = torch.ops.aten.repeat_interleave.Tensor_out(repeats, out=out)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

        expected = torch.repeat_interleave(repeats.cpu())
        torch.testing.assert_close(result.cpu(), expected)

    @staticmethod
    def _count_lowerings(monkeypatch):
        """Count repeat_interleave.Tensor lowerings. A dispatch cache hit runs no Python."""
        from torch_neuronx.python_ops.torch_mlir.ops import tensor_ops

        force_cold_hlo_cache(monkeypatch)
        calls = []
        original = tensor_ops._repeat_interleave_indices

        def counted(*args, **kwargs):
            calls.append(args[1])
            return original(*args, **kwargs)

        monkeypatch.setattr(tensor_ops, "_repeat_interleave_indices", counted)
        return calls

    def test_repeat_interleave_output_size_is_cached(self, device, monkeypatch):
        """A second call with the same repeats shape and output_size is a dispatch cache hit."""
        calls = self._count_lowerings(monkeypatch)
        repeats = torch.tensor([3, 1, 4, 1, 5, 9, 2])
        lowered = []
        for _ in range(3):
            result = torch.repeat_interleave(repeats.to(device), output_size=25)
            torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))
            lowered.append(len(calls))
        assert lowered[0] > 0
        assert lowered[1] == lowered[2] == lowered[0]

    def test_repeat_interleave_without_output_size_lowers_each_call(self, device, monkeypatch):
        """Without output_size, the size comes from the values, so each call lowers again."""
        calls = self._count_lowerings(monkeypatch)
        for values in ([3, 1, 4, 1, 5, 9, 2], [2, 7, 1, 8, 2, 8, 1]):
            repeats = torch.tensor(values)
            result = torch.repeat_interleave(repeats.to(device))
            torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))
        assert sorted(set(calls)) == [25, 29]

    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    def test_repeat_interleave_output_size_cache_hit_new_values(self, device, dtype):
        """One cached lowering serves new repeats values with the same output_size."""
        with track_neuron_ops():
            for values in ([2, 3, 1, 4], [4, 0, 5, 1], [0, 0, 0, 10], [2, 3, 1, 4]):
                repeats = torch.tensor(values, dtype=dtype)
                result = torch.repeat_interleave(repeats.to(device), output_size=10)
                expected = torch.repeat_interleave(repeats, output_size=10)
                assert result.dtype == expected.dtype
                torch.testing.assert_close(result.cpu(), expected)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")

    @pytest.mark.parametrize("output_size", [None, 10])
    def test_repeat_interleave_int32_repeats_keep_dtype(self, device, output_size):
        """The result has the dtype of repeats, as on CPU."""
        repeats = torch.tensor([2, 3, 1, 4], dtype=torch.int32)
        result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
        expected = torch.repeat_interleave(repeats, output_size=output_size)
        assert result.dtype == torch.int32
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("output_size", [None, 16])
    def test_repeat_interleave_one_repeats_value(self, device, output_size):
        """One repeats value, as for one image in a vision tower, matches CPU."""
        repeats = torch.tensor([16])
        with track_neuron_ops():
            result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")
        torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))
        x = torch.tensor([4])
        heights = torch.repeat_interleave(x.to(device), repeats.to(device), output_size=output_size)
        torch.testing.assert_close(heights.cpu(), torch.repeat_interleave(x, repeats))

    def test_repeat_interleave_one_repeats_value_compile(self, device):
        """The compiled one-value case matches CPU."""

        def fn(x, repeats):
            return torch.repeat_interleave(x, repeats, output_size=16) * 2

        x, repeats = torch.tensor([4]), torch.tensor([16])
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(x.to(device), repeats.to(device))
        torch.testing.assert_close(result.cpu(), fn(x, repeats))

    def test_repeat_interleave_wrong_output_size_raises_on_miss(self, device):
        """A wrong output_size raises the ATen error on a dispatch cache miss."""
        repeats = torch.tensor([2, 3, 1, 4, 6])
        with pytest.raises(RuntimeError, match="allocated size does not match required size"):
            torch.repeat_interleave(repeats.to(device), output_size=15)
        with pytest.raises(RuntimeError, match="allocated size does not match required size"):
            torch.repeat_interleave(repeats, output_size=15)

    def test_repeat_interleave_wrong_output_size_raises_on_hit(self, device, monkeypatch):
        """A wrong output_size raises on a dispatch cache hit, from the in-graph check."""
        calls = self._count_lowerings(monkeypatch)
        good = torch.repeat_interleave(torch.tensor([2, 3, 1, 4, 6]).to(device), output_size=16)
        assert good.cpu().numel() == 16
        lowered = len(calls)
        bad = torch.tensor([2, 3, 1, 4, 5]).to(device)
        with pytest.raises(RuntimeError, match="allocated size does not match required size"):
            torch.repeat_interleave(bad, output_size=16).cpu()
        assert lowered > 0
        assert len(calls) == lowered

    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    @pytest.mark.parametrize(
        "n,large",
        [(256, 65536), (129, 65000), (200, 30000), (8192, 0), (512, 40000), (300, 65536)],
    )
    def test_repeat_interleave_index_branches(self, device, monkeypatch, dtype, n, large):
        """Up to 2**24 compare elements use the compare sum. Above that, a binary search builds
        the indices. Both match CPU with one large count, zero repeats at both ends, and a
        length that is not a multiple of 128."""
        force_cold_hlo_cache(monkeypatch)
        searches = []
        original = torch.searchsorted

        def spy(*args, **kwargs):
            searches.append(args[1].numel())
            return original(*args, **kwargs)

        monkeypatch.setattr(torch, "searchsorted", spy)
        g = torch.Generator().manual_seed(0)
        repeats = torch.randint(0, 3, (n,), generator=g, dtype=dtype)
        repeats[0] = repeats[-1] = 0
        if large:
            repeats[1] += large - int(repeats.sum())
        output_size = int(repeats.sum())
        result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
        torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))
        assert bool(searches) == (n * output_size > 2**24)

    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    def test_repeat_interleave_output_size_below_2_24(self, device, dtype):
        """An output size of 2**24 - 1 with one large count matches CPU."""
        repeats = torch.tensor([(1 << 24) - 22, 3, 7, 11], dtype=dtype)
        result = torch.repeat_interleave(repeats.to(device), output_size=(1 << 24) - 1)
        torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))

    @pytest.mark.parametrize("output_size", [None, 1 << 24])
    def test_repeat_interleave_output_size_2_24_runs_on_device(self, device, output_size):
        """An output size of exactly 2**24 runs on device and matches CPU exactly."""
        repeats = torch.tensor([1, (1 << 24) - 3, 1, 1])
        with track_neuron_ops():
            result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
            assert_op_runs_on_neuron("aten::repeat_interleave.Tensor")
        assert result.device.type == "neuron"
        assert torch.equal(result.cpu(), torch.repeat_interleave(repeats))

    def test_repeat_interleave_fp32_indices_round_above_2_24(self):
        """The fp32 index math is exact at 2**24 and wrong at 2**24 + 2."""
        from torch_neuronx.python_ops.torch_mlir.ops import tensor_ops

        for values, exact in (([1, (1 << 24) - 3, 1, 1], True), ([1, 1 << 24, 1], False)):
            repeats = torch.tensor(values)
            expected = torch.repeat_interleave(repeats)
            fp32 = tensor_ops._repeat_interleave_indices(repeats, expected.numel(), False)
            assert torch.equal(fp32, expected) == exact

    @pytest.mark.parametrize("given", [False, True])
    @pytest.mark.parametrize("values", _ABOVE_2_24, ids=["2_24_plus_1", "2_24_plus_2", "larger"])
    def test_repeat_interleave_output_size_above_2_24_runs_on_cpu(self, device, values, given):
        """Above 2**24 the lowering refuses, so the dispatcher runs the op on CPU."""
        repeats = torch.tensor(values)
        expected = torch.repeat_interleave(repeats)
        output_size = expected.numel() if given else None
        if _FALLBACK_ONLY:
            with pytest.raises(NotImplementedError, match=r"more than 2\*\*24"):
                torch.repeat_interleave(repeats.to(device), output_size=output_size)
            return
        with track_neuron_ops():
            result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
            assert_op_falls_back_on_cpu("aten::repeat_interleave.Tensor")
        assert torch.equal(result.cpu(), expected)

    @pytest.mark.parametrize("output_size", [None, 0])
    def test_repeat_interleave_empty_repeats(self, device, output_size):
        """An empty repeats tensor gives an empty result."""
        repeats = torch.tensor([], dtype=torch.int64)
        result = torch.repeat_interleave(repeats.to(device), output_size=output_size)
        torch.testing.assert_close(result.cpu(), torch.repeat_interleave(repeats))

    def test_repeat_interleave_0d_repeats_raises(self, device):
        """A 0-d repeats tensor raises the CPU error."""
        for repeats in (torch.tensor(3), torch.tensor(3).to(device)):
            with pytest.raises(RuntimeError, match="only accept 1D vector"):
                torch.repeat_interleave(repeats, output_size=3)

    def test_repeat_interleave_self_tensor_output_size_backward(self, device):
        """A dim-0 repeat with output_size matches CPU in forward and backward."""
        x_cpu = torch.randn(33, 64, requires_grad=True)
        repeats = torch.randint(0, 8, (33,), generator=torch.Generator().manual_seed(0))
        size = int(repeats.sum())
        x = x_cpu.detach().to(device).requires_grad_()
        out = x.repeat_interleave(repeats.to(device), dim=0, output_size=size)
        out_cpu = x_cpu.repeat_interleave(repeats, dim=0, output_size=size)
        grad = torch.randn_like(out_cpu)
        out.backward(grad.to(device))
        out_cpu.backward(grad)
        torch.testing.assert_close(out.cpu(), out_cpu)
        torch.testing.assert_close(x.grad.cpu(), x_cpu.grad)

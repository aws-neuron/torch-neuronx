import os
from unittest.mock import patch

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    assert_raises,
    force_cold_hlo_cache,
    track_neuron_ops,
)
from torch_neuronx.python_ops import one_hot_reduce
from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds
from torch_neuronx.python_ops.torch_mlir.ops import scatter_add as scatter_add_mlir


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestScatterAdd:
    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_scatter_add_basic(self, dim, dtype):
        input_tensor = torch.zeros(3, 4, dtype=dtype)
        input_neuron = input_tensor.clone().to("neuron")

        index = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 0]])
        index_neuron = index.to("neuron")

        src = torch.randn(2, 4, dtype=dtype)
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            result = torch.scatter_add(input_tensor, dim, index, src)
            result_neuron = torch.scatter_add(input_neuron, dim, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result_neuron.cpu(), result, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dim", [0, 1])
    def test_scatter_add_different_shapes(self, dim):
        """Test scatter_add where input is larger than src"""
        input_tensor = torch.zeros(5, 6)
        input_neuron = input_tensor.clone().to("neuron")

        index = torch.tensor([[0, 1], [2, 3]])
        index_neuron = index.to("neuron")

        src = torch.randn(2, 2)
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            result = torch.scatter_add(input_tensor, dim, index, src)
            result_neuron = torch.scatter_add(input_neuron, dim, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result_neuron.cpu(), result, rtol=1e-4, atol=1e-4)

    def test_scatter_add_inplace(self):
        input_tensor = torch.zeros(3, 4)
        input_neuron = input_tensor.clone().to("neuron")

        index = torch.tensor([[0, 1], [1, 2]])
        index_neuron = index.to("neuron")

        src = torch.ones(2, 2)
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            input_tensor.scatter_add_(1, index, src)
            input_neuron.scatter_add_(1, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add_")

        torch.testing.assert_close(input_neuron.cpu(), input_tensor, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dim", [0, 1, 2, -1])
    def test_scatter_add_basic_3d(self, dim):
        """Test aten::scatter_add op"""
        input_tensor = torch.zeros(2, 3, 4)
        input_neuron = input_tensor.clone().to("neuron")

        if dim == 0 or dim == -3:
            index = torch.tensor([[[0, 1, 0, 1]]])
            src = torch.randn(1, 1, 4)
        elif dim == 1 or dim == -2:
            index = torch.tensor([[[0, 1, 2, 0]]])
            src = torch.randn(1, 1, 4)
        else:
            index = torch.tensor([[[0, 1, 2, 0]]])
            src = torch.randn(1, 1, 4)

        index_neuron = index.to("neuron")
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            result = torch.scatter_add(input_tensor, dim, index, src)
            result_neuron = torch.scatter_add(input_neuron, dim, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result_neuron.cpu(), result, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dim", [0, 1, 2, -1])
    def test_scatter_add_inplace_3d(self, dim):
        """Test aten::scatter_add_ in-place ops"""
        input_tensor = torch.zeros(2, 3, 4)
        input_neuron = input_tensor.clone().to("neuron")

        if dim == 0 or dim == -3:
            index = torch.tensor([[[0, 1, 0, 1]]])
            src = torch.ones(1, 1, 4)
        elif dim == 1 or dim == -2:
            index = torch.tensor([[[0, 1, 2, 0]]])
            src = torch.ones(1, 1, 4)
        else:
            index = torch.tensor([[[0, 1, 2, 0]]])
            src = torch.ones(1, 1, 4)

        index_neuron = index.to("neuron")
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            input_tensor.scatter_add_(dim, index, src)
            input_neuron.scatter_add_(dim, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add_")

        torch.testing.assert_close(input_neuron.cpu(), input_tensor, rtol=1e-4, atol=1e-4)

    def test_scatter_add_out(self):
        """Test aten::scatter_add.out with out tensor"""
        input_tensor = torch.zeros(3, 4)
        input_neuron = input_tensor.clone().to("neuron")

        index = torch.tensor([[0, 1, 2, 1]], dtype=torch.int64)
        index_neuron = index.to("neuron")

        src = torch.ones(1, 4)
        src_neuron = src.to("neuron")

        # out tensors
        out_cpu = torch.empty_like(input_tensor)
        out_neuron = torch.empty_like(input_neuron)

        with track_neuron_ops():
            torch.scatter_add(input_tensor, 0, index, src, out=out_cpu)
            torch.scatter_add(input_neuron, 0, index_neuron, src_neuron, out=out_neuron)
            assert_op_runs_on_neuron("aten::scatter_add.out")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu, rtol=1e-4, atol=1e-4)

    def test_scatter_add_out_empty_index(self):
        """Test aten::scatter_add.out with empty index tensor"""
        input_tensor = torch.ones(3, 4)
        input_neuron = input_tensor.clone().to("neuron")

        index = torch.empty(0, 4, dtype=torch.int64)
        index_neuron = index.to("neuron")

        src = torch.empty(0, 4)
        src_neuron = src.to("neuron")

        # out tensors
        out_cpu = torch.zeros(input_tensor.shape)
        out_neuron = torch.zeros(input_neuron.shape, device="neuron")
        with track_neuron_ops():
            torch.scatter_add(input_tensor, 0, index, src, out=out_cpu)
            torch.scatter_add(input_neuron, 0, index_neuron, src_neuron, out=out_neuron)
            # Early return on empty tensors logs Python-level op only
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu, rtol=1e-4, atol=1e-4)

    def test_scatter_add_nki_kernel_used(self):
        """Verify scatter_add runs on Neuron for 2D tensors with dim=0"""
        # 2D tensor, dim=0, float32 - should run on Neuron
        input_neuron = torch.zeros(3, 4, dtype=torch.float32, device="neuron")
        index_tensor = torch.tensor([0, 2], device="neuron")
        index_neuron = index_tensor.unsqueeze(1).expand(-1, 4)
        src_neuron = torch.randn(2, 4, dtype=torch.float32, device="neuron")

        with torch.no_grad(), track_neuron_ops():
            torch.scatter_add(input_neuron, 0, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

    @patch("torch_neuronx.python_ops.scatter_add.ScatterAddNKIImpl.can_handle", return_value=False)
    def test_scatter_add_mlir_fallback(self, mocked_handle):
        """Verify MLIR fallback when NKI can't handle the input"""
        # Force MLIR fallback for a case NKI would normally handle
        input_cpu = torch.zeros(3, 4, dtype=torch.float32)
        index_cpu = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 0]])
        src_cpu = torch.randn(2, 4, dtype=torch.float32)

        # CPU reference
        result_cpu = torch.scatter_add(input_cpu, 0, index_cpu, src_cpu)

        # Neuron with MLIR fallback
        input_neuron = input_cpu.clone().to("neuron")
        index_neuron = index_cpu.to("neuron")
        src_neuron = src_cpu.to("neuron")

        with track_neuron_ops():
            result_neuron = torch.scatter_add(input_neuron, 0, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_scatter_add_gpt_oss_shapes(self):
        """Test scatter_add with GPT-OSS MoE shapes (4096, 256)"""
        batch_size = 4096
        hidden_dim = 256

        input_tensor = torch.zeros(batch_size, hidden_dim, dtype=torch.float32)
        input_neuron = input_tensor.clone().to("neuron")

        index_values = torch.randint(0, batch_size, (batch_size,))
        index = index_values.unsqueeze(1).expand(-1, hidden_dim).clone()
        index_neuron = index.to("neuron")

        src = torch.randn(batch_size, hidden_dim, dtype=torch.float32)
        src_neuron = src.to("neuron")

        with track_neuron_ops():
            result = torch.scatter_add(input_tensor, 0, index, src)
            result_neuron = torch.scatter_add(input_neuron, 0, index_neuron, src_neuron)
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result_neuron.cpu(), result, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "shape,k,unique",
        [
            ((256, 128), 8, True),
            ((512, 128), 8, False),
            ((4, 32, 16), 24, False),
            ((16,), 40, False),
        ],
    )
    def test_scatter_add_last_dim_one_hot(self, shape, k, unique, dtype):
        """Last-dim scatter, as in the topk-gather backward of an MoE router."""
        if unique:
            _, index = torch.topk(torch.randn(*shape), k, dim=-1)
        else:
            index = torch.randint(0, shape[-1], (*shape[:-1], k))
        src = torch.randn(*shape[:-1], k, dtype=dtype)
        input_tensor = torch.randn(*shape, dtype=dtype)
        expected = torch.scatter_add(input_tensor, -1, index, src)

        with track_neuron_ops():
            result = torch.scatter_add(
                input_tensor.to("neuron"), -1, index.to("neuron"), src.to("neuron")
            )
            assert_op_runs_on_neuron("aten::scatter_add")

        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("variant", ["inplace", "out", "out_transposed"])
    def test_scatter_add_last_dim_one_hot_variants(self, variant):
        """scatter_add_ (the gather backward) and out= take the one-hot form too."""
        _, index = torch.topk(torch.randn(256, 128), 8, dim=-1)
        src = torch.randn(256, 8)
        input_tensor = torch.randn(256, 128)
        expected = torch.scatter_add(input_tensor, 1, index, src)
        args = (1, index.to("neuron"), src.to("neuron"))

        with track_neuron_ops():
            if variant == "inplace":
                result = input_tensor.to("neuron")
                result.scatter_add_(*args)
                assert_op_runs_on_neuron("aten::scatter_add_")
            else:
                if variant == "out":
                    result = torch.empty(256, 128, device="neuron")
                else:
                    result = torch.empty(128, 256, device="neuron").t()
                torch.scatter_add(input_tensor.to("neuron"), *args, out=result)
                assert_op_runs_on_neuron("aten::scatter_add.out")

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_scatter_add_last_dim_gather_backward(self, dtype):
        """The backward of a top-k gather is a last-dim scatter_add_."""
        x_cpu = torch.randn(256, 128, dtype=dtype, requires_grad=True)
        _, index = torch.topk(x_cpu.detach().float(), 8, dim=-1)
        grad = torch.randn(256, 8, dtype=dtype)
        torch.gather(x_cpu, -1, index).backward(grad)

        x = x_cpu.detach().to("neuron").requires_grad_()
        with track_neuron_ops():
            torch.gather(x, -1, index.to("neuron")).backward(grad.to("neuron"))
            assert_op_runs_on_neuron("aten::scatter_add_")

        torch.testing.assert_close(x.grad.cpu(), x_cpu.grad, rtol=0, atol=0)

    def test_scatter_add_last_dim_errors(self):
        """Invalid calls raise the CPU errors and do not take the one-hot form."""
        input_tensor = torch.zeros(64, 128, device="neuron")
        index = torch.randint(0, 128, (64, 8), device="neuron")
        src = torch.randn(64, 8, device="neuron")
        with pytest.raises(IndexError):
            torch.scatter_add(input_tensor, 5, index, src)
        with pytest.raises(RuntimeError, match="Expected self.dtype to be equal to src.dtype"):
            torch.scatter_add(input_tensor, -1, index, src.to(torch.bfloat16))

    def test_scatter_add_rank0_index_and_src(self):
        """A 1-D input with a 0-d index and src keeps the rank-lift path on Neuron."""
        input_tensor = torch.randn(5)
        expected = torch.scatter_add(input_tensor, 0, torch.tensor(2), torch.tensor(1.5))

        with track_neuron_ops():
            result = torch.scatter_add(
                input_tensor.to("neuron"),
                0,
                torch.tensor(2).to("neuron"),
                torch.tensor(1.5).to("neuron"),
            )
            assert_op_runs_on_neuron("aten::scatter_add")

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize(
        "input_shape,k,dim,dtype,path",
        [
            ((64, 128), 8, -1, torch.float32, "one_hot"),
            ((64, 128), 8, 1, torch.float32, "one_hot"),
            ((64, 1024), 1, -1, torch.bfloat16, "one_hot"),
            ((64, 128), 8, -1, torch.int32, "scatter"),
            ((64, 128), 8, -1, torch.int64, "scatter"),
            ((64, 1025), 1, -1, torch.float32, "scatter"),
            ((2048, 64), 8, 0, torch.float32, "scatter"),
            ((8192, 1024), 8, -1, torch.float32, "one_hot"),
            ((8193, 1024), 8, -1, torch.float32, "split"),
            ((64, 4096), 256, -1, torch.bfloat16, "split"),
            ((4, 16, 3072), 40, -1, torch.float16, "split"),
            ((4, 16, 3000), 40, -1, torch.float16, "scatter"),
            ((64, 16384), 32, 1, torch.float32, "split"),
            ((64, 16384), 16, -1, torch.float32, "scatter"),
            ((256, 4096), 8, -1, torch.bfloat16, "split"),
            ((256, 4096), 4, -1, torch.bfloat16, "scatter"),
            ((2, 4096), 256, -1, torch.bfloat16, "scatter"),
            ((64, 4096), 256, -1, torch.float64, "scatter"),
            ((64, 65536), 1, -1, torch.bfloat16, "scatter"),
            ((65536,), 65536, -1, torch.float32, "split"),
        ],
    )
    def test_scatter_add_last_dim_path_choice(self, input_shape, k, dim, dtype, path, monkeypatch):
        """A float last-dim scatter takes the one-hot, the split one-hot or the scatter form."""
        from torch_neuronx.python_ops.torch_mlir.ops import scatter_add as scatter_add_mod
        from torch_neuronx.python_ops.torch_mlir.ops.scatter_add import _scatter_add_fn

        # The in-graph index check needs a Neuron tensor; this test calls the function on CPU.
        monkeypatch.setenv("TORCH_NEURONX_SKIP_OP_PRECONDITIONS", "1")
        index_shape = (*input_shape[:-1], k) if dim != 0 else (k, input_shape[1])
        index = torch.randint(0, input_shape[dim], index_shape)
        src = torch.randn(index_shape).to(dtype)
        input_tensor = torch.randn(input_shape).to(dtype)
        expected = torch.scatter_add(input_tensor, dim, index, src)

        split_fn = scatter_add_mod._split_one_hot_scatter_add
        with (
            patch("torch.scatter_add", wraps=torch.scatter_add) as scatter,
            patch.object(scatter_add_mod, "_split_one_hot_scatter_add", wraps=split_fn) as split,
        ):
            result = _scatter_add_fn(input_tensor, dim, index, src)

        assert scatter.called == (path == "scatter")
        assert split.called == (path == "split")
        assert result.dtype == expected.dtype
        tol = 2e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
        torch.testing.assert_close(result, expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "input_shape,k,form",
        [
            ((8193, 1024), 8, one_hot_reduce.Form.SPLIT),
            ((64, 4096), 256, one_hot_reduce.Form.SPLIT),
            ((65536,), 65536, one_hot_reduce.Form.VECTOR),
        ],
    )
    def test_scatter_add_split_planner_forms(self, input_shape, k, form):
        """The planner sends the split one-hot shapes to SPLIT, or to VECTOR for a long 1-D row."""
        index = torch.randint(0, input_shape[-1], (*input_shape[:-1], k))
        src = torch.randn(index.shape)
        input_tensor = torch.randn(input_shape)
        assert one_hot_reduce.plan(input_tensor, -1, index, src) is form
        assert scatter_add_mlir._use_split_one_hot(input_tensor, -1, index, src)

    @pytest.mark.parametrize(
        "input_shape,k,dtype",
        [
            ((256, 128), 8, torch.int32),
            ((64, 1025), 1, torch.float32),
            ((64, 2048), 4, torch.bfloat16),
        ],
    )
    def test_scatter_add_last_dim_scatter_path(self, input_shape, k, dtype):
        """An integer or wide last-dim scatter keeps the input dtype and the values on Neuron."""
        index = torch.randint(0, input_shape[-1], (*input_shape[:-1], k))
        scale = 1 if dtype.is_floating_point else 100
        src = torch.randn(*input_shape[:-1], k).mul(scale).to(dtype)
        input_tensor = torch.randn(*input_shape).mul(scale).to(dtype)
        expected = torch.scatter_add(input_tensor, -1, index, src)

        with track_neuron_ops():
            result = torch.scatter_add(
                input_tensor.to("neuron"), -1, index.to("neuron"), src.to("neuron")
            )
            assert_op_runs_on_neuron("aten::scatter_add")

        assert result.dtype == dtype
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        "shape,k,index_dtype",
        [
            ((256, 4096), 256, torch.int64),
            ((128, 3072), 40, torch.int32),
            ((4096, 1536), 16, torch.int64),
            ((4, 32, 2048), 64, torch.int64),
            ((4096,), 2048, torch.int64),
            ((8, 65536), 512, torch.int64),
        ],
    )
    def test_scatter_add_split_one_hot(self, shape, k, index_dtype, dtype):
        """A wide last-dim scatter with repeated targets matches CPU on the split one-hot path."""
        index = torch.randint(0, shape[-1], (*shape[:-1], k), dtype=index_dtype)
        src = torch.randn(*shape[:-1], k).to(dtype)
        input_tensor = torch.randn(*shape).to(dtype)
        expected = torch.scatter_add(input_tensor.double(), -1, index, src.double())

        with track_neuron_ops():
            result = torch.scatter_add(
                input_tensor.to("neuron"), -1, index.to("neuron"), src.to("neuron")
            )
            assert_op_runs_on_neuron("aten::scatter_add")

        assert result.dtype == dtype
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(result.cpu().double(), expected, rtol=tol, atol=tol)

    def test_scatter_add_split_one_hot_size_limits(self, monkeypatch):
        """Results and one-hots above the size limits keep the scatter."""
        from torch_neuronx.python_ops.torch_mlir.ops import scatter_add as scatter_add_mod

        input_tensor = torch.randn(64, 4096)
        index = torch.randint(0, 4096, (64, 256))
        src = torch.randn(64, 256)
        use = scatter_add_mod._use_split_one_hot
        assert use(input_tensor, -1, index, src)
        monkeypatch.setattr(scatter_add_mod, "_SPLIT_MAX_OUTPUT", input_tensor.numel() - 1)
        assert not use(input_tensor, -1, index, src)
        monkeypatch.undo()
        lo = scatter_add_mod._split_width(4096)
        monkeypatch.setattr(
            scatter_add_mod, "_SPLIT_MAX_ELEMS", index.numel() * (lo + 4096 // lo) - 1
        )
        assert not use(input_tensor, -1, index, src)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_scatter_add_split_one_hot_rounds_once(self, dtype):
        """16-bit sums accumulate in fp32 and round once."""
        # Multiples of 1/8 sum exactly in fp32, so the expected value is the exact sum rounded once.
        index = torch.randint(0, 16, (256, 256))
        src = (torch.randint(-512, 512, (256, 256)) / 8).to(dtype)
        input_tensor = (torch.randint(-512, 512, (256, 4096)) / 8).to(dtype)
        expected = torch.scatter_add(input_tensor.double(), -1, index, src.double()).to(dtype)

        result = torch.scatter_add(
            input_tensor.to("neuron"), -1, index.to("neuron"), src.to("neuron")
        )

        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("variant", ["inplace", "out", "out_transposed"])
    def test_scatter_add_split_one_hot_variants(self, variant):
        """scatter_add_ and out= take the split one-hot form too."""
        index = torch.randint(0, 2048, (128, 64))
        src = torch.randn(128, 64)
        input_tensor = torch.randn(128, 2048)
        expected = torch.scatter_add(input_tensor, 1, index, src)
        args = (1, index.to("neuron"), src.to("neuron"))

        with track_neuron_ops():
            if variant == "inplace":
                result = input_tensor.to("neuron")
                result.scatter_add_(*args)
                assert_op_runs_on_neuron("aten::scatter_add_")
            else:
                if variant == "out":
                    result = torch.empty(128, 2048, device="neuron")
                else:
                    result = torch.empty(2048, 128, device="neuron").t()
                torch.scatter_add(input_tensor.to("neuron"), *args, out=result)
                assert_op_runs_on_neuron("aten::scatter_add.out")

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_scatter_add_split_one_hot_non_finite(self, dtype):
        """inf, -inf and NaN in src or input give the CPU result, also on a shared target."""
        index = torch.randint(0, 4096, (8, 256))
        src = torch.randn(8, 256).to(dtype)
        input_tensor = torch.randn(8, 4096).to(dtype)
        src[0, 0], src[1, 3], src[2, 5] = float("inf"), float("-inf"), float("nan")
        src[3, 7], src[3, 8] = float("inf"), float("-inf")
        index[3, 8] = index[3, 7]
        src[4, 9] = float("inf")
        input_tensor[4, index[4, 9]] = float("-inf")
        input_tensor[5, 10] = float("nan")
        expected = torch.scatter_add(input_tensor, 1, index, src)

        result = torch.scatter_add(
            input_tensor.to("neuron"), 1, index.to("neuron"), src.to("neuron")
        ).cpu()

        torch.testing.assert_close(result, expected, rtol=2e-2, atol=2e-2, equal_nan=True)

    def test_scatter_add_split_one_hot_gather_backward(self):
        """The backward of a wide last-dim gather takes the split one-hot."""
        x_cpu = torch.randn(64, 4096, requires_grad=True)
        index = torch.randint(0, 4096, (64, 128))
        grad = torch.randn(64, 128)
        torch.gather(x_cpu, -1, index).backward(grad)

        x = x_cpu.detach().to("neuron").requires_grad_()
        with track_neuron_ops():
            torch.gather(x, -1, index.to("neuron")).backward(grad.to("neuron"))
            assert_op_runs_on_neuron("aten::scatter_add_")

        torch.testing.assert_close(x.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="the global flag turns off the in-graph index check",
    )
    def test_scatter_add_split_one_hot_out_of_range(self):
        """An index outside the last dim raises on the split one-hot path."""
        index = torch.randint(0, 4096, (64, 64), device="neuron")
        index[3, 5] = 4096
        input_tensor = torch.zeros(64, 4096, device="neuron")
        src = torch.randn(64, 64, device="neuron")
        with pytest.raises(RuntimeError):
            torch.scatter_add(input_tensor, -1, index, src).cpu()


def _row_index(kind, n, t):
    g = torch.Generator().manual_seed(n + t)
    if kind == "moe_combine":
        return torch.arange(n) // 8
    if kind == "one_target":
        return torch.full((n,), t - 1)
    if kind == "tile_boundary":
        idx = torch.randperm(t, generator=g)[:n]
        idx[128] = idx[127]
        return idx
    if kind == "unique_per_tile":
        return torch.arange(n) % 128
    return torch.randint(0, t, (n,), generator=g)


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestScatterAddNKIDuplicates:
    """Row scatter_add through the static NKI kernel with repeated target rows."""

    @pytest.fixture
    def kernel_calls(self, monkeypatch):
        from tests.utils.neuron_test_utils import force_cold_hlo_cache
        from torch_neuronx.python_ops.nki_kernels import scatter_add as nki_scatter_add

        force_cold_hlo_cache(monkeypatch)
        # The dynamic NKI kernels take these shapes when they are on.
        monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "0")
        calls = []
        kernel = nki_scatter_add.scatter_add_kernel

        def spy(*args, **kwargs):
            calls.append(args[0].dtype)
            return kernel(*args, **kwargs)

        monkeypatch.setattr(nki_scatter_add, "scatter_add_kernel", spy)
        return calls

    @staticmethod
    def _check(t, h, idx, dtype, inplace=False, index_fn=None):
        x = torch.randn(t, h).to(dtype)
        src = torch.randn(idx.numel(), h).to(dtype)
        expected = x.double().scatter_add(0, idx.unsqueeze(1).expand(-1, h), src.double())
        index_fn = index_fn or (lambda i: i.to("neuron").unsqueeze(1).expand(-1, h))
        index = index_fn(idx.to(torch.int32))
        assert index.stride(1) == 0
        x_neuron, src_neuron = x.to("neuron"), src.to("neuron")
        if inplace:
            result = x_neuron.scatter_add_(0, index, src_neuron)
            assert result is x_neuron
        else:
            result = torch.scatter_add(x_neuron, 0, index, src_neuron)
            torch.testing.assert_close(x_neuron.cpu(), x)
        tol = {torch.bfloat16: (2e-2, 1e-1), torch.float16: (2e-3, 1e-2)}
        rtol, atol = tol.get(dtype, (1e-5, 1e-4))
        torch.testing.assert_close(
            result.cpu().double(), expected.to(dtype).double(), rtol=rtol, atol=atol
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        "kind", ["moe_combine", "one_target", "tile_boundary", "uniform", "unique_per_tile"]
    )
    def test_duplicate_targets(self, kernel_calls, kind, dtype):
        """Rows that share a target get the sum of all their src rows."""
        dtypes = [torch.float32, torch.bfloat16, torch.float16]
        kinds = ["moe_combine", "one_target", "tile_boundary", "uniform", "unique_per_tile"]
        n = 512 + 8 * (kinds.index(kind) * len(dtypes) + dtypes.index(dtype))
        t = 1024 if kind == "tile_boundary" else 160
        self._check(t, 256, _row_index(kind, n, t), dtype)
        assert kernel_calls

    def test_moe_combine_qwen3_235b_shape(self, kernel_calls):
        """The Qwen3-235B EP64/TP4 combine: 512 tokens x top-8 into rows [512, 1024) of 2048."""
        g = torch.Generator().manual_seed(0)
        experts = torch.stack([torch.randperm(64, generator=g)[:8] for _ in range(512)])
        idx = torch.argsort(experts.reshape(-1), stable=True) // 8 + 512
        self._check(2048, 4096, idx, torch.bfloat16)
        assert kernel_calls

    def test_duplicate_targets_inplace(self, kernel_calls):
        self._check(96, 384, torch.arange(728) // 8, torch.float32, inplace=True)
        assert kernel_calls

    @pytest.mark.parametrize("layout", ["row_stride_2", "scalar"])
    def test_duplicate_targets_index_views(self, kernel_calls, layout):
        """A stride-0 index view that is not a plain expand of a contiguous column."""
        n, h = (264, 320) if layout == "row_stride_2" else (272, 320)
        if layout == "row_stride_2":
            idx = torch.arange(n) // 4
            index_fn = lambda i: torch.stack([i, i], 1).to("neuron")[:, :1].expand(-1, h)  # noqa: E731
        else:
            idx = torch.full((n,), 5)
            index_fn = lambda i: i[:1].to("neuron")[0].expand(n, h)  # noqa: E731
        self._check(80, h, idx, torch.float32, index_fn=index_fn)
        assert kernel_calls

    @pytest.mark.parametrize("n", [128, 129])
    def test_k_tile_threshold(self, kernel_calls, n):
        """One full 128-row tile, and a second tile with one row that repeats a target."""
        self._check(48, 192, torch.arange(n) % 48, torch.float32)
        assert kernel_calls

    @pytest.mark.parametrize("width_per_core", [512, 513, 2048, 2049])
    def test_column_tile_thresholds(self, kernel_calls, width_per_core):
        """The 512-column matmul chunk and the 2048-column DMA tile, at and past each limit."""
        from torch_neuronx.utils import get_logical_neuron_cores

        h = width_per_core * int(get_logical_neuron_cores())
        self._check(40, h, torch.arange(320) // 8, torch.bfloat16)
        assert kernel_calls

    @pytest.mark.parametrize("n", [144, 145])
    def test_low_precision_accumulates_in_fp32(self, kernel_calls, n):
        """With more src rows than targets, bf16 adds in fp32 and rounds each row once."""
        self._check(144, 256, torch.arange(n) % 9, torch.bfloat16)
        assert set(kernel_calls) == {torch.float32 if n > 144 else torch.bfloat16}

    @pytest.mark.parametrize("inplace", [False, True])
    def test_execute(self, kernel_calls, inplace):
        """The impl execute path also merges duplicates and accumulates bf16 in fp32."""
        from torch_neuronx.python_ops.scatter_add import (
            ScatterAddInplaceNKIImpl,
            ScatterAddNKIImpl,
        )

        impl = ScatterAddInplaceNKIImpl() if inplace else ScatterAddNKIImpl()
        x, src = torch.randn(56, 320).bfloat16(), torch.randn(448, 320).bfloat16()
        idx = torch.arange(448) // 8
        expected = x.double().scatter_add(0, idx.unsqueeze(1).expand(-1, 320), src.double())
        x_neuron = x.to("neuron")
        index = idx.to(torch.int32).to("neuron").unsqueeze(1).expand(-1, 320)
        out = impl.execute(x_neuron, 0, index, src.to("neuron"))
        assert out.success, out.error_msg
        assert (out.output is x_neuron) == inplace
        expected = expected.to(torch.bfloat16).double()
        torch.testing.assert_close(out.output.cpu().double(), expected, rtol=2e-2, atol=1e-1)
        assert set(kernel_calls) == {torch.float32}

    @pytest.mark.parametrize("rows", [2**24, 2**24 + 1])
    def test_row_limit(self, kernel_calls, rows):
        """The kernel compares indices in fp32, so it takes at most 2**24 rows."""
        idx = torch.tensor([rows - 1, rows - 2, rows - 1, 3])
        x = torch.zeros(rows, 2, dtype=torch.bfloat16)
        src = torch.ones(4, 2, dtype=torch.bfloat16)
        expected = x.double().index_add(0, idx, src.double())
        index = idx.to(torch.int32).to("neuron").unsqueeze(1).expand(-1, 2)
        result = torch.scatter_add(x.to("neuron"), 0, index, src.to("neuron"))
        torch.testing.assert_close(result.cpu().double(), expected)
        assert bool(kernel_calls) == (rows <= 2**24)

    @pytest.mark.parametrize("case", ["narrow_index", "short_index", "odd_width"])
    def test_unsupported_shapes_decline(self, kernel_calls, case):
        """The kernel declines an index smaller than src and a width the cores do not divide."""
        from torch_neuronx.utils import get_logical_neuron_cores

        g = torch.Generator().manual_seed(3)
        width = 512 if case != "odd_width" else 512 * int(get_logical_neuron_cores()) + 1
        x, src = torch.randn(256, width), torch.randn(200, width)
        rows, cols = {"narrow_index": (200, 256), "short_index": (150, width)}.get(
            case, (200, width)
        )
        idx = torch.randint(0, 256, (rows,), generator=g)
        expected = x.scatter_add(0, idx.unsqueeze(1).expand(-1, cols), src)
        index = idx.to(torch.int32).to("neuron").unsqueeze(1).expand(-1, cols)
        result = torch.scatter_add(x.to("neuron"), 0, index, src.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-4)
        assert not kernel_calls

    @staticmethod
    def _spy_one_hot_bound(monkeypatch):
        """Record the bound of each one-hot lowering capture."""
        force_cold_hlo_cache(monkeypatch)
        bounds = []

        def spy(index, size, lo=0):
            bounds.append(size)
            return assert_index_in_bounds(index, size, lo=lo)

        monkeypatch.setattr(one_hot_reduce, "assert_index_in_bounds", spy)
        return bounds

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_scatter_add_dim0_per_element_one_hot(self, dtype, monkeypatch):
        """A per-element dim-0 index with duplicates into at most 1024 rows runs the one-hot sum."""
        bounds = self._spy_one_hot_bound(monkeypatch)
        T, n, H = 200, 72, 320  # noqa: N806
        g = torch.Generator().manual_seed(0)
        index = torch.randint(0, T // 8, (n, H), generator=g)
        src = torch.randn(n, H, generator=g).to(dtype)
        base = torch.randn(T, H, generator=g).to(dtype)
        ref = torch.scatter_add(base.float(), 0, index, src.float())

        with track_neuron_ops():
            got = torch.scatter_add(base.to("neuron"), 0, index.to("neuron"), src.to("neuron"))
            assert_op_runs_on_neuron("aten::scatter_add")

        assert T in bounds
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got.cpu().float(), ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "T,n,H,one_hot",
        [
            (1024, 8, 64, True),
            (1025, 8, 64, False),
            (1024, 64, 1024, True),
            (1024, 65, 1024, False),
        ],
        ids=["rows-at-limit", "rows-above-limit", "elems-at-limit", "elems-above-limit"],
    )
    def test_scatter_add_dim0_one_hot_bounds(self, monkeypatch, T, n, H, one_hot):  # noqa: N803
        """Up to 1024 target rows and 2**26 one-hot elements run the one-hot sum. Larger
        inputs decline it. Both stay correct."""
        bounds = self._spy_one_hot_bound(monkeypatch)
        g = torch.Generator().manual_seed(0)
        index = torch.randint(0, T, (n, H), generator=g)
        src = torch.randn(n, H, generator=g)
        base = torch.randn(T, H, generator=g)
        ref = torch.scatter_add(base, 0, index, src)

        with track_neuron_ops():
            got = torch.scatter_add(base.to("neuron"), 0, index.to("neuron"), src.to("neuron"))
            assert_op_runs_on_neuron("aten::scatter_add")

        assert (T in bounds) == one_hot
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_scatter_add_dim0_one_hot_signed_zero_and_non_finite(self, monkeypatch):
        """On the dim-0 one-hot path, a cell that gets no value keeps -0.0, and an inf or a NaN
        changes only its own target cell."""
        bounds = self._spy_one_hot_bound(monkeypatch)
        T, n, H = 64, 24, 48  # noqa: N806
        g = torch.Generator().manual_seed(0)
        index = torch.randint(0, T // 2, (n, H), generator=g)
        src = torch.randn(n, H, generator=g)
        src[1, 2], src[3, 4], src[5, 6] = float("inf"), float("-inf"), float("nan")
        base = torch.full((T, H), -0.0)
        ref = torch.scatter_add(base, 0, index, src)

        got = torch.scatter_add(base.to("neuron"), 0, index.to("neuron"), src.to("neuron")).cpu()

        assert T in bounds
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4, equal_nan=True)
        assert torch.equal(got[T // 2 :].signbit(), ref[T // 2 :].signbit())

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    @assert_raises(RuntimeError)
    def test_scatter_add_dim0_one_hot_out_of_range(self):
        """An out-of-range index on the dim-0 one-hot path raises."""
        index = torch.randint(0, 64, (24, 48))
        index[5, 7] = 64
        torch.scatter_add(
            torch.zeros(64, 48).to("neuron"), 0, index.to("neuron"), torch.ones(24, 48).to("neuron")
        )

"""Test that scatter operation is properly registered with PyTorch dispatcher."""

import os
import re
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_does_not_run,
    assert_op_runs_on_neuron,
    assert_raises,
    track_neuron_ops,
)

# Test cases for both scatter and gather operations
SHAPE_TEST_CASES = [
    [(3, 4), 1, [[3, 2, 1, 0], [0, 1, 2, 3], [3, 2, 1, 0]], (3, 4), torch.float32],
    [(5, 5, 3), 2, [[[0, 1, 2]]], (1, 1, 3), torch.float32],
    [(3, 3), 0, [[0, 2, 1]], (1, 3), torch.float32],
    [(10,), 0, [3, 7, 1], (4,), torch.float32],
    [(10, 5), -1, [], (3, 0), torch.float32],  # Empty index tensor
]
DTYPE_TEST_CASES = []

for dtype in [torch.float16, torch.int32, torch.int64]:
    shape, dim, index, src_shape, float_dtype = SHAPE_TEST_CASES[0]
    DTYPE_TEST_CASES.append((shape, dim, index, src_shape, dtype))

# Additional test cases for scatter operations with scalar values
SCATTER_VALUE_TEST_CASES = [
    [(5, 5, 3), 2, [[[0, 1, 2]]], -2.5, torch.float32],
    [(3, 3), 0, [[0, 2, 1]], 10, torch.int32],
    [(10,), 0, [3, 7, 1], 42, torch.int64],
]

# Combined test cases for scatter (tensor + scalar)
SCATTER_TEST_CASES = SHAPE_TEST_CASES + DTYPE_TEST_CASES + SCATTER_VALUE_TEST_CASES


class TestScatterGatherRegistration:
    """Test scatter and gather operation registration and functionality."""

    @pytest.mark.parametrize("input_shape,dim,index,src_shape_or_value,dtype", SCATTER_TEST_CASES)
    def test_scatter_operation(self, input_shape, dim, index, src_shape_or_value, dtype):
        """Test that torch.scatter works with neuron tensors (both tensor and scalar src)."""
        # Create input tensor on neuron
        input_tensor = torch.zeros(input_shape, dtype=dtype).to("neuron")
        index_tensor = torch.tensor(index, dtype=torch.int64).to("neuron")

        # Handle both tensor and scalar src cases
        if isinstance(src_shape_or_value, tuple):  # Tensor case
            src_shape = src_shape_or_value
            if dtype in (torch.int32, torch.int64):
                src_tensor = torch.randint(-100, 100, src_shape, dtype=dtype).to("neuron")
            else:
                src_tensor = torch.rand(src_shape, dtype=dtype).to("neuron")
            src_cpu = src_tensor.clone().cpu()
        else:  # Scalar case
            src_tensor = src_shape_or_value
            src_cpu = src_shape_or_value

        # Perform scatter operation
        with track_neuron_ops():
            result = torch.scatter(input_tensor, dim, index_tensor, src_tensor)
            if isinstance(src_shape_or_value, tuple):
                assert_op_runs_on_neuron("scatter")
            else:
                assert_op_runs_on_neuron("scatter.value")

        # Verify operation ran by comparing with CPU equivalent
        input_cpu = torch.zeros(input_shape, dtype=dtype)
        index_cpu = torch.tensor(index, dtype=torch.int64)
        expected = torch.scatter(input_cpu, dim, index_cpu, src_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    def test_scatter_inplace_operation(self):
        """Test that Tensor.scatter_ inplace operation works with neuron tensors."""
        # Create input tensor on neuron
        input_tensor = torch.zeros(3, 4, dtype=torch.float32).to("neuron")
        index_tensor = torch.tensor([[0, 1, 2]], dtype=torch.int64).to("neuron")
        src_tensor = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32).to("neuron")

        # Perform inplace scatter operation
        with track_neuron_ops():
            input_tensor.scatter_(0, index_tensor, src_tensor)
            assert_op_runs_on_neuron("aten::scatter")

        # Verify operation ran by comparing with CPU equivalent
        input_cpu = torch.zeros(3, 4, dtype=torch.float32)
        index_cpu = index_tensor.clone().cpu()
        src_cpu = src_tensor.clone().cpu()
        input_cpu.scatter_(0, index_cpu, src_cpu)

        torch.testing.assert_close(input_tensor.cpu(), input_cpu)

    @pytest.mark.parametrize(
        "src_type,reduce_type",
        [
            ("value", "add"),
            ("tensor", "add"),
            ("value", "multiply"),
            ("tensor", "multiply"),
        ],
    )
    def test_scatter_reduce_operation(self, src_type, reduce_type):
        """Test that Tensor.scatter_ inplace add and multiply reduction."""
        # Create input tensor on neuron
        input_tensor = torch.ones(3, 4, dtype=torch.float32).to("neuron")
        index_tensor = torch.tensor(
            [[3, 2, 1, 0], [0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int64
        ).to("neuron")

        if src_type == "value":
            src = 5.0
            expected_op = "aten::scatter.value_reduce_out"
        else:
            src = torch.tensor(
                [[2.0, 3.0, 4.0, 1.0], [1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 1.0]],
                dtype=torch.float32,
            ).to("neuron")
            expected_op = "aten::scatter.reduce_out"

        # Perform inplace scatter operation with reduce
        with track_neuron_ops():
            input_tensor.scatter_(1, index_tensor, src, reduce=reduce_type)
            assert_op_runs_on_neuron(expected_op)

        # Verify operation ran by comparing with CPU equivalent
        input_cpu = torch.ones(3, 4, dtype=torch.float32)
        index_cpu = index_tensor.clone().cpu()
        src_cpu = src.clone().cpu() if isinstance(src, torch.Tensor) else src
        input_cpu.scatter_(1, index_cpu, src_cpu, reduce=reduce_type)

        torch.testing.assert_close(input_tensor.cpu(), input_cpu)

    @assert_raises(RuntimeError, match=r".*reduce argument must be*")
    def test_unsupported_scatter_reduce(self):
        """Test unsupported reduce arg for scatter."""
        # Create input tensor on neuron
        input_tensor = torch.ones(3, 4, dtype=torch.float32).to("neuron")
        index_tensor = torch.tensor(
            [[3, 2, 1, 0], [0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int64
        ).to("neuron")
        src = torch.tensor(
            [[2.0, 3.0, 4.0, 1.0], [1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 1.0]], dtype=torch.float32
        ).to("neuron")

        # Perform inplace scatter operation with reduce
        input_tensor.scatter_(1, index_tensor, src, reduce="mean")

    def test_scatter_invalid_index(self):
        """Test scatter with invalid index values to compare CPU vs neuron error handling."""
        print("\n=== Testing scatter with invalid index values ===")

        # Create test tensors with invalid index (out of bounds)
        input_shape = (3, 4)
        input_tensor_cpu = torch.zeros(input_shape, dtype=torch.float32, device="neuron")
        index_tensor_cpu = torch.tensor(
            [[0, 1, 5]], dtype=torch.int64, device="neuron"
        )  # index 5 is out of bounds for dim 1 (size 4)
        src_tensor_cpu = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device="neuron")

        # Test neuron behavior
        input_tensor_neuron = input_tensor_cpu.to("neuron")
        index_tensor_neuron = index_tensor_cpu.to("neuron")
        src_tensor_neuron = src_tensor_cpu.to("neuron")

        @assert_raises(
            RuntimeError, match=r".*index 5 is out of bounds for dimension 1 with size 4*"
        )
        def _test_invalid_index():
            torch.scatter(input_tensor_neuron, 1, index_tensor_neuron, src_tensor_neuron)

        _test_invalid_index()

    def test_scatter_dtype_mismatch(self):
        """Test scatter with integer value on float tensor."""
        input_tensor = torch.zeros(1, 2, dtype=torch.float32, device="neuron")
        index_tensor = torch.tensor([[0]], device="neuron")
        result = input_tensor.scatter_(1, index_tensor, 1)
        torch.testing.assert_close(result.cpu(), torch.tensor([[1.0, 0.0]]))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_scatter_scalar_dtype_conversion(self, dtype):
        """Test scatter with scalar value"""
        input_tensor = torch.zeros(3, 5, dtype=dtype, device="neuron")
        index = torch.tensor([[0, 1, 2, 0, 0]], dtype=torch.long, device="neuron")
        scalar_value = 1.0

        with track_neuron_ops():
            result = torch.scatter(input_tensor, 0, index, scalar_value)
            assert_op_runs_on_neuron("scatter.value")

        input_cpu = torch.zeros(3, 5, dtype=dtype)
        index_cpu = torch.tensor([[0, 1, 2, 0, 0]], dtype=torch.long)
        expected = torch.scatter(input_cpu, 0, index_cpu, scalar_value)

        torch.testing.assert_close(result.cpu(), expected)

    def test_gather_out_variant(self):
        """Test torch.gather with out parameter."""
        # Create input tensor with some values on neuron
        input_tensor = torch.rand(3, 4, dtype=torch.float32).to("neuron")
        index_tensor = torch.tensor([[0, 1, 2]], dtype=torch.int64).to("neuron")

        # Create output tensor
        out_tensor = torch.empty(1, 3, dtype=torch.float32).to("neuron")

        # Perform gather operation with out parameter
        with track_neuron_ops():
            result = torch.gather(input_tensor, 0, index_tensor, out=out_tensor)
            assert_op_runs_on_neuron("aten::gather.out")

        # Verify with CPU equivalent
        input_cpu = input_tensor.cpu()
        index_cpu = index_tensor.cpu()
        out_cpu = torch.empty(1, 3, dtype=torch.float32)
        expected = torch.gather(input_cpu, 0, index_cpu, out=out_cpu)

        torch.testing.assert_close(result.cpu(), expected)
        torch.testing.assert_close(out_tensor.cpu(), out_cpu)

    @pytest.mark.parametrize(
        "input_shape,dim,index,src_shape,dtype", SHAPE_TEST_CASES + DTYPE_TEST_CASES
    )
    def test_gather_operation(self, input_shape, dim, index, src_shape, dtype):
        """Test that torch.gather works with neuron tensors."""
        # Create input tensor with some values on neuron
        if dtype in (torch.int32, torch.int64):
            input_tensor = torch.randint(-100, 100, input_shape, dtype=dtype).to("neuron")
        else:
            input_tensor = torch.rand(input_shape, dtype=dtype).to("neuron")
        index_tensor = torch.tensor(index, dtype=torch.int64).to("neuron")

        # Perform gather operation
        with track_neuron_ops():
            result = torch.gather(input_tensor, dim, index_tensor)
            assert_op_runs_on_neuron("aten::gather")

        # Verify operation ran by comparing with CPU equivalent
        input_cpu = input_tensor.clone().cpu()
        index_cpu = index_tensor.clone().cpu()
        expected = torch.gather(input_cpu, dim, index_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    def test_gather_backward_direct_op_call(self):
        """Test torch.ops.gather_backward direct op call."""
        # Create test tensors
        grad_output = torch.randn(1, 3, dtype=torch.float32).to("neuron")
        input_tensor = torch.randn(3, 3, dtype=torch.float32).to("neuron")
        index_tensor = torch.tensor([[0, 2, 1]], dtype=torch.int32).to("neuron")

        # Direct op call
        with track_neuron_ops():
            result = torch.ops.aten.gather_backward(
                grad_output, input_tensor, 0, index_tensor, False
            )
            assert_op_runs_on_neuron("aten::scatter_add")

        # Verify with CPU equivalent
        grad_output_cpu = grad_output.cpu()
        input_cpu = input_tensor.cpu()
        index_cpu = index_tensor.cpu()
        expected = torch.ops.aten.gather_backward(grad_output_cpu, input_cpu, 0, index_cpu, False)

        torch.testing.assert_close(result.cpu(), expected)

    def test_gather_backward_with_empty_index_tensor(self):
        device = "neuron"
        dtype = torch.float32
        sparse_grad = False
        dim = -1
        input = torch.rand([10, 5], dtype=dtype, device=device, requires_grad=True)
        index = torch.randint(0, 2, [3, 0], dtype=torch.int64, device=device)
        res = torch.gather(input, dim, index, sparse_grad=sparse_grad)
        with track_neuron_ops():
            res.sum().backward()
            assert_op_runs_on_neuron("aten::scatter_add")

        grad = input.grad.to_dense() if sparse_grad else input.grad
        expected_grad = torch.zeros_like(input, requires_grad=False)
        torch.testing.assert_close(grad, expected_grad, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "shape,index_shape,dim,value",
        [
            ((0, 3), (1, 3), 0, 0),
            ((0,), (2,), 0, 0),
            ((2, 0), (2, 1), 1, 0),
            ((0, 3), (1, 3), 0, 2),
        ],
    )
    def test_gather_empty_input_raises_cpu_error(self, shape, index_shape, dim, value):
        """An empty gather axis makes every index out of bounds: raise CPU's error for
        the first index instead of failing to lower a zero-sized stablehlo.gather."""
        x = torch.ones(shape)
        index = torch.full(index_shape, value, dtype=torch.long)
        with pytest.raises(RuntimeError) as cpu_error:
            torch.gather(x, dim, index)
        with pytest.raises(RuntimeError, match=re.escape(str(cpu_error.value).splitlines()[0])):
            torch.gather(x.to("neuron"), dim, index.to("neuron"))

    def test_gather_backward_one_dim(self) -> None:
        import random

        device = "neuron"
        m = 2500
        elems = random.randint(10 * m, 20 * m)
        dim = 0
        src = torch.randn(m, device=device, requires_grad=True)
        idx = torch.randint(m, (elems,), device=device)
        res = torch.gather(src, dim, idx)
        weight = torch.rand_like(res, device=device) * 10**6
        res.backward(weight)
        assert src.grad is not None
        grad = src.grad.detach().clone()

        for _ in range(2):
            src.grad.data.zero_()
            res = torch.gather(src, dim, idx)
            res.backward(weight)
            torch.testing.assert_close(src.grad, grad, atol=0, rtol=0)

    def test_scatter_value_rank0_input(self):
        """Test torch_scatter_value with a 0-dim input tensor."""
        x = torch.tensor(5.0, device="neuron")
        index = torch.tensor(0, dtype=torch.int64, device="neuron")
        result = torch.scatter(x, 0, index, 1.0)
        expected = torch.scatter(torch.tensor(5.0), 0, torch.tensor(0, dtype=torch.int64), 1.0)
        torch.testing.assert_close(result.cpu(), expected)

    def test_scatter_src_rank0_input(self):
        """Test torch_scatter_src with a 0-dim input tensor."""
        x = torch.tensor(5.0, device="neuron")
        index = torch.tensor(0, dtype=torch.int64, device="neuron")
        src = torch.tensor(1.0, device="neuron")
        result = torch.scatter(x, 0, index, src)
        expected = torch.scatter(
            torch.tensor(5.0), 0, torch.tensor(0, dtype=torch.int64), torch.tensor(1.0)
        )
        torch.testing.assert_close(result.cpu(), expected)


class TestGatherPriorityImpl:
    """Test priority-based implementation for gather."""

    def test_gather_nki_kernel_runs_on_neuron(self):
        """Verify gather runs on Neuron for 2D tensors with dim=0."""
        input_neuron = torch.randn(3, 4, dtype=torch.float32, device="neuron")
        index_tensor = torch.tensor([0, 2], device="neuron")
        index_neuron = index_tensor.unsqueeze(1).expand(-1, 4)

        with torch.no_grad(), track_neuron_ops():
            result = torch.gather(input_neuron, 0, index_neuron)
            assert_op_runs_on_neuron("aten::gather")

        expected = torch.gather(input_neuron.cpu(), 0, index_neuron.cpu())
        torch.testing.assert_close(result.cpu(), expected)

    @patch("torch_neuronx.python_ops.gather.GatherNKIImpl.can_handle", return_value=False)
    def test_gather_xla_fallback(self, mocked_handle):
        """Verify XLA fallback when NKI can't handle the input"""
        input_cpu = torch.randn(3, 4, dtype=torch.float32)
        index_cpu = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 0]])

        result_cpu = torch.gather(input_cpu, 0, index_cpu)

        input_neuron = input_cpu.clone().to("neuron")
        index_neuron = index_cpu.to("neuron")

        with track_neuron_ops():
            result_neuron = torch.gather(input_neuron, 0, index_neuron)
            assert_op_runs_on_neuron("aten::gather")

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)


def _rope_gather_args(device, positions, width=16, dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    cache = torch.randn(64, 16, generator=g).to(dtype).to(device)
    b, s = positions.shape
    x = cache[None, :, None, :].expand(b, -1, -1, -1)
    return x, 1, positions.to(device).view(b, s, 1, 1).expand(b, s, 1, width)


def _row_gather_args(device, n=70, w=33, index_dtype=torch.int64, dtype=torch.float32):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(50, 33, generator=g) * 10).to(dtype).to(device)
    index = torch.randint(0, 50, (n,), generator=g, dtype=index_dtype).to(device)
    return x, 0, index.view(-1, 1).expand(-1, w)


def _with_dim(args, dim):
    x, _, index = args
    return x, dim, index


def _mixed_gather_args(device):
    # x is broadcast on dim 2, where the index varies. The index is broadcast on dim 0.
    g = torch.Generator().manual_seed(2)
    x = torch.randn(4, 30, 1, generator=g).to(device).expand(4, 30, 5)
    index = torch.randint(0, 30, (7, 5), generator=g).to(device)
    return x, 1, index[None].expand(4, -1, -1)


def _dense_gather_args(device):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(20, 30, generator=g).to(device)
    return x, 0, torch.randint(0, 20, (15, 30), generator=g).to(device)


def _broadcast_input_dense_index_args(device):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 30, 8, generator=g).to(device).expand(3, 30, 8)
    return x, 1, torch.randint(0, 30, (3, 10, 8), generator=g).to(device)


def _varying_input_and_index_args(device):
    # The index is broadcast on dim 0, but x and the index both vary on dim 2.
    g = torch.Generator().manual_seed(5)
    x = torch.randn(3, 30, 8, generator=g).to(device)
    index = torch.randint(0, 30, (10, 8), generator=g).to(device)
    return x, 1, index[None].expand(3, -1, -1)


def _bcast_order_gather_args(device):
    # The output of this row lookup is not contiguous before the final copy.
    g = torch.Generator().manual_seed(7)
    x = torch.randn(7, 3, 1, generator=g).to(device).expand(7, 3, 4)
    index = torch.randint(0, 7, (3, 1, 4), generator=g).to(device)
    return x, 0, index.expand(3, 3, 4)


_POSITIONS = torch.randint(0, 64, (3, 64), generator=torch.Generator().manual_seed(6))

ROW_LOOKUP_CASES = {
    "rope_int64": lambda dev: _rope_gather_args(dev, _POSITIONS),
    "rope_int32": lambda dev: _rope_gather_args(dev, _POSITIONS.to(torch.int32)),
    "rope_bf16": lambda dev: _rope_gather_args(dev, _POSITIONS, dtype=torch.bfloat16),
    "rope_narrow_index": lambda dev: _rope_gather_args(dev, _POSITIONS[:, :20], width=10),
    "rows_2d": _row_gather_args,
    "rows_2d_narrow_width": lambda dev: _row_gather_args(dev, n=20, w=7),
    "rows_2d_int32_index": lambda dev: _row_gather_args(dev, index_dtype=torch.int32),
    "rows_2d_int32_values": lambda dev: _row_gather_args(dev, dtype=torch.int32),
    "rows_2d_float16": lambda dev: _row_gather_args(dev, dtype=torch.float16),
    "rows_2d_bool": lambda dev: _row_gather_args(dev, dtype=torch.bool),
    "mixed_broadcast": _mixed_gather_args,
    "rows_2d_negative_dim": lambda dev: _with_dim(_row_gather_args(dev, n=9), -2),
    "index_broadcast_before_input_broadcast": _bcast_order_gather_args,
}

ELEMENT_GATHER_CASES = {
    "dense": _dense_gather_args,
    "broadcast_input_dense_index": _broadcast_input_dense_index_args,
    "varying_input_and_index": _varying_input_and_index_args,
    "rows_2d_contiguous_index": lambda dev: (
        _row_gather_args(dev)[:2] + (_row_gather_args(dev)[2].contiguous(),)
    ),
}


class _RecordRowDecision:
    def __init__(self):
        from torch_neuronx.python_ops.torch_mlir.ops import indexing

        self._fn = indexing._gather_index_bcast_dims
        self.results = []

    def __call__(self, *args):
        result = self._fn(*args)
        self.results.append(result)
        return result


class TestGatherRowLookup:
    """Test the row-lookup path for gather with a broadcast index."""

    def _run(self, make_args, out=False):
        from torch_neuronx.python_ops.torch_mlir.ops import indexing

        x, dim, index = make_args("neuron")
        x_cpu, _, index_cpu = make_args("cpu")
        # CPU gather gives wrong values for a 2-D int32 index with stride 0.
        expected = torch.gather(x_cpu, dim, index_cpu.contiguous())
        recorder = _RecordRowDecision()
        with (
            patch.object(indexing, "_gather_index_bcast_dims", recorder),
            track_neuron_ops(),
        ):
            if out:
                result = torch.empty(index.shape, dtype=x.dtype, device="neuron")
                torch.gather(x, dim, index, out=result)
            else:
                result = torch.gather(x, dim, index)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::gather.out" if out else "aten::gather")
            # Only torch.gather runs a row lookup as eager index_select.
            if not out and any(d is not None for d in recorder.results):
                assert_op_runs_on_neuron("aten::index_select")
            else:
                assert_op_does_not_run("aten::index_select")
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
        assert result.stride() == expected.stride()
        return recorder.results

    @pytest.mark.parametrize("case", list(ROW_LOOKUP_CASES))
    def test_row_lookup_matches_cpu(self, case):
        decisions = self._run(ROW_LOOKUP_CASES[case])
        assert decisions and all(d is not None for d in decisions), decisions

    @pytest.mark.parametrize("case", list(ELEMENT_GATHER_CASES))
    def test_element_gather_keeps_general_path(self, case):
        decisions = self._run(ELEMENT_GATHER_CASES[case])
        assert all(d is None for d in decisions), decisions

    @pytest.mark.parametrize("width", [16, 32, 64, 96, 128, 256, 512])
    def test_row_lookup_width_scan(self, width):
        positions = _POSITIONS[:2]
        cache = torch.randn(64, width, generator=torch.Generator().manual_seed(7))

        def make_args(dev):
            x = cache.to(dev)[None, :, None, :].expand(2, -1, -1, -1)
            return x, 1, positions.to(dev).view(2, 64, 1, 1).expand(2, 64, 1, width)

        decisions = self._run(make_args)
        assert decisions == [(3,)], decisions

    def test_out_variant_keeps_general_path(self):
        decisions = self._run(lambda dev: _row_gather_args(dev, n=21, w=13), out=True)
        assert decisions == [], decisions

    def test_cache_separates_broadcast_and_dense_index(self):
        x = torch.randn(40, 16, device="neuron")
        rows = torch.randint(0, 40, (25,), device="neuron")
        broadcast_index = rows.view(-1, 1).expand(-1, 16)
        dense_index = torch.randint(0, 40, (25, 16), device="neuron")
        for _ in range(2):
            for index in (broadcast_index, dense_index, broadcast_index.contiguous()):
                expected = torch.gather(x.cpu(), 0, index.cpu())
                torch.testing.assert_close(torch.gather(x, 0, index).cpu(), expected)

    @pytest.mark.parametrize("dim", [2, -3])
    def test_row_lookup_out_of_range_dim_raises(self, dim):
        x, _, index = _row_gather_args("neuron", n=11)
        with pytest.raises(IndexError):
            torch.gather(x, dim, index)

    def test_row_lookup_grad_and_forward_ad(self):
        from torch.autograd import forward_ad

        x_cpu, dim, index_cpu = _row_gather_args("cpu", n=20, w=7)
        _, _, index = _row_gather_args("neuron", n=20, w=7)
        grad_out = torch.randn(index.shape)
        tangent = torch.randn(x_cpu.shape)
        results = []
        for device, idx in (("cpu", index_cpu.contiguous()), ("neuron", index)):
            x = x_cpu.clone().to(device).requires_grad_()
            out = torch.gather(x, dim, idx)
            assert out.grad_fn.name() == "GatherBackward0"
            out.backward(grad_out.to(device))
            with forward_ad.dual_level():
                dual = forward_ad.make_dual(x_cpu.to(device), tangent.to(device))
                jvp = forward_ad.unpack_dual(torch.gather(dual, dim, idx)).tangent
            results.append((out.detach().cpu(), x.grad.cpu(), jvp.cpu()))
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_row_lookup_backward(self):
        positions = _POSITIONS[:, :32]
        cache_cpu = torch.randn(64, 16, requires_grad=True)
        cache = cache_cpu.detach().to("neuron").requires_grad_()
        weight = torch.randn(3, 32, 1, 16)
        for c, device in ((cache_cpu, "cpu"), (cache, "neuron")):
            x = c[None, :, None, :].expand(3, -1, -1, -1)
            index = positions.to(device).view(3, 32, 1, 1).expand(3, 32, 1, 16)
            (torch.gather(x, 1, index) * weight.to(device)).sum().backward()
        torch.testing.assert_close(cache.grad.cpu(), cache_cpu.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "make_args,expected",
    [
        (lambda: _rope_gather_args("cpu", _POSITIONS), (3,)),
        (lambda: _row_gather_args("cpu"), (1,)),
        (lambda: _mixed_gather_args("cpu"), (0,)),
        (lambda: _dense_gather_args("cpu"), None),
        (lambda: _broadcast_input_dense_index_args("cpu"), None),
        (lambda: _varying_input_and_index_args("cpu"), None),
        (lambda: (torch.randn(4, 5), 1, torch.zeros(4, 5, dtype=torch.long)[:, :1]), None),
        (lambda: (torch.randn(5), 0, torch.zeros(3, dtype=torch.long)), None),
        (lambda: _with_dim(_row_gather_args("cpu"), 2), None),
        (lambda: _with_dim(_row_gather_args("cpu"), -3), None),
        (lambda: (torch.randn(4, 5), 0, torch.zeros(0, 5, dtype=torch.long)), None),
        (
            lambda: (
                torch.randn(4, 5, dtype=torch.cfloat),
                0,
                torch.zeros(3, 5).long()[:, :1].expand(3, 5),
            ),
            None,
        ),
    ],
)
def test_gather_index_bcast_dims(make_args, expected):
    from torch_neuronx.python_ops.torch_mlir.ops.indexing import _gather_index_bcast_dims

    x, dim, index = make_args()
    assert _gather_index_bcast_dims(x, dim, index) == expected


@pytest.mark.parametrize("case", list(ROW_LOOKUP_CASES))
def test_gather_rows_fn_matches_gather_on_cpu(case):
    from torch_neuronx.python_ops.torch_mlir.ops.indexing import (
        _gather_index_bcast_dims,
        _gather_rows_fn,
    )

    x, dim, index = ROW_LOOKUP_CASES[case]("cpu")
    bcast = _gather_index_bcast_dims(x, dim, index)
    result = _gather_rows_fn(x, dim, index, bcast)
    expected = torch.gather(x, dim, index.contiguous())
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert result.stride() == expected.stride()


class TestScatterReduceDtypeMismatch:
    """Regression tests for scatter(..., reduce='add'|'multiply') when src
    does not match self.dtype.

    Upstream scatter-with-reduce silently casts src to self.dtype, but the
    Neuron fallback decomposes to scatter_add / scatter+multiply, which both
    enforce self.dtype == src.dtype at the meta level. The fix in
    torch_scatter_src_fn casts src to x.dtype before dispatching. These cases
    reproduce the 7 previously-xfailing tests (integer/bool self with a
    Python-float scalar src, and float16 self with reduce='multiply').
    """

    @pytest.mark.parametrize(
        "reduce,self_dtype",
        [
            ("add", torch.int8),  # reproduces test_comprehensive_scatter_neuron_int8 and friends
            ("add", torch.bool),  # reproduces test_non_standard_bool_values_scatter_neuron_bool
            ("multiply", torch.float16),  # reproduces test_scatter__reductions_neuron_float16
        ],
    )
    def test_scatter_reduce_scalar_src_mismatched_dtype(self, reduce, self_dtype):
        """Python-float scalar src whose implicit dtype does not match self.dtype."""
        base = torch.ones((3, 4), dtype=self_dtype, device="neuron")
        idx = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.int64, device="neuron")
        scalar_src = 2.5  # Python float, deliberately not matching self_dtype

        actual = base.clone().scatter_(0, idx, scalar_src, reduce=reduce)
        expected = base.cpu().clone().scatter_(0, idx.cpu(), scalar_src, reduce=reduce)

        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("reduce", ["add", "multiply"])
    def test_scatter_reduce_tensor_src_matching_dtype(self, reduce):
        """Tensor src whose dtype matches self.dtype.

        This is the only tensor-src reduce path reachable from the Python API;
        upstream PyTorch rejects mismatched-dtype tensor src at dispatch time.
        Kept as a guardrail alongside the scalar-src cases above.
        """
        base = torch.ones((3, 4), dtype=torch.float16, device="neuron")
        idx = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.int64, device="neuron")
        src = torch.full(idx.shape, 2.0, dtype=torch.float16, device="neuron")

        actual = base.clone().scatter_(0, idx, src, reduce=reduce)
        expected = base.cpu().clone().scatter_(0, idx.cpu(), src.cpu(), reduce=reduce)

        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)


# (input_shape, index_shape): a 0-d input with a 1-d index, the reverse, and 0-d/0-d.
RANK_MISMATCH_CASES = [((), (1,)), ((2,), ()), ((), ())]


class TestGatherScatterEdgeCases:
    """Cases PyTorch accepts but torch-mlir rejects: a 0-d input with a 1-d index (or
    the reverse), and zero-sized operands."""

    @pytest.mark.parametrize("input_shape,index_shape", RANK_MISMATCH_CASES)
    def test_gather_rank_mismatch(self, input_shape, index_shape):
        x = torch.randn(input_shape)
        index = torch.zeros(index_shape, dtype=torch.int64)
        expected = torch.gather(x, 0, index)
        with track_neuron_ops():
            result = torch.gather(x.to("neuron"), 0, index.to("neuron"))
            assert_op_runs_on_neuron("aten::gather")
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("input_shape,index_shape", RANK_MISMATCH_CASES)
    @pytest.mark.parametrize(
        "op,tracked_op",
        [
            ("scatter", "aten::scatter"),
            ("scatter_value", "aten::scatter"),
            ("scatter_add", "aten::scatter_add"),
            ("scatter_reduce_add", "aten::scatter"),
            ("scatter_reduce_multiply", "aten::scatter"),
        ],
    )
    def test_scatter_rank_mismatch(self, input_shape, index_shape, op, tracked_op):
        x = torch.randn(input_shape)
        index = torch.zeros(index_shape, dtype=torch.int64)
        src = 3.0 if op == "scatter_value" else torch.randn(index_shape)
        kwargs = {"reduce": op.split("_")[-1]} if op.startswith("scatter_reduce") else {}
        fn = torch.scatter_add if op == "scatter_add" else torch.scatter
        expected = fn(x, 0, index, src, **kwargs)
        src_neuron = src if op == "scatter_value" else src.to("neuron")
        with track_neuron_ops():
            result = fn(x.to("neuron"), 0, index.to("neuron"), src_neuron, **kwargs)
            assert_op_runs_on_neuron(tracked_op)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize(
        "fn", [torch.scatter, torch.scatter_add], ids=["scatter", "scatter_add"]
    )
    def test_scatter_rank_mismatch_in_src(self, fn):
        """A 0-d input and index with a 1-d src: CPU treats all three as rank 1."""
        x, index, src = torch.tensor(1.0), torch.tensor(0), torch.tensor([5.0, 6.0])
        expected = fn(x, 0, index, src)
        with track_neuron_ops():
            result = fn(x.to("neuron"), 0, index.to("neuron"), src.to("neuron"))
            assert_op_runs_on_neuron("aten::" + fn.__name__)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("input_shape,index_shape", RANK_MISMATCH_CASES)
    @pytest.mark.parametrize("op", ["gather", "scatter", "scatter_add"])
    def test_rank_mismatch_out(self, input_shape, index_shape, op):
        """The reshaped result must land in the caller's out= buffer."""
        x = torch.randn(input_shape)
        index = torch.zeros(index_shape, dtype=torch.int64)
        src = torch.randn(index_shape)
        fn = getattr(torch, op)
        args = (x, 0, index) if op == "gather" else (x, 0, index, src)
        out_shape = index_shape if op == "gather" else input_shape
        expected = torch.empty(out_shape)
        fn(*args, out=expected)
        out = torch.empty(out_shape, device="neuron")
        result = fn(*(a.to("neuron") if isinstance(a, torch.Tensor) else a for a in args), out=out)
        assert result.shape == out_shape
        torch.testing.assert_close(out.cpu(), expected)

    def test_gather_backward_0d_input(self):
        """gather's backward is scatter_add on the 0-d input."""
        index = torch.tensor([0])
        x_cpu = torch.randn((), requires_grad=True)
        x_neuron = x_cpu.detach().to("neuron").requires_grad_()
        torch.gather(x_cpu, 0, index).sum().backward()
        torch.gather(x_neuron, 0, index.to("neuron")).sum().backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad)

    @pytest.mark.parametrize(
        "input_shape,index_shape,dim",
        [((0,), (0,), 0), ((2, 4, 0), (2, 4, 0), 2), ((3, 4, 5), (3, 0, 5), 1)],
    )
    def test_gather_zero_sized(self, input_shape, index_shape, dim):
        """A zero-sized gather result needs no compile; stablehlo.gather cannot
        infer a type for it."""
        x = torch.randn(input_shape)
        index = torch.zeros(index_shape, dtype=torch.int64)
        expected = torch.gather(x, dim, index)
        with track_neuron_ops():
            result = torch.gather(x.to("neuron"), dim, index.to("neuron"))
            assert_op_runs_on_neuron("aten::gather")
        assert result.device.type == "neuron"
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        out = torch.empty(index_shape, device="neuron")
        torch.gather(x.to("neuron"), dim, index.to("neuron"), out=out)
        assert out.shape == expected.shape


def _t(shape, dtype=torch.float32):
    return torch.ones(shape, dtype=dtype)


def _i(shape):
    return torch.zeros(shape, dtype=torch.long)


# The lifted forms: at least one 0-d operand, which the lowering treats as rank 1.
_LIFTED_FORMS = {
    "scatter_src_0d_0d_1d": lambda d: (torch.scatter, (_t(()), d, _i(()), _t((1,))), {}),
    "scatter_src_1d_0d_1d": lambda d: (torch.scatter, (_t((1,)), d, _i(()), _t((1,))), {}),
    "scatter_src_0d_1d_1d": lambda d: (torch.scatter, (_t(()), d, _i((1,)), _t((1,))), {}),
    "scatter_src_reduce_add": lambda d: (
        torch.scatter,
        (_t(()), d, _i(()), _t((1,))),
        {"reduce": "add"},
    ),
    "gather_0d_1d": lambda d: (torch.gather, (_t(()), d, _i((1,))), {}),
    "gather_1d_0d": lambda d: (torch.gather, (_t((1,)), d, _i(())), {}),
    "scatter_add_0d_0d_1d": lambda d: (torch.scatter_add, (_t(()), d, _i(()), _t((1,))), {}),
    "scatter_add_1d_0d_0d": lambda d: (torch.scatter_add, (_t((1,)), d, _i(()), _t(())), {}),
    "scatter_value_0d_1d": lambda d: (torch.scatter, (_t(()), d, _i((1,)), 2.0), {}),
    "scatter_value_1d_0d": lambda d: (torch.scatter, (_t((1,)), d, _i(()), 2.0), {}),
}


class TestLiftedScalarOperandDim:
    @pytest.mark.parametrize("dim", [1, -2, 2])
    @pytest.mark.parametrize("form", list(_LIFTED_FORMS))
    def test_out_of_range_dim_raises_cpu_error(self, form, dim):
        """Lifting 0-d operands to rank 1 must not accept a dim CPU rejects."""
        op, args, kwargs = _LIFTED_FORMS[form](dim)
        with pytest.raises(IndexError) as cpu_error:
            op(*args, **kwargs)
        neuron_args = [a.to("neuron") if isinstance(a, torch.Tensor) else a for a in args]
        with pytest.raises(IndexError, match=re.escape(str(cpu_error.value).splitlines()[0])):
            op(*neuron_args, **kwargs)


def _bits(t):
    t = t.detach().cpu()
    if t.is_floating_point():
        return t.view(
            {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
        )
    return t


class _Recorder:
    def __init__(self, fn):
        self._fn = fn
        self.results = []

    def __call__(self, *args, **kwargs):
        result = self._fn(*args, **kwargs)
        self.results.append(result)
        return result


class TestLastDimOneHotScatter:
    """A scatter of a scalar along a narrow last dim runs as a one-hot select."""

    @pytest.mark.parametrize(
        "dtype,value",
        [
            (torch.bool, True),
            (torch.float32, -0.0),
            (torch.bfloat16, 2.5),
            (torch.float16, float("nan")),
            (torch.int32, 7),
            (torch.int64, -3),
            (torch.int8, -5),
            (torch.uint8, 200),
            (torch.int16, 2.7),
            (torch.float32, 3),
        ],
    )
    @pytest.mark.parametrize("variant", ["inplace", "functional", "out_transposed"])
    def test_scatter_value_matches_cpu(self, dtype, value, variant):
        """Duplicate indices write the same value, and the other elements keep their bits."""
        g = torch.Generator().manual_seed(0)
        base = (torch.randn(96, 64, generator=g) * 10).abs().to(dtype)
        if dtype == torch.bool:
            base = torch.rand(96, 64, generator=g) < 0.5
        if dtype.is_floating_point:
            base[:, ::7] = -0.0
            base[3, :3] = torch.tensor([float("nan"), float("inf"), float("-inf")])
        index = torch.randint(0, 64, (96, 12), generator=g)
        # Build the expected bits with integer ops. On an aarch64 host, CPU scatter_ changes
        # the bits of a NaN that it does not write.
        written = torch.zeros(base.shape, dtype=torch.bool).scatter_(-1, index, True)
        expected = torch.where(written, _bits(torch.full((), value, dtype=dtype)), _bits(base))
        x, index_n = base.to("neuron"), index.to("neuron")
        with track_neuron_ops():
            if variant == "inplace":
                result = x.scatter_(-1, index_n, value)
            elif variant == "functional":
                result = torch.scatter(x, 1, index_n, value)
            else:
                result = torch.empty(64, 96, dtype=dtype, device="neuron").t()
                torch.scatter(x, -1, index_n, value, out=result)
            assert_op_runs_on_neuron("aten::scatter")
        assert torch.equal(_bits(result), expected)

    @pytest.mark.parametrize(
        "x_shape,k",
        [((4, 512, 128), 8), ((4, 512, 64), 6), ((2048, 32), 4), ((50,), 20), ((8, 3), 9)],
    )
    @pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
    def test_scatter_value_shapes(self, x_shape, k, index_dtype):
        g = torch.Generator().manual_seed(1)
        index = torch.randint(0, x_shape[-1], (*x_shape[:-1], k), generator=g).to(index_dtype)
        expected = torch.zeros(x_shape, dtype=torch.bool).scatter_(-1, index, True)
        result = torch.zeros(x_shape, dtype=torch.bool, device="neuron")
        result.scatter_(-1, index.to("neuron"), True)
        assert torch.equal(result.cpu(), expected)

    def test_router_pattern(self):
        """The eager MoE router: top-k ids, the routing mask and the score gather, with backward."""
        g = torch.Generator().manual_seed(1)
        scores_cpu = torch.rand(4, 256, 128, generator=g).requires_grad_()
        grad = torch.randn(4, 256, 8, generator=g)
        scores = scores_cpu.detach().to("neuron").requires_grad_()
        results = []
        for x, gr in ((scores_cpu, grad), (scores, grad.to("neuron"))):
            ids = torch.topk(x, 8, dim=-1).indices
            mask = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)
            picked = x.gather(-1, ids)
            picked.backward(gr)
            results.append((mask, picked, x.grad))
        for device_t, cpu_t in zip(results[1], results[0], strict=True):
            assert torch.equal(_bits(device_t), _bits(cpu_t))

    def test_scatter_value_backward(self):
        """The backward of a scalar scatter is a scalar scatter of 0 into the gradient."""
        g = torch.Generator().manual_seed(3)
        x_cpu = torch.randn(64, 128, generator=g).requires_grad_()
        index = torch.randint(0, 128, (64, 8), generator=g)
        grad = torch.randn(64, 128, generator=g)
        torch.scatter(x_cpu, -1, index, 2.0).backward(grad)
        x = x_cpu.detach().to("neuron").requires_grad_()
        with track_neuron_ops():
            torch.scatter(x, -1, index.to("neuron"), 2.0).backward(grad.to("neuron"))
            assert_op_runs_on_neuron("aten::scatter")
        assert torch.equal(_bits(x.grad), _bits(x_cpu.grad))

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    @pytest.mark.parametrize("value", [64, -1, -65])
    def test_scatter_value_out_of_bounds_raises(self, value):
        x = torch.zeros(32, 64, device="neuron")
        index = torch.randint(0, 64, (32, 4))
        index[5, 2] = value
        with pytest.raises(RuntimeError, match="out of bounds for dimension"):
            x.scatter_(-1, index.to("neuron"), 1.0).cpu()

    @pytest.mark.parametrize(
        "x_shape,index_shape,dim,dtype,one_hot",
        [
            ((64, 128), (64, 8), -1, torch.bool, True),
            ((64, 128), (64, 8), 1, torch.int64, True),
            ((16, 256), (16, 2), -1, torch.bool, True),
            ((16, 257), (16, 2), -1, torch.bool, False),
            ((32768, 256), (32768, 8), -1, torch.bool, True),
            ((32769, 256), (32769, 8), -1, torch.bool, False),
            ((64, 128), (8, 128), 0, torch.bool, False),
            ((64, 128), (32, 8), -1, torch.bool, False),
            ((128,), (), 0, torch.bool, False),
        ],
    )
    def test_path_choice_at_size_limits(self, x_shape, index_shape, dim, dtype, one_hot):
        """Each gate, at and just past its limit, on device; the recorder shows which path ran."""
        from torch_neuronx.python_ops import one_hot_reduce
        from torch_neuronx.python_ops.compilation import hlo_cache

        g = torch.Generator().manual_seed(2)
        index = torch.randint(0, x_shape[dim], index_shape, generator=g)
        x = (torch.randn(x_shape, generator=g) * 100).to(dtype)
        if dtype == torch.bool:
            x = torch.rand(x_shape, generator=g) < 0.5
        expected = x.clone().scatter_(dim, index, 1)
        recorder = _Recorder(one_hot_reduce.plan)
        with (
            patch.object(hlo_cache, "_enabled", False),
            patch.object(one_hot_reduce, "plan", recorder),
        ):
            result = x.to("neuron").scatter_(dim, index.to("neuron"), 1)
            torch.neuron.synchronize()
        forms = [r is one_hot_reduce.Form.LAST_DIM for r in recorder.results]
        assert forms and all(f == one_hot for f in forms), recorder.results
        assert torch.equal(_bits(result), _bits(expected))

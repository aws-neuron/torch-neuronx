import sys

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops


def slice_tensor(t, dim, start, end, step):
    """Helper to slice tensor along a dimension."""
    slices = [slice(None)] * t.dim()
    slices[dim] = slice(start, end, step)
    return t[tuple(slices)]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestSliceBackward:
    """Test cases for slice_backward operation"""

    @pytest.mark.parametrize(
        "input_sizes,dim,start,end,step",
        [
            ((4, 4), 0, 0, 2, 1),  # Basic slice on dim 0
            ((4, 4), 1, 1, 3, 1),  # Basic slice on dim 1
            ((8,), 0, 2, 6, 1),  # 1D tensor
            ((2, 3, 4), 2, 0, 2, 1),  # 3D tensor
            ((4, 4), 0, 0, 4, 2),  # Slice with step > 1
        ],
    )
    def test_slice_backward_basic(self, input_sizes, dim, start, end, step):
        """Test slice_backward with various configurations."""
        with track_neuron_ops():
            # Create input tensor that requires grad
            x_cpu = torch.randn(input_sizes, requires_grad=True)
            x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

            # Forward slice
            sliced_cpu = slice_tensor(x_cpu, dim, start, end, step)
            sliced_neuron = slice_tensor(x_neuron, dim, start, end, step)

            # Create gradient for backward
            grad_output = torch.randn_like(sliced_cpu)
            grad_output_neuron = grad_output.to("neuron")

            # Backward
            sliced_cpu.backward(grad_output)
            sliced_neuron.backward(grad_output_neuron)

            # Compare gradients
            torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)
            assert_op_runs_on_neuron("aten::slice_backward")

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_slice_backward_dtypes(self, dtype):
        """Test slice_backward with different dtypes."""
        with track_neuron_ops():
            x_cpu = torch.randn(4, 4, dtype=dtype, requires_grad=True)
            x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

            sliced_cpu = x_cpu[0:2, :]
            sliced_neuron = x_neuron[0:2, :]

            grad_output = torch.randn_like(sliced_cpu)
            grad_output_neuron = grad_output.to("neuron")

            sliced_cpu.backward(grad_output)
            sliced_neuron.backward(grad_output_neuron)

            torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-2, atol=1e-2)
            assert_op_runs_on_neuron("aten::slice_backward")

    def test_slice_backward_negative_indices(self):
        """Test slice_backward with negative indices."""
        with track_neuron_ops():
            x_cpu = torch.randn(4, 4, requires_grad=True)
            x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

            # Slice with negative end index (equivalent to end=3)
            sliced_cpu = x_cpu[:, 1:-1]
            sliced_neuron = x_neuron[:, 1:-1]

            grad_output = torch.randn_like(sliced_cpu)
            grad_output_neuron = grad_output.to("neuron")

            sliced_cpu.backward(grad_output)
            sliced_neuron.backward(grad_output_neuron)

            torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_slice_backward_full_slice(self):
        """Test slice_backward when slicing entire dimension."""
        with track_neuron_ops():
            x_cpu = torch.randn(4, 4, requires_grad=True)
            x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

            # Full slice (no-op effectively)
            sliced_cpu = x_cpu[:, :]
            sliced_neuron = x_neuron[:, :]

            grad_output = torch.randn_like(sliced_cpu)
            grad_output_neuron = grad_output.to("neuron")

            sliced_cpu.backward(grad_output)
            sliced_neuron.backward(grad_output_neuron)

            torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "grad_shape,input_sizes,dim,start,end,step",
        [
            ((4, 720), [4, 1440], -1, 0, 1440, 2),
            ((4, 720), [4, 1440], -1, 1, sys.maxsize, 2),
            ((3, 5), [3, 15], 1, 2, 100, 3),
            ((3, 4), [3, 15], 1, 2, 12, 3),
            ((2, 7), [2, 7], 1, -9, sys.maxsize, 1),
            ((1, 3, 4), [5, 3, 4], 0, 4, 9, 2),
            ((0, 3), [5, 3], 0, 4, 2, 2),
            ((2, 0, 4), [2, 0, 4], 1, 0, 9, 2),
            ((1, 2), [1, 2], 0, -1, 1, 4),
            ((256, 8), [256, 32], 1, 3, 32, 4),
            ((4, 1), [4, 1440], -1, 3, sys.maxsize, 10**7),
        ],
    )
    def test_slice_backward_direct(self, grad_shape, input_sizes, dim, start, end, step):
        """Call the op directly. Cover clamped, empty, uneven, and strided slices."""
        grad_cpu = torch.randn(grad_shape)
        expected = torch.ops.aten.slice_backward.default(
            grad_cpu, input_sizes, dim, start, end, step
        )
        with track_neuron_ops():
            actual = torch.ops.aten.slice_backward.default(
                grad_cpu.to("neuron"), input_sizes, dim, start, end, step
            )
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::slice_backward")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64, torch.bool],
    )
    @pytest.mark.parametrize("step", [1, 2])
    def test_slice_backward_direct_dtypes(self, dtype, step):
        grad_cpu = (torch.randn(6, 16 // step) * 8).to(dtype)
        expected = torch.ops.aten.slice_backward.default(grad_cpu, [6, 20], 1, 1, 17, step)
        with track_neuron_ops():
            actual = torch.ops.aten.slice_backward.default(
                grad_cpu.to("neuron"), [6, 20], 1, 1, 17, step
            )
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::slice_backward")
        assert actual.dtype == dtype
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_slice_backward_non_contiguous_grad(self):
        grad_cpu = torch.randn(9, 4).t()
        expected = torch.ops.aten.slice_backward.default(grad_cpu, [4, 18], 1, 0, 18, 2)
        with track_neuron_ops():
            actual = torch.ops.aten.slice_backward.default(
                grad_cpu.to("neuron"), [4, 18], 1, 0, 18, 2
            )
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::slice_backward")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

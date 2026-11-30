import os
import random
import re

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_did_not_run_on_neuron,
    assert_op_runs_on_neuron,
    track_neuron_ops,
)


def _compiled_cat_ranks(debug_dir):
    cat_ranks, slice_ranks = [], []
    for meta in debug_dir.glob("neuronx-cc/*/metadata.txt"):
        if "aten::cat" not in meta.read_text():
            continue
        mlir = (meta.parent / "module.mlir").read_text()
        pattern = r"stablehlo\.(concatenate|slice) [^(]*\(tensor<([0-9x]+)x[a-z]"
        for op, dims in re.findall(pattern, mlir):
            (cat_ranks if op == "concatenate" else slice_ranks).append(dims.count("x") + 1)
    return cat_ranks, slice_ranks


class TestConcat:
    def test_concat_two_tensors(self):
        """Test concat of two tensors"""

        device = "neuron"
        input1 = torch.ones((3, 3))
        input2 = torch.zeros((3, 3))

        out_cpu = torch.concat((input1, input2), 1)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device), input2.to(device)), 1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_with_mixed_empty_tensor(self):
        """Test concat empty 1D tensor with 2D tensor"""

        device = "neuron"
        empty_1d = torch.empty((0,))
        tensor_2d = torch.randn((2, 3))

        out_cpu = torch.concat((empty_1d, tensor_2d), 0)

        with track_neuron_ops():
            out_neuron = torch.concat((empty_1d.to(device), tensor_2d.to(device)), 0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_with_2d_empty_tensors(self):
        """Test concat with 2D tensors that have zero elements (numel=0)"""

        device = "neuron"
        tensor1 = torch.randn((11, 2), device=device)
        tensor2 = torch.randn((11, 1), device=device)
        empty_2d = torch.empty((11, 0), device=device)

        out_cpu = torch.concat((tensor1.cpu(), tensor2.cpu(), empty_2d.cpu()), dim=1)

        with track_neuron_ops():
            out_neuron = torch.concat((tensor1, tensor2, empty_2d), dim=1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == (11, 3)

    def test_concat_with_one_empty_tensor(self):
        """Test concat of empty tensors"""

        device = "neuron"
        input1 = torch.empty(0)
        input2 = torch.empty(0)
        input3 = torch.empty(0)

        out_cpu = torch.concat((input1, input2, input3), 0)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device), input2.to(device), input3.to(device)), 0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    @pytest.mark.xfail(
        reason="xfail to unblock pipeline, will fix in a separate CR. also this one is non-deterministic"  # noqa 501
    )
    def test_concat_with_3d_tensors_with_negative_dim(self):
        """Test concat of 3D tensors with negative dimension"""

        device = "neuron"
        input1 = torch.ones((3, 3, 3))
        input2 = torch.zeros((3, 3, 2))
        input3 = torch.full((3, 3, 1), 2)  # tensor of twos
        # previously used empty but that can potentially lead to NaN values if
        # that mem loc has a NaN from before

        out_cpu = torch.concat((input1, input2, input3), -1)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device), input2.to(device), input3.to(device)), -1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_with_one_tensor_not_on_device(self):
        """Test concat with one tensor not on device
        - CPU fallback when one tensor is not on the device"""

        device = "neuron"
        input1 = torch.ones((3, 3, 3))
        input2 = torch.zeros((3, 3, 2))
        input3 = torch.full((3, 3, 1), 2)  # tensor of twos
        # previously used empty but that can potentially lead to NaN values if
        # that mem loc has a NaN from before

        # Clear any previous tracking
        torch_neuronx.clear_op_tracking()

        # Should raise RuntimeError for non-scalar cross-device operation
        with pytest.raises(RuntimeError, match="is on cpu device, expected neuron"):
            torch.concat((input1.to(device), input2.to(device), input3), -1)

    def test_concat_with_multiple_mixed_empty_tensors(self):
        """Test concat with multiple empty and non-empty tensors mixed together

        Validates that empty 1D tensors are filtered out correctly while
        preserving non-empty tensors
        """
        device = "neuron"
        empty1 = torch.empty((0,))
        tensor1 = torch.randn((2, 3))
        empty2 = torch.empty((0,))
        tensor2 = torch.randn((3, 3))
        empty3 = torch.empty((0,))

        out_cpu = torch.concat((empty1, tensor1, empty2, tensor2, empty3), 0)

        with track_neuron_ops():
            out_neuron = torch.concat(
                (
                    empty1.to(device),
                    tensor1.to(device),
                    empty2.to(device),
                    tensor2.to(device),
                    empty3.to(device),
                ),
                0,
            )
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == (5, 3)  # 2 + 3 rows

    def test_concat_with_different_dtypes(self):
        """Test concat of tensors with different dtypes - verifies dtype promotion"""

        device = "neuron"
        input1 = torch.ones((3, 3, 3), dtype=torch.float32)
        input2 = torch.full((3, 3, 2), 2, dtype=torch.int32)  # 2s as int32
        input3 = torch.full((3, 3, 1), 3.0, dtype=torch.float16)  # 3s as float16

        out_cpu = torch.concat((input1, input2, input3), -1)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device), input2.to(device), input3.to(device)), -1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        # Verify dtype promotion: float32 + int32 + float16 -> float32
        assert out_neuron.dtype == out_cpu.dtype
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == (3, 3, 6)

    def test_concat_different_lengths_along_concat_dim(self):
        """Test concat of tensors with different sizes along concat dimension"""

        device = "neuron"
        input1 = torch.ones((3, 5))  # 5 elements
        input2 = torch.zeros((3, 3))  # 3 elements
        input3 = torch.full((3, 2), 0.5)  # 2 elements

        out_cpu = torch.concat((input1, input2, input3), dim=1)

        with track_neuron_ops():
            out_neuron = torch.concat(
                (input1.to(device), input2.to(device), input3.to(device)), dim=1
            )
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == (3, 10)  # 5 + 3 + 2

    def test_concat_with_out_parameter(self):
        """Test concat with pre-allocated output tensor

        NEW: Tests the out parameter handling with dtype casting
        """
        device = "neuron"
        input1 = torch.ones((3, 3), device=device)
        input2 = torch.zeros((3, 3), device=device)

        # Pre-allocate output
        out = torch.empty((3, 6), device=device)

        out_cpu = torch.concat((input1.cpu(), input2.cpu()), 1)

        with track_neuron_ops():
            result = torch.concat((input1, input2), 1, out=out)
            assert_op_runs_on_neuron("aten::cat")

        assert result is out  # Should return the same tensor
        torch.testing.assert_close(result.cpu(), out_cpu)

    def test_concat_with_out_dtype_mismatch(self):
        """Test concat with out parameter having different dtype

        NEW: Tests that tensors are cast to out.dtype when out is provided
        """
        device = "neuron"
        input1 = torch.ones((3, 3), dtype=torch.float32, device=device)
        input2 = torch.zeros((3, 3), dtype=torch.float32, device=device)

        # Pre-allocate output with different dtype
        out = torch.empty((3, 6), dtype=torch.float16, device=device)

        with track_neuron_ops():
            result = torch.concat((input1, input2), 1, out=out)
            assert_op_runs_on_neuron("aten::cat")

        assert result.dtype == torch.float16
        assert result is out

    def test_concat_single_tensor_with_out_functional(self):
        """Single-input cat.out must populate and return the requested output tensor."""
        input_cpu = torch.arange(100, dtype=torch.float32)
        input_neuron = input_cpu.to("neuron")
        out = torch.empty_like(input_neuron)

        result = torch.concat((input_neuron,), dim=0, out=out)

        assert result is out
        torch.testing.assert_close(result.cpu(), input_cpu)

    @pytest.mark.xfail(
        condition=os.environ.get("NEURON_LAUNCH_BLOCKING") == "1"
        or os.environ.get("TORCH_NEURONX_MLIR_ATEN_OPS") == "1",
        reason="Need to update the op logging for sync mode for short-circuited tests",
    )
    def test_concat_single_tensor(self):
        """Test concat with single tensor short-circuits to copy operation

        Verifies that aten::copy_ runs on Neuron instead of aten::cat
        """
        device = "neuron"
        input1 = torch.randn((3, 5))

        out_cpu = torch.concat((input1,), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device),), dim=0)
            assert_op_runs_on_neuron("aten::copy_")
            assert_op_did_not_run_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_requires_grad_propagation(self):
        """Test that requires_grad is True if ANY input has requires_grad=True"""
        device = "neuron"
        t1 = torch.ones((3, 3), device=device, requires_grad=False)
        t2 = torch.ones((3, 3), device=device, requires_grad=True)  # Only this one
        t3 = torch.ones((3, 3), device=device, requires_grad=False)

        result = torch.concat((t1, t2, t3), dim=1)
        assert result.requires_grad

    @pytest.mark.xfail(
        condition=os.environ.get("NEURON_LAUNCH_BLOCKING") == "1"
        or os.environ.get("TORCH_NEURONX_MLIR_ATEN_OPS") == "1",
        reason="Need to update the op logging for sync mode for short-circuited tests",
    )
    def test_concat_single_tensor_no_out(self):
        """Test concat with single tensor without out parameter short-circuits to copy

        Verifies that aten::copy_ runs on Neuron instead of aten::cat
        """
        device = "neuron"
        input1 = torch.randn((100,))

        # clear any lingering ops from execution list
        torch_neuronx.clear_op_tracking()

        out_cpu = torch.concat((input1,), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((input1.to(device),), dim=0)
            assert_op_runs_on_neuron("aten::copy_")
            assert_op_did_not_run_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == (100,)

    @pytest.mark.xfail(
        condition=os.environ.get("NEURON_LAUNCH_BLOCKING") == "1"
        or os.environ.get("TORCH_NEURONX_MLIR_ATEN_OPS") == "1",
        reason="Need to update the op logging for sync mode for short-circuited tests",
    )
    def test_concat_single_tensor_with_out(self):
        """Test concat with single tensor and out parameter short-circuits to copy

        FSDP use case: verifies that aten::copy_ runs on Neuron instead of aten::cat
        """
        device = "neuron"
        input1 = torch.randn((100,), device=device)
        out = torch.empty((100,), device=device)

        out_cpu = torch.concat((input1.cpu(),), dim=0)

        with track_neuron_ops():
            result = torch.concat((input1,), dim=0, out=out)
            assert_op_runs_on_neuron("aten::copy_")
            assert_op_did_not_run_on_neuron("aten::cat")

        assert result is out
        torch.testing.assert_close(result.cpu(), out_cpu)

    def test_concat_four_tensors_same_dtype(self):
        """Test concatenating 4 tensors with same dtype"""

        device = "neuron"
        t1 = torch.ones(64, device=device)
        t2 = torch.ones(16, device=device)
        t3 = torch.ones(64, device=device)
        t4 = torch.ones(4, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu(), t4.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3, t4), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == torch.Size([148])
        assert out_neuron.dtype == torch.float32

    def test_concat_four_tensors_float32(self):
        """Test concatenating 4 float32 tensors"""

        device = "neuron"
        t1 = torch.randn(64, dtype=torch.float32, device=device)
        t2 = torch.randn(16, dtype=torch.float32, device=device)
        t3 = torch.randn(64, dtype=torch.float32, device=device)
        t4 = torch.randn(4, dtype=torch.float32, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu(), t4.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3, t4), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == torch.Size([148])
        assert out_neuron.dtype == torch.float32

    def test_concat_mixed_precision_float16_float32(self):
        """Test dtype promotion with float16 and float32"""

        device = "neuron"
        t1 = torch.ones(10, dtype=torch.float16, device=device)
        t2 = torch.ones(10, dtype=torch.float32, device=device)
        t3 = torch.ones(10, dtype=torch.float16, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == torch.Size([30])

    def test_concat_many_tensors_float16_float32(self):
        """Test concatenating 10 tensors with alternating float16/float32"""

        device = "neuron"
        tensors = []
        for i in range(10):
            dtype = torch.float32 if i % 2 == 0 else torch.float16
            tensors.append(torch.ones(5, dtype=dtype, device=device))

        tensors_cpu = [t.cpu() for t in tensors]
        out_cpu = torch.concat(tensors_cpu, dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat(tensors, dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == torch.Size([50])

    def test_concat_four_tensors_float64(self):
        """Test concatenating 4 float64 tensors"""

        device = "neuron"
        t1 = torch.randn(64, dtype=torch.float64, device=device)
        t2 = torch.randn(16, dtype=torch.float64, device=device)
        t3 = torch.randn(64, dtype=torch.float64, device=device)
        t4 = torch.randn(4, dtype=torch.float64, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu(), t4.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3, t4), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == torch.Size([148])
        assert out_neuron.dtype == torch.float64

    def test_concat_mixed_precision_float32_float64(self):
        """Test dtype promotion with float32 and float64"""

        device = "neuron"
        t1 = torch.ones(10, dtype=torch.float32, device=device)
        t2 = torch.ones(10, dtype=torch.float64, device=device)
        t3 = torch.ones(10, dtype=torch.float32, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float64
        assert out_neuron.shape == torch.Size([30])

    def test_concat_many_tensors_float32_float64(self):
        """Test concatenating 10 tensors with alternating float32/float64"""

        device = "neuron"
        tensors = []
        for i in range(10):
            dtype = torch.float64 if i % 2 == 0 else torch.float32
            tensors.append(torch.ones(5, dtype=dtype, device=device))

        tensors_cpu = [t.cpu() for t in tensors]
        out_cpu = torch.concat(tensors_cpu, dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat(tensors, dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float64
        assert out_neuron.shape == torch.Size([50])

    def test_concat_bfloat16_promotion(self):
        """Test dtype promotion with bfloat16"""

        device = "neuron"
        t1 = torch.ones(8, dtype=torch.bfloat16, device=device)
        t2 = torch.ones(8, dtype=torch.float32, device=device)
        t3 = torch.ones(8, dtype=torch.bfloat16, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == torch.Size([24])

    def test_concat_2d_tensors_mixed_dtype(self):
        """Test dtype promotion with 2D tensors"""

        device = "neuron"
        t1 = torch.ones(16, 4, dtype=torch.float32, device=device)
        t2 = torch.ones(16, 4, dtype=torch.float16, device=device)
        t3 = torch.ones(4, 4, dtype=torch.float32, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == torch.Size([36, 4])

    def test_concat_three_different_dtypes(self):
        """Test concatenating 3 tensors with different dtypes"""

        device = "neuron"
        t1 = torch.ones(5, dtype=torch.float16, device=device)
        t2 = torch.ones(5, dtype=torch.float32, device=device)
        t3 = torch.ones(5, dtype=torch.bfloat16, device=device)

        out_cpu = torch.concat((t1.cpu(), t2.cpu(), t3.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, t2, t3), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == out_cpu.dtype
        assert out_neuron.shape == torch.Size([15])

    @pytest.mark.xfail(
        condition=os.environ.get("NEURON_LAUNCH_BLOCKING") == "1"
        or os.environ.get("TORCH_NEURONX_MLIR_ATEN_OPS") == "1",
        reason="Need to update the op logging for sync mode for short-circuited tests",
    )
    def test_concat_single_tensor_float32(self):
        """Test single float32 tensor concatenation"""

        device = "neuron"
        t1 = torch.randn(100, dtype=torch.float32, device=device)

        out_cpu = torch.concat((t1.cpu(),), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1,), dim=0)
            assert_op_runs_on_neuron("aten::copy_")
            assert_op_did_not_run_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.dtype == torch.float32
        assert out_neuron.shape == torch.Size([100])

    def test_concat_empty_tensors_filtered_with_dtype_promotion(self):
        """Test that empty tensors are filtered before dtype promotion"""

        device = "neuron"
        t1 = torch.ones(10, dtype=torch.float32, device=device)
        empty1 = torch.empty(0, dtype=torch.float16, device=device)
        t2 = torch.ones(5, dtype=torch.float16, device=device)
        empty2 = torch.empty(0, dtype=torch.float32, device=device)

        out_cpu = torch.concat((t1.cpu(), empty1.cpu(), t2.cpu(), empty2.cpu()), dim=0)

        with track_neuron_ops():
            out_neuron = torch.concat((t1, empty1, t2, empty2), dim=0)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)
        assert out_neuron.shape == torch.Size([15])
        assert out_neuron.dtype == torch.float32

    def test_concat_rotary_embedding(self):
        """Test concat for rotary embeddings with non-contiguous inputs"""

        device = "neuron"
        x = torch.randn(1, 2048, 8, 128)
        x_neuron = x.to(device)

        # Split and concat on CPU
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        out_cpu = torch.cat((-x2, x1), dim=-1)

        with track_neuron_ops():
            x1_neuron = x_neuron[..., : x_neuron.shape[-1] // 2]
            x2_neuron = x_neuron[..., x_neuron.shape[-1] // 2 :]
            out_neuron = torch.cat((-x2_neuron, x1_neuron), dim=-1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_rotary_embedding_transpose(self):
        """Test concat for rotary embeddings with non-contiguous transposed inputs"""

        device = "neuron"
        x = torch.randn(1, 8, 2048, 128)
        x_neuron = x.to(device)
        x_neuron = x_neuron.transpose(1, 2)
        x = x.transpose(1, 2)

        # Split and concat on CPU
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        out_cpu = torch.cat((-x2, x1), dim=-1)

        with track_neuron_ops():
            x1_neuron = x_neuron[..., : x_neuron.shape[-1] // 2]
            x2_neuron = x_neuron[..., x_neuron.shape[-1] // 2 :]
            out_neuron = torch.cat((-x2_neuron, x1_neuron), dim=-1)
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_rotary_embedding_mul(self):
        """Test concat for rotary embeddings with transposed inputs followed by matmul"""

        device = "neuron"
        x = torch.randn(1, 8, 2048, 128)
        cos = torch.randn(1, 2048, 1, 128)
        sin = torch.randn(1, 2048, 1, 128)
        x_neuron = x.to(device)
        cos_neuron = cos.to(device)
        sin_neuron = sin.to(device)

        x_neuron = x_neuron.transpose(1, 2)
        x = x.transpose(1, 2)

        # Split and concat on CPU
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        cat = torch.cat((-x2, x1), dim=-1)
        out_cpu = x * cos
        out_cpu += cat * sin

        with track_neuron_ops():
            x1_neuron = x_neuron[..., : x_neuron.shape[-1] // 2]
            x2_neuron = x_neuron[..., x_neuron.shape[-1] // 2 :]
            cat_neuron = torch.cat((-x2_neuron, x1_neuron), dim=-1)
            out_neuron = x_neuron * cos_neuron
            out_neuron += cat_neuron * sin_neuron
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    @pytest.mark.parametrize(
        "shape, dtype",
        [
            ((4, 256, 2, 64), torch.float32),
            ((4, 256, 4, 64), torch.float32),
            ((4, 256, 2, 128), torch.bfloat16),
            ((8, 64, 2, 128), torch.bfloat16),
            ((4, 256, 2, 64), torch.int32),
        ],
    )
    @pytest.mark.parametrize("sign", [-1, 1])
    def test_concat_rotate_half_small_rows(self, shape, dtype, sign):
        """Test the rotate_half concat of slice views with 256-512 byte rows."""
        x = (torch.randn(shape) * 8).to(dtype)
        half = shape[-1] // 2
        out_cpu = torch.cat((sign * x[..., half:], x[..., :half]), dim=-1)
        x_neuron = x.to("neuron")

        with track_neuron_ops():
            out_neuron = torch.cat((sign * x_neuron[..., half:], x_neuron[..., :half]), dim=-1)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("use_out", [False, True])
    def test_concat_two_slices_of_one_tensor_small_rows(self, dtype, use_out):
        """Test a cat of two last-dim slices of one tensor with 256 byte rows."""
        x = torch.randn(4, 256, 2, 256 // dtype.itemsize, dtype=dtype)
        half = x.shape[-1] // 2
        out_cpu = torch.cat((x[..., half:], x[..., :half]), dim=-1)
        x_neuron = x.to("neuron")

        with track_neuron_ops():
            if use_out:
                out_neuron = torch.empty_like(x_neuron)
                torch.cat((x_neuron[..., half:], x_neuron[..., :half]), dim=-1, out=out_neuron)
            else:
                out_neuron = torch.cat((x_neuron[..., half:], x_neuron[..., :half]), dim=-1)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    @pytest.mark.parametrize(
        "shape, dim",
        [((64, 4, 6, 8), 2), ((4, 16, 2, 2, 64), -1), ((4, 16, 8, 64), -1), ((4, 16, 2, 32), -1)],
        ids=["dim2", "rank5", "1KiB_rows", "128B_rows"],
    )
    def test_concat_slices_outside_small_row_gate(self, shape, dim):
        """Test a cat of slice views that keeps the rank-4 or rank-5 form."""
        x = torch.randn(shape)
        half = shape[dim] // 2
        out_cpu = torch.cat((x.narrow(dim, half, half), x.narrow(dim, 0, half)), dim)
        x_neuron = x.to("neuron")

        with track_neuron_ops():
            out_neuron = torch.cat(
                (x_neuron.narrow(dim, half, half), x_neuron.narrow(dim, 0, half)), dim
            )
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::cat")

        torch.testing.assert_close(out_neuron.cpu(), out_cpu)

    def test_concat_all_empty_2d_tensors_preserve_shape(self):
        """Test cat with all-empty multi-dimensional tensors preserves correct shape.

        Regression: torch_cat returned torch.empty(0) (shape [0]) instead of
        the correct concatenated shape [0, 4096] when all inputs were empty.
        """
        device = "neuron"
        a = torch.randn(0, 2048, device=device)
        b = torch.randn(0, 2048, device=device)

        out_cpu = torch.cat([a.cpu(), b.cpu()], dim=-1)
        out_neuron = torch.cat([a, b], dim=-1)

        assert (
            out_neuron.shape == out_cpu.shape
        ), f"Expected shape {out_cpu.shape}, got {out_neuron.shape}"
        assert out_neuron.shape == torch.Size([0, 4096])

    def test_concat_all_empty_2d_dim0(self):
        """Test cat along dim=0 with all-empty 2D tensors."""
        device = "neuron"
        a = torch.randn(0, 2048, device=device)
        b = torch.randn(0, 2048, device=device)

        out_cpu = torch.cat([a.cpu(), b.cpu()], dim=0)
        out_neuron = torch.cat([a, b], dim=0)

        assert out_neuron.shape == out_cpu.shape
        assert out_neuron.shape == torch.Size([0, 2048])

    def test_chunk_backward_with_empty_tensors(self):
        """Test backward through chunk/split on empty tensors.

        Regression: SplitBackward0 internally calls cat to concatenate gradients.
        With empty tensors, cat produced wrong shape [0] instead of [0, 4096],
        causing 'got [0] but expected shape compatible with [0, 4096]' error.
        """
        device = "neuron"
        x = torch.randn(0, 4096, device=device, requires_grad=True)
        y1, y2 = torch.chunk(x, 2, dim=-1)
        (y1.sum() + y2.sum()).backward()
        assert x.grad.shape == x.shape, f"Expected grad shape {x.shape}, got {x.grad.shape}"

    def test_silu_gate_backward_with_empty_tensors(self):
        """Test full MoE-style SwiGLU backward with empty expert batch."""
        device = "neuron"
        x = torch.randn(0, 4096, device=device, requires_grad=True)
        y1, y2 = torch.chunk(x, 2, dim=-1)
        loss = (torch.nn.functional.silu(y1) * y2).sum()
        loss.backward()
        assert x.grad.shape == x.shape, f"Expected grad shape {x.shape}, got {x.grad.shape}"

        # CPU reference
        x_cpu = torch.randn(0, 4096, requires_grad=True)
        y1_cpu, y2_cpu = torch.chunk(x_cpu, 2, dim=-1)
        (torch.nn.functional.silu(y1_cpu) * y2_cpu).sum().backward()
        assert x_cpu.grad.shape == x.grad.shape

    @pytest.mark.parametrize("inputs", ["tensors", "slices", "slices_out"])
    @pytest.mark.parametrize(
        "lead, widths, dtype, dim, cat_rank, slice_ranks",
        [
            ((4,), [32, 32], torch.float32, -1, 3, {3}),
            ((4,), [64, 64], torch.float32, -1, 3, {3}),
            ((4,), [64, 64], torch.bfloat16, 3, 3, {3}),
            ((4,), [128, 128], torch.bfloat16, -1, 3, {3}),
            ((4,), [32, 48, 64], torch.float32, -1, 3, {3}),
            ((4,), [31, 31], torch.float32, -1, 4, {4}),
            ((4,), [65, 65], torch.float32, -1, 4, {4}),
            ((4,), [129, 129], torch.bfloat16, -1, 4, {4}),
            ((4,), [32, 128], torch.float32, -1, 4, {3, 4}),
            ((4,), [16, 16], torch.float32, -1, 4, {4}),
            ((4,), [32, 32], torch.float32, 2, 4, {3}),
            ((4,), [32, 32], torch.float32, 0, 4, {3}),
            ((2, 4), [32, 32], torch.float32, -1, 5, {5}),
        ],
        ids=[
            "fp32_256B",
            "fp32_512B",
            "bf16_256B",
            "bf16_512B",
            "3_inputs",
            "fp32_248B",
            "fp32_520B",
            "bf16_516B",
            "one_1KiB_row",
            "128B_rows",
            "dim2",
            "dim0",
            "rank5",
        ],
    )
    def test_cat_small_rows_compiled_rank(
        self, monkeypatch, tmp_path, inputs, lead, widths, dtype, dim, cat_rank, slice_ranks
    ):
        """Test that only a last-dim rank-4 cat with 256-512 byte rows compiles at rank 3."""
        # cat is not on the dynamic-NKI allowlist, so this keeps it on the static path.
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "1")
        monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", str(tmp_path))
        monkeypatch.setenv("TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "1")
        # A fresh row count, so the graph compiles in this process and is dumped.
        shape = (*lead, random.randrange(1 << 8, 1 << 14), 2)
        if dim not in (-1, len(shape)):
            widths = widths[:1] * 2
        base = torch.randn(*shape, sum(widths)).to(dtype)
        starts = [sum(widths[:i]) for i in range(len(widths))]
        views = list(zip(starts, widths, strict=True))[::-1]
        base_neuron = base.to("neuron")
        if inputs == "tensors":
            parts = [base.narrow(-1, s, w).contiguous() for s, w in views]
            parts_neuron = [p.to("neuron") for p in parts]
        else:
            parts = [base.narrow(-1, s, w) for s, w in views]
            parts_neuron = [base_neuron.narrow(-1, s, w) for s, w in views]
        expected = torch.cat(parts, dim)

        if inputs == "slices_out":
            out = torch.empty(expected.shape, dtype=dtype, device="neuron")
            torch.cat(parts_neuron, dim, out=out)
        else:
            out = torch.cat(parts_neuron, dim)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

        cat_ranks, compiled_slice_ranks = _compiled_cat_ranks(tmp_path)
        assert cat_ranks == [cat_rank], cat_ranks
        if inputs != "tensors":
            assert set(compiled_slice_ranks) == slice_ranks, compiled_slice_ranks

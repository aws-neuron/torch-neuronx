# ruff: noqa: N806

"""
Unit tests for neuron_dynamo_backend decompositions module
"""

import itertools
import math
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch._decomp import decomposition_table

from torch_neuronx import _sdpa_math
from torch_neuronx.neuron_dynamo_backend import decompositions


class TestTupleHelper:
    """Test _tuple helper function"""

    @pytest.mark.parametrize(
        "x,ndim,expected",
        [
            # int input
            (1, 2, (1, 1)),
            (3, 3, (3, 3, 3)),
            (0, 1, (0,)),
            # tuple exact length
            ((1, 2), 2, (1, 2)),
            ((1, 2, 3), 3, (1, 2, 3)),
            # tuple shorter than ndim - repeats last element
            ((1,), 2, (1, 1)),
            ((1,), 3, (1, 1, 1)),
            ((1, 2), 4, (1, 2, 2, 2)),
            # tuple longer than ndim - keeps original
            ((1, 2, 3), 2, (1, 2, 3)),
            # empty tuple/list
            ((), 2, (0, 0)),
            ([], 3, (0, 0, 0)),
            # list input
            ([1, 2], 2, (1, 2)),
            ([1], 2, (1, 1)),
        ],
    )
    def test_tuple(self, x, ndim, expected):
        """Test _tuple converts input to tuple of length ndim"""
        assert decompositions._tuple(x, ndim) == expected


class TestDecompositionTable:
    """Test decomposition table functionality"""

    def test_neuron_decompositions_contains_expected_entries(self):
        """Test that neuron_decompositions contains expected entries"""
        # Check that it's a dictionary
        assert isinstance(decompositions.neuron_decompositions, dict)

        # Check that specific ops are in the table
        assert torch.ops.aten.as_strided.default in decompositions.neuron_decompositions
        assert torch.ops.aten.scalar_tensor.default in decompositions.neuron_decompositions
        assert torch.ops.aten.index_copy.default in decompositions.neuron_decompositions
        assert torch.ops.aten.native_batch_norm.default in decompositions.neuron_decompositions
        assert (
            torch.ops.aten._native_batch_norm_legit.default in decompositions.neuron_decompositions
        )
        assert (
            torch.ops.aten._native_batch_norm_legit_functional.default
            in decompositions.neuron_decompositions
        )
        assert (
            torch.ops.aten._native_batch_norm_legit_no_training.default
            in decompositions.neuron_decompositions
        )

        # Verify the functions are callable
        assert callable(decompositions.neuron_decompositions[torch.ops.aten.as_strided.default])
        assert callable(decompositions.neuron_decompositions[torch.ops.aten.scalar_tensor.default])

    def test_get_decomposition_table_selective(self):
        """Test selective decomposition table includes only specified ops"""
        decomp_table = decompositions.get_decomposition_table()

        # Should contain our custom decompositions
        assert torch.ops.aten.as_strided.default in decomp_table

        # Should be the same as neuron_decompositions
        assert decomp_table is decompositions.neuron_decompositions

    def test_take_custom_decomposition_registered(self):
        """take uses the custom static-shape decomposition and is not shadowed.

        A py_impl at Autograd / CompositeImplicitAutograd would resolve above
        __torch_dispatch__ and make the table entry dead, so check the op is
        clean and the table points at our function."""
        assert torch.ops.aten.take.default in decompositions.neuron_decompositions
        assert callable(decompositions.neuron_decompositions[torch.ops.aten.take.default])
        packet = torch.ops.aten.take
        for overload in packet.overloads():
            keys = [str(k) for k in getattr(packet, overload).py_kernels]
            assert "Autograd" not in keys
            assert "CompositeImplicitAutograd" not in keys

    def test_bmm_dtype_decomposition_registered(self):
        """bmm.dtype decomp is registered."""
        assert torch.ops.aten.bmm.dtype in decompositions.neuron_decompositions
        assert callable(decompositions.neuron_decompositions[torch.ops.aten.bmm.dtype])

    def test_cross_entropy_compile_decompositions_registered(self):
        """The compile table lowers cross_entropy_loss and its backward to the chunked kernels."""
        table = decompositions.get_compile_decomposition_table()
        assert (
            table[torch.ops.aten.cross_entropy_loss.default]
            is decompositions._cross_entropy_loss_decomp
        )
        assert (
            table[torch.ops.aten.cross_entropy_loss_backward.default]
            is decompositions._cross_entropy_loss_backward_decomp
        )
        assert (
            table[torch.ops.nki_kernels.bounds_check_mask.default]
            is decompositions._bounds_check_mask_decomp
        )

    def test_flex_sinks_compile_decompositions_registered(self):
        """The compile table lowers the flex_attention sinks ops to the attention kernels."""
        from torch_neuronx.neuron_dynamo_backend.fx.passes import flex_attention_sinks as fs

        table = decompositions.get_compile_decomposition_table()
        assert table[fs.FLEX_SINKS_FWD] is fs.flex_sinks_fwd_decomp
        assert table[fs.FLEX_SINKS_BWD] is fs.flex_sinks_bwd_decomp

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.aminmax.default,
            torch.ops.aten.cumprod.default,
            torch.ops.aten.diag_embed.default,
            torch.ops.aten.hardtanh_backward.default,
            torch.ops.aten.binary_cross_entropy_backward.default,
            torch.ops.aten.nll_loss2d_forward.default,
            torch.ops.aten.max_unpool2d.default,
            torch.ops.aten.unfold_copy.default,
            torch.ops.aten.split_with_sizes_copy.default,
            torch.ops.aten.unbind_copy.int,
            torch.ops.aten.unbind_copy.int_out,
            torch.ops.aten._adaptive_avg_pool2d.default,
            # Upsample forward ops covered by PyTorch builtins.
            # Registering the functional packet registers .default and .vec.
            # NOTE: the linear family (bilinear2d/linear1d/trilinear3d) is NOT
            # here — those builtins are wrong on Neuron and are replaced by
            # custom decompositions (see TestUpsampleLinearFamilyDecomposition).
            torch.ops.aten.upsample_nearest2d.default,
            torch.ops.aten.upsample_nearest2d.vec,
            torch.ops.aten._upsample_nearest_exact2d.default,
            torch.ops.aten._upsample_nearest_exact2d.vec,
            torch.ops.aten.upsample_bicubic2d.default,
        ],
    )
    def test_pytorch_builtin_decompositions_registered(self, op):
        """The PyTorch built-in decomps pulled in via get_decompositions([...])
        are present in the Neuron table."""
        assert op in decompositions.neuron_decompositions

    def test_bmm_dtype_out_fake_registered(self):
        """bmm.dtype_out has a fake/meta impl so Dynamo's get_fake_value can
        trace it instead of falling back to a real (device) kernel. Exercising
        the op on meta tensors must not raise NotImplementedError."""
        self_t = torch.empty(4, 8, 16, device="meta")
        mat2 = torch.empty(4, 16, 8, device="meta")
        out = torch.empty(4, 8, 8, device="meta")
        res = torch.ops.aten.bmm.dtype_out(self_t, mat2, torch.float32, out=out)
        assert tuple(res.shape) == (4, 8, 8)
        assert res.device.type == "meta"

    def test_adaptive_avg_pool3d_backward_out_fake_registered(self):
        """_adaptive_avg_pool3d_backward.out has a fake/meta impl so Dynamo can
        trace it. The upstream meta kernel is broken for this overload and
        raises a TypeError, so exercising the op on meta tensors must not raise."""
        grad_output = torch.empty(1, 1, 2, 2, 2, device="meta")
        self_t = torch.empty(1, 1, 4, 4, 4, device="meta")
        out = torch.empty(1, 1, 4, 4, 4, device="meta")
        res = torch.ops.aten._adaptive_avg_pool3d_backward.out(grad_output, self_t, out=out)
        assert tuple(res.shape) == (1, 1, 4, 4, 4)
        assert res.device.type == "meta"


class TestCustomAsStridedDecomposition:
    """Test custom as_strided decomposition"""

    def test_as_strided_basic_functionality(self):
        """Test basic as_strided decomposition functionality"""
        # Create a simple test tensor
        input_tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)

        # Test as_strided operation
        size = (2, 3)
        stride = (4, 1)  # Skip every 4 elements for first dim, contiguous for second
        storage_offset = 0

        result = decompositions.as_strided(input_tensor, size, stride, storage_offset)

        # Verify output shape
        assert result.shape == size

        # Compare with PyTorch's as_strided
        expected = torch.as_strided(input_tensor, size, stride, storage_offset)
        torch.testing.assert_close(result, expected)

    def test_as_strided_with_offset(self):
        """Test as_strided decomposition with storage offset"""
        input_tensor = torch.arange(12, dtype=torch.float32)

        size = (3, 2)
        stride = (2, 1)
        storage_offset = 1

        result = decompositions.as_strided(input_tensor, size, stride, storage_offset)

        expected = torch.as_strided(input_tensor, size, stride, storage_offset)
        torch.testing.assert_close(result, expected)

    def test_as_strided_multidimensional(self):
        """Test as_strided with complex multidimensional striding"""
        input_tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

        size = (2, 2, 2)
        stride = (12, 4, 2)  # Original strides: (12, 4, 1), skip every other element in last dim
        storage_offset = 0

        result = decompositions.as_strided(input_tensor, size, stride, storage_offset)

        expected = torch.as_strided(input_tensor, size, stride, storage_offset)
        torch.testing.assert_close(result, expected)


class TestIndexCopyDecomposition:
    """Exhaustive tests for index_copy decomposition"""

    # Parameterized tests for dtype/shape combinations
    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.float64,
            torch.float16,
            torch.bfloat16,
            torch.int32,
            torch.int64,
            torch.int16,
            torch.int8,
        ],
    )
    def test_index_copy_dtypes(self, dtype):
        """Test index_copy with various dtypes"""
        input_tensor = torch.zeros(4, 3, dtype=dtype)
        index = torch.tensor([0, 2])
        source = torch.ones(2, 3, dtype=dtype)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "shape,dim,idx_size",
        [
            ((5,), 0, 3),  # 1D
            ((4, 3), 0, 2),  # 2D dim0
            ((4, 3), 1, 2),  # 2D dim1
            ((2, 4, 3), 0, 1),  # 3D dim0
            ((2, 4, 3), 1, 2),  # 3D dim1
            ((2, 4, 3), 2, 2),  # 3D dim2
            ((2, 3, 4, 5), 0, 1),  # 4D dim0
            ((2, 3, 4, 5), 1, 2),  # 4D dim1
            ((2, 3, 4, 5), 2, 2),  # 4D dim2
            ((2, 3, 4, 5), 3, 3),  # 4D dim3
        ],
    )
    def test_index_copy_shapes(self, shape, dim, idx_size):
        """Test index_copy with various shape/dim combinations"""
        input_tensor = torch.zeros(shape)
        index = torch.randperm(shape[dim])[:idx_size]
        source_shape = list(shape)
        source_shape[dim] = idx_size
        source = torch.ones(source_shape)

        result = decompositions.index_copy(input_tensor, dim, index, source)
        expected = input_tensor.index_copy(dim, index, source)

        torch.testing.assert_close(result, expected)

    # NaN/Inf edge cases
    def test_index_copy_with_nan(self):
        """Test index_copy with NaN values in source"""
        input_tensor = torch.zeros(4, 3)
        index = torch.tensor([0, 2])
        source = torch.tensor([[float("nan"), 1.0, 2.0], [3.0, float("nan"), 5.0]])

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        # Use equal for NaN comparison
        assert torch.equal(torch.isnan(result), torch.isnan(expected))
        # Compare non-NaN values
        mask = ~torch.isnan(expected)
        torch.testing.assert_close(result[mask], expected[mask])

    def test_index_copy_with_inf(self):
        """Test index_copy with Inf values in source"""
        input_tensor = torch.zeros(4, 3)
        index = torch.tensor([0, 2])
        source = torch.tensor([[float("inf"), 1.0, float("-inf")], [3.0, 4.0, 5.0]])

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_with_nan_in_input(self):
        """Test index_copy preserves NaN in non-indexed positions"""
        input_tensor = torch.tensor([[float("nan"), 1.0], [2.0, 3.0], [4.0, float("nan")]])
        index = torch.tensor([1])
        source = torch.tensor([[99.0, 99.0]])

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        assert torch.isnan(result[0, 0]) and torch.isnan(expected[0, 0])
        assert torch.isnan(result[2, 1]) and torch.isnan(expected[2, 1])
        torch.testing.assert_close(result[1], expected[1])

    # Device execution tests
    @pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
    def test_index_copy_neuron_device(self):
        """Test index_copy execution on Neuron device"""
        input_tensor = torch.zeros(4, 3).to("neuron")
        index = torch.tensor([0, 2]).to("neuron")
        source = torch.ones(2, 3).to("neuron")

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = torch.zeros(4, 3).index_copy(0, torch.tensor([0, 2]), torch.ones(2, 3))

        torch.testing.assert_close(result.to("cpu"), expected)

    @pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_index_copy_neuron_dtypes(self, dtype):
        """Test index_copy on Neuron with various dtypes"""
        input_tensor = torch.zeros(4, 3, dtype=dtype).to("neuron")
        index = torch.tensor([0, 2]).to("neuron")
        source = torch.ones(2, 3, dtype=dtype).to("neuron")

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = torch.zeros(4, 3, dtype=dtype).index_copy(
            0, torch.tensor([0, 2]), torch.ones(2, 3, dtype=dtype)
        )

        torch.testing.assert_close(result.to("cpu"), expected, rtol=1e-2, atol=1e-2)

    # Basic functionality tests
    def test_index_copy_1d(self):
        """Test index_copy decomposition on 1D tensor"""
        input_tensor = torch.zeros(5)
        index = torch.tensor([0, 2, 4])
        source = torch.tensor([1.0, 2.0, 3.0])

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_2d_dim0(self):
        """Test index_copy decomposition on 2D tensor along dim 0"""
        input_tensor = torch.zeros(4, 3)
        index = torch.tensor([0, 2])
        source = torch.ones(2, 3)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_2d_dim1(self):
        """Test index_copy decomposition on 2D tensor along dim 1"""
        input_tensor = torch.zeros(3, 5)
        index = torch.tensor([1, 3])
        source = torch.ones(3, 2)

        result = decompositions.index_copy(input_tensor, 1, index, source)
        expected = input_tensor.index_copy(1, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_3d(self):
        """Test index_copy decomposition on 3D tensor"""
        input_tensor = torch.zeros(2, 4, 3)
        index = torch.tensor([1, 3])
        source = torch.ones(2, 2, 3)

        result = decompositions.index_copy(input_tensor, 1, index, source)
        expected = input_tensor.index_copy(1, index, source)

        torch.testing.assert_close(result, expected)

    # Negative dimension tests
    def test_index_copy_negative_dim_last(self):
        """Test index_copy decomposition with dim=-1"""
        input_tensor = torch.zeros(3, 4)
        index = torch.tensor([0, 2])
        source = torch.ones(3, 2)

        result = decompositions.index_copy(input_tensor, -1, index, source)
        expected = input_tensor.index_copy(-1, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_negative_dim_first(self):
        """Test index_copy decomposition with dim=-2 on 2D tensor"""
        input_tensor = torch.zeros(4, 3)
        index = torch.tensor([1, 3])
        source = torch.ones(2, 3)

        result = decompositions.index_copy(input_tensor, -2, index, source)
        expected = input_tensor.index_copy(-2, index, source)

        torch.testing.assert_close(result, expected)

    # Different dtypes
    def test_index_copy_float64(self):
        """Test index_copy with float64 dtype"""
        input_tensor = torch.zeros(4, 3, dtype=torch.float64)
        index = torch.tensor([0, 2])
        source = torch.ones(2, 3, dtype=torch.float64)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_int32(self):
        """Test index_copy with int32 dtype"""
        input_tensor = torch.zeros(4, 3, dtype=torch.int32)
        index = torch.tensor([0, 2])
        source = torch.ones(2, 3, dtype=torch.int32)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    # Edge cases
    def test_index_copy_single_index(self):
        """Test index_copy with single index"""
        input_tensor = torch.zeros(5, 3)
        index = torch.tensor([2])
        source = torch.ones(1, 3)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_all_indices(self):
        """Test index_copy replacing all elements along dim"""
        input_tensor = torch.zeros(3, 4)
        index = torch.tensor([0, 1, 2])
        source = torch.ones(3, 4) * 5

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_non_contiguous_index(self):
        """Test index_copy with non-contiguous indices"""
        input_tensor = torch.zeros(6, 3)
        index = torch.tensor([5, 1, 3])  # Out of order
        source = torch.arange(9, dtype=torch.float32).reshape(3, 3)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_4d_tensor(self):
        """Test index_copy on 4D tensor (batch, channel, height, width)"""
        input_tensor = torch.zeros(2, 4, 3, 3)
        index = torch.tensor([0, 2])
        source = torch.ones(2, 2, 3, 3)

        result = decompositions.index_copy(input_tensor, 1, index, source)
        expected = input_tensor.index_copy(1, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_preserves_existing_values(self):
        """Test that index_copy preserves values at non-indexed positions"""
        input_tensor = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        index = torch.tensor([1])
        source = torch.ones(1, 3) * 99

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)
        # Verify non-indexed rows are preserved
        assert result[0, 0] == 0.0
        assert result[2, 0] == 6.0
        assert result[3, 0] == 9.0

    def test_index_copy_with_random_values(self):
        """Test index_copy with random tensor values"""
        torch.manual_seed(42)
        input_tensor = torch.randn(5, 4, 3)
        index = torch.tensor([0, 2, 4])
        source = torch.randn(3, 4, 3)

        result = decompositions.index_copy(input_tensor, 0, index, source)
        expected = input_tensor.index_copy(0, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_middle_dim(self):
        """Test index_copy on middle dimension of 3D tensor"""
        input_tensor = torch.zeros(2, 5, 3)
        index = torch.tensor([1, 4])
        source = torch.ones(2, 2, 3)

        result = decompositions.index_copy(input_tensor, 1, index, source)
        expected = input_tensor.index_copy(1, index, source)

        torch.testing.assert_close(result, expected)

    def test_index_copy_last_dim_3d(self):
        """Test index_copy on last dimension of 3D tensor"""
        input_tensor = torch.zeros(2, 3, 6)
        index = torch.tensor([0, 3, 5])
        source = torch.ones(2, 3, 3)

        result = decompositions.index_copy(input_tensor, 2, index, source)
        expected = input_tensor.index_copy(2, index, source)

        torch.testing.assert_close(result, expected)


class TestValueSelectingReductionBackwardDecomposition:
    """Tests for value_selecting_reduction_backward decomposition"""

    def _reference(self, grad, dim, indices, sizes, keepdim):
        """Compute reference using PyTorch's native implementation."""
        return torch.ops.aten.value_selecting_reduction_backward(grad, dim, indices, sizes, keepdim)

    def _make_test_input(self, shape):
        """Create a deterministic test tensor from arange."""
        numel = 1
        for s in shape:
            numel *= s
        return torch.linspace(-1.0, 1.0, numel).reshape(shape)

    @pytest.mark.parametrize(
        "shape,dim",
        [
            ((5,), 0),  # 1D
            ((4, 3), 0),  # 2D dim0
            ((4, 3), 1),  # 2D dim1
            ((2, 4, 3), 0),  # 3D dim0
            ((2, 4, 3), 1),  # 3D dim1
            ((2, 4, 3), 2),  # 3D dim2
            ((2, 3, 4, 5), 0),  # 4D dim0
            ((2, 3, 4, 5), 1),  # 4D dim1
            ((2, 3, 4, 5), 2),  # 4D dim2
            ((2, 3, 4, 5), 3),  # 4D dim3
        ],
    )
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_shapes_and_dims(self, shape, dim, keepdim):
        """Test with various shape/dim/keepdim combinations"""
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=dim, keepdim=keepdim)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, dim, indices, list(shape), keepdim
        )
        expected = self._reference(grad, dim, indices, list(shape), keepdim)

        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("dim", [-1, -2])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_negative_dim(self, dim, keepdim):
        """Test with negative dimension values"""
        shape = (3, 4, 5)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=dim, keepdim=keepdim)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, dim, indices, list(shape), keepdim
        )
        expected = self._reference(grad, dim, indices, list(shape), keepdim)

        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.float64,
            torch.float16,
            torch.bfloat16,
        ],
    )
    def test_dtypes(self, dtype):
        """Test with various floating point dtypes"""
        shape = (4, 5)
        x = self._make_test_input(shape).to(dtype)
        values, indices = torch.max(x, dim=1, keepdim=False)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), False
        )
        expected = self._reference(grad, 1, indices, list(shape), False)

        torch.testing.assert_close(result, expected)

    def test_min_backward(self):
        """Test that decomposition works for min reduction backward"""
        shape = (3, 4)
        x = self._make_test_input(shape)
        values, indices = torch.min(x, dim=0, keepdim=False)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 0, indices, list(shape), False
        )
        expected = self._reference(grad, 0, indices, list(shape), False)

        torch.testing.assert_close(result, expected)

    def test_gradient_only_at_selected_positions(self):
        """Test that gradient is nonzero only at positions selected by indices"""
        shape = (3, 5)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=1, keepdim=False)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), False
        )

        # Each row should have exactly one nonzero entry at the index position
        for i in range(shape[0]):
            assert result[i, indices[i]] == 1.0
            assert result[i].sum() == 1.0

    def test_keepdim_true_shape(self):
        """Test output shape when keepdim=True"""
        shape = (3, 4, 5)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=1, keepdim=True)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), True
        )

        assert result.shape == torch.Size(shape)

    def test_keepdim_false_shape(self):
        """Test output shape when keepdim=False"""
        shape = (3, 4, 5)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=1, keepdim=False)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), False
        )

        assert result.shape == torch.Size(shape)

    def test_single_element_dim(self):
        """Test with a dimension of size 1"""
        shape = (3, 1, 5)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=1, keepdim=False)
        grad = torch.ones_like(values)

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), False
        )
        expected = self._reference(grad, 1, indices, list(shape), False)

        torch.testing.assert_close(result, expected)

    def test_nonuniform_grad_values(self):
        """Test with non-uniform gradient values"""
        shape = (3, 4)
        x = self._make_test_input(shape)
        values, indices = torch.max(x, dim=1, keepdim=False)
        grad = torch.tensor([2.0, 3.0, 5.0])

        result = decompositions.value_selecting_reduction_backward(
            grad, 1, indices, list(shape), False
        )
        expected = self._reference(grad, 1, indices, list(shape), False)

        torch.testing.assert_close(result, expected)

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.value_selecting_reduction_backward.default
            in decompositions.neuron_decompositions
        ), "aten.value_selecting_reduction_backward.default not found in neuron_decompositions"


class TestLinearBackwardDecomposition:
    """Comprehensive tests for linear_backward decomposition"""

    def _compute_reference_gradients(self, input_, weight_, grad_output_, output_mask):
        """Compute reference gradients using PyTorch autograd for comparison"""
        input_copy = input_.detach().clone().requires_grad_(output_mask[0])
        weight_copy = weight_.detach().clone().requires_grad_(output_mask[1])
        if output_mask[2]:
            bias_copy = torch.zeros(
                weight_.shape[0], device=weight_.device, dtype=weight_.dtype
            ).requires_grad_(True)
            output = torch.nn.functional.linear(input_copy, weight_copy, bias_copy)
        else:
            bias_copy = None
            output = torch.nn.functional.linear(input_copy, weight_copy)
        output.backward(grad_output_)
        grad_input = input_copy.grad if output_mask[0] else None
        grad_weight = weight_copy.grad if output_mask[1] else None
        grad_bias = bias_copy.grad if output_mask[2] else None
        return grad_input, grad_weight, grad_bias

    def test_linear_backward_basic_functionality(self):
        """Test basic linear backward decomposition functionality"""
        torch.manual_seed(1)
        batch_size, in_features, out_features = 3, 4, 5
        input_ = torch.randn(batch_size, in_features)
        weight_ = torch.randn(out_features, in_features)
        grad_output_ = torch.randn(batch_size, out_features)
        output_mask = [True, True, True]
        result_grad_input, result_grad_weight, result_grad_bias = (
            decompositions.linear_backward_decomposition(input_, grad_output_, weight_, output_mask)
        )
        ref_grad_input, ref_grad_weight, ref_grad_bias = self._compute_reference_gradients(
            input_, weight_, grad_output_, output_mask
        )

        assert result_grad_input.shape == input_.shape
        assert result_grad_weight.shape == weight_.shape
        assert result_grad_bias.shape == (out_features,)
        torch.testing.assert_close(result_grad_input, ref_grad_input, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(result_grad_weight, ref_grad_weight, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(result_grad_bias, ref_grad_bias, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        "dtype,rtol,atol",
        [
            (torch.float32, 1e-4, 1e-4),
            (torch.float16, 1e-2, 1e-2),
            (torch.bfloat16, 1e-2, 1e-2),
        ],
    )
    @pytest.mark.parametrize(
        "input_shape,weight_shape,grad_output_shape",
        [
            ((4,), (5, 4), (5,)),  # 1D input
            ((3, 4), (5, 4), (3, 5)),  # Basic 2D
            ((2, 3, 4), (5, 4), (2, 3, 5)),  # 3D input
            ((1, 2, 3, 4), (5, 4), (1, 2, 3, 5)),  # 4D input
        ],
    )
    def test_linear_backward_dtypes_shapes(
        self, dtype, rtol, atol, input_shape, weight_shape, grad_output_shape
    ):
        """Test linear backward with various tensor shapes"""
        torch.manual_seed(1)
        input_ = torch.randn(input_shape, dtype=dtype)
        weight_ = torch.randn(weight_shape, dtype=dtype)
        grad_output_ = torch.randn(grad_output_shape, dtype=dtype)
        output_mask = [True, True, True]

        result_grad_input, result_grad_weight, result_grad_bias = (
            decompositions.linear_backward_decomposition(input_, grad_output_, weight_, output_mask)
        )
        ref_grad_input, ref_grad_weight, ref_grad_bias = self._compute_reference_gradients(
            input_, weight_, grad_output_, output_mask
        )

        assert result_grad_input.shape == input_shape
        assert result_grad_weight.shape == weight_shape
        assert result_grad_bias.shape == (grad_output_shape[-1],)
        torch.testing.assert_close(result_grad_input, ref_grad_input, rtol=rtol, atol=atol)
        torch.testing.assert_close(result_grad_weight, ref_grad_weight, rtol=rtol, atol=atol)
        torch.testing.assert_close(result_grad_bias, ref_grad_bias, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "input_shape,weight_shape,grad_output_shape",
        [
            ((3, 4), (5, 4), (3, 5)),
            ((2, 3, 4), (5, 4), (2, 3, 5)),
            ((1, 2, 3, 4), (5, 4), (1, 2, 3, 5)),
        ],
    )
    def test_linear_backward_grad_weight_uses_2d_mm(
        self, input_shape, weight_shape, grad_output_shape
    ):
        """grad_weight must lower to a 2D mm on flattened operands.

        Regression guard for the einsum-based formulation, which lowered to a
        4D-transpose-chain in StableHLO which is slower than 2D dot_general
        """
        from torch.fx.experimental.proxy_tensor import make_fx

        torch.manual_seed(0)
        input_ = torch.randn(input_shape)
        weight_ = torch.randn(weight_shape)
        grad_output_ = torch.randn(grad_output_shape)
        # output_mask = [False, True, False] isolates the grad_weight branch
        output_mask = [False, True, False]

        gm = make_fx(decompositions.linear_backward_decomposition)(
            input_, grad_output_, weight_, output_mask
        )
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]

        assert (
            torch.ops.aten.einsum.default not in targets
        ), f"linear_backward grad_weight regressed to einsum: {targets}"
        mm_targets = {torch.ops.aten.mm.default, torch.ops.aten.mm.out}
        assert any(
            t in mm_targets for t in targets
        ), f"linear_backward grad_weight should use aten.mm; got: {targets}"

        mm_nodes = [n for n in gm.graph.nodes if n.target in mm_targets]
        for n in mm_nodes:
            for arg in n.args[:2]:
                if hasattr(arg, "meta") and "val" in arg.meta:
                    assert (
                        arg.meta["val"].ndim == 2
                    ), f"mm operand should be 2D, got shape {arg.meta['val'].shape}"

    @pytest.mark.parametrize(
        "input_shape,weight_shape,grad_output_shape",
        [
            ((3, 4), (5, 4), (3, 5)),  # 2D
            ((2, 3, 4), (5, 4), (2, 3, 5)),  # 3D (FSDP transformer activation shape)
        ],
    )
    def test_linear_backward_mixed_precision(self, input_shape, weight_shape, grad_output_shape):
        """FSDP2 mixed precision: fp32 (master) weight with bf16 grad_output/input.

        PT2.12's bmm/baddbmm meta enforces matching operand dtypes, so a bf16
        grad x fp32 weight matmul fails during compile-mode sharding propagation.
        The decomposition casts the weight to the grad dtype; verify it (a) does
        not raise on the mixed-dtype inputs and (b) matches an eager mixed-precision
        reference. Guards the compile-mode mixed-precision fix.
        """
        torch.manual_seed(1)
        input_ = torch.randn(input_shape, dtype=torch.bfloat16)
        weight_ = torch.randn(weight_shape, dtype=torch.float32)  # fp32 master weight
        grad_output_ = torch.randn(grad_output_shape, dtype=torch.bfloat16)
        output_mask = [True, True, True]

        result_grad_input, result_grad_weight, result_grad_bias = (
            decompositions.linear_backward_decomposition(input_, grad_output_, weight_, output_mask)
        )

        # Reference: eager backward with the weight cast to the compute (bf16) dtype,
        # matching what the decomposition (and eager mixed precision) does.
        ref_grad_input, ref_grad_weight, ref_grad_bias = self._compute_reference_gradients(
            input_.to(torch.float32),
            weight_.to(torch.bfloat16).to(torch.float32),
            grad_output_.to(torch.float32),
            output_mask,
        )

        assert result_grad_input.shape == input_shape
        assert result_grad_weight.shape == weight_shape
        assert result_grad_bias.shape == (grad_output_shape[-1],)
        # grad_input follows grad_output/weight-compute dtype (bf16); others follow inputs
        torch.testing.assert_close(
            result_grad_input.to(torch.float32), ref_grad_input, rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            result_grad_weight.to(torch.float32), ref_grad_weight, rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            result_grad_bias.to(torch.float32), ref_grad_bias, rtol=1e-2, atol=1e-2
        )


class TestBmmDtypeDecomposition:
    """Test the bmm.dtype decomposition (cast + plain bmm)."""

    @pytest.mark.parametrize(
        "shape_a,shape_b",
        [
            ((4, 8, 16), (4, 16, 8)),
            ((2, 3, 5), (2, 5, 7)),
            ((1, 1, 1), (1, 1, 1)),
        ],
    )
    @pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
    def test_bmm_dtype_decomp_matches_reference(self, shape_a, shape_b, out_dtype):
        torch.manual_seed(0)
        a = torch.randn(shape_a)
        b = torch.randn(shape_b)
        result = decompositions.bmm_dtype(a, b, out_dtype)
        expected = torch.bmm(a.to(out_dtype), b.to(out_dtype))
        assert result.dtype == out_dtype
        torch.testing.assert_close(result, expected)


class TestScaledMmRouting:
    """aten._scaled_mm and aten._scaled_mm_v2 decompose to the same recipe paths."""

    MX = int(torch.nn.functional.ScalingType.BlockWise1x32)
    TENSORWISE = int(torch.nn.functional.ScalingType.TensorWise)
    NO_SWIZZLE = int(torch.nn.functional.SwizzleType.NO_SWIZZLE)

    @pytest.fixture(autouse=True)
    def _trn3(self, monkeypatch):
        """Run as on Trn3, so that the MXFP8 cases pass the platform check on any host."""
        from torch_neuronx import utils

        monkeypatch.setattr(utils, "get_platform_target", lambda: "trn3")

    @staticmethod
    def _targets(fn, *args):
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(
            fn, decomposition_table=decompositions.get_decomposition_table(), tracing_mode="fake"
        )(*args)
        return [n for n in gm.graph.nodes if n.op == "call_function"]

    @staticmethod
    def _mx_operands(m=64, k=256, n=128):
        a = torch.randn(m, k).to(torch.float8_e4m3fn)
        b = torch.randn(n, k).to(torch.float8_e4m3fn).t()
        scale_a = torch.ones(m, k // 32).to(torch.float8_e8m0fnu)
        scale_b = torch.ones(n, k // 32).to(torch.float8_e8m0fnu)
        return a, b, scale_a, scale_b

    def _v2(self, recipe, with_bias=False, swizzle=None):
        swizzle = [self.NO_SWIZZLE] if swizzle is None else swizzle

        def fn(a, b, scale_a, scale_b, *bias):
            return torch.ops.aten._scaled_mm_v2(
                a, b, [scale_a], [recipe], swizzle, [scale_b], [recipe], swizzle,
                bias[0] if with_bias else None, torch.bfloat16, [], False,
            )  # fmt: skip

        return fn

    @pytest.mark.parametrize("k", [0, 32, 64, 96, 160, 224, 256, 384, 800])
    def test_mxfp8_v1_and_v2_emit_mxfp8_scaled_mm(self, k):
        def v1(a, b, scale_a, scale_b):
            return torch.ops.aten._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        for fn in (v1, self._v2(self.MX)):
            targets = [n.target for n in self._targets(fn, *self._mx_operands(k=k))]
            assert torch.ops.neuron.mxfp8_scaled_mm.default in targets
            assert torch.ops.aten._scaled_mm_v2.default not in targets

    def test_mxfp8_bias_is_added_in_float32(self):
        bias = torch.randn(128, dtype=torch.bfloat16)
        nodes = self._targets(self._v2(self.MX, with_bias=True), *self._mx_operands(), bias)
        (mx,) = [n for n in nodes if n.target == torch.ops.neuron.mxfp8_scaled_mm.default]
        assert mx.args[4] == torch.float32

    @pytest.mark.parametrize("shape", [(128, 1), (1, 1, 128)])
    def test_mxfp8_rejects_bias_shape(self, shape):
        """MXFP8 uses the tensorwise bias rule: [N] or [1, N]."""
        from torch_neuronx.python_ops.scaled_mm import check_mxfp8

        bias = torch.zeros(shape, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match=r"Bias must have shape \[128\] or \[1, 128\]"):
            check_mxfp8(*self._mx_operands(), bias, torch.bfloat16)

    @pytest.mark.parametrize(
        "out_dtype, match",
        [
            (None, "out_dtype=None"),
            (torch.float8_e4m3fn, "out_dtype=torch.float8_e4m3fn"),
            (torch.float16, "out_dtype=torch.float16"),
        ],
    )
    def test_mxfp8_rejects_out_dtype(self, out_dtype, match):
        from torch_neuronx.python_ops.scaled_mm import check_mxfp8

        with pytest.raises(NotImplementedError, match=match):
            check_mxfp8(*self._mx_operands(), None, out_dtype)

    @pytest.mark.parametrize("swizzle", [None, []], ids=["no_swizzle", "default_swizzle"])
    def test_tensorwise_v2_does_not_emit_mxfp8_scaled_mm(self, swizzle):
        """F.scaled_mm passes an empty swizzle list by default. TensorWise accepts it."""
        a = torch.randn(16, 32).to(torch.float8_e5m2)
        b = torch.randn(32, 8).to(torch.float8_e5m2)
        one = torch.ones(1)
        fn = self._v2(self.TENSORWISE, swizzle=swizzle)
        targets = [n.target for n in self._targets(fn, a, b, one, one)]
        assert torch.ops.neuron.mxfp8_scaled_mm.default not in targets
        assert torch.ops.aten._scaled_mm_v2.default not in targets
        assert torch.ops.aten.mm.default in targets

    @pytest.mark.parametrize("contraction_dim", [[0, 1], [1], [1, 1]])
    def test_non_default_contraction_dim_raises_upstream_error(self, contraction_dim):
        """Neuron raises the upstream ValueError, so the upstream contraction_dim test passes."""
        from torch_neuronx.python_ops.scaled_mm import check_scaled_mm_v2

        a = torch.randn(32, 32).to(torch.float8_e4m3fn)
        b = torch.randn(32, 32).to(torch.float8_e4m3fn).t()
        one = torch.ones(())
        with pytest.raises(ValueError, match="only supports contraction_dim"):
            check_scaled_mm_v2(
                a, b, [one], [self.TENSORWISE], [], [one], [self.TENSORWISE], [],
                None, torch.bfloat16, contraction_dim,
            )  # fmt: skip

    def test_mxfp8_scaled_mm_cpu_reference(self):
        """The CPU impl dequantizes the 32-element blocks and multiplies in float32."""
        torch.manual_seed(0)
        m, k, n = 4, 64, 8
        a = torch.randn(m, k).to(torch.float8_e4m3fn)
        b = torch.randn(k, n).to(torch.float8_e5m2)
        exponents_a = torch.randint(124, 130, (m, k // 32), dtype=torch.uint8)
        exponents_b = torch.randint(124, 130, (n, k // 32), dtype=torch.uint8)
        scale_a = exponents_a.view(torch.float8_e8m0fnu)
        scale_b = exponents_b.view(torch.float8_e8m0fnu)
        out = torch.ops.neuron.mxfp8_scaled_mm(a, b, scale_a, scale_b, torch.bfloat16)
        factor_a = torch.exp2(exponents_a.float() - 127).repeat_interleave(32, dim=1)
        factor_b = torch.exp2(exponents_b.float() - 127).repeat_interleave(32, dim=1)
        expected = (a.float() * factor_a) @ (b.float() * factor_b.t())
        assert out.dtype == torch.bfloat16 and out.shape == (m, n)
        torch.testing.assert_close(out, expected.to(torch.bfloat16), rtol=0, atol=0)


class TestOrmqrDecomposition:
    """Test the ormqr decomposition (reflector reconstruction + matmul)."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.ormqr.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
    @pytest.mark.parametrize("m,nref", [(5, 5), (6, 3), (4, 4)])
    @pytest.mark.parametrize("left", [True, False])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_ormqr_decomp_matches_reference(self, batch, m, nref, left, transpose):
        torch.manual_seed(0)
        ncols = 7
        # Build valid Householder reflectors via geqrf.
        A = torch.randn(*batch, m, nref, dtype=torch.float64)
        reflectors, tau = torch.geqrf(A)
        # Q is (m x m); C is (m x ncols) for left, (ncols x m) for right.
        C = (
            torch.randn(*batch, m, ncols, dtype=torch.float64)
            if left
            else torch.randn(*batch, ncols, m, dtype=torch.float64)
        )
        result = decompositions.ormqr_decomposition(
            reflectors, tau, C, left=left, transpose=transpose
        )
        expected = torch.ormqr(reflectors, tau, C, left=left, transpose=transpose)
        assert result.shape == expected.shape
        torch.testing.assert_close(result, expected)


class TestPolarDecomposition:
    """Test the polar decomposition (abs*cos + i*abs*sin, repacked to complex)."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.polar.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("shape", [(4,), (3, 5), (2, 3, 4)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_polar_decomp_matches_reference(self, shape, dtype):
        torch.manual_seed(0)
        abs_ = torch.rand(shape, dtype=dtype)
        angle = torch.randn(shape, dtype=dtype)
        result = decompositions.polar_decomp(abs_, angle)
        expected = torch.polar(abs_, angle)
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        torch.testing.assert_close(result, expected)


class TestThnnFusedLstmCellDecomposition:
    """Test the fused LSTM cell forward + backward decompositions.

    The fused ATen kernels have no CPU implementation, so autograd through the
    (elementwise) forward decomposition is used as the oracle for the analytic
    backward decomposition.
    """

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten._thnn_fused_lstm_cell.default in decompositions.neuron_decompositions
        assert (
            torch.ops.aten._thnn_fused_lstm_cell_backward_impl.default
            in decompositions.neuron_decompositions
        )

    @pytest.mark.parametrize("has_bias", [False, True])
    def test_forward_shapes(self, has_bias):
        torch.manual_seed(0)
        N, Hd = 4, 5
        ig = torch.randn(N, 4 * Hd, dtype=torch.float64)
        hg = torch.randn(N, 4 * Hd, dtype=torch.float64)
        cx = torch.randn(N, Hd, dtype=torch.float64)
        ib = torch.randn(4 * Hd, dtype=torch.float64) if has_bias else None
        hb = torch.randn(4 * Hd, dtype=torch.float64) if has_bias else None
        hy, cy, ws = decompositions.thnn_fused_lstm_cell_decomposition(ig, hg, cx, ib, hb)
        assert hy.shape == (N, Hd)
        assert cy.shape == (N, Hd)
        assert ws.shape == (N, 4 * Hd)

    @pytest.mark.parametrize("has_bias", [False, True])
    @pytest.mark.parametrize("use_grad_cy", [False, True])
    def test_backward_matches_autograd(self, has_bias, use_grad_cy):
        torch.manual_seed(0)
        N, Hd = 4, 5
        ig = torch.randn(N, 4 * Hd, dtype=torch.float64, requires_grad=True)
        hg = torch.randn(N, 4 * Hd, dtype=torch.float64, requires_grad=True)
        cx = torch.randn(N, Hd, dtype=torch.float64, requires_grad=True)
        ib = torch.randn(4 * Hd, dtype=torch.float64, requires_grad=True) if has_bias else None
        hb = torch.randn(4 * Hd, dtype=torch.float64, requires_grad=True) if has_bias else None

        hy, cy, ws = decompositions.thnn_fused_lstm_cell_decomposition(ig, hg, cx, ib, hb)

        grad_hy = torch.randn(N, Hd, dtype=torch.float64)
        grad_cy = torch.randn(N, Hd, dtype=torch.float64) if use_grad_cy else None

        outs = [hy] + ([cy] if use_grad_cy else [])
        grads = [grad_hy] + ([grad_cy] if use_grad_cy else [])
        inputs = [ig, hg, cx] + ([ib, hb] if has_bias else [])
        ref = torch.autograd.grad(outs, inputs, grads)

        grad_gates, grad_cx, grad_bias = (
            decompositions.thnn_fused_lstm_cell_backward_impl_decomposition(
                grad_hy, grad_cy, cx.detach(), cy.detach(), ws.detach(), has_bias
            )
        )

        # grad w.r.t. input_gates and hidden_gates both equal grad_gates.
        torch.testing.assert_close(grad_gates, ref[0])
        torch.testing.assert_close(grad_gates, ref[1])
        torch.testing.assert_close(grad_cx, ref[2])
        if has_bias:
            # Both input_bias and hidden_bias grads equal grad_bias.
            assert grad_bias.shape == (4 * Hd,)
            torch.testing.assert_close(grad_bias, ref[3])
            torch.testing.assert_close(grad_bias, ref[4])
        else:
            assert grad_bias is None


class TestThnnFusedGruCellDecomposition:
    """Test the fused GRU cell forward + backward decompositions.

    The fused ATen kernels ship no meta/CPU impl, so the forward is checked
    against nn.GRUCell (independent, same math) and the backward against
    autograd through the forward decomposition.
    """

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten._thnn_fused_gru_cell.default in decompositions.neuron_decompositions
        assert (
            torch.ops.aten._thnn_fused_gru_cell_backward.default
            in decompositions.neuron_decompositions
        )

    def test_forward_matches_gru_cell(self):
        torch.manual_seed(0)
        N, Hd, IN = 3, 5, 4
        cell = nn.GRUCell(IN, Hd).double()
        x = torch.randn(N, IN, dtype=torch.float64)
        hx = torch.randn(N, Hd, dtype=torch.float64)
        ref_hy = cell(x, hx)

        input_gates = x @ cell.weight_ih.t()
        hidden_gates = hx @ cell.weight_hh.t()
        hy, ws = decompositions.thnn_fused_gru_cell_decomposition(
            input_gates, hidden_gates, hx, cell.bias_ih, cell.bias_hh
        )
        assert hy.shape == (N, Hd)
        assert ws.shape == (N, 5 * Hd)
        torch.testing.assert_close(hy, ref_hy)

    @pytest.mark.parametrize("has_bias", [False, True])
    def test_backward_matches_autograd(self, has_bias):
        torch.manual_seed(0)
        N, Hd = 3, 5
        ig = torch.randn(N, 3 * Hd, dtype=torch.float64, requires_grad=True)
        hg = torch.randn(N, 3 * Hd, dtype=torch.float64, requires_grad=True)
        hx = torch.randn(N, Hd, dtype=torch.float64, requires_grad=True)
        ib = torch.randn(3 * Hd, dtype=torch.float64, requires_grad=True) if has_bias else None
        hb = torch.randn(3 * Hd, dtype=torch.float64, requires_grad=True) if has_bias else None

        hy, ws = decompositions.thnn_fused_gru_cell_decomposition(ig, hg, hx, ib, hb)
        grad_hy = torch.randn(N, Hd, dtype=torch.float64)
        inputs = [ig, hg, hx] + ([ib, hb] if has_bias else [])
        ref = torch.autograd.grad([hy], inputs, [grad_hy])

        gig, ghg, ghx, gib, ghb = decompositions.thnn_fused_gru_cell_backward_decomposition(
            grad_hy, ws.detach(), has_bias
        )
        torch.testing.assert_close(gig, ref[0])
        torch.testing.assert_close(ghg, ref[1])
        torch.testing.assert_close(ghx, ref[2])
        if has_bias:
            assert gib.shape == (3 * Hd,)
            torch.testing.assert_close(gib, ref[3])
            torch.testing.assert_close(ghb, ref[4])
        else:
            assert gib is None
            assert ghb is None


class TestLinalgMatrixExpDecomposition:
    """Test the matrix_exp decomposition (masked adaptive scaling-and-squaring)
    against the CPU torch.linalg.matrix_exp oracle across norm regimes."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.linalg_matrix_exp.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("scale", [0.1, 1.0, 3.0, 10.0, 50.0, 300.0])
    def test_matches_reference_across_scales(self, scale):
        torch.manual_seed(0)
        n = 6
        A = torch.randn(3, n, n, dtype=torch.float64) * (scale / n**0.5)
        got = decompositions.linalg_matrix_exp_decomposition(A)
        expected = torch.linalg.matrix_exp(A)
        torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)

    def test_mixed_norm_batch(self):
        torch.manual_seed(0)
        A = torch.stack(
            [
                torch.randn(5, 5, dtype=torch.float64) * 0.05,
                torch.randn(5, 5, dtype=torch.float64) * 2.0,
                torch.randn(5, 5, dtype=torch.float64) * 20.0,
                torch.randn(5, 5, dtype=torch.float64) * 100.0,
            ]
        )
        got = decompositions.linalg_matrix_exp_decomposition(A)
        expected = torch.linalg.matrix_exp(A)
        torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)

    def test_2d_input(self):
        torch.manual_seed(0)
        A = torch.randn(7, 7, dtype=torch.float64) * 4
        got = decompositions.linalg_matrix_exp_decomposition(A)
        expected = torch.linalg.matrix_exp(A)
        torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestOrmqrDecompositionE2E:
    """Compile ormqr end-to-end on Neuron and diff against the CPU kernel."""

    @pytest.mark.parametrize("m,nref", [(5, 5), (6, 3)])
    @pytest.mark.parametrize("left", [True, False])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_ormqr_e2e(self, m, nref, left, transpose):
        torch.manual_seed(0)
        ncols = 4
        A = torch.randn(m, nref)
        reflectors, tau = torch.geqrf(A)
        C = torch.randn(m, ncols) if left else torch.randn(ncols, m)

        def fn(a, t, c):
            return torch.ormqr(a, t, c, left=left, transpose=transpose)

        # torch.ormqr has a CPU kernel — use it directly as the oracle.
        expected = fn(reflectors, tau, C)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(reflectors.to("neuron"), tau.to("neuron"), C.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestPolarDecompositionE2E:
    """Compile polar end-to-end on Neuron and diff against the CPU kernel.

    polar has a real input boundary and a complex output boundary. The
    decomposition keeps the interior real, so this runs without the framework
    complex-decomposition flag. Angles stay small (< pi) to keep fp32 cos/sin
    accurate; large angles need a separate reduction test.
    """

    @pytest.mark.parametrize("shape", [(4,), (3, 5)])
    def test_polar_e2e(self, shape):
        torch.manual_seed(0)
        abs_ = torch.rand(shape)
        angle = (torch.rand(shape) * 2 - 1) * math.pi

        def fn(a, ang):
            return torch.polar(a, ang)

        expected = fn(abs_, angle)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(abs_.to("neuron"), angle.to("neuron"))
        assert result.dtype == torch.complex64, result.dtype
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-5)


def _lstm_cell_ref_forward(ig, hg, cx, ib=None, hb=None):
    """Independent CPU reference for the fused LSTM cell forward (elementwise)."""
    gates = ig + hg
    if ib is not None:
        gates = gates + ib
    if hb is not None:
        gates = gates + hb
    i, f, c, o = gates.chunk(4, dim=1)
    i = torch.sigmoid(i)
    f = torch.sigmoid(f)
    c = torch.tanh(c)
    o = torch.sigmoid(o)
    cy = f * cx + i * c
    hy = o * torch.tanh(cy)
    ws = torch.cat([i, f, c, o], dim=1)
    return hy, cy, ws


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestThnnFusedLstmCellDecompositionE2E:
    """Compile the fused LSTM cell fwd/bwd on Neuron and diff against a CPU
    reference. The ATen fused kernels have no CPU impl, so the reference is an
    independent elementwise implementation (and autograd through it for bwd)."""

    @pytest.mark.parametrize("has_bias", [False, True])
    def test_lstm_cell_forward_e2e(self, has_bias):
        torch.manual_seed(0)
        N, Hd = 4, 5
        ig = torch.randn(N, 4 * Hd)
        hg = torch.randn(N, 4 * Hd)
        cx = torch.randn(N, Hd)
        ib = torch.randn(4 * Hd) if has_bias else None
        hb = torch.randn(4 * Hd) if has_bias else None

        ref_hy, ref_cy, _ = _lstm_cell_ref_forward(ig, hg, cx, ib, hb)

        def fn(ig, hg, cx, ib, hb):
            hy, cy, _ws = torch.ops.aten._thnn_fused_lstm_cell.default(ig, hg, cx, ib, hb)
            return hy, cy

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        hy_n, cy_n = compiled(
            ig.to("neuron"),
            hg.to("neuron"),
            cx.to("neuron"),
            ib.to("neuron") if has_bias else None,
            hb.to("neuron") if has_bias else None,
        )
        torch.testing.assert_close(hy_n.cpu(), ref_hy, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(cy_n.cpu(), ref_cy, rtol=1e-2, atol=1e-3)

    @pytest.mark.parametrize("has_bias", [False, True])
    @pytest.mark.parametrize("use_grad_cy", [False, True])
    def test_lstm_cell_backward_impl_e2e(self, has_bias, use_grad_cy):
        torch.manual_seed(0)
        N, Hd = 4, 5
        ig = torch.randn(N, 4 * Hd, requires_grad=True)
        hg = torch.randn(N, 4 * Hd, requires_grad=True)
        cx = torch.randn(N, Hd, requires_grad=True)
        ib = torch.randn(4 * Hd, requires_grad=True) if has_bias else None
        hb = torch.randn(4 * Hd, requires_grad=True) if has_bias else None

        hy, cy, ws = _lstm_cell_ref_forward(ig, hg, cx, ib, hb)
        grad_hy = torch.randn(N, Hd)
        grad_cy = torch.randn(N, Hd) if use_grad_cy else None

        # CPU oracle: autograd through the elementwise forward.
        outs = [hy] + ([cy] if use_grad_cy else [])
        grads = [grad_hy] + ([grad_cy] if use_grad_cy else [])
        inputs = [ig, hg, cx] + ([ib, hb] if has_bias else [])
        ref = torch.autograd.grad(outs, inputs, grads)
        ref_gates, ref_cx = ref[0], ref[2]

        cy_d, ws_d = cy.detach(), ws.detach()

        def fn(ghy, gcy, cx, cy, ws):
            return torch.ops.aten._thnn_fused_lstm_cell_backward_impl.default(
                ghy, gcy, cx, cy, ws, has_bias
            )

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        gg, gcx, gb = compiled(
            grad_hy.to("neuron"),
            grad_cy.to("neuron") if use_grad_cy else None,
            cx.detach().to("neuron"),
            cy_d.to("neuron"),
            ws_d.to("neuron"),
        )
        torch.testing.assert_close(gg.cpu(), ref_gates, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(gcx.cpu(), ref_cx, rtol=1e-2, atol=1e-3)
        if has_bias:
            torch.testing.assert_close(gb.cpu(), ref[3], rtol=1e-2, atol=1e-3)


def _gru_cell_ref_forward(ig, hg, hx, ib=None, hb=None):
    """Independent CPU reference for the fused GRU cell forward (elementwise)."""
    if ib is not None:
        ig = ig + ib
    if hb is not None:
        hg = hg + hb
    i_r, i_z, i_n = ig.chunk(3, dim=1)
    h_r, h_z, h_n = hg.chunk(3, dim=1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    hy = (1 - z) * n + z * hx
    ws = torch.cat([r, z, n, hx, h_n], dim=1)
    return hy, ws


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestThnnFusedGruCellDecompositionE2E:
    """Compile the fused GRU cell fwd/bwd on Neuron and diff against a CPU
    reference (elementwise forward + autograd through it for backward)."""

    @pytest.mark.parametrize("has_bias", [False, True])
    def test_gru_cell_forward_e2e(self, has_bias):
        torch.manual_seed(0)
        N, Hd = 3, 5
        ig = torch.randn(N, 3 * Hd)
        hg = torch.randn(N, 3 * Hd)
        hx = torch.randn(N, Hd)
        ib = torch.randn(3 * Hd) if has_bias else None
        hb = torch.randn(3 * Hd) if has_bias else None

        ref_hy, _ = _gru_cell_ref_forward(ig, hg, hx, ib, hb)

        def fn(ig, hg, hx, ib, hb):
            hy, _ws = torch.ops.aten._thnn_fused_gru_cell.default(ig, hg, hx, ib, hb)
            return hy

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        hy_n = compiled(
            ig.to("neuron"),
            hg.to("neuron"),
            hx.to("neuron"),
            ib.to("neuron") if has_bias else None,
            hb.to("neuron") if has_bias else None,
        )
        torch.testing.assert_close(hy_n.cpu(), ref_hy, rtol=1e-2, atol=1e-3)

    @pytest.mark.parametrize("has_bias", [False, True])
    def test_gru_cell_backward_e2e(self, has_bias):
        torch.manual_seed(0)
        N, Hd = 3, 5
        ig = torch.randn(N, 3 * Hd, requires_grad=True)
        hg = torch.randn(N, 3 * Hd, requires_grad=True)
        hx = torch.randn(N, Hd, requires_grad=True)
        ib = torch.randn(3 * Hd, requires_grad=True) if has_bias else None
        hb = torch.randn(3 * Hd, requires_grad=True) if has_bias else None

        hy, ws = _gru_cell_ref_forward(ig, hg, hx, ib, hb)
        grad_hy = torch.randn(N, Hd)

        # CPU oracle: autograd through the elementwise forward.
        inputs = [ig, hg, hx] + ([ib, hb] if has_bias else [])
        ref = torch.autograd.grad([hy], inputs, [grad_hy])

        ws_d = ws.detach()

        def fn(ghy, ws):
            return torch.ops.aten._thnn_fused_gru_cell_backward.default(ghy, ws, has_bias)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        gig, ghg, ghx, gib, ghb = compiled(grad_hy.to("neuron"), ws_d.to("neuron"))
        torch.testing.assert_close(gig.cpu(), ref[0], rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(ghg.cpu(), ref[1], rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(ghx.cpu(), ref[2], rtol=1e-2, atol=1e-3)
        if has_bias:
            torch.testing.assert_close(gib.cpu(), ref[3], rtol=1e-2, atol=1e-3)
            torch.testing.assert_close(ghb.cpu(), ref[4], rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLinalgMatrixExpDecompositionE2E:
    """Compile matrix_exp end-to-end on Neuron and diff against the CPU kernel."""

    @pytest.mark.parametrize("scale", [1.0, 5.0, 20.0])
    def test_matrix_exp_e2e(self, scale):
        torch.manual_seed(0)
        n = 6
        A = torch.randn(2, n, n) * (scale / n**0.5)
        expected = torch.linalg.matrix_exp(A)  # CPU kernel oracle

        def fn(a):
            return torch.linalg.matrix_exp(a)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(A.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBmmDtypeOutDecompositionE2E:
    """Test bmm.dtype_out compiles end-to-end on Neuron via the fake impl +
    bmm.dtype decomposition."""

    @pytest.mark.parametrize(
        "shape_a,shape_b",
        [
            ((4, 8, 16), (4, 16, 8)),
            ((2, 32, 64), (2, 64, 16)),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_bmm_dtype_out_e2e(self, shape_a, shape_b, dtype):
        torch.manual_seed(42)

        def bmm_dtype_out_fn(a, b, out):
            return torch.ops.aten.bmm.dtype_out(a, b, torch.float32, out=out)

        compiled_fn = torch.compile(bmm_dtype_out_fn, backend="neuron", fullgraph=True)

        a_cpu = torch.randn(shape_a, dtype=dtype)
        b_cpu = torch.randn(shape_b, dtype=dtype)
        out_shape = (shape_a[0], shape_a[1], shape_b[2])

        # bmm.dtype_out has no CPU kernel — reference via plain bmm. out_dtype is
        # float32 so the result is float32 regardless of input dtype.
        expected = torch.bmm(a_cpu.float(), b_cpu.float())

        a_n = a_cpu.detach().clone().to("neuron")
        b_n = b_cpu.detach().clone().to("neuron")
        out_n = torch.empty(out_shape, device="neuron")
        result = compiled_fn(a_n, b_n, out_n)

        rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-2, 1e-3)
        torch.testing.assert_close(result.cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAdaptiveAvgPool3dBackwardOutDecompositionE2E:
    """Test _adaptive_avg_pool3d_backward.out compiles end-to-end on Neuron via
    the fake impl + the base decomposition."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_adaptive_avg_pool3d_backward_out_e2e(self, dtype):
        torch.manual_seed(42)

        # Output size are divisible in this test
        # but the backward op is meant to be able to handle non-divisible sizes as well
        input_shape = (2, 3, 4, 8, 8)
        grad_shape = (2, 3, 2, 4, 4)

        def fn(grad_output, self, out):
            return torch.ops.aten._adaptive_avg_pool3d_backward.out(grad_output, self, out=out)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)

        grad_cpu = torch.randn(grad_shape, dtype=torch.float32)
        self_cpu = torch.randn(input_shape, dtype=torch.float32)

        # CPU reference via the same .out op (eager dispatch has a real kernel).
        expected = torch.empty(input_shape, dtype=torch.float32)
        fn(grad_cpu, self_cpu, expected)

        grad_n = grad_cpu.to(dtype).to("neuron")
        self_n = self_cpu.to(dtype).to("neuron")
        out_n = torch.empty(input_shape, dtype=dtype, device="neuron")
        result = compiled_fn(grad_n, self_n, out_n)

        if dtype == torch.bfloat16:
            torch.testing.assert_close(result.cpu().float(), expected, rtol=1.6e-2, atol=1e-5)
        else:
            # float32: use assert_close's default float32 tolerances
            torch.testing.assert_close(result.cpu(), expected)


class TestClampPromotionDecomposition:
    """Test the clamp.default decomposition (maximum/minimum + type promotion)."""

    @pytest.mark.parametrize(
        "in_dtype,min,max",
        [
            (torch.float32, None, 1.0),
            (torch.float32, -1.0, 1.0),
            (torch.int64, None, 1.0),  # float bound promotes int -> float
            (torch.int64, None, 1),  # int bound keeps int
            (torch.int32, None, 2.0),
            (torch.bfloat16, None, 1.0),  # float input stays bf16 (no upcast)
            (torch.float16, -2.0, 2.0),
        ],
    )
    def test_clamp_decomp_matches_reference(self, in_dtype, min, max):
        torch.manual_seed(0)
        if in_dtype in (torch.int64, torch.int32):
            x = torch.randint(-5, 5, (4, 4), dtype=in_dtype)
        else:
            x = (torch.randn(4, 4) * 4).to(in_dtype)
        result = decompositions.clamp_decomp(x, min, max)
        expected = torch.clamp(x, min=min, max=max)
        assert result.dtype == expected.dtype, f"{result.dtype} != {expected.dtype}"
        torch.testing.assert_close(result.float(), expected.float(), rtol=1e-2, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestClampPromotionDecompositionE2E:
    """Test clamp.default compiles end-to-end on Neuron via the decomposition,
    incl. the int->float promotion case that raw torch-mlir clamp rejects."""

    @pytest.mark.parametrize(
        "in_dtype,min,max",
        [
            (torch.float32, -1.0, 1.0),
            (torch.int64, None, 1.0),
            (torch.int32, None, 2.0),
            (torch.bfloat16, None, 1.0),
        ],
    )
    def test_clamp_e2e(self, in_dtype, min, max):
        torch.manual_seed(42)
        if in_dtype in (torch.int64, torch.int32):
            x_cpu = torch.randint(-5, 5, (4, 8), dtype=in_dtype)
        else:
            x_cpu = (torch.randn(4, 8) * 4).to(in_dtype)

        def fn(x):
            return torch.clamp(x, min=min, max=max)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(x_cpu.to("neuron"))
        expected = fn(x_cpu)
        assert result.dtype == expected.dtype
        torch.testing.assert_close(result.cpu().float(), expected.float(), rtol=1e-2, atol=1e-3)


class TestChannelShuffleDecomposition:
    """Test the compile-only channel_shuffle decomposition (upstream get_decompositions)."""

    @pytest.mark.parametrize(
        "shape,groups",
        [
            ((2, 6, 4, 4), 3),  # the E2E shape
            ((2, 6, 5), 2),
        ],
    )
    def test_channel_shuffle_decomp_matches_reference(self, shape, groups):
        op = torch.ops.aten.channel_shuffle.default
        assert op not in decompositions.neuron_decompositions
        x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
        result = decompositions.get_compile_decomposition_table()[op](x, groups)
        torch.testing.assert_close(result, torch.nn.functional.channel_shuffle(x, groups))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestChannelShuffleDecompositionE2E:
    """Compile channel_shuffle end-to-end on Neuron (6 channels, 3 groups)."""

    def test_channel_shuffle_e2e(self):
        torch.manual_seed(42)
        x_cpu = torch.randn(2, 6, 4, 4)

        def fn(x):
            return torch.nn.functional.channel_shuffle(x, 3)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAminmaxDecompositionE2E:
    """E2E tests for aminmax decomposition"""

    @pytest.mark.parametrize(
        "shape,dim",
        [
            ((4, 8), None),
            ((4, 8), 0),
            ((3, 4, 5), 2),
            ((), None),
            ((), 0),
        ],
    )
    def test_aminmax_e2e(self, shape, dim):
        torch.manual_seed(42)

        def fn(x):
            return torch.aminmax(x, dim=dim) if dim is not None else torch.aminmax(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        amin_n, amax_n = compiled_fn(x_cpu.to("neuron"))
        amin_c, amax_c = fn(x_cpu)
        torch.testing.assert_close(amin_n.cpu(), amin_c, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(amax_n.cpu(), amax_c, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestCumprodDecompositionE2E:
    """E2E tests for cumprod decomposition"""

    @pytest.mark.parametrize(
        "shape,dim",
        [
            ((6,), 0),
            ((4, 8), 1),
            ((3, 4, 5), -1),
            ((), 0),
        ],
    )
    def test_cumprod_e2e(self, shape, dim):
        torch.manual_seed(42)

        def fn(x):
            return torch.cumprod(x, dim=dim)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestDiagEmbedDecompositionE2E:
    """E2E tests for diag_embed decomposition"""

    @pytest.mark.parametrize("shape,offset", [((4,), 0), ((3, 5), 0), ((3, 5), 1), ((2, 3, 4), -1)])
    def test_diag_embed_e2e(self, shape, offset):
        torch.manual_seed(42)

        def fn(x):
            return torch.diag_embed(x, offset=offset)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestHardtanhBackwardDecompositionE2E:
    """E2E tests for hardtanh_backward decomposition (via hardtanh fwd+bwd)"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_hardtanh_backward_e2e(self, shape, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.hardtanh(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        # hardtanh_backward is a 0/1 gradient mask — exact, so the dtype-aware
        # defaults (1e-2 bf16 / 1.3e-6 fp32) are plenty.
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBinaryCrossEntropyBackwardDecompositionE2E:
    """E2E tests for binary_cross_entropy_backward decomposition (via BCE fwd+bwd)"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_bce_backward_e2e(self, shape, dtype):
        torch.manual_seed(42)

        def fn(x, target):
            return torch.nn.functional.binary_cross_entropy(x, target)

        compiled_fn = torch.compile(fn, backend="neuron")
        # Keep inputs away from 0/1 so the BCE grad (1/(x(1-x))-scale) is well
        # conditioned and the bf16 comparison isn't dominated by a few huge grads.
        x_cpu = (torch.rand(shape) * 0.6 + 0.2).to(dtype).requires_grad_(True)
        target = (torch.rand(shape) * 0.6 + 0.2).to(dtype)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)
        target_neuron = target.to("neuron")

        fn(x_cpu, target).backward()
        compiled_fn(x_neuron, target_neuron).backward()
        # bf16 BCE backward accumulates more error than the fp32 default allows.
        rtol, atol = (3e-2, 3e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNllLoss2dForwardDecompositionE2E:
    """E2E tests for nll_loss2d_forward decomposition (2D spatial NLL loss)"""

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    def test_nll_loss2d_e2e(self, reduction):
        torch.manual_seed(42)
        N, C, H, W = 2, 4, 5, 5

        def fn(logits, target):
            return torch.nn.functional.nll_loss(logits, target, reduction=reduction)

        compiled_fn = torch.compile(fn, backend="neuron")
        logits_cpu = torch.log_softmax(torch.randn(N, C, H, W), dim=1)
        target_cpu = torch.randint(0, C, (N, H, W))
        result = compiled_fn(logits_cpu.to("neuron"), target_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(logits_cpu, target_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestCrossEntropyLossDecompositionE2E:
    """E2E tests for cross_entropy_loss and cross_entropy_loss_backward decompositions"""

    @pytest.mark.parametrize(
        "shape,prob_target,kwargs",
        [
            ((8, 10), False, {}),
            ((8, 10), False, {"reduction": "none"}),
            ((8, 10), False, {"reduction": "sum"}),
            ((8, 10), False, {"ignore_index": 3}),
            ((8, 10), False, {"label_smoothing": 0.1}),
            ((8, 10), False, {"weight": True}),
            ((8, 10), True, {}),
            ((2, 5, 3, 4), False, {}),
            ((7,), False, {}),
            ((16, 9000), False, {"reduction": "sum", "ignore_index": 0}),
        ],
        ids=[
            "mean",
            "none",
            "sum",
            "ignore_index",
            "label_smoothing",
            "weight",
            "prob_target",
            "spatial",
            "no_batch",
            "multi_chunk",
        ],
    )
    def test_cross_entropy_e2e(self, shape, prob_target, kwargs):
        torch.manual_seed(42)
        kwargs = dict(kwargs)
        n_classes = shape[1] if len(shape) > 1 else shape[0]
        weight_cpu = torch.rand(n_classes) if kwargs.pop("weight", False) else None
        if prob_target:
            target_cpu = torch.randn(shape).softmax(dim=1)
        else:
            target_cpu = torch.randint(
                0, n_classes, shape[:1] + shape[2:] if len(shape) > 1 else ()
            )

        def fn(x, target, weight):
            return torch.nn.functional.cross_entropy(x, target, weight=weight, **kwargs).sum()

        # fullgraph=True fails on a graph break. A break would run the loss eager.
        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)
        weight_neuron = None if weight_cpu is None else weight_cpu.to("neuron")

        loss_cpu = fn(x_cpu, target_cpu, weight_cpu)
        loss_neuron = compiled_fn(x_neuron, target_cpu.to("neuron"), weight_neuron)
        loss_cpu.backward()
        loss_neuron.backward()
        torch.testing.assert_close(
            loss_neuron.detach().cpu(), loss_cpu.detach(), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("n", [1, 8])
    def test_cross_entropy_linear_grads_e2e(self, n):
        """Compile a Linear and the loss in one graph and check the Linear gradients.

        The loss gradient goes into the Linear backward in the same NEFF. A miscompile of
        that path gave wrong weight and input gradients with a correct bias gradient.
        """
        torch.manual_seed(0)
        w_cpu = torch.randn(10, 1408) * 0.02
        b_cpu = torch.zeros(10)
        h_cpu = torch.randn(n, 1408)
        target_cpu = torch.randint(0, 10, (n,))

        def fn(h, w, b, target):
            return torch.nn.functional.cross_entropy(torch.nn.functional.linear(h, w, b), target)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        grads = {}
        for device, f in (("cpu", fn), ("neuron", compiled_fn)):
            h, w, b = (t.detach().to(device).requires_grad_() for t in (h_cpu, w_cpu, b_cpu))
            f(h, w, b, target_cpu.to(device)).backward()
            grads[device] = [h.grad.cpu(), w.grad.cpu(), b.grad.cpu()]
        for got, ref in zip(grads["neuron"], grads["cpu"], strict=False):
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    def test_cross_entropy_bf16_autocast_e2e(self):
        """Autocast runs the compiled loss in fp32 for bf16 logits."""
        torch.manual_seed(42)

        def fn(x, target):
            return torch.nn.functional.cross_entropy(x, target, label_smoothing=0.1)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(32, 5000).to(torch.bfloat16).requires_grad_(True)
        target_cpu = torch.randint(0, 5000, (32,))
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        with torch.autocast("neuron", dtype=torch.bfloat16):
            loss_neuron = compiled_fn(x_neuron, target_cpu.to("neuron"))
        loss_neuron.backward()
        loss_cpu = fn(x_cpu.float(), target_cpu)
        loss_cpu.backward()

        assert loss_neuron.dtype == torch.float32
        assert x_neuron.grad.dtype == torch.bfloat16
        torch.testing.assert_close(
            loss_neuron.detach().cpu(), loss_cpu.detach(), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            x_neuron.grad.float().cpu(), x_cpu.grad.float(), rtol=1e-2, atol=1e-2
        )

    def test_cross_entropy_saves_only_logits(self):
        """The forward graph saves one (N, V) tensor for the backward: the logits.

        A log_softmax + nll_loss lowering also saves the (N, V) log-softmax, and its
        backward builds an (N, V) one-hot. That ran out of memory at large vocab sizes.
        """
        from torch._dynamo.backends.common import aot_autograd

        graphs = {}

        def fw_compiler(gm, example_inputs):
            graphs["fwd"] = gm
            return gm.forward

        def bw_compiler(gm, example_inputs):
            graphs["bwd"] = gm
            return gm.forward

        backend = aot_autograd(
            fw_compiler=fw_compiler,
            bw_compiler=bw_compiler,
            decompositions=decompositions.get_compile_decomposition_table(),
        )

        def fn(x, target):
            return torch.nn.functional.cross_entropy(x.float(), target)

        n, v = 8, 9000
        torch._dynamo.reset()
        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(n, v, dtype=torch.bfloat16).to("neuron").requires_grad_(True)
        compiled_fn(x, torch.randint(0, v, (n,)).to("neuron")).backward()

        outputs = graphs["fwd"].graph.find_nodes(op="output")[0].args[0]
        saved_nv = [o for o in outputs if o is not None and o.meta["val"].numel() == n * v]
        assert len(saved_nv) == 1
        assert saved_nv[0].meta["val"].dtype == torch.float32
        for gm in graphs.values():
            targets = {str(node.target) for node in gm.graph.nodes}
            assert not any("log_softmax" in t or "nll_loss" in t for t in targets), targets


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestMaxUnpool2dDecompositionE2E:
    """E2E tests for max_unpool2d decomposition"""

    def test_max_unpool2d_e2e(self):
        torch.manual_seed(42)
        x = torch.randn(1, 2, 4, 4)
        pooled, indices = torch.nn.functional.max_pool2d(x, 2, return_indices=True)

        def fn(p, idx):
            return torch.nn.functional.max_unpool2d(p, idx, kernel_size=2)

        compiled_fn = torch.compile(fn, backend="neuron")
        result = compiled_fn(pooled.to("neuron"), indices.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(pooled, indices), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestUnfoldCopyDecompositionE2E:
    """E2E tests for unfold_copy decomposition"""

    @pytest.mark.parametrize(
        "shape,dim,size,step", [((8,), 0, 3, 1), ((4, 8), 1, 4, 2), ((), 0, 1, 1)]
    )
    def test_unfold_copy_e2e(self, shape, dim, size, step):
        torch.manual_seed(42)

        def fn(x):
            return torch.ops.aten.unfold_copy(x, dim, size, step)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSplitWithSizesCopyDecompositionE2E:
    """E2E tests for split_with_sizes_copy decomposition"""

    def test_split_with_sizes_copy_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            parts = torch.ops.aten.split_with_sizes_copy(x, [2, 3, 3], dim=1)
            return parts[0].sum() + parts[1].sum() + parts[2].sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestUnbindCopyDecompositionE2E:
    """E2E tests for unbind_copy decomposition"""

    def test_unbind_copy_e2e(self):
        def fn(x):
            parts = torch.unbind_copy(x, dim=1)
            return parts[0] + 2 * parts[1] + 3 * parts[2]

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 3)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_unbind_copy_out_e2e(self):
        def fn(x, out):
            torch.unbind_copy(x, out=out)

        x_cpu = torch.eye(3)
        out = tuple(torch.zeros(3, device="neuron") for _ in range(3))
        torch.compile(fn, backend="neuron", fullgraph=True)(x_cpu.to("neuron"), out)
        for got, ref in zip(out, torch.unbind(x_cpu), strict=True):
            torch.testing.assert_close(got.cpu(), ref)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAdaptiveAvgPool2dDecompositionE2E:
    """E2E tests for _adaptive_avg_pool2d decomposition"""

    @pytest.mark.parametrize("output_size", [(1, 1), (2, 2), (3, 3)])
    def test_adaptive_avg_pool2d_e2e(self, output_size):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.adaptive_avg_pool2d(x, output_size)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(2, 3, 6, 6)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLogsumexpDecompositionE2E:
    """Test logsumexp decomposition"""

    @pytest.mark.parametrize(
        "shape,dim",
        [
            ((4, 8), 0),
            ((4, 8), 1),
            ((4, 8), -1),
            ((3, 4, 5), 0),
            ((3, 4, 5), 1),
            ((3, 4, 5), 2),
            ((2, 3, 4, 5), -1),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_logsumexp_e2e(self, shape, dim, dtype):
        """Test logsumexp"""
        torch.manual_seed(42)

        def logsumexp_fn(x):
            return torch.logsumexp(x, dim=dim)

        compiled_fn = torch.compile(logsumexp_fn, backend="neuron")

        x_cpu = torch.randn(shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = logsumexp_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("keepdim", [True, False])
    def test_logsumexp_keepdim(self, keepdim):
        """Test logsumexp with keepdim parameter"""
        torch.manual_seed(42)

        def logsumexp_fn(x):
            return torch.logsumexp(x, dim=1, keepdim=keepdim)

        compiled_fn = torch.compile(logsumexp_fn, backend="neuron")

        x_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = logsumexp_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_logsumexp_backward(self):
        """Test logsumexp backward pass"""
        torch.manual_seed(42)

        def logsumexp_and_sum(x):
            return torch.logsumexp(x, dim=1).sum()

        compiled_fn = torch.compile(logsumexp_and_sum, backend="neuron")

        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = logsumexp_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBinaryCrossEntropyDecompositionE2E:
    """Test binary_cross_entropy decomposition"""

    @pytest.mark.parametrize(
        "shape",
        [
            (8,),
            (4, 8),
            (2, 4, 8),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32])
    def test_binary_cross_entropy_e2e(self, shape, dtype):
        """Test binary_cross_entropy"""
        torch.manual_seed(42)

        def bce_fn(input, target):
            return torch.nn.functional.binary_cross_entropy(input, target)

        compiled_fn = torch.compile(bce_fn, backend="neuron")

        input_cpu = torch.sigmoid(torch.randn(shape, dtype=dtype))
        target_cpu = torch.rand(shape, dtype=dtype)
        input_neuron = input_cpu.detach().clone().to("neuron")
        target_neuron = target_cpu.detach().clone().to("neuron")

        result_cpu = bce_fn(input_cpu, target_cpu)
        result_neuron = compiled_fn(input_neuron, target_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_binary_cross_entropy_reduction(self, reduction):
        """Test binary_cross_entropy with different reductions"""
        torch.manual_seed(42)

        def bce_fn(input, target):
            return torch.nn.functional.binary_cross_entropy(input, target, reduction=reduction)

        compiled_fn = torch.compile(bce_fn, backend="neuron")

        input_cpu = torch.sigmoid(torch.randn(4, 8))
        target_cpu = torch.rand(4, 8)
        input_neuron = input_cpu.detach().clone().to("neuron")
        target_neuron = target_cpu.detach().clone().to("neuron")

        result_cpu = bce_fn(input_cpu, target_cpu)
        result_neuron = compiled_fn(input_neuron, target_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNativeBatchNormBackwardDecompositionE2E:
    """Test native_batch_norm_backward decomposition"""

    @pytest.mark.parametrize(
        "shape",
        [
            (2, 3, 4, 4),
            (4, 8, 2, 2),
            (1, 16, 8, 8),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32])
    def test_batch_norm_backward_e2e(self, shape, dtype):
        """Test batch_norm backward"""
        torch.manual_seed(42)
        N, C, H, W = shape

        class BNModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(C)

            def forward(self, x):
                return self.bn(x).sum()

        model_cpu = BNModel()
        model_cpu.train()
        model_neuron = BNModel()
        model_neuron.load_state_dict(model_cpu.state_dict())
        model_neuron.to("neuron")
        model_neuron.train()

        compiled_model = torch.compile(model_neuron, backend="neuron")

        x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = model_cpu(x_cpu)
        loss_neuron = compiled_model(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3)

    def test_batch_norm_1d_backward(self):
        """Test BatchNorm1d backward"""
        torch.manual_seed(42)

        class BN1dModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm1d(8)

            def forward(self, x):
                return self.bn(x).sum()

        model_cpu = BN1dModel()
        model_cpu.train()
        model_neuron = BN1dModel()
        model_neuron.load_state_dict(model_cpu.state_dict())
        model_neuron.to("neuron")
        model_neuron.train()

        compiled_model = torch.compile(model_neuron, backend="neuron")

        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = model_cpu(x_cpu)
        loss_neuron = compiled_model(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestForeachPowDecompositionE2E:
    """Test foreach_pow decomposition"""

    @pytest.mark.parametrize("exponent", [0.5, 2.0, 3.0])
    def test_foreach_pow_e2e(self, exponent):
        """Test foreach_pow"""
        torch.manual_seed(42)

        def foreach_pow_fn(t1, t2):
            tensors = [t1, t2]
            result = torch._foreach_pow(tensors, exponent)
            return result[0].sum() + result[1].sum()

        compiled_fn = torch.compile(foreach_pow_fn, backend="neuron")

        # use positive values for fractional exponents
        t1_cpu = torch.abs(torch.randn(4, 4)) + 0.1
        t2_cpu = torch.abs(torch.randn(3, 3)) + 0.1
        t1_neuron = t1_cpu.detach().clone().to("neuron")
        t2_neuron = t2_cpu.detach().clone().to("neuron")

        result_cpu = foreach_pow_fn(t1_cpu, t2_cpu)
        result_neuron = compiled_fn(t1_neuron, t2_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_foreach_pow_multiple_tensors(self):
        """Test foreach_pow with multiple tensors"""
        torch.manual_seed(42)

        def foreach_pow_fn(t1, t2, t3):
            tensors = [t1, t2, t3]
            result = torch._foreach_pow(tensors, 2.0)
            return sum(r.sum() for r in result)

        compiled_fn = torch.compile(foreach_pow_fn, backend="neuron")

        t1_cpu = torch.randn(2, 3)
        t2_cpu = torch.randn(4, 5)
        t3_cpu = torch.randn(
            6,
        )
        t1_neuron = t1_cpu.detach().clone().to("neuron")
        t2_neuron = t2_cpu.detach().clone().to("neuron")
        t3_neuron = t3_cpu.detach().clone().to("neuron")

        result_cpu = foreach_pow_fn(t1_cpu, t2_cpu, t3_cpu)
        result_neuron = compiled_fn(t1_neuron, t2_neuron, t3_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNansumDecomposition:
    """Test nansum decomposition - not E2E because NAN causes the following error:
    NRT model execution failed, Execution completed with numerical errors (NaN)"""

    def test_nansum_decomposition_registered(self):
        """Test that nansum decomposition is in the table"""
        assert (
            torch.ops.aten.nansum.default in decompositions.neuron_decompositions
        ), "aten.nansum.default not found in neuron_decompositions"

    def test_nansum_is_decomposed(self):
        """Test that nansum is decomposed (not passed through)"""
        captured_ops = []

        def capture_backend(gm, example_inputs):
            for node in gm.graph.nodes:
                if node.op == "call_function":
                    captured_ops.append(node.target)
            return gm.forward

        torch._dynamo.reset()

        @torch.compile(backend=capture_backend, fullgraph=True)
        def fn(x):
            return torch.nansum(x)

        x = torch.tensor([1.0, 2.0, float("nan"), 4.0])
        result = fn(x)

        # check nansum is decomposed
        assert (
            torch.ops.aten.nansum.default not in captured_ops
        ), f"nansum should be decomposed but was found in: {captured_ops}"

        expected = torch.tensor(7.0)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_nansum_with_dim(self, dim):
        """Test nansum with dim parameter"""
        captured_ops = []

        def capture_backend(gm, example_inputs):
            for node in gm.graph.nodes:
                if node.op == "call_function":
                    captured_ops.append(node.target)
            return gm.forward

        torch._dynamo.reset()

        def fn(x):
            return torch.nansum(x, dim=dim)

        compiled_fn = torch.compile(fn, backend=capture_backend, fullgraph=True)

        x = torch.randn(4, 8)
        x[0, 0] = float("nan")
        x[2, 3] = float("nan")

        result = compiled_fn(x)
        expected = fn(x)

        assert torch.ops.aten.nansum.default not in captured_ops
        torch.testing.assert_close(result, expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAddrDecompositionE2E:
    """Test addr decomposition"""

    @pytest.mark.parametrize(
        "m,n",
        [
            (3, 4),
            (5, 5),
            (2, 8),
            (10, 3),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_addr_e2e(self, m, n, dtype):
        """Test addr"""
        torch.manual_seed(42)

        def addr_fn(input, vec1, vec2):
            return torch.addr(input, vec1, vec2)

        compiled_fn = torch.compile(addr_fn, backend="neuron")

        input_cpu = torch.randn(m, n, dtype=dtype)
        vec1_cpu = torch.randn(m, dtype=dtype)
        vec2_cpu = torch.randn(n, dtype=dtype)
        input_neuron = input_cpu.detach().clone().to("neuron")
        vec1_neuron = vec1_cpu.detach().clone().to("neuron")
        vec2_neuron = vec2_cpu.detach().clone().to("neuron")

        result_cpu = addr_fn(input_cpu, vec1_cpu, vec2_cpu)
        result_neuron = compiled_fn(input_neuron, vec1_neuron, vec2_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "alpha,beta",
        [
            (1.0, 1.0),
            (2.0, 0.5),
            (0.0, 1.0),
            (1.0, 0.0),
        ],
    )
    def test_addr_alpha_beta(self, alpha, beta):
        """Test addr with alpha and beta parameters"""
        torch.manual_seed(42)

        def addr_fn(input, vec1, vec2):
            return torch.addr(input, vec1, vec2, alpha=alpha, beta=beta)

        compiled_fn = torch.compile(addr_fn, backend="neuron")

        input_cpu = torch.randn(3, 4)
        vec1_cpu = torch.randn(3)
        vec2_cpu = torch.randn(4)
        input_neuron = input_cpu.detach().clone().to("neuron")
        vec1_neuron = vec1_cpu.detach().clone().to("neuron")
        vec2_neuron = vec2_cpu.detach().clone().to("neuron")

        result_cpu = addr_fn(input_cpu, vec1_cpu, vec2_cpu)
        result_neuron = compiled_fn(input_neuron, vec1_neuron, vec2_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_addr_backward(self):
        """Test addr backward pass"""
        torch.manual_seed(42)

        def addr_and_sum(input, vec1, vec2):
            return torch.addr(input, vec1, vec2).sum()

        compiled_fn = torch.compile(addr_and_sum, backend="neuron")

        input_cpu = torch.randn(3, 4, requires_grad=True)
        vec1_cpu = torch.randn(3, requires_grad=True)
        vec2_cpu = torch.randn(4, requires_grad=True)
        input_neuron = input_cpu.detach().clone().to("neuron").requires_grad_(True)
        vec1_neuron = vec1_cpu.detach().clone().to("neuron").requires_grad_(True)
        vec2_neuron = vec2_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = addr_and_sum(input_cpu, vec1_cpu, vec2_cpu)
        loss_neuron = compiled_fn(input_neuron, vec1_neuron, vec2_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(input_neuron.grad.cpu(), input_cpu.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(vec1_neuron.grad.cpu(), vec1_cpu.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(vec2_neuron.grad.cpu(), vec2_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestRshiftScalarDecompositionE2E:
    """Test right shift decomposition"""

    @pytest.mark.parametrize("shift", [1, 2, 4, 8])
    def test_rshift_e2e(self, shift):
        """Test right shift"""
        torch.manual_seed(42)

        def rshift_fn(x):
            return x >> shift

        compiled_fn = torch.compile(rshift_fn, backend="neuron")

        x_cpu = torch.randint(0, 1000, (4, 8), dtype=torch.int32)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = rshift_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_rshift_dtypes(self, dtype):
        """Test right shift with different dtypes"""
        torch.manual_seed(42)

        def rshift_fn(x):
            return x >> 2

        compiled_fn = torch.compile(rshift_fn, backend="neuron")

        x_cpu = torch.randint(0, 1000, (4, 8), dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = rshift_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    def test_rshift_2d(self):
        """Test right shift on 2D tensor"""
        torch.manual_seed(42)

        def rshift_fn(x):
            return x >> 3

        compiled_fn = torch.compile(rshift_fn, backend="neuron")

        x_cpu = torch.tensor([[8, 16, 32], [64, 128, 256]], dtype=torch.int32)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = rshift_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAsStridedScatterDecompositionE2E:
    """Test as_strided_scatter decomposition"""

    def test_as_strided_scatter_decomposition_registered(self):
        """Test that as_strided_scatter decomposition is in the table"""
        assert (
            torch.ops.aten.as_strided_scatter.default in decompositions.neuron_decompositions
        ), "aten.as_strided_scatter.default not found in neuron_decompositions"

    def test_as_strided_scatter_is_decomposed(self):
        """Test that as_strided_scatter is decomposed (not passed through)"""
        from torch._decomp import get_decompositions

        captured_ops = []

        def capture_backend(gm, example_inputs):
            for node in gm.graph.nodes:
                if node.op == "call_function":
                    captured_ops.append(node.target)
            return gm.forward

        torch._dynamo.reset()

        @torch.compile(backend=capture_backend, fullgraph=True)
        def fn(x, src):
            return torch.as_strided_scatter(x, src, (2, 2), (2, 1), 0)

        x = torch.arange(8, dtype=torch.float32)
        src = torch.full((2, 2), 99.0)
        result = fn(x, src)

        # Verify as_strided_scatter is NOT in captured ops (i.e., it was decomposed)
        assert (
            torch.ops.aten.as_strided_scatter.default not in captured_ops
        ), f"as_strided_scatter should be decomposed but was found in: {captured_ops}"

        # Verify result is correct
        expected = torch.as_strided_scatter(x, src, (2, 2), (2, 1), 0)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "x_size,src_shape,size,stride,offset",
        [
            (8, (2, 2), (2, 2), (2, 1), 0),
            (10, (2,), (2,), (1,), 4),
            (12, (2, 3), (2, 3), (3, 1), 0),
        ],
    )
    def test_as_strided_scatter_decomposition_correctness(
        self, x_size, src_shape, size, stride, offset
    ):
        """Test decomposed as_strided_scatter matches native PyTorch"""
        captured_ops = []

        def capture_backend(gm, example_inputs):
            for node in gm.graph.nodes:
                if node.op == "call_function":
                    captured_ops.append(node.target)
            return gm.forward

        torch._dynamo.reset()

        def fn(x, src):
            return torch.as_strided_scatter(x, src, size, stride, offset)

        compiled_fn = torch.compile(fn, backend=capture_backend, fullgraph=True)

        x = torch.arange(x_size, dtype=torch.float32)
        src = torch.full(src_shape, 99.0)

        result = compiled_fn(x, src)
        expected = fn(x, src)

        assert torch.ops.aten.as_strided_scatter.default not in captured_ops
        torch.testing.assert_close(result, expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestFoldDecompositionE2E:
    """E2E tests for torch.nn.functional.fold using torch.compile with neuron backend"""

    @pytest.mark.parametrize(
        "batch_size,channels,output_size,kernel_size",
        [
            (1, 1, (4, 4), (2, 2)),
            (2, 3, (6, 6), (3, 3)),
            (16, 1, (5, 5), (2, 2)),  # large batch
            (1, 8, (4, 4), (2, 2)),  # multi-channel
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_fold_basic(self, batch_size, channels, output_size, kernel_size, dtype):
        """Test fold with various batch/channel/output/kernel combinations"""
        torch.manual_seed(42)

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        # Input shape for fold: (N, C * prod(kernel_size), L)
        L = 1
        for i in range(2):
            L *= (output_size[i] - kernel_size[i]) + 1
        C_times_K = channels * kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(batch_size, C_times_K, L, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        rtol = 1e-1 if dtype == torch.bfloat16 else rtol
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 3e-1 if dtype == torch.bfloat16 else atol
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "output_size,kernel_size,stride,padding,dilation",
        [
            ((8, 8), (3, 3), 1, 0, 1),  # default params
            ((8, 8), (3, 3), 2, 0, 1),  # stride
            ((6, 6), (3, 3), 1, 1, 1),  # padding
            ((8, 8), (3, 3), 1, 0, 2),  # dilation
            ((10, 10), (3, 3), 2, 1, 1),  # all combined
        ],
    )
    def test_fold_parameters(self, output_size, kernel_size, stride, padding, dilation):
        """Test fold with various parameter combinations"""
        torch.manual_seed(42)

        def fold_fn(x):
            return torch.nn.functional.fold(
                x, output_size, kernel_size, dilation=dilation, padding=padding, stride=stride
            )

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        effective_k0 = (kernel_size[0] - 1) * dilation + 1
        effective_k1 = (kernel_size[1] - 1) * dilation + 1
        L = ((output_size[0] + 2 * padding - effective_k0) // stride + 1) * (
            (output_size[1] + 2 * padding - effective_k1) // stride + 1
        )
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "output_size,kernel_size",
        [
            ((4, 4), (1, 1)),  # 1x1 kernel edge case
            ((6, 8), (2, 3)),  # non-square output and kernel
            ((10, 10), (7, 7)),  # large kernel
        ],
    )
    def test_fold_edge_cases(self, output_size, kernel_size):
        """Test fold with edge cases: 1x1 kernel, non-square dimensions, large kernel"""
        torch.manual_seed(42)

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        L = (output_size[0] - kernel_size[0] + 1) * (output_size[1] - kernel_size[1] + 1)
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_fold_backward(self):
        """Test fold backward pass"""
        torch.manual_seed(42)
        output_size = (4, 4)
        kernel_size = (2, 2)

        def fold_and_sum(x):
            return torch.nn.functional.fold(x, output_size, kernel_size).sum()

        compiled_fn = torch.compile(fold_and_sum, backend="neuron")

        L = (output_size[0] - kernel_size[0] + 1) * (output_size[1] - kernel_size[1] + 1)
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = fold_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_fold_sequential_values(self):
        """Test fold with sequential input values"""
        ipt = torch.arange(36).reshape(1, 9, 4).float()
        ipt_neuron = ipt.detach().to("neuron")

        def fold_fn(x):
            return torch.nn.functional.fold(x, (4, 4), (3, 3))

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        out_cpu = fold_fn(ipt)
        out_neuron = compiled_fn(ipt_neuron).to("cpu")

        torch.testing.assert_close(out_neuron, out_cpu, rtol=1e-4, atol=1e-4)

    def test_fold_unfold_inverse(self):
        """Test that fold and unfold are inverse operations"""
        torch.manual_seed(42)
        output_size = (6, 6)
        kernel_size = (3, 3)

        img = torch.randn(1, 2, 6, 6)

        def unfold_fold_fn(x):
            unfolded = torch.nn.functional.unfold(x, kernel_size)
            folded = torch.nn.functional.fold(unfolded, output_size, kernel_size)
            return folded

        compiled_fn = torch.compile(unfold_fold_fn, backend="neuron")

        img_neuron = img.detach().to("neuron")

        result_cpu = unfold_fold_fn(img)
        result_neuron = compiled_fn(img_neuron).to("cpu")

        torch.testing.assert_close(result_neuron, result_cpu, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.bfloat16]
    )
    def test_fold_single_location(self, dtype):
        """Test fold when only 1 spatial location (kernel size = output size)"""
        torch.manual_seed(42)
        output_size = (3, 3)
        kernel_size = (3, 3)

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        # Only 1 location: L = 1
        L = 1
        C_times_K = 2 * kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-4
        atol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.bfloat16]
    )
    def test_fold_with_negative_values(self, dtype):
        """Test fold with negative input values"""
        torch.manual_seed(42)
        output_size = (4, 4)
        kernel_size = (2, 2)

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        L = (output_size[0] - kernel_size[0] + 1) * (output_size[1] - kernel_size[1] + 1)
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = -torch.abs(torch.randn(1, C_times_K, L, dtype=dtype))  # All negative
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-4
        atol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_fold_mixed_stride_padding(self, dtype):
        """Test fold with non-overlapping windows (stride >= kernel_size)"""
        torch.manual_seed(42)
        output_size = (8, 8)
        kernel_size = (2, 2)
        stride = 2  # Non-overlapping

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size, stride=stride)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        L = ((output_size[0] - kernel_size[0]) // stride + 1) * (
            (output_size[1] - kernel_size[1]) // stride + 1
        )
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(2, C_times_K, L, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_fold_high_dilation(self, dtype):
        """Test fold with high dilation value"""
        torch.manual_seed(42)
        output_size = (12, 12)
        kernel_size = (3, 3)
        dilation = 3

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size, dilation=dilation)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        effective_k0 = (kernel_size[0] - 1) * dilation + 1
        effective_k1 = (kernel_size[1] - 1) * dilation + 1
        L = (output_size[0] - effective_k0 + 1) * (output_size[1] - effective_k1 + 1)
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        rtol = 1e-1 if dtype == torch.bfloat16 else rtol
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 5e-2 if dtype == torch.bfloat16 else atol
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
    def test_fold_extreme_aspect_ratio(self, dtype):
        """Test fold with extreme aspect ratio and higher precision dtypes"""
        torch.manual_seed(42)
        output_size = (2, 16)  # 1:8 aspect ratio
        kernel_size = (2, 3)

        def fold_fn(x):
            return torch.nn.functional.fold(x, output_size, kernel_size)

        compiled_fn = torch.compile(fold_fn, backend="neuron")

        L = (output_size[0] - kernel_size[0] + 1) * (output_size[1] - kernel_size[1] + 1)
        C_times_K = kernel_size[0] * kernel_size[1]

        x_cpu = torch.randn(1, C_times_K, L, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        rtol = 2e-2 if dtype == torch.bfloat16 else rtol
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 2e-2 if dtype == torch.bfloat16 else atol
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestUnfoldDecompositionE2E:
    """E2E tests for torch.nn.functional.unfold (aten::im2col) via torch.compile.

    Complements the fold (col2im) suite above. Covers the general overlapping
    gather path and — the case the customer's windowed-attention reshape hits —
    the non-overlapping ``kernel == stride`` fast path that lowers to a
    view+permute with no gather.
    """

    @pytest.mark.parametrize(
        "shape,kernel_size,stride,padding,dilation",
        [
            ((1, 1, 4, 4), (2, 2), 1, 0, 1),  # default overlapping
            ((2, 3, 8, 8), (3, 3), 2, 1, 1),  # stride + padding, overlapping
            ((1, 2, 8, 8), (3, 3), 1, 0, 2),  # dilation
            ((2, 4, 10, 10), (3, 3), 2, 1, 1),  # all combined
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_unfold_general(self, shape, kernel_size, stride, padding, dilation, dtype):
        torch.manual_seed(42)

        def unfold_fn(x):
            return torch.nn.functional.unfold(
                x, kernel_size, dilation=dilation, padding=padding, stride=stride
            )

        compiled_fn = torch.compile(unfold_fn, backend="neuron")
        x_cpu = torch.randn(*shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = unfold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-1 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        atol = 3e-1 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "shape,kernel_size",
        [
            ((2, 3, 8, 8), (2, 2)),  # tiles 4x4 blocks exactly
            ((1, 4, 12, 9), (4, 3)),  # non-square kernel tiling exactly
            ((2, 8, 6, 6), (3, 3)),  # multi-channel exact tiling
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_unfold_non_overlapping_fastpath(self, shape, kernel_size, dtype):
        """kernel == stride, unit dilation, exact tiling -> view+permute, no gather."""
        torch.manual_seed(42)

        def unfold_fn(x):
            return torch.nn.functional.unfold(x, kernel_size, stride=kernel_size)

        compiled_fn = torch.compile(unfold_fn, backend="neuron")
        x_cpu = torch.randn(*shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = unfold_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    def test_unfold_backward(self):
        """unfold backward (col2im) matches CPU."""
        torch.manual_seed(42)

        def unfold_sum(x):
            return torch.nn.functional.unfold(x, (2, 2), stride=2).sum()

        compiled_fn = torch.compile(unfold_sum, backend="neuron")
        x_cpu = torch.randn(1, 3, 8, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        unfold_sum(x_cpu).backward()
        compiled_fn(x_neuron).backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_registered(self):
        assert torch.ops.aten.im2col.default in decompositions.neuron_decompositions
        assert torch.ops.aten.col2im.default in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestFoldOverlapAccumulation:
    """Regression guard for col2im overlap accumulation (ticket NCF-486).

    ``col2im`` lowers to ``stablehlo.scatter`` with an add reduction over
    non-unique indices. A compiler bug once rewrote that add scatter to a plain
    store, so overlapping fold windows overwrote instead of summed. The result
    was still close in magnitude, so a loose tolerance hid it.

    These tests use overlapping windows (``stride < kernel``) and integer
    payloads, then compare bit-exact. A dropped add reduction changes an integer
    sum by a whole unit, so an exact compare fails hard.
    """

    def test_overlap_accumulation_exact(self):
        """Exact NCF-486 case: fold((4,4),(3,3)) of arange, known-correct sums."""
        x = torch.arange(36, dtype=torch.float32).reshape(1, 9, 4)

        def fold_fn(t):
            return torch.nn.functional.fold(t, (4, 4), (3, 3))

        compiled_fn = torch.compile(fold_fn, backend="neuron")
        result_neuron = compiled_fn(x.detach().to("neuron")).cpu()

        # Overlapping 3x3 windows on a 4x4 image. The interior pixels sum many
        # taps; an overwrite bug would drop those sums.
        expected = torch.tensor(
            [
                [0.0, 5.0, 13.0, 9.0],
                [14.0, 38.0, 54.0, 32.0],
                [38.0, 86.0, 102.0, 56.0],
                [26.0, 57.0, 65.0, 35.0],
            ]
        ).reshape(1, 1, 4, 4)
        torch.testing.assert_close(result_neuron, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "output_size,kernel_size,stride",
        [
            ((5, 5), (3, 3), 1),  # heavy overlap, up to 9 taps per pixel
            ((7, 7), (3, 3), 2),  # partial overlap
            ((6, 8), (2, 3), 1),  # non-square, overlap
        ],
    )
    def test_overlap_accumulation_dtypes(self, dtype, output_size, kernel_size, stride):
        """Overlapping fold, integer payloads, bit-exact against CPU.

        Small integers stay exact in fp16/bf16 (sums stay below the exact-integer
        limit), so an exact compare is legitimate and catches a dropped add.
        """
        torch.manual_seed(0)
        ho = (output_size[0] - kernel_size[0]) // stride + 1
        wo = (output_size[1] - kernel_size[1]) // stride + 1
        c_times_k = kernel_size[0] * kernel_size[1]
        # Bound the payload so every accumulated sum stays exact in bf16 (< 256).
        x_cpu = torch.randint(-4, 5, (1, c_times_k, ho * wo)).to(dtype)

        def fold_fn(t):
            return torch.nn.functional.fold(t, output_size, kernel_size, stride=stride)

        compiled_fn = torch.compile(fold_fn, backend="neuron")
        result_cpu = fold_fn(x_cpu)
        result_neuron = compiled_fn(x_cpu.detach().clone().to("neuron")).cpu()
        torch.testing.assert_close(result_neuron, result_cpu, rtol=0, atol=0)

    def test_backward_overlap_accumulation_exact(self):
        """unfold backward is col2im. Overlapping windows must sum the gradient."""
        torch.manual_seed(0)
        # Overlapping 3x3 windows, unit stride: interior gradients accumulate.
        x_cpu = torch.randint(-4, 5, (1, 2, 5, 5)).float().requires_grad_(True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        def unfold_sum(t):
            return (torch.nn.functional.unfold(t, (3, 3)) ** 2).sum()

        compiled_fn = torch.compile(unfold_sum, backend="neuron")
        unfold_sum(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSelectBackwardDecompositionE2E:
    """End-to-end tests for select_backward decomposition using torch.compile with neuron backend"""

    @pytest.mark.parametrize(
        "shape,dim,index",
        [
            ((4, 5), 0, 0),  # 2D, select first row
            ((4, 5), 0, 2),  # 2D, select middle row
            ((4, 5), 1, 3),  # 2D, select column
            ((3, 4, 5), 0, 1),  # 3D, select along dim 0
            ((3, 4, 5), 1, 2),  # 3D, select along dim 1
            ((3, 4, 5), 2, 0),  # 3D, select along dim 2
            ((2, 3, 4, 5), 0, 0),  # 4D, select along dim 0
            ((2, 3, 4, 5), 2, 1),  # 4D, select along dim 2
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_select_backward_e2e(self, shape, dim, index, dtype):
        """Test select_backward via torch.compile with neuron backend"""
        torch.manual_seed(42)

        # Define a function that uses select and computes loss
        def select_and_sum(x):
            selected = torch.select(x, dim, index)
            return selected.sum()

        # Compile with neuron backend
        compiled_fn = torch.compile(select_and_sum, backend="neuron")

        # Create input tensors
        x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        # Forward pass on CPU
        loss_cpu = select_and_sum(x_cpu)
        # Forward pass on Neuron (compiled)
        loss_neuron = compiled_fn(x_neuron)

        # Backward pass
        loss_cpu.backward()
        loss_neuron.backward()

        # Compare gradients
        rtol = 1e-3 if dtype == torch.float16 else 1e-4
        atol = 1e-3 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dim", [0, 1, -1, -2])
    def test_select_backward_negative_dim(self, dim):
        """Test select_backward with negative dimensions"""
        torch.manual_seed(42)
        shape = (3, 4, 5)
        index = 1

        def select_and_sum(x):
            selected = torch.select(x, dim, index)
            return selected.sum()

        compiled_fn = torch.compile(select_and_sum, backend="neuron")

        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = select_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_select_backward_with_computation(self):
        """Test select_backward with additional computation after select"""
        torch.manual_seed(42)

        def compute_with_select(x):
            # Select a row and do some computation
            selected = torch.select(x, 0, 1)
            result = selected * 2 + 1
            return result.sum()

        compiled_fn = torch.compile(compute_with_select, backend="neuron")

        x_cpu = torch.randn(4, 5, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = compute_with_select(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_select_backward_multiple_selects(self):
        """Test select_backward with multiple select operations"""
        torch.manual_seed(42)

        def multiple_selects(x):
            s1 = torch.select(x, 0, 0)
            s2 = torch.select(x, 0, 2)
            return (s1 + s2).sum()

        compiled_fn = torch.compile(multiple_selects, backend="neuron")

        x_cpu = torch.randn(4, 5, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = multiple_selects(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


class TestSliceBackwardDecomposition:
    """Direct tests for the slice_backward decomposition function.

    The fast path replaces zeros + slice_scatter (lowers to stablehlo.scatter)
    with constant_pad_nd (lowers to stablehlo.pad). RoPE backward hits this
    path 4x per layer.
    """

    @pytest.mark.parametrize(
        "input_sizes,dim,start,end",
        [
            ([1, 8, 4096, 128], 3, 0, 64),  # RoPE backward shape: pad upper half
            ([1, 8, 4096, 128], 3, 64, 128),  # RoPE backward shape: pad lower half
            ([4, 6], 0, 1, 3),  # 2D, slice first dim
            ([4, 6], 1, 2, 5),  # 2D, slice last dim
            ([8], 0, 2, 6),  # 1D
            ([3, 4, 5], 1, 1, 3),  # 3D, middle dim
        ],
    )
    def test_fast_path_matches_pytorch(self, input_sizes, dim, start, end):
        """Fast path output must match PyTorch's slice_backward for step=1."""
        torch.manual_seed(42)
        sliced_shape = list(input_sizes)
        sliced_shape[dim] = end - start
        grad_output = torch.randn(sliced_shape)

        ours = decompositions.slice_backward_decomposition(
            grad_output, input_sizes, dim, start, end, 1
        )
        # PyTorch's reference C++ implementation
        reference = torch.ops.aten.slice_backward(grad_output, input_sizes, dim, start, end, 1)

        assert ours is not NotImplemented
        torch.testing.assert_close(ours, reference)

    def test_fast_path_handles_negative_indices(self):
        """Negative start follows Python slice semantics: -3 -> 5+(-3)=2."""
        torch.manual_seed(42)
        input_sizes = [5, 4]
        # x[-3:, :] selects rows 2..5 along dim 0; grad has shape (3, 4)
        grad_output = torch.randn(3, 4)
        ours = decompositions.slice_backward_decomposition(grad_output, input_sizes, 0, -3, 5, 1)
        reference = torch.ops.aten.slice_backward(grad_output, input_sizes, 0, -3, 5, 1)
        assert ours is not NotImplemented
        torch.testing.assert_close(ours, reference)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.bool])
    def test_strided_matches_pytorch(self, dtype):
        """Strided slices must match PyTorch for clamped, empty, and uneven bounds."""
        big = sys.maxsize
        for input_sizes, dim, start, end, step in itertools.product(
            [[7], [0], [1], [3, 5], [4, 0, 3], [2, 1, 9]],
            [0, -1],
            [-big, -3, 0, 1, 4, 8, big],
            [-big, -1, 0, 3, 5, 9, big],
            [2, 3, 7, 10, 10**7],
        ):
            grad_shape = torch.ops.aten.slice(torch.empty(input_sizes), dim, start, end, step).shape
            grad_output = (torch.randn(grad_shape) * 4).to(dtype)
            args = (input_sizes, dim, start, end, step)
            ours = decompositions.slice_backward_decomposition(grad_output, *args)
            reference = torch.ops.aten.slice_backward(grad_output, *args)
            assert ours.dtype == reference.dtype
            torch.testing.assert_close(ours, reference, rtol=0, atol=0, msg=str(args))

    def test_strided_non_contiguous_grad(self):
        grad_output = torch.randn(6, 8).t()
        ours = decompositions.slice_backward_decomposition(grad_output, [8, 17], 1, 1, 100, 3)
        reference = torch.ops.aten.slice_backward(grad_output, [8, 17], 1, 1, 100, 3)
        torch.testing.assert_close(ours, reference, rtol=0, atol=0)

    @pytest.mark.parametrize("start", [0, 1])
    def test_strided_avoids_scatter(self, start):
        """A static strided slice must trace to pads, without scatter."""
        from torch.fx.experimental.proxy_tensor import make_fx

        grad_output = torch.randn(4, 720)
        gm = make_fx(
            lambda g: decompositions.slice_backward_decomposition(
                g, [4, 1440], -1, start, sys.maxsize, 2
            )
        )(grad_output)
        targets = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
        assert not any("scatter" in t for t in targets), targets
        assert "aten.constant_pad_nd.default" in targets

    def test_strided_outer_dim_keeps_slice_scatter(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(lambda g: decompositions.slice_backward_decomposition(g, [8, 6], 0, 1, 8, 2))(
            torch.randn(4, 6)
        )
        targets = {str(n.target) for n in gm.graph.nodes if n.op == "call_function"}
        assert "aten.slice_scatter.default" in targets, targets

    def test_strided_large_step_pads_once(self):
        """A step larger than the slice span must not build a step-wide intermediate."""
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(
            lambda g: decompositions.slice_backward_decomposition(
                g, [4, 1440], 1, 3, sys.maxsize, 10**7
            )
        )(torch.randn(4, 1))
        pads = [n for n in gm.graph.nodes if n.target == torch.ops.aten.constant_pad_nd.default]
        assert len(pads) == 1
        assert tuple(pads[0].meta["val"].shape) == (4, 1440)

    def test_not_in_default_decomposition_table(self):
        """slice_backward must NOT use PyTorch's default — that produces stablehlo.scatter."""
        # The base table delegates to PyTorch defaults for any op listed at module load time.
        # Our custom decomposition must be present and registered.
        assert torch.ops.aten.slice_backward.default in decompositions.neuron_decompositions
        assert (
            decompositions.neuron_decompositions[torch.ops.aten.slice_backward.default]
            is decompositions.slice_backward_decomposition
        )


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSliceBackwardDecompositionE2E:
    """End-to-end tests for slice_backward decomposition using torch.compile with neuron backend"""

    @pytest.mark.parametrize(
        "shape,slices",
        [
            ((8,), (slice(2, 6),)),  # 1D slice
            ((4, 5), (slice(1, 3),)),  # 2D, slice first dim
            ((4, 5), (slice(None), slice(1, 4))),  # 2D, slice second dim
            ((4, 5), (slice(0, 2), slice(1, 4))),  # 2D, slice both dims
            ((3, 4, 5), (slice(1, 3),)),  # 3D, slice first dim
            ((3, 4, 5), (slice(None), slice(1, 3), slice(2, 4))),  # 3D, multiple slices
            ((2, 3, 4, 5), (slice(None), slice(1, 2), slice(None), slice(2, 4))),  # 4D
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_slice_backward_e2e(self, shape, slices, dtype):
        """Test slice_backward via torch.compile with neuron backend"""
        torch.manual_seed(42)

        # Define a function that uses slicing and computes loss
        def slice_and_sum(x):
            sliced = x[slices]
            return sliced.sum()

        # Compile with neuron backend
        compiled_fn = torch.compile(slice_and_sum, backend="neuron")

        # Create input tensors
        x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        # Forward pass on CPU
        loss_cpu = slice_and_sum(x_cpu)
        # Forward pass on Neuron (compiled)
        loss_neuron = compiled_fn(x_neuron)

        # Backward pass
        loss_cpu.backward()
        loss_neuron.backward()

        # Compare gradients
        rtol = 1e-3 if dtype == torch.float16 else 1e-4
        atol = 1e-3 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "start,end,step",
        [
            (0, 4, 1),  # Basic slice
            (1, 5, 1),  # Offset start
            (0, 6, 2),  # Strided slice
            (1, 7, 2),  # Strided with offset
            (None, 4, 1),  # None start
            (2, None, 1),  # None end
            (None, None, 2),  # None start and end with stride
        ],
    )
    def test_slice_backward_step_variations(self, start, end, step):
        """Test slice_backward with various step/stride values"""
        torch.manual_seed(42)
        shape = (8, 6)

        def slice_and_sum(x):
            sliced = x[start:end:step, :]
            return sliced.sum()

        compiled_fn = torch.compile(slice_and_sum, backend="neuron")

        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = slice_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_slice_backward_interleaved_halves(self, dtype):
        """The backward of x[..., ::2] and x[..., 1::2] must match CPU."""
        torch.manual_seed(42)

        def swiglu_like(x):
            return (x[..., ::2] * torch.sigmoid(x[..., 1::2])).sum()

        compiled_fn = torch.compile(swiglu_like, backend="neuron", fullgraph=True)

        x_cpu = torch.randn(64, 1440, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        swiglu_like(x_cpu).backward()
        compiled_fn(x_neuron).backward()

        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=tol, atol=tol)

    def test_slice_backward_negative_indices(self):
        """Test slice_backward with negative indices"""
        torch.manual_seed(42)

        def slice_and_sum(x):
            # Use negative indices
            sliced = x[-3:, :-1]
            return sliced.sum()

        compiled_fn = torch.compile(slice_and_sum, backend="neuron")

        x_cpu = torch.randn(5, 4, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = slice_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_slice_backward_with_computation(self):
        """Test slice_backward with additional computation after slice"""
        torch.manual_seed(42)

        def compute_with_slice(x):
            sliced = x[1:3, 2:5]
            result = sliced * 3 - 2
            return result.sum()

        compiled_fn = torch.compile(compute_with_slice, backend="neuron")

        x_cpu = torch.randn(4, 6, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = compute_with_slice(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_slice_backward_multiple_slices(self):
        """Test slice_backward with multiple slice operations"""
        torch.manual_seed(42)

        def multiple_slices(x):
            s1 = x[:2, :3]
            s2 = x[2:, 3:]
            return s1.sum() + s2.sum()

        compiled_fn = torch.compile(multiple_slices, backend="neuron")

        x_cpu = torch.randn(4, 6, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = multiple_slices(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_slice_backward_overlapping_slices(self):
        """Test slice_backward with overlapping slice regions"""
        torch.manual_seed(42)

        def overlapping_slices(x):
            s1 = x[0:3, :]
            s2 = x[1:4, :]
            return s1.sum() + s2.sum()

        compiled_fn = torch.compile(overlapping_slices, backend="neuron")

        x_cpu = torch.randn(5, 4, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = overlapping_slices(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_slice_backward_combined_with_select(self):
        """Test slice_backward combined with select operation"""
        torch.manual_seed(42)

        def slice_and_select(x):
            sliced = x[1:3, :]
            selected = torch.select(sliced, 0, 0)
            return selected.sum()

        compiled_fn = torch.compile(slice_and_select, backend="neuron")

        x_cpu = torch.randn(4, 5, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = slice_and_select(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


class TestAvgPool3dBackwardDecomposition:
    """Tests for avg_pool3d_backward decomposition.

    Matches aten's avg_pool3d_backward for the count_include_pad=True / no-pad
    cases the decomposition supports.
    """

    @pytest.mark.parametrize(
        "shape,kernel,stride,padding",
        [
            ((1, 2, 4, 4, 4), 2, 2, 0),  # non-overlapping
            ((2, 3, 6, 6, 6), 3, 1, 0),  # overlapping windows
            ((1, 1, 5, 5, 5), 2, 1, 0),  # odd input, unit stride
            ((1, 2, 4, 4, 4), 2, 2, 1),  # with padding
        ],
    )
    def test_matches_aten(self, shape, kernel, stride, padding):
        F = torch.nn.functional
        x = torch.randn(*shape, dtype=torch.float64)
        k, s, p = [kernel] * 3, [stride] * 3, [padding] * 3
        out = F.avg_pool3d(x, k, s, p)
        grad_output = torch.randn_like(out)

        result = decompositions.avg_pool3d_backward_decomposition(
            grad_output, x, k, s, p, False, True, None
        )
        expected = torch.ops.aten.avg_pool3d_backward.default(
            grad_output, x, k, s, p, False, True, None
        )
        torch.testing.assert_close(result, expected)

    def test_divisor_override(self):
        """divisor_override replaces the window-size divisor."""
        F = torch.nn.functional
        x = torch.randn(1, 2, 4, 4, 4, dtype=torch.float64)
        k, s, p = [2, 2, 2], [2, 2, 2], [0, 0, 0]
        out = F.avg_pool3d(x, k, s, p, divisor_override=5)
        grad_output = torch.randn_like(out)

        result = decompositions.avg_pool3d_backward_decomposition(
            grad_output, x, k, s, p, False, True, 5
        )
        expected = torch.ops.aten.avg_pool3d_backward.default(
            grad_output, x, k, s, p, False, True, 5
        )
        torch.testing.assert_close(result, expected)

    def test_registered(self):
        assert torch.ops.aten.avg_pool3d_backward.default in decompositions.neuron_decompositions


class TestMaxPool3dWithIndicesDecomposition:
    """Tests for max_pool3d_with_indices forward + backward decompositions."""

    @pytest.mark.parametrize(
        "shape,kernel,stride,padding",
        [
            ((1, 2, 4, 4, 4), 2, 2, 0),  # non-overlapping
            ((2, 3, 6, 6, 6), 3, 1, 0),  # overlapping windows
            ((1, 1, 5, 5, 5), 2, 1, 1),  # with padding
        ],
    )
    def test_forward_matches_aten(self, shape, kernel, stride, padding):
        """Forward returns values and flat (D*H*W) indices matching aten."""
        x = torch.randn(*shape, dtype=torch.float64)
        k, s, p, d = [kernel] * 3, [stride] * 3, [padding] * 3, [1, 1, 1]

        values, indices = decompositions.max_pool3d_with_indices_decomposition(x, k, s, p, d, False)
        exp_values, exp_indices = torch.ops.aten.max_pool3d_with_indices.default(
            x, k, s, p, d, False
        )
        torch.testing.assert_close(values, exp_values)
        assert torch.equal(indices, exp_indices)

    @pytest.mark.parametrize(
        "shape,kernel,stride,padding",
        [
            ((1, 2, 4, 4, 4), 2, 2, 0),
            ((2, 3, 6, 6, 6), 3, 1, 0),
        ],
    )
    def test_backward_matches_aten(self, shape, kernel, stride, padding):
        """Backward scatter-adds gradients to the winning positions."""
        x = torch.randn(*shape, dtype=torch.float64)
        k, s, p, d = [kernel] * 3, [stride] * 3, [padding] * 3, [1, 1, 1]
        _, indices = torch.ops.aten.max_pool3d_with_indices.default(x, k, s, p, d, False)
        grad_output = torch.randn(*indices.shape, dtype=torch.float64)

        result = decompositions.max_pool3d_with_indices_backward_decomposition(
            grad_output, x, k, s, p, d, False, indices
        )
        expected = torch.ops.aten.max_pool3d_with_indices_backward.default(
            grad_output, x, k, s, p, d, False, indices
        )
        torch.testing.assert_close(result, expected)

    def test_dilation_falls_through(self):
        """dilation != 1 is unsupported; decomposition returns NotImplemented."""
        x = torch.randn(1, 2, 4, 4, 4, dtype=torch.float64)
        result = decompositions.max_pool3d_with_indices_decomposition(
            x, [2, 2, 2], [2, 2, 2], [0, 0, 0], [2, 2, 2], False
        )
        assert result is NotImplemented

    def test_ceil_mode_falls_through(self):
        """ceil_mode=True is unsupported; decomposition returns NotImplemented."""
        x = torch.randn(1, 2, 5, 5, 5, dtype=torch.float64)
        result = decompositions.max_pool3d_with_indices_decomposition(
            x, [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1], True
        )
        assert result is NotImplemented

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.max_pool3d_with_indices.default,
            torch.ops.aten.max_pool3d_with_indices_backward.default,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestPool3dDecompositionsE2E:
    """End-to-end tests for the 3d pooling decompositions via torch.compile

    The forward pass exercises ``max_pool3d_with_indices`` and ``avg_pool3d``;
    the backward pass fires ``max_pool3d_with_indices_backward`` and
    ``avg_pool3d_backward`` through autograd. Grads are compared against the
    eager CPU reference.
    """

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "shape,kernel,stride,padding",
        [
            ((1, 2, 4, 4, 4), 2, 2, 0),  # non-overlapping
            ((1, 2, 4, 4, 4), 2, 2, 1),  # with padding
        ],
    )
    def test_avg_pool3d_backward_e2e(self, shape, kernel, stride, padding, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.avg_pool3d(x, kernel, stride, padding).sum()

        compiled_fn = torch.compile(fn, backend="neuron")

        # CPU avg_pool3d has no bfloat16 kernel, so the reference is always fp32;
        # the Neuron path runs in the target dtype and is compared against it.
        x_cpu = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to(dtype).to("neuron").requires_grad_(True)

        loss_cpu = fn(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(loss_neuron.cpu().float(), loss_cpu, rtol=tol, atol=tol)
        torch.testing.assert_close(x_neuron.grad.cpu().float(), x_cpu.grad, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "shape,kernel,stride,padding",
        [
            ((1, 2, 4, 4, 4), 2, 2, 0),  # non-overlapping
            ((2, 3, 6, 6, 6), 3, 1, 0),  # overlapping windows
        ],
    )
    def test_max_pool3d_backward_e2e(self, shape, kernel, stride, padding, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.max_pool3d(x, kernel, stride, padding).sum()

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(*shape, dtype=dtype, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = fn(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(loss_neuron.cpu(), loss_cpu, rtol=tol, atol=tol)
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestEluDecompositionE2E:
    """End-to-end tests for elu decomposition using torch.compile with neuron backend"""

    @pytest.mark.parametrize(
        "shape",
        [
            (8,),
            (4, 8),
            (2, 4, 8),
            (2, 3, 4, 5),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_elu_e2e(self, shape, dtype):
        """Test elu via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def elu_fn(x):
            return torch.nn.functional.elu(x)

        compiled_fn = torch.compile(elu_fn, backend="neuron")

        x_cpu = torch.randn(shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = elu_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
    def test_elu_alpha(self, alpha):
        """Test elu with different alpha values"""
        torch.manual_seed(42)

        def elu_fn(x):
            return torch.nn.functional.elu(x, alpha=alpha)

        compiled_fn = torch.compile(elu_fn, backend="neuron")

        x_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = elu_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_elu_backward(self):
        """Test elu backward pass"""
        torch.manual_seed(42)

        def elu_and_sum(x):
            return torch.nn.functional.elu(x).sum()

        compiled_fn = torch.compile(elu_and_sum, backend="neuron")

        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        loss_cpu = elu_and_sum(x_cpu)
        loss_neuron = compiled_fn(x_neuron)

        loss_cpu.backward()
        loss_neuron.backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestArgsortDecompositionE2E:
    """Tests for argsort decomposition"""

    def test_argsort_basic_accuracy(self):
        """Test argsort decomposition accuracy"""
        input_tensor = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0])
        result = decompositions.argsort_decomposition(input_tensor)
        expected = torch.argsort(input_tensor)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("descending", [False, True])
    def test_argsort_dim_descending(self, dim, descending):
        """Test argsort with different dimensions and descending parameter"""
        input_tensor = torch.randn(4, 5)
        result = decompositions.argsort_decomposition(input_tensor, dim=dim, descending=descending)
        expected = torch.argsort(input_tensor, dim=dim, descending=descending)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64]
    )
    def test_argsort_dtypes(self, dtype):
        """Test argsort with various dtypes"""
        torch.manual_seed(42)
        if dtype in [torch.int32, torch.int64]:
            input_tensor = torch.randint(-100, 100, (10,), dtype=dtype)
        else:
            input_tensor = torch.randn(10, dtype=dtype)
        result = decompositions.argsort_decomposition(input_tensor)
        expected = torch.argsort(input_tensor)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("stable", [False, True])
    def test_argsort_stable(self, stable):
        """Test argsort with stable parameter"""
        input_tensor = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0])
        result = decompositions.argsort_decomposition(input_tensor, stable=stable)
        expected = torch.argsort(input_tensor, stable=stable)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "shape",
        [
            (8,),
            (4, 8),
            (2, 4, 8),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_argsort_e2e(self, shape, dtype):
        """Test argsort accuracy via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def argsort_fn(x):
            return torch.argsort(x)

        compiled_fn = torch.compile(argsort_fn, backend="neuron")

        x_cpu = torch.randn(shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = argsort_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("descending", [False, True])
    def test_argsort_dim_descending_e2e(self, dim, descending):
        """Test argsort with different dimensions and descending parameter via torch.compile"""
        torch.manual_seed(42)

        def argsort_fn(x):
            return torch.argsort(x, dim=dim, descending=descending)

        compiled_fn = torch.compile(argsort_fn, backend="neuron")

        x_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = argsort_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestArgmaxE2E:
    """Tests for argmax, which lowers to the AwsNeuronArgMax custom call."""

    @pytest.mark.parametrize(
        "shape",
        [
            (8,),
            (4, 8),
            (2, 4, 8),
            (1, 1, 32000),
            (1, 1, 128256),
            (8, 1, 32000),
            (32, 50257),
        ],
    )
    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64],
    )
    def test_argmax_e2e(self, shape, dtype):
        """Test argmax accuracy via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def argmax_fn(x):
            return torch.argmax(x, dim=-1, keepdim=True)

        compiled_fn = torch.compile(argmax_fn, backend="neuron")

        if dtype in (torch.int32, torch.int64):
            x_cpu = torch.randint(-100, 100, shape, dtype=dtype)
        else:
            x_cpu = torch.randn(shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = argmax_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_argmax_dim_keepdim_e2e(self, dim, keepdim):
        """Test argmax with different dimensions and keepdim via torch.compile"""
        torch.manual_seed(42)

        def argmax_fn(x):
            return torch.argmax(x, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(argmax_fn, backend="neuron")

        x_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = argmax_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("shape", [(8,), (4, 5), (2, 3, 4)])
    def test_argmax_no_dim_e2e(self, shape):
        """argmax with no dim reduces over the flattened tensor and returns a scalar."""
        torch.manual_seed(42)

        def argmax_fn(x):
            return torch.argmax(x)

        compiled_fn = torch.compile(argmax_fn, backend="neuron")

        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = argmax_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        assert result_cpu.shape == ()
        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    def test_argmax_llm_decode_pattern(self):
        """Test the exact pattern used in LLM greedy decode: logits[:, -1, :].argmax(dim=-1)"""
        torch.manual_seed(42)

        def greedy_decode(logits):
            return logits[:, -1, :].argmax(dim=-1, keepdim=True)

        compiled_fn = torch.compile(greedy_decode, backend="neuron")

        logits_cpu = torch.randn(1, 1, 32000, dtype=torch.bfloat16)
        logits_neuron = logits_cpu.detach().clone().to("neuron")

        result_cpu = greedy_decode(logits_cpu)
        result_neuron = compiled_fn(logits_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestHistcDecompositionE2E:
    """Tests for histc decomposition"""

    def test_histc_basic_accuracy(self):
        """Test histc decomposition accuracy"""
        input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        result = decompositions.histc_decomposition(input_tensor, bins=5, min=0, max=6)
        expected = torch.histc(input_tensor, bins=5, min=0, max=6)
        torch.testing.assert_close(result, expected)

    def test_histc_auto_range(self):
        """Test histc with automatic range detection (min=max triggers auto-detect)"""
        torch.manual_seed(42)
        input_tensor = torch.randn(50)
        result = decompositions.histc_decomposition(input_tensor, bins=10, min=0, max=0)
        expected = torch.histc(input_tensor, bins=10, min=0, max=0)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_histc_edge_and_out_of_range(self):
        """Test histc with edge values and out-of-range values"""
        input_tensor = torch.tensor([-1.0, 0.0, 2.5, 5.0, 6.0])
        result = decompositions.histc_decomposition(input_tensor, bins=5, min=0, max=5)
        expected = torch.histc(input_tensor, bins=5, min=0, max=5)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_histc_identical_values(self):
        """Test histc when all input values are identical (division by zero case)"""
        input_tensor = torch.tensor([3.0, 3.0, 3.0, 3.0, 3.0])
        result = decompositions.histc_decomposition(input_tensor, bins=5, min=0, max=0)
        expected = torch.histc(input_tensor, bins=5, min=0, max=0)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_histc_dtypes(self, dtype):
        """Test histc with various dtypes"""
        torch.manual_seed(42)
        input_tensor = torch.randn(50, dtype=dtype)
        result = decompositions.histc_decomposition(input_tensor, bins=10, min=-3, max=3)
        expected = torch.histc(input_tensor, bins=10, min=-3, max=3)
        # histc returns the same dtype as the input
        assert result.dtype == dtype
        assert expected.dtype == dtype
        assert torch.equal(result, expected)

    @pytest.mark.parametrize(
        "dtype, bins",
        [(torch.float16, 100), (torch.bfloat16, 100), (torch.bfloat16, 257), (torch.float16, 2049)],
    )
    def test_histc_low_precision_bin_edges(self, dtype, bins):
        """Values next to a bin edge land in the CPU bin after per-step rounding, also when
        ``bins`` itself rounds in the input dtype."""
        x = (torch.rand(2000, generator=torch.Generator().manual_seed(0)) * 18 - 9).to(dtype)
        result = decompositions.histc_decomposition(x, bins=bins, min=-10, max=0)
        assert torch.equal(result, torch.histc(x, bins=bins, min=-10, max=0))

    @pytest.mark.parametrize("shape", [(4, 8), (2, 3, 5)])
    def test_histc_flattens_input(self, shape):
        """Multi-dimensional input is counted like its flattened values."""
        x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
        result = decompositions.histc_decomposition(x, bins=6, min=-2, max=2)
        assert result.shape == (6,)
        assert torch.equal(result, torch.histc(x, bins=6, min=-2, max=2))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_histc_identical_values_expand_by_one(self, dtype):
        """An all-equal input widens the range by 1 on each side, as ATen does."""
        x = torch.full((5,), 3.0, dtype=dtype)
        for bins in (2, 3, 4):
            result = decompositions.histc_decomposition(x, bins=bins)
            assert result.dtype == dtype
            assert torch.equal(result, torch.histc(x, bins=bins))
        explicit = decompositions.histc_decomposition(
            torch.tensor([2.0, 2.5, 4.0]), bins=4, min=3, max=3
        )
        assert torch.equal(
            explicit, torch.histc(torch.tensor([2.0, 2.5, 4.0]), bins=4, min=3, max=3)
        )

    @pytest.mark.parametrize(
        "x, lo, hi",
        [
            ([0.0, 1.0], float("-inf"), 0.0),
            ([0.0, 1.0], 0.0, float("nan")),
        ],
    )
    def test_histc_non_finite_range_raises(self, x, lo, hi):
        """An explicit range that is not finite raises the ATen error."""
        x = torch.tensor(x)
        with pytest.raises(RuntimeError, match=r"torch.histc: range of \[.*\] is not finite"):
            torch.histc(x, bins=4, min=lo, max=hi)
        with pytest.raises(RuntimeError, match=r"torch.histc: range of \[.*\] is not finite"):
            decompositions.histc_decomposition(x, bins=4, min=lo, max=hi)

    @pytest.mark.parametrize("bins", [1, 5, 10, 20, 100])
    def test_histc_various_bins(self, bins):
        """Test histc with various bin counts"""
        torch.manual_seed(42)
        input_tensor = torch.randn(100)
        result = decompositions.histc_decomposition(input_tensor, bins=bins, min=-3, max=3)
        expected = torch.histc(input_tensor, bins=bins, min=-3, max=3)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_histc_empty_tensor(self):
        """Test histc with empty tensor"""
        input_tensor = torch.tensor([])
        result = decompositions.histc_decomposition(input_tensor, bins=5, min=0, max=10)
        expected = torch.histc(input_tensor, bins=5, min=0, max=10)
        torch.testing.assert_close(result, expected)

    def test_histc_single_value(self):
        """Test histc with single value"""
        input_tensor = torch.tensor([5.0])
        result = decompositions.histc_decomposition(input_tensor, bins=10, min=0, max=10)
        expected = torch.histc(input_tensor, bins=10, min=0, max=10)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "min_val,max_val",
        [
            (0, 10),
            (-5, 5),
            (-10, 0),
            (100, 200),
        ],
    )
    def test_histc_various_ranges(self, min_val, max_val):
        """Test histc with various min/max ranges"""
        torch.manual_seed(42)
        input_tensor = torch.rand(100) * (max_val - min_val) + min_val
        result = decompositions.histc_decomposition(input_tensor, bins=10, min=min_val, max=max_val)
        expected = torch.histc(input_tensor, bins=10, min=min_val, max=max_val)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "shape",
        [
            (10,),
            (4, 8),
            (2, 4, 8),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    @pytest.mark.parametrize("min_val,max_val", [(0, 0), (-1, 1)])
    def test_histc_e2e(self, shape, dtype, min_val, max_val):
        """Test histc accuracy via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def histc_fn(x):
            return torch.histc(x, bins=10, min=min_val, max=max_val)

        # fullgraph: an eager fallback would hide a failed lowering
        compiled_fn = torch.compile(histc_fn, backend="neuron", fullgraph=True)

        x_cpu = torch.randn(shape, dtype=dtype)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = histc_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("bins", [5, 10, 20])
    def test_histc_bins(self, bins):
        """Test histc with different number of bins via torch.compile"""
        torch.manual_seed(42)

        def histc_fn(x):
            return torch.histc(x, bins=bins)

        compiled_fn = torch.compile(histc_fn, backend="neuron")

        x_cpu = torch.randn(100)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = histc_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        assert result_cpu.shape == (bins,)
        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "min_val,max_val",
        [
            (0, 10),
            (-5, 5),
        ],
    )
    def test_histc_min_max(self, min_val, max_val):
        """Test histc with different min and max values via torch.compile"""
        torch.manual_seed(42)

        def histc_fn(x):
            return torch.histc(x, bins=10, min=min_val, max=max_val)

        compiled_fn = torch.compile(histc_fn, backend="neuron")

        x_cpu = torch.rand(100) * (max_val - min_val) + min_val
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = histc_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)

    def test_histc_auto_range_e2e(self):
        """Test histc with automatic min/max detection via torch.compile"""
        torch.manual_seed(42)

        def histc_fn(x):
            return torch.histc(x, bins=10, min=0, max=0)

        compiled_fn = torch.compile(histc_fn, backend="neuron")

        x_cpu = torch.randn(50)
        x_neuron = x_cpu.detach().clone().to("neuron")

        result_cpu = histc_fn(x_cpu)
        result_neuron = compiled_fn(x_neuron)

        torch.testing.assert_close(result_neuron.cpu(), result_cpu, rtol=1e-4, atol=1e-4)


class TestMseLossBackwardDecomposition:
    """Tests for mse_loss_backward decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.mse_loss_backward.default in decompositions.neuron_decompositions
        ), "aten.mse_loss_backward.default not found in neuron_decompositions"

    @pytest.mark.parametrize("reduction", [0, 1, 2])  # NONE, MEAN, SUM
    def test_mse_loss_backward_reductions(self, reduction):
        """Test mse_loss_backward with all reduction modes"""
        torch.manual_seed(42)
        input_ = torch.randn(4, 5, requires_grad=True)
        target = torch.randn(4, 5)
        output = torch.nn.functional.mse_loss(
            input_, target, reduction=["none", "mean", "sum"][reduction]
        )
        grad_output = torch.ones_like(output)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.mse_loss_backward.default]
        result = decomp_fn(grad_output, input_.detach(), target, reduction)

        output.backward(grad_output)
        torch.testing.assert_close(result, input_.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "shape",
        [(8,), (4, 5), (2, 3, 4), (2, 3, 4, 5)],
    )
    def test_mse_loss_backward_shapes(self, shape):
        """Test mse_loss_backward with various tensor shapes"""
        torch.manual_seed(42)
        input_ = torch.randn(shape, requires_grad=True)
        target = torch.randn(shape)
        output = torch.nn.functional.mse_loss(input_, target, reduction="mean")
        grad_output = torch.ones_like(output)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.mse_loss_backward.default]
        result = decomp_fn(grad_output, input_.detach(), target, 1)  # MEAN=1

        output.backward(grad_output)
        torch.testing.assert_close(result, input_.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_mse_loss_backward_dtypes(self, dtype):
        """Test mse_loss_backward with various dtypes"""
        torch.manual_seed(42)
        input_ = torch.randn(4, 5, dtype=dtype, requires_grad=True)
        target = torch.randn(4, 5, dtype=dtype)
        output = torch.nn.functional.mse_loss(input_, target, reduction="sum")
        grad_output = torch.ones_like(output)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.mse_loss_backward.default]
        result = decomp_fn(grad_output, input_.detach(), target, 2)  # SUM=2

        output.backward(grad_output)
        torch.testing.assert_close(result, input_.grad, rtol=1e-4, atol=1e-4)


class TestNativeGroupNormBackwardDecomposition:
    """Tests for native_group_norm_backward decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.native_group_norm_backward.default
            in decompositions.neuron_decompositions
        ), "aten.native_group_norm_backward.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "n,c,h_x_w,group",
        [
            (2, 4, 9, 2),
            (1, 6, 16, 3),
            (4, 8, 4, 4),
        ],
    )
    def test_group_norm_backward_shapes(self, n, c, h_x_w, group):
        """Test native_group_norm_backward with various n, c, h_x_w, group combos"""
        torch.manual_seed(42)
        input_ = torch.randn(n, c, h_x_w, requires_grad=True)
        gn = nn.GroupNorm(group, c)
        output = gn(input_).sum()
        output.backward()
        expected_grad = input_.grad.clone()

        # Now call the decomposition directly
        input2 = input_.detach().clone().requires_grad_(True)
        fwd_out = torch.ops.aten.native_group_norm(
            input2, gn.weight, gn.bias, n, c, h_x_w, group, 1e-5
        )
        mean, rstd = fwd_out[1], fwd_out[2]
        grad_output = torch.ones_like(input2)

        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.native_group_norm_backward.default
        ]
        d_input, d_gamma, d_bias = decomp_fn(
            grad_output, input2, mean, rstd, gn.weight, n, c, h_x_w, group, [True, True, True]
        )

        torch.testing.assert_close(d_input, expected_grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "output_mask",
        [
            [True, True, True],
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ],
    )
    def test_group_norm_backward_output_mask(self, output_mask):
        """Test native_group_norm_backward with various output masks"""
        torch.manual_seed(42)
        n, c, h_x_w, group = 2, 4, 9, 2
        input_ = torch.randn(n, c, h_x_w)
        weight = torch.randn(c)
        fwd_out = torch.ops.aten.native_group_norm(
            input_, weight, torch.zeros(c), n, c, h_x_w, group, 1e-5
        )
        mean, rstd = fwd_out[1], fwd_out[2]
        grad_output = torch.randn(n, c, h_x_w)

        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.native_group_norm_backward.default
        ]
        d_input, d_gamma, d_bias = decomp_fn(
            grad_output, input_, mean, rstd, weight, n, c, h_x_w, group, output_mask
        )

        if output_mask[0]:
            assert d_input is not None and d_input.shape == input_.shape
        else:
            assert d_input is None
        if output_mask[1]:
            assert d_gamma is not None and d_gamma.shape == (c,)
        else:
            assert d_gamma is None
        if output_mask[2]:
            assert d_bias is not None and d_bias.shape == (c,)
        else:
            assert d_bias is None

    def test_group_norm_backward_no_weight(self):
        """Test native_group_norm_backward with gamma=None"""
        torch.manual_seed(42)
        n, c, h_x_w, group = 2, 4, 9, 2
        input_ = torch.randn(n, c, h_x_w)
        fwd_out = torch.ops.aten.native_group_norm(input_, None, None, n, c, h_x_w, group, 1e-5)
        mean, rstd = fwd_out[1], fwd_out[2]
        grad_output = torch.randn(n, c, h_x_w)

        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.native_group_norm_backward.default
        ]
        d_input, d_gamma, d_bias = decomp_fn(
            grad_output, input_, mean, rstd, None, n, c, h_x_w, group, [True, True, True]
        )

        assert d_input is not None and d_input.shape == input_.shape


class TestIndexSelectBackwardDecomposition:
    """Tests for index_select_backward decomposition"""

    @pytest.mark.parametrize("dim", [0, 1])
    def test_basic_accuracy(self, dim):
        """Test index_select_backward decomposition accuracy"""
        input_sizes = [3, 4]
        grad_output = torch.ones(2, 4) if dim == 0 else torch.ones(3, 2)
        index = torch.tensor([0, 2])

        result = decompositions.index_select_backward_decomposition(
            grad_output, input_sizes, dim, index
        )

        x = torch.zeros(input_sizes, requires_grad=True)
        selected = torch.index_select(x, dim, index)
        selected.backward(grad_output)
        expected = x.grad

        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("dim", [1])
    @pytest.mark.parametrize("compile_mode", [None, "neuron"])
    def test_neuron_device(self, dim, compile_mode):
        """Test index_select_backward on neuron device"""

        input_sizes = [3, 4]
        grad_output_cpu = torch.ones(2, 4) if dim == 0 else torch.ones(3, 2)
        index_cpu = torch.tensor([0, 2], dtype=torch.int32)

        grad_output = grad_output_cpu.to("neuron")
        index = index_cpu.to("neuron")

        fn = decompositions.index_select_backward_decomposition
        if compile_mode:
            fn = torch.compile(fn, backend=compile_mode)

        result = fn(grad_output, input_sizes, dim, index)

        x = torch.zeros(input_sizes, requires_grad=True)
        selected = torch.index_select(x, dim, index_cpu)
        selected.backward(grad_output_cpu)
        expected = x.grad

        torch.testing.assert_close(result.cpu(), expected)


class TestRepeatInterleaveDecomposition:
    """Tests for repeat_interleave.Tensor decomposition"""

    @pytest.mark.parametrize(
        "repeats,expected",
        [
            ([2, 1, 3], [0, 0, 1, 2, 2, 2]),
            ([1, 1, 1], [0, 1, 2]),
            ([3, 0, 2], [0, 0, 0, 2, 2]),
        ],
    )
    def test_basic_accuracy(self, repeats, expected):
        """Test repeat_interleave decomposition accuracy"""
        repeats_t = torch.tensor(repeats)
        output_size = sum(repeats)
        result = decompositions.repeat_interleave_tensor_decomposition(repeats_t, output_size)
        expected_t = torch.tensor(expected)
        torch.testing.assert_close(result, expected_t)

    @pytest.mark.parametrize(
        "repeats,expected",
        [
            ([2, 1, 3], [0, 0, 1, 2, 2, 2]),
            ([1, 1, 1], [0, 1, 2]),
            ([3, 0, 2], [0, 0, 0, 2, 2]),
        ],
    )
    @pytest.mark.parametrize("compile_mode", [None, "neuron"])
    def test_neuron_device(self, repeats, expected, compile_mode):
        """Test repeat_interleave on neuron device"""

        repeats_t = torch.tensor(repeats, device="neuron")
        output_size = sum(repeats)

        fn = decompositions.repeat_interleave_tensor_decomposition
        if compile_mode:
            fn = torch.compile(fn, backend=compile_mode)

        result = fn(repeats_t, output_size)
        expected_t = torch.tensor(expected)
        torch.testing.assert_close(result.cpu(), expected_t)


class TestIndexPutNegativeIndicesE2E:
    """End-to-end tests for index_put negative indices handling"""

    def _compare_with_cpu(self, fn, *args):
        """Helper function to compare Neuron result with CPU result"""
        # CPU run
        cpu_args = [a.cpu() if isinstance(a, torch.Tensor) else a for a in args]
        cpu_result = fn(*cpu_args)

        # neuron run
        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        neuron_args = [a.to("neuron") if isinstance(a, torch.Tensor) else a for a in args]
        neuron_result = compiled_fn(*neuron_args)

        torch.testing.assert_close(neuron_result.cpu(), cpu_result)
        return neuron_result

    @pytest.mark.parametrize(
        "idx_list,description",
        [
            ([-1], "single_negative"),
            ([-1, -2, -3], "multiple_negative"),
            ([0, -1, 5, -2], "mixed_positive_negative"),
            ([-1, -2, -3, -4, -5], "all_negative"),
            ([0, 5, 9], "all_positive"),
        ],
    )
    def test_index_patterns(self, idx_list, description):
        """Test various index patterns"""

        def fn(x, idx, val):
            return x.index_put((idx,), val)

        x = torch.zeros(10, 4)
        idx = torch.tensor(idx_list)
        val = torch.ones(len(idx_list), 4)
        self._compare_with_cpu(fn, x, idx, val)

    @pytest.mark.parametrize("shape", [(10,), (10, 4), (5, 4, 3), (2, 3, 4, 5)])
    def test_negative_indices_various_shapes(self, shape):
        """Test negative indices with various tensor shapes"""

        def fn(x, idx, val):
            return x.index_put((idx,), val)

        x = torch.zeros(shape)
        idx = torch.tensor([-1, -2])
        val_shape = (2,) + shape[1:]
        val = torch.ones(val_shape)

        self._compare_with_cpu(fn, x, idx, val)

    @pytest.mark.parametrize(
        "x_init,idx_list,val_list,check_idx,expected_val",
        [
            (torch.ones(10, 4), [-1, -1, -2], None, None, None),
            (torch.zeros(5), [-1, -1, -1], [1.0, 2.0, 3.0], -1, 6.0),
        ],
    )
    def test_accumulate(self, x_init, idx_list, val_list, check_idx, expected_val):
        """Test negative indices with accumulate=True"""

        def fn(x, idx, val):
            return x.index_put((idx,), val, accumulate=True)

        x = x_init.clone()
        idx = torch.tensor(idx_list)
        val = torch.tensor(val_list) if val_list else torch.ones(len(idx_list), *x.shape[1:])

        result = self._compare_with_cpu(fn, x, idx, val)

        if check_idx is not None:
            assert result.cpu()[check_idx].item() == expected_val

    def test_negative_indices_multi_dim(self):
        """Test negative indices in multi-dimensional indexing"""

        def fn(x, idx1, idx2, val):
            return x.index_put((idx1, idx2), val)

        x = torch.zeros(5, 6)
        idx1 = torch.tensor([-1, -2])
        idx2 = torch.tensor([-1, -2])
        val = torch.tensor([1.0, 2.0])

        self._compare_with_cpu(fn, x, idx1, idx2, val)

    @pytest.mark.parametrize(
        "x_shape,idx_list,val,check_idx,expected_val",
        [
            ((5,), [-5], [1.0], 0, 1.0),  # boundary (-size)
            ((10, 4), [-1, -2, -3], 1.0, None, None),  # scalar broadcasts
            ((10, 4), [], None, None, None),  # empty indices
            ((1,), [-1], [5.0], 0, 5.0),  # single element tensor
        ],
    )
    def test_edge_cases(self, x_shape, idx_list, val, check_idx, expected_val):
        """Test edge cases: boundary, scalar, empty, single element"""

        def fn(x, idx, val):
            return x.index_put((idx,), val)

        x = torch.zeros(x_shape)
        idx = torch.tensor(idx_list, dtype=torch.long)

        if val is None:
            val = torch.ones((0,) + x_shape[1:])
        elif isinstance(val, float):
            val = torch.tensor(val)
        else:
            val = torch.tensor(val)

        result = self._compare_with_cpu(fn, x, idx, val)

        if check_idx is not None:
            assert result.cpu()[check_idx].item() == expected_val

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32, torch.bfloat16])
    def test_negative_indices_various_dtypes(self, dtype):
        """Test negative indices with various data types"""

        def fn(x, idx, val):
            return x.index_put((idx,), val)

        x = torch.zeros(10, dtype=dtype)
        idx = torch.tensor([-1, -2])
        val = torch.ones(2, dtype=dtype)

        self._compare_with_cpu(fn, x, idx, val)

    def test_negative_indices_inplace(self):
        """Test index_put_ (inplace) with negative indices"""
        x_cpu = torch.zeros(10, 4)
        x_neuron = x_cpu.clone().to("neuron")

        idx_cpu = torch.tensor([-1, -2])
        idx_neuron = idx_cpu.clone().to("neuron")

        val_cpu = torch.ones(2, 4)
        val_neuron = val_cpu.clone().to("neuron")

        x_cpu.index_put_((idx_cpu,), val_cpu)
        x_neuron.index_put_((idx_neuron,), val_neuron)

        torch.testing.assert_close(x_neuron.cpu(), x_cpu)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSiluBackwardDecompositionE2E:
    """E2E tests for silu_backward decomposition via torch.compile with neuron backend.

    Uses the same three-way precision methodology as TestSiluBackwardPrecision:
    fp32 CPU ground truth vs CPU bf16 baseline vs Neuron bf16 target. The ratio
    of Neuron error to CPU error must stay <= 1.1, catching regressions where the
    decomposition computes in bf16 instead of upcasting to fp32.
    """

    MAX_RATIO = 1.1
    D, H = 4096, 12288

    def _run_compiled(self, model_fn, dt, device):
        """Run forward+backward through torch.compile, return input grad."""
        m, x = model_fn(dt, device)
        x = x.detach().requires_grad_(True)

        def fwd(x):
            return m(x).sum()

        if device == "neuron":
            fwd = torch.compile(fwd, backend="neuron")

        loss = fwd(x)
        loss.backward()
        return x.grad.detach().cpu().float()

    def _assert_parity(self, model_fn):
        """Assert compiled Neuron bf16 is no worse than CPU bf16 vs fp32 ground truth."""
        ref = self._run_compiled(model_fn, torch.float32, "cpu")
        cpu_bf16 = self._run_compiled(model_fn, torch.bfloat16, "cpu")
        trn_bf16 = self._run_compiled(model_fn, torch.bfloat16, "neuron")

        err_cpu = (cpu_bf16 - ref).norm().item()
        err_trn = (trn_bf16 - ref).norm().item()
        ratio = err_trn / err_cpu if err_cpu > 0 else float("inf")
        assert ratio <= self.MAX_RATIO, (
            f"Neuron bf16 error is {ratio:.4f}x CPU bf16 error "
            f"(max allowed {self.MAX_RATIO}x). "
            f"silu_backward decomposition may not be upcasting to fp32."
        )

    def test_silu_backward_precision_compiled(self):
        """silu(linear(x)) backward through torch.compile — core regression test."""
        torch.manual_seed(42)
        x_base = torch.normal(1e-6, 1e-6, (1, 2048, self.D))
        w_base = torch.normal(-0.81, 0.47, (self.H, self.D))

        def model_fn(dt, device):
            m = nn.Sequential(nn.Linear(self.D, self.H, bias=False), nn.SiLU()).to(dt).to(device)
            m[0].weight.data.copy_(w_base.to(dt))
            return m, x_base.to(dt).to(device)

        self._assert_parity(model_fn)


class TestAddbmmDecomposition:
    """Tests for addbmm decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.addbmm.default in decompositions.neuron_decompositions
        ), "aten.addbmm.default not found in neuron_decompositions"

    def test_basic(self):
        """Test basic addbmm: self + (batch1 @ batch2).sum(dim=0)"""
        torch.manual_seed(42)
        self_tensor = torch.randn(3, 4)
        batch1 = torch.randn(5, 3, 2)
        batch2 = torch.randn(5, 2, 4)

        result = decompositions.addbmm(self_tensor, batch1, batch2)
        expected = torch.addbmm(self_tensor, batch1, batch2)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "alpha,beta",
        [
            (1, 1),
            (2.0, 0.5),
            (0.0, 1.0),
            (1.0, 0.0),
            (0.0, 0.0),
            (-1.0, 2.0),
        ],
    )
    def test_alpha_beta(self, alpha, beta):
        """Test addbmm with various alpha and beta values"""
        torch.manual_seed(42)
        self_tensor = torch.randn(3, 4)
        batch1 = torch.randn(5, 3, 2)
        batch2 = torch.randn(5, 2, 4)

        result = decompositions.addbmm(self_tensor, batch1, batch2, beta=beta, alpha=alpha)
        expected = torch.addbmm(self_tensor, batch1, batch2, beta=beta, alpha=alpha)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float64, torch.float16, torch.bfloat16],
    )
    def test_dtypes(self, dtype):
        """Test addbmm with various dtypes"""
        torch.manual_seed(42)
        self_tensor = torch.randn(3, 4, dtype=dtype)
        batch1 = torch.randn(2, 3, 5, dtype=dtype)
        batch2 = torch.randn(2, 5, 4, dtype=dtype)

        result = decompositions.addbmm(self_tensor, batch1, batch2)
        expected = torch.addbmm(self_tensor, batch1, batch2)

        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def test_single_batch(self):
        """Test addbmm with batch size 1"""
        torch.manual_seed(42)
        self_tensor = torch.randn(2, 3)
        batch1 = torch.randn(1, 2, 4)
        batch2 = torch.randn(1, 4, 3)

        result = decompositions.addbmm(self_tensor, batch1, batch2)
        expected = torch.addbmm(self_tensor, batch1, batch2)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_beta_zero_ignores_self(self):
        """Test that beta=0 ignores self (even if self contains NaN)"""
        self_tensor = torch.full((2, 3), float("nan"))
        batch1 = torch.ones(1, 2, 4)
        batch2 = torch.ones(1, 4, 3)

        result = decompositions.addbmm(self_tensor, batch1, batch2, beta=0, alpha=1)
        expected = torch.addbmm(self_tensor, batch1, batch2, beta=0, alpha=1)

        torch.testing.assert_close(result, expected)


class TestHypotDecomposition:
    """Tests for hypot decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.hypot.default in decompositions.neuron_decompositions
        ), "aten.hypot.default not found in neuron_decompositions"

    def test_basic(self):
        """Test basic hypot: sqrt(a^2 + b^2)"""
        a = torch.tensor([3.0, 5.0, 0.0])
        b = torch.tensor([4.0, 12.0, 0.0])

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float64, torch.float16, torch.bfloat16],
    )
    def test_dtypes(self, dtype):
        """Test hypot with various dtypes"""
        torch.manual_seed(42)
        a = torch.randn(10, dtype=dtype)
        b = torch.randn(10, dtype=dtype)

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def test_both_zeros(self):
        """Test hypot when both inputs are zero"""
        a = torch.zeros(5)
        b = torch.zeros(5)

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        torch.testing.assert_close(result, expected)

    def test_negative_values(self):
        """Test hypot with negative values"""
        a = torch.tensor([-3.0, -5.0, 3.0])
        b = torch.tensor([4.0, -12.0, -4.0])

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "shape",
        [(8,), (4, 5), (2, 3, 4)],
    )
    def test_shapes(self, shape):
        """Test hypot with various tensor shapes"""
        torch.manual_seed(42)
        a = torch.randn(shape)
        b = torch.randn(shape)

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    def test_large_values(self):
        """Test numerical stability with large values that would overflow naive sqrt(a^2+b^2)"""
        a = torch.tensor([1e30, 1e38])
        b = torch.tensor([1e30, 1e38])

        result = decompositions.hypot(a, b)
        expected = torch.hypot(a, b)

        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)


class TestAddmvDecomposition:
    """Tests for addmv decomposition (registered via PyTorch get_decompositions)"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.addmv.default in decompositions.neuron_decompositions
        ), "aten.addmv.default not found in neuron_decompositions"

    def test_basic(self):
        """Test basic addmv: self + (mat @ vec)"""
        torch.manual_seed(42)
        self_tensor = torch.randn(3)
        mat = torch.randn(3, 4)
        vec = torch.randn(4)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.addmv.default]
        result = decomp_fn(self_tensor, mat, vec)
        expected = torch.addmv(self_tensor, mat, vec)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "alpha,beta",
        [
            (1, 1),
            (2.0, 0.5),
            (0.0, 1.0),
            (1.0, 0.0),
            (0.0, 0.0),
            (-1.0, 2.0),
        ],
    )
    def test_alpha_beta(self, alpha, beta):
        """Test addmv with various alpha and beta values"""
        torch.manual_seed(42)
        self_tensor = torch.randn(3)
        mat = torch.randn(3, 4)
        vec = torch.randn(4)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.addmv.default]
        result = decomp_fn(self_tensor, mat, vec, beta=beta, alpha=alpha)
        expected = torch.addmv(self_tensor, mat, vec, beta=beta, alpha=alpha)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float64, torch.float16, torch.bfloat16],
    )
    def test_dtypes(self, dtype):
        """Test addmv with various dtypes"""
        torch.manual_seed(42)
        self_tensor = torch.randn(5, dtype=dtype)
        mat = torch.randn(5, 3, dtype=dtype)
        vec = torch.randn(3, dtype=dtype)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.addmv.default]
        result = decomp_fn(self_tensor, mat, vec)
        expected = torch.addmv(self_tensor, mat, vec)

        rtol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "m,n",
        [
            (1, 1),
            (2, 8),
            (10, 3),
            (64, 64),
        ],
    )
    def test_shapes(self, m, n):
        """Test addmv with various matrix shapes"""
        torch.manual_seed(42)
        self_tensor = torch.randn(m)
        mat = torch.randn(m, n)
        vec = torch.randn(n)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.addmv.default]
        result = decomp_fn(self_tensor, mat, vec)
        expected = torch.addmv(self_tensor, mat, vec)

        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_beta_zero_ignores_self(self):
        """Test that beta=0 ignores self (even if self contains NaN)"""
        self_tensor = torch.full((3,), float("nan"))
        mat = torch.ones(3, 4)
        vec = torch.ones(4)

        decomp_fn = decompositions.neuron_decompositions[torch.ops.aten.addmv.default]
        result = decomp_fn(self_tensor, mat, vec, beta=0, alpha=1)
        expected = torch.addmv(self_tensor, mat, vec, beta=0, alpha=1)

        torch.testing.assert_close(result, expected)


class TestSearchsortedDecomposition:
    """Tests for searchsorted decomposition"""

    def test_searchsorted_tensor_basic(self):
        """Test basic searchsorted with left (default) insertion"""
        sorted_seq = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])
        values = torch.tensor([2.0, 4.0, 6.0])
        result = decompositions.searchsorted_tensor_decomposition(sorted_seq, values)
        expected = torch.searchsorted(sorted_seq, values)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_tensor_right(self):
        """Test searchsorted with right insertion on duplicate boundaries"""
        sorted_seq = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0])
        values = torch.tensor([2.0])
        result_left = decompositions.searchsorted_tensor_decomposition(sorted_seq, values)
        result_right = decompositions.searchsorted_tensor_decomposition(
            sorted_seq, values, right=True
        )
        expected_left = torch.searchsorted(sorted_seq, values)
        expected_right = torch.searchsorted(sorted_seq, values, right=True)
        torch.testing.assert_close(result_left, expected_left)
        torch.testing.assert_close(result_right, expected_right)

    def test_searchsorted_tensor_side_param(self):
        """Test that side='right' behaves like right=True"""
        sorted_seq = torch.tensor([1.0, 2.0, 2.0, 3.0])
        values = torch.tensor([2.0])
        result = decompositions.searchsorted_tensor_decomposition(sorted_seq, values, side="right")
        expected = torch.searchsorted(sorted_seq, values, right=True)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_tensor_sorter(self):
        """Test searchsorted with a sorter index"""
        unsorted_seq = torch.tensor([3.0, 1.0, 4.0, 2.0])
        sorter = torch.argsort(unsorted_seq)
        values = torch.tensor([2.5])
        result = decompositions.searchsorted_tensor_decomposition(
            unsorted_seq, values, sorter=sorter
        )
        expected = torch.searchsorted(unsorted_seq, values, sorter=sorter)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_tensor_out_int32(self):
        """Test out_int32 flag returns int32 dtype"""
        sorted_seq = torch.tensor([1.0, 3.0, 5.0])
        values = torch.tensor([2.0])
        result = decompositions.searchsorted_tensor_decomposition(
            sorted_seq, values, out_int32=True
        )
        assert result.dtype == torch.int32

    def test_searchsorted_tensor_2d(self):
        """Test searchsorted with batched 2D inputs"""
        sorted_seq = torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
        values = torch.tensor([[2.0, 4.0], [3.0, 5.0]])
        result = decompositions.searchsorted_tensor_decomposition(sorted_seq, values)
        expected = torch.searchsorted(sorted_seq, values)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_scalar(self):
        """Test scalar variant wraps correctly"""
        sorted_seq = torch.tensor([1.0, 3.0, 5.0, 7.0])
        result = decompositions.searchsorted_scalar_decomposition(sorted_seq, 4.0)
        expected = torch.searchsorted(sorted_seq, 4.0)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_scalar_right(self):
        """Test scalar variant with right insertion"""
        sorted_seq = torch.tensor([1.0, 2.0, 2.0, 3.0])
        result = decompositions.searchsorted_scalar_decomposition(sorted_seq, 2.0, right=True)
        expected = torch.searchsorted(sorted_seq, 2.0, right=True)
        torch.testing.assert_close(result, expected)

    def test_searchsorted_scalar_fractional_int_sequence(self):
        """Fractional scalar against an integer sequence must not be truncated.

        Regression: forcing the scalar to ``sorted_sequence.dtype`` cast 2.5 to
        2 before the comparison, returning 1 instead of the correct 2. The
        decomposition now promotes via ``torch.result_type`` to match upstream.
        """
        sorted_seq = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        result = decompositions.searchsorted_scalar_decomposition(sorted_seq, 2.5)
        expected = torch.searchsorted(sorted_seq, 2.5)
        torch.testing.assert_close(result, expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSearchsortedDecompositionCompileE2E:
    """E2E tests for searchsorted decomposition via torch.compile with neuron backend"""

    def test_searchsorted_basic_e2e(self):
        """Test basic searchsorted via torch.compile"""

        def fn(sorted_seq, values):
            return torch.searchsorted(sorted_seq, values)

        compiled_fn = torch.compile(fn, backend="neuron")

        sorted_seq = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0], device="neuron")
        values = torch.tensor([2.0, 4.0, 6.0], device="neuron")

        expected = torch.searchsorted(sorted_seq.cpu(), values.cpu())
        result = compiled_fn(sorted_seq, values)

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("right", [False, True])
    def test_searchsorted_right_e2e(self, right):
        """Test searchsorted left/right via torch.compile"""

        def fn(sorted_seq, values):
            return torch.searchsorted(sorted_seq, values, right=right)

        compiled_fn = torch.compile(fn, backend="neuron")

        sorted_seq = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0], device="neuron")
        values = torch.tensor([2.0, 3.0], device="neuron")

        expected = torch.searchsorted(sorted_seq.cpu(), values.cpu(), right=right)
        result = compiled_fn(sorted_seq, values)

        torch.testing.assert_close(result.cpu(), expected)

    def test_searchsorted_2d_e2e(self):
        """Test batched 2D searchsorted via torch.compile"""

        def fn(sorted_seq, values):
            return torch.searchsorted(sorted_seq, values)

        compiled_fn = torch.compile(fn, backend="neuron")

        sorted_seq = torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], device="neuron")
        values = torch.tensor([[2.0, 4.0], [3.0, 5.0]], device="neuron")

        expected = torch.searchsorted(sorted_seq.cpu(), values.cpu())
        result = compiled_fn(sorted_seq, values)

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_searchsorted_dtypes_e2e(self, dtype):
        """Test searchsorted with various dtypes via torch.compile"""
        torch.manual_seed(42)

        def fn(sorted_seq, values):
            return torch.searchsorted(sorted_seq, values)

        compiled_fn = torch.compile(fn, backend="neuron")

        sorted_seq = torch.sort(torch.randn(20, dtype=dtype))[0].to("neuron")
        values = torch.randn(5, dtype=dtype).to("neuron")

        expected = torch.searchsorted(sorted_seq.cpu(), values.cpu())
        result = compiled_fn(sorted_seq, values)

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("value", [0.5, 2.5, 3.5, 5.0, 9.5])
    def test_searchsorted_scalar_e2e(self, value):
        """Scalar-value searchsorted via torch.compile — exercises the scalar
        overload decomposition (scalar promoted via sorted_sequence.new_full).

        Regression test: previously failed with ``AssertionError: aot_autograd
        expected to have an entirely functional graph, but found %detach_``
        because the old decomp used ``torch.tensor([value]).to(...)`` which
        emits a ``lift_fresh_copy → detach_`` sequence AOT rejects."""
        sorted_seq_cpu = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])

        def fn(s):
            return torch.searchsorted(s, value)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(sorted_seq_cpu.to("neuron"))
        expected = fn(sorted_seq_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("right", [False, True])
    def test_searchsorted_scalar_right_e2e(self, right):
        """Scalar-value searchsorted honouring the ``right`` boundary flag."""
        sorted_seq_cpu = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0])
        value = 2.0

        def fn(s):
            return torch.searchsorted(s, value, right=right)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(sorted_seq_cpu.to("neuron"))
        expected = fn(sorted_seq_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    def test_searchsorted_scalar_out_e2e(self):
        """Explicit-out scalar searchsorted via the aten overload.

        ``torch.searchsorted``'s Python API doesn't accept scalar+out, so this
        exercises ``torch.ops.aten.searchsorted.Scalar_out`` directly — the
        overload the neuron backend dispatches when tracing a graph that
        contains an out-writing scalar searchsorted."""
        sorted_seq_cpu = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])
        value = 4.5

        def fn(s, out):
            return torch.ops.aten.searchsorted.Scalar_out(s, value, out=out)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out_neuron = torch.empty((), dtype=torch.int64, device="neuron")
        result = compiled_fn(sorted_seq_cpu.to("neuron"), out_neuron)

        expected_out = torch.empty((), dtype=torch.int64)
        fn(sorted_seq_cpu, expected_out)

        torch.testing.assert_close(result.cpu(), expected_out)


class TestNativeBatchNormDecomposition:
    """Tests for native_batch_norm decomposition numerical correctness.

    Verifies that the PyTorch-provided decomposition produces outputs matching
    the monolithic aten.native_batch_norm op.
    """

    def test_native_batch_norm_accuracy_bf16(self):
        """native_batch_norm decomposition handles bf16 inputs in training mode."""
        torch.manual_seed(0)
        shape = (2, 8, 16, 16)
        num_features = 8
        x = torch.randn(shape, dtype=torch.bfloat16)
        weight = torch.randn(num_features)
        bias = torch.randn(num_features)
        running_mean = torch.zeros(num_features)
        running_var = torch.ones(num_features)

        ref_out, _, _ = torch.ops.aten.native_batch_norm(
            x.float(),
            weight,
            bias,
            running_mean.clone(),
            running_var.clone(),
            True,
            0.1,
            1e-5,
        )

        decomp = decompositions.neuron_decompositions[torch.ops.aten.native_batch_norm.default]
        decomp_out, _, _ = decomp(
            x,
            weight,
            bias,
            running_mean.clone(),
            running_var.clone(),
            True,
            0.1,
            1e-5,
        )

        assert decomp_out.dtype == torch.bfloat16
        torch.testing.assert_close(decomp_out.float(), ref_out, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBatchNormStatsDecomposition:
    """Tests for batch_norm_stats decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.batch_norm_stats.default in decompositions.neuron_decompositions
        ), "aten.batch_norm_stats.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [
            (4, 16, 32, 32),
            (8, 32, 128),
            (2, 8, 4, 16, 16),
            (1, 8, 16, 16),
            (8, 64, 32, 32),
        ],
    )
    def test_accuracy_e2e(self, shape):
        """Test batch_norm_stats via torch.compile with neuron backend"""
        torch.manual_seed(42)
        eps = 1e-5

        def fn(x):
            return torch.ops.aten.batch_norm_stats(x, eps)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.detach().clone().to("neuron")

        expected_mean, expected_invstd = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_stats.default
        ](x_cpu, eps)
        result_mean, result_invstd = compiled_fn(x_neuron)

        torch.testing.assert_close(result_mean.cpu(), expected_mean, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(result_invstd.cpu(), expected_invstd, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("eps", [1e-3, 1e-5, 1e-7])
    def test_different_eps(self, eps):
        """Test batch_norm_stats with different epsilon values"""
        torch.manual_seed(42)

        def fn(x):
            return torch.ops.aten.batch_norm_stats(x, eps)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(4, 8, 16, 16)
        x_neuron = x_cpu.detach().clone().to("neuron")

        expected_mean, expected_invstd = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_stats.default
        ](x_cpu, eps)
        result_mean, result_invstd = compiled_fn(x_neuron)

        torch.testing.assert_close(result_mean.cpu(), expected_mean, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(result_invstd.cpu(), expected_invstd, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBatchNormElemtDecomposition:
    """Tests for batch_norm_elemt decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.batch_norm_elemt.default in decompositions.neuron_decompositions
        ), "aten.batch_norm_elemt.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [(4, 8, 16, 16), (2, 16, 32, 32), (8, 32, 64)],
    )
    def test_accuracy_e2e(self, shape):
        """Test batch_norm_elemt via torch.compile with neuron backend"""
        torch.manual_seed(42)
        C = shape[1]
        weight = torch.randn(C)
        bias = torch.randn(C)
        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1
        eps = 1e-5

        def fn(x, w, b, m, inv):
            return torch.ops.aten.batch_norm_elemt(x, w, b, m, inv, eps)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.detach().clone().to("neuron")

        expected = decompositions.neuron_decompositions[torch.ops.aten.batch_norm_elemt.default](
            x_cpu, weight, bias, mean, invstd, eps
        )
        result = compiled_fn(
            x_neuron,
            weight.to("neuron"),
            bias.to("neuron"),
            mean.to("neuron"),
            invstd.to("neuron"),
        )

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_no_weight_no_bias(self):
        """Test batch_norm_elemt without weight and bias"""
        torch.manual_seed(42)
        shape = (2, 16, 32, 32)
        C = shape[1]
        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1
        eps = 1e-5

        def fn(x, m, inv):
            return torch.ops.aten.batch_norm_elemt(x, None, None, m, inv, eps)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.detach().clone().to("neuron")

        expected = decompositions.neuron_decompositions[torch.ops.aten.batch_norm_elemt.default](
            x_cpu, None, None, mean, invstd, eps
        )
        result = compiled_fn(x_neuron, mean.to("neuron"), invstd.to("neuron"))

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBatchNormBackwardElemtDecomposition:
    """Tests for batch_norm_backward_elemt decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.batch_norm_backward_elemt.default in decompositions.neuron_decompositions
        ), "aten.batch_norm_backward_elemt.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape,count_val",
        [
            ((4, 8, 16, 16), 1024),
            ((2, 16, 32, 32), 2048),
            ((8, 32, 64), 512),
            ((1, 8, 16, 16), 256),
        ],
    )
    def test_accuracy_e2e(self, shape, count_val):
        """Test batch_norm_backward_elemt via torch.compile with neuron backend"""
        torch.manual_seed(42)
        C = shape[1]

        weight = torch.randn(C)
        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1
        sum_dy = torch.randn(C)
        sum_dy_xmu = torch.randn(C)
        count = torch.tensor(count_val, dtype=torch.int32)

        def fn(grad_out, inp, m, inv, w, sdy, sdyxmu, cnt):
            return torch.ops.aten.batch_norm_backward_elemt(
                grad_out, inp, m, inv, w, sdy, sdyxmu, cnt
            )

        compiled_fn = torch.compile(fn, backend="neuron")

        grad_output = torch.randn(shape)
        input_ = torch.randn(shape)

        # No CPU kernel for this op — use decomposition as reference
        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_backward_elemt.default
        ]
        expected = decomp_fn(grad_output, input_, mean, invstd, weight, sum_dy, sum_dy_xmu, count)
        result = compiled_fn(
            grad_output.to("neuron"),
            input_.to("neuron"),
            mean.to("neuron"),
            invstd.to("neuron"),
            weight.to("neuron"),
            sum_dy.to("neuron"),
            sum_dy_xmu.to("neuron"),
            count.to("neuron"),
        )

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_no_weight(self):
        """Test batch_norm_backward_elemt without weight"""
        torch.manual_seed(42)
        shape = (2, 16, 32, 32)
        C = shape[1]

        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1
        sum_dy = torch.randn(C)
        sum_dy_xmu = torch.randn(C)
        count = torch.tensor(2048, dtype=torch.int32)

        def fn(grad_out, inp, m, inv, sdy, sdyxmu, cnt):
            return torch.ops.aten.batch_norm_backward_elemt(
                grad_out, inp, m, inv, None, sdy, sdyxmu, cnt
            )

        compiled_fn = torch.compile(fn, backend="neuron")

        grad_output = torch.randn(shape)
        input_ = torch.randn(shape)

        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_backward_elemt.default
        ]
        expected = decomp_fn(grad_output, input_, mean, invstd, None, sum_dy, sum_dy_xmu, count)
        result = compiled_fn(
            grad_output.to("neuron"),
            input_.to("neuron"),
            mean.to("neuron"),
            invstd.to("neuron"),
            sum_dy.to("neuron"),
            sum_dy_xmu.to("neuron"),
            count.to("neuron"),
        )

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBatchNormBackwardReduceDecomposition:
    """Tests for batch_norm_backward_reduce decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.batch_norm_backward_reduce.default
            in decompositions.neuron_decompositions
        ), "aten.batch_norm_backward_reduce.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [(4, 8, 16, 16), (2, 16, 32, 32), (8, 32, 64), (2, 8, 16, 16)],
    )
    def test_accuracy_e2e(self, shape):
        """Test batch_norm_backward_reduce via torch.compile with neuron backend"""
        torch.manual_seed(42)
        C = shape[1]

        weight = torch.randn(C)
        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1

        def fn(grad_out, inp, m, inv, w):
            return torch.ops.aten.batch_norm_backward_reduce(
                grad_out, inp, m, inv, w, True, True, True
            )

        compiled_fn = torch.compile(fn, backend="neuron")

        grad_output = torch.randn(shape)
        input_ = torch.randn(shape)

        # No CPU kernel — use decomposition as reference
        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_backward_reduce.default
        ]
        expected = decomp_fn(grad_output, input_, mean, invstd, weight, True, True, True)
        result = compiled_fn(
            grad_output.to("neuron"),
            input_.to("neuron"),
            mean.to("neuron"),
            invstd.to("neuron"),
            weight.to("neuron"),
        )

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "input_g,weight_g,bias_g",
        [
            (True, True, True),
            (True, False, False),
            (False, True, True),
            (False, True, False),
        ],
    )
    def test_output_flags(self, input_g, weight_g, bias_g):
        """Test batch_norm_backward_reduce with various output flags"""
        torch.manual_seed(42)
        shape = (2, 8, 16, 16)
        C = shape[1]

        weight = torch.randn(C)
        mean = torch.randn(C)
        invstd = torch.rand(C) + 0.1

        def fn(grad_out, inp, m, inv, w):
            return torch.ops.aten.batch_norm_backward_reduce(
                grad_out, inp, m, inv, w, input_g, weight_g, bias_g
            )

        compiled_fn = torch.compile(fn, backend="neuron")

        grad_output = torch.randn(shape)
        input_ = torch.randn(shape)

        decomp_fn = decompositions.neuron_decompositions[
            torch.ops.aten.batch_norm_backward_reduce.default
        ]
        expected = decomp_fn(grad_output, input_, mean, invstd, weight, input_g, weight_g, bias_g)
        result = compiled_fn(
            grad_output.to("neuron"),
            input_.to("neuron"),
            mean.to("neuron"),
            invstd.to("neuron"),
            weight.to("neuron"),
        )

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestErfinvDecompositionE2E:
    """E2E tests for erfinv decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.erfinv.default in decompositions.neuron_decompositions
        ), "aten.erfinv.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [(8,), (4, 8), (2, 4, 8)],
    )
    @pytest.mark.parametrize("dtype", [torch.float32])
    def test_accuracy_e2e(self, shape, dtype):
        """Test erfinv via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def fn(x):
            return torch.erfinv(x)

        compiled_fn = torch.compile(fn, backend="neuron")

        # erfinv input must be in (-1, 1)
        x_cpu = torch.rand(shape, dtype=dtype) * 1.8 - 0.9
        x_neuron = x_cpu.detach().clone().to("neuron")

        expected = fn(x_cpu)
        result = compiled_fn(x_neuron)

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)

    def test_boundary_values(self):
        """Test erfinv near boundaries"""
        torch.manual_seed(42)

        def fn(x):
            return torch.erfinv(x)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.tensor([-0.99, -0.5, 0.0, 0.5, 0.99])
        x_neuron = x_cpu.to("neuron")

        expected = fn(x_cpu)
        result = compiled_fn(x_neuron)

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAddcmulDecompositionE2E:
    """E2E tests for addcmul decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.addcmul.default in decompositions.neuron_decompositions
        ), "aten.addcmul.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [(8,), (4, 8), (2, 4, 8)],
    )
    @pytest.mark.parametrize("value", [1, 0.5, 2.0, -1.0])
    def test_accuracy_e2e(self, shape, value):
        """Test addcmul via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def fn(input, t1, t2):
            return torch.addcmul(input, t1, t2, value=value)

        compiled_fn = torch.compile(fn, backend="neuron")

        input_cpu = torch.randn(shape)
        t1_cpu = torch.randn(shape)
        t2_cpu = torch.randn(shape)

        expected = fn(input_cpu, t1_cpu, t2_cpu)
        result = compiled_fn(input_cpu.to("neuron"), t1_cpu.to("neuron"), t2_cpu.to("neuron"))

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAddcdivDecompositionE2E:
    """E2E tests for addcdiv decomposition"""

    def test_registered_in_decomposition_table(self):
        """Test that the decomposition is registered in neuron_decompositions"""
        assert (
            torch.ops.aten.addcdiv.default in decompositions.neuron_decompositions
        ), "aten.addcdiv.default not found in neuron_decompositions"

    @pytest.mark.parametrize(
        "shape",
        [(8,), (4, 8), (2, 4, 8)],
    )
    @pytest.mark.parametrize("value", [1, 0.5, 2.0, -1.0])
    def test_accuracy_e2e(self, shape, value):
        """Test addcdiv via torch.compile with neuron backend"""
        torch.manual_seed(42)

        def fn(input, t1, t2):
            return torch.addcdiv(input, t1, t2, value=value)

        compiled_fn = torch.compile(fn, backend="neuron")

        input_cpu = torch.randn(shape)
        t1_cpu = torch.randn(shape)
        # Avoid division by zero
        t2_cpu = torch.randn(shape).abs() + 0.1

        expected = fn(input_cpu, t1_cpu, t2_cpu)
        result = compiled_fn(input_cpu.to("neuron"), t1_cpu.to("neuron"), t2_cpu.to("neuron"))

        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


class TestForeachDecompositionCompileE2E:
    """E2E tests for foreach op decompositions via torch.compile with neuron backend.

    Verifies that foreach ops (used by optimizers) compile and produce
    correct results through the Neuron backend.
    """

    @pytest.fixture(autouse=True)
    def reset_dynamo(self):
        yield
        torch._dynamo.reset()

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_foreach_list(self, op_name, dtype):
        """Test foreach .List variants compile correctly."""
        torch.manual_seed(42)
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").List

        has_alpha = op_name in ("add", "sub")
        kwargs = {"alpha": 0.5} if has_alpha else {}

        def fn(t1, t2):
            return aten_op(t1, t2, **kwargs)

        t1 = [torch.randn(64, 128, dtype=dtype, device="neuron") for _ in range(3)]
        # Avoid near-zero divisors for div in bf16
        t2 = (
            [torch.randn(64, 128, dtype=dtype, device="neuron").clamp(min=0.1) for _ in range(3)]
            if op_name == "div"
            else [torch.randn(64, 128, dtype=dtype, device="neuron") for _ in range(3)]
        )

        expected = aten_op([x.cpu() for x in t1], [x.cpu() for x in t2], **kwargs)
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    def test_foreach_scalar(self, op_name):
        """Test foreach .Scalar variants compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").Scalar

        def fn(tensors):
            return aten_op(tensors, 2.5)

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        expected = aten_op([t.cpu() for t in tensors], 2.5)
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["add", "mul", "div"])
    def test_foreach_tensor(self, op_name):
        """Test foreach .Tensor variants compile correctly (sub has no .Tensor overload)."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").Tensor

        has_alpha = op_name == "add"
        kwargs = {"alpha": 0.5} if has_alpha else {}

        def fn(tensors, scalar_t):
            return aten_op(tensors, scalar_t, **kwargs)

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        scalar_t = torch.tensor(1.5, device="neuron")

        expected = aten_op([t.cpu() for t in tensors], scalar_t.cpu(), **kwargs)
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors, scalar_t)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    def test_foreach_list_inplace(self, op_name):
        """Test foreach inplace .List variants compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}_").List

        has_alpha = op_name in ("add", "sub")
        kwargs = {"alpha": 0.5} if has_alpha else {}

        def fn(t1, t2):
            aten_op(t1, t2, **kwargs)
            return t1

        t1 = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t2 = [torch.randn(64, 128, device="neuron") for _ in range(3)]

        t1_cpu = [x.cpu().clone() for x in t1]
        t2_cpu = [x.cpu() for x in t2]
        aten_op(t1_cpu, t2_cpu, **kwargs)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, t1_cpu, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    def test_foreach_scalar_inplace(self, op_name):
        """Test foreach inplace .Scalar variants compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}_").Scalar

        def fn(tensors):
            aten_op(tensors, 2.0)
            return tensors

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        tensors_cpu = [t.cpu().clone() for t in tensors]
        aten_op(tensors_cpu, 2.0)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, tensors_cpu, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_sqrt(self):
        """Test foreach sqrt compiles correctly."""

        def fn(tensors):
            return torch.ops.aten._foreach_sqrt.default(tensors)

        tensors = [torch.rand(64, 128, device="neuron") + 0.1 for _ in range(3)]
        expected = torch.ops.aten._foreach_sqrt.default([t.cpu() for t in tensors])

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_addcmul(self):
        """Test foreach addcmul compiles correctly."""

        def fn(s, t1, t2):
            return torch.ops.aten._foreach_addcmul.Scalar(s, t1, t2, value=0.5)

        s = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t1 = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t2 = [torch.randn(64, 128, device="neuron") for _ in range(3)]

        expected = torch.ops.aten._foreach_addcmul.Scalar(
            [x.cpu() for x in s], [x.cpu() for x in t1], [x.cpu() for x in t2], value=0.5
        )

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(s, t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_addcdiv(self):
        """Test foreach addcdiv compiles correctly."""

        def fn(s, t1, t2):
            return torch.ops.aten._foreach_addcdiv.Scalar(s, t1, t2, value=0.5)

        s = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t1 = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t2 = [torch.randn(64, 128, device="neuron") + 1.0 for _ in range(3)]

        expected = torch.ops.aten._foreach_addcdiv.Scalar(
            [x.cpu() for x in s], [x.cpu() for x in t1], [x.cpu() for x in t2], value=0.5
        )

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(s, t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_list_mixed_empty(self):
        """Test foreach .List with mix of empty and non-empty tensors."""

        def fn(t1, t2):
            return torch.ops.aten._foreach_add.List(t1, t2)

        t1 = [
            torch.randn(64, device="neuron"),
            torch.empty(0, device="neuron"),
            torch.randn(32, device="neuron"),
        ]
        t2 = [
            torch.randn(64, device="neuron"),
            torch.empty(0, device="neuron"),
            torch.randn(32, device="neuron"),
        ]

        expected = torch.ops.aten._foreach_add.List([x.cpu() for x in t1], [x.cpu() for x in t2])
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            assert r.shape == e.shape
            if r.numel() > 0:
                torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["add", "mul", "div"])
    def test_foreach_scalar_dtype_promotion(self, op_name):
        """Test foreach .Scalar with integer tensors (dtype promotion to float for div)."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").Scalar

        def fn(tensors):
            return aten_op(tensors, 2)

        tensors = [torch.tensor([1, 2, 3], dtype=torch.int32, device="neuron")]
        expected = aten_op([t.cpu() for t in tensors], 2)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            assert r.dtype == e.dtype
            torch.testing.assert_close(r.cpu(), e)

    def test_foreach_list_same_object(self):
        """Test foreach .List where self and other are the same list (x + x = 2x)."""

        def fn(t):
            return torch.ops.aten._foreach_add.List(t, t)

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        expected = [t.cpu() * 2 for t in tensors]

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    def test_foreach_scalarlist(self, op_name):
        """Test foreach .ScalarList variants compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").ScalarList

        def fn(tensors):
            return aten_op(tensors, [1.5, 2.0, 0.5])

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        expected = aten_op([t.cpu() for t in tensors], [1.5, 2.0, 0.5])

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
    def test_foreach_scalarlist_inplace(self, op_name):
        """Test foreach inplace .ScalarList variants compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}_").ScalarList

        def fn(tensors):
            aten_op(tensors, [1.5, 2.0, 0.5])
            return tensors

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        tensors_cpu = [t.cpu().clone() for t in tensors]
        aten_op(tensors_cpu, [1.5, 2.0, 0.5])

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, tensors_cpu, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize(
        "op_name", ["exp", "log", "sin", "cos", "tanh", "sigmoid", "neg", "reciprocal", "abs"]
    )
    def test_foreach_unary(self, op_name):
        """Test foreach unary ops compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}").default

        def fn(tensors):
            return aten_op(tensors)

        tensors = [torch.rand(64, 128, device="neuron") + 0.1 for _ in range(3)]
        expected = aten_op([t.cpu() for t in tensors])

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    def test_foreach_clamp_max(self):
        """Test foreach clamp_max compiles correctly."""

        def fn(tensors, others):
            return torch.ops.aten._foreach_clamp_max.List(tensors, others)

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        others = [torch.randn(64, 128, device="neuron") for _ in range(3)]

        expected = torch.ops.aten._foreach_clamp_max.List(
            [t.cpu() for t in tensors], [o.cpu() for o in others]
        )

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors, others)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_lerp_scalar(self):
        """Test foreach lerp with scalar weight compiles correctly."""

        def fn(self, other):
            return torch.ops.aten._foreach_lerp.Scalar(self, other, 0.3)

        t1 = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t2 = [torch.randn(64, 128, device="neuron") for _ in range(3)]

        expected = torch.ops.aten._foreach_lerp.Scalar(
            [t.cpu() for t in t1], [t.cpu() for t in t2], 0.3
        )

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_list_small_tensors(self):
        """Test foreach .List fallback path with numel=1 tensors (no NKI)."""
        aten_op = torch.ops.aten._foreach_add.List

        def fn(t1, t2):
            return aten_op(t1, t2)

        # numel=1 tensors should skip NKI and use torch.add fallback
        t1 = [torch.randn(1, device="neuron") for _ in range(3)]
        t2 = [torch.randn(1, device="neuron") for _ in range(3)]

        expected = aten_op([x.cpu() for x in t1], [x.cpu() for x in t2])
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_list_mismatched_shapes(self):
        """Test foreach .List fallback with different shapes (no NKI)."""
        aten_op = torch.ops.aten._foreach_add.List

        def fn(t1, t2):
            return aten_op(t1, t2)

        # Different shapes → NKI skipped, uses torch.add with broadcasting
        t1 = [torch.randn(4, 128, device="neuron"), torch.randn(64, 1, device="neuron")]
        t2 = [torch.randn(4, 128, device="neuron"), torch.randn(1, 128, device="neuron")]

        expected = aten_op([x.cpu() for x in t1], [x.cpu() for x in t2])
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_foreach_scalar_small_tensor(self):
        """Test foreach .Scalar fallback with numel=1 tensor."""
        aten_op = torch.ops.aten._foreach_mul.Scalar

        def fn(tensors):
            return aten_op(tensors, 3.0)

        tensors = [torch.randn(1, device="neuron"), torch.randn(1, device="neuron")]
        expected = aten_op([t.cpu() for t in tensors], 3.0)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("op_name", ["exp", "sin", "tanh"])
    def test_foreach_unary_inplace(self, op_name):
        """Test foreach unary inplace ops compile correctly."""
        aten_op = getattr(torch.ops.aten, f"_foreach_{op_name}_").default

        def fn(tensors):
            aten_op(tensors)
            return tensors

        tensors = [torch.rand(64, 128, device="neuron") + 0.1 for _ in range(3)]
        tensors_cpu = [t.cpu().clone() for t in tensors]
        getattr(torch.ops.aten, f"_foreach_{op_name}_").default(tensors_cpu)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, tensors_cpu, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    def test_foreach_nki_kernel_used(self):
        """Verify NKI kernel is actually called for large tensors."""

        from torch_neuronx.python_ops.nki_kernels.foreach_elementwise import _add_tensor_kernel

        call_count = {"n": 0}
        original_call = _add_tensor_kernel.__class__.__call__

        def counting_call(self, *args, **kwargs):
            call_count["n"] += 1
            return original_call(self, *args, **kwargs)

        with patch.object(_add_tensor_kernel.__class__, "__call__", counting_call):

            def fn(t1, t2):
                return torch.ops.aten._foreach_add.List(t1, t2)

            t1 = [torch.randn(256, 256).to("neuron") for _ in range(3)]
            t2 = [torch.randn(256, 256).to("neuron") for _ in range(3)]
            compiled = torch.compile(fn, backend="neuron", fullgraph=True)
            compiled(t1, t2)
            import torch_neuronx as tnx

            tnx.synchronize()

        assert call_count["n"] == 3, f"Expected 3 NKI calls, got {call_count['n']}"

    def test_foreach_nki_fallback(self, monkeypatch):
        """Test that NKI kernel failure falls back to torch op."""
        import torch_neuronx.neuron_dynamo_backend.decompositions as decomps

        class FailingKernel:
            def __getitem__(self, key):
                return self

            def __call__(self, *args, **kwargs):
                raise RuntimeError("NKI kernel failed intentionally")

        # Patch the tensor kernel for add to always fail
        monkeypatch.setitem(decomps._FOREACH_TENSOR_KERNELS, "add", FailingKernel())

        def fn(t1, t2):
            return torch.ops.aten._foreach_add.List(t1, t2)

        t1 = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        t2 = [torch.randn(64, 128, device="neuron") for _ in range(3)]

        expected = [a.cpu() + b.cpu() for a, b in zip(t1, t2, strict=False)]
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(t1, t2)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-3, atol=1e-3)

    def test_adam_real_optimizer(self):
        """Test real torch.optim.Adam compiles and runs."""
        model = torch.nn.Linear(256, 128).to("neuron")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        def train_step(x):
            optimizer.zero_grad(set_to_none=True)
            loss = model(x).sum()
            loss.backward()
            optimizer.step()
            return loss

        x = torch.randn(32, 256, device="neuron")

        compiled_step = torch.compile(train_step, backend="neuron")
        loss = compiled_step(x)

        assert loss.device.type == "neuron"
        assert loss.numel() == 1

    @pytest.mark.parametrize("ord", [1, 2, float("inf")])
    def test_foreach_norm(self, ord):
        """Test foreach norm routes to the NKI norm kernels and matches CPU."""

        def fn(tensors):
            return torch.ops.aten._foreach_norm.Scalar(tensors, ord)

        tensors = [torch.randn(64, 128, device="neuron") for _ in range(3)]
        expected = torch.ops.aten._foreach_norm.Scalar([t.cpu() for t in tensors], ord)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    def test_foreach_norm_mixed_shapes_and_empty(self):
        """foreach norm over ragged shapes incl. empty + scalar tensors (edge cases)."""

        def fn(tensors):
            return torch.ops.aten._foreach_norm.Scalar(tensors, 2)

        tensors = [
            torch.randn(64, 128, device="neuron"),
            torch.empty(0, device="neuron"),
            torch.randn(1, device="neuron"),
            torch.randn(7, 3, 5, device="neuron"),
        ]
        expected = torch.ops.aten._foreach_norm.Scalar([t.cpu() for t in tensors], 2)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("ord", [0.5, 3.0])
    def test_foreach_norm_unsupported_ord_falls_back(self, ord):
        """ord not in {1, 2, inf} has no NKI kernel -> decomp must fall back to
        torch.linalg.vector_norm and still match CPU."""

        def fn(tensors):
            return torch.ops.aten._foreach_norm.Scalar(tensors, ord)

        tensors = [torch.randn(64, 128, device="neuron").abs() + 0.1 for _ in range(3)]
        expected = torch.ops.aten._foreach_norm.Scalar([t.cpu() for t in tensors], ord)

        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled(tensors)

        for r, e in zip(result, expected, strict=False):
            torch.testing.assert_close(r.cpu(), e, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestClampDecompositionE2E:
    """E2E tests for clamp_min and clamp_max decompositions"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_clamp_min_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.clamp_min(x, 0.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_clamp_max_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.clamp_max(x, 1.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLerpDecompositionE2E:
    """E2E tests for lerp decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    @pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
    def test_lerp_e2e(self, shape, weight):
        torch.manual_seed(42)

        def fn(start, end):
            return torch.lerp(start, end, weight)

        compiled_fn = torch.compile(fn, backend="neuron")
        start = torch.randn(shape)
        end = torch.randn(shape)
        result = compiled_fn(start.to("neuron"), end.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(start, end), rtol=1e-4, atol=1e-4)

    def test_lerp_float64_scalar_weight_e2e(self):
        """The scalar weight becomes a 0-d float64 constant in the graph."""
        torch.manual_seed(42)

        def fn(start, end):
            return torch.lerp(start, end, 0.4)

        compiled_fn = torch.compile(fn, backend="neuron")
        start = torch.randn(5, 5, dtype=torch.float64)
        end = torch.randn(5, 5, dtype=torch.float64)
        result = compiled_fn(start.to("neuron"), end.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(start, end))

    def test_lerp_float64_scalar_weight_backward_e2e(self):
        torch.manual_seed(42)

        def fn(start, end):
            return torch.lerp(start, end, 0.4).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        start = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
        end = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
        start_n = start.detach().clone().to("neuron").requires_grad_(True)
        end_n = end.detach().clone().to("neuron").requires_grad_(True)

        fn(start, end).backward()
        compiled_fn(start_n, end_n).backward()
        torch.testing.assert_close(start_n.grad.cpu(), start.grad)
        torch.testing.assert_close(end_n.grad.cpu(), end.grad)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSiluDecompositionE2E:
    """E2E tests for silu decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_silu_e2e(self, shape, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.silu(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        rtol = 1e-2 if dtype == torch.float16 else 1e-4
        atol = 1e-2 if dtype == torch.float16 else 1e-4
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLogSigmoidDecompositionE2E:
    """E2E tests for log_sigmoid_forward decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_log_sigmoid_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.logsigmoid(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_log_sigmoid_backward_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.logsigmoid(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSincDecompositionE2E:
    """E2E tests for sinc decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_sinc_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.sinc(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestXlogyDecompositionE2E:
    """E2E tests for xlogy decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_xlogy_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.xlogy(x, y)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        y_cpu = torch.rand(shape) + 0.1
        result = compiled_fn(x_cpu.to("neuron"), y_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, y_cpu), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_xlogy_scalar_self_e2e(self, shape):
        """xlogy.Scalar_Self: scalar * log(tensor). Routes through
        prims.scalar_tensor, which needs the prims_scalar_tensor decomp to lower."""
        torch.manual_seed(42)

        def fn(x):
            return torch.xlogy(2.0, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.rand(shape) + 0.1
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_xlogy_scalar_other_e2e(self, shape):
        """xlogy.Scalar_Other: tensor * log(scalar)."""
        torch.manual_seed(42)

        def fn(x):
            return torch.xlogy(x, 2.0)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.rand(shape) + 0.1
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestPrimsScalarTensorDecompositionE2E:
    """E2E tests for the prims.scalar_tensor decomp (prims_scalar_tensor)."""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_special_xlog1py_self_scalar_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.special.xlog1py(2.0, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.rand(shape) + 0.1
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_special_xlog1py_other_scalar_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.special.xlog1py(x, 2.0)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.rand(shape) + 0.1
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestVdotDecompositionE2E:
    """E2E tests for vdot decomposition"""

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_vdot_e2e(self, n):
        torch.manual_seed(42)

        def fn(a, b):
            return torch.vdot(a, b)

        compiled_fn = torch.compile(fn, backend="neuron")
        a = torch.randn(n)
        b = torch.randn(n)
        result = compiled_fn(a.to("neuron"), b.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(a, b), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestTakeDecompositionE2E:
    """E2E tests for take decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_take_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x, idx):
            return torch.take(x, idx)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape)
        numel = x_cpu.numel()
        idx = torch.randint(0, numel, (5,))
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("shape", [(), (1,), (4, 8)])
    def test_take_0d_index_e2e(self, shape):
        """Regression: a 0-d (scalar) index made the built-in take decomposition
        build an unbacked size and fail the Neuron data-dependent guard. The
        static-shape decomposition keeps the shape static, so a 0-d index works.
        """
        torch.manual_seed(42)

        def fn(x, idx):
            return torch.take(x, idx)

        torch._dynamo.reset()
        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(shape)
        idx = torch.tensor(0)  # 0-d index
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx), rtol=1e-4, atol=1e-4)

    def test_take_negative_index_e2e(self):
        """take normalizes a negative index against the flat numel."""
        torch.manual_seed(42)

        def fn(x, idx):
            return torch.take(x, idx)

        torch._dynamo.reset()
        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(3, 3)
        idx = torch.tensor([-1, -4, -7])  # valid negatives into numel=9
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx), rtol=1e-4, atol=1e-4)

    def test_take_out_variant_e2e(self):
        """The .out overload functionalizes to the same functional take, so the
        one decomposition covers it. The written buffer must match the value."""
        torch.manual_seed(42)

        def fn(x, idx, out):
            return torch.ops.aten.take.out(x, idx, out=out)

        torch._dynamo.reset()
        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(4, 8)
        idx = torch.randint(0, 32, (5,))
        out_cpu = torch.empty(5)
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"), out_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx, out_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestHuberLossDecompositionE2E:
    """E2E tests for huber_loss decomposition"""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_huber_loss_e2e(self, reduction):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.huber_loss(x, y, reduction=reduction, delta=1.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        y_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"), y_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, y_cpu), rtol=1e-4, atol=1e-4)

    def test_huber_loss_backward_e2e(self):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.huber_loss(x, y).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        y_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu, y_cpu).backward()
        compiled_fn(x_neuron, y_cpu.to("neuron")).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSmoothL1LossDecompositionE2E:
    """E2E tests for smooth_l1_loss decomposition"""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_smooth_l1_loss_e2e(self, reduction):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.smooth_l1_loss(x, y, reduction=reduction)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        y_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"), y_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, y_cpu), rtol=1e-4, atol=1e-4)

    def test_smooth_l1_loss_backward_e2e(self):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.smooth_l1_loss(x, y).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        y_cpu = torch.randn(4, 8)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu, y_cpu).backward()
        compiled_fn(x_neuron, y_cpu.to("neuron")).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


class TestWindowFunctionDecompositions:
    """Tests for windowing-function decompositions.

    bartlett/blackman/hamming/hann/kaiser have no PyTorch decomposition and
    fail to legalize in torch-mlir. Each is lowered to arange + analytic ops;
    these check the decompositions match aten across periodic/symmetric modes,
    edge cases (length 0/1), and the parameterized overloads.
    """

    @pytest.mark.parametrize("window_length", [0, 1, 2, 5, 10, 17])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_hann_matches_aten(self, window_length, periodic):
        result = decompositions.hann_window_decomposition(window_length, periodic)
        expected = torch.ops.aten.hann_window.periodic(window_length, periodic)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("window_length", [0, 1, 2, 5, 10, 17])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_hamming_matches_aten(self, window_length, periodic):
        result = decompositions.hamming_window_decomposition(window_length, periodic)
        expected = torch.ops.aten.hamming_window.periodic(window_length, periodic)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("alpha,beta", [(0.54, 0.46), (0.6, 0.4), (0.5, 0.5)])
    def test_hamming_alpha_beta_matches_aten(self, alpha, beta):
        result = decompositions.hamming_window_decomposition(16, True, alpha, beta)
        expected = torch.ops.aten.hamming_window.periodic_alpha_beta(16, True, alpha, beta)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("window_length", [0, 1, 2, 5, 10, 17])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_bartlett_matches_aten(self, window_length, periodic):
        result = decompositions.bartlett_window_decomposition(window_length, periodic)
        expected = torch.ops.aten.bartlett_window.periodic(window_length, periodic)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("window_length", [0, 1, 2, 5, 10, 17])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_blackman_matches_aten(self, window_length, periodic):
        result = decompositions.blackman_window_decomposition(window_length, periodic)
        expected = torch.ops.aten.blackman_window.periodic(window_length, periodic)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("window_length", [0, 1, 2, 5, 10, 17])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_kaiser_matches_aten(self, window_length, periodic):
        result = decompositions.kaiser_window_decomposition(window_length, periodic)
        expected = torch.ops.aten.kaiser_window.periodic(window_length, periodic)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("beta", [12.0, 8.0, 5.0, 0.5])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_kaiser_beta_matches_aten(self, beta, periodic):
        result = decompositions.kaiser_window_decomposition(14, periodic, beta)
        expected = torch.ops.aten.kaiser_window.beta(14, periodic, beta)
        torch.testing.assert_close(result, expected)

    def test_default_is_periodic(self):
        """The base overload (no periodic arg) defaults to periodic=True."""
        result = decompositions.hann_window_decomposition(10)
        expected = torch.ops.aten.hann_window.default(10)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.hann_window.default,
            torch.ops.aten.hann_window.periodic,
            torch.ops.aten.hamming_window.default,
            torch.ops.aten.hamming_window.periodic_alpha,
            torch.ops.aten.hamming_window.periodic_alpha_beta,
            torch.ops.aten.bartlett_window.default,
            torch.ops.aten.blackman_window.default,
            torch.ops.aten.kaiser_window.default,
            torch.ops.aten.kaiser_window.beta,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestWindowFunctionDecompositionsE2E:
    """E2E tests driving the window functions through torch.compile(backend='neuron').

    Exercises the full interception -> trace -> torch-mlir lowering -> execute
    path on device (the direct-call tests above only check decomposition math),
    and compares against the CPU aten reference. Windows are factory ops, so the
    compiled fn constructs the window directly on the neuron device.
    """

    @pytest.mark.parametrize("periodic", [True, False])
    def test_hann_e2e(self, periodic):
        def fn():
            return torch.ops.aten.hann_window.periodic(16, periodic, device="neuron")

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.hann_window.periodic(16, periodic)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("periodic", [True, False])
    def test_hamming_e2e(self, periodic):
        def fn():
            return torch.ops.aten.hamming_window.periodic(16, periodic, device="neuron")

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.hamming_window.periodic(16, periodic)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_hamming_alpha_beta_e2e(self):
        def fn():
            return torch.ops.aten.hamming_window.periodic_alpha_beta(
                16, True, 0.6, 0.4, device="neuron"
            )

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.hamming_window.periodic_alpha_beta(16, True, 0.6, 0.4)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("periodic", [True, False])
    def test_bartlett_e2e(self, periodic):
        def fn():
            return torch.ops.aten.bartlett_window.periodic(16, periodic, device="neuron")

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.bartlett_window.periodic(16, periodic)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("periodic", [True, False])
    def test_blackman_e2e(self, periodic):
        def fn():
            return torch.ops.aten.blackman_window.periodic(16, periodic, device="neuron")

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.blackman_window.periodic(16, periodic)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("beta", [12.0, 8.0, 5.0])
    @pytest.mark.parametrize("periodic", [True, False])
    def test_kaiser_e2e(self, periodic, beta):
        def fn():
            return torch.ops.aten.kaiser_window.beta(16, periodic, beta, device="neuron")

        result = torch.compile(fn, backend="neuron")()
        expected = torch.ops.aten.kaiser_window.beta(16, periodic, beta)
        # Kaiser uses a polynomial I0 approximation (aten.i0 does not lower);
        # accurate to ~1e-6, so a slightly looser tolerance than the others.
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSoftMarginLossDecompositionE2E:
    """E2E tests for soft_margin_loss decomposition"""

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_soft_margin_loss_e2e(self, reduction):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.soft_margin_loss(x, y, reduction=reduction)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        y_cpu = torch.sign(torch.randn(4, 8))  # targets must be +1/-1
        result = compiled_fn(x_cpu.to("neuron"), y_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, y_cpu), rtol=1e-4, atol=1e-4)

    def test_soft_margin_loss_backward_e2e(self):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.nn.functional.soft_margin_loss(x, y).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        y_cpu = torch.sign(torch.randn(4, 8))
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu, y_cpu).backward()
        compiled_fn(x_neuron, y_cpu.to("neuron")).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestEmbeddingDecompositionE2E:
    """E2E tests for embedding decomposition"""

    @pytest.mark.parametrize("num_embeddings,dim", [(10, 4), (100, 32)])
    def test_embedding_e2e(self, num_embeddings, dim):
        torch.manual_seed(42)

        def fn(weight, indices):
            return torch.nn.functional.embedding(indices, weight)

        compiled_fn = torch.compile(fn, backend="neuron")
        weight = torch.randn(num_embeddings, dim)
        indices = torch.randint(0, num_embeddings, (4, 8))
        result = compiled_fn(weight.to("neuron"), indices.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(weight, indices), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestReplicationPadDecompositionE2E:
    """E2E tests for replication_pad decompositions"""

    def test_replication_pad1d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [2, 2], mode="replicate")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_replication_pad2d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [1, 1, 1, 1], mode="replicate")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 4, 4)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_replication_pad3d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [1, 1, 1, 1, 1, 1], mode="replicate")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 4, 4, 4)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestReflectionPadDecompositionE2E:
    """E2E tests for reflection_pad decompositions"""

    def test_reflection_pad1d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [2, 2], mode="reflect")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_reflection_pad2d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [1, 1, 1, 1], mode="reflect")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 4, 4)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_reflection_pad3d_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.pad(x, [1, 1, 1, 1, 1, 1], mode="reflect")

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(1, 3, 4, 4, 4)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestGeluBackwardDecompositionE2E:
    """E2E tests for gelu_backward decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_gelu_backward_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.gelu(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_gelu_backward_compile_matches_cpu(self, dtype, approximate):
        x_cpu = torch.cat([torch.linspace(-10, 10, 801), torch.tensor([0.0, -0.0, 1e4, -1e4])])
        x_cpu = x_cpu.to(dtype).requires_grad_()
        grad = torch.linspace(-2, 2, x_cpu.numel()).to(dtype)
        x_neuron = x_cpu.detach().to("neuron").requires_grad_()

        torch._dynamo.reset()
        compiled_fn = torch.compile(
            lambda t: torch.nn.functional.gelu(t, approximate=approximate),
            backend="neuron",
            fullgraph=True,
        )
        compiled_fn(x_neuron).backward(grad.to("neuron"))
        torch.nn.functional.gelu(x_cpu, approximate=approximate).backward(grad)
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad)

    @pytest.mark.parametrize(
        "dtype,low,rtol,atol",
        [
            (torch.float32, -6.0, 1e-4, 0.0),
            (torch.bfloat16, -6.0, 1.6e-2, 0.0),
            (torch.float16, -5.0, 2e-3, 6e-8),
        ],
    )
    def test_gelu_backward_tanh_negative_tail_compile(self, dtype, low, rtol, atol):
        x = torch.linspace(low, -3, 769).to(dtype)
        grad = torch.ones_like(x)
        expected = torch.ops.aten.gelu_backward(grad.double(), x.double(), approximate="tanh")

        torch._dynamo.reset()
        compiled_fn = torch.compile(
            lambda g, t: torch.ops.aten.gelu_backward(g, t, approximate="tanh"),
            backend="neuron",
            fullgraph=True,
        )
        with torch.no_grad():
            result = compiled_fn(grad.to("neuron"), x.to("neuron")).cpu()
        assert bool((result != 0).all())
        torch.testing.assert_close(result, expected.to(dtype), rtol=rtol, atol=atol)


class TestGeluBackwardTanhDecomposition:
    """CPU checks of the tanh gelu_backward decomposition and its routing."""

    def test_exact_mode_routes_to_custom_call(self):
        decomp = decompositions.neuron_decompositions[torch.ops.aten.gelu_backward.default]
        x = torch.randn(8)
        assert decomp(torch.ones_like(x), x, "none") is NotImplemented

    @pytest.mark.parametrize(
        "dtype,rtol,atol",
        [
            (torch.float32, 1e-4, 1e-7),
            (torch.bfloat16, 1.6e-2, 1e-7),
            (torch.float16, 2e-3, 6e-8),
        ],
    )
    def test_tanh_matches_float64_reference(self, dtype, rtol, atol):
        decomp = decompositions.neuron_decompositions[torch.ops.aten.gelu_backward.default]
        x = torch.cat([torch.linspace(-6, 6, 4801), torch.tensor([0.0, -0.0, 1e4, -1e4])])
        x = x.to(dtype)
        grad = torch.linspace(-2, 2, x.numel()).to(dtype)
        expected = torch.ops.aten.gelu_backward(grad.double(), x.double(), approximate="tanh")
        result = decomp(grad, x, "tanh")
        assert result.dtype == dtype
        torch.testing.assert_close(result, expected.to(dtype), rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_tanh_edge_values_match_cpu(self, dtype):
        decomp = decompositions.neuron_decompositions[torch.ops.aten.gelu_backward.default]
        x = torch.tensor([float("inf"), float("-inf"), float("nan"), 0.0, -0.0], dtype=dtype)
        grad = torch.ones_like(x)
        expected = torch.ops.aten.gelu_backward(grad, x, approximate="tanh")
        torch.testing.assert_close(decomp(grad, x, "tanh"), expected, equal_nan=True)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestThresholdBackwardDecompositionE2E:
    """E2E tests for threshold_backward decomposition (relu backward)"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_relu_backward_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.relu(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)

    def test_backward_nan_input_e2e(self):
        """A NaN input keeps its gradient: CPU uses x <= threshold ? 0 : grad."""

        def fn(x):
            return torch.nn.functional.threshold(x, 0.0, 0.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        values = [float("nan"), -1.0, 0.0, 2.0, float("inf"), -float("inf")]
        grad = torch.arange(1.0, len(values) + 1)
        x_cpu = torch.tensor(values, requires_grad=True)
        x_neuron = torch.tensor(values, device="neuron", requires_grad=True)

        fn(x_cpu).backward(grad)
        compiled_fn(x_neuron).backward(grad.to("neuron"))
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=0, atol=0)

    def test_grad_input_variant_e2e(self):
        """The grad_input (out=) overload decomposes too, and writes the out tensor."""
        from torch_neuronx.neuron_dynamo_backend.decompositions import neuron_decompositions

        assert torch.ops.aten.threshold_backward.grad_input in neuron_decompositions

        def fn(grad, x, out):
            return torch.ops.aten.threshold_backward.grad_input(grad, x, 0.0, grad_input=out)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.tensor([float("nan"), -1.0, 0.0, 2.0, float("inf"), -float("inf")])
        grad = torch.arange(1.0, x.numel() + 1)
        expected = torch.ops.aten.threshold_backward(grad, x, 0.0)
        out = torch.empty(x.numel(), device="neuron")
        result = compiled_fn(grad.to("neuron"), x.to("neuron"), out)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSoftplusBackwardDecompositionE2E:
    """E2E tests for softplus_backward decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_softplus_backward_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.softplus(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNativeLayerNormBackwardDecompositionE2E:
    """E2E tests for native_layer_norm_backward decomposition"""

    @pytest.mark.parametrize(
        "shape,normalized_shape",
        [((4, 8), [8]), ((2, 4, 8), [8]), ((2, 4, 8), [4, 8])],
    )
    def test_layer_norm_backward_e2e(self, shape, normalized_shape):
        torch.manual_seed(42)
        ln = nn.LayerNorm(normalized_shape)

        def fn(x):
            return ln(x).sum()

        ln_neuron = nn.LayerNorm(normalized_shape)
        ln_neuron.load_state_dict(ln.state_dict())
        ln_neuron.to("neuron")

        def fn_neuron(x):
            return ln_neuron(x).sum()

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNativeDropoutBackwardDecompositionE2E:
    """E2E tests for native_dropout_backward decomposition"""

    def test_dropout_backward_e2e(self):
        torch.manual_seed(42)

        # Dropout with p=0 to get deterministic mask (all ones)
        def fn(x):
            return torch.nn.functional.dropout(x, p=0.0, training=True).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestIndexAddDecompositionE2E:
    """E2E tests for index_add decomposition"""

    @pytest.mark.parametrize("dim", [0, 1])
    def test_index_add_e2e(self, dim):
        torch.manual_seed(42)

        def fn(x, idx, src):
            return x.index_add(dim, idx, src)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.zeros(5, 4)
        idx = torch.tensor([0, 2, 4]) if dim == 0 else torch.tensor([1, 3])
        src_shape = [3, 4] if dim == 0 else [5, 2]
        src = torch.randn(src_shape)

        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx, src), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestIndexFillDecompositionE2E:
    """E2E tests for index_fill decomposition"""

    @pytest.mark.parametrize("dim", [0, 1])
    def test_index_fill_e2e(self, dim):
        torch.manual_seed(42)

        def fn(x, idx):
            return x.index_fill(dim, idx, 99.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 5)
        idx = torch.tensor([0, 2])

        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestStdMeanDecompositionE2E:
    """E2E tests for std_mean.correction decomposition"""

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_std_mean_e2e(self, dim, keepdim):
        torch.manual_seed(42)

        def fn(x):
            return torch.std_mean(x, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        result_std, result_mean = compiled_fn(x_cpu.to("neuron"))
        expected_std, expected_mean = fn(x_cpu)
        torch.testing.assert_close(result_std.cpu(), expected_std, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(result_mean.cpu(), expected_mean, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestIsinDecompositionE2E:
    """E2E tests for isin decomposition"""

    def test_isin_e2e(self):
        torch.manual_seed(42)

        def fn(elements, test_elements):
            return torch.isin(elements, test_elements)

        compiled_fn = torch.compile(fn, backend="neuron")
        elements = torch.tensor([1, 2, 3, 4, 5])
        test_elements = torch.tensor([2, 4, 6])
        result = compiled_fn(elements.to("neuron"), test_elements.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(elements, test_elements))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestGridSampler2dDecompositionE2E:
    """E2E tests for grid_sampler_2d decomposition"""

    def test_grid_sampler_2d_e2e(self):
        torch.manual_seed(42)

        def fn(input, grid):
            return torch.nn.functional.grid_sample(input, grid, align_corners=True)

        compiled_fn = torch.compile(fn, backend="neuron")
        input_cpu = torch.randn(1, 1, 4, 4)
        grid_cpu = torch.randn(1, 3, 3, 2).clamp(-1, 1)

        result = compiled_fn(input_cpu.to("neuron"), grid_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(input_cpu, grid_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestPreluDecompositionE2E:
    """E2E tests for _prelu_kernel decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8), (2, 4, 8)])
    def test_prelu_e2e(self, shape):
        torch.manual_seed(42)

        weight = torch.tensor([0.25])

        def fn(x):
            return torch.nn.functional.prelu(x, weight)

        weight_neuron = weight.to("neuron")

        def fn_neuron(x):
            return torch.nn.functional.prelu(x, weight_neuron)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        x_cpu = torch.randn(shape)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)

    def test_prelu_backward_e2e(self):
        torch.manual_seed(42)

        prelu_cpu = nn.PReLU()
        prelu_neuron = nn.PReLU()
        prelu_neuron.load_state_dict(prelu_cpu.state_dict())
        prelu_neuron.to("neuron")

        def fn_cpu(x):
            return prelu_cpu(x).sum()

        def fn_neuron(x):
            return prelu_neuron(x).sum()

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn_cpu(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestGluBackwardDecompositionE2E:
    """E2E tests for glu_backward decomposition"""

    @pytest.mark.parametrize("dim", [-1, 1])
    def test_glu_backward_e2e(self, dim):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.glu(x, dim=dim).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestHardsigmoidBackwardDecompositionE2E:
    """E2E tests for hardsigmoid_backward decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_hardsigmoid_backward_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.hardsigmoid(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestHardswishBackwardDecompositionE2E:
    """E2E tests for hardswish_backward decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_hardswish_backward_e2e(self, shape):
        torch.manual_seed(42)

        def fn(x):
            return torch.nn.functional.hardswish(x).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(shape, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLogitBackwardDecompositionE2E:
    """E2E tests for logit_backward decomposition"""

    def test_logit_backward_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.logit(x, eps=1e-6).sum()

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.rand(4, 8, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(x_cpu).backward()
        compiled_fn(x_neuron).backward()
        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3)


# Integer dtypes the bitwise/shift bridges must handle. The bridge wraps the
# scalar operand as a 0-d tensor of the input's dtype, so each dtype exercises a
# distinct StableHLO path.
_BITWISE_SHIFT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBitwiseShiftDecompositionE2E:
    """E2E tests for bitwise shift decompositions."""

    @pytest.mark.parametrize("dtype", _BITWISE_SHIFT_DTYPES)
    def test_right_shift_tensor_scalar_e2e(self, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.bitwise_right_shift(x, 1)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randint(0, 100, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dtype", _BITWISE_SHIFT_DTYPES)
    def test_left_shift_tensor_scalar_e2e(self, dtype):
        torch.manual_seed(42)

        def fn(x):
            return torch.bitwise_left_shift(x, 2)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randint(0, 8, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dtype", _BITWISE_SHIFT_DTYPES)
    def test_left_shift_scalar_tensor_e2e(self, dtype):
        """Scalar on the left: bitwise_left_shift(2, tensor)."""
        torch.manual_seed(42)

        def fn(x):
            return torch.bitwise_left_shift(2, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randint(0, 5, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBitwiseLogicalDecompositionE2E:
    """E2E tests for bitwise_and/or/xor Scalar_Tensor decompositions."""

    # Logical bitwise ops support integer dtypes AND bool.
    _DTYPES = (*_BITWISE_SHIFT_DTYPES, torch.bool)

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_bitwise_and_scalar_tensor_e2e(self, dtype):
        torch.manual_seed(42)
        scalar = True if dtype is torch.bool else 0xF

        def fn(x):
            return torch.bitwise_and(scalar, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        hi = 2 if dtype is torch.bool else 100
        x_cpu = torch.randint(0, hi, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_bitwise_or_scalar_tensor_e2e(self, dtype):
        torch.manual_seed(42)
        scalar = True if dtype is torch.bool else 0x0F

        def fn(x):
            return torch.bitwise_or(scalar, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        hi = 2 if dtype is torch.bool else 100
        x_cpu = torch.randint(0, hi, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_bitwise_xor_scalar_tensor_e2e(self, dtype):
        torch.manual_seed(42)
        scalar = True if dtype is torch.bool else 0xF

        def fn(x):
            return torch.bitwise_xor(scalar, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        hi = 2 if dtype is torch.bool else 100
        x_cpu = torch.randint(0, hi, (4, 8), dtype=dtype)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestFillDecompositionE2E:
    """E2E tests for fill.Scalar and fill.Tensor decompositions"""

    def test_fill_scalar_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.fill(x, 5.0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    def test_fill_tensor_e2e(self):
        torch.manual_seed(42)

        val = torch.tensor(7.0)

        def fn(x):
            return torch.fill(x, val)

        val_neuron = val.to("neuron")

        def fn_neuron(x):
            return torch.fill(x, val_neuron)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        x_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestRsubDecompositionE2E:
    """E2E tests for rsub.Tensor decomposition"""

    @pytest.mark.parametrize("shape", [(8,), (4, 8)])
    def test_rsub_e2e(self, shape):
        torch.manual_seed(42)

        def fn(a, b):
            return torch.rsub(a, b)

        compiled_fn = torch.compile(fn, backend="neuron")
        a = torch.randn(shape)
        b = torch.randn(shape)
        result = compiled_fn(a.to("neuron"), b.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(a, b), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestRemainderDecompositionE2E:
    """E2E tests for remainder.Scalar_Tensor decomposition."""

    def test_remainder_scalar_tensor_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.remainder(10.0, x)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.tensor([3.0, 4.0, 5.0, 7.0])
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestCopysignScalarDecompositionE2E:
    """E2E tests for copysign.Scalar decomposition:q."""

    @pytest.mark.parametrize("scalar", [2.0, -3.0])
    def test_copysign_scalar_e2e(self, scalar):
        torch.manual_seed(42)

        def fn(x):
            return torch.copysign(x, scalar)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        x_cpu = torch.randn(4, 8)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSpecialFunctionsDecompositionE2E:
    """E2E tests for special_* decompositions"""

    def test_special_xlog1py_e2e(self):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.special.xlog1py(x, y)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.randn(8)
        y = torch.rand(8) + 0.1
        result = compiled_fn(x.to("neuron"), y.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x, y), rtol=1e-4, atol=1e-4)

    def test_special_entr_e2e(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.special.entr(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.rand(8) + 0.1
        result = compiled_fn(x.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestRandomDistributionDecompositionE2E:
    """E2E tests for random distribution decompositions (cauchy, geometric, log_normal).
    These are non-deterministic so we only check shape and dtype."""

    def test_cauchy_e2e(self):
        def fn(x):
            return torch.ops.aten.cauchy.default(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.empty(4, 8, device="neuron")
        result = compiled_fn(x)
        assert result.shape == (4, 8)

    def test_geometric_e2e(self):
        def fn(x):
            return torch.ops.aten.geometric.default(x, 0.5)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.empty(4, 8, device="neuron")
        result = compiled_fn(x)
        assert result.shape == (4, 8)

    def test_log_normal_e2e(self):
        def fn(x):
            return torch.ops.aten.log_normal.default(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.empty(4, 8, device="neuron")
        result = compiled_fn(x)
        assert result.shape == (4, 8)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLinspaceDecompositionUnit:
    """Unit tests for linspace_decomposition edge cases"""

    @pytest.mark.parametrize("steps,expected_len", [(0, 0), (1, 1), (2, 2)])
    def test_edge_cases(self, steps, expected_len):
        result = decompositions.linspace_decomposition(0.0, 10.0, steps)
        assert result.shape == (expected_len,)
        if steps == 1:
            assert result[0] == 0.0
        if steps == 2:
            torch.testing.assert_close(result, torch.tensor([0.0, 10.0]))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_output_dtype(self, dtype):
        result = decompositions.linspace_decomposition(0.0, 10.0, 5, dtype=dtype)
        assert result.dtype == dtype
        assert result.shape == (5,)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLinspaceLogspaceDecompositionE2E:
    """E2E tests for linspace and logspace decompositions"""

    def test_linspace_scalar_tensor_e2e(self):
        torch.manual_seed(42)

        end = torch.tensor(10.0)

        def fn():
            return torch.ops.aten.linspace.Scalar_Tensor(0.0, end, 5)

        end_neuron = end.to("neuron")

        def fn_neuron():
            return torch.ops.aten.linspace.Scalar_Tensor(0.0, end_neuron, 5)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        result = compiled_fn()
        torch.testing.assert_close(result.cpu(), fn(), rtol=1e-4, atol=1e-4)

    def test_linspace_tensor_scalar_e2e(self):
        torch.manual_seed(42)

        start = torch.tensor(0.0)

        def fn():
            return torch.ops.aten.linspace.Tensor_Scalar(start, 10.0, 5)

        start_neuron = start.to("neuron")

        def fn_neuron():
            return torch.ops.aten.linspace.Tensor_Scalar(start_neuron, 10.0, 5)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        result = compiled_fn()
        torch.testing.assert_close(result.cpu(), fn(), rtol=1e-4, atol=1e-4)

    def test_linspace_tensor_tensor_e2e(self):
        torch.manual_seed(42)

        start = torch.tensor(0.0)
        end = torch.tensor(10.0)

        def fn():
            return torch.ops.aten.linspace.Tensor_Tensor(start, end, 5)

        start_neuron = start.to("neuron")
        end_neuron = end.to("neuron")

        def fn_neuron():
            return torch.ops.aten.linspace.Tensor_Tensor(start_neuron, end_neuron, 5)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        result = compiled_fn()
        torch.testing.assert_close(result.cpu(), fn(), rtol=1e-4, atol=1e-4)

    def test_logspace_e2e(self):
        torch.manual_seed(42)

        def fn():
            return torch.logspace(0, 2, 5)

        compiled_fn = torch.compile(fn, backend="neuron")
        result = compiled_fn()
        torch.testing.assert_close(result.cpu(), fn(), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_linspace_dtype_e2e(self, dtype):
        start = torch.tensor(0.0)
        end = torch.tensor(10.0)

        def fn():
            return torch.ops.aten.linspace.Tensor_Tensor(start, end, 5, dtype=dtype)

        start_neuron = start.to("neuron")
        end_neuron = end.to("neuron")

        def fn_neuron():
            return torch.ops.aten.linspace.Tensor_Tensor(start_neuron, end_neuron, 5, dtype=dtype)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        result = compiled_fn()
        assert result.dtype == dtype
        torch.testing.assert_close(result.cpu(), fn(), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestUnsafeMaskedIndexDecompositionE2E:
    """E2E tests for _unsafe_masked_index and _unsafe_masked_index_put_accumulate"""

    def test_unsafe_masked_index_via_gather(self):
        """Test _unsafe_masked_index indirectly via gather which may use it."""
        torch.manual_seed(42)

        def fn(x, idx):
            return torch.gather(x, 1, idx)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 8)
        idx = torch.randint(0, 8, (4, 3))
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx), rtol=1e-4, atol=1e-4)

    def test_unsafe_masked_index_put_accumulate_via_scatter_add(self):
        """Test _unsafe_masked_index_put_accumulate indirectly via scatter_add."""
        torch.manual_seed(42)

        def fn(x, idx, src):
            return x.scatter_add(1, idx, src)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.zeros(4, 8)
        idx = torch.randint(0, 8, (4, 3))
        src = torch.randn(4, 3)
        result = compiled_fn(x_cpu.to("neuron"), idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu, idx, src), rtol=1e-4, atol=1e-4)


class TestBucketizeScalarDecomposition:
    """Hardware-free numeric tests for the bucketize.Scalar decomposition."""

    def test_bucketize_scalar_float(self):
        boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])
        result = decompositions.bucketize_scalar_decomposition(4.5, boundaries)
        torch.testing.assert_close(result, torch.bucketize(4.5, boundaries))

    def test_bucketize_scalar_right(self):
        boundaries = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0])
        result = decompositions.bucketize_scalar_decomposition(2.0, boundaries, right=True)
        torch.testing.assert_close(result, torch.bucketize(2.0, boundaries, right=True))

    def test_bucketize_scalar_fractional_int_boundaries(self):
        """Fractional scalar against integer boundaries must not be truncated.

        Regression: forcing the scalar to ``boundaries.dtype`` cast 2.5 to 2
        before bucketing, returning 1 instead of the correct 2. The
        decomposition now promotes via ``torch.result_type`` to match upstream.
        """
        boundaries = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        result = decompositions.bucketize_scalar_decomposition(2.5, boundaries)
        torch.testing.assert_close(result, torch.bucketize(2.5, boundaries))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBucketizeDecompositionE2E:
    """E2E tests for bucketize.Scalar decomposition"""

    def test_bucketize_scalar_e2e(self):
        torch.manual_seed(42)

        boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])

        def fn():
            return torch.bucketize(4.5, boundaries)

        boundaries_neuron = boundaries.to("neuron")

        def fn_neuron():
            return torch.bucketize(4.5, boundaries_neuron)

        compiled_fn = torch.compile(fn_neuron, backend="neuron")
        result = compiled_fn()
        torch.testing.assert_close(result.cpu(), fn())

    @pytest.mark.parametrize("value", [0.5, 2.5, 4.5, 7.5, 9.5])
    def test_bucketize_scalar_parametrized_e2e(self, value):
        """Scalar-value bucketize via torch.compile across multiple scalar
        inputs — regression test for the scalar-indexing failure.

        Before the fix, ``bucketize.Scalar`` would fail with
        ``GuardOnDataDependentSymNode: Could not extract specialized integer
        from data-dependent expression u0``: upstream ``_refs.bucketize``
        promotes the scalar via ``torch.tensor(a)`` to a 0-D fake tensor, and
        the subsequent ``boundaries[mid]`` advanced-indexing meta rule
        allocates an unbacked SymInt for the output shape."""
        boundaries_cpu = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])

        def fn(b):
            return torch.bucketize(value, b)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(boundaries_cpu.to("neuron"))
        expected = fn(boundaries_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("right", [False, True])
    def test_bucketize_scalar_right_e2e(self, right):
        """Scalar-value bucketize honouring the ``right`` boundary flag."""
        boundaries_cpu = torch.tensor([1.0, 2.0, 2.0, 3.0, 4.0])
        value = 2.0

        def fn(b):
            return torch.bucketize(value, b, right=right)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(boundaries_cpu.to("neuron"))
        expected = fn(boundaries_cpu)

        torch.testing.assert_close(result.cpu(), expected)

    def test_bucketize_scalar_out_e2e(self):
        """Explicit-out scalar bucketize via the aten overload.

        ``torch.bucketize``'s Python API rejects scalar+out, so this exercises
        ``torch.ops.aten.bucketize.Scalar_out`` directly. The .Scalar_out
        overload additionally requires overriding a broken upstream meta
        (``meta_bucketize_scalar`` doesn't accept ``out=``, unlike its
        ``.Tensor`` sibling); the fix registers a corrected fake impl with
        ``allow_override=True`` so Dynamo's fake-tensor pass succeeds."""
        boundaries_cpu = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0])
        value = 4.5

        def fn(b, out):
            return torch.ops.aten.bucketize.Scalar_out(value, b, out=out)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out_neuron = torch.empty((), dtype=torch.int64, device="neuron")
        result = compiled_fn(boundaries_cpu.to("neuron"), out_neuron)

        expected_out = torch.empty((), dtype=torch.int64)
        fn(boundaries_cpu, expected_out)

        torch.testing.assert_close(result.cpu(), expected_out)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAddmmActivationDecompositionE2E:
    """E2E tests for _addmm_activation decomposition"""

    def test_addmm_activation_relu_e2e(self):
        torch.manual_seed(42)

        def fn(input, m1, m2):
            # _addmm_activation is addmm + activation fused
            return torch.ops.aten._addmm_activation.default(input, m1, m2, use_gelu=False)

        compiled_fn = torch.compile(fn, backend="neuron")
        input_cpu = torch.randn(4)
        m1 = torch.randn(3, 5)
        m2 = torch.randn(5, 4)
        result = compiled_fn(input_cpu.to("neuron"), m1.to("neuron"), m2.to("neuron"))
        expected = fn(input_cpu, m1, m2)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_addmm_activation_gelu_e2e(self):
        torch.manual_seed(42)

        def fn(input, m1, m2):
            return torch.ops.aten._addmm_activation.default(input, m1, m2, use_gelu=True)

        compiled_fn = torch.compile(fn, backend="neuron")
        input_cpu = torch.randn(4)
        m1 = torch.randn(3, 5)
        m2 = torch.randn(5, 4)
        result = compiled_fn(input_cpu.to("neuron"), m1.to("neuron"), m2.to("neuron"))
        expected = fn(input_cpu, m1, m2)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestChunkCatDecompositionE2E:
    """E2E tests for _chunk_cat decomposition"""

    def test_chunk_cat_e2e(self):
        torch.manual_seed(42)

        def fn(x, y):
            return torch.ops.aten._chunk_cat.default([x, y], dim=0, num_chunks=2)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        result = compiled_fn(x.to("neuron"), y.to("neuron"))
        expected = fn(x, y)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestBatchNormBackwardDecompositionE2E:
    """E2E tests for batch_norm_backward decomposition"""

    def test_batch_norm_backward_e2e(self):
        torch.manual_seed(42)

        class BNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm2d(8)

            def forward(self, x):
                return self.bn(x).sum()

        model_cpu = BNModel().train()
        model_neuron = BNModel().train()
        model_neuron.load_state_dict(model_cpu.state_dict())
        model_neuron.to("neuron")

        compiled_model = torch.compile(model_neuron, backend="neuron")

        x_cpu = torch.randn(2, 8, 4, 4, requires_grad=True)
        x_neuron = x_cpu.detach().clone().to("neuron").requires_grad_(True)

        model_cpu(x_cpu).backward()
        compiled_model(x_neuron).backward()

        torch.testing.assert_close(x_neuron.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAllDimsDecompositionE2E:
    """E2E tests for all.dims decomposition"""

    def test_all_dims_single(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.ops.aten.all.dims(x, [1])

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.tensor([[True, True, False], [True, True, True]])
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    def test_all_dims_multiple(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.ops.aten.all.dims(x, [0, 2])

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.ones(4, 3, 5, dtype=torch.bool)
        x_cpu[2, 1, 3] = False
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    def test_all_dims_keepdim(self):
        torch.manual_seed(42)

        def fn(x):
            return torch.ops.aten.all.dims(x, [0, 1], True)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.ones(4, 3, 5, dtype=torch.bool)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dtype", [torch.int32, torch.bfloat16, torch.float32])
    def test_all_dims_numeric_dtype(self, dtype):
        """Test all.dims with non-bool inputs (non-zero is truthy)"""

        def fn(x):
            return torch.ops.aten.all.dims(x, [1])

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.ones(3, 4, dtype=dtype)
        x_cpu[1, 2] = 0
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSoftshrinkDecompositionE2E:
    """E2E tests for aten.softshrink through torch-mlir's DecomposeAtenSoftshrinkOp.

    PyTorch decomposes the functional op in Python before torch-mlir sees it, so
    these tests use the .out overload, which functionalization turns into
    aten.softshrink.default after that point.
    """

    VALUES = (-3.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 3.0)
    SPECIALS = (float("nan"), float("inf"), -float("inf"))

    @staticmethod
    def _run_out(x, lambd):
        # Each case recompiles fn; reset so dynamo never hits its recompile
        # limit and silently falls back to eager (CPU fallback) for later cases.
        torch._dynamo.reset()

        def fn(x, out):
            return torch.ops.aten.softshrink.out(x, lambd, out=out)

        compiled_fn = torch.compile(fn, backend="neuron")
        out = torch.empty_like(x, device="neuron")
        with torch.no_grad():
            result = compiled_fn(x.to("neuron"), out)
        return result.cpu(), out.cpu()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("lambd", [0.5, 1.0, 0.0, 2.0, 1, 2])
    def test_out_matches_cpu(self, lambd, dtype):
        """x < -lambd gives x + lambd, NaN stays NaN, and an int lambd lowers."""
        x = torch.tensor(self.VALUES + self.SPECIALS, dtype=dtype)
        expected = torch.nn.functional.softshrink(x, lambd)
        result, out = self._run_out(x, lambd)
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)

    def test_out_random_matches_cpu(self):
        torch.manual_seed(0)
        x = torch.randn(256, 512) * 3
        expected = torch.nn.functional.softshrink(x, 1.0)
        result, _ = self._run_out(x, 1.0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestShrinkBackwardDecompositionsE2E:
    """E2E tests for hardshrink/softshrink backward via torch.compile(backend='neuron').

    Each op is driven through the full interception -> trace -> torch-mlir
    lowering -> execute path on device and compared against a CPU reference.
    Backward ops are run under torch.no_grad(), matching how autograd invokes them.
    """

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("lambd", [0.5, 1.0, 0.0, 2.0])
    def test_hardshrink_backward_e2e(self, lambd, dtype):
        torch.manual_seed(0)

        def fn(grad, x):
            return torch.ops.aten.hardshrink_backward.default(grad, x, lambd)

        compiled_fn = torch.compile(fn, backend="neuron")
        grad = torch.randn(64, dtype=dtype)
        x = torch.randn(64, dtype=dtype)
        with torch.no_grad():
            result = compiled_fn(grad.to("neuron"), x.to("neuron"))
            expected = fn(grad, x)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("lambd", [0.5, 1.0, 0.0, 2.0])
    def test_softshrink_backward_e2e(self, lambd, dtype):
        torch.manual_seed(0)

        def fn(grad, x):
            return torch.ops.aten.softshrink_backward.default(grad, x, lambd)

        compiled_fn = torch.compile(fn, backend="neuron")
        grad = torch.randn(64, dtype=dtype)
        x = torch.randn(64, dtype=dtype)
        with torch.no_grad():
            result = compiled_fn(grad.to("neuron"), x.to("neuron"))
            expected = fn(grad, x)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_shrink_backward_boundary_values(self, dtype):
        """Values exactly at +/-lambd are zeroed (strict inequality)."""

        def fn(grad, x):
            return torch.ops.aten.hardshrink_backward.default(grad, x, 0.5)

        compiled_fn = torch.compile(fn, backend="neuron")
        x = torch.tensor([-0.5, 0.5, 0.0, 1.0], dtype=dtype)
        grad = torch.ones_like(x)
        with torch.no_grad():
            result = compiled_fn(grad.to("neuron"), x.to("neuron"))
            expected = fn(grad, x)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("op_name", ["hardshrink_backward", "softshrink_backward"])
    def test_shrink_backward_grad_input_overload_e2e(self, op_name, dtype):
        """The .grad_input out-variant reaches the registered .default decomp via
        functionalization (it is intentionally not in neuron_decompositions, so a
        registration assert can't cover it — only an e2e run can)."""
        torch.manual_seed(0)
        op = getattr(torch.ops.aten, op_name).grad_input

        def fn(grad, x):
            out = torch.empty_like(x)
            return op(grad, x, 0.5, grad_input=out)

        compiled_fn = torch.compile(fn, backend="neuron")
        grad = torch.randn(64, dtype=dtype)
        x = torch.randn(64, dtype=dtype)
        with torch.no_grad():
            result = compiled_fn(grad.to("neuron"), x.to("neuron"))
            expected = fn(grad, x)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.hardshrink_backward.default,
            torch.ops.aten.softshrink_backward.default,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestNllLoss2dBackwardDecompositionE2E:
    """E2E test for nll_loss2d_backward via torch.compile(backend='neuron')."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_nll_loss2d_backward_e2e(self, dtype):
        torch.manual_seed(0)
        n, c, h, w = 2, 4, 3, 3
        x = torch.randn(n, c, h, w, dtype=dtype)
        target = torch.randint(0, c, (n, h, w))
        out, total_weight = torch.ops.aten.nll_loss2d_forward.default(x, target, None, 1, -100)
        grad_output = torch.randn_like(out)

        def fn(grad_output, x, target, total_weight):
            return torch.ops.aten.nll_loss2d_backward.default(
                grad_output, x, target, None, 1, -100, total_weight
            )

        compiled_fn = torch.compile(fn, backend="neuron")
        with torch.no_grad():
            result = compiled_fn(
                grad_output.to("neuron"),
                x.to("neuron"),
                target.to("neuron"),
                total_weight.to("neuron"),
            )
            expected = fn(grad_output, x, target, total_weight)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.nll_loss2d_backward.default,
            torch.ops.aten.nll_loss2d_backward.grad_input,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestScatterReduceDecompositionE2E:
    """E2E tests for scatter.reduce / scatter.value_reduce decompositions."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.scatter.reduce in decompositions.neuron_decompositions
        assert torch.ops.aten.scatter.value_reduce in decompositions.neuron_decompositions

    # torch.scatter(reduce=...) accepts "add" / "multiply". The decomposition
    # routes "add" to scatter_reduce.two(sum); "multiply" falls back to PyTorch
    # (prod semantics differ), so only "add" is exercised here -- and "add" is
    # the only reduce the shape registry / vertical suite uses.
    @pytest.mark.parametrize("reduce", ["add"])
    @pytest.mark.parametrize("dim", [0, 1])
    def test_scatter_src_reduce_e2e(self, reduce, dim):
        """scatter(reduce=...) with a tensor src via torch.compile."""
        torch.manual_seed(0)

        def fn(x, index, src):
            return torch.scatter(x, dim, index, src, reduce=reduce)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(8, 8)
        index_cpu = torch.randint(0, 8, (8, 8))
        src_cpu = torch.randn(8, 8)

        expected = fn(x_cpu, index_cpu, src_cpu)
        result = compiled_fn(x_cpu.to("neuron"), index_cpu.to("neuron"), src_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("reduce", ["add"])
    def test_scatter_value_reduce_e2e(self, reduce):
        """scatter(reduce=...) with a scalar value via torch.compile."""
        torch.manual_seed(0)

        def fn(x, index):
            return torch.scatter(x, 0, index, 2.5, reduce=reduce)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(8, 8)
        index_cpu = torch.randint(0, 8, (8, 8))

        expected = fn(x_cpu, index_cpu)
        result = compiled_fn(x_cpu.to("neuron"), index_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


class TestScatterReduceTwoDecomposition:
    """scatter_reduce with amax, amin or prod: the dense and the sorted path both match ATen."""

    @pytest.mark.parametrize("dense_pairs", [1 << 22, 0], ids=["dense", "sorted"])
    @pytest.mark.parametrize("reduce", ["amax", "amin", "prod"])
    @pytest.mark.parametrize("include_self", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
    @pytest.mark.parametrize(
        "shape,index_shape,dim",
        [((10, 5), (8, 5), 0), ((10, 5), (8, 3), 0), ((3, 9, 4), (3, 7, 4), 1), ((7,), (20,), 0)],
    )
    def test_matches_aten(
        self, monkeypatch, dense_pairs, reduce, include_self, dtype, shape, index_shape, dim
    ):
        from torch.fx.experimental.proxy_tensor import make_fx

        monkeypatch.setattr(decompositions, "_DENSE_SCATTER_PAIRS", dense_pairs)
        torch.manual_seed(0)
        if dtype.is_floating_point:
            x, src = torch.randn(shape), torch.randn(index_shape)
        else:
            x, src = (
                torch.randint(-3, 4, shape, dtype=dtype),
                torch.randint(-3, 4, index_shape, dtype=dtype),
            )
        index = torch.randint(0, shape[dim], index_shape)

        def fn(a, i, u):
            return torch.scatter_reduce(a, dim, i, u, reduce, include_self=include_self)

        gm = make_fx(fn, decomposition_table=decompositions.get_compile_decomposition_table())(
            x, index, src
        )
        assert "scatter_reduce" not in str(gm.graph)
        torch.testing.assert_close(gm(x, index, src), fn(x, index, src))

    @pytest.mark.parametrize("reduce", ["amax", "prod"])
    @pytest.mark.parametrize("include_self", [True, False])
    def test_sorted_path_chunks_long_inputs(self, monkeypatch, reduce, include_self):
        from torch.fx.experimental.proxy_tensor import make_fx

        monkeypatch.setattr(decompositions, "_DENSE_SCATTER_PAIRS", 0)
        monkeypatch.setattr(decompositions, "_MAX_SORT_LEN", 8)
        torch.manual_seed(0)
        x, index, src = torch.randn(6, 4), torch.randint(0, 6, (30, 4)), torch.randn(30, 4)

        def fn(a, i, u):
            return torch.scatter_reduce(a, 0, i, u, reduce, include_self=include_self)

        table = decompositions.get_compile_decomposition_table()
        gm = make_fx(fn, decomposition_table=table)(x, index, src)
        torch.testing.assert_close(gm(x, index, src), fn(x, index, src))

    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    def test_sum_and_mean_keep_the_direct_lowering(self, reduce):
        x, index, src = torch.randn(10, 5), torch.randint(0, 10, (8, 5)), torch.randn(8, 5)
        assert (
            decompositions.scatter_reduce_two_decomposition(x, 0, index, src, reduce)
            is NotImplemented
        )


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestScatterReduceTwoDecompositionE2E:
    """scatter_reduce with amax, amin or prod and repeated indices, through torch.compile."""

    @pytest.mark.parametrize("reduce", ["amax", "amin", "prod"])
    @pytest.mark.parametrize(
        "shape,index_shape", [((10, 5), (8, 5)), ((256, 64), (4096, 64))], ids=["dense", "sorted"]
    )
    def test_scatter_reduce_e2e(self, reduce, shape, index_shape):
        torch.manual_seed(0)
        x, index, src = (
            torch.randn(shape),
            torch.randint(0, shape[0], index_shape),
            torch.randn(index_shape),
        )

        def fn(a, i, u):
            return torch.scatter_reduce(a, 0, i, u, reduce, include_self=True)

        result = torch.compile(fn, backend="neuron")(
            x.to("neuron"), index.to("neuron"), src.to("neuron")
        )
        torch.testing.assert_close(result.cpu(), fn(x, index, src), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestIndexReduceDecompositionE2E:
    """E2E tests for index_reduce decomposition."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.index_reduce.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("reduce", ["prod", "amax", "amin", "mean"])
    @pytest.mark.parametrize("include_self", [True, False])
    def test_index_reduce_e2e(self, reduce, include_self):
        """index_reduce via torch.compile, including the sparse (untouched-row) case."""
        torch.manual_seed(0)

        def fn(x, index, source):
            return torch.index_reduce(x, 0, index, source, reduce, include_self=include_self)

        compiled_fn = torch.compile(fn, backend="neuron")

        # 64 indices into 256 rows -> many rows untouched, exercising the
        # untouched-row handling.
        x_cpu = torch.randn(256, 256)
        index_cpu = torch.randint(0, 256, (64,))
        source_cpu = torch.randn(64, 256)

        expected = fn(x_cpu, index_cpu, source_cpu)
        result = compiled_fn(x_cpu.to("neuron"), index_cpu.to("neuron"), source_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
    @pytest.mark.parametrize("reduce", ["prod", "amax", "amin", "mean"])
    def test_index_reduce_scalar_input_e2e(self, reduce, dtype):
        """0-d (scalar) self/source must not IndexError.

        A scalar tensor has shape (), so the decomposition's `source.shape[dim]`
        used to raise `IndexError: tuple index out of range`. Eager accepts this
        and returns a scalar, so the compiled path must match it.
        """
        # mean is a floating-point reduction; skip it for integer dtypes.
        if dtype == torch.int32 and reduce == "mean":
            pytest.skip("index_reduce mean is not defined for integer dtypes")

        torch.manual_seed(0)

        def fn(x, index, source):
            return torch.ops.aten.index_reduce(x, 0, index, source, reduce, include_self=True)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.tensor(5, dtype=dtype)
        index_cpu = torch.tensor([0])
        source_cpu = torch.tensor(3, dtype=dtype)

        expected = fn(x_cpu, index_cpu, source_cpu)
        result = compiled_fn(x_cpu.to("neuron"), index_cpu.to("neuron"), source_cpu.to("neuron"))
        assert result.shape == expected.shape == ()
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestDiagonalScatterDecompositionE2E:
    """E2E tests for diagonal_scatter decomposition."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.diagonal_scatter.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("offset", [0, 1, -1])
    def test_diagonal_scatter_2d_e2e(self, offset):
        """diagonal_scatter on a 2-D matrix with varying offsets."""
        torch.manual_seed(0)

        def fn(x, src):
            return torch.diagonal_scatter(x, src, offset=offset)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(8, 8)
        diag_len = x_cpu.diagonal(offset=offset).shape[0]
        src_cpu = torch.randn(diag_len)

        expected = fn(x_cpu, src_cpu)
        result = compiled_fn(x_cpu.to("neuron"), src_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_diagonal_scatter_batched_e2e(self):
        """diagonal_scatter on a batched (3-D) tensor over dims (1, 2)."""
        torch.manual_seed(0)

        def fn(x, src):
            return torch.diagonal_scatter(x, src, offset=0, dim1=1, dim2=2)

        compiled_fn = torch.compile(fn, backend="neuron")

        x_cpu = torch.randn(4, 6, 6)
        src_cpu = torch.randn(4, 6)

        expected = fn(x_cpu, src_cpu)
        result = compiled_fn(x_cpu.to("neuron"), src_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSegmentReduceDecompositionE2E:
    """E2E tests for segment_reduce decomposition (lengths-based, axis 0)."""

    def test_registered_in_decomposition_table(self):
        assert torch.ops.aten.segment_reduce.default in decompositions.neuron_decompositions

    # The decomposition handles sum/mean (the reductions the shape registry
    # exercises); max/min/prod return NotImplemented and fall back to PyTorch.
    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    def test_segment_reduce_lengths_e2e(self, reduce):
        """segment_reduce with lengths= along axis 0 via torch.compile."""
        torch.manual_seed(0)

        lengths_cpu = torch.tensor([2, 3, 1, 2])  # sums to 8 = data.shape[0]

        def fn(data, lengths):
            return torch.segment_reduce(data, reduce, lengths=lengths, axis=0)

        compiled_fn = torch.compile(fn, backend="neuron")

        data_cpu = torch.randn(8, 16)

        expected = fn(data_cpu, lengths_cpu)
        result = compiled_fn(data_cpu.to("neuron"), lengths_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSegmentReduceBackwardDecompositionE2E:
    """E2E tests for _segment_reduce_backward decomposition (sum/mean)."""

    def test_registered_in_decomposition_table(self):
        assert (
            torch.ops.aten._segment_reduce_backward.default in decompositions.neuron_decompositions
        )

    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    def test_segment_reduce_backward_e2e(self, reduce):
        """Gradient of segment_reduce flows back correctly through torch.compile."""
        torch.manual_seed(0)

        lengths_cpu = torch.tensor([2, 3, 1, 2])  # sums to 8

        def fn(data, lengths):
            out = torch.segment_reduce(data, reduce, lengths=lengths, axis=0)
            return out.sum()

        compiled_fn = torch.compile(fn, backend="neuron")

        data_cpu = torch.randn(8, 16, requires_grad=True)
        data_neuron = data_cpu.detach().clone().to("neuron").requires_grad_(True)

        fn(data_cpu, lengths_cpu).backward()
        compiled_fn(data_neuron, lengths_cpu.to("neuron")).backward()

        torch.testing.assert_close(data_neuron.grad.cpu(), data_cpu.grad, rtol=1e-3, atol=1e-3)


class TestUpsampleNearest2dBackwardDecomposition:
    """Tests for the custom upsample_nearest2d_backward decomposition."""

    def _reference(self, grad, output_size, input_size, scales_h=None, scales_w=None):
        return torch.ops.aten.upsample_nearest2d_backward.default(
            grad, output_size, input_size, scales_h, scales_w
        )

    @pytest.mark.parametrize(
        "input_size,output_size",
        [
            ([2, 3, 4, 4], [8, 8]),  # integer 2x upsample
            ([1, 2, 5, 3], [10, 9]),  # non-integer, asymmetric
            ([2, 1, 4, 4], [2, 2]),  # downsample (output < input)
            ([1, 1, 3, 3], [7, 5]),  # odd ratios
            ([2, 3, 4, 4], [4, 4]),  # identity size
        ],
    )
    def test_matches_aten(self, input_size, output_size):
        """Decomposition matches aten's native backward for various shapes."""
        grad = torch.randn(input_size[0], input_size[1], *output_size, dtype=torch.float64)
        result = decompositions.upsample_nearest2d_backward_decomposition(
            grad, output_size, input_size
        )
        expected = self._reference(grad, output_size, input_size)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "input_size,output_size,scales_h,scales_w",
        [
            ([2, 3, 4, 4], [8, 8], 2.0, 2.0),
            ([1, 2, 4, 6], [8, 18], 2.0, 3.0),
        ],
    )
    def test_matches_aten_with_scales(self, input_size, output_size, scales_h, scales_w):
        """Explicit scales_h/scales_w match aten's source-index computation."""
        grad = torch.randn(input_size[0], input_size[1], *output_size, dtype=torch.float64)
        result = decompositions.upsample_nearest2d_backward_decomposition(
            grad, output_size, input_size, scales_h, scales_w
        )
        expected = self._reference(grad, output_size, input_size, scales_h, scales_w)
        torch.testing.assert_close(result, expected)

    def test_registered(self):
        """The op is registered in the Neuron decomposition table."""
        assert (
            torch.ops.aten.upsample_nearest2d_backward.default
            in decompositions.neuron_decompositions
        )


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestUpsampleNearestExact2dDecompositionE2E:
    """E2E tests for _upsample_nearest_exact2d decomposition via torch.compile."""

    @pytest.mark.parametrize(
        "input_size,output_size",
        [
            ([2, 3, 4, 4], [8, 8]),
            ([1, 2, 5, 3], [10, 9]),
            ([2, 3, 8, 8], [4, 4]),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_e2e(self, input_size, output_size, dtype):
        torch.manual_seed(42)
        torch._dynamo.reset()
        x_cpu = torch.randn(*input_size, dtype=dtype)

        def fn(x):
            return torch.ops.aten._upsample_nearest_exact2d.default(x, output_size, None, None)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
        result = compiled_fn(x_cpu.to("neuron"))
        expected = fn(x_cpu)
        torch.testing.assert_close(result.cpu(), expected)


class TestUpsampleLinearFamilyDecomposition:
    """Tests for the custom linear-family upsample decompositions.

    PyTorch's builtins are wrong on Neuron, so we replace them with separable
    matmul decompositions; these must match aten on CPU.
    """

    @pytest.mark.parametrize(
        "in_l,out_l",
        [(8, 16), (16, 8), (7, 10), (8, 8)],
    )
    def test_linear1d_matches_aten(self, in_l, out_l):
        x = torch.randn(2, 3, in_l, dtype=torch.float64)
        result = decompositions.upsample_linear1d_decomposition(x, [out_l], False)
        expected = torch.ops.aten.upsample_linear1d.default(x, [out_l], False, None)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "in_hw,out_hw",
        [((8, 8), (16, 16)), ((16, 16), (8, 8)), ((7, 9), (10, 6)), ((8, 8), (8, 8))],
    )
    def test_bilinear2d_matches_aten(self, in_hw, out_hw):
        x = torch.randn(2, 3, *in_hw, dtype=torch.float64)
        result = decompositions.upsample_bilinear2d_decomposition(x, list(out_hw), False)
        expected = torch.ops.aten.upsample_bilinear2d.default(x, list(out_hw), False)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "in_dhw,out_dhw",
        [((4, 4, 4), (8, 8, 8)), ((6, 5, 7), (2, 3, 4))],
    )
    def test_trilinear3d_matches_aten(self, in_dhw, out_dhw):
        x = torch.randn(1, 2, *in_dhw, dtype=torch.float64)
        result = decompositions.upsample_trilinear3d_decomposition(x, list(out_dhw), False)
        expected = torch.ops.aten.upsample_trilinear3d.default(x, list(out_dhw), False)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("in_hw,out_hw", [((8, 8), (16, 16)), ((7, 9), (4, 4))])
    def test_bilinear2d_align_corners_matches_aten(self, in_hw, out_hw):
        """align_corners=True is supported (distinct center formula, no AA)."""
        x = torch.randn(2, 3, *in_hw, dtype=torch.float64)
        result = decompositions.upsample_bilinear2d_decomposition(x, list(out_hw), True)
        expected = torch.ops.aten.upsample_bilinear2d.default(x, list(out_hw), True)
        torch.testing.assert_close(result, expected)

    def test_vec_matches_aten(self):
        """The .vec overloads match aten (both output_size and scale_factors)."""
        x = torch.randn(2, 3, 8, 8, dtype=torch.float64)
        torch.testing.assert_close(
            decompositions.upsample_bilinear2d_vec_decomposition(x, [16, 16], False, None),
            torch.ops.aten.upsample_bilinear2d.vec(x, [16, 16], False, None),
        )
        torch.testing.assert_close(
            decompositions.upsample_bilinear2d_vec_decomposition(x, None, False, [2.0, 2.0]),
            torch.ops.aten.upsample_bilinear2d.vec(x, None, False, [2.0, 2.0]),
        )

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.upsample_linear1d.default,
            torch.ops.aten.upsample_linear1d.vec,
            torch.ops.aten.upsample_bilinear2d.default,
            torch.ops.aten.upsample_bilinear2d.vec,
            torch.ops.aten.upsample_trilinear3d.default,
            torch.ops.aten.upsample_trilinear3d.vec,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


class TestUpsampleBilinear2dAADecomposition:
    """Tests for the anti-aliased bilinear upsample decompositions."""

    @pytest.mark.parametrize(
        "in_hw,out_hw",
        [
            ((8, 8), (4, 4)),  # downsample (AA active)
            ((8, 8), (3, 5)),  # asymmetric downsample
            ((7, 9), (8, 8)),  # mixed up/down
            ((16, 16), (10, 10)),  # downsample non-integer ratio
            ((4, 4), (8, 8)),  # pure upsample (AA collapses to bilinear)
        ],
    )
    def test_forward_matches_aten(self, in_hw, out_hw):
        x = torch.randn(2, 3, *in_hw, dtype=torch.float64)
        result = decompositions.upsample_bilinear2d_aa_decomposition(x, list(out_hw), False)
        expected = torch.ops.aten._upsample_bilinear2d_aa.default(x, list(out_hw), False)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "in_hw,out_hw",
        [((8, 8), (4, 4)), ((7, 9), (3, 5)), ((4, 4), (8, 8))],
    )
    def test_backward_matches_aten(self, in_hw, out_hw):
        grad = torch.randn(2, 3, *out_hw, dtype=torch.float64)
        input_size = [2, 3, *in_hw]
        result = decompositions.upsample_bilinear2d_aa_backward_decomposition(
            grad, list(out_hw), input_size, False
        )
        expected = torch.ops.aten._upsample_bilinear2d_aa_backward.default(
            grad, list(out_hw), input_size, False
        )
        torch.testing.assert_close(result, expected)

    def test_vec_matches_default(self):
        """The .vec overload resolves output_size and matches the default path."""
        x = torch.randn(1, 3, 8, 8, dtype=torch.float64)
        result = decompositions.upsample_bilinear2d_aa_vec_decomposition(x, [4, 4], False, None)
        expected = torch.ops.aten._upsample_bilinear2d_aa.default(x, [4, 4], False)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("out_hw", [(3, 3), (5, 5)])
    def test_align_corners_matches_aten(self, out_hw):
        """align_corners=True reproduces aten's (degenerate) AA output exactly.

        Uses the OpInfo sample shape (6,3,10,20) where this combination occurs.
        """
        x = torch.randn(6, 3, 10, 20, dtype=torch.float64)
        result = decompositions.upsample_bilinear2d_aa_decomposition(x, list(out_hw), True)
        expected = torch.ops.aten._upsample_bilinear2d_aa.default(x, list(out_hw), True)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("out_hw", [(4, 4), (5, 7), (24, 24)])
    def test_uint8_matches_aten(self, out_hw):
        """uint8 blends in a float accumulator and rounds per pass like aten.

        The matrix must be built in the float accumulator, not the input dtype —
        a uint8 tap matrix rounds every weight to 0/1 and destroys the blend.

        The tolerance is off-by-two. aten's uint8 kernel uses int16 fixed-point
        weights; the decomposition uses float weights, so a rare pixel differs by
        two after the two rounding passes. A sweep of many seeds and shapes shows
        two is the true maximum. The seed pins an input that reaches the bound.
        """
        torch.manual_seed(1)
        x = torch.randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8)
        result = decompositions.upsample_bilinear2d_aa_decomposition(x, list(out_hw), False)
        expected = torch.ops.aten._upsample_bilinear2d_aa.default(x, list(out_hw), False)
        assert result.dtype == torch.uint8
        torch.testing.assert_close(result, expected, atol=2, rtol=0)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_narrow_float_accumulates_in_fp32(self, dtype):
        """bf16/fp16 forward+backward accumulate in fp32 and narrow once.

        This is the path aten's CPU antialias kernel lacks entirely (it raises
        ``"compute_index_ranges_weights" not implemented for 'BFloat16'``), so the
        reference is the fp32 decomposition downcast to the narrow dtype.
        """
        x32 = torch.randn(2, 3, 16, 16)
        fwd_ref = decompositions.upsample_bilinear2d_aa_decomposition(x32, [8, 8], False)
        fwd = decompositions.upsample_bilinear2d_aa_decomposition(x32.to(dtype), [8, 8], False)
        assert fwd.dtype == dtype
        torch.testing.assert_close(fwd.float(), fwd_ref, atol=3e-2, rtol=1e-2)

        g32 = torch.randn(2, 3, 8, 8)
        input_size = [2, 3, 16, 16]
        bwd_ref = decompositions.upsample_bilinear2d_aa_backward_decomposition(
            g32, [8, 8], input_size, False
        )
        bwd = decompositions.upsample_bilinear2d_aa_backward_decomposition(
            g32.to(dtype), [8, 8], input_size, False
        )
        assert bwd.dtype == dtype
        torch.testing.assert_close(bwd.float(), bwd_ref, atol=3e-2, rtol=1e-2)

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten._upsample_bilinear2d_aa.default,
            torch.ops.aten._upsample_bilinear2d_aa.vec,
            torch.ops.aten._upsample_bilinear2d_aa_backward.default,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestArgminDecompositionE2E:
    """E2E tests for argmin via torch.compile(backend='neuron').

    argmin has no Neuron lowering (leaves an unlegalized ``torch.constant.bool``)
    and is decomposed to ``argmax(-x)``. Each case is run through the full
    interception -> trace -> torch-mlir lowering -> execute path on device and
    compared against a CPU reference (indices must match exactly).
    """

    def test_registered(self):
        assert torch.ops.aten.argmin.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_argmin_dim_e2e(self, dim, keepdim, dtype):
        torch.manual_seed(0)

        def fn(x):
            return torch.argmin(x, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 5, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_argmin_flatten_e2e(self, dtype):
        """dim=None reduces over the flattened tensor."""
        torch.manual_seed(0)

        def fn(x):
            return torch.argmin(x)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 5, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestStackDecompositionE2E:
    """E2E tests for the internal _stack via torch.compile(backend='neuron').

    aten::_stack ships no meta kernel and reaches the backend as an opaque
    torch.operator that fails to legalize; it is decomposed to plain
    torch.stack (which lowers natively). Run through the full interception ->
    trace -> torch-mlir lowering -> execute path and compared against CPU.
    """

    def test_registered(self):
        assert torch.ops.aten._stack.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_stack_e2e(self, dim, dtype):
        torch.manual_seed(0)

        def fn(a, b, c):
            return torch.ops.aten._stack.default([a, b, c], dim)

        compiled_fn = torch.compile(fn, backend="neuron")
        tensors = [torch.randn(3, 4, dtype=dtype) for _ in range(3)]
        expected = fn(*tensors)
        result = compiled_fn(*(t.to("neuron") for t in tensors))
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestKthvalueDecompositionE2E:
    """E2E tests for kthvalue via torch.compile(backend='neuron').

    kthvalue leaves an unlegalized ``torch.constant.bool``; it is decomposed to
    ``topk(largest=False)``. Returns (values, indices) — values compared with a
    tolerance, indices exactly.
    """

    def test_registered(self):
        assert torch.ops.aten.kthvalue.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("k", [1, 3])
    def test_kthvalue_e2e(self, k, dim, keepdim, dtype):
        torch.manual_seed(0)

        def fn(x):
            return torch.kthvalue(x, k, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(fn, backend="neuron")
        # Distinct values per slice so the k-th value (and its index) is unambiguous.
        x_cpu = torch.randperm(6 * 7).reshape(6, 7).to(dtype)
        exp_vals, exp_idx = fn(x_cpu)
        res_vals, res_idx = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(res_vals.cpu(), exp_vals, rtol=tol, atol=tol)
        torch.testing.assert_close(res_idx.cpu(), exp_idx)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_kthvalue_scalar_e2e(self, dtype):
        """0-d input: only k==1 is valid; result is the scalar at index 0."""

        def fn(x):
            return torch.kthvalue(x, 1)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.tensor(3.5, dtype=dtype)
        exp_vals, exp_idx = fn(x_cpu)
        res_vals, res_idx = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(res_vals.cpu(), exp_vals, rtol=tol, atol=tol)
        torch.testing.assert_close(res_idx.cpu(), exp_idx)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestDiagDecompositionE2E:
    """E2E tests for diag / diagonal via torch.compile(backend='neuron').

    ``aten::diag`` (2-D) and ``aten::diagonal`` are CompositeImplicitAutograd, so
    PyTorch lowers them to ``aten.diagonal_copy.default`` before the Neuron
    decomposition table is consulted — the decomposition is therefore keyed on
    ``diagonal_copy`` (which otherwise leaves an unlegalized ``torch.constant.int``).
    The 1-D ``diag`` (build a matrix) goes through ``diag_embed`` instead.
    """

    def test_registered(self):
        assert torch.ops.aten.diagonal_copy.default in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("offset", [0, 2, -3])
    def test_diag_2d_e2e(self, offset, dtype):
        """2-D diag extracts the (offset) diagonal as a vector."""
        torch.manual_seed(0)

        def fn(x):
            return torch.diag(x, offset)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(7, 9, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("offset", [0, 1, -1])
    def test_diag_1d_e2e(self, offset, dtype):
        """1-D diag builds a matrix with the input on the (offset) diagonal."""
        torch.manual_seed(0)

        def fn(x):
            return torch.diag(x, offset)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(6, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_diagonal_nd_e2e(self, dtype):
        """N-D diagonal over a non-default (dim1, dim2) plane."""
        torch.manual_seed(0)

        def fn(x):
            return torch.diagonal(x, offset=1, dim1=0, dim2=2)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(4, 3, 5, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestLogcumsumexpDecompositionE2E:
    """E2E tests for (_)logcumsumexp via torch.compile(backend='neuron').

    The direct lowering leaves a dangling ``torch.constant.int`` and ``cumsum``
    is banned in the Neuron pipeline, so the op is decomposed to
    ``log(prefix_sum(exp(x)))`` with a triangular-matmul prefix sum. The private
    ``aten::_logcumsumexp`` also ships no meta kernel, so a fake impl is
    registered to let Dynamo trace it.
    """

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.logcumsumexp.default,
            torch.ops.aten._logcumsumexp.default,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("dim", [0, 1, 2])
    def test_logcumsumexp_e2e(self, dim, dtype):
        torch.manual_seed(0)

        def fn(x):
            return torch.logcumsumexp(x, dim)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(5, 5, 5, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_logcumsumexp_scalar_e2e(self, dtype):
        """logcumsumexp over a 0-d tensor is identity (single element)."""

        def fn(x):
            return torch.logcumsumexp(x, 0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.tensor(1.25, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_private_logcumsumexp_e2e(self, dtype):
        """The private aten::_logcumsumexp reaches the decomposition only because
        a fake impl is registered (otherwise Dynamo graph-breaks on it)."""
        torch.manual_seed(0)

        def fn(x):
            return torch.ops.aten._logcumsumexp.default(x, 0)

        compiled_fn = torch.compile(fn, backend="neuron")
        x_cpu = torch.randn(8, 16, dtype=dtype)
        expected = fn(x_cpu)
        result = compiled_fn(x_cpu.to("neuron"))
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestRangeDecompositionE2E:
    """E2E tests for torch.range via torch.compile(backend='neuron').

    aten::range reaches the backend as an opaque torch.operator that fails to
    legalize, while arange lowers natively. range is *inclusive* of end, so it
    is decomposed to an arange-based formula with floor((end-start)/step)+1
    elements. The .out overload routes here via functionalization.
    """

    @pytest.mark.parametrize(
        "op",
        [
            torch.ops.aten.range.default,
            torch.ops.aten.range.step,
        ],
    )
    def test_registered(self, op):
        assert op in decompositions.neuron_decompositions

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "start,end,step",
        [
            (0, 127, 1),  # registry default
            (1, 5, 1),  # inclusive end
            (0, 10, 2),  # non-unit step
            (5, 0, -1),  # negative step
        ],
    )
    def test_range_e2e(self, start, end, step, dtype):
        # Pass the scalar bounds as args to the compiled fn (mirrors the coverage
        # harness); range builds its output on the same device as the trace.
        def fn(s, e, st):
            return torch.range(s, e, st, dtype=dtype)

        compiled_fn = torch.compile(fn, backend="neuron")
        expected = fn(start, end, step)
        result = compiled_fn(start, end, step)
        torch.testing.assert_close(result.cpu(), expected)


class TestNativeDropoutDecompositionRNGRouting:
    """native_dropout decomposition (torch.compile path) RNG routing.

    Device-independent: patches the module-level RNG hook so we can assert the
    stochastic path routes to the on-device RNG kernel (rand) while the
    p=0/p=1/eval paths never touch RNG.
    """

    def test_stochastic_path_uses_rand(self):
        """train + 0<p<1 must call the on-device RNG (rand)."""
        x = torch.ones(4, 8)
        # rand returns uniform [0,1); return >keep_prob so mask is all False.
        fake_rand = MagicMock(return_value=torch.full((4, 8), 0.99))
        with (
            patch.object(decompositions, "_has_nki_rng", True),
            patch.object(decompositions, "rand", fake_rand),
        ):
            y, mask = decompositions.native_dropout_decomposition(x, p=0.5, train=True)
        fake_rand.assert_called_once()
        # Called with (input, list(shape)).
        args = fake_rand.call_args.args
        assert args[0] is x
        assert list(args[1]) == [4, 8]
        assert mask.shape == x.shape and mask.dtype == torch.bool

    def test_no_rng_when_not_training(self):
        """eval mode: mask all True, no RNG call."""
        x = torch.randn(4, 8)
        fake_rand = MagicMock()
        with (
            patch.object(decompositions, "_has_nki_rng", True),
            patch.object(decompositions, "rand", fake_rand),
        ):
            y, mask = decompositions.native_dropout_decomposition(x, p=0.5, train=False)
        fake_rand.assert_not_called()
        assert torch.all(mask)
        torch.testing.assert_close(y, x)

    @pytest.mark.parametrize("p", [0.0, 1.0])
    def test_no_rng_for_degenerate_p(self, p):
        """p=0 (keep all) and p=1 (drop all) short-circuit without RNG."""
        x = torch.randn(4, 8)
        fake_rand = MagicMock()
        with (
            patch.object(decompositions, "_has_nki_rng", True),
            patch.object(decompositions, "rand", fake_rand),
        ):
            y, mask = decompositions.native_dropout_decomposition(x, p=p, train=True)
        fake_rand.assert_not_called()
        if p == 0.0:
            assert torch.all(mask)
            torch.testing.assert_close(y, x)
        else:
            assert not torch.any(mask)
            torch.testing.assert_close(y, torch.zeros_like(x))

    def test_cpu_fallback_when_no_nki_rng(self):
        """Without NKI RNG, uses torch.rand and never calls the on-device rand."""
        x = torch.ones(4, 8)
        fake_rand = MagicMock()
        with (
            patch.object(decompositions, "_has_nki_rng", False),
            patch.object(decompositions, "rand", fake_rand),
        ):
            _, mask = decompositions.native_dropout_decomposition(x, p=0.5, train=True)
        fake_rand.assert_not_called()
        assert mask.shape == x.shape and mask.dtype == torch.bool


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestAllAnyDimsOutDecompositionE2E:
    """E2E tests for the all.dims / any.dims (and their .dims_out) decompositions.

    PyTorch's ``all.dims`` decomp rewrites to ``logical_not(any(logical_not(a)))``,
    emitting ``aten.any.dims`` — which torch-mlir marks illegal. Registering
    ``any.dims`` in the neuron table lets it further decompose to
    ``sum(...).ne(False)`` so both ops lower. The full-reduction ``dim=None``
    case is the one that regressed before the fix, so it's covered here.
    """

    @pytest.mark.parametrize(
        "shape,dim,keepdim",
        [
            ((4, 8), None, False),
            ((4, 8), None, True),
            ((4, 8), [1], False),
            ((4, 8), [0, 1], False),
            ((4, 8), [0], True),
            ((2, 3, 4), [1, 2], False),
            ((2, 3, 4), [-1], True),
            ((16,), [0], False),
        ],
    )
    @pytest.mark.parametrize("reduce_op", [torch.all, torch.any])
    def test_all_any_dims_e2e(self, reduce_op, shape, dim, keepdim):
        """Functional torch.all / torch.any over dim list (routes to *.dims)."""
        torch.manual_seed(0)
        # Mixed zeros/ones so the reduction result is non-trivial.
        x_cpu = (torch.rand(shape) > 0.3).to(torch.bool)

        def fn(x):
            if dim is None:
                return reduce_op(x)
            return reduce_op(x, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize(
        "dim,keepdim",
        [(None, False), (None, True), ([1], False), ([0, 1], False), ([-1], True)],
    )
    @pytest.mark.parametrize("reduce_op", [torch.all, torch.any])
    def test_all_any_dims_out_e2e(self, reduce_op, dim, keepdim):
        """Explicit ``out=`` variant, which functionalizes to *.dims_out -> *.dims."""
        torch.manual_seed(0)
        x_cpu = (torch.rand(4, 8) > 0.3).to(torch.bool)

        # Compute the reference on CPU (bool result).
        expected = reduce_op(x_cpu) if dim is None else reduce_op(x_cpu, dim=dim, keepdim=keepdim)

        def neuron_fn(x):
            out = torch.empty(expected.shape, dtype=torch.bool, device=x.device)
            if dim is None:
                return reduce_op(x, out=out)
            return reduce_op(x, dim=dim, keepdim=keepdim, out=out)

        compiled_fn = torch.compile(neuron_fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int32, torch.float32])
    @pytest.mark.parametrize("reduce_op", [torch.all, torch.any])
    def test_all_any_dims_dtypes_e2e(self, reduce_op, dtype):
        """Non-bool inputs: all/any return bool except uint8 (returns uint8)."""
        torch.manual_seed(0)
        raw = (torch.rand(3, 5) > 0.4).to(dtype)

        def fn(x):
            return reduce_op(x, dim=None)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(raw.to("neuron"))
        expected = fn(raw)
        assert result.dtype == expected.dtype
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestSortStableDecompositionE2E:
    """E2E tests for the sort.stable decomposition.

    ``sort.stable`` has no Neuron lowering; it is routed to ``sort.default``.
    ``argsort.stable`` / ``argsort.stable_out`` and ``sort.values_stable`` all
    reduce to ``sort.stable`` during tracing, so this one decomposition covers
    them all. Inputs use distinct values (no ties) so the best-effort stability
    doesn't affect the compared indices.
    """

    @pytest.mark.parametrize(
        "shape,dim,descending",
        [
            ((16,), -1, False),
            ((16,), 0, True),
            ((4, 8), -1, False),
            ((4, 8), 0, False),
            ((2, 3, 5), 2, True),
        ],
    )
    def test_argsort_stable_e2e(self, shape, dim, descending):
        """torch.argsort(..., stable=True) -> argsort.stable -> sort.stable."""
        x_cpu = torch.randperm(int(torch.tensor(shape).prod())).reshape(shape).to(torch.float32)

        def fn(x):
            return torch.argsort(x, dim=dim, descending=descending, stable=True)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(x_cpu))

    @pytest.mark.parametrize("dim,descending", [(-1, False), (0, True), (1, False)])
    def test_argsort_stable_out_e2e(self, dim, descending):
        """Explicit out= variant: argsort.stable_out -> sort.stable."""
        aten = torch.ops.aten
        x_cpu = torch.randperm(24).reshape(4, 6).to(torch.float32)
        expected = torch.argsort(x_cpu, dim=dim, descending=descending, stable=True)

        def fn(x):
            out = torch.empty(expected.shape, dtype=torch.long, device=x.device)
            return aten.argsort.stable_out(x, stable=True, dim=dim, descending=descending, out=out)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dim,descending", [(-1, False), (0, True)])
    def test_sort_stable_e2e(self, dim, descending):
        """torch.sort(..., stable=True) returns (values, indices)."""
        x_cpu = torch.randperm(24).reshape(4, 6).to(torch.float32)

        def fn(x):
            return torch.sort(x, dim=dim, descending=descending, stable=True)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        vals_n, idx_n = compiled_fn(x_cpu.to("neuron"))
        vals_c, idx_c = fn(x_cpu)
        torch.testing.assert_close(vals_n.cpu(), vals_c)
        torch.testing.assert_close(idx_n.cpu(), idx_c)

    def test_sort_values_stable_out_e2e(self):
        """Explicit out= sort: sort.values_stable -> sort.stable."""
        aten = torch.ops.aten
        x_cpu = torch.randperm(24).reshape(4, 6).to(torch.float32)
        vals_c, idx_c = torch.sort(x_cpu, dim=-1, stable=True)

        def fn(x):
            values = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            indices = torch.empty(x.shape, dtype=torch.long, device=x.device)
            return aten.sort.values_stable(
                x, stable=True, dim=-1, descending=False, values=values, indices=indices
            )

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        vals_n, idx_n = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(vals_n.cpu(), vals_c)
        torch.testing.assert_close(idx_n.cpu(), idx_c)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestModeDecompositionE2E:
    """E2E tests for the mode decomposition.

    ``aten.mode`` has no PyTorch reference decomposition and no torch-mlir
    lowering; it is decomposed here into a pairwise-equality frequency count.
    ``mode.values`` (out variant) functionalizes to ``mode.default``, so the
    single decomposition covers it.

    The returned *value* is unique, but the *index* is only reproducible when
    the winning value's occurrences are contiguous — otherwise which
    occurrence's index CPU returns depends on its internal unstable-sort
    tie-order. Tests that compare indices use contiguous-majority inputs; the
    rest compare values only.
    """

    @pytest.mark.parametrize(
        "shape,dim,keepdim",
        [
            ((7,), -1, False),
            ((7,), 0, True),
            ((4, 8), -1, False),
            ((4, 8), 0, False),
            ((3, 5), 1, True),
            ((2, 3, 4), 2, False),
            ((2, 3, 4), 1, True),
        ],
    )
    def test_mode_values_only_e2e(self, shape, dim, keepdim):
        """Compare only the mode values (indices are tie-order dependent)."""
        torch.manual_seed(0)
        # Small integer range -> frequent repeats so the mode is meaningful.
        x_cpu = torch.randint(0, 3, shape)

        def fn(x):
            return torch.mode(x, dim=dim, keepdim=keepdim)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        vals_n, _ = compiled_fn(x_cpu.to("neuron"))
        vals_c, _ = fn(x_cpu)
        torch.testing.assert_close(vals_n.cpu(), vals_c)

    @pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
    def test_mode_value_and_index_unambiguous_e2e(self, dtype):
        """When the mode value occurs contiguously, both value and index match.

        Each row has a clear majority value in contiguous positions, so CPU's
        sort keeps them ordered and returns the last occurrence — matching the
        decomposition's last-occurrence rule.
        """
        # Row 0: value 5 at positions 0,1,2 (majority); row 1: value 2 at 2,3,4.
        x_cpu = torch.tensor(
            [
                [5, 5, 5, 1, 9],
                [7, 0, 2, 2, 2],
            ],
            dtype=dtype,
        )
        expected = torch.mode(x_cpu, dim=-1)

        def fn(x):
            return torch.mode(x, dim=-1)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        vals_n, idx_n = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(vals_n.cpu(), expected.values)
        torch.testing.assert_close(idx_n.cpu(), expected.indices)

    def test_mode_values_out_variant_e2e(self):
        """mode.values (explicit out=) functionalizes to mode.default."""
        aten = torch.ops.aten
        torch.manual_seed(0)
        x_cpu = torch.randint(0, 3, (4, 8))
        vals_c, _ = torch.mode(x_cpu, dim=-1)

        def fn(x):
            values = torch.empty(x.shape[:-1], dtype=x.dtype, device=x.device)
            indices = torch.empty(x.shape[:-1], dtype=torch.long, device=x.device)
            return aten.mode.values(x, dim=-1, keepdim=False, values=values, indices=indices)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        vals_n, _ = compiled_fn(x_cpu.to("neuron"))
        torch.testing.assert_close(vals_n.cpu(), vals_c)


class TestMaskedScatterDecomposition:
    """CPU unit tests for the masked_scatter decomposition.

    These call ``decompositions.masked_scatter_decomposition`` directly and
    compare against ``torch.masked_scatter`` on CPU, so they need no Neuron
    hardware. The decomposition previously lived in torch-mlir's C++
    ``DecomposeAtenMaskedScatterOp`` and keyed every intermediate off ``self``'s
    shape; that broke the broadcast cases (``self`` smaller than the result),
    which are the ones exercised most heavily here.
    """

    def test_registered(self):
        assert torch.ops.aten.masked_scatter.default in decompositions.neuron_decompositions
        assert callable(decompositions.neuron_decompositions[torch.ops.aten.masked_scatter.default])

    @pytest.mark.parametrize(
        "self_shape,mask_shape",
        [
            ((4,), (4,)),
            ((4, 4), (4, 4)),
            ((4,), (4, 4)),  # self smaller -> broadcast (the motivating bug)
            ((1, 4), (3, 4)),
            ((3, 1), (3, 4)),
            ((2, 3, 4), (2, 3, 4)),
            ((1,), (2, 3, 4)),  # scalar-ish self broadcast to 3D
        ],
    )
    def test_matches_cpu_reference(self, self_shape, mask_shape):
        torch.manual_seed(0)
        self = torch.randn(self_shape)
        mask = torch.rand(mask_shape) > 0.4
        # source only needs at least as many elements as True positions.
        source = torch.randn(int(mask.sum()) + 5)

        expected = torch.masked_scatter(self, mask, source)
        got = decompositions.masked_scatter_decomposition(self, mask, source)

        assert got.shape == expected.shape
        torch.testing.assert_close(got, expected)

    def test_non_bool_mask(self):
        """masked_scatter accepts an integer/byte mask; decomp casts to bool."""
        torch.manual_seed(0)
        self = torch.randn(4)
        mask = (torch.rand(4, 4) > 0.4).to(torch.uint8)
        source = torch.randn(int(mask.sum()) + 3)

        expected = torch.masked_scatter(self, mask.to(torch.bool), source)
        got = decompositions.masked_scatter_decomposition(self, mask, source)
        torch.testing.assert_close(got, expected)

    def test_backward_empty_grad(self):
        grad = torch.zeros(0, 4)
        for mask in (torch.zeros(0, 4, dtype=torch.bool), torch.zeros(0, 1, dtype=torch.bool)):
            got = decompositions.masked_scatter_backward_decomposition(grad, mask, [5])
            torch.testing.assert_close(got, torch.zeros(5))

    @pytest.mark.parametrize("expand", [False, True], ids=["unsqueeze", "expand"])
    @pytest.mark.parametrize("onehot_max", [1 << 24, 0])  # 0 forces the index_add path
    @pytest.mark.parametrize("shape", [(4, 8), (2, 5, 6), (1, 7, 3)])
    def test_row_mask_matches_cpu_reference(self, shape, onehot_max, expand, monkeypatch):
        monkeypatch.setattr(decompositions, "_ROW_ONEHOT_MAX_NUMEL", onehot_max)
        torch.manual_seed(0)
        mask = torch.rand(*shape[:-1], 1) > 0.5
        if expand:
            mask = mask.expand(shape)
        self = torch.randn(shape)
        source = torch.randn(int(mask.sum()) * shape[-1] + 5)
        grad = torch.randn(shape)
        sizes = list(source.shape)

        torch.testing.assert_close(
            decompositions.masked_scatter_decomposition(self, mask, source),
            torch.masked_scatter(self, mask, source),
        )
        torch.testing.assert_close(
            decompositions.masked_scatter_backward_decomposition(grad, mask, sizes),
            torch.ops.aten.masked_scatter_backward(grad, mask.expand(shape), sizes),
        )


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestMaskedScatterDecompositionE2E:
    """E2E tests for the masked_scatter decomposition through the neuron backend.

    The broadcast case (``self=[N]``, ``mask=[N, N]``) is what regressed with the
    original torch-mlir C++ decomposition (a ``chlo.broadcast_add`` type-inference
    failure); it is the primary case covered here.
    """

    @pytest.mark.parametrize(
        "self_shape,mask_shape",
        [
            ((4,), (4,)),
            ((4, 4), (4, 4)),
            ((4,), (4, 4)),  # broadcast: self smaller than result
            ((3, 1), (3, 4)),
            ((2, 3, 4), (2, 3, 4)),
        ],
    )
    def test_masked_scatter_e2e(self, self_shape, mask_shape):
        torch.manual_seed(0)
        self_cpu = torch.randn(self_shape)
        mask_cpu = torch.rand(mask_shape) > 0.4
        source_cpu = torch.randn(int(torch.tensor(mask_shape).prod()))

        def fn(s, m, src):
            return torch.masked_scatter(s, m, src)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(self_cpu.to("neuron"), mask_cpu.to("neuron"), source_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), fn(self_cpu, mask_cpu, source_cpu))

    def test_masked_scatter_out_variant_e2e(self):
        """The .out variant functionalizes to masked_scatter.default."""
        aten = torch.ops.aten
        torch.manual_seed(0)
        self_cpu = torch.randn(4, 4)
        mask_cpu = torch.rand(4, 4) > 0.4
        source_cpu = torch.randn(16)
        expected = torch.masked_scatter(self_cpu, mask_cpu, source_cpu)

        def fn(s, m, src):
            out = torch.empty_like(s)
            return aten.masked_scatter.out(s, m, src, out=out)

        compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        result = compiled_fn(self_cpu.to("neuron"), mask_cpu.to("neuron"), source_cpu.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected)


class TestSdpaDecompositionMatchesEager:
    """The torch.compile SDPA decomposition must be a thin adapter over the eager op.

    The compile path used to carry its own copy of the attention math, which had drifted:
    it ran the softmax/LSE chain in the input dtype, so bf16 training under torch.compile
    accumulated the softmax in bf16 and applied `scale` after rounding it to bf16, while
    eager has always accumulated that chain in fp32 (NCC-9271). The copy is gone, so the
    only thing left to test is that the adapter reproduces eager exactly.
    """

    @staticmethod
    def _qkv(dtype, seq_q=51, seq_k=51):
        torch.manual_seed(0)
        # (B, H, L, E); 51x48 is the reported NCC-9271 shape
        return (
            torch.randn(2, 4, seq_q, 48, dtype=dtype),
            torch.randn(2, 4, seq_k, 48, dtype=dtype),
            torch.randn(2, 4, seq_k, 48, dtype=dtype),
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("seq_q,seq_k", [(51, 51), (13, 51)])
    @pytest.mark.parametrize("mask_kind", ["none", "float", "bool"])
    @pytest.mark.parametrize("is_causal", [False, True])
    def test_matches_eager(self, dtype, seq_q, seq_k, mask_kind, is_causal):
        """Bit-identical to compute_attention, which is what "no second copy" means."""
        from torch_neuronx.python_ops.torch_mlir.ops.scaled_dot_product_attention import (
            compute_attention,
        )

        query, key, value = self._qkv(dtype, seq_q, seq_k)
        scale = 1.0 / math.sqrt(query.shape[-1])

        if mask_kind == "none":
            attn_mask = None
        elif mask_kind == "float":
            attn_mask = torch.randn(2, 4, seq_q, seq_k, dtype=dtype)
        else:
            attn_mask = torch.rand(2, 4, seq_q, seq_k) > 0.3

        out, lse, dropout_mask = decompositions.scaled_dot_product_attention_decomposition(
            query, key, value, attn_mask=attn_mask, is_causal=is_causal, scale=scale
        )

        # Same normalization the adapter performs, spelled out: eager takes one additive
        # bias, treats an empty tensor as absent, and applies is_causal *or* the bias.
        if attn_mask is None:
            attn_bias = query.new_zeros((0,))
        elif attn_mask.dtype == torch.bool:
            attn_bias = torch.where(attn_mask, 0.0, float("-inf")).to(dtype)
        else:
            attn_bias = attn_mask
        eager_causal = is_causal
        if is_causal and attn_bias.numel() > 0:
            keep = torch.ones(seq_q, seq_k, dtype=torch.bool).tril(diagonal=0)
            attn_bias = attn_bias.masked_fill(keep.logical_not(), float("-inf"))
            eager_causal = False

        eager_out, eager_lse = compute_attention(
            query,
            key,
            value,
            attn_bias,
            query.new_zeros((0,)),
            scale,
            eager_causal,
            0.0,
        )

        assert dropout_mask is None
        torch.testing.assert_close(out, eager_out, rtol=0, atol=0)
        torch.testing.assert_close(lse, eager_lse, rtol=0, atol=0)

    def test_softmax_chain_is_not_bf16(self):
        """Guards the NCC-9271 regression directly, without reaching into eager."""
        query, key, value = self._qkv(torch.bfloat16)
        scale = 1.0 / math.sqrt(query.shape[-1])

        _, lse, _ = decompositions.scaled_dot_product_attention_decomposition(
            query, key, value, scale=scale
        )
        golden = torch.logsumexp(
            torch.matmul(query.double(), key.double().transpose(-2, -1)) * scale, dim=-1
        )
        rel_err = (lse.double() - golden).norm().item() / golden.norm().item()
        # the old bf16 chain measured ~2.5e-3 here
        assert rel_err < 5e-4, f"LSE relative error {rel_err:.3e} suggests a bf16 softmax chain"

    def test_explicit_mask_is_not_dropped_when_causal(self):
        """aten allows attn_mask together with is_causal; both must apply."""
        query, key, value = self._qkv(torch.float32)
        attn_mask = torch.randn(2, 4, 51, 51)

        out, _, _ = decompositions.scaled_dot_product_attention_decomposition(
            query, key, value, attn_mask=attn_mask, is_causal=True
        )
        # Compute reference by combining both masks manually. PT 2.14
        # (pytorch/pytorch#187966) rejects passing attn_mask together with
        # is_causal=True to F.scaled_dot_product_attention. The validation
        # was moved from the math backend to the common entry point, so it
        # now raises before dispatch on all backends. We merge the causal
        # mask into attn_mask ourselves and pass only attn_mask.
        L, S = query.shape[-2], key.shape[-2]
        causal_mask = torch.ones(L, S, dtype=torch.bool).tril()
        combined_mask = attn_mask.double().masked_fill(~causal_mask, float("-inf"))
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.double(),
            key.double(),
            value.double(),
            attn_mask=combined_mask,
        )
        torch.testing.assert_close(out.double(), reference, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "is_causal,dropout_p",
        [(False, 0.0), (True, 0.0), (False, 0.25)],
    )
    def test_shared_backward_matches_autograd(self, is_causal, dropout_p):
        """The shared backward formula must match its forward formula."""
        query, key, value = [
            tensor.requires_grad_(True) for tensor in self._qkv(torch.float32, 7, 7)
        ]
        attn_bias = torch.randn(2, 4, 7, 7, requires_grad=True)
        dropout_mask = torch.rand(2, 4, 7, 7) >= dropout_p
        scale = 1.0 / math.sqrt(query.shape[-1])
        grad_out = torch.randn_like(query)

        output, lse = _sdpa_math.compute_attention(
            query,
            key,
            value,
            attn_bias,
            dropout_mask,
            scale,
            is_causal,
            dropout_p,
        )
        output.backward(grad_out)

        actual = _sdpa_math.compute_attention_backward(
            grad_out,
            query.detach(),
            key.detach(),
            value.detach(),
            attn_bias.detach(),
            dropout_mask,
            output.detach(),
            lse.detach(),
            scale,
            is_causal,
            dropout_p,
        )
        expected = (query.grad, key.grad, value.grad, attn_bias.grad)
        for actual_grad, expected_grad in zip(actual, expected, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)

    def test_shared_backward_handles_fully_masked_rows(self):
        """The shared backward formula must keep all gradients finite."""
        query, key, value = self._qkv(torch.float32, 7, 7)
        attn_bias = torch.zeros(2, 4, 7, 7)
        attn_bias[:, :, :2, :] = float("-inf")
        dropout_mask = torch.empty(0)
        scale = 1.0 / math.sqrt(query.shape[-1])
        grad_out = torch.randn_like(query)

        output, lse = _sdpa_math.compute_attention(
            query,
            key,
            value,
            attn_bias,
            dropout_mask,
            scale,
            False,
            0.0,
        )
        gradients = _sdpa_math.compute_attention_backward(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            dropout_mask,
            output,
            lse,
            scale,
            False,
            0.0,
        )

        for gradient in gradients:
            assert gradient is not None
            assert torch.isfinite(gradient).all()
        assert torch.equal(gradients[0][:, :, :2, :], torch.zeros_like(query[:, :, :2, :]))

    def test_no_dropout_ignores_philox_placeholder(self):
        """Math2 backward must ignore a Philox placeholder without dropout."""
        query, key, value = self._qkv(torch.float32, 7, 7)
        scale = 1.0 / math.sqrt(query.shape[-1])
        attn_bias = torch.zeros(1)
        dropout_mask = torch.empty(0)
        grad_out = torch.randn_like(query)
        output, lse = _sdpa_math.compute_attention(
            query,
            key,
            value,
            attn_bias,
            dropout_mask,
            scale,
            False,
            0.0,
        )

        actual = decompositions.compute_attention_backward_decomposition(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            output,
            lse,
            scale,
            False,
            0.0,
            torch.zeros((), dtype=torch.int32),
        )
        expected = _sdpa_math.compute_attention_backward(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            dropout_mask,
            output,
            lse,
            scale,
            False,
            0.0,
        )

        for actual_grad, expected_grad in zip(actual[:3], expected[:3], strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_dropout_placeholder_does_not_zero_gradients(self):
        """Math2 backward must treat a 1-element dropout mask as absent.

        A lowering path sends a zero placeholder of shape (1,) and a non-zero dropout_p.
        The mask must not multiply the gradients, because that makes every gradient zero.
        """
        query, key, value = self._qkv(torch.float32, 7, 7)
        scale = 1.0 / math.sqrt(query.shape[-1])
        attn_bias = torch.zeros(1)
        grad_out = torch.randn_like(query)

        output, lse = _sdpa_math.compute_attention(
            query,
            key,
            value,
            attn_bias,
            torch.empty(0),
            scale,
            False,
            0.0,
        )

        actual = _sdpa_math.compute_attention_backward(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            torch.zeros((1,), dtype=query.dtype),
            output,
            lse,
            scale,
            False,
            0.5,
        )
        expected = _sdpa_math.compute_attention_backward(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            torch.empty(0),
            output,
            lse,
            scale,
            False,
            0.0,
        )

        for gradient in actual[:3]:
            assert gradient.abs().sum() > 0.0
        for actual_grad, expected_grad in zip(actual[:3], expected[:3], strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


_EMBEDDING_BAG_CONFIGS = [
    pytest.param(0, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="sum"),
    pytest.param(
        0, True, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="sum-psw"
    ),
    pytest.param(1, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="mean"),
    pytest.param(2, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="max"),
    pytest.param(0, False, True, 20, 4, [0, 1, 2, 3], [0, 2, 4], -1, id="sum-include_last_offset"),
    pytest.param(0, True, False, 30, 4, [1, 2, 3, 1, 4, 5], [0, 3], 1, id="sum-psw-padding_idx"),
    pytest.param(2, False, False, 30, 4, [1, 2, 3, 1, 4, 5], [0, 3], 1, id="max-padding_idx"),
    pytest.param(2, False, False, 20, 4, [1, 2, 3], [0, 0, 3], -1, id="max-empty-bag"),
    pytest.param(2, False, False, 20, 4, [1, 1, 3], [0, 2], 1, id="max-all-padded-bag"),
]

_EMBEDDING_BAG_FALLTHROUGH = [
    pytest.param(0, True, id="sparse"),
]


class TestEmbeddingBagDecomposition:
    def test_routing(self):
        from torch._C import DispatchKey

        ops = (
            torch.ops.aten._embedding_bag.default,
            torch.ops.aten._embedding_bag.out,
            torch.ops.aten._embedding_bag_forward_only.default,
            torch.ops.aten._embedding_bag_backward.default,
            torch.ops.aten._embedding_bag_per_sample_weights_backward.default,
        )
        for op in ops:
            assert op in decompositions.neuron_decompositions
            assert DispatchKey.Autograd not in op.py_kernels
            assert DispatchKey.CompositeImplicitAutograd not in op.py_kernels

    @pytest.mark.parametrize(
        "mode,use_psw,include_last_offset,num_weights,embed_dim,indices,offsets,padding_idx",
        _EMBEDDING_BAG_CONFIGS,
    )
    def test_matches_aten_cpu(
        self,
        mode,
        use_psw,
        include_last_offset,
        num_weights,
        embed_dim,
        indices,
        offsets,
        padding_idx,
    ):
        g = torch.Generator().manual_seed(mode + int(use_psw) + int(include_last_offset))
        w = torch.randn(num_weights, embed_dim, generator=g)
        idx = torch.tensor(indices, dtype=torch.long)
        off = torch.tensor(offsets, dtype=torch.long)
        psw = torch.rand(idx.numel(), generator=g) if use_psw else None

        exp_out, exp_o2b, exp_bs, exp_mi = torch.ops.aten._embedding_bag(
            w, idx, off, False, mode, False, psw, include_last_offset, padding_idx
        )
        got_out, got_o2b, got_bs, got_mi = decompositions._embedding_bag_impl(
            w, idx, off, False, mode, False, psw, include_last_offset, padding_idx
        )
        torch.testing.assert_close(got_out, exp_out, rtol=1e-4, atol=1e-4)

        grad = torch.randn(exp_out.shape, generator=g)
        expected_weight_grad = torch.ops.aten._embedding_bag_backward(
            grad, idx, off, exp_o2b, exp_bs, exp_mi,
            num_weights, False, mode, False, psw, padding_idx,
        )  # fmt: skip
        got_weight_grad = decompositions._embedding_bag_backward_decomp(
            grad, idx, off, got_o2b, got_bs, got_mi,
            num_weights, False, mode, False, psw, padding_idx,
        )  # fmt: skip
        assert got_weight_grad.shape == w.shape
        torch.testing.assert_close(got_weight_grad, expected_weight_grad, rtol=1e-4, atol=1e-4)

        if use_psw and mode == 0:
            expected_psw = torch.ops.aten._embedding_bag_per_sample_weights_backward(
                grad, w, idx, off, exp_o2b, mode, padding_idx
            )
            got_psw = decompositions._embedding_bag_per_sample_weights_backward_decomp(
                grad, w, idx, off, got_o2b, mode, padding_idx
            )
            torch.testing.assert_close(got_psw, expected_psw, rtol=1e-4, atol=1e-4)
            if padding_idx >= 0:
                assert torch.all(got_psw[idx == padding_idx] == 0)

    @pytest.mark.parametrize("mode,sparse", _EMBEDDING_BAG_FALLTHROUGH)
    def test_unsupported_falls_through(self, mode, sparse):
        idx = torch.tensor([0, 1], dtype=torch.long)
        off = torch.tensor([0], dtype=torch.long)
        empty = torch.empty(0, dtype=torch.long)
        grad = torch.randn(2, 4)
        assert (
            decompositions._embedding_bag_backward_decomp(
                grad, idx, off, empty, empty, empty, 5, False, mode, sparse, None, -1
            )
            is NotImplemented
        )

    @pytest.mark.parametrize("mode", [1, 2])
    def test_psw_backward_non_sum_falls_through(self, mode):
        grad = torch.randn(2, 4)
        w = torch.randn(5, 4)
        idx = torch.tensor([0, 1], dtype=torch.long)
        off = torch.tensor([0], dtype=torch.long)
        empty = torch.empty(0, dtype=torch.long)
        assert (
            decompositions._embedding_bag_per_sample_weights_backward_decomp(
                grad, w, idx, off, empty, mode, -1
            )
            is NotImplemented
        )


class TestBoolMaxMinDimDecomposition:
    """Bool max.dim and min.dim reduce in int32; other dtypes keep their lowering."""

    _DECOMPS = (
        (torch.ops.aten.max.dim, decompositions.bool_max_dim_decomposition),
        (torch.ops.aten.min.dim, decompositions.bool_min_dim_decomposition),
    )

    @pytest.mark.parametrize("op, decomp", _DECOMPS)
    def test_routing(self, op, decomp):
        assert decompositions.neuron_decompositions[op] is decomp
        assert torch._C.DispatchKey.Autograd not in op.py_kernels
        assert torch._C.DispatchKey.CompositeImplicitAutograd not in op.py_kernels

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.uint8])
    @pytest.mark.parametrize("op, decomp", _DECOMPS)
    def test_non_bool_keeps_the_aten_op(self, op, decomp, dtype):
        assert decomp(torch.empty(4, 3, dtype=dtype, device="meta"), 1) is NotImplemented

    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("op, decomp", _DECOMPS)
    def test_bool_matches_aten(self, op, decomp, keepdim):
        x = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
        values, indices = decomp(x, 1, keepdim)
        expected_values, expected_indices = op(x, 1, keepdim)
        assert values.dtype == torch.bool
        assert torch.equal(values, expected_values)
        assert torch.equal(indices, expected_indices)

    @pytest.mark.parametrize("op, decomp", _DECOMPS)
    def test_bool_empty_dim_raises(self, op, decomp):
        x = torch.zeros(0, 3, dtype=torch.bool)
        with pytest.raises(IndexError, match="Expected reduction dim 0 to have non-zero size"):
            op(x, 0)
        with pytest.raises(IndexError, match="Expected reduction dim 0 to have non-zero size"):
            decomp(x, -2)


class TestLowPrecisionReductionScope:
    """The fp32-accumulating reductions replace an op only for a bf16/fp16 result, and then match
    PyTorch's result dtype and shape. Complex variance returns a real dtype, so a complex32 input
    must keep the existing lowering."""

    _DTYPES = (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex32,
        torch.complex64,
        torch.int32,
        torch.int64,
        torch.bool,
    )

    @staticmethod
    def _signature(result):
        results = result if isinstance(result, tuple) else (result,)
        return [(t.dtype, tuple(t.shape)) for t in results]

    @pytest.mark.parametrize("dim", [None, 1])
    @pytest.mark.parametrize("dtype", [None, torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("in_dtype", _DTYPES)
    @pytest.mark.parametrize(
        "decomp, op",
        [
            (decompositions.sum_decomposition, torch.sum),
            (decompositions.mean_decomposition, torch.mean),
        ],
    )
    def test_sum_mean_scope(self, decomp, op, in_dtype, dtype, dim):
        x = torch.empty(4, 8, dtype=in_dtype, device="meta")
        result = decomp(x, dim, dtype=dtype)
        if (dtype or in_dtype) not in (torch.bfloat16, torch.float16):
            assert result is NotImplemented
            return
        expected = op(x, dtype=dtype) if dim is None else op(x, dim, dtype=dtype)
        assert self._signature(result) == self._signature(expected)

    @pytest.mark.parametrize("dim", [None, 1])
    @pytest.mark.parametrize("in_dtype", _DTYPES)
    @pytest.mark.parametrize(
        "decomp, op",
        [
            (decompositions.var_correction_decomposition, torch.var),
            (decompositions.var_mean_correction_decomposition, torch.var_mean),
            (decompositions.std_correction_decomposition, torch.std),
        ],
    )
    def test_variance_scope(self, decomp, op, in_dtype, dim):
        x = torch.empty(4, 8, dtype=in_dtype, device="meta")
        result = decomp(x, dim, correction=1)
        if in_dtype not in (torch.bfloat16, torch.float16):
            assert result is NotImplemented
            return
        assert self._signature(result) == self._signature(op(x, dim, correction=1))


def _deterministic_scatter_add_op():
    """Return the TorchTitan op. Register a copy of it when TorchTitan is absent."""
    op = getattr(torch.ops.torchtitan, "deterministic_scatter_add", None)
    if op is not None:
        return op

    @torch.library.custom_op("torchtitan::deterministic_scatter_add", mutates_args=())
    def deterministic_scatter_add(
        out: torch.Tensor, index: torch.Tensor, src: torch.Tensor
    ) -> torch.Tensor:
        return out.scatter_add(dim=0, index=index, src=src)

    @deterministic_scatter_add.register_fake
    def _(out, index, src):
        return torch.empty_like(out)

    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        return grad_output, None, torch.gather(grad_output, dim=0, index=index)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])

    deterministic_scatter_add.register_autograd(backward, setup_context=setup_context)
    return torch.ops.torchtitan.deterministic_scatter_add


class TestDeterministicScatterAddDecomposition:
    """The compile table entry for ``torchtitan::deterministic_scatter_add``, on the CPU."""

    @staticmethod
    def _compile(fn):
        from functorch.compile import make_boxed_func
        from torch._dynamo.backends.common import aot_autograd

        graphs = []

        def keep(gm, _):
            graphs.append(gm)
            return make_boxed_func(gm.forward)

        table = decompositions.get_compile_decomposition_table()
        torch._dynamo.reset()
        return (
            torch.compile(
                fn,
                backend=aot_autograd(fw_compiler=keep, bw_compiler=keep, decompositions=table),
                fullgraph=True,
            ),
            graphs,
        )

    @staticmethod
    def _targets(graphs):
        return {str(n.target) for g in graphs for n in g.graph.nodes if n.op == "call_function"}

    @staticmethod
    def _fwd_bwd(fn, out, index, src, grad):
        out = out.detach().clone().requires_grad_()
        src = src.detach().clone().requires_grad_()
        y = fn(out, index, src)
        y.backward(grad)
        return y.detach(), out.grad, src.grad

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "make_index,expected",
        [
            pytest.param(
                lambda rows, d: rows.reshape(-1, 1).expand(-1, d), "index_put", id="row-broadcast"
            ),
            pytest.param(
                lambda rows, d: rows.reshape(-1, 1).expand(-1, d).contiguous(),
                "scatter_add",
                id="materialized",
            ),
            pytest.param(
                lambda rows, d: torch.stack([rows, rows.flip(0)], dim=1).repeat(1, d // 2),
                "scatter_add",
                id="per-column",
            ),
        ],
    )
    def test_matches_eager(self, dtype, make_index, expected):
        from torch._dynamo.utils import counters

        op = _deterministic_scatter_add_op()
        g = torch.Generator().manual_seed(0)
        t, n, d = 8, 32, 16
        rows = torch.randint(0, t, (n,), generator=g)
        # Integer values keep duplicate-row sums exact in any order.
        src = torch.randint(-8, 9, (n, d), generator=g).to(dtype)
        out = torch.randint(-8, 9, (t, d), generator=g).to(dtype)
        grad = torch.randint(-8, 9, (t, d), generator=g).to(dtype)

        def fn(o, i, s):
            return op(o, make_index(i, d), s)

        compiled, graphs = self._compile(fn)
        counters["neuron"].clear()
        got = self._fwd_bwd(compiled, out, rows, src, grad)
        ref = self._fwd_bwd(fn, out, rows, src, grad)
        for a, b in zip(got, ref, strict=True):
            assert torch.equal(a, b)
        assert counters["neuron"][f"deterministic_scatter_add_{expected}"] == 1
        assert not any("deterministic_scatter_add" in t for t in self._targets(graphs))

    def test_negative_row_rejected(self):
        op = _deterministic_scatter_add_op()
        rows = torch.tensor([0, -1, 2, 3])
        src, out = torch.ones(4, 6), torch.zeros(5, 6)

        def fn(o, i, s):
            return op(o, i.reshape(-1, 1).expand(-1, 6), s)

        compiled, _ = self._compile(fn)
        with pytest.raises((RuntimeError, IndexError)):
            fn(out, rows, src)
        with pytest.raises((RuntimeError, IndexError)):
            compiled(out, rows, src)

    def test_registered_after_table(self):
        op = _deterministic_scatter_add_op()
        assert op.default in decompositions.library_op_decompositions()
        assert op.default in decompositions.get_compile_decomposition_table()

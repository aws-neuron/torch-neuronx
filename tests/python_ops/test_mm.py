import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, assert_raises, track_neuron_ops


class TestMm:
    """Test cases for matrix multiplication (mm) operation"""

    def test_mm_basic(self):
        """Test basic matrix multiplication"""
        # Create test matrices
        mat1 = torch.randn(3, 4).to("neuron")
        mat2 = torch.randn(4, 5).to("neuron")

        # Compute on CPU for reference
        mat1_cpu = mat1.cpu()
        mat2_cpu = mat2.cpu()
        expected = torch.mm(mat1_cpu, mat2_cpu)

        # Compute on device
        result = torch.mm(mat1, mat2)

        # Compare results
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_mm_out(self):
        """Test matrix multiplication with output tensor"""
        # Create test matrices
        mat1 = torch.randn(3, 4).to("neuron")
        mat2 = torch.randn(4, 5).to("neuron")
        out = torch.empty(3, 5).to("neuron")

        # Compute on CPU for reference
        mat1_cpu = mat1.cpu()
        mat2_cpu = mat2.cpu()
        expected = torch.mm(mat1_cpu, mat2_cpu)

        # Compute on device with out parameter
        torch.mm(mat1, mat2, out=out)

        # Compare results
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_mm_square_matrices(self):
        """Test multiplication of square matrices"""
        # Create square matrices
        mat1 = torch.randn(5, 5).to("neuron")
        mat2 = torch.randn(5, 5).to("neuron")

        # Compute on CPU for reference
        mat1_cpu = mat1.cpu()
        mat2_cpu = mat2.cpu()
        expected = torch.mm(mat1_cpu, mat2_cpu)

        # Compute on device
        result = torch.mm(mat1, mat2)

        # Compare results
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_mm_different_sizes(self):
        """Test multiplication with various matrix sizes"""
        test_cases = [
            ((2, 3), (3, 4)),  # 2x3 @ 3x4 -> 2x4
            ((1, 5), (5, 1)),  # 1x5 @ 5x1 -> 1x1
            ((10, 2), (2, 8)),  # 10x2 @ 2x8 -> 10x8
            ((4, 4), (4, 4)),  # 4x4 @ 4x4 -> 4x4
        ]

        for (m, k1), (k2, n) in test_cases:
            assert k1 == k2, "Inner dimensions must match"

            mat1 = torch.randn(m, k1).to("neuron")
            mat2 = torch.randn(k2, n).to("neuron")

            # Compute on CPU for reference
            mat1_cpu = mat1.cpu()
            mat2_cpu = mat2.cpu()
            expected = torch.mm(mat1_cpu, mat2_cpu)

            # Compute on device
            result = torch.mm(mat1, mat2)

            # Check shape and values
            assert result.shape == (m, n)
            torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-4)

    def test_mm_empty_result(self):
        """Test multiplication resulting in empty tensor"""
        # 0x5 @ 5x3 -> 0x3
        mat1 = torch.randn(0, 5).to("neuron")
        mat2 = torch.randn(5, 3).to("neuron")

        result = torch.mm(mat1, mat2)

        assert result.shape == (0, 3)

    def test_mm_identity(self):
        """Test multiplication with identity matrix"""
        size = 4
        mat = torch.randn(size, size).to("neuron")
        identity = torch.eye(size).to("neuron")

        # A @ I = A
        result1 = torch.mm(mat, identity)
        torch.testing.assert_close(result1.cpu(), mat.cpu(), rtol=1e-4, atol=1e-4)

        # I @ A = A
        result2 = torch.mm(identity, mat)
        torch.testing.assert_close(result2.cpu(), mat.cpu(), rtol=1e-4, atol=1e-4)

    @assert_raises(
        RuntimeError,
        match=r".*must have same reduction dim.*",
        match_cpu=r".*shapes cannot be multiplied.*",
    )
    def test_mm_dimension_mismatch_error(self, monkeypatch):
        """Test that dimension mismatch raises appropriate error"""
        monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "1")

        mat1 = torch.randn(3, 4).to("neuron")
        mat2 = torch.randn(5, 6).to("neuron")  # Incompatible dimensions

        torch.mm(mat1, mat2)

    @assert_raises(RuntimeError, match=r".*must be a matrix.*")
    def test_mm_wrong_dimensions_error(self, monkeypatch):
        """Test that non-2D tensors raise appropriate error"""
        monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "1")
        # 3D tensor
        tensor_3d = torch.randn(2, 3, 4).to("neuron")
        tensor_2d = torch.randn(4, 5).to("neuron")

        torch.mm(tensor_3d, tensor_2d)

        # 1D tensor
        tensor_1d = torch.randn(4).to("neuron")

        torch.mm(tensor_2d, tensor_1d)

    def test_mm_different_dtypes(self, monkeypatch):
        """Test matrix multiplication with different data types"""
        monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "1")
        dtypes = [torch.float32, torch.bfloat16, torch.float16]

        for dtype in dtypes:
            mat1 = torch.randn(3, 4, dtype=dtype).to("neuron")
            mat2 = torch.randn(4, 5, dtype=dtype).to("neuron")

            # Compute on CPU for reference
            mat1_cpu = mat1.cpu()
            mat2_cpu = mat2.cpu()
            expected = torch.mm(mat1_cpu, mat2_cpu)

            # Compute on device
            result = torch.mm(mat1, mat2)

            # Check dtype is preserved
            assert result.dtype == dtype
            torch.testing.assert_close(
                result.cpu(),
                expected,
                rtol=1e-4 if dtype == torch.float32 else 1e-8,
                atol=1e-4 if dtype == torch.float32 else 1e-8,
            )

    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
    def test_mm_dtype_out(self, out_dtype):
        """Test aten::mm.dtype_out dispatches to Neuron and casts to out_dtype."""
        mat1 = torch.randn(4, 8).to("neuron")
        mat2 = torch.randn(8, 4).to("neuron")
        out = torch.empty(4, 4, dtype=out_dtype, device="neuron")

        with track_neuron_ops():
            torch.ops.aten.mm.dtype_out(mat1, mat2, out_dtype, out=out)
            assert_op_runs_on_neuron("aten::mm")

        assert out.dtype == out_dtype
        # Both sides compute mm in float32 then cast; results are bit-identical.
        expected = torch.mm(mat1.cpu(), mat2.cpu()).to(out_dtype)
        assert torch.equal(out.cpu(), expected)

    def test_mm_dtype_positional_out_dtype_per_call(self):
        """A second mm.dtype call with equal shapes and a new positional out_dtype keeps its dtype.

        The eager kernel cache key must include a positional dtype argument.
        """
        mat1 = torch.randn(4, 8, dtype=torch.bfloat16)
        mat2 = torch.randn(8, 4, dtype=torch.bfloat16)
        mat1_n, mat2_n = mat1.to("neuron"), mat2.to("neuron")
        for out_dtype in (torch.bfloat16, torch.float32, torch.bfloat16):
            out = torch.ops.aten.mm.dtype(mat1_n, mat2_n, out_dtype)
            assert out.dtype == out_dtype
            expected = torch.mm(mat1.float(), mat2.float()).to(out_dtype)
            torch.testing.assert_close(out.cpu(), expected)


# (name, call). ``f`` makes a float32 tensor, ``b`` a bfloat16 tensor, on one device.
MIXED_DTYPE_CASES = [
    ("mm", lambda f, b: torch.mm(f(2, 3), b(3, 4))),
    ("mm.out", lambda f, b: torch.mm(f(2, 3), b(3, 4), out=f(2, 4))),
    ("bmm", lambda f, b: torch.bmm(f(2, 2, 3), b(2, 3, 4))),
    ("dot", lambda f, b: torch.dot(f(3), b(3))),
    ("mv", lambda f, b: torch.mv(f(2, 3), b(3))),
    ("addmm-self", lambda f, b: torch.addmm(b(2, 4), f(2, 3), f(3, 4))),
    ("addmm-mat1", lambda f, b: torch.addmm(f(2, 4), b(2, 3), f(3, 4))),
    ("addmv", lambda f, b: torch.addmv(f(2), f(2, 3), b(3))),
]


class TestMatmulMixedDtypeErrors:
    @assert_raises(RuntimeError, match=r"expected m1 and m2 to have the same dtype")
    def test_mm_mixed_dtype_error(self):
        """CPU rejects mixed input dtypes before any kernel runs; so must Neuron."""
        mat1 = torch.randint(0, 10, (1, 10), dtype=torch.int16, device="neuron")
        mat2 = torch.randn(10, 20, device="neuron")
        torch.mm(mat1, mat2)

    @pytest.mark.parametrize("name,call", MIXED_DTYPE_CASES, ids=[c[0] for c in MIXED_DTYPE_CASES])
    def test_mixed_dtype_error(self, name, call):
        """Every matmul-family op rejects mixed input dtypes. CPU raises first when
        the fallback is on; the Neuron guard raises when it is off."""
        f = lambda *shape: torch.randn(*shape, device="neuron")  # noqa: E731
        b = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16, device="neuron")  # noqa: E731
        with pytest.raises(RuntimeError, match=r"dtype|scalar type"):
            call(f, b)
            torch.neuron.synchronize()

    def test_linear_mixed_bias_matches_cpu(self):
        """CPU adds a bias of another dtype after the matmul when the 3-D input is
        not contiguous (the MultiheadAttention fast-path test). Neuron must accept it."""
        x = torch.randn(4, 4, 8).transpose(0, 1)
        w = torch.randn(12, 8)
        b = torch.randn(12, dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(x, w, b)
        result = torch.nn.functional.linear(x.to("neuron"), w.to("neuron"), b.to("neuron"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-2, atol=1e-2)

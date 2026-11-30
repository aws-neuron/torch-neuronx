"""Mixed-precision matmul operands must raise the same message CPU raises.

Neuron accepts a mixed-precision matmul at the op level and defers it to
Torch-MLIR, which then fails to legalize with an unclear message. CPU rejects
the operands up front. These tests confirm the matmul family (mm, bmm, addmm,
dot, mv, addmv, linear) rejects mismatched operand dtypes with the exact CPU message.
"""

import re

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_raises

F = torch.float32
B = torch.bfloat16


class TestMatmulDtypeMismatch:
    @assert_raises(
        RuntimeError,
        match=r"expected m1 and m2 to have the same dtype, but got: float != c10::BFloat16",
    )
    def test_mm_dtype_mismatch(self):
        torch.mm(
            torch.randn(4, 4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"expected scalar type Float but found BFloat16",
    )
    def test_bmm_dtype_mismatch(self):
        torch.bmm(
            torch.randn(1, 4, 4, dtype=F, device="neuron"),
            torch.randn(1, 4, 4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"self and mat2 must have the same dtype, but got Float and BFloat16",
    )
    def test_addmm_self_mat2_dtype_mismatch(self):
        # self differs from mat2: CPU reports the self/mat2 pair first.
        torch.addmm(
            torch.randn(4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"mat1 and mat2 must have the same dtype, but got Float and BFloat16",
    )
    def test_addmm_mat1_mat2_dtype_mismatch(self):
        # self matches mat2 (both bf16), so CPU reports the mat1/mat2 pair.
        torch.addmm(
            torch.randn(4, dtype=B, device="neuron"),
            torch.randn(4, 4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"expected m1 and m2 to have the same dtype, but got: float != c10::BFloat16",
    )
    def test_linear_no_bias_dtype_mismatch(self):
        # linear without bias routes to mm.
        torch.nn.functional.linear(
            torch.randn(2, 4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"mat1 and mat2 must have the same dtype, but got Float and BFloat16",
    )
    def test_linear_with_bias_dtype_mismatch(self):
        # linear with bias: input (mat1) differs from weight (mat2) -> reject.
        torch.nn.functional.linear(
            torch.randn(2, 4, dtype=F, device="neuron"),
            torch.randn(4, 4, dtype=B, device="neuron"),
            torch.randn(4, dtype=B, device="neuron"),
        )

    def test_linear_mismatched_bias_is_promoted_not_rejected(self):
        # input and weight share a dtype but the bias differs. Neuron promotes
        # the bias (Torch F.linear does the add in the higher precision), so this
        # must NOT raise. Upstream MultiheadAttention relies on this
        # (test_multihead_attn_fast_path_query_and_bias_have_different_dtypes).
        inp = torch.randn(2, 4, dtype=F, device="neuron")
        wt = torch.randn(8, 4, dtype=F, device="neuron")
        bias = torch.randn(8, dtype=B, device="neuron")  # bf16, differs from f32
        out = torch.nn.functional.linear(inp, wt, bias).cpu()
        # CPU reference: same op with the bias promoted to the compute dtype.
        ref = torch.nn.functional.linear(inp.cpu(), wt.cpu(), bias.cpu().to(F))
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    @assert_raises(
        RuntimeError,
        match=r"dot : expected both vectors to have same dtype, but found Float and BFloat16",
    )
    def test_dot_dtype_mismatch(self):
        torch.dot(
            torch.randn(4, dtype=F, device="neuron"),
            torch.randn(4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=(
            r"addmv input tensors must have the same dtype, "
            r"but got BFloat16, Float, and BFloat16"
        ),
    )
    def test_mv_dtype_mismatch(self):
        # CPU's mv runs addmv into a result allocated with vec's dtype, so the
        # message lists vec's dtype first.
        torch.mv(
            torch.randn(2, 4, dtype=F, device="neuron"),
            torch.randn(4, dtype=B, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"addmv input tensors must have the same dtype, but got BFloat16, Float, and Float",
    )
    def test_addmv_dtype_mismatch(self):
        torch.addmv(
            torch.randn(2, dtype=B, device="neuron"),
            torch.randn(2, 4, dtype=F, device="neuron"),
            torch.randn(4, dtype=F, device="neuron"),
        )

    @assert_raises(
        RuntimeError,
        match=r"expected scalar type Double but found Float",
    )
    def test_bmm_float64_float32_mismatch(self):
        # float64 is downcast to float32 before the op body runs, so only the
        # pre-downcast validator can see this mix.
        torch.bmm(
            torch.randn(1, 4, 4, dtype=torch.float64, device="neuron"),
            torch.randn(1, 4, 4, dtype=F, device="neuron"),
        )


def _ones(*shape, dtype=F):
    return torch.ones(*shape, dtype=dtype)


# CPU checks the operand ranks before the dtypes, and mv reports its out tensor's
# dtype first when out has rank 1 or less and 1 or mat.size(0) elements.
_CPU_ORDER_CASES = {
    "dot_2d_mixed": (torch.dot, lambda: (_ones(2, 3), _ones(3, dtype=B)), {}),
    "dot_1d_2d_mixed": (torch.dot, lambda: (_ones(3), _ones(2, 3, dtype=B)), {}),
    "mv_1d_mat_mixed": (torch.mv, lambda: (_ones(3), _ones(3, dtype=B)), {}),
    "mv_2d_vec_mixed": (torch.mv, lambda: (_ones(2, 3), _ones(3, 1, dtype=B)), {}),
    "mm_1d_self_mixed": (torch.mm, lambda: (_ones(3), _ones(3, 2, dtype=B)), {}),
    "mm_1d_mat2_mixed": (torch.mm, lambda: (_ones(2, 3), _ones(3, dtype=B)), {}),
    "bmm_2d_batch1_mixed": (torch.bmm, lambda: (_ones(2, 3), _ones(1, 3, 2, dtype=B)), {}),
    "bmm_2d_batch2_mixed": (torch.bmm, lambda: (_ones(1, 2, 3), _ones(3, 2, dtype=B)), {}),
    "addmv_1d_mat_mixed": (torch.addmv, lambda: (_ones(2), _ones(3), _ones(3, dtype=B)), {}),
    "mv_out_one_row": (
        torch.mv,
        lambda: (_ones(1, 3), _ones(3, dtype=B)),
        {"out": lambda: _ones(1, dtype=torch.float16)},
    ),
    "mv_out_two_rows": (
        torch.mv,
        lambda: (_ones(2, 3), _ones(3, dtype=B)),
        {"out": lambda: _ones(2, dtype=torch.float16)},
    ),
    "mv_out_empty": (
        torch.mv,
        lambda: (_ones(1, 3), _ones(3, dtype=B)),
        {"out": lambda: _ones(0, dtype=torch.float16)},
    ),
    "mv_out_wrong_size_vec_mixed": (
        torch.mv,
        lambda: (_ones(1, 3), _ones(3, dtype=B)),
        {"out": lambda: _ones(2)},
    ),
    "mv_out_wrong_size_out_mixed": (
        torch.mv,
        lambda: (_ones(2, 3), _ones(3)),
        {"out": lambda: _ones(5, dtype=B)},
    ),
}


class TestMatmulCheckOrderMatchesCpu:
    @pytest.mark.parametrize("case", list(_CPU_ORDER_CASES))
    def test_raises_cpu_message(self, case):
        op, make_args, make_kwargs = _CPU_ORDER_CASES[case]
        args = make_args()
        kwargs = {k: v() for k, v in make_kwargs.items()}
        with pytest.raises(RuntimeError) as cpu_error:
            op(*args, **kwargs)
        neuron_kwargs = {k: v.to("neuron") for k, v in kwargs.items()}
        with pytest.raises(RuntimeError, match=re.escape(str(cpu_error.value).splitlines()[0])):
            op(*[a.to("neuron") for a in args], **neuron_kwargs)

    @pytest.mark.parametrize(
        "op,shapes",
        [(torch.mm, ((2, 3), (3, 2))), (torch.bmm, ((1, 2, 3), (1, 3, 2)))],
        ids=["mm", "bmm"],
    )
    @pytest.mark.parametrize("dtypes", [(F, B), (torch.float64, F)], ids=["f32_bf16", "f64_f32"])
    def test_out_dtype_overload_rejects_every_mixed_pair(self, op, shapes, dtypes):
        """The .dtype overloads check the caller's dtypes, so a float64/float32 mix
        raises like any other pair instead of passing after the downcast."""
        a = torch.ones(shapes[0], dtype=dtypes[0], device="neuron")
        b = torch.ones(shapes[1], dtype=dtypes[1], device="neuron")
        with pytest.raises(RuntimeError, match="same dtype|expected scalar type"):
            op(a, b, out_dtype=F)

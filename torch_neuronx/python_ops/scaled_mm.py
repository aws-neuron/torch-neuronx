"""Scaled matmul recipes on Neuron, and the ``neuron::mxfp8_scaled_mm`` op.

The ``aten._scaled_mm`` and ``aten._scaled_mm_v2`` decompositions select a recipe with the helpers
here. See the routing table above ``_lower_mxfp8`` in ``neuron_dynamo_backend/decompositions.py``.
The eager ops in ``torch_mlir/ops/linear_algebra.py`` call the same decompositions.

``neuron::mxfp8_scaled_mm`` is internal. The decompositions emit it, and TorchToNeuron lowers it to
the block_scaled_dot custom call. It has a fake impl for tracing and a CPU reference impl.
"""

import enum

import torch
import torch.nn.functional as F  # noqa: N812

from torch_neuronx import utils

MX_BLOCK_SIZE = 32
_MXFP8_OPERAND_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_TENSORWISE_ROWWISE = ([int(F.ScalingType.TensorWise)], [int(F.ScalingType.RowWise)])
_MXFP8_SCALING_RECIPE = [int(F.ScalingType.BlockWise1x32)]
_NO_SWIZZLE = int(F.SwizzleType.NO_SWIZZLE)
# Upstream meta_scaled_mm_v2 accepts these as the default contraction (K of self, K of mat2).
_DEFAULT_CONTRACTION_DIMS = ([], [1, 0], [-1, 0], [1, -2], [-1, -2])


class Recipe(enum.Enum):
    """The Neuron path for a scaled matmul (see the table in ``decompositions.py``)."""

    TENSORWISE_ROWWISE = enum.auto()
    MXFP8 = enum.auto()


def tensorwise_rowwise_declined(op_name):
    """Return the error for a tensorwise or rowwise call that the decomposition declines."""
    return NotImplementedError(
        f"{op_name} on Neuron does not support this tensorwise or rowwise configuration "
        f"(an unsupported fp8 dtype, out_dtype, scale dtype, or scale shape). "
        f"Use float32 tensorwise or rowwise scales, or float8_e8m0fnu MXFP8 scales."
    )


@torch.library.custom_op("neuron::mxfp8_scaled_mm", mutates_args=(), device_types="cpu")
def mxfp8_scaled_mm(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """MXFP8 matmul of a [M, K] ``self`` and a [K, N] ``mat2``.

    ``scale_a`` is [M, K/32] and ``scale_b`` is [N, K/32], both unswizzled float8_e8m0fnu.
    This body is the CPU reference: it dequantizes the blocks and multiplies in float32.
    """
    a = self.float() * scale_a.float().repeat_interleave(MX_BLOCK_SIZE, dim=-1)
    b = mat2.float() * scale_b.float().repeat_interleave(MX_BLOCK_SIZE, dim=-1).t()
    return (a @ b).to(out_dtype)


@mxfp8_scaled_mm.register_fake
def _mxfp8_scaled_mm_fake(self, mat2, scale_a, scale_b, out_dtype):
    return self.new_empty((self.shape[0], mat2.shape[1]), dtype=out_dtype)


def is_mxfp8(scale_a, scale_b):
    """True for ``aten._scaled_mm`` scales that select MXFP8: two float8_e8m0fnu tensors."""
    return scale_a.dtype == torch.float8_e8m0fnu and scale_b.dtype == torch.float8_e8m0fnu


def check_bias(bias, n):
    """Check that a scaled_mm ``bias`` is [N] or [1, N]. An [N, 1] bias would add per row."""
    if bias is not None:
        # TODO: Add bias dtype checks.
        torch._check(
            (bias.dim() == 1 or (bias.dim() == 2 and bias.size(0) == 1)) and bias.size(-1) == n,
            lambda: f"Bias must have shape [{n}] or [1, {n}]",
        )


def check_mxfp8(self, mat2, scale_a, scale_b, bias, out_dtype):
    """Reject an MXFP8 matmul that block_scaled_dot cannot run.

    The checks read only shapes and dtypes, so they also run on fake tensors under torch.compile.

    Raises:
        NotImplementedError: If the platform does not support float8_e8m0fnu or out_dtype is not
            bfloat16 or float32.
        RuntimeError: If the operand dtypes, shapes, scales, or bias are not valid MXFP8 inputs.
    """
    if not utils.get_fp8_support(torch.float8_e8m0fnu):
        raise NotImplementedError(
            "MXFP8 scaled_mm on Neuron needs Trn3. This platform does not support float8_e8m0fnu "
            "scales. Use float32 tensorwise or rowwise scales."
        )
    if out_dtype is None:
        raise NotImplementedError(
            "MXFP8 scaled_mm on Neuron does not support out_dtype=None, which selects the fp8 "
            "input dtype. Pass out_dtype=torch.bfloat16 or torch.float32."
        )
    # neuronx-cc block_scaled_dot rejects a float16 output.
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise NotImplementedError(
            f"MXFP8 scaled_mm on Neuron does not support out_dtype={out_dtype}. "
            f"neuronx-cc supports only a bfloat16 or float32 output. Use bfloat16 or float32."
        )
    if self.dtype not in _MXFP8_OPERAND_DTYPES or mat2.dtype != self.dtype:
        raise RuntimeError(
            f"MXFP8 scaled_mm on Neuron needs self and mat2 with the same dtype in "
            f"{_MXFP8_OPERAND_DTYPES}, got {self.dtype} and {mat2.dtype}."
        )
    if self.dim() != 2 or mat2.dim() != 2 or self.shape[1] != mat2.shape[0]:
        raise RuntimeError(
            f"MXFP8 scaled_mm needs a [M, K] self and a [K, N] mat2, "
            f"got {tuple(self.shape)} and {tuple(mat2.shape)}."
        )
    m, k = self.shape
    n = mat2.shape[1]
    if k % MX_BLOCK_SIZE:
        raise RuntimeError(
            f"MXFP8 scaled_mm needs K divisible by {MX_BLOCK_SIZE}, got {k}. "
            f"Pad the input K dimension to a multiple of {MX_BLOCK_SIZE}. Supply matching scales."
        )
    for name, scale, rows in (("scale_a", scale_a, m), ("scale_b", scale_b, n)):
        shape = (rows, k // MX_BLOCK_SIZE)
        if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != shape:
            raise RuntimeError(
                f"MXFP8 scaled_mm needs a float8_e8m0fnu {name} of shape {shape}, "
                f"got {tuple(scale.shape)} {scale.dtype}."
            )
    check_bias(bias, n)


def check_scaled_mm_v2(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
):
    """Return the Neuron ``Recipe`` for an ``aten._scaled_mm_v2`` call, or raise if there is none.

    This selects the recipe only. ``check_mxfp8`` (in ``_lower_mxfp8``) checks the MXFP8
    operands, and ``_decompose_tensorwise_rowwise`` checks the tensorwise/rowwise operands.

    Raises:
        ValueError: If an MXFP8 swizzle list does not hold 1 value (the CUDA check), or
            contraction_dim is not the default (the upstream check).
        NotImplementedError: If Neuron has no path for the recipe or swizzle.
    """
    recipe = list(recipe_a)
    if recipe == _MXFP8_SCALING_RECIPE:
        # Match the CUDA check that test_passed_swizzle_arrays expects. TensorWise and RowWise
        # take no swizzle, so an empty list (the F.scaled_mm default) is valid for them.
        for name, swizzle in (("swizzle_a", swizzle_a), ("swizzle_b", swizzle_b)):
            if len(swizzle) != 1:
                raise ValueError(f"{name} must have 1 value, got {len(swizzle)}")
    if any(s != _NO_SWIZZLE for s in [*swizzle_a, *swizzle_b]):
        raise NotImplementedError(
            f"_scaled_mm_v2 on Neuron supports only NO_SWIZZLE scales, got "
            f"swizzle_a={list(swizzle_a)} and swizzle_b={list(swizzle_b)}. "
            f"Pass unswizzled scales with SwizzleType.NO_SWIZZLE."
        )
    # Match the upstream ATen and meta check, which rejects this input on every device.
    if list(contraction_dim) not in _DEFAULT_CONTRACTION_DIMS:
        raise ValueError("torch._scaled_mm_v2 only supports contraction_dim=(1, 0)")
    one_scale_each = len(scale_a) == len(scale_b) == 1 and list(recipe_b) == recipe
    if one_scale_each and recipe == _MXFP8_SCALING_RECIPE:
        return Recipe.MXFP8
    if (
        one_scale_each
        and recipe in _TENSORWISE_ROWWISE
        and scale_a[0].dtype == scale_b[0].dtype == torch.float32
    ):
        return Recipe.TENSORWISE_ROWWISE
    raise NotImplementedError(
        f"_scaled_mm_v2 on Neuron supports only BlockWise1x32 (MXFP8) with e8m0 scales, or "
        f"TensorWise or RowWise with float32 scales. Got recipe_a={list(recipe_a)} and "
        f"recipe_b={list(recipe_b)}. Use one of these recipes, with one scale for each operand."
    )

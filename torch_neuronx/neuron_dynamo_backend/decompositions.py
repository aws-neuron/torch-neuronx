# ruff: noqa: N806, E402
"""
Custom decompositions for torch.compile neuron backend

This module contains custom decompositions that avoid operations
that cause issues in the torch-mlir to StableHLO conversion pipeline.

See docs/decompositions.md for a guide on adding new decompositions.
See https://github.com/pytorch/pytorch/blob/main/torch/_decomp/decompositions.py
for PyTorch's built-in decompositions.
"""

import functools
import importlib
import itertools
import logging
import math
import struct
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)

import torch
import torch._decomp as decomp
import torch.nn.functional as F  # noqa: N812
from nkilib.core.attention.attention_bwd import attention_bwd
from nkilib.core.attention.attention_cte import AttnConfig, attention_cte
from torch._decomp import get_decompositions
from torch._prims_common.wrappers import out_wrapper

from torch_neuronx import _im2col_maps as im2col_maps
from torch_neuronx import _interpolation_maps as interpolation_maps
from torch_neuronx import _quantized_matmul as quantized_matmul
from torch_neuronx import utils
from torch_neuronx._sdpa_math import compute_attention, compute_attention_backward
from torch_neuronx.neuron_dynamo_backend.settings import _getenv_bool, _getenv_int
from torch_neuronx.python_ops.nki_kernels.foreach_elementwise import (
    _has_nki_elementwise_kernels as _has_nki_foreach,
)
from torch_neuronx.python_ops.nki_kernels.foreach_norm import _has_nki_norm_kernels
from torch_neuronx.python_ops.nki_kernels.grid_sample import (
    grid_sample_nki,
    grid_sample_nki_eligible,
)
from torch_neuronx.python_ops.nki_kernels.nonzero import _has_nki_nonzero
from torch_neuronx.python_ops.nki_kernels.rng_state import _has_nki_rng
from torch_neuronx.python_ops.nki_kernels.triangular_solve import (
    triangular_solve_batched_nki as _triangular_solve_batched_nki_kernel,
)
from torch_neuronx.python_ops.scaled_mm import (
    Recipe,
    check_bias,
    check_mxfp8,
    check_scaled_mm_v2,
    is_mxfp8,
)
from torch_neuronx.python_ops.torch_mlir.ops.loss import _ce_bwd, _ce_fwd, _validate_ce_inputs
from torch_neuronx.python_ops.torch_mlir.ops.misc import check_histc_range
from torch_neuronx.python_ops.torch_mlir.ops.random import normal_fill, uniform_fill
from torch_neuronx.python_ops.torch_mlir.ops.reduction import cummaxmin_scan

if _has_nki_nonzero:
    from torch_neuronx.python_ops.nki_kernels.nonzero import _wrapped_nonzero

if _has_nki_rng:
    from torch_neuronx.python_ops.nki_kernels.rng_state import _generate_raw, rand

if _has_nki_foreach:
    from torch_neuronx.python_ops.nki_kernels.foreach_elementwise import (
        P_SIZE as _FOREACH_P_SIZE,
    )
    from torch_neuronx.python_ops.nki_kernels.foreach_elementwise import (
        _add_scalar_kernel,
        _add_tensor_kernel,
        _div_scalar_kernel,
        _div_tensor_kernel,
        _mul_scalar_kernel,
        _mul_tensor_kernel,
        _sqrt_kernel,
        _sub_scalar_kernel,
        _sub_tensor_kernel,
    )

if _has_nki_norm_kernels:
    from torch_neuronx.python_ops.nki_kernels.foreach_norm import (
        _l1_norm_kernel,
        _l2_norm_kernel,
        _linf_norm_kernel,
    )

_T = TypeVar("_T")
_P = ParamSpec("_P")

aten = torch.ops.aten

from torch_neuronx.nki_hop import wrap_nki
from torch_neuronx.python_ops import device_sort
from torch_neuronx.python_ops.nki_kernels.tril_indices import (
    trilu_nki_eligible,
    trilu_nki_indices,
    trilu_numel,
    trilu_raise_oversize,
)
from torch_neuronx.python_ops.torch_mlir.ops.binary_math import logaddexp2_ref
from torch_neuronx.utils import (
    get_logical_neuron_cores,
    use_dynamic_nki_kernels,
    use_tiled_grouped_mm_kernels,
)

wrapped_flash_fwd = wrap_nki(attention_cte)
# The attention kernel accepts a V head dim that differs from Q/K (MLA) only once its config
# carries d_v; older nkilib releases assert v.shape[-1] == d.
_NKI_ATTENTION_SUPPORTS_V_HEAD_DIM = "d_v" in getattr(AttnConfig, "__dataclass_fields__", {})
wrapped_flash_bwd = wrap_nki(attention_bwd)

from torch_neuronx.python_ops import one_hot_reduce
from torch_neuronx.python_ops.nki_kernels.bound_check import _mask_bounds_check_kernel
from torch_neuronx.python_ops.nki_kernels.embedding_dense_backward_nki import (
    embedding_dense_backward_nki as _embedding_dense_backward_nki_kernel,
)

wrapped_embedding_dense_backward_nki = wrap_nki(_embedding_dense_backward_nki_kernel)
wrapped_triangular_solve_batched_nki = wrap_nki(_triangular_solve_batched_nki_kernel)
wrapped_mask_bounds_check = wrap_nki(_mask_bounds_check_kernel)

# Build the base decomposition table from standard PyTorch decompositions
# for ops that are not supported by the backend (yet)
neuron_decompositions = get_decompositions(
    [
        aten.logsumexp,
        aten.squeeze.dims,
        aten.binary_cross_entropy,
        aten.native_batch_norm,
        aten._native_batch_norm_legit,
        aten._native_batch_norm_legit_functional,
        aten._native_batch_norm_legit_no_training,
        aten.native_batch_norm_backward,
        aten.native_group_norm_backward,
        aten.mse_loss_backward,
        aten.nansum,
        aten.addr,
        aten._unsafe_index,
        aten._unsafe_index_put,
        aten.unbind,
        aten.replication_pad1d,
        aten.replication_pad2d,
        aten.replication_pad3d,
        aten.reflection_pad1d,
        aten.reflection_pad2d,
        aten.reflection_pad3d,
        aten.reflection_pad1d_backward,
        aten.reflection_pad2d_backward,
        aten.reflection_pad3d_backward,
        aten.embedding,
        aten.native_layer_norm_backward,
        aten.nll_loss_backward,
        aten.clamp_min.default,
        aten.clamp_max.default,
        aten.linear_backward,
        aten._fused_rms_norm_backward,
        aten.fill.Scalar,
        aten.fill.Tensor,
        aten.index_add,
        aten.native_dropout_backward,
        aten._log_softmax_backward_data,
        aten._softmax_backward_data,
        aten.select_backward,
        aten.softplus_backward,
        aten.mish_backward,
        aten.lerp,
        aten.elu,
        aten.elu_backward,
        aten.log_sigmoid_forward,
        aten.log_sigmoid_backward,
        aten.addmv,
        aten.sinc,
        aten.vdot,
        aten.renorm,
        aten.xlogy,
        aten.special_xlog1py,
        aten.special_entr,
        aten.huber_loss,
        aten.huber_loss_backward,
        aten.smooth_l1_loss,
        aten.smooth_l1_loss_backward,
        aten.soft_margin_loss,
        aten.soft_margin_loss_backward,
        aten.glu,
        aten.glu_backward,
        aten.hardsigmoid_backward,
        aten.hardswish_backward,
        aten.logit_backward,
        aten._prelu_kernel,
        aten._prelu_kernel_backward,
        aten.bitwise_left_shift.Scalar_Tensor,
        aten.bitwise_left_shift.Tensor_Scalar,
        aten.bitwise_right_shift.Scalar_Tensor,
        aten.bitwise_right_shift.Tensor_Scalar,
        aten.bitwise_and.Scalar_Tensor,
        aten.bitwise_or.Scalar_Tensor,
        aten.bitwise_xor.Scalar_Tensor,
        aten.cauchy,
        aten.geometric,
        aten.log_normal,
        aten.logspace,
        aten.index_fill,
        aten._unsafe_masked_index,
        aten._unsafe_masked_index_put_accumulate,
        aten.std_mean.correction,
        aten.all.dims,
        aten.any.dims,
        aten._addmm_activation,
        aten._chunk_cat,
        aten.batch_norm_backward,
        aten.remainder.Scalar_Tensor,
        aten.rsub.Tensor,
        aten.unfold_backward,
        aten.aminmax,
        aten.diag_embed,
        aten.hardtanh_backward,
        aten.binary_cross_entropy_backward,
        aten.nll_loss2d_forward,
        aten.nll_loss2d_backward,
        aten.max_unpool2d,
        aten.max_unpool3d,
        aten.split_with_sizes_copy,
        aten.unbind_copy,
        aten._adaptive_avg_pool2d,
        # upsample/interpolate is registered explicitly below (see
        # _interpolation_maps), not pulled in: PyTorch's nearest builtin casts its
        # index map to int without a floor, which samples the wrong pixel on Neuron.
        # count_nonzero and multi_margin_loss have correct built-in
        # decompositions wrapped with ``@out_wrapper``, so pulling in the
        # packet covers both the default and out overloads.
        aten.count_nonzero,
        aten.multi_margin_loss,
        # ``multilabel_margin_loss_forward.default`` uses PyTorch's built-in
        # decomp; the ``.output`` variant is registered below with a fix for
        # the ``is_target`` dtype mismatch that PyTorch's decomp introduces.
        aten.multilabel_margin_loss_forward.default,
    ]
)


def register_decomposition(
    ops: torch._ops.OperatorBase | list[torch._ops.OperatorBase],
) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """Register a decomposition function for one or more ATen operators.

    Decorator that registers a function as the decomposition for the specified
    operators in the Neuron decomposition table. Guards against duplicate
    registrations.

    Args:
        ops (torch._ops.OperatorBase | list[torch._ops.OperatorBase]): Single
            operator or list of operators to decompose.

    Returns:
        Callable: Decorator that registers the decorated function.

    Raises:
        ValueError: If any operator is already registered in ``neuron_decompositions``.
    """
    for op in ops if isinstance(ops, list) else [ops]:
        # Guards against duplicates
        if op in neuron_decompositions:
            raise ValueError(f"Duplicate decomposition registration for: {op}")
    return decomp.register_decomposition(ops, neuron_decompositions)


def _register_fake(qualname: str, override: bool = False):
    """Register a fake/meta impl, guarding against double-registration on
    re-import (register_fake raises if the op already has one).

    Set ``override=True`` to intentionally replace an existing meta (used to
    work around broken upstream meta registrations)."""

    def deco(fn):
        """Attempt to register a fake implementation and suppress registration failures.

        Args:
            fn (Callable): Fake implementation to register.

        Returns:
            Callable: The supplied function, whether registration succeeds or fails.

        Note:
            Any ``RuntimeError`` from ``torch.library.register_fake`` is logged and suppressed.
        """
        try:
            torch.library.register_fake(qualname, fn, allow_override=override)
        except RuntimeError as e:
            # Already registered — keep existing.
            logger.debug("fake impl already present for %s: %s", qualname, e)
        return fn

    return deco


@_register_fake("aten::bmm.dtype_out")
def _bmm_dtype_out_fake(self, mat2, out_dtype, *, out):
    return out


@register_decomposition([aten.bmm.dtype])
def bmm_dtype(self, mat2, out_dtype):
    """Decompose ``bmm.dtype`` into casts followed by ``bmm``.

    Args:
        self (torch.Tensor): First batch of matrices.
        mat2 (torch.Tensor): Second batch of matrices.
        out_dtype (torch.dtype): Dtype to which both inputs are cast.

    Returns:
        torch.Tensor: Batch matrix product computed in ``out_dtype``.
    """
    return torch.bmm(self.to(out_dtype), mat2.to(out_dtype))


@register_decomposition([aten._weight_norm_interface.default])
def _weight_norm_interface(v, g, dim=0):
    """Fused weight-norm forward, computed in fp32 to match aten's C++ kernel.

    PyTorch's built-in decomp casts the fp32 norm back to the input dtype before
    the division (``g / norm.to(g.dtype)``), so a bf16 weight-norm roundtrip
    drifts past the test tolerance, and an fp16 norm is not upcast at all. aten's
    C++ kernel keeps the norm and the division in fp32 and returns the norm as
    fp32 for every floating input dtype. Match it: reduce and divide in fp32,
    then cast only the weight back.
    """
    dim = dim % v.dim()
    keep_dim = tuple(i for i in range(v.dim()) if i != dim)
    vf = v.to(torch.float32)
    norm = vf.norm(2, keep_dim, keepdim=True)
    w = (vf * (g.to(torch.float32) / norm)).to(v.dtype)
    return w, norm


@register_decomposition([aten._weight_norm_interface_backward.default])
def _weight_norm_interface_backward(grad_w, saved_v, saved_g, saved_norms, dim):
    """Decompose the fused weight-norm backward, which torch-mlir cannot lower.

    AOTAutograd emits ``_weight_norm_interface_backward`` in the compiled
    backward graph (the autograd formula for the still-fused forward op), so a
    forward-only decomposition is not enough. With ``w = g * v / ||v||`` (norm
    reduced over every dim except ``dim``) the gradients are:

        per_dim = sum_{d != dim}(grad_w * v)   (keepdim, shape of g)
        grad_g  = per_dim / norm
        grad_v  = (g / norm) * grad_w - (g / norm**3) * per_dim * v
    """
    ndim = saved_v.dim()
    dim = dim % ndim
    reduce_dims = [d for d in range(ndim) if d != dim]
    per_dim_sums = (grad_w * saved_v).sum(reduce_dims, keepdim=True)
    grad_g = per_dim_sums / saved_norms
    grad_v = (saved_g / saved_norms) * grad_w - (
        saved_g / saved_norms.pow(3)
    ) * per_dim_sums * saved_v
    return grad_v, grad_g


@register_decomposition([aten.angle])
def angle_decomp(x):
    """Decompose real-valued ``angle`` into comparisons and selection.

    Real inputs produce pi for negative values and zero for nonnegative values,
    preserve NaNs, and promote integer and Boolean inputs to the default floating
    dtype. Complex inputs return ``NotImplemented`` for the framework path.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor | NotImplemented: Real-input angles, or ``NotImplemented``
            for complex input.
    """
    if x.is_complex():
        return NotImplemented
    if not x.is_floating_point():
        x = x.to(torch.get_default_dtype())
    result = torch.where(x < 0, torch.full_like(x, math.pi), torch.zeros_like(x))
    return torch.where(torch.isnan(x), x, result)


@register_decomposition([aten.cummax.default])
def _cummax_decomp(self, dim):
    return cummaxmin_scan(self, dim, is_max=True)


@register_decomposition([aten.cummin.default])
def _cummin_decomp(self, dim):
    return cummaxmin_scan(self, dim, is_max=False)


@register_decomposition([aten.isin.Tensor_Tensor, aten.isin.Tensor_Scalar, aten.isin.Scalar_Tensor])
def isin_decomposition(elements, test_elements, *, assume_unique=False, invert=False):
    """Test whether each element belongs to the test set.

    Args:
        elements (torch.Tensor | Number): Values to test.
        test_elements (torch.Tensor | Number): Candidate values.
        assume_unique (bool, optional): Ignored uniqueness hint. Defaults to ``False``.
        invert (bool, optional): Whether to invert the membership result. Defaults to ``False``.

    Returns:
        torch.Tensor: Boolean membership results shaped like ``elements``.

    Raises:
        RuntimeError: If either tensor operand has boolean dtype.

    Note:
        Tensor test sets use a broadcast comparison and reduction. A scalar
        ``test_elements`` operand uses equality directly. A scalar ``elements`` operand
        becomes a zero-dimensional tensor. An empty test tensor avoids a zero-length reduction.
    """
    # Reject bool, matching CPU torch.isin (raises "Unsupported input type ... Bool").
    for t in (elements, test_elements):
        if isinstance(t, torch.Tensor) and t.dtype == torch.bool:
            raise RuntimeError("Unsupported input type encountered for isin(): Bool")

    # Scalar test set -> plain (in)equality.
    if not isinstance(test_elements, torch.Tensor):
        return torch.ne(elements, test_elements) if invert else torch.eq(elements, test_elements)
    # Scalar element -> 1-element tensor, reuse the tensor path, squeeze to 0-dim.
    if not isinstance(elements, torch.Tensor):
        elements = torch.scalar_tensor(elements, device=test_elements.device)

    # Empty test set: all-False (all-True when inverted). Returning zeros_like
    # avoids an any-reduction over a zero-length dim, which the compiler rejects.
    if test_elements.numel() == 0:
        return torch.zeros_like(elements, dtype=torch.bool) != invert

    common = torch.promote_types(elements.dtype, test_elements.dtype)
    matches = elements.to(common).unsqueeze(-1) == test_elements.to(common).flatten()
    return matches.any(dim=-1) != invert


@register_decomposition([aten.polar])
def polar_decomp(abs, angle):
    """Construct complex values from magnitudes and angles.

    Args:
        abs (torch.Tensor): Magnitudes.
        angle (torch.Tensor): Angles in radians.

    Returns:
        torch.Tensor: Complex values formed from real and imaginary components.

    Note:
        The lowering computes ``abs * cos(angle)`` and ``abs * sin(angle)`` with real
        operations before packing them with ``view_as_complex``.
    """
    real = abs * torch.cos(angle)
    imag = abs * torch.sin(angle)
    return torch.view_as_complex(torch.stack([real, imag], dim=-1))


@register_decomposition([aten.take])
def take_decomposition(self, index):
    """Decompose ``take`` into static-shape flatten, selection, and reshape.

    The static ``numel`` normalizes negative indices and avoids the unbacked size
    produced by advanced indexing for scalar indices.

    Args:
        self (torch.Tensor): Input tensor to flatten and gather from.
        index (torch.Tensor): Indices whose shape determines the output shape.

    Returns:
        torch.Tensor: Gathered values with the same shape as ``index``.
    """
    flat = self.reshape(-1)
    idx = index.reshape(-1)
    idx = torch.where(idx < 0, idx + flat.numel(), idx)
    return torch.index_select(flat, 0, idx).reshape(index.shape)


# ── FFT family (real DFT matmul) ────────────────────────────────────
# Neuron has no native FFT op. Express each transform as a matmul against
# cosine and sine coefficient matrices, so the graph uses only real matmuls
# that the backend supports. torch-mlir uses the same method for aten.fft_rfft
# (DecomposeAtenFftRfftOp). torch.stft lowers to aten._fft_r2c, which torch-mlir
# does not model, so decompose the low-level ops here. The cost is O(n^2) per
# transform. The DFT runs in float32; a bfloat16 input is promoted and returns
# a complex64 output. The op falls back (returns NotImplemented) for a
# double-precision input, a float16 input (the complex32 output is not
# lowerable), a multi-axis transform, a non-float input, and a transform longer
# than _FFT_MAX_LENGTH (the O(n^2) DFT loses accuracy).


# The O(n_samples^2) DFT loses fp32 accuracy for a long transform. Fall back
# above this length. The limit comes from accuracy benchmark testing.
_FFT_MAX_LENGTH = 1024


def _fft_normalization_scale(normalization: int, n_samples: int) -> float | None:
    """Return the FFT scale factor for an aten normalization mode.

    The mode is 0 (none), 1 (1/sqrt(n)), or 2 (1/n). Return None for an
    unknown mode. The caller then defers to the default lowering. The name
    matches the upstream C++ ``fft_normalization`` enum.
    """
    if normalization == 0:
        return 1.0
    if normalization == 1:
        return 1.0 / math.sqrt(n_samples)
    if normalization == 2:
        return 1.0 / n_samples
    return None


def _dft_cos_sin(n_samples: int, n_bins: int, device, dtype, use_negative_sine: bool):
    """Build the (n_samples, n_bins) cosine and signed-sine DFT matrices.

    Column k holds the angle ``2*pi*t*k/n_samples`` for row t. Set
    ``use_negative_sine`` for a forward transform (the imaginary part uses
    ``-sin``); clear it for an inverse transform. Reduce ``t*k`` modulo
    n_samples with exact integer math first, so the cosine argument stays in
    [0, 2*pi). A raw ``2*pi*t*k/n_samples`` argument grows with the transform
    length and loses fp32 precision, which is the dominant error in the result.
    """
    t = torch.arange(n_samples, device=device, dtype=torch.int64).unsqueeze(1)
    k = torch.arange(n_bins, device=device, dtype=torch.int64).unsqueeze(0)
    ang = ((t * k) % n_samples).to(dtype) * (2.0 * math.pi / n_samples)
    sin = torch.sin(ang)
    return torch.cos(ang), (-sin if use_negative_sine else sin)


@register_decomposition([aten._fft_r2c.default])
def _fft_r2c_decomp(self, dim, normalization, onesided):
    """Decompose a real-to-complex FFT into cosine and sine matmuls.

    This is a direct DFT (an O(n_samples^2) matmul), not a fast FFT. Neuron has
    no FFT primitive, so a dense DFT matmul is the practical lowering.
    """
    # Fall back for a multi-axis transform (only a single-axis DFT is modeled
    # here) and for these input dtypes:
    #   float64: this path computes the DFT in float32 (see the float32 cast
    #     below). A float64 input would downcast to float32 and lose precision.
    #     complex128 is a valid StableHLO type, so this is a deliberate choice
    #     not to add a float64 path here, not a type limit.
    #   float16: its output dtype is complex32, which StableHLO does not
    #     support. stablehlo.complex needs an f32 or f64 operand
    #     (HLO_Fp32Or64Tensor; see StablehloOps.td def StableHLO_ComplexOp), so
    #     complex<f16> is not legal. bfloat16 has no complex type, so its output
    #     is complex64 and lowers; bfloat16 stays supported.
    if len(dim) != 1 or self.dtype in (torch.float64, torch.float16):
        return NotImplemented
    # Fall back for a non-float input (an integer or bool is not an FFT input).
    if not self.is_floating_point():
        return NotImplemented
    # dim has length 1. torch.movedim and shape indexing both accept a negative
    # axis, so use dim[0] directly.
    fft_dim = dim[0]
    n_samples = self.shape[fft_dim]
    if n_samples > _FFT_MAX_LENGTH:
        return NotImplemented
    scale = _fft_normalization_scale(normalization, n_samples)
    if scale is None:
        return NotImplemented
    x = torch.movedim(self, fft_dim, -1)
    # Compute the DFT in float32. The twiddle matrix and the length-n reduction
    # lose too much precision in bfloat16. Promote a low-precision input; the
    # complex64 output already matches the promoted result dtype.
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    n_bins = n_samples // 2 + 1 if onesided else n_samples
    cos, nsin = _dft_cos_sin(n_samples, n_bins, x.device, x.dtype, use_negative_sine=True)
    real = torch.matmul(x, cos) * scale
    imag = torch.matmul(x, nsin) * scale
    return torch.movedim(torch.complex(real, imag), -1, fft_dim)


@register_decomposition([aten.expm1])
def expm1_decomp(x):
    """Compute ``exp(x) - 1`` with range-reduced arithmetic.

    Args:
        x (torch.Tensor): Input values.

    Returns:
        torch.Tensor: Elementwise exponential-minus-one values.

    Note:
        The torch-mlir hardware-exponential lowering misses the float32 tolerance, so
        this decomposition uses the eager operation's accurate helper.
    """
    from torch_neuronx.python_ops.torch_mlir.ops.unary import _expm1_accurate

    return _expm1_accurate(x)


def _zero_result(shape, a, b):
    """Build a zero-filled tensor with the standard matmul promoted dtype."""
    return torch.zeros(shape, dtype=torch.promote_types(a.dtype, b.dtype), device=a.device)


# ── Empty-input short-circuits ──────────────────────────────────────
# PyTorch allows empty inputs for matmul ops to return a full tensor
# of zeros. Add a decomposition to related ops to handle this, returning
# NotImplemented if any input is nonempty to fallback to default behavior


@register_decomposition([aten.mm.default])
def mm_empty_shortcut(a, b):
    """Decompose empty-input ``mm`` into a zero-filled result.

    Args:
        a (torch.Tensor): Left matrix.
        b (torch.Tensor): Right matrix.

    Returns:
        torch.Tensor | NotImplemented: Zero matrix with shape
            ``(a.shape[0], b.shape[1])``, or ``NotImplemented`` for nonempty inputs.
    """
    if a.numel() != 0 and b.numel() != 0:
        return NotImplemented
    return _zero_result((a.shape[0], b.shape[1]), a, b)


@register_decomposition([aten.bmm.default])
def bmm_empty_shortcut(a, b):
    """Decompose empty-input ``bmm`` into a zero-filled result.

    Args:
        a (torch.Tensor): Left batch of matrices.
        b (torch.Tensor): Right batch of matrices.

    Returns:
        torch.Tensor | NotImplemented: Zero batch with shape
            ``(a.shape[0], a.shape[1], b.shape[2])``, or ``NotImplemented``
            for nonempty inputs.
    """
    if a.numel() != 0 and b.numel() != 0:
        return NotImplemented
    return _zero_result((a.shape[0], a.shape[1], b.shape[2]), a, b)


@register_decomposition([aten.mv.default])
def mv_empty_shortcut(a, b):
    """Decompose empty-input ``mv`` into a zero-filled result.

    Args:
        a (torch.Tensor): Input matrix.
        b (torch.Tensor): Input vector.

    Returns:
        torch.Tensor | NotImplemented: Zero vector with length ``a.shape[0]``,
            or ``NotImplemented`` for nonempty inputs.
    """
    if a.numel() != 0 and b.numel() != 0:
        return NotImplemented
    return _zero_result((a.shape[0],), a, b)


@register_decomposition([aten.dot.default])
def dot_empty_shortcut(a, b):
    """Decompose empty-input ``dot`` into a scalar zero.

    Args:
        a (torch.Tensor): First input vector.
        b (torch.Tensor): Second input vector.

    Returns:
        torch.Tensor | NotImplemented: Scalar zero, or ``NotImplemented`` for
            nonempty inputs.
    """
    if a.numel() != 0 and b.numel() != 0:
        return NotImplemented
    return _zero_result((), a, b)


@register_decomposition([aten._new_zeros_with_same_feature_meta.default])
def _new_zeros_with_same_feature_meta_decomp(self, other, self_num_batch_dims=0):
    """Decompose ``_new_zeros_with_same_feature_meta`` without batch dims into ``zeros_like``.

    Forward-mode AD (``torch.func.jvp``, ``torch.func.linearize``) uses this op to make
    a zero tangent with the layout of the primal. Torch-MLIR has no lowering for it, so
    a graph that contains it does not compile. Without batch dims, the ATen kernel gives
    zeros with the sizes, strides, dtype and device of ``other``.

    Args:
        self (torch.Tensor): Tangent. Only its batch dims are used.
        other (torch.Tensor): Primal that gives the feature sizes and the options.
        self_num_batch_dims (int): Number of leading batch dims of ``self``.

    Returns:
        torch.Tensor | NotImplemented: Zeros like ``other``, or ``NotImplemented`` if
            ``self`` has batch dims.
    """
    if self_num_batch_dims != 0:
        return NotImplemented
    return torch.zeros_like(other, memory_format=torch.preserve_format)


_NATIVE_FUSED_RMS_NORM = get_decompositions([aten._fused_rms_norm])[aten._fused_rms_norm.default]


@register_decomposition([aten._fused_rms_norm])
def _fused_rms_norm_fallback(input, normalized_shape, weight=None, eps=None):
    """Route RMSNorm to the AwsNeuronRmsNorm custom-call when the kernel can
    express it, otherwise decompose.

    TorchToNeuron only lowers `aten._fused_rms_norm` to the AwsNeuronRmsNorm
    custom-call when it normalizes exactly the last dim, has a real weight, and a
    constant eps. Any other shape -- multi-trailing-dim ``normalized_shape``,
    ``weight=None`` (nn.RMSNorm(elementwise_affine=False)), or ``eps=None``
    (nn.RMSNorm's default) -- is decomposed here by delegating to PyTorch's native
    _fused_rms_norm decomposition; AOTAutograd then differentiates the resulting
    primitives directly.
    """
    if len(normalized_shape) > 1 or weight is None or eps is None:
        return _NATIVE_FUSED_RMS_NORM(input, normalized_shape, weight, eps)
    return NotImplemented


@register_decomposition([aten.ormqr.default])
def ormqr_decomposition(self, input2, input3, left=True, transpose=False):
    """Decompose ``ormqr`` into Householder reconstruction and matrix multiplication.

    Reconstructs ``Q = H_1 ... H_k`` from reflector vectors and ``tau``, then
    multiplies ``op(Q)`` from the requested side. A plain transpose implements
    ``op(Q)`` because Neuron supports only real dtypes here.

    Args:
        self (torch.Tensor): Householder reflector vectors.
        input2 (torch.Tensor): Householder coefficients ``tau``.
        input3 (torch.Tensor): Matrix to multiply by ``op(Q)``.
        left (bool, optional): Multiply from the left. Defaults to ``True``.
        transpose (bool, optional): Transpose ``Q`` before multiplying. Defaults to ``False``.

    Returns:
        torch.Tensor: Product with the reconstructed ``op(Q)``.
    """
    # The plain transpose is wrong for a complex Q, which needs the conjugate transpose.
    # Keep aten.ormqr, so that a complex call fails instead of giving a wrong result.
    if self.is_complex():
        return NotImplemented
    reflectors = self
    tau = input2
    other = input3

    *batch, mn, _k = reflectors.shape
    device = reflectors.device
    dtype = reflectors.dtype

    # Column i of V is the i-th Householder vector: the strictly-lower part of
    # column i of ``reflectors`` with a unit on the diagonal.
    V = torch.tril(reflectors, diagonal=-1) + torch.eye(
        mn, reflectors.shape[-1], dtype=dtype, device=device
    )

    # Accumulate Q = H_1 @ ... @ H_k via rank-1 updates:
    #   Q @ H_i = Q - tau_i (Q v_i) v_i^H
    Q = torch.eye(mn, dtype=dtype, device=device)
    for i in range(tau.shape[-1]):
        v = V[..., :, i]  # (*, mn)
        t = tau[..., i]  # (*,)
        Qv = torch.matmul(Q, v.unsqueeze(-1)).squeeze(-1)  # (*, mn)
        update = Qv.unsqueeze(-1) * v.unsqueeze(-2)  # (*, mn, mn)
        Q = Q - t.reshape(*batch, 1, 1) * update

    opQ = Q.transpose(-2, -1) if transpose else Q
    if left:
        return torch.matmul(opQ, other)
    return torch.matmul(other, opQ)


# ``aten::_thnn_fused_lstm_cell`` is the fused LSTM cell kernel. It has no
# StableHLO lowering and reaches the backend as an opaque ``torch.operator``.
# Express it with the standard elementwise LSTM equations, which lower natively.
# The third output (``workspace``) holds the post-activation gates and is
# consumed by the backward pass; its layout (``cat([i, f, c, o])``) matches
# ATen so the two decompositions stay consistent fwd → bwd.
#
# Upstream's meta (``rnn_cell_checkSizes``) dereferences ``.device`` on the
# bias args unconditionally, so it raises ``AttributeError`` when the biases
# are ``None`` — breaking fake-tensor tracing before the decomposition runs.
# Override it with a bias-agnostic meta (output shapes don't depend on bias).
@_register_fake("aten::_thnn_fused_lstm_cell", override=True)
def _thnn_fused_lstm_cell_fake(input_gates, hidden_gates, cx, input_bias=None, hidden_bias=None):
    return (
        torch.empty_like(cx),
        torch.empty_like(cx),
        input_gates.new_empty(input_gates.shape),
    )


@register_decomposition([aten._thnn_fused_lstm_cell.default])
def thnn_fused_lstm_cell_decomposition(
    input_gates, hidden_gates, cx, input_bias=None, hidden_bias=None
):
    """Decompose the fused LSTM cell into elementwise ops because it lacks StableHLO lowering.

    Args:
        input_gates (torch.Tensor): Input-to-hidden gate preactivations.
        hidden_gates (torch.Tensor): Hidden-to-hidden gate preactivations.
        cx (torch.Tensor): Previous cell state.
        input_bias (torch.Tensor | None, optional): Optional input-gate bias. Defaults to ``None``.
        hidden_bias (torch.Tensor | None, optional): Optional hidden-gate bias. Defaults to
            ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Hidden state, cell state, and
            activated-gate workspace ``cat([i, f, c, o])`` for the backward pass.
    """
    gates = input_gates + hidden_gates
    if input_bias is not None:
        gates = gates + input_bias
    if hidden_bias is not None:
        gates = gates + hidden_bias

    ingate, forgetgate, cellgate, outgate = gates.chunk(4, dim=1)
    ingate = torch.sigmoid(ingate)
    forgetgate = torch.sigmoid(forgetgate)
    cellgate = torch.tanh(cellgate)
    outgate = torch.sigmoid(outgate)

    cy = (forgetgate * cx) + (ingate * cellgate)
    hy = outgate * torch.tanh(cy)
    workspace = torch.cat([ingate, forgetgate, cellgate, outgate], dim=1)
    return hy, cy, workspace


# Backward for the fused LSTM cell. The public ``_thnn_fused_lstm_cell_backward``
# is CompositeImplicitAutograd and decomposes to this ``_impl``, so a single
# decomposition here covers both. ``grad_hy``/``grad_cy`` are optional (either
# may be None). Reads the activated gates back out of ``workspace``.
@register_decomposition([aten._thnn_fused_lstm_cell_backward_impl.default])
def thnn_fused_lstm_cell_backward_impl_decomposition(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    """Decompose the fused LSTM backward implementation into elementwise ops.

    Args:
        grad_hy (torch.Tensor | None): Optional hidden-state gradient.
        grad_cy (torch.Tensor | None): Optional cell-state gradient.
        cx (torch.Tensor): Previous cell state.
        cy (torch.Tensor): Forward cell state.
        workspace (torch.Tensor): Activated gates ``cat([i, f, c, o])``.
        has_bias (bool): Whether to compute the combined gate-bias gradient.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: Combined preactivation
            gate gradient, previous-cell gradient, and optional bias gradient.

    Note:
        The public wrapper sends the combined gate gradient to both gate inputs.
    """
    ingate, forgetgate, cellgate, outgate = workspace.chunk(4, dim=1)
    tanh_cy = torch.tanh(cy)

    d_cy = grad_cy if grad_cy is not None else torch.zeros_like(cy)
    if grad_hy is not None:
        d_cy = d_cy + grad_hy * outgate * (1 - tanh_cy * tanh_cy)

    d_out = grad_hy * tanh_cy if grad_hy is not None else torch.zeros_like(outgate)
    d_in = d_cy * cellgate
    d_forget = d_cy * cx
    d_cell = d_cy * ingate

    # Back through the gate activations (sigmoid for i/f/o, tanh for c).
    gi = d_in * ingate * (1 - ingate)
    gf = d_forget * forgetgate * (1 - forgetgate)
    gc = d_cell * (1 - cellgate * cellgate)
    go = d_out * outgate * (1 - outgate)

    grad_gates = torch.cat([gi, gf, gc, go], dim=1)
    grad_cx = d_cy * forgetgate
    grad_bias = grad_gates.sum(dim=0) if has_bias else None
    return grad_gates, grad_cx, grad_bias


# ── Fused GRU cell (forward + backward) ─────────────────────────────
# Neither ``aten::_thnn_fused_gru_cell`` nor its backward ships a meta / CPU /
# CUDA / composite kernel (only an autograd formula), so they graph-break during
# fake-tensor tracing before ever reaching the backend. Register fakes so Dynamo
# can trace them, plus decompositions into the standard elementwise GRU math,
# which lowers natively. We own the ``workspace`` layout — ``cat([r, z, n, hx,
# h_n])`` (N x 5H) holds everything the backward needs (it receives only
# ``grad_hy`` + ``workspace``) — so the fwd / bwd decompositions just have to
# agree with each other.
@_register_fake("aten::_thnn_fused_gru_cell")
def _thnn_fused_gru_cell_fake(input_gates, hidden_gates, hx, input_bias=None, hidden_bias=None):
    n_batch, hidden = hx.shape[0], hx.shape[-1]
    return hx.new_empty(hx.shape), hx.new_empty((n_batch, 5 * hidden))


@register_decomposition([aten._thnn_fused_gru_cell.default])
def thnn_fused_gru_cell_decomposition(
    input_gates, hidden_gates, hx, input_bias=None, hidden_bias=None
):
    """Decompose a fused GRU cell into elementwise operations.

    Args:
        input_gates (torch.Tensor): Input-to-hidden gate preactivations.
        hidden_gates (torch.Tensor): Hidden-to-hidden gate preactivations.
        hx (torch.Tensor): Previous hidden state.
        input_bias (torch.Tensor | None, optional): Optional input-gate bias. Defaults to ``None``.
        hidden_bias (torch.Tensor | None, optional): Optional hidden-gate bias. Defaults to
            ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Hidden state and workspace
            ``cat([r, z, n, hx, h_n])`` in PyTorch's reset-update-new gate order.
    """
    ig = input_gates + input_bias if input_bias is not None else input_gates
    hg = hidden_gates + hidden_bias if hidden_bias is not None else hidden_gates

    i_r, i_z, i_n = ig.chunk(3, dim=1)
    h_r, h_z, h_n = hg.chunk(3, dim=1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)

    hy = (1 - z) * n + z * hx
    workspace = torch.cat([r, z, n, hx, h_n], dim=1)
    return hy, workspace


@_register_fake("aten::_thnn_fused_gru_cell_backward")
def _thnn_fused_gru_cell_backward_fake(grad_hy, workspace, has_bias):
    n_batch, hidden = grad_hy.shape[0], grad_hy.shape[-1]
    grad_input_gates = grad_hy.new_empty((n_batch, 3 * hidden))
    grad_hidden_gates = grad_hy.new_empty((n_batch, 3 * hidden))
    grad_hx = grad_hy.new_empty((n_batch, hidden))
    grad_input_bias = grad_hy.new_empty((3 * hidden,)) if has_bias else None
    grad_hidden_bias = grad_hy.new_empty((3 * hidden,)) if has_bias else None
    return grad_input_gates, grad_hidden_gates, grad_hx, grad_input_bias, grad_hidden_bias


@register_decomposition([aten._thnn_fused_gru_cell_backward.default])
def thnn_fused_gru_cell_backward_decomposition(grad_hy, workspace, has_bias):
    """Decompose fused GRU cell backward into elementwise operations.

    Args:
        grad_hy (torch.Tensor): Hidden-state gradient.
        workspace (torch.Tensor): Forward state ``cat([r, z, n, hx, h_n])``.
        has_bias (bool): Whether to compute gate-bias gradients.

    Returns:
        tuple: Input-gate, hidden-gate, and hidden-state gradients followed by the
            optional input and hidden bias gradients.
    """
    r, z, n, hx, h_n = workspace.chunk(5, dim=1)

    d_z = grad_hy * (hx - n)  # from hy = (1 - z) n + z hx
    d_n = grad_hy * (1 - z)
    grad_hx = grad_hy * z

    g_n = d_n * (1 - n * n)  # through tanh
    d_r = g_n * h_n
    g_z = d_z * z * (1 - z)  # through sigmoid
    g_r = d_r * r * (1 - r)  # through sigmoid

    # h_n only enters via r * h_n, so the new-gate hidden grad picks up an r.
    grad_input_gates = torch.cat([g_r, g_z, g_n], dim=1)
    grad_hidden_gates = torch.cat([g_r, g_z, g_n * r], dim=1)
    grad_input_bias = grad_input_gates.sum(dim=0) if has_bias else None
    grad_hidden_bias = grad_hidden_gates.sum(dim=0) if has_bias else None
    return grad_input_gates, grad_hidden_gates, grad_hx, grad_input_bias, grad_hidden_bias


# ── Fused Adam/AdamW tensor_lr overloads ────────────────────────────────────
#
# PyTorch's _meta_registrations.py registers meta kernels for
# ``_fused_adam_.default`` and ``_fused_adamw_.default`` (float lr), but omits
# the ``tensor_lr`` overloads introduced in 2.13 where ``lr`` is a 0-d tensor
# instead of a float.  Without a fake impl the fallback path tries to run the
# op against meta tensors and crashes with:
#   NotImplementedError: aten::_fused_adamw_.tensor_lr: attempted to run this
#   operator with Meta tensors, but there was no fake impl or Meta kernel
#   registered.
# Both overloads are in-place (return ()) so the fake impl is a no-op.


@_register_fake("aten::_fused_adamw_.tensor_lr")
def _fused_adamw_tensor_lr_fake(
    self,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    *,
    lr,
    beta1,
    beta2,
    weight_decay,
    eps,
    amsgrad,
    maximize,
    grad_scale=None,
    found_inf=None,
):
    pass  # in-place, returns ()


@_register_fake("aten::_fused_adam_.tensor_lr")
def _fused_adam_tensor_lr_fake(
    self,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    *,
    lr,
    beta1,
    beta2,
    weight_decay,
    eps,
    amsgrad,
    maximize,
    grad_scale=None,
    found_inf=None,
):
    pass  # in-place, returns ()


# ── Matrix exponential ──────────────────────────────────────────────
#
# ``aten::linalg_matrix_exp`` has no StableHLO lowering and reaches the backend
# as an opaque ``torch.operator`` that fails to legalize. PyTorch's reference is
# scaling-and-squaring with an adaptive Padé degree — but that involves (a) a
# matrix solve/inverse (no Neuron lowering) and (b) degree/step selection driven
# by ‖A‖, i.e. data-dependent control flow that graph-breaks under torch.compile.
#
# We instead use scaling-and-squaring with a fixed-order Taylor series and no
# solve, made compile-safe by turning the one data-dependent quantity — the
# per-matrix squaring count ``s`` — into a static loop with a per-batch mask:
#
#   Identity:  e^A = ( e^{A / 2^s} )^{2^s}
#
#   1. s = ceil(log2(max(‖A‖_F, 1))), clamped to [0, S_MAX], computed PER batch
#      element as a tensor (reductions + log2 + ceil — no .item(), no branching).
#      This scales A down so ‖A / 2^s‖ ≲ 1, where the Taylor series converges
#      fast. Over-estimating the norm (Frobenius ≥ spectral) only adds squarings,
#      never hurts accuracy, since the identity holds for any s.
#   2. R = Σ_{k=0}^{ORDER} B^k / k!   with B = A / 2^s   (matmul + add only).
#   3. Square S_MAX times, but make step i a no-op for batches that need fewer:
#         R = R + (i < s) · (R @ R - R)
#      so element b ends up squared exactly s_b times. Fully static: the loop
#      trip count is the constant S_MAX; ``s`` only gates via an elementwise mask.
#
# Everything lowers natively (matmul, add, mul, sum, sqrt, log2, ceil, clamp,
# exp2, comparison) and the whole thing is differentiable, so autograd for
# matrix_exp comes for free. ORDER=10 / S_MAX=18 tracks the CPU kernel to
# ≤1e-10 relative error across spectral scales up to ~300 (norms up to 2^18).
# The ``.out`` overload rides along via functionalization → default.
#
# Cost note: this always runs S_MAX squarings rather than exactly s. For the
# small matrices matrix_exp targets that is negligible; a fori_loop NKI
# kernel could do exactly s squarings if this ever needs to be tightened.
@register_decomposition([aten.linalg_matrix_exp.default])
def linalg_matrix_exp_decomposition(a, taylor_order: int = 10, s_max: int = 18):
    """Decompose ``matrix_exp`` into fixed-order Taylor scaling-and-squaring for StableHLO.

    Args:
        a (torch.Tensor): Square matrix or batch of square matrices.
        taylor_order (int, optional): Taylor-series order. Defaults to ``10``.
        s_max (int, optional): Maximum masked squaring steps. Defaults to ``18``.

    Returns:
        torch.Tensor: Matrix exponential with the same shape as ``a``.

    Note:
        Per-batch masks avoid data-dependent control flow and matrix solves.
    """
    *batch, n, _ = a.shape
    eye = torch.eye(n, dtype=a.dtype, device=a.device)  # broadcasts over batch

    # Per-batch squaring count from the Frobenius norm (upper-bounds spectral).
    fro = torch.sqrt((a * a).sum(dim=(-2, -1)))  # (*batch,)
    s = torch.ceil(torch.log2(fro.clamp_min(1.0))).clamp(0, s_max)  # (*batch,)
    B = a * torch.exp2(-s).reshape(*batch, 1, 1)

    # Taylor series R = Σ B^k / k! for the scaled matrix.
    term = eye.expand_as(a)  # B^0 / 0! = I
    R = term
    for k in range(1, taylor_order + 1):
        term = torch.matmul(term, B) / k
        R = R + term

    # Undo the scaling: square s times, masking out steps a batch doesn't need.
    for i in range(s_max):
        mask = (i < s).to(a.dtype).reshape(*batch, 1, 1)
        R = R + mask * (torch.matmul(R, R) - R)
    return R


_TRIANGULAR_SOLVE_NKI_BLOCK_SIZE = 128
_TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE = 512


def _solve_triangular_nki_block(a, b, *, upper):
    """Solve one unit-triangular block that fits the NKI partition dimension."""
    batch_shape = a.shape[:-2]
    batch = math.prod(batch_shape)
    n = a.shape[-1]
    rhs_columns = b.shape[-1]
    if batch == 0 or rhs_columns == 0:
        return b.clone()

    matrix = a.reshape(batch * n, n).contiguous()
    lnc = int(get_logical_neuron_cores())
    if rhs_columns > _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE:
        # Move wide RHS tiles into the batch to keep one NKI call.
        tiles = math.ceil(rhs_columns / _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE)
        padded_columns = tiles * _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE
        matrix = (
            a.unsqueeze(-3)
            .expand(*batch_shape, tiles, n, n)
            .reshape(batch * tiles * n, n)
            .contiguous()
        )
        rhs = (
            F.pad(b, (0, padded_columns - rhs_columns))
            .reshape(*batch_shape, n, tiles, _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE)
            .transpose(-3, -2)
            .reshape(batch * tiles * n, _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE)
            .contiguous()
        )
        result = wrapped_triangular_solve_batched_nki[(lnc,)](
            matrix,
            rhs,
            int(bool(upper)),
            lnc,
        )
        return (
            result.reshape(*batch_shape, tiles, n, _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE)
            .transpose(-3, -2)
            .reshape(*batch_shape, n, padded_columns)[..., :rhs_columns]
        )

    result_tiles = []
    for start in range(0, rhs_columns, _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE):
        end = min(rhs_columns, start + _TRIANGULAR_SOLVE_NKI_RHS_TILE_SIZE)
        rhs = b[..., start:end].reshape(batch * n, end - start).contiguous()
        result = wrapped_triangular_solve_batched_nki[(lnc,)](
            matrix,
            rhs,
            int(bool(upper)),
            lnc,
        )
        result_tiles.append(result.reshape(*batch_shape, n, end - start))
    return torch.cat(result_tiles, dim=-1)


def _solve_triangular_nki_blocked(a, b, *, upper):
    """Solve a normalized unit-triangular system using exact NKI block solves."""
    n = a.shape[-1]
    if n == 0:
        return b.clone()

    if upper:
        solution = None
        for end in range(n, 0, -_TRIANGULAR_SOLVE_NKI_BLOCK_SIZE):
            start = max(0, end - _TRIANGULAR_SOLVE_NKI_BLOCK_SIZE)
            block_rhs = b[..., start:end, :]
            if solution is not None:
                block_rhs = block_rhs - torch.matmul(a[..., start:end, end:], solution)
            block_solution = _solve_triangular_nki_block(
                a[..., start:end, start:end],
                block_rhs,
                upper=True,
            )
            solution = (
                block_solution
                if solution is None
                else torch.cat((block_solution, solution), dim=-2)
            )
        return solution

    solution = None
    for start in range(0, n, _TRIANGULAR_SOLVE_NKI_BLOCK_SIZE):
        end = min(n, start + _TRIANGULAR_SOLVE_NKI_BLOCK_SIZE)
        block_rhs = b[..., start:end, :]
        if solution is not None:
            block_rhs = block_rhs - torch.matmul(a[..., start:end, :start], solution)
        block_solution = _solve_triangular_nki_block(
            a[..., start:end, start:end],
            block_rhs,
            upper=False,
        )
        solution = (
            block_solution if solution is None else torch.cat((solution, block_solution), dim=-2)
        )
    return solution


@register_decomposition([aten.linalg_solve_triangular.default])
def linalg_solve_triangular_decomposition(a, b, *, upper, left=True, unitriangular=False):
    """Solve a triangular linear system.

    Args:
        a (torch.Tensor): Batched square triangular coefficient matrices.
        b (torch.Tensor): Batched right-hand sides.
        upper (bool): Whether ``a`` is upper triangular.
        left (bool, optional): Whether to solve ``a @ x = b`` instead of ``x @ a = b``.
            Defaults to ``True``.
        unitriangular (bool, optional): Whether to treat the diagonal as ones. Defaults to
            ``False``.

    Returns:
        torch.Tensor: Solution with the broadcast batch shape of ``a`` and ``b``.

    Note:
        Floating-point inputs use float32 blocked NKI solves and restore the input dtype;
        right-sided systems are solved by transposing both operands.
    """
    b = b.to(a.dtype)
    if not left:
        x_t = linalg_solve_triangular_decomposition(
            a.transpose(-1, -2),
            b.transpose(-1, -2),
            upper=not upper,
            left=True,
            unitriangular=unitriangular,
        )
        return x_t.transpose(-1, -2)

    n = a.shape[-1]
    if a.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        output_dtype = a.dtype
        output_rows = n
        rhs_columns = b.shape[-1]
        a = a.to(torch.float32)
        b = b.to(torch.float32)
        if not unitriangular:
            diagonal = torch.diagonal(a, dim1=-2, dim2=-1)
            a = a / diagonal.unsqueeze(-1)
            b = b / diagonal.unsqueeze(-1)
        batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = torch.broadcast_to(a, (*batch_shape, n, n))
        b = torch.broadcast_to(b, (*batch_shape, n, rhs_columns))
        if n > _TRIANGULAR_SOLVE_NKI_BLOCK_SIZE:
            pad = (-n) % _TRIANGULAR_SOLVE_NKI_BLOCK_SIZE
            if pad:
                a = F.pad(a, (0, pad, 0, pad))
                b = F.pad(b, (0, 0, 0, pad))
        return _solve_triangular_nki_blocked(
            a,
            b,
            upper=upper,
        )[..., :output_rows, :].to(output_dtype)

    device = a.device
    dtype = a.dtype
    eye = torch.eye(n, dtype=dtype, device=device)

    if unitriangular:
        u = a
        d_inv_b = b
    else:
        d_inv = torch.reciprocal(torch.diagonal(a, dim1=-2, dim2=-1))
        u = a * d_inv.unsqueeze(-1)
        d_inv_b = d_inv.unsqueeze(-1) * b

    ones = torch.ones(n, n, dtype=torch.bool, device=device)
    strict_keep = ones.triu(1) if upper else ones.tril(-1)
    u = torch.where(strict_keep, u, eye)

    n_mat = eye - u
    num_squarings = math.ceil(math.log2(max(n, 2)))
    u_inv = eye.expand_as(u)
    p = n_mat
    for _ in range(num_squarings):
        u_inv = torch.matmul(u_inv, eye + p)
        p = torch.matmul(p, p)

    return torch.matmul(u_inv, d_inv_b)


# ``aten::_stack`` is the internal variant of ``stack`` (it assumes all inputs
# already share a shape). Unlike ``aten::stack`` it ships no meta kernel, so
# Dynamo can't trace it and it reaches the backend as an opaque ``torch.operator``
# that fails to legalize. Give it (and its .out overload) a fake impl and a
# decomposition to plain ``torch.stack``, which lowers natively.
@_register_fake("aten::_stack")
def _stack_fake(tensors, dim=0):
    return torch.stack([torch.empty_like(t) for t in tensors], dim)


@_register_fake("aten::_stack.out")
def _stack_out_fake(tensors, dim=0, *, out):
    return out


@register_decomposition([aten._stack.default])
def stack_decomposition(tensors, dim=0):
    """Decompose internal ``_stack`` into ``torch.stack``.

    Args:
        tensors (Sequence[torch.Tensor]): Tensors with matching shapes to stack.
        dim (int, optional): Dimension along which to stack. Defaults to ``0``.

    Returns:
        torch.Tensor: Input tensors stacked along ``dim``.
    """
    return torch.stack(tensors, dim)


@register_decomposition([aten.range.default, aten.range.step])
def range_decomposition(
    start,
    end,
    step=1,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    """Decompose inclusive ``torch.range`` into ``arange`` arithmetic.

    Args:
        start (Number): Inclusive range start.
        end (Number): Inclusive range end.
        step (Number, optional): Distance between values. Defaults to ``1``.
        dtype (torch.dtype | None, optional): Optional output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout placeholder. Defaults to ``None``.
        device (torch.device | None, optional): Optional output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory placeholder. Defaults to ``None``.

    Returns:
        torch.Tensor: Values from ``start`` through ``end``, inclusive.

    Note:
        The output length is ``int((end - start) / step) + 1``. Computation uses
        ``float32`` when ``dtype`` is ``None``.
    """
    n = int((end - start) / step) + 1
    idx = torch.arange(n, device=device, dtype=torch.float32)
    out = start + idx * step
    if dtype is not None:
        out = out.to(dtype)
    return out


@_register_fake("aten::mm.dtype_out")
def _mm_dtype_out_fake(self, mat2, out_dtype, *, out):
    return out


@register_decomposition([aten.mm.dtype])
def mm_dtype(self, mat2, out_dtype):
    """Decompose ``mm.dtype`` into casts followed by ``mm``.

    Args:
        self (torch.Tensor): Left matrix.
        mat2 (torch.Tensor): Right matrix.
        out_dtype (torch.dtype): Dtype to which both inputs are cast.

    Returns:
        torch.Tensor: Matrix product computed in ``out_dtype``.
    """
    return torch.mm(self.to(out_dtype), mat2.to(out_dtype))


def _norm_to_vector_norm(self, p, dim, keepdim, dtype=None):
    """Shared math for torch.norm overloads, forwarding to vector_norm.

    torch.norm with a scalar p (or p=None → 2-norm / Frobenius) is the vector
    p-norm over the given dims; we reuse linalg_vector_norm, which already has a
    Neuron-lowering decomposition. p="fro" → 2-norm; "nuc" is unsupported here.
    """
    if isinstance(p, str):
        if p == "fro":
            ord_val = 2.0
        else:  # "nuc" needs SVD — not supported
            return NotImplemented
    else:
        ord_val = 2.0 if p is None else float(p)
    return torch.linalg.vector_norm(self, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


@register_decomposition([aten.norm.ScalarOpt_dim])
def norm_scalaropt_dim(self, p, dim, keepdim=False):
    """Decompose ``norm.ScalarOpt_dim`` into ``linalg.vector_norm``.

    Args:
        self (torch.Tensor): Input tensor.
        p (Number | str | None): Norm order; ``None`` and ``"fro"`` select order two.
        dim (int | Sequence[int]): Dimension or dimensions to reduce.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.

    Returns:
        torch.Tensor | NotImplemented: Vector norm, or ``NotImplemented`` for
            the unsupported nuclear norm.
    """
    return _norm_to_vector_norm(self, p, dim, keepdim)


@register_decomposition([aten.norm.ScalarOpt_dim_dtype])
def norm_scalaropt_dim_dtype(self, p, dim, keepdim, dtype):
    """Decompose dtype-aware ``norm.ScalarOpt_dim`` into ``linalg.vector_norm``.

    Args:
        self (torch.Tensor): Input tensor.
        p (Number | str | None): Norm order; ``None`` and ``"fro"`` select order two.
        dim (int | Sequence[int]): Dimension or dimensions to reduce.
        keepdim (bool): Whether to preserve reduced dimensions.
        dtype (torch.dtype): Dtype used to compute the norm.

    Returns:
        torch.Tensor | NotImplemented: Vector norm computed with ``dtype``, or
            ``NotImplemented`` for the unsupported nuclear norm.
    """
    return _norm_to_vector_norm(self, p, dim, keepdim, dtype=dtype)


@register_decomposition([aten.sum.default, aten.sum.dim_IntList])
def sum_decomposition(x, dim=None, keepdim=False, *, dtype=None):
    """Accumulate ``sum`` in PyTorch's computation dtype (fp32 for bf16/fp16 results).

    Args:
        x (torch.Tensor): Input tensor.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.
        dtype (torch.dtype, optional): Result dtype. Defaults to ``x.dtype``.

    Returns:
        torch.Tensor | NotImplemented: Sum in the result dtype, or ``NotImplemented``
            unless the result dtype is bfloat16 or float16.
    """
    out_dtype = dtype or x.dtype
    if out_dtype not in (torch.bfloat16, torch.float16):
        return NotImplemented
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return NotImplemented
    return torch.sum(x.to(out_dtype), dim, keepdim, dtype=acc_dtype).to(out_dtype)


@register_decomposition([aten.var.correction])
def var_correction_decomposition(x, dim=None, *, correction=None, keepdim=False):
    """Compute low-precision ``var.correction`` in its computation dtype.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        correction (Number | None, optional): Difference between sample size and degrees of
            freedom. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.

    Returns:
        torch.Tensor | NotImplemented: Variance in the input dtype, or ``NotImplemented``
            when the input dtype is already its computation dtype.
    """
    out_dtype = x.dtype
    if out_dtype not in (torch.bfloat16, torch.float16):
        return NotImplemented
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return NotImplemented
    return torch.var(x.to(acc_dtype), dim, correction=correction, keepdim=keepdim).to(out_dtype)


@register_decomposition([aten.var_mean.correction])
def var_mean_correction_decomposition(x, dim=None, *, correction=None, keepdim=False):
    """Compute low-precision ``var_mean.correction`` in its computation dtype.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        correction (Number | None, optional): Difference between sample size and degrees of
            freedom. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Variance and mean in the input
            dtype, or ``NotImplemented`` when the input dtype is already its computation dtype.
    """
    out_dtype = x.dtype
    if out_dtype not in (torch.bfloat16, torch.float16):
        return NotImplemented
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return NotImplemented
    variance, mean = torch.var_mean(x.to(acc_dtype), dim, correction=correction, keepdim=keepdim)
    return variance.to(out_dtype), mean.to(out_dtype)


@register_decomposition([aten.std.correction])
def std_correction_decomposition(x, dim=None, *, correction=None, keepdim=False):
    """Compute low-precision ``std.correction`` in its computation dtype.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        correction (Number | None, optional): Difference between sample size and degrees of
            freedom. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.

    Returns:
        torch.Tensor | NotImplemented: Standard deviation in the input dtype, or
            ``NotImplemented`` when the input dtype is already its computation dtype.
    """
    out_dtype = x.dtype
    if out_dtype not in (torch.bfloat16, torch.float16):
        return NotImplemented
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return NotImplemented
    return torch.std(x.to(acc_dtype), dim, correction=correction, keepdim=keepdim).to(out_dtype)


@register_decomposition([aten.mean.default, aten.mean.dim])
def mean_decomposition(x, dim=None, keepdim=False, *, dtype=None):
    """Accumulate ``mean`` in PyTorch's computation dtype.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.
        dtype (torch.dtype, optional): Result dtype. Defaults to ``x.dtype``.

    Returns:
        torch.Tensor | NotImplemented: Mean in the result dtype, or ``NotImplemented``
            unless the result dtype is bfloat16 or float16.
    """
    out_dtype = dtype or x.dtype
    if out_dtype not in (torch.bfloat16, torch.float16):
        return NotImplemented
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return NotImplemented
    return torch.mean(x.to(out_dtype), dim, keepdim, dtype=acc_dtype).to(out_dtype)


@register_decomposition([aten.mse_loss.default])
def mse_loss_decomposition(x, target, reduction=1):
    """Compute low-precision mean MSE loss in its computation dtype.

    Args:
        x (torch.Tensor): Predicted values.
        target (torch.Tensor): Target values.
        reduction (int, optional): Reduction mode. Defaults to one for mean.

    Returns:
        torch.Tensor | NotImplemented: Mean loss in the promoted result dtype, or
            ``NotImplemented`` for other dtypes and reduction modes.
    """
    out_dtype = torch.result_type(x, target)
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype or reduction != 1:
        return NotImplemented
    return aten.mse_loss.default(x.to(acc_dtype), target.to(acc_dtype), reduction).to(out_dtype)


def _normalization_stats_dtype(input, weight, bias):
    """Return the ATen statistics dtype for a valid normalization dtype combination."""
    acc_dtype = torch._prims_common.get_computation_dtype(input.dtype)
    parameters = [value for value in (weight, bias) if value is not None]
    if not parameters:
        return input.dtype
    parameter_dtype = parameters[0].dtype
    if parameter_dtype not in (input.dtype, acc_dtype) or any(
        value.dtype != parameter_dtype for value in parameters[1:]
    ):
        return None
    return parameter_dtype


@register_decomposition([aten.native_layer_norm.default])
def native_layer_norm_wide_decomposition(input, normalized_shape, weight, bias, eps):
    """Compute low-precision native layer normalization in its computation dtype.

    Args:
        input (torch.Tensor): Input tensor.
        normalized_shape (Sequence[int]): Dimensions normalized by layer normalization.
        weight (torch.Tensor | None): Optional scale.
        bias (torch.Tensor | None): Optional bias.
        eps (float): Value added to the variance for numerical stability.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | NotImplemented: Output in the input
            dtype and statistics in the affine dtype, or ``NotImplemented`` when no promotion
            is needed or the affine dtypes are incompatible.
    """
    out_dtype = input.dtype
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    stats_dtype = _normalization_stats_dtype(input, weight, bias)
    if acc_dtype == out_dtype or stats_dtype is None:
        return NotImplemented

    wide_weight = None if weight is None else weight.to(acc_dtype)
    wide_bias = None if bias is None else bias.to(acc_dtype)
    output, mean, rstd = aten.native_layer_norm.default(
        input.to(acc_dtype), normalized_shape, wide_weight, wide_bias, eps
    )
    return output.to(out_dtype), mean.to(stats_dtype), rstd.to(stats_dtype)


@register_decomposition([aten.native_group_norm.default])
def native_group_norm_wide_decomposition(input, weight, bias, n, c, hxw, group, eps):
    """Compute low-precision native group normalization in its computation dtype.

    Args:
        input (torch.Tensor): Input tensor.
        weight (torch.Tensor | None): Optional per-channel scale.
        bias (torch.Tensor | None): Optional per-channel bias.
        n (int): Batch size.
        c (int): Channel count.
        hxw (int): Product of spatial dimensions.
        group (int): Group count.
        eps (float): Value added to the variance for numerical stability.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | NotImplemented: Output in the input
            dtype and statistics in the affine dtype, or ``NotImplemented`` when no promotion
            is needed or the affine dtypes are incompatible.
    """
    out_dtype = input.dtype
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    stats_dtype = _normalization_stats_dtype(input, weight, bias)
    if acc_dtype == out_dtype or stats_dtype is None:
        return NotImplemented

    wide_weight = None if weight is None else weight.to(acc_dtype)
    wide_bias = None if bias is None else bias.to(acc_dtype)
    output, mean, rstd = aten.native_group_norm.default(
        input.to(acc_dtype), wide_weight, wide_bias, n, c, hxw, group, eps
    )
    return output.to(out_dtype), mean.to(stats_dtype), rstd.to(stats_dtype)


_native_group_norm_backward_base_decomposition = neuron_decompositions.pop(
    aten.native_group_norm_backward.default
)


@register_decomposition([aten.native_group_norm_backward.default])
def native_group_norm_backward_wide_decomposition(
    grad_out, input, mean, rstd, weight, n, c, hxw, group, output_mask
):
    """Compute low-precision native group normalization gradients in the computation dtype.

    Args:
        grad_out (torch.Tensor): Gradient of the forward output.
        input (torch.Tensor): Forward input.
        mean (torch.Tensor): Saved group means.
        rstd (torch.Tensor): Saved reciprocal standard deviations.
        weight (torch.Tensor | None): Optional per-channel scale.
        n (int): Batch size.
        c (int): Channel count.
        hxw (int): Product of spatial dimensions.
        group (int): Group count.
        output_mask (Sequence[bool]): Gradients to compute.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | NotImplemented:
            Requested activation and parameter gradients in their ATen dtypes, or
            ``NotImplemented`` for incompatible low-precision inputs. Inputs that need no
            promotion use the existing decomposition unchanged.
    """
    out_dtype = input.dtype
    acc_dtype = torch._prims_common.get_computation_dtype(out_dtype)
    if acc_dtype == out_dtype:
        return _native_group_norm_backward_base_decomposition(
            grad_out, input, mean, rstd, weight, n, c, hxw, group, output_mask
        )

    parameter_dtype = weight.dtype if weight is not None else mean.dtype
    if (
        parameter_dtype not in (out_dtype, acc_dtype)
        or mean.dtype != parameter_dtype
        or rstd.dtype != parameter_dtype
    ):
        return NotImplemented

    wide_weight = None if weight is None else weight.to(acc_dtype)
    grad_input, grad_weight, grad_bias = _native_group_norm_backward_base_decomposition(
        grad_out.to(acc_dtype),
        input.to(acc_dtype),
        mean.to(acc_dtype),
        rstd.to(acc_dtype),
        wide_weight,
        n,
        c,
        hxw,
        group,
        output_mask,
    )
    return (
        None if grad_input is None else grad_input.to(out_dtype),
        None if grad_weight is None else grad_weight.to(parameter_dtype),
        None if grad_bias is None else grad_bias.to(parameter_dtype),
    )


def _clamp_promoted_dtype(self_dtype, *bounds):
    """PyTorch clamp type promotion: a float scalar bound promotes an integer
    input to the default float dtype, but leaves a float input unchanged."""
    dt = self_dtype
    for b in bounds:
        if b is not None:
            dt = torch.result_type(torch.empty((), dtype=dt), b)
    return dt


@register_decomposition([aten.special_erfcx.default])
def special_erfcx_decomp(self):
    """Approximate the scaled complementary error function piecewise.

    Args:
        self (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Values from the direct or asymptotic expression.

    Note:
        Uses ``exp(x**2) * erfc(x)`` for ``abs(x) <= 3`` and a four-correction-term
        asymptotic expression above that threshold. Negative inputs use
        ``2 * exp(x**2) - erfcx(|x|)``.
    """
    ax = torch.abs(self)
    ax2 = ax * ax
    exact = torch.exp(ax2) * torch.erfc(ax)
    inv = 1.0 / (ax * math.sqrt(math.pi))
    asymp = inv * (
        1.0
        - 1.0 / (2 * ax2)
        + 3.0 / (4 * ax2 * ax2)
        - 15.0 / (8 * ax2 * ax2 * ax2)
        + 105.0 / (16 * ax2 * ax2 * ax2 * ax2)
    )
    erfcx_abs = torch.where(ax > 3.0, asymp, exact)
    return torch.where(self < 0.0, 2.0 * torch.exp(ax2) - erfcx_abs, erfcx_abs)


@register_decomposition([aten.mvlgamma.default])
def mvlgamma_decomp(self, p):
    """Decompose ``mvlgamma`` into an explicit sum of ``lgamma`` terms.

    Args:
        self (torch.Tensor): Input tensor.
        p (int): Dimension of the multivariate gamma function.

    Returns:
        torch.Tensor: Multivariate log-gamma values.
    """
    acc = sum(torch.lgamma(self - i * 0.5) for i in range(p))
    return acc + (p * (p - 1) / 4.0) * math.log(math.pi)


@register_decomposition([aten.special_zeta.self_scalar, aten.special_zeta.other_scalar])
def special_zeta_scalar_decomp(self, other):
    """Decompose scalar ``special_zeta`` overloads through the tensor overload.

    Expands the scalar operand to the tensor operand's shape because the tensor
    lowering emits a non-broadcast ``chlo.zeta`` operation.

    Args:
        self (torch.Tensor | Number): First operand, scalar for ``other_scalar``.
        other (torch.Tensor | Number): Second operand, scalar for ``self_scalar``.

    Returns:
        torch.Tensor: Zeta values from the broadcast tensor overload.
    """
    if not isinstance(self, torch.Tensor):
        self = torch.full_like(other, self)
    else:
        other = torch.full_like(self, other)
    return aten.special_zeta.default(self, other)


@register_decomposition([aten.clamp.default])
def clamp_decomp(self, min=None, max=None):
    """Decompose scalar-bounded ``clamp`` into maximum and minimum operations.

    Args:
        self (torch.Tensor): Input tensor.
        min (Number | None, optional): Optional lower bound. Defaults to ``None``.
        max (Number | None, optional): Optional upper bound. Defaults to ``None``.

    Returns:
        torch.Tensor: ``self`` unchanged when both bounds are ``None``; otherwise,
            clamped values using PyTorch-compatible dtype promotion.
    """
    dt = _clamp_promoted_dtype(self.dtype, min, max)
    out = self.to(dt) if dt != self.dtype else self
    if min is not None:
        out = torch.maximum(out, torch.full((), min, dtype=dt, device=self.device))
    if max is not None:
        out = torch.minimum(out, torch.full((), max, dtype=dt, device=self.device))
    return out


# stablehlo.abs rejects unsigned integers, and abs is the identity for them. On Neuron,
# abs of the int8 or int16 minimum saturates, but the CPU wraps it back to the minimum.
@register_decomposition([aten.abs.default])
def abs_narrow_int_decomp(self):
    """Fix ``abs`` for unsigned and narrow signed ints. Other dtypes use the default lowering."""
    # bool is not signed, but abs rejects bool. Keep that error.
    if self.dtype != torch.bool and not self.dtype.is_signed:
        return self.clone()
    if self.dtype in (torch.int8, torch.int16):
        return _wrap_int(torch.abs(self.to(torch.int32)), self.dtype).to(self.dtype)
    return NotImplemented


def _clamp_tensor(self, min=None, max=None):
    bounds = [b for b in (min, max) if b is not None]
    _, dt = torch._prims_common.elementwise_dtypes(
        self,
        *bounds,
        type_promotion_kind=torch._prims_common.ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    )
    x = self.to(dt)
    bounds = [b.to(dt) for b in bounds]
    out = x
    if min is not None:
        out = torch.maximum(out, bounds[0])
    if max is not None:
        out = torch.minimum(out, bounds[-1])
    if dt.is_floating_point:
        # A NaN in self or in a bound gives NaN, as on the CPU. Set it explicitly,
        # because maximum and minimum on Neuron do not propagate NaN.
        nan = torch.isnan(x)
        for b in bounds:
            nan = nan | torch.isnan(b)
        out = torch.where(nan, torch.full((), float("nan"), dtype=dt, device=out.device), out)
    return out


# The torch-mlir clamp.Tensor lowering fails when a bound broadcasts self to a larger
# shape, or when an integer self has a float bound.
@register_decomposition([aten.clamp.Tensor])
def clamp_tensor_decomp(self, min=None, max=None):
    """Decompose tensor-bounded ``clamp`` into broadcast maximum and minimum operations."""
    return _clamp_tensor(self, min, max)


@register_decomposition([aten.clamp_min.Tensor])
def clamp_min_tensor_decomp(self, min):
    """Decompose tensor-bounded ``clamp_min`` into a broadcast maximum."""
    return _clamp_tensor(self, min=min)


@register_decomposition([aten.clamp_max.Tensor])
def clamp_max_tensor_decomp(self, max):
    """Decompose tensor-bounded ``clamp_max`` into a broadcast minimum."""
    return _clamp_tensor(self, max=max)


# gcd's Euclidean recurrence is iterative; torch-mlir can't lower a data-dependent
# loop. For fixed-width ints the worst case (consecutive Fibonacci inputs) terminates
# in a bounded number of steps, so unroll a fixed count of elementwise ops. Step counts
# are the Fibonacci-overflow depth per width, rounded up.
_GCD_ITERS = {torch.uint8: 16, torch.int8: 16, torch.int16: 32, torch.int32: 64, torch.int64: 96}


def _gcd_unrolled(a, b, n_iter):
    a = torch.abs(a)
    b = torch.abs(b)
    for _ in range(n_iter):
        nz = b != 0
        safe = torch.where(nz, b, torch.ones_like(b))
        r = torch.where(nz, torch.remainder(a, safe), torch.zeros_like(b))
        a = torch.where(nz, b, a)
        b = r
    return a


_NARROW_INTS = (torch.uint8, torch.int8, torch.int16)


def _wrap_int(x, dtype):
    """Wrap ``x`` to the range of the narrow ``dtype``. A narrowing cast saturates on Neuron."""
    bits = torch.iinfo(dtype).bits
    x = x & ((1 << bits) - 1)
    if dtype.is_signed:
        x = torch.where(x >= (1 << (bits - 1)), x - (1 << bits), x)
    return x


def _gcd_narrow(a, b, dtype):
    # Match the CPU calc_gcd in int32. It takes abs in the narrow dtype, so abs(min) stays
    # negative, and it uses the C remainder. For example, gcd(-127, -128) is -1 in int8.
    a = _wrap_int(torch.abs(a.to(torch.int32)), dtype)
    b = _wrap_int(torch.abs(b.to(torch.int32)), dtype)
    for _ in range(_GCD_ITERS[dtype]):
        nz = a != 0
        safe = torch.where(nz, a, torch.ones_like(a))
        r = torch.where(nz, torch.fmod(b, safe), torch.zeros_like(a))
        b = torch.where(nz, a, b)
        a = r
    return b


@register_decomposition([aten.gcd.default])
def gcd_decomp(self, other):
    """Decompose ``gcd`` into a fixed-count unrolled Euclidean algorithm.

    The operands are promoted first, as in the CPU kernel. Narrow integer inputs follow
    the CPU kernel bit for bit, in ``int32``.

    Args:
        self (torch.Tensor): First integer tensor.
        other (torch.Tensor): Second integer tensor.

    Returns:
        torch.Tensor: Elementwise greatest common divisors in the promoted dtype.
    """
    dtype = torch.result_type(self, other)
    a, b = self.to(dtype), other.to(dtype)
    if dtype in _NARROW_INTS:
        return _gcd_narrow(a, b, dtype).to(dtype)
    return _gcd_unrolled(a, b, _GCD_ITERS.get(dtype, 64))


@register_decomposition([aten.lcm.default])
def lcm_decomp(self, other):
    """Decompose ``lcm`` into division, ``gcd``, multiplication, and absolute value.

    The operands are promoted first, as in the CPU kernel. Narrow integer inputs follow
    the CPU kernel bit for bit. The kernel computes the product and the absolute value at
    ``int`` width and wraps the result on return.

    Args:
        self (torch.Tensor): First integer tensor.
        other (torch.Tensor): Second integer tensor.

    Returns:
        torch.Tensor: Elementwise least common multiples in the promoted dtype.
    """
    dtype = torch.result_type(self, other)
    a, b = self.to(dtype), other.to(dtype)
    if dtype in _NARROW_INTS:
        g = _gcd_narrow(a, b, dtype)
        a, b = a.to(torch.int32), b.to(torch.int32)
    else:
        g = _gcd_unrolled(a, b, _GCD_ITERS.get(dtype, 64))
    g_safe = torch.where(g == 0, torch.ones_like(g), g)
    out = torch.abs(torch.div(a, g_safe, rounding_mode="trunc") * b)
    return _wrap_int(out, dtype).to(dtype) if dtype in _NARROW_INTS else out


# The torch-mlir fmax and fmin lowering emits a NaN compare that does not broadcast.
# Select with the mask of the autograd formula: a tie keeps self, and a NaN keeps the
# other operand. This does not depend on the NaN behavior of maximum on Neuron.
def _fmax_fmin(self, other, compare):
    dt = torch.result_type(self, other)
    a, b = torch.broadcast_tensors(self.to(dt), other.to(dt))
    keep = compare(a, b)
    if dt.is_floating_point:
        keep = keep | torch.isnan(b)
    return torch.where(keep, a, b)


@register_decomposition([aten.fmax.default])
def fmax_decomp(self, other):
    """Decompose ``fmax`` into a broadcast select that ignores NaN operands."""
    return _fmax_fmin(self, other, torch.ge)


@register_decomposition([aten.fmin.default])
def fmin_decomp(self, other):
    """Decompose ``fmin`` into a broadcast select that ignores NaN operands."""
    return _fmax_fmin(self, other, torch.le)


@register_decomposition([aten.cumprod.default])
def cumprod_decomp(self, dim, *, dtype=None):
    """Decompose ``cumprod`` into broadcast masking and product reduction.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int): Dimension along which to accumulate products.
        dtype (torch.dtype | None, optional): Dtype to cast ``self`` to before reduction. Defaults
            to ``None``.

    Returns:
        torch.Tensor: Cumulative products along ``dim``; a scalar input is cloned after the
            optional cast.

    Note:
        Non-scalar integer reductions follow ``torch.prod`` promotion and return ``int64``.
    """
    if dtype is not None:
        self = self.to(dtype)
    # cumprod over a 0-d tensor is identity (single element).
    if self.dim() == 0:
        return self.clone()
    n = self.shape[dim]
    x = self.movedim(dim, -1)
    idx = torch.arange(n, device=self.device)
    mask = idx.unsqueeze(0) <= idx.unsqueeze(1)
    expanded = x.unsqueeze(-2).expand(*x.shape[:-1], n, n)
    out = torch.where(mask, expanded, torch.ones_like(expanded)).prod(dim=-1)
    return out.movedim(-1, dim)


@register_decomposition([aten.unfold.default, aten.unfold_copy.default])
def unfold_decomp(self, dimension, size, step):
    """Lower ``unfold`` and ``unfold_copy`` through narrow and stack operations.

    Args:
        self (torch.Tensor): Input tensor.
        dimension (int): Dimension along which to form windows.
        size (int): Length of each window.
        step (int): Distance between consecutive windows.

    Returns:
        torch.Tensor: Stacked non-scalar windows, or a scalar reshape view that aliases ``self``.

    Note:
        A scalar input is reshaped to a length-one tensor without using ``size`` or ``step``.
    """
    if self.dim() == 0:
        # unfold of a scalar produces a length-1 vector.
        return self.reshape(1)
    dimension = dimension % self.dim()
    n = (self.shape[dimension] - size) // step + 1
    windows = [
        torch.narrow(self, dimension, i * step, size).movedim(dimension, -1) for i in range(n)
    ]
    return torch.stack(windows, dim=dimension)


def _adaptive_avg_pool_backward_weight(o_size, i_size, device, dtype):
    """Per-dim backward weight matrix for adaptive avg pooling.

    Returns a ``(i_size, o_size)`` matrix where ``W[i, o] = 1/window(o)`` if
    input index ``i`` fell in output ``o``'s pooling window, else 0. Adaptive
    avg-pool is separable, so the backward contracts grad_output against this
    matrix per spatial dim. Handles divisible and non-divisible output sizes
    (the native torch-mlir lowering rejects non-divisible).
    """
    o_idx = torch.arange(o_size, device=device)
    start = (o_idx * i_size) // o_size
    end = ((o_idx + 1) * i_size + o_size - 1) // o_size  # ceil division
    window = (end - start).to(dtype)
    i_idx = torch.arange(i_size, device=device).unsqueeze(1)
    mask = (i_idx >= start) & (i_idx < end)
    return mask.to(dtype) / window


@register_decomposition([aten._adaptive_avg_pool2d_backward])
def adaptive_avg_pool2d_backward_decomp(grad_output, self):
    """Decompose adaptive average-pool backward into separable matrix products.

    Per-dimension weight matrices support both divisible and nondivisible pool
    sizes without the native torch-mlir lowering restriction.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled output.
        self (torch.Tensor): Forward input tensor supplying the input shape.

    Returns:
        torch.Tensor: Input gradient with the same shape as ``self``.
    """
    iH, iW = self.shape[-2], self.shape[-1]
    oH, oW = grad_output.shape[-2], grad_output.shape[-1]
    device, dtype = grad_output.device, grad_output.dtype

    weight_h = _adaptive_avg_pool_backward_weight(oH, iH, device, dtype)  # (iH, oH)
    weight_w = _adaptive_avg_pool_backward_weight(oW, iW, device, dtype)  # (iW, oW)
    grad_input = torch.einsum("hq,...qw->...hw", weight_h, grad_output)
    grad_input = torch.einsum("...hw,vw->...hv", grad_input, weight_w)
    return grad_input


def _pool_pair(v):
    """Normalize an int or 1/2-length sequence to a 2-tuple."""
    if isinstance(v, list | tuple):
        return (int(v[0]), int(v[0])) if len(v) == 1 else (int(v[0]), int(v[1]))
    return int(v), int(v)


def _avg_pool2d_bwd_scatter_weight(o_size, i_size, k, s, p, device, dtype):
    """Boolean scatter matrix W[i, o] = 1 iff input index i lies in output o's
    window. avg_pool2d_backward distributes each output gradient equally across
    the inputs its window covered, so grad_input = W @ (grad_output / divisor).
    Handles overlapping windows (stride < kernel) naturally.
    """
    out_idx = torch.arange(o_size, device=device)
    starts = out_idx * s - p  # window start in input coordinates
    in_idx = torch.arange(i_size, device=device).unsqueeze(1)  # (i, 1)
    return ((in_idx >= starts) & (in_idx < starts + k)).to(dtype)  # (i, o)


def _avg_pool2d_bwd_divisor_1d(o_size, i_size, k, s, p, count_include_pad, device, dtype):
    """Per-output-position element count along one spatial dim, in the pooling
    window's padded coordinate frame. Output ``o``'s window spans padded coords
    ``[o*s, o*s + k)``; it counts the cells that overlap the countable region:
      count_include_pad=True  -> real + explicit-pad region [0, i + 2p)
      count_include_pad=False -> real region only [p, p + i)
    Ceil-mode-added cells lie beyond that region and are excluded (matching
    PyTorch, which never counts them regardless of count_include_pad). The count
    is the overlap length, computed with arange/clamp (all lowerable ops; avoids
    unfold/as_strided which do not legalize).
    """
    lo = 0 if count_include_pad else p
    hi = (i_size + 2 * p) if count_include_pad else (p + i_size)
    win_start = torch.arange(o_size, device=device, dtype=dtype) * s
    win_end = win_start + k
    # overlap = max(0, min(win_end, hi) - max(win_start, lo))
    return (win_end.clamp(max=hi) - win_start.clamp(min=lo)).clamp(min=0)


@register_decomposition([aten.avg_pool2d_backward])
def avg_pool2d_backward_decomp(
    grad_output,
    self,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override=None,
):
    """Decompose average-pool backward into separable scatter matrix products.

    The matrices distribute each output gradient over its pooling window and
    support overlapping windows, ceil mode, padding rules, and fixed divisors.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled output.
        self (torch.Tensor): Forward input tensor supplying the input shape.
        kernel_size (int | Sequence[int]): Pooling kernel dimensions.
        stride (int | Sequence[int] | None): Pooling strides.
        padding (int | Sequence[int]): Pooling padding.
        ceil_mode (bool): Unused; the ``grad_output`` shape already encodes ceil mode.
        count_include_pad (bool): Whether explicit padding contributes to the divisor.
        divisor_override (int | None, optional): Optional fixed divisor. Defaults to ``None``.

    Returns:
        torch.Tensor: Input gradient with the same spatial shape as ``self``.
    """
    kh, kw = _pool_pair(kernel_size)
    sh, sw = _pool_pair(stride if stride not in (None, []) else kernel_size)
    ph, pw = _pool_pair(padding)
    i_h, i_w = self.shape[-2], self.shape[-1]
    o_h, o_w = grad_output.shape[-2], grad_output.shape[-1]
    device, dtype = grad_output.device, grad_output.dtype

    if divisor_override is not None:
        divisor = float(divisor_override)
        scaled = grad_output / divisor
    else:
        count_h = _avg_pool2d_bwd_divisor_1d(o_h, i_h, kh, sh, ph, count_include_pad, device, dtype)
        count_w = _avg_pool2d_bwd_divisor_1d(o_w, i_w, kw, sw, pw, count_include_pad, device, dtype)
        scaled = grad_output / (count_h[:, None] * count_w[None, :])

    weight_h = _avg_pool2d_bwd_scatter_weight(o_h, i_h, kh, sh, ph, device, dtype)  # (i_h, o_h)
    weight_w = _avg_pool2d_bwd_scatter_weight(o_w, i_w, kw, sw, pw, device, dtype)  # (i_w, o_w)
    grad_input = torch.einsum("hq,...qw->...hw", weight_h, scaled)
    grad_input = torch.einsum("...hw,vw->...hv", grad_input, weight_w)
    return grad_input


def _adaptive_avg_pool3d_backward_impl(grad_output, self):
    """Shared math for _adaptive_avg_pool3d_backward (separable per-dim matmuls).

    3d analog of adaptive_avg_pool2d_backward: contracts grad_output against the
    per-dim backward weight matrix over D, H and W.
    """
    iD, iH, iW = self.shape[-3], self.shape[-2], self.shape[-1]
    oD, oH, oW = grad_output.shape[-3], grad_output.shape[-2], grad_output.shape[-1]
    device, dtype = grad_output.device, grad_output.dtype

    weight_d = _adaptive_avg_pool_backward_weight(oD, iD, device, dtype)  # (iD, oD)
    weight_h = _adaptive_avg_pool_backward_weight(oH, iH, device, dtype)  # (iH, oH)
    weight_w = _adaptive_avg_pool_backward_weight(oW, iW, device, dtype)  # (iW, oW)
    grad_input = torch.einsum("dq,...qhw->...dhw", weight_d, grad_output)
    grad_input = torch.einsum("hq,...dqw->...dhw", weight_h, grad_input)
    grad_input = torch.einsum("...dhw,vw->...dhv", grad_input, weight_w)
    return grad_input


@_register_fake("aten::_adaptive_avg_pool3d_backward.out", override=True)
def _adaptive_avg_pool3d_backward_out_fake(grad_output, self, *, out):
    """Work around a broken upstream meta for this .out overload.

    The upstream out-variant meta passes 'out' both positionally and as a
    kwarg. The base meta then raises a TypeError during tracing. override=True
    replaces that broken meta. NOTE: This is specific to this op and, as such, not a rule
    for every .out overload.
    """
    return out


@register_decomposition([aten._adaptive_avg_pool3d_backward])
def adaptive_avg_pool3d_backward_decomp(grad_output, self):
    """Decompose adaptive 3-D average-pool backward into separable matrix products.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled output.
        self (torch.Tensor): Forward input tensor supplying the input shape.

    Returns:
        torch.Tensor: Input gradient with the same shape as ``self``.

    Note:
        The decomposition also covers the ``.out`` overload.
    """
    return _adaptive_avg_pool3d_backward_impl(grad_output, self)


def _is_static_contiguous_access(size, stride, storage_offset):
    """True when `stride` is concrete and effectively the row-major stride of `size`.

    Such an access is one contiguous span, so a write is a concat. Symbolic values report
    False: comparing one would plant a shape guard or raise on an unbacked symint.
    """
    if not all(isinstance(v, int) for v in (storage_offset, *size, *stride)):
        return False
    sizes = list(size)
    row_major = [math.prod(sizes[d + 1 :]) for d in range(len(sizes))]
    # A size-1 dim's only index is 0, so its stride never reaches an address.
    return all(st == rm or sz == 1 for st, rm, sz in zip(stride, row_major, sizes, strict=False))


def _clamp_slice_bound(v, full):
    """Clamp one slice bound to PyTorch semantics: a negative counts back from the end."""
    return max(0, min(full, v + full if v < 0 else v))


def _pad_spec(rank, dim, low, high):
    """Pad list padding only `dim`, by `low` then `high`; aten takes the pairs innermost first."""
    return [0, 0] * (rank - 1 - dim) + [low, high]


def _pad_select_span(dst, value, dim, low, high):
    """Write `value` into `dst[low:high]` along `dim` by masking a zero-padded copy.

    constant_pad_nd carries the span boundary in a pad attribute; cat carries it in a
    tensor operand, and the backend adopts that operand's extent as the shard dim. Padding
    plus a full-width select keeps the shard dim at the real one.
    """
    rank = dst.dim()
    full = dst.shape[dim]
    padded = torch.ops.aten.constant_pad_nd.default(
        value, _pad_spec(rank, dim, low, full - high), 0
    )

    shape = [1] * rank
    shape[dim] = full
    idx = torch.arange(full, device=dst.device)
    keep = ((idx >= low) & (idx < high)).reshape(shape)
    return torch.where(keep, padded, dst)


def _strided_runs_plan(size, stride, storage_offset, numel):
    """Plan an access as a reshape to `shape` plus a `run`-long slice of its last axis, or None.

    A size-1 dim's only index is 0, so its stride is dropped before the layout is classified.
    """
    if not all(isinstance(v, int) for v in (storage_offset, *size, *stride)) or 0 in size:
        return None
    sizes = [s for s in size if s != 1]
    strides = [t for s, t in zip(size, stride, strict=False) if s != 1]
    if any(s < 0 for s in strides):
        return None
    if not sizes:
        return [1], 1
    row_major = [math.prod(sizes[d + 1 :]) for d in range(len(sizes))]
    # Split after the last non-row-major dim, which leaves the inner run as long as possible.
    split = max((d + 1 for d in range(len(sizes)) if strides[d] != row_major[d]), default=1)
    run, pitch = row_major[split - 1], strides[split - 1]
    shape = [*sizes[:split], pitch]
    # A pitch under run would overlap consecutive runs; outer strides must be the block's own.
    expected = [math.prod([*sizes[d + 1 : split], pitch]) for d in range(split)]
    if pitch < run or strides[:split] != expected or storage_offset + math.prod(shape) > numel:
        return None
    return shape, run


def _flatten_in_storage_order(t):
    """Flatten `t` in storage order, returning (flat, base_shape, inverse_perm)."""
    sizes, strides = list(t.shape), list(t.stride())
    perm = None
    if all(isinstance(v, int) for v in (*sizes, *strides)) and 0 not in sizes:
        candidate = sorted(range(len(sizes)), key=lambda d: -strides[d])
        # Dense: each stride is the product of the extents inside it; a size-1 dim carries any.
        dense, packed = True, 1
        for d in reversed(candidate):
            if sizes[d] == 1:
                continue
            if strides[d] != packed:
                dense = False
                break
            packed *= sizes[d]
        if dense:
            perm = candidate

    # An identity perm would emit a permute pair that cancels; contiguous() suffices.
    if perm is None or perm == list(range(len(perm))):
        return torch.reshape(t.contiguous(), (-1,)), t.shape, None

    inverse = [0] * len(perm)
    for position, dim in enumerate(perm):
        inverse[dim] = position
    base = t.permute(perm)
    return torch.reshape(base, (-1,)), base.shape, inverse


@register_decomposition([aten.as_strided.default])
def as_strided(input_tensor, size, stride, storage_offset=0):
    """Decompose ``as_strided`` into contiguous slices or explicit index selection.

    Uses ``narrow`` plus reshape for contiguous storage spans. Other layouts accumulate
    per-dimension indices and gather from flattened storage, costing one ``int64``
    index per output element.

    Args:
        input_tensor (torch.Tensor): Tensor supplying the source storage values.
        size (Sequence[int]): Output shape.
        stride (Sequence[int]): Storage stride used to select each output value.
        storage_offset (int | None, optional): Starting storage offset. Defaults to ``0``.

    Returns:
        torch.Tensor: Values with shape ``size``. Indexed gathers materialize; contiguous-run
            paths may alias ``input_tensor``, but requested strides and aliasing are not guaranteed.

    Note:
        Follows torch-mlir's ``lib/Dialect/Torch/Transforms/DecomposeComplexOps.cpp`` pattern.
    """
    # Get the device from the input tensor to ensure all intermediate tensors
    # are created on the same device
    device = input_tensor.device
    if storage_offset is None:
        storage_offset = 0

    # The read addresses storage, not logical order; see _flatten_in_storage_order.
    input_flat, _, _ = _flatten_in_storage_order(input_tensor)

    # Fast path: an access made of contiguous runs is a slice, so it needs no gather.
    plan = _strided_runs_plan(size, stride, storage_offset, input_flat.numel())
    if plan is not None:
        shape, run = plan
        block = input_flat
        # A full-range narrow still lowers to dynamic_slice, so reshape alone is cheaper.
        if storage_offset or math.prod(shape) != input_flat.numel():
            block = torch.narrow(input_flat, 0, storage_offset, math.prod(shape))
        if run != shape[-1]:
            block = torch.narrow(torch.reshape(block, shape), -1, 0, run)
        return torch.reshape(block, size)

    # Step 2: Initialize index tensor (will accumulate indices for each dimension)
    # Start with zeros in the shape of the output, on the same device as input
    idx = torch.zeros(size, dtype=torch.long, device=device)

    # Step 3: For each dimension, compute its contribution to the final indices
    for dim, s in enumerate(size):
        # Create arange for this dimension on the same device
        arange = torch.arange(s, dtype=torch.long, device=device)

        # Create view shape: [1, 1, ..., -1, 1, 1, ...] where -1 is at position dim
        view_shape = []
        for i in range(len(size)):
            if i == dim:
                view_shape.append(-1)
            else:
                view_shape.append(1)

        # Reshape arange to broadcast properly
        arange = torch.reshape(arange, view_shape)

        # Add this dimension's contribution to the index
        # (skip dim 0 in the original pattern, but we'll handle all dims)
        idx = idx + arange * stride[dim]

    # Step 4: Flatten indices and add storage offset
    final_indices = torch.reshape(idx, (-1,)) + storage_offset

    # Step 5: Index the flattened input tensor using advanced indexing
    output = torch.index_select(input_flat, 0, final_indices)

    # Step 6: Reshape to desired output size
    return torch.reshape(output, size)


@register_decomposition([aten.split.Tensor])
def split_decomposition(tensor, split_size, dim=0):
    """Decompose ``split`` into slices instead of ``as_strided``.

    Args:
        tensor (torch.Tensor): Tensor to split.
        split_size (int): Maximum size of each chunk.
        dim (int, optional): Dimension to split. Defaults to ``0``.

    Returns:
        list[torch.Tensor]: Slice views in dimension order that alias ``tensor``.
    """
    if dim < 0:
        dim += tensor.ndim
    dim_size = tensor.shape[dim]
    chunks = []
    offset = 0
    while offset < dim_size:
        length = min(split_size, dim_size - offset)
        chunks.append(torch.ops.aten.slice.Tensor(tensor, dim, offset, offset + length))
        offset += length
    return chunks


@register_decomposition([aten.split_with_sizes.default])
def split_with_sizes_decomposition(tensor, split_sizes, dim=0):
    """Decompose ``split_with_sizes`` into slices instead of ``as_strided``.

    Args:
        tensor (torch.Tensor): Tensor to split.
        split_sizes (Sequence[int]): Size of each output chunk.
        dim (int, optional): Dimension to split. Defaults to ``0``.

    Returns:
        list[torch.Tensor]: Slice views in dimension order that alias ``tensor``.
    """
    if dim < 0:
        dim += tensor.ndim
    chunks = []
    offset = 0
    for length in split_sizes:
        chunks.append(torch.ops.aten.slice.Tensor(tensor, dim, offset, offset + length))
        offset += length
    return chunks


@register_decomposition([aten.topk.default])
def topk_decomposition(x, k, dim=-1, largest=True, sorted=True):
    """Decompose unsupported ``topk`` configurations through last-dimension floating-point ``topk``.

    Moves non-final dimensions to the end, negates inputs for smallest-value
    selection, and casts integer inputs through ``float32``. The native path remains
    in use for sorted largest-value selection on the final dimension.

    Args:
        x (torch.Tensor): Input tensor.
        k (int): Number of values to select.
        dim (int, optional): Selection dimension. Defaults to ``-1``.
        largest (bool, optional): Select largest values when true. Defaults to ``True``.
        sorted (bool, optional): Forwarded for scalar and integer inputs; floating-point
            decomposition paths may force sorted output. Defaults to ``True``.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Selected values and indices,
            or ``NotImplemented`` when the native final-dimension path should run.

    Raises:
        RuntimeError: If ``x`` has Boolean dtype.
    """
    # Match CPU behavior: topk does not support bool dtypes
    if x.dtype == torch.bool:
        raise RuntimeError("topk does not support bool dtypes on Neuron")

    if _use_device_sort(x, dim, k):
        return device_sort.topk(x, k, dim, largest)
    if x.dtype == torch.int32 and _on_neuron(x) and k != 0 and x.dim() > 0 and x.size(dim) != 1:
        raise RuntimeError(
            f"The device sort does not serve an int32 topk of k={k} over shape {tuple(x.shape)} "
            f"along dim {dim}, and the compiler TopK rounds int32 to fp32."
        )

    # Handle 0-d scalar tensors: unsqueeze, run topk, then squeeze back
    if x.ndim == 0:
        values, indices = torch.topk(x.unsqueeze(0), k, dim=0, largest=largest, sorted=sorted)
        return values.squeeze(0), indices.squeeze(0)

    # AwsNeuronTopK only supports float types (float16, bfloat16, float32).
    # Cast integer types to float32, run topk, cast values back.
    if not x.dtype.is_floating_point:
        orig_dtype = x.dtype
        values, indices = torch.topk(
            x.to(torch.float32), k, dim=dim, largest=largest, sorted=sorted
        )
        if orig_dtype == torch.int32:
            return torch.gather(x, dim, indices), indices
        return values.to(orig_dtype), indices

    # Normalize dim to positive index
    if dim < 0:
        dim = x.ndim + dim

    # If dim is already the last dimension and parameters are good, don't decompose
    if dim == x.ndim - 1 and largest and sorted:
        return NotImplemented

    # Handle non-last dimension by rearranging
    if dim != x.ndim - 1:
        # Move target dim to last position
        perm = list(range(x.ndim))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        x_transposed = x.permute(perm)

        # Apply topk on last dimension
        if largest:
            values, indices = torch.topk(x_transposed, k, -1, True)
        else:
            values, indices = torch.topk(-x_transposed, k, -1, True)
            values = -values

        # Move dimension back to original position
        values = values.permute(perm)
        indices = indices.permute(perm)
        return values, indices

    # Handle last dimension cases
    elif not largest:
        values, indices = torch.topk(-x, k, dim=-1, largest=True, sorted=True)
        return -values, indices
    else:
        # largest=True but sorted=False and dim=-1, force sorted=True
        return torch.topk(x, k, dim=-1, largest=True, sorted=True)


def scaled_dot_product_attention_decomposition(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    philox_seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Decompose scaled-dot-product attention into primitive attention operations.

    Args:
        query (torch.Tensor): Query tensor shaped ``(B, H_q, L, E)``.
        key (torch.Tensor): Key tensor shaped ``(B, H_kv, S, E)``.
        value (torch.Tensor): Value tensor shaped ``(B, H_kv, S, D_v)``.
        attn_mask (torch.Tensor | None, optional): Broadcastable mask. Defaults to ``None``.
        dropout_p (float, optional): Dropout probability; one-element masks are ignored.
            Defaults to ``0.0``.
        is_causal (bool, optional): Whether to apply causal masking. Defaults to ``False``.
        scale (float | None, optional): Scale, or ``1 / sqrt(E)`` if absent. Defaults to ``None``.
        enable_gqa (bool, optional): Repeat divisible key/value heads. Defaults to ``False``.
        philox_seed (torch.Tensor | None, optional): Unused. Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: Output, float32 log-sum-exp
            values, and a dropout mask, or ``None`` when dropout is disabled.

    Raises:
        ValueError: If ``dropout_p`` is outside ``[0, 1]``.
    """
    # Get dimensions - assume (B, H, L, E) layout
    B, q_heads, L, E = query.shape
    _, kv_heads, S, _ = key.shape

    # Handle GQA
    if enable_gqa and q_heads > kv_heads and q_heads % kv_heads == 0:
        repeat_factor = q_heads // kv_heads
        key = key.repeat_interleave(repeat_factor, dim=1)
        value = value.repeat_interleave(repeat_factor, dim=1)

    # Default scale
    if scale is None:
        scale = 1.0 / math.sqrt(E)

    # compute_attention takes a single additive bias and signals "absent" with an empty
    # tensor (it checks numel() > 0), since MLIR kernels cannot be handed None.
    if attn_mask is None:
        attn_bias = query.new_zeros((0,))
    elif attn_mask.dtype == torch.bool:
        attn_bias = torch.where(attn_mask, 0.0, float("-inf")).to(query.dtype)
    else:
        attn_bias = attn_mask

    # The keep-mask has to survive to the backward, which reads it from the philox_seed slot.
    if dropout_p > 0.0:
        if dropout_p >= 1.0:
            dropout_mask = query.new_zeros((B, q_heads, L, S), dtype=torch.bool)
        else:
            dropout_mask = torch.ops.aten.native_dropout.default(
                query.new_ones((B, q_heads, L, S)), dropout_p, True
            )[1]
    else:
        dropout_mask = query.new_zeros((0,))

    output, lse = compute_attention(
        query,
        key,
        value,
        attn_bias,
        dropout_mask,
        scale,
        is_causal,
        dropout_p,
    )

    return (output, lse, dropout_mask if dropout_p > 0.0 else None)


def _nki_flash_attention_shapes_supported(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False

    B, H, L, E = query.shape
    B_k, H_k, S, D = key.shape
    B_v, H_v, S_v, D_v = value.shape
    # The forward kernel converts FP16 input tiles to BF16. Use the math path for FP16.
    return (
        B > 0
        and H > 0
        and L > 0
        and E > 0
        and B == B_k == B_v
        and H_k > 0
        and H_k == H_v
        and H % H_k == 0
        and S > 0
        and S_v == S
        and E == D
        and D_v > 0
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.bfloat16, torch.float32)
    )


def _can_use_nki_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    return_debug_mask: bool = False,
    requires_lse: bool = True,
) -> bool:
    """Check if NKI flash attention kernel can be used.

    Args:
        query (torch.Tensor): Query tensor of shape (B, H, L, E).
        key (torch.Tensor): Key tensor of shape (B, H, S, E).
        value (torch.Tensor): Value tensor of shape (B, H, S, E).
        attn_bias (torch.Tensor | None): Optional attention bias.
        dropout_p (float): Dropout probability.

    Returns:
        bool: True if NKI kernel constraints are satisfied.
    """
    if not _getenv_bool("TORCH_NEURONX_ENABLE_NKI_SDPA", True):
        return False

    # attention_bwd resolves `softmax_scale or 1/sqrt(d)`, so an explicit scale=0.0 would
    # become the default scale. Reject it in both gates so fwd and bwd take the same path.
    if scale == 0.0:
        return False

    if not _nki_flash_attention_shapes_supported(query, key, value):
        return False

    B, H, L, E = query.shape
    D_v = value.shape[-1]
    return (
        E <= 512
        and D_v <= 512
        and D_v <= E
        and (D_v == E or _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM)
        and B * H <= 512
        and (not requires_lse or L % 128 == 0)
        and attn_bias is None
        and dropout_p == 0
        and not return_debug_mask
        and int(get_logical_neuron_cores()) in (1, 2)
    )


def _compute_attention_nki(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool,
    scale: float | None,
    training: bool,
):
    logical_neuron_cores = int(get_logical_neuron_cores())
    grid = (logical_neuron_cores,)

    B, H, L, E = query.shape
    _, H_kv, S, D = key.shape
    D_v = value.shape[-1]
    q_nki = query.reshape(B * H, L, E)
    k_nki = key.reshape(B * H_kv, S, D)
    v_nki = value.reshape(B * H_kv, S, D_v)

    # attention_cte NKI kernel uses different default scale value
    if scale is None:
        scale = 1.0 / math.sqrt(E)

    if training:
        output, neg_max, out_sum_recip = wrapped_flash_fwd[grid](
            q_nki,
            k_nki,
            v_nki,
            tp_q=True,
            tp_k=True,
            scale=scale,
            causal_mask=is_causal,
            cache_softmax=True,
        )

        # Compute LSE. NKI kernel produces tiled layout [B, H, B_P_SIZE, n_tile_q]
        # where lse[b,h,p,t] = LSE for sequence position t*B_P_SIZE + p.
        # Transpose to natural sequence order then flatten to ATen spec [B, H, S].
        logsumexp = -(neg_max + torch.log(out_sum_recip))
        logsumexp = logsumexp.to(torch.float32).reshape(B, H, *logsumexp.shape[-2:])
        logsumexp = logsumexp.transpose(-2, -1).reshape(B, H, -1)
        output = output.reshape(B, H, L, D_v)
        return output, logsumexp
    else:
        output = wrapped_flash_fwd[grid](
            q_nki,
            k_nki,
            v_nki,
            tp_q=True,
            tp_k=True,
            scale=scale,
            causal_mask=is_causal,
            cache_softmax=False,
        )
        output = output.reshape(B, H, L, D_v)
        return output


@register_decomposition([aten._scaled_dot_product_fused_attention_overrideable.default])
def sdpa_fused_overrideable(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    scale: float | None = None,
):
    """Decompose fused overrideable attention through NKI or primitive attention ops.

    Args:
        query (torch.Tensor): Query tensor of shape ``(B, H_q, L, E)``.
        key (torch.Tensor): Key tensor of shape ``(B, H_kv, S, E)``.
        value (torch.Tensor): Value tensor of shape ``(B, H_kv, S, D_v)``.
        attn_bias (torch.Tensor | None, optional): Optional attention bias. Defaults to ``None``.
        dropout_p (float, optional): Dropout probability. Defaults to ``0.0``.
        is_causal (bool, optional): Whether to apply causal masking. Defaults to ``False``.
        return_debug_mask (bool, optional): Force fallback; return no mask. Defaults to ``False``.
        scale (float | None, optional): Scale; ``None`` means ``1 / sqrt(E)``. Defaults to ``None``.

    Returns:
        tuple: Nine values: output shaped ``(B, H_q, L, D_v)``, ``float32`` log-sum-exp shaped
            ``(B, H_q, L)``, two ``None`` cumulative-sequence placeholders, ``L``, ``S``, a
            fallback dropout mask, ``None``, or an NKI scalar zero ``int32`` seed; a zero
            ``int32`` offset and a ``None`` debug-mask placeholder.

    Raises:
        RuntimeError: If fewer key heads than query heads do not divide ``H_q``.
    """
    B, H, L, E = query.shape
    _, Hkv, S, D = key.shape
    if Hkv < H and H % Hkv != 0:
        raise RuntimeError(
            "Number of heads in key and value must divide the number of heads in query"
        )

    if dropout_p > 0.0:
        philox_seed = torch.randint(0, 2**31 - 1, (1,), device=query.device, dtype=torch.int32)
        philox_offset = torch.zeros(1, device=query.device, dtype=torch.int32)
    else:
        philox_seed = (query.flatten()[0] * 0).to(torch.int32)
        philox_offset = (query.flatten()[0] * 0).to(torch.int32)

    if _can_use_nki_flash_attention(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        scale=scale,
        return_debug_mask=return_debug_mask,
    ):
        try:
            output, logsumexp = _compute_attention_nki(
                query, key, value, is_causal, scale, training=True
            )
            return (
                output,
                logsumexp,
                None,  # cum_seq_q
                None,  # cum_seq_k
                L,  # max_q
                S,  # max_k
                philox_seed,
                philox_offset,
                None,  # debug_mask
            )
        except Exception as e:
            logger.debug("SDPA forward NKI kernel call failed with error:", e)
            pass

    # Fallback to manual decomposition
    output, logsumexp, dropout_mask = scaled_dot_product_attention_decomposition(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        is_causal,
        scale,
        enable_gqa=True,
        philox_seed=philox_seed,
    )

    # directly pass the dropout mask to the backward FX graph
    # via the philox_seed parameter
    philox_seed = dropout_mask

    return (
        output,
        logsumexp,
        None,  # cum_seq_q
        None,  # cum_seq_k
        L,  # max_q
        S,  # max_k
        philox_seed,
        philox_offset,
        None,  # debug_mask
    )


def _can_use_nki_flash_attention_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    is_causal: bool = False,
) -> bool:
    """Check if NKI flash attention backward kernel can be used.

    Args:
        query (torch.Tensor): Query tensor of shape (B, H, L, E).
        key (torch.Tensor): Key tensor of shape (B, H, S, E).
        value (torch.Tensor): Value tensor of shape (B, H, S, E).
        attn_bias (torch.Tensor | None): Optional attention bias.
        dropout_p (float): Dropout probability.

    Returns:
        bool: True if NKI kernel constraints are satisfied.
    """
    if not _getenv_bool("TORCH_NEURONX_ENABLE_NKI_SDPA", True):
        return False

    # See _can_use_nki_flash_attention: attention_bwd cannot express scale=0.0.
    if scale == 0.0 or not _nki_flash_attention_shapes_supported(query, key, value):
        return False

    _, _, L, D = query.shape
    S = key.shape[-2]
    D_v = value.shape[-1]
    qk_tiles = math.ceil(D / 128)
    v_tiles = math.ceil(D_v / 128)
    qk_tile_size = math.ceil(D / qk_tiles)
    v_tile_size = math.ceil(D_v / v_tiles)
    k_tile_size = min(512, S)
    section_size = 8192 // (1 << (max(qk_tiles, v_tiles) - 1).bit_length())
    if query.dtype == torch.float32:
        section_size = max(k_tile_size, section_size // 2)

    return (
        attn_bias is None
        and dropout_p == 0
        and (D_v == D or _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM)
        and L % 128 == 0
        and D % qk_tile_size == 0
        and D_v % v_tile_size == 0
        and S % k_tile_size == 0
        and k_tile_size % 128 == 0
        and section_size > 0
        and section_size % k_tile_size == 0
        and (not is_causal or L == S)
        and int(get_logical_neuron_cores()) in (1, 2)
    )


def _compute_attention_backward_nki(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    is_causal: bool,
    scale: float | None,
):
    B, q_heads, L = query.shape[:3]
    kv_heads = key.shape[1]

    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])

    # Transform inputs to NKI format
    q_nki = query.transpose(-2, -1)
    k_nki = key.transpose(-2, -1)
    v_nki = value.transpose(-2, -1)
    out_nki = out.transpose(-2, -1) if out is not None else None
    grad_out_nki = grad_out.transpose(-2, -1)

    # reshape LSE for NKI
    if logsumexp.ndim == 3:
        tile_size = 128
        n_tiles = L // tile_size
        if L % tile_size == 0:
            lse_4d = logsumexp.view(B, q_heads, n_tiles, tile_size).transpose(-2, -1)
        else:
            raise ValueError(f"Sequence length {L} must be divisible by tile size {tile_size}")
    else:
        lse_4d = logsumexp

    logical_neuron_cores = int(get_logical_neuron_cores())
    # Launch gridless when the work does not divide evenly: the kernel then runs
    # unsharded, and it must not declare an LNC that the compile contradicts.
    grid = (logical_neuron_cores,) if B * kv_heads % logical_neuron_cores == 0 else ()

    # Call NKI bwd kernel
    grad_q_nki, grad_k_nki, grad_v_nki = wrapped_flash_bwd[grid](
        q_nki,
        k_nki,
        v_nki,
        out_nki,
        grad_out_nki,
        lse_4d,
        use_causal_mask=is_causal,
        mixed_precision=True,
        softmax_scale=scale,
    )

    # Transform gradients back to ATen format
    grad_q = grad_q_nki.transpose(-2, -1)
    grad_k = grad_k_nki.transpose(-2, -1)
    grad_v = grad_v_nki.transpose(-2, -1)
    return grad_q, grad_k, grad_v


def _varlen_padded_len(n: int) -> int:
    # attention_bwd needs a key tile (128 to 512 tokens) that divides both the length and its
    # 8192-token section, so pad to 128, 256, 512, or a multiple of 512.
    if n <= 512:
        return max(128, 1 << (n - 1).bit_length())
    return -(-n // 512) * 512


def _varlen_to_kernel(x: torch.Tensor, length: int, scale: float | None = None) -> torch.Tensor:
    """Return packed (total, heads, dim) as (heads, length, dim), scaled and zero padded."""
    x = x.transpose(0, 1)
    if scale is not None:
        # Scale in float32 and round once. Under torch.compile, a bf16 tensor times a Python
        # float rounds the float to bf16 first.
        x = (x.to(torch.float32) * scale).to(x.dtype)
    if length != x.shape[1]:
        x = F.pad(x, (0, 0, 0, length - x.shape[1]))
    return x


def _varlen_from_kernel(x: torch.Tensor, total: int, dtype: torch.dtype) -> torch.Tensor:
    """Return a (heads, length, dim) kernel tensor as a packed (total, heads, dim) view."""
    return x[:, :total].transpose(0, 1).to(dtype)


def _varlen_eager_cu(cu: torch.Tensor, fill: int) -> torch.Tensor:
    """Return an eager ``cu`` padded with ``fill`` to ``varlen_attn_plan.seq_bucket`` sequences.

    The pad entries hold no tokens, so the results do not change. The eager ops that read ``cu``
    then compile once per bucket, not once per sequence count.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

    if not plan.fast_paths():
        return cu
    if cu.device.type == "neuron":
        return plan._bucket_cu(cu, fill)
    batch = cu.shape[0] - 1
    return F.pad(cu, (0, plan.seq_bucket(batch) - batch), value=fill)


def _varlen_key_bounds(
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    q_len: int,
    k_len: int,
    bottom_right_causal: bool = False,
    window: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fp32 [bound_min, bound_max) key range of each query token, shape (q_len,).

    The pad query tokens form one more sequence that holds only the pad keys. With
    bottom_right_causal, the causal mask aligns to the end of each sequence, as in
    FlashAttention: query i of a sequence sees the keys before i + 1 + (k_end - q_end). A causal
    ``window`` > 0 keeps only the last ``window`` keys before that end, the query's own included.
    """
    pos = torch.arange(q_len, device=cum_seq_q.device, dtype=torch.int32)
    ends = cum_seq_q[1:].to(torch.int32)
    seq_idx = (pos[:, None] >= ends[None, :]).sum(dim=1, dtype=torch.int32)
    seq_starts = F.pad(cum_seq_k.to(torch.int32), (0, 1), value=k_len)
    bound_min = torch.index_select(seq_starts, 0, seq_idx)
    bound_max = torch.index_select(seq_starts, 0, seq_idx + 1)
    if bottom_right_causal:
        # k_end - q_end of each sequence. One gather of this difference compiles. Two gathers
        # with the same index, one from each cu_seq tensor, fail in neuronx-cc (NCC_IRAC901).
        shift = seq_starts[1:] - F.pad(ends, (0, 1), value=q_len)
        bound_max = torch.minimum(bound_max, torch.index_select(shift, 0, seq_idx) + pos + 1)
    if window:
        # Without bottom_right_causal the kernel causal mask ends each query's keys at pos + 1.
        causal_end = bound_max if bottom_right_causal else pos + 1
        bound_min = torch.maximum(bound_min, causal_end - window)
    return bound_min.to(torch.float32), bound_max.to(torch.float32)


def _varlen_bounds_cu(cum_seq_q, cum_seq_k, q_len, k_len, traced):
    """The cu_seq tensors for ``_varlen_key_bounds``: padded with q_len and k_len in eager."""
    if traced:
        return cum_seq_q, cum_seq_k
    cu_q = _varlen_eager_cu(cum_seq_q, q_len)
    same = cum_seq_k is cum_seq_q and k_len == q_len
    return cu_q, cu_q if same else _varlen_eager_cu(cum_seq_k, k_len)


def _compute_varlen_attention_nki(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    is_causal: bool,
    scale: float | None,
    window: int = 0,
    traced: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run packed (total, heads, dim) attention with per-token sequence bounds.

    Returns views of the output (total_q, heads, dim) and the fp32 logsumexp (heads, total_q).
    The kernel computes in bfloat16, except the softmax statistics, so float16 and float32 get
    bfloat16 accuracy.
    """
    total_q, num_heads, head_dim = query.shape
    total_k = key.shape[0]
    q_len, k_len = _varlen_padded_len(total_q), _varlen_padded_len(total_k)
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # attention_cte rejects scale != 1.0 together with bounds, so fold the scale into Q.
    # Remove this when nkilib folds the scale on the sequence-packing path.
    q = _varlen_to_kernel(query, q_len, scale)
    k = _varlen_to_kernel(key, k_len)
    v = _varlen_to_kernel(value, k_len)
    # The kernel causal mask uses packed positions, so it is correct only when queries and keys
    # use one packing. attention_bwd also needs equal lengths for it. For other calls, the bounds
    # hold the causal mask.
    same_packing = cum_seq_q is cum_seq_k and q_len == k_len
    bound_min, bound_max = _varlen_key_bounds(
        *_varlen_bounds_cu(cum_seq_q, cum_seq_k, q_len, k_len, traced),
        q_len,
        k_len,
        bottom_right_causal=is_causal and not same_packing,
        window=window,
    )

    def head_bounds(b):
        return b.expand(num_heads, q_len).unsqueeze(-1).contiguous()

    output, neg_max, out_sum_recip = wrapped_flash_fwd[(int(get_logical_neuron_cores()),)](
        q,
        k,
        v,
        tp_q=True,
        tp_k=True,
        scale=1.0,
        causal_mask=is_causal and same_packing,
        cache_softmax=True,
        bound_min=head_bounds(bound_min),
        bound_max=head_bounds(bound_max),
    )
    # Same tiled LSE layout as _compute_attention_nki, with B * H = num_heads.
    logsumexp = -(neg_max + torch.log(out_sum_recip))
    logsumexp = logsumexp.to(torch.float32).reshape(num_heads, *logsumexp.shape[-2:])
    logsumexp = logsumexp.transpose(-2, -1).reshape(num_heads, q_len)[:, :total_q]
    output = _varlen_from_kernel(output, total_q, query.dtype)
    if not same_packing:
        # A query with no keys gets output 0 and LSE +inf, as in FlashAttention. The +inf LSE
        # makes the softmax of that query 0 in the backward.
        no_keys = (bound_max <= bound_min)[:total_q]
        output = torch.where(no_keys[:, None, None], 0.0, output)
        logsumexp = torch.where(no_keys, math.inf, logsumexp)
    return output, logsumexp


def _compute_varlen_attention_backward_nki(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    is_causal: bool,
    scale: float | None,
    window: int = 0,
    traced: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return views of (grad_query, grad_key, grad_value) for _compute_varlen_attention_nki."""
    total_q, num_heads, head_dim = query.shape
    total_k, num_heads_k, _ = key.shape
    q_len, k_len = _varlen_padded_len(total_q), _varlen_padded_len(total_k)
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    # The backward kernel rebuilds the softmax from Q, K and the forward LSE. It treats
    # softmax_scale=0.0 as unset and uses 1/sqrt(d), so for scale=0.0 it rebuilds a different
    # softmax than the forward and gives wrong grads. So for scale=0.0, pass Q * 0 with
    # softmax_scale=1.0: the scores are 0, as in the forward, and grad_k and grad_v are correct.
    # The true grad_q has a factor of scale, so it is 0: return zeros.
    zero_scale = scale == 0.0

    def kernel_input(x, length, x_scale=None):
        return _varlen_to_kernel(x, length, x_scale).unsqueeze(0).transpose(-2, -1)

    # Pad rows get LSE 0. Their grad_out is 0, so they add no gradient.
    lse_4d = F.pad(logsumexp, (0, q_len - total_q))
    lse_4d = lse_4d.reshape(1, num_heads, q_len // 128, 128).transpose(-2, -1)
    # The same test as in _compute_varlen_attention_nki.
    same_packing = cum_seq_q is cum_seq_k and q_len == k_len
    bound_min, bound_max = _varlen_key_bounds(
        *_varlen_bounds_cu(cum_seq_q, cum_seq_k, q_len, k_len, traced),
        q_len,
        k_len,
        bottom_right_causal=is_causal and not same_packing,
        window=window,
    )
    logical_neuron_cores = int(get_logical_neuron_cores())
    # Launch gridless when the work does not divide evenly, as in _compute_attention_backward_nki.
    grid = (logical_neuron_cores,) if num_heads_k % logical_neuron_cores == 0 else ()
    grad_q, grad_k, grad_v = wrapped_flash_bwd[grid](
        kernel_input(query, q_len, 0.0 if zero_scale else None),  # Q * 0 for scale=0.0
        kernel_input(key, k_len),
        kernel_input(value, k_len),
        kernel_input(out, q_len),
        kernel_input(grad_out, q_len),
        lse_4d,
        use_causal_mask=is_causal and same_packing,
        mixed_precision=True,
        softmax_scale=1.0 if zero_scale else scale,  # see zero_scale above
        bound_min=bound_min.unsqueeze(0),
        bound_max=bound_max.unsqueeze(0),
    )

    def to_packed(g, total, ref):
        return _varlen_from_kernel(g[0].transpose(-2, -1), total, ref.dtype)

    return (
        # For scale=0.0 the true grad_q is 0. The kernel grad_q used softmax_scale=1.0.
        torch.zeros_like(query) if zero_scale else to_packed(grad_q, total_q, query),
        to_packed(grad_k, total_k, key),
        to_packed(grad_v, total_k, value),
    )


def _varlen_unsupported(problem: str, action: str) -> NotImplementedError:
    return NotImplementedError(f"_flash_attention: {problem} is not supported on Neuron. {action}")


def _varlen_check_device(name: str, t: torch.Tensor) -> None:
    if t.device.type != "neuron":
        raise RuntimeError(f"_flash_attention: {name} is on {t.device}. Move it to neuron.")


def _varlen_check_like(name: str, t: torch.Tensor, dtype: torch.dtype, shape: tuple) -> None:
    """Raise RuntimeError if t is not a neuron tensor with this dtype and shape."""
    _varlen_check_device(name, t)
    if t.dtype != dtype:
        raise RuntimeError(f"_flash_attention: {name} has dtype {t.dtype}. Use {dtype}.")
    if t.shape != shape:
        raise RuntimeError(
            f"_flash_attention: {name} has shape {tuple(t.shape)}. Use {tuple(shape)}."
        )


_VARLEN_NUM_SPLITS_ONE_MESSAGE = (
    "_flash_attention: num_splits=1 runs as num_splits=None on Neuron. The kernels never split"
    " the keys, but the output of a sequence is not guaranteed bitwise identical across batches:"
    " the kernel choice and the nkilib key tiles depend on the other sequences in the batch."
)


@functools.cache
def _warn_varlen_num_splits_one():
    """Warn, once per process, that num_splits=1 does not make varlen attention batch invariant."""
    warnings.warn(_VARLEN_NUM_SPLITS_ONE_MESSAGE, UserWarning, stacklevel=3)


def _varlen_check_supported(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cum_seq_q: torch.Tensor | None,
    cum_seq_k: torch.Tensor | None,
    dropout_p: float = 0.0,
    return_debug_mask: bool = False,
    seqused_k: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> None:
    """Raise an error if the varlen attention kernels cannot run the inputs.

    The input checks match mha_varlen_fwd in CUDA FlashAttention. They read only metadata, so they
    do not check the cu_seq values. That would need a device sync.
    """
    if cum_seq_q is None or cum_seq_k is None:
        raise _varlen_unsupported(
            "The dense (batch, seq, heads, dim) layout",
            "Use the packed layout with cum_seq_q and cum_seq_k.",
        )
    for name, t in (
        ("query", query),
        ("key", key),
        ("value", value),
        ("cum_seq_q", cum_seq_q),
        ("cum_seq_k", cum_seq_k),
    ):
        _varlen_check_device(name, t)
    if dropout_p > 0.0:
        raise _varlen_unsupported("dropout_p > 0", "Set dropout_p to 0.")
    if return_debug_mask:
        raise _varlen_unsupported("return_debug_mask", "Set return_debug_mask to False.")
    for name, arg in (
        ("seqused_k", seqused_k),
        ("alibi_slopes", alibi_slopes),
        ("block_table", block_table),
    ):
        if arg is not None:
            raise _varlen_unsupported(name, f"Set {name} to None.")
    if num_splits == 1:
        _warn_varlen_num_splits_one()
    elif num_splits is not None:
        raise _varlen_unsupported(
            f"num_splits={num_splits}",
            "The kernels never split the keys. Set num_splits to None or 1.",
        )
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise _varlen_unsupported(f"dtype {query.dtype}", "Use bfloat16, float16 or float32.")
    if not query.dtype == key.dtype == value.dtype:
        raise RuntimeError(
            f"_flash_attention: query, key and value have dtypes {query.dtype}, {key.dtype} and "
            f"{value.dtype}. Use one dtype for all three."
        )
    for name, t in (("cum_seq_q", cum_seq_q), ("cum_seq_k", cum_seq_k)):
        if t.dtype != torch.int32:
            raise RuntimeError(f"_flash_attention: {name} has dtype {t.dtype}. Use torch.int32.")
        if t.dim() != 1 or not t.is_contiguous():
            raise RuntimeError(
                f"_flash_attention: {name} has shape {tuple(t.shape)} and stride {t.stride()}. "
                "Use a contiguous 1-D tensor."
            )
    if cum_seq_k.shape != cum_seq_q.shape or cum_seq_q.shape[0] < 2:
        raise RuntimeError(
            f"_flash_attention: cum_seq_q and cum_seq_k have shapes {tuple(cum_seq_q.shape)} and "
            f"{tuple(cum_seq_k.shape)}. Use batch_size + 1 entries in both, with batch_size >= 1."
        )
    if query.dim() != 3:
        raise RuntimeError(
            f"_flash_attention: query has shape {tuple(query.shape)}. "
            "Use (total_q, num_heads, head_dim)."
        )
    num_heads, head_dim = query.shape[1:]
    if key.dim() != 3 or key.shape[-1] != head_dim or value.shape != key.shape:
        raise RuntimeError(
            f"_flash_attention: key and value have shapes {tuple(key.shape)} and "
            f"{tuple(value.shape)}. Use (total_k, num_heads_k, {head_dim}) for both."
        )
    if num_heads % key.shape[1] != 0:
        raise RuntimeError(
            f"_flash_attention: {num_heads} query heads is not a multiple of {key.shape[1]} key "
            "heads. Use a key head count that divides the query head count."
        )
    # Kernel limits of attention_cte and attention_bwd.
    head_tiles = -(-head_dim // 128)
    if num_heads > 512 or head_dim > 512 or head_dim % -(-head_dim // head_tiles) != 0:
        raise _varlen_unsupported(
            f"{num_heads} heads of dim {head_dim}",
            "Use at most 512 heads and a head dim of at most 512 that splits into equal tiles.",
        )
    if int(get_logical_neuron_cores()) not in (1, 2):
        raise _varlen_unsupported("This logical core count", "Use LNC 1 or 2.")


def _varlen_check_out(out: torch.Tensor, query: torch.Tensor) -> None:
    """Raise RuntimeError if out cannot hold the output for query, as mha_varlen_fwd checks.

    Call it after _varlen_check_supported.
    """
    _varlen_check_like("out", out, query.dtype, query.shape)
    if out.stride(-1) != 1:
        raise RuntimeError(
            f"_flash_attention: out has stride {out.stride()}. Use a contiguous last dimension."
        )


def _varlen_check_backward_inputs(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
) -> None:
    """Raise RuntimeError if grad_out, out or logsumexp do not match the forward for query.

    Call it after _varlen_check_supported. The checks match mha_varlen_bwd in CUDA FlashAttention,
    which also checks the LSE device. The kernel path pads and reshapes logsumexp, so check its
    dtype and shape too. grad_out and out can have any layout: CUDA makes them contiguous first.
    """
    total_q, num_heads, _ = query.shape
    _varlen_check_like("grad_out", grad_out, query.dtype, query.shape)
    _varlen_check_like("out", out, query.dtype, query.shape)
    _varlen_check_like("logsumexp", logsumexp, torch.float32, (num_heads, total_q))


def _varlen_resolve_mask(
    is_causal: bool,
    window_size_left: int | None,
    window_size_right: int | None,
) -> tuple[bool, int]:
    """Return (causal, window) of a call, where window is 0 or the keys a query sees.

    As in FlashAttention, window_size (left, right) keeps the keys from i - left to i + right of
    query i, and is_causal sets right to 0. So a causal window (W - 1, 0) keeps W keys, the
    query's own included. Other windows raise an error.
    """
    left = -1 if window_size_left is None else window_size_left
    right = 0 if is_causal else (-1 if window_size_right is None else window_size_right)
    if left < -1 or right not in (-1, 0) or (left >= 0 and right != 0):
        raise _varlen_unsupported(
            f"window_size ({window_size_left}, {window_size_right})",
            "Use (-1, -1), (-1, 0) or a causal window (W - 1, 0).",
        )
    return right == 0, left + 1 if left >= 0 else 0


def _varlen_sequence_ids(cum_seq: torch.Tensor, total: int) -> torch.Tensor:
    """Return the fp32 sequence index of each of the ``total`` packed tokens.

    The tokens past ``cum_seq[-1]`` form one more sequence.
    """
    pos = torch.arange(total, device=cum_seq.device, dtype=torch.int32)
    ends = cum_seq[1:].to(torch.int32)
    return (pos[:, None] >= ends[None, :]).sum(dim=1, dtype=torch.int32).to(torch.float32)


def _varlen_window_kernels(query, key, cum_seq_q, cum_seq_k, window, scale) -> bool:
    """Whether the small-window kernels of ``_window_attn`` run this causal window call."""
    from torch_neuronx.python_ops.nki_kernels import _window_attn
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

    total, heads, d = query.shape
    if not all(isinstance(n, int) for n in (*query.shape, *key.shape)):
        return False
    if query.dtype != torch.bfloat16 or key.shape[0] != total or not window < total:
        return False
    if (scale is not None and not scale > 0) or not plan._same_tensor(cum_seq_q, cum_seq_k):
        return False
    lnc = int(get_logical_neuron_cores())
    return _window_attn.supported(heads, key.shape[1], d, total, window, lnc, any_heads=True)


def _varlen_heads_first(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(0, 1).unsqueeze(0)


def _varlen_window_attention(query, key, value, cum_seq, window, scale, traced):
    """Run a causal window call on the small-window kernels: packed output and (heads, T) LSE."""
    from torch_neuronx.python_ops.nki_kernels import _window_attn

    total, _, d = query.shape
    scale = d**-0.5 if scale is None else scale
    ids = _varlen_sequence_ids(cum_seq if traced else _varlen_eager_cu(cum_seq, total), total)
    q, k, v = (_varlen_heads_first(x) for x in (query, key, value))
    out, lse = _window_attn.forward(q, k, v, ids, scale, window)
    return out[0].transpose(0, 1), lse[0]


def _varlen_window_attention_backward(
    grad_out, query, key, value, out, lse, cum_seq, window, scale, traced
):
    """Return (grad_query, grad_key, grad_value) of ``_varlen_window_attention``."""
    from torch_neuronx.python_ops.nki_kernels import _window_attn

    total, _, d = query.shape
    scale = d**-0.5 if scale is None else scale
    ids = _varlen_sequence_ids(cum_seq if traced else _varlen_eager_cu(cum_seq, total), total)
    tensors = (_varlen_heads_first(x) for x in (grad_out, query, key, value, out))
    grads = _window_attn.backward(*tensors, lse.unsqueeze(0), ids, scale, window)
    return tuple(g[0].transpose(0, 1) for g in grads)


def _varlen_kernels_measured(query, is_causal, scale) -> bool:
    """Whether a measured rule of ``varlen_attn_plan`` covers the shape of this call.

    The other shapes keep the nkilib kernels without a warm call of the varlen kernels: there the
    varlen kernels are not faster. The varlen kernels mask scores with a large negative value, so
    a scale <= 0 also keeps the nkilib kernels.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

    total, heads, d = query.shape
    if (scale is not None and not scale > 0) or not all(isinstance(n, int) for n in query.shape):
        return False
    per_core = heads // int(get_logical_neuron_cores())
    return plan.forward_k(bool(is_causal), total, per_core, d) is not None


def varlen_attention(
    query, key, value, cum_seq_q, cum_seq_k, max_q, is_causal, scale, traced, window=0
):
    """Return the packed output and the fp32 logsumexp (heads, total_q) of a varlen call.

    A causal ``window`` (see ``_varlen_resolve_mask``) runs on the small-window kernels when
    they take the call, else on ``_compute_varlen_attention_nki``. Other calls run on the varlen
    kernels of ``varlen_attn_plan`` when its ``attention`` picks them, else on
    ``_compute_varlen_attention_nki``.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

    args = (query, key, value, cum_seq_q, cum_seq_k)
    window = window if window < key.shape[0] else 0
    if window:
        if _varlen_window_kernels(query, key, cum_seq_q, cum_seq_k, window, scale):
            return _varlen_window_attention(query, key, value, cum_seq_q, window, scale, traced)
        return _compute_varlen_attention_nki(*args, is_causal, scale, window=window, traced=traced)
    packed = functools.partial(_compute_varlen_attention_nki, traced=traced)
    if not _varlen_kernels_measured(query, is_causal, scale):
        return packed(*args, is_causal, scale)
    return plan.attention(*args, max_q, is_causal, scale, packed, traced=traced)


def varlen_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    is_causal,
    scale,
    traced,
    window=0,
):
    """Return (grad_query, grad_key, grad_value) of ``varlen_attention``."""
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

    args = (grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k)
    window = window if window < key.shape[0] else 0
    if window:
        if _varlen_window_kernels(query, key, cum_seq_q, cum_seq_k, window, scale):
            return _varlen_window_attention_backward(
                grad_out, query, key, value, out, logsumexp, cum_seq_q, window, scale, traced
            )
        return _compute_varlen_attention_backward_nki(
            *args, is_causal, scale, window=window, traced=traced
        )
    packed = functools.partial(_compute_varlen_attention_backward_nki, traced=traced)
    if not _varlen_kernels_measured(query, is_causal, scale):
        return packed(*args, is_causal, scale)
    return plan.attention_backward(*args, max_q, is_causal, scale, packed, traced=traced)


def _flash_attention_forward_decomp(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cum_seq_q: torch.Tensor | None,
    cum_seq_k: torch.Tensor | None,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    return_debug_mask: bool,
    *,
    scale: float | None = None,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    seqused_k: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_splits: int | None = None,
):
    """Compile-only decomposition of aten::_flash_attention_forward (packed layout)."""
    _varlen_check_supported(
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        dropout_p,
        return_debug_mask,
        seqused_k,
        alibi_slopes,
        block_table,
        num_splits,
    )
    causal, window = _varlen_resolve_mask(is_causal, window_size_left, window_size_right)
    out, lse = varlen_attention(
        query, key, value, cum_seq_q, cum_seq_k, max_q, causal, scale, traced=True, window=window
    )
    rng_state = torch.zeros((2,), dtype=torch.uint64, device=query.device)
    unused = torch.zeros((), dtype=torch.uint64, device=query.device)
    debug_attn_mask = torch.empty(0, dtype=query.dtype, device=query.device)
    # The kernel writes (heads, tokens, dim), but varlen_attn returns (tokens, heads, dim), so
    # out is a transposed view. Make it contiguous, as on CUDA. Otherwise model code like
    # out.view(tokens, heads * dim) fails under compile.
    return out.contiguous(), lse.contiguous(), rng_state, unused, debug_attn_mask


def _flash_attention_backward_decomp(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: torch.Tensor,
    cum_seq_k: torch.Tensor,
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    rng_state: torch.Tensor,
    unused: torch.Tensor,
    *,
    scale: float | None = None,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
):
    """Compile-only decomposition of aten::_flash_attention_backward (packed layout)."""
    _varlen_check_supported(query, key, value, cum_seq_q, cum_seq_k, dropout_p)
    _varlen_check_backward_inputs(grad_out, query, out, logsumexp)
    causal, window = _varlen_resolve_mask(is_causal, window_size_left, window_size_right)
    args = (grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q)
    grads = varlen_attention_backward(*args, causal, scale, traced=True, window=window)
    # The kernel also writes the grads heads first. Make them contiguous, as on CUDA.
    return tuple(g.contiguous() for g in grads)


def _varlen_attn_decomp(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seq_q: torch.Tensor,
    cu_seq_k: torch.Tensor | None,
    max_q: int,
    max_k: int,
    is_causal: bool = False,
    scale: float | None = None,
    window_size: list[int] | None = None,
    enable_gqa: bool = False,
    seqused_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_splits: int | None = None,
):
    """Compile-only decomposition of torch_attn::_varlen_attn (torch.nn.attention.varlen_attn)."""
    left, right = window_size or (-1, -1)
    out, lse, rng_state, _, _ = _flash_attention_forward_decomp(
        query,
        key,
        value,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
        0.0,
        is_causal,
        False,
        scale=scale,
        window_size_left=left,
        window_size_right=right,
        seqused_k=seqused_k,
        block_table=block_table,
        num_splits=num_splits,
    )
    return out, lse, rng_state


def _varlen_attn_backward_decomp(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seq_q: torch.Tensor,
    cu_seq_k: torch.Tensor,
    max_q: int,
    max_k: int,
    is_causal: bool,
    rng_state: torch.Tensor,
    scale: float | None = None,
    window_size: list[int] | None = None,
):
    """Compile-only decomposition of torch_attn::_varlen_attn_backward."""
    left, right = window_size or (-1, -1)
    return _flash_attention_backward_decomp(
        grad_out,
        query,
        key,
        value,
        out,
        lse,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
        0.0,
        is_causal,
        rng_state,
        rng_state,
        scale=scale,
        window_size_left=left,
        window_size_right=right,
    )


def _varlen_attn_out_decomp(
    out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seq_q: torch.Tensor,
    cu_seq_k: torch.Tensor | None,
    max_q: int,
    max_k: int,
    is_causal: bool = False,
    scale: float | None = None,
    window_size: list[int] | None = None,
    enable_gqa: bool = False,
    seqused_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_splits: int | None = None,
):
    """Compile-only decomposition of torch_attn::_varlen_attn_out (varlen_attn_out)."""
    result, lse, _ = _varlen_attn_decomp(
        query,
        key,
        value,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
        is_causal,
        scale,
        window_size,
        enable_gqa,
        seqused_k,
        block_table,
        num_splits,
    )
    # Check out before copy_, which would cast or broadcast into it.
    _varlen_check_out(out, query)
    out.copy_(result)
    return lse


def _varlen_attn_out_functional(mode, func, types, args, kwargs):
    """Run torch_attn::_varlen_attn_out on Neuron tensors as _varlen_attn_out_decomp.

    A decomposition runs below functionalization, and functionalization wraps a mutating custom
    op in auto_functionalized_v2, which the FX importer cannot lower. Under functionalization,
    out.copy_ becomes an input mutation, so the graph writes into the caller's out.
    """
    if args[1].device.type != "neuron":
        return mode.__torch_dispatch__(func, types, args, kwargs)
    with mode:
        return _varlen_attn_out_decomp(*args, **kwargs)


def compute_attention_backward_decomposition(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    is_causal: bool,
    dropout_p: float,
    philox_seed: torch.Tensor | None = None,
):
    """Decompose attention backward into matmul and softmax-gradient primitives.

    Args:
        grad_out (torch.Tensor): Attention-output gradient.
        query (torch.Tensor): Query tensor of shape ``(B, H, L, E)``.
        key (torch.Tensor): Key tensor of shape ``(B, H, S, E)``.
        value (torch.Tensor): Value tensor of shape ``(B, H, S, E)``.
        attn_bias (torch.Tensor): Attention bias or a one-element no-bias sentinel.
        out (torch.Tensor): Full forward output used for ring/context-parallel correction.
        lse (torch.Tensor): Forward log-sum-exp values.
        scale (float): Attention scale.
        is_causal (bool): Whether to apply causal masking.
        dropout_p (float): Dropout probability.
        philox_seed (torch.Tensor | None, optional): Dropout mask passed from the forward graph.
            Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]: Query, key,
            value, and attention-bias gradients. Without a bias, the fourth element is
            ``None``.
    """
    dropout_mask = philox_seed if dropout_p > 0.0 else query.new_zeros((0,))
    return compute_attention_backward(
        grad_out,
        query,
        key,
        value,
        attn_bias,
        dropout_mask,
        out,
        lse,
        scale,
        is_causal,
        dropout_p,
    )


def _prepare_backward_inputs(query, key, value, orig_k_shape, scale):
    """Prepare common inputs for attention backward pass.

    Handles GQA key/value expansion and scale calculation.

    Args:
        query (torch.Tensor): Query tensor of shape (B, H, L, E).
        key (torch.Tensor): Key tensor of shape (B, H_kv, S, E).
        value (torch.Tensor): Value tensor of shape (B, H_kv, S, E).
        orig_k_shape (tuple): Original key shape before any expansion.
        scale (float | None): Scale factor, computed if None.

    Returns:
        tuple: (B, q_heads, L, E, S, orig_kv_heads, scale, is_gqa, key, value).
    """
    B, q_heads, L, E = query.shape
    _, kv_heads, S, _ = key.shape
    orig_kv_heads = orig_k_shape[1]

    # Calculate scale if not provided
    if scale is None:
        scale = 1.0 / math.sqrt(E)

    # Handle GQA
    is_gqa = q_heads > orig_kv_heads and q_heads % orig_kv_heads == 0
    if is_gqa and kv_heads == orig_kv_heads:
        repeat_factor = q_heads // orig_kv_heads
        key = key.repeat_interleave(repeat_factor, dim=1)
        value = value.repeat_interleave(repeat_factor, dim=1)

    return B, q_heads, L, E, S, orig_kv_heads, scale, is_gqa, key, value


def _reduce_gqa_gradients(
    grad_k,
    grad_v,
    is_gqa,
    b,
    orig_kv_heads,
    q_heads,
    s,
    qk_head_dim,
    v_head_dim,
):
    """Reduce GQA gradients back to original KV shapes.

    Args:
        grad_k (torch.Tensor): Key gradient tensor.
        grad_v (torch.Tensor): Value gradient tensor.
        is_gqa (bool): Whether grouped-query attention was used.
        b (int): Batch size.
        orig_kv_heads (int): Original number of KV heads.
        q_heads (int): Number of query heads.
        s (int): Sequence length.
        e (int): Head dimension.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (grad_k, grad_v) with original shapes.
    """
    if is_gqa:
        repeat_factor = q_heads // orig_kv_heads
        grad_k = grad_k.view(b, orig_kv_heads, repeat_factor, s, qk_head_dim).sum(dim=2)
        grad_v = grad_v.view(b, orig_kv_heads, repeat_factor, s, v_head_dim).sum(dim=2)
    return grad_k, grad_v


@register_decomposition(
    [torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward.default]
)
def scaled_dot_product_fused_attention_overrideable_backward_decomposition(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | None = None,
    grad_input_mask: list[bool] | None = None,
    out: torch.Tensor | None = None,
    logsumexp: torch.Tensor | None = None,
    cum_seq_q: torch.Tensor | None = None,
    cum_seq_k: torch.Tensor | None = None,
    max_q: int | None = None,
    max_k: int | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    philox_seed: torch.Tensor | None = None,
    philox_offset: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return attention gradients through NKI or primitive operations.

    Args:
        grad_out (torch.Tensor): Attention-output gradient.
        query (torch.Tensor): Query tensor shaped ``(B, H, L, E)``.
        key (torch.Tensor): Key tensor shaped ``(B, H_kv, S, E)``.
        value (torch.Tensor): Value tensor shaped ``(B, H_kv, S, D_v)``.
        attn_bias (torch.Tensor | None, optional): Bias. Defaults to ``None``.
        grad_input_mask (list[bool] | None, optional): Unused. Defaults to ``None``.
        out (torch.Tensor | None, optional): Required forward output. Defaults to ``None``.
        logsumexp (torch.Tensor | None, optional): Required forward LSE. Defaults to ``None``.
        cum_seq_q (torch.Tensor | None, optional): Unused. Defaults to ``None``.
        cum_seq_k (torch.Tensor | None, optional): Unused. Defaults to ``None``.
        max_q (int | None, optional): Unused. Defaults to ``None``.
        max_k (int | None, optional): Unused. Defaults to ``None``.
        dropout_p (float, optional): Dropout probability. Defaults to ``0.0``.
        is_causal (bool, optional): Apply causal masking. Defaults to ``False``.
        philox_seed (torch.Tensor, optional): Mask; one element is ignored. Defaults to ``None``.
        philox_offset (torch.Tensor | None, optional): Unused. Defaults to ``None``.
        scale (float | None, optional): Attention scale. Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]: Query, key,
            value, and optional attention-bias gradients.

    Raises:
        ValueError: If ``dropout_p`` is outside ``[0, 1]``.
    """
    can_use_nki = _can_use_nki_flash_attention_backward(
        query,
        key,
        value,
        attn_bias,
        dropout_p,
        scale=scale,
        is_causal=is_causal,
    )
    # Try NKI
    if can_use_nki:
        try:
            grad_q, grad_k, grad_v = _compute_attention_backward_nki(
                grad_out,
                query,
                key,
                value,
                out,
                logsumexp,
                is_causal,
                scale,
            )

            return grad_q, grad_k, grad_v, None

        except Exception as e:
            logger.debug("SDPA backward NKI kernel call failed with exception:", e)
            pass

    # Fallback to manual backward decomposition
    orig_k_shape = key.shape

    # Prepare common inputs
    B, q_heads, L, E, S, orig_kv_heads, scale, is_gqa, key, value = _prepare_backward_inputs(
        query, key, value, orig_k_shape, scale
    )

    if attn_bias is None:
        attn_bias = torch.zeros((1,), dtype=query.dtype, device=query.device)

    grad_q, grad_k, grad_v, grad_attn_bias = compute_attention_backward_decomposition(
        grad_out,
        query,
        key,
        value,
        attn_bias,
        out,
        logsumexp,
        scale,
        is_causal,
        dropout_p,
        philox_seed,
    )

    # Reduce gradients for GQA
    grad_k, grad_v = _reduce_gqa_gradients(
        grad_k,
        grad_v,
        is_gqa,
        B,
        orig_kv_heads,
        q_heads,
        S,
        E,
        value.shape[-1],
    )

    # Handle grad_attn_bias
    if grad_attn_bias is not None and grad_attn_bias.numel() == 1:
        grad_attn_bias = None

    return grad_q, grad_k, grad_v, grad_attn_bias


@register_decomposition([aten.scalar_tensor.default])
def scalar_tensor(
    value,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    """Decompose ``scalar_tensor`` into ``full`` for StableHLO support.

    Args:
        value (Number): Scalar value.
        dtype (torch.dtype | None, optional): Optional tensor dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout placeholder. Defaults to ``None``.
        device (torch.device | None, optional): Optional tensor device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory placeholder. Defaults to ``None``.

    Returns:
        torch.Tensor: Zero-dimensional tensor containing ``value``.
    """
    # Use full with empty shape to create a scalar tensor
    return torch.full((), value, dtype=dtype, device=device)


@register_decomposition([torch.ops.prims.scalar_tensor.default])
def prims_scalar_tensor(s, dtype=None, device=None):
    """Decompose ``prims.scalar_tensor`` into zero-dimensional ``full``.

    Args:
        s (Number): Scalar value to store.
        dtype (torch.dtype | None, optional): Optional tensor dtype. Defaults to ``None``.
        device (torch.device | None, optional): Optional tensor device. Defaults to ``None``.

    Returns:
        torch.Tensor: Zero-dimensional tensor containing ``s``.
    """
    return torch.full((), s, dtype=dtype, device=device)


def _both_tensors(self, other):
    """Wrap whichever operand is a Python scalar as a 0-d tensor."""
    ref = self if isinstance(self, torch.Tensor) else other
    if not isinstance(self, torch.Tensor):
        self = torch.full((), self, dtype=ref.dtype, device=ref.device)
    if not isinstance(other, torch.Tensor):
        other = torch.full((), other, dtype=ref.dtype, device=ref.device)
    return self, other


@register_decomposition([torch.ops.prims.shift_left.default])
def prims_shift_left(self, other):
    """Decompose ``prims.shift_left`` into ``bitwise_left_shift.Tensor``.

    Args:
        self (torch.Tensor | Number): Left operand; one operand must be a tensor.
        other (torch.Tensor | Number): Right operand; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise left-shifted values.
    """
    self, other = _both_tensors(self, other)
    return aten.bitwise_left_shift.Tensor(self, other)


@register_decomposition([torch.ops.prims.shift_right_arithmetic.default])
def prims_shift_right_arithmetic(self, other):
    """Decompose ``prims.shift_right_arithmetic`` into the ATen tensor overload.

    Args:
        self (torch.Tensor | Number): Left operand; one operand must be a tensor.
        other (torch.Tensor | Number): Right operand; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise arithmetic right-shifted values.
    """
    self, other = _both_tensors(self, other)
    return aten.bitwise_right_shift.Tensor(self, other)


def _bool_dim_reduce(op, name, self, dim, keepdim):
    """Run a bool ``max.dim`` or ``min.dim`` in int32 and cast the values back to bool."""
    if self.dtype != torch.bool:
        return NotImplemented
    if self.dim() > 0 and self.shape[dim] == 0:
        raise IndexError(
            f"{name}(): Expected reduction dim {dim % self.dim()} to have non-zero size."
        )
    values, indices = op(self.to(torch.int32), dim, keepdim)
    return values.to(torch.bool), indices


@register_decomposition([aten.max.dim])
def bool_max_dim_decomposition(self, dim, keepdim=False):
    """Compute bool ``max.dim`` in int32.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int): Dimension to reduce.
        keepdim (bool, optional): Keep the reduced dimension. Defaults to ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Bool values and int64 indices, or
            ``NotImplemented`` for other dtypes.

    Raises:
        IndexError: If the reduced dimension is empty.

    Note:
        neuronx-cc rejects the bool reduce with indices (NCC_EVRF064).
    """
    return _bool_dim_reduce(aten.max.dim, "max", self, dim, keepdim)


@register_decomposition([aten.min.dim])
def bool_min_dim_decomposition(self, dim, keepdim=False):
    """Compute bool ``min.dim`` in int32.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int): Dimension to reduce.
        keepdim (bool, optional): Keep the reduced dimension. Defaults to ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Bool values and int64 indices, or
            ``NotImplemented`` for other dtypes.

    Raises:
        IndexError: If the reduced dimension is empty.

    Note:
        neuronx-cc rejects the bool reduce with indices (NCC_EVRF064).
    """
    return _bool_dim_reduce(aten.min.dim, "min", self, dim, keepdim)


@register_decomposition([torch.ops.prims.remainder.default])
def prims_remainder(self, other):
    """Decompose ``prims.remainder`` into ``aten.remainder.Tensor``.

    Args:
        self (torch.Tensor | Number): Dividend; one operand must be a tensor.
        other (torch.Tensor | Number): Divisor; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise remainders.
    """
    self, other = _both_tensors(self, other)
    return aten.remainder.Tensor(self, other)


@register_decomposition([torch.ops.prims.bitwise_and.default])
def prims_bitwise_and(self, other):
    """Decompose ``prims.bitwise_and`` into ``aten.bitwise_and.Tensor``.

    Args:
        self (torch.Tensor | Number): Left operand; one operand must be a tensor.
        other (torch.Tensor | Number): Right operand; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise bitwise conjunction.
    """
    self, other = _both_tensors(self, other)
    return aten.bitwise_and.Tensor(self, other)


@register_decomposition([torch.ops.prims.bitwise_or.default])
def prims_bitwise_or(self, other):
    """Decompose ``prims.bitwise_or`` into ``aten.bitwise_or.Tensor``.

    Args:
        self (torch.Tensor | Number): Left operand; one operand must be a tensor.
        other (torch.Tensor | Number): Right operand; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise bitwise disjunction.
    """
    self, other = _both_tensors(self, other)
    return aten.bitwise_or.Tensor(self, other)


@register_decomposition([torch.ops.prims.bitwise_xor.default])
def prims_bitwise_xor(self, other):
    """Decompose ``prims.bitwise_xor`` into ``aten.bitwise_xor.Tensor``.

    Args:
        self (torch.Tensor | Number): Left operand; one operand must be a tensor.
        other (torch.Tensor | Number): Right operand; one operand must be a tensor.

    Returns:
        torch.Tensor: Elementwise bitwise exclusive disjunction.
    """
    self, other = _both_tensors(self, other)
    return aten.bitwise_xor.Tensor(self, other)


@register_decomposition([aten.copysign.Scalar])
def copysign_scalar(self, other):
    """Decompose ``copysign.Scalar`` through the tensor overload.

    The scalar reference otherwise reaches unsupported ``prims.signbit`` and
    ``where`` operations.

    Args:
        self (torch.Tensor): Tensor supplying magnitudes, dtype, and device.
        other (Number): Scalar supplying the result sign.

    Returns:
        torch.Tensor: Values with magnitudes from ``self`` and sign from ``other``.
    """
    other = torch.full((), other, dtype=self.dtype, device=self.device)
    return aten.copysign.Tensor(self, other)


@register_decomposition([aten.logaddexp2])
def logaddexp2_decomposition(self, other):
    """Compute base-two log-add-exp with the shared reference helper.

    Args:
        self (torch.Tensor): First input.
        other (torch.Tensor): Second input.

    Returns:
        torch.Tensor: Elementwise ``log2(2**self + 2**other)`` values in the promoted dtype.

    Note:
        Computes in float32 before casting to the promoted input dtype.
    """
    return logaddexp2_ref(self, other)


@register_decomposition(
    [aten.linspace.Scalar_Tensor, aten.linspace.Tensor_Scalar, aten.linspace.Tensor_Tensor]
)
def linspace_decomposition(
    start,
    end,
    steps,
    *,
    dtype=None,
    device=None,
    layout=torch.strided,
    pin_memory=False,
    requires_grad=False,
):
    """Decompose ``linspace`` into device-local ``arange`` interpolation.

    Args:
        start (Number | torch.Tensor): First output value.
        end (Number | torch.Tensor): Last output value.
        steps (int): Number of output values.
        dtype (torch.dtype | None, optional): Output dtype. Defaults to ``None``.
        device (torch.device | None, optional): Output or inferred tensor device. Defaults to
            ``None``.
        layout (torch.layout, optional): Unused layout. Defaults to ``torch.strided``.
        pin_memory (bool, optional): Unused pinning option. Defaults to ``False``.
        requires_grad (bool, optional): Unused gradient option. Defaults to ``False``.

    Returns:
        torch.Tensor: Empty for nonpositive steps, ``start`` for one step, or evenly spaced
            values including both endpoints otherwise.

    Note:
        Computes interpolation in float64 before casting to ``dtype``.
    """
    # Infer device from tensor inputs when not explicitly provided
    if device is None:
        if isinstance(start, torch.Tensor):
            device = start.device
        elif isinstance(end, torch.Tensor):
            device = end.device

    dtype = dtype or torch.get_default_dtype()

    if steps == 0:
        return torch.full((0,), 0, dtype=dtype, device=device)
    if steps == 1:
        if isinstance(start, torch.Tensor):
            return start.to(dtype=dtype, device=device).reshape(1)
        return torch.full((1,), start, dtype=dtype, device=device)

    # Cast start/end to float64 for precision
    start = start.to(torch.float64) if isinstance(start, torch.Tensor) else float(start)
    end = end.to(torch.float64) if isinstance(end, torch.Tensor) else float(end)

    step = (end - start) / (steps - 1)
    rg = torch.arange(0, steps, device=device, dtype=torch.float64)

    # Use lerp-style computation for endpoint accuracy
    out = torch.where(
        rg < steps / 2,
        start + step * rg,
        end - step * ((steps - 1) - rg),
    )
    return out.to(dtype)


@register_decomposition([aten.index_copy.default])
def index_copy(
    input: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """Decompose index_copy into functional scatter.

    Args:
        input (torch.Tensor): Input tensor to copy into.
        dim (int): Dimension along which to index.
        index (torch.Tensor): Indices of elements to copy.
        source (torch.Tensor): Source tensor to copy from.

    Returns:
        torch.Tensor: Result with source values scattered into input.

    Note:
        For a zero-dimensional input, returns ``source`` reshaped to the input shape without
        using ``index``. The normalized ``dim`` does not affect the result.
    """
    if dim < 0:
        dim = input.dim() + dim

    # 0-d (scalar) tensors: scatter requires ≥1-d, so handle directly.
    # CPU semantics: dim must be 0, index has one element (value 0),
    # source is 0-d → result is the source value with input's shape.
    if input.dim() == 0:
        return source.reshape(input.shape)

    # Build target shape: 1s everywhere except at dim where we keep index size
    target_shape = [1] * source.dim()
    target_shape[dim] = index.numel()
    index_expanded = index.view(target_shape).expand(source.shape)
    return torch.scatter(input, dim, index_expanded, source)


def _unravel_flat_index(flat_idx, shape):
    """Unravel row-major flat indices into per-dimension coordinate tensors.

    Returns a list of len(shape) tensors; entry i holds the coordinate along
    dim i for each flat index. For 1-D shapes the flat index is the coordinate.
    """
    if len(shape) == 1:
        return [flat_idx]
    coords = []
    for i, dim_size in enumerate(shape):
        stride = 1
        for d in shape[i + 1 :]:
            stride *= d
        coords.append((flat_idx // stride) % dim_size)
    return coords


def _apply_fill_value(coords, size, count, fill_value, device):
    """Overwrite padding slots (position >= count) of each coord with fill_value."""
    if fill_value is None:
        return coords
    fill_mask = torch.arange(size, device=device) >= count
    return [torch.where(fill_mask, fill_value, c) for c in coords]


def _nonzero_with_count_nki(mask, shape, size, fill_value):
    """NKI-backed nonzero: flat indices via nisa.nonzero_with_count, then unravel.

    Args:
        mask: boolean tensor (tensor != 0), same shape as the input.
        shape: original input shape, for unraveling flat indices to coords.
        size: fixed output length.
        fill_value: value for padding slots (positions >= count); None to skip.

    Returns (indices[size, ndim] long, count) matching nonzero_with_count.
    """
    numel = mask.numel()
    device = mask.device
    logical_neuron_cores = int(get_logical_neuron_cores())

    # int32 mask avoids float edge cases; the wrapper handles chunk padding.
    indices_1n, count_11 = _wrapped_nonzero[(logical_neuron_cores,)](
        mask.to(torch.int32).reshape(1, numel)
    )
    flat_idx = indices_1n.reshape(numel)
    count = count_11.reshape(())

    # Trim/pad the flat-index buffer to exactly ``size`` slots.
    fi = flat_idx[:size] if size <= numel else F.pad(flat_idx, (0, size - numel))

    coords = _unravel_flat_index(fi, shape)
    coords = _apply_fill_value(coords, size, count, fill_value, device)

    result = torch.stack([c.to(torch.long) for c in coords], dim=1)
    return result, count


def nonzero_with_count(
    tensor: torch.Tensor,
    size: int,
    fill_value: int = -1,
    with_count: bool = False,
) -> tuple[torch.Tensor, int]:
    """Find nonzero coordinates with an optional fixed-size result.

    Uses an NKI fast path when available. Otherwise, uses per-last-dimension cumulative
    sums and scatter additions so reduction sizes remain below ``numel``.

    Args:
        tensor (torch.Tensor): Input tensor.
        size (int | None): Number of coordinate rows, or ``None`` to use the nonzero count.
        fill_value (int, optional): Coordinate used to pad unused rows. Defaults to ``-1``.
        with_count (bool, optional): Whether to return the scalar nonzero count with the indices.
            Defaults to ``False``.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: Coordinate rows of shape
            ``(size, tensor.ndim)``, optionally paired with the scalar nonzero count.
    """
    mask = tensor != 0
    num_nonzero = mask.sum()

    if size is None:
        size = num_nonzero

    # A 0-d input has no dimension to index. CPU returns shape (n, 0). The
    # coords path below cannot build this, because torch.stack needs one tensor.
    if tensor.dim() == 0:
        result = torch.zeros((size, 0), dtype=torch.long, device=tensor.device)
        if with_count:
            return result, num_nonzero
        return result

    if tensor.numel() == 0 or size == 0:
        # An empty input has no nonzero element, so every slot is padding.
        # Reuse the shared helper to apply fill_value the same way as below.
        coords = [torch.zeros(size, dtype=torch.long, device=tensor.device) for _ in tensor.shape]
        coords = _apply_fill_value(coords, size, num_nonzero, fill_value, tensor.device)
        result = torch.stack(coords, dim=1)
        if with_count:
            return result, num_nonzero
        else:
            return result

    # 0-dim (scalar) tensor: output is [count, 0] — no coordinates to report.
    if tensor.dim() == 0:
        result = torch.empty(size, 0, dtype=torch.long, device=tensor.device)
        if with_count:
            return result, num_nonzero
        else:
            return result

    # --- NKI fast path (Trn2/Trn3): flat nonzero via nisa.nonzero_with_count ---
    # Avoids the cumsum/scatter_add reduce_window blowup that dominates compile
    # time for large inputs. Falls back to the decomposition below on failure.
    if _has_nki_nonzero:
        try:
            result, count = _nonzero_with_count_nki(mask, tensor.shape, size, fill_value)
            if with_count:
                return result, count
            return result
        except Exception as e:
            logger.debug("NKI nonzero path failed, falling back to decomposition: %s", e)

    shape = tensor.shape
    ndim = len(shape)
    C = shape[-1]
    device = tensor.device
    mask_f = mask.float()

    # --- Per-slice (along last dim): cumsum → scatter_add ---
    # reduce_window size = C

    # Within-slice rank of each element (1-based)
    rank = torch.cumsum(mask_f, dim=-1)

    # Scatter column index into per-slice output at rank position
    positions = torch.clamp(rank - 1, 0, C - 1).to(torch.long)
    col_src = torch.arange(C, device=device).float()
    col_values = torch.where(mask, col_src, 0.0)

    col_per_slice = torch.zeros_like(mask_f)
    col_per_slice = col_per_slice.scatter_add(-1, positions, col_values)
    # col_per_slice[..., k] = column of k-th nonzero in that slice

    # --- Global assembly ---
    # reduce_window size = prod(shape[:-1])

    slice_counts = mask_f.sum(dim=-1)  # shape[:-1]
    slice_offsets = torch.cumsum(slice_counts.flatten(), dim=0)  # [prod(shape[:-1])]
    offset_before = slice_offsets - slice_counts.flatten()

    # k-th slot in each slice → global position = offset_before + k
    k = torch.arange(C, device=device).float()
    global_pos = k + offset_before.reshape(shape[:-1] + (1,))
    valid = (k < slice_counts.unsqueeze(-1)) & (global_pos < size)
    global_pos = torch.clamp(global_pos, 0, size - 1).to(torch.long)

    # Scatter col coordinates into [size] output
    col_vals = torch.where(valid, col_per_slice, 0.0)
    out_col = torch.zeros(size, dtype=torch.float, device=device)
    out_col = out_col.scatter_add(0, global_pos.flatten(), col_vals.flatten())

    # Scatter leading-dim indices into [size] output
    # For N-d, the "row" is the flat index into shape[:-1]
    row_src = torch.arange(slice_counts.numel(), device=device).float()
    row_src = row_src.reshape(shape[:-1] + (1,)).expand_as(mask_f)
    row_vals = torch.where(valid, row_src, 0.0)
    out_row = torch.zeros(size, dtype=torch.float, device=device)
    out_row = out_row.scatter_add(0, global_pos.flatten(), row_vals.flatten())

    # Build coordinates
    if ndim == 1:
        coords = [out_col.to(torch.long)]
    else:
        # out_row is the flat index into the leading dims; unravel it and append
        # the within-slice column coordinate.
        coords = _unravel_flat_index(out_row.to(torch.long), shape[:-1])
        coords.append(out_col.to(torch.long))

    coords = _apply_fill_value(coords, size, num_nonzero, fill_value, device)

    result = torch.stack(coords, dim=1)
    if with_count:
        return result, num_nonzero
    else:
        return result


@register_decomposition([aten.nonzero_static.default])
def nonzero_static_decomposition(
    tensor: torch.Tensor,
    size: int,
    fill_value: int = -1,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Decompose ``nonzero_static`` into fixed-size ``nonzero_with_count`` indexing.

    Args:
        tensor (torch.Tensor): Input tensor.
        size (int): Fixed number of index rows to return.
        fill_value (int, optional): Padding coordinate. Defaults to ``-1``.
        out (torch.Tensor | None, optional): Unused output placeholder. Defaults to ``None``.

    Returns:
        torch.Tensor: Fixed-size nonzero indices padded with ``fill_value``.
    """
    return nonzero_with_count(tensor, size=size, fill_value=fill_value)


@register_decomposition([aten.linalg_vector_norm.default])
def linalg_vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    """Decompose ``linalg.vector_norm`` into reductions and elementwise powers.

    Args:
        x (torch.Tensor): Floating-point or complex input tensor.
        ord (Number, optional): Norm order. Defaults to ``2``.
        dim (int | Sequence[int] | None, optional): Dimensions to reduce. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions. Defaults to ``False``.
        dtype (torch.dtype | None, optional): Optional non-narrowing computation dtype. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Vector norm over the requested dimensions.

    Raises:
        RuntimeError: If the input or requested dtype is invalid or narrows the input.

    Note:
        Nonzero orders propagate NaNs; negative-order norms containing zeros return zero.
    """
    # Check input dtype
    if not (x.dtype.is_floating_point or x.dtype.is_complex):
        raise RuntimeError(
            "linalg.vector_norm: Expected a floating point or complex tensor as input. "
            f"Got {x.dtype}"
        )

    # Check dtype parameter
    if dtype is not None:
        if not (dtype.is_floating_point or dtype.is_complex):
            raise RuntimeError(
                f"linalg.vector_norm: dtype should be floating point or complex. Got {dtype}"
            )

        if dtype.is_complex != x.dtype.is_complex:
            expected = "complex" if x.dtype.is_complex else "real"
            raise RuntimeError(
                f"linalg.vector_norm: dtype should be {expected} for {expected} inputs. Got {dtype}"
            )

        # Check for narrowing conversion
        dtype_size = torch.finfo(dtype).bits
        x_dtype_size = torch.finfo(x.dtype).bits
        if dtype_size < x_dtype_size:
            raise RuntimeError(
                f"linalg.vector_norm: the dtype of the input ({x.dtype}) should be convertible "
                f"without narrowing to the specified dtype ({dtype})"
            )

    if dtype is not None:
        x = x.to(dtype)

    if ord == 0.0:
        return torch.sum(torch.ne(x, 0.0), dim=dim, keepdim=keepdim, dtype=dtype)
    elif ord == float("inf"):
        result = torch.amax(torch.abs(x), dim=dim, keepdim=keepdim)
    elif ord == float("-inf"):
        result = torch.amin(torch.abs(x), dim=dim, keepdim=keepdim)
    else:
        x_abs = torch.abs(x)
        result = torch.pow(torch.sum(torch.pow(x_abs, ord), dim=dim, keepdim=keepdim), 1.0 / ord)

        # Handle negative ord with zeros
        if ord < 0:
            has_zero = torch.sum(torch.eq(x, 0), dim=dim, keepdim=keepdim) > 0
            result = torch.where(has_zero, torch.zeros_like(result), result)

    # Handle NaNs
    has_nan = torch.sum(torch.isnan(x), dim=dim, keepdim=keepdim) > 0
    result = torch.where(has_nan, torch.full_like(result, float("nan")), result)

    return result


@register_decomposition([aten.sigmoid_backward.default])
def sigmoid_backward_decomposition(grad_output, output):
    """Decompose sigmoid_backward into primitive ops.

    Args:
        grad_output (torch.Tensor): Gradient of the output.
        output (torch.Tensor): Output from forward pass (sigmoid(x)).

    Returns:
        torch.Tensor: Gradient with respect to input.
    """
    return grad_output * (output * (1 - output))


@register_decomposition([aten.silu_backward.default])
def silu_backward_decomposition(grad_output, x):
    """Decompose SiLU backward into float32 sigmoid primitives to preserve bf16 precision.

    The upcast protects the ``1 - sigmoid_x`` term and its multiplication chain.

    Args:
        grad_output (torch.Tensor): Output gradient.
        x (torch.Tensor): Forward input tensor.

    Returns:
        torch.Tensor: Input gradient cast back to the original gradient dtype.
    """
    orig_dtype = grad_output.dtype
    grad_output = grad_output.to(torch.float32)
    x = x.to(torch.float32)
    sigmoid_x = torch.sigmoid(x)
    return (grad_output * sigmoid_x * (1 + x * (1 - sigmoid_x))).to(orig_dtype)


def _slice_backward_default(grad_output, input_sizes, dim, start, end, step):
    """Fallback equivalent to PyTorch's default slice_backward: zeros + slice_scatter."""
    grad_input = grad_output.new_zeros(input_sizes)
    return torch.slice_scatter(grad_input, grad_output, dim, start, end, step)


def _slice_backward_strided(grad_output, input_sizes, dim, start, end, step):
    """Place a strided slice gradient with pads only, or use ``slice_scatter``."""
    rank = len(input_sizes)
    d = dim + rank if dim < 0 else dim
    if not (0 <= d < rank and grad_output.dim() == rank):
        return _slice_backward_default(grad_output, input_sizes, dim, start, end, step)
    full = input_sizes[d]
    count = grad_output.shape[d]
    inner = input_sizes[d + 1 :]
    if not all(isinstance(v, int) for v in (full, count, start, end, step, *inner)) or step <= 0:
        return _slice_backward_default(grad_output, input_sizes, dim, start, end, step)
    # Keep slice_scatter when the inner dims hold data. Its scatter copies whole rows there.
    if math.prod(inner) != 1:
        return _slice_backward_default(grad_output, input_sizes, dim, start, end, step)
    low = _clamp_slice_bound(start, full)
    high = max(low, _clamp_slice_bound(end, full))
    if count != -(-(high - low) // step):
        return _slice_backward_default(grad_output, input_sizes, dim, start, end, step)
    if count == 0:
        return grad_output.new_zeros(input_sizes)
    if count == 1:
        return torch.ops.aten.constant_pad_nd.default(
            grad_output, _pad_spec(rank, d, low, full - low - 1), 0
        )

    # Put each element at offset k in a group of step slots. Then shift the groups to low.
    # Keep the shift nonzero. neuronx-cc makes a slow strided write when the shift is zero.
    k = 1 if low == 0 else 0
    grad = grad_output.unsqueeze(d + 1)
    grad = torch.ops.aten.constant_pad_nd.default(
        grad, _pad_spec(rank + 1, d + 1, k, step - 1 - k), 0
    )
    grad = grad.flatten(d, d + 1)
    shift = low - k
    keep_start, keep_end = max(shift, 0), min(shift + count * step, full)
    grad = grad.narrow(d, keep_start - shift, keep_end - keep_start)
    return torch.ops.aten.constant_pad_nd.default(
        grad, _pad_spec(rank, d, keep_start, full - keep_end), 0
    )


@register_decomposition([aten.slice_backward.default])
def slice_backward_decomposition(grad_output, input_sizes, dim, start, end, step):
    """Decompose ``slice_backward`` into padding when possible.

    Args:
        grad_output (torch.Tensor): Gradient of the sliced output.
        input_sizes (Sequence[int]): Shape of the original input.
        dim (int): Sliced dimension.
        start (int): Slice start index.
        end (int): Slice end index.
        step (int): Slice stride.

    Returns:
        torch.Tensor: Gradient padded to ``input_sizes``.

    Note:
        Uses ``constant_pad_nd`` to avoid an indirect StableHLO scatter. For ``step > 1``, when
            each dim after ``dim`` has size 1, a pad first puts ``step - 1`` zeros between
            gradient elements. Other strided, symbolic, or invalid arguments use ``slice_scatter``.
    """
    if step != 1:
        return _slice_backward_strided(grad_output, input_sizes, dim, start, end, step)

    if dim < 0:
        dim = len(input_sizes) + dim

    full = input_sizes[dim]
    start_clamped = _clamp_slice_bound(start, full)
    end_clamped = max(start_clamped, _clamp_slice_bound(end, full))

    low = start_clamped
    high = full - end_clamped
    if low < 0 or high < 0:
        return _slice_backward_default(grad_output, input_sizes, dim, start, end, step)

    pad = _pad_spec(len(input_sizes), dim, low, high)
    return torch.ops.aten.constant_pad_nd.default(grad_output, pad, 0)


# Largest destination (bytes) up to which a slice write is lowered as pad + select; larger
# ones keep torch-mlir's scatter. Overridable via TORCH_NEURONX_SLICE_SCATTER_PAD_SELECT_MAX_BYTES.
SLICE_SCATTER_PAD_SELECT_MAX_BYTES_DEFAULT = 1 << 20


def _slice_scatter_prefers_pad_select(dst) -> bool:
    """pad + select streams the whole destination but skips the scatter's per-row descriptor
    DMA, so it only wins on small destinations; a symbolic size keeps the scatter (no guard)."""
    numel = dst.numel()
    if not isinstance(numel, int):
        return False
    max_bytes = _getenv_int(
        "TORCH_NEURONX_SLICE_SCATTER_PAD_SELECT_MAX_BYTES",
        SLICE_SCATTER_PAD_SELECT_MAX_BYTES_DEFAULT,
    )
    return numel * dst.element_size() <= max_bytes


@register_decomposition([aten.slice_scatter.default])
def slice_scatter_decomposition(input, src, dim=0, start=None, end=None, step=1):
    """Decompose a static contiguous slice write into padding and selection.

    Args:
        input (torch.Tensor): Destination-shaped input tensor.
        src (torch.Tensor): Values to write into the selected slice.
        dim (int, optional): Slice dimension. Defaults to ``0``.
        start (int | None, optional): Inclusive start index. Defaults to ``None``.
        end (int | None, optional): Exclusive end index. Defaults to ``None``.
        step (int, optional): Slice step. Defaults to ``1``.

    Returns:
        torch.Tensor | NotImplemented: Fresh updated tensor, or ``NotImplemented`` for
            symbolic, strided, invalid-dimension, or large-destination writes.

    Note:
        Small dense writes avoid descriptor-generated StableHLO scatter DMA. Empty writes
        return a clone of ``input``. Full-span and partial writes cast ``src`` to the input
        dtype. The full-span result is also a fresh clone.
    """
    rank = input.dim()
    d = dim + rank if dim < 0 else dim
    if not 0 <= d < rank:
        return NotImplemented

    full = input.shape[d]
    low = 0 if start is None else start
    high = full if end is None else end
    # Comparing a symbolic bound would plant a guard, or raise on an unbacked symint.
    if not all(isinstance(v, int) for v in (step, full, low, high)):
        return NotImplemented
    if step != 1:
        return NotImplemented

    low = _clamp_slice_bound(low, full)
    high = max(low, _clamp_slice_bound(high, full))  # an inverted range is empty, not negative

    # aten returns a fresh tensor, so neither short circuit may hand back an input.
    if high == low:
        return input.clone()

    # select would type-promote; aten casts src into the destination instead.
    if low == 0 and high == full:
        return src.to(input.dtype).clone()

    if not _slice_scatter_prefers_pad_select(input):
        return NotImplemented

    return _pad_select_span(input, src.to(input.dtype), d, low, high)


def _argsort_via_topk(x):
    """Ascending argsort of a 1D tensor via topk (sort/argsort don't lower on Neuron;
    topk does). Unstable, but callers only need equal values contiguous. (PR #1116.)"""
    return torch.topk(x, x.shape[0], largest=False, sorted=True)[1]


def _embedding_dense_backward_index_add(
    grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
):
    """Small-table path: fp32 index_add into an [E, D] accumulator."""
    embed_dim = grad_output.shape[-1]
    indices_flat = indices.reshape(-1).to(torch.int64)
    grad_flat = grad_output.reshape(-1, embed_dim).to(torch.float32)

    if scale_grad_by_freq:
        counts = torch.zeros(num_weights, dtype=torch.float32, device=grad_flat.device)
        ones = torch.ones_like(indices_flat, dtype=torch.float32)
        counts = counts.index_add(0, indices_flat, ones)
        counts = torch.clamp(counts, min=1.0)
        grad_flat = grad_flat * (1.0 / counts)[indices_flat].unsqueeze(-1)

    # Zero out gradients for padding positions. Use where, not a 0/1 multiply: aten skips
    # these positions, so a NaN gradient at a padding position must not reach the row.
    if padding_idx >= 0:
        keep = (indices_flat != padding_idx).unsqueeze(-1)
        grad_flat = torch.where(keep, grad_flat, torch.zeros_like(grad_flat))

    grad_weight = torch.zeros(num_weights, embed_dim, dtype=torch.float32, device=grad_flat.device)
    grad_weight = grad_weight.index_add(0, indices_flat, grad_flat)
    return grad_weight.to(grad_output.dtype)


def _embedding_dense_backward_nki(
    grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
):
    """Large-table path: per-tile-dedup NKI scatter; bounds scratchpad to small tiles."""
    embed_dim = grad_output.shape[-1]
    indices_flat = indices.reshape(-1).to(torch.int64)
    grad_flat = grad_output.reshape(-1, embed_dim)

    if scale_grad_by_freq:
        counts = torch.zeros(num_weights, dtype=torch.float32, device=grad_flat.device)
        ones = torch.ones_like(indices_flat, dtype=torch.float32)
        counts = counts.index_add(0, indices_flat, ones)
        counts = torch.clamp(counts, min=1.0)
        grad_flat = grad_flat * (1.0 / counts)[indices_flat].unsqueeze(-1).to(grad_flat.dtype)

    # Zero out gradients for padding positions. See _embedding_dense_backward_index_add.
    if padding_idx >= 0:
        keep = (indices_flat != padding_idx).unsqueeze(-1)
        grad_flat = torch.where(keep, grad_flat, torch.zeros_like(grad_flat))

    # Sort so each index's duplicates are contiguous (the kernel dedups within a tile
    # and carries the running sum across tile boundaries). int32 indices for the
    # kernel's indirect addressing (vocab fits int32).
    order = _argsort_via_topk(indices_flat)
    idx_i32 = indices_flat[order].to(torch.int32)
    src = grad_flat[order].contiguous()

    # D-shard the [E, D] table across logical cores (each owns a disjoint column
    # slice). Launch gridless if embed_dim is not divisible by the core count (the
    # kernel splits D evenly, and it must not declare a contradicting LNC).
    logical_neuron_cores = int(get_logical_neuron_cores())
    grid = (logical_neuron_cores,) if embed_dim % logical_neuron_cores == 0 else ()
    return wrapped_embedding_dense_backward_nki[grid](num_weights, idx_i32, src)


@register_decomposition([aten.embedding_dense_backward.default])
def embedding_dense_backward_decomposition(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int,
    padding_idx: int,
    scale_grad_by_freq: bool,
) -> torch.Tensor:
    """Decompose embedding backward into index-add or NKI scatter operations.

    Args:
        grad_output (torch.Tensor): Gradients for the embedding lookups.
        indices (torch.Tensor): Embedding row indices.
        num_weights (int): Number of embedding rows.
        padding_idx (int): Nonnegative row excluded from accumulation; a negative value
            disables padding-row exclusion.
        scale_grad_by_freq (bool): Whether to divide gradients by index frequency.

    Returns:
        torch.Tensor: Dense embedding-weight gradient.

    Note:
        Tables at or below ``TORCH_NEURONX_EMBEDDING_BWD_NKI_THRESHOLD`` use an ``fp32``
            index-add accumulator; larger tables use the bounded-scratchpad NKI path. The
            default ``2**28``-element threshold corresponds to a 1 GiB fp32 accumulator.
    """
    threshold = _getenv_int("TORCH_NEURONX_EMBEDDING_BWD_NKI_THRESHOLD", 2**28)
    embed_dim = grad_output.shape[-1]
    if num_weights * embed_dim <= threshold:
        return _embedding_dense_backward_index_add(
            grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
        )
    return _embedding_dense_backward_nki(
        grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
    )


@register_decomposition([aten.linear_backward])
def linear_backward_decomposition(input_, grad_output_, weight_, output_mask):
    """Decompose a linear backward pass into two-dimensional matrix products.

    Args:
        input_ (torch.Tensor): Forward input tensor.
        grad_output_ (torch.Tensor): Output gradient.
        weight_ (torch.Tensor): Forward weight matrix.
        output_mask (list[bool]): Requested input, weight, and bias gradients.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]: Input,
            weight, and bias gradients. The input gradient follows its mask; weight and
            bias are computed together when either of their masks is true.
    """
    grad_input = None
    grad_weight = None
    grad_bias = None
    # Cast the weight to the grad dtype (the backward matmul runs in the low-precision
    # dtype anyway; the fp32 master is only used by the optimizer, outside this graph).
    if weight_ is not None and weight_.dtype != grad_output_.dtype:
        weight_ = weight_.to(grad_output_.dtype)
    if output_mask[0]:
        grad_input = torch.matmul(grad_output_, weight_)
    if output_mask[1] or output_mask[2]:
        # Must compute both grad_weight and grad_bias together to match PyTorch meta registration.
        # Flatten leading dims to a single batch dim and use a 2D mm so neuronx-cc sees a clean
        # reshape/transpose/dot_general instead of a unit-dim 4D transpose chain.
        n = grad_output_.shape[-1]
        k = input_.shape[-1]
        grad_output_2d = grad_output_.reshape(-1, n)
        input_2d = input_.reshape(-1, k)
        grad_weight = torch.mm(grad_output_2d.t(), input_2d)
        if grad_output_.ndim == 1:
            grad_bias = grad_output_.clone()
        else:
            grad_bias = torch.sum(grad_output_, dim=tuple(range(grad_output_.ndim - 1)))
    return (grad_input, grad_weight, grad_bias)


@register_decomposition([aten._foreach_pow.Scalar])
def _foreach_pow_scalar(tensors, exponent):
    """Decompose _foreach_pow.Scalar into individual pow operations"""
    return [torch.pow(t, exponent) for t in tensors]


@register_decomposition([aten._foreach_pow.ScalarAndTensor])
def _foreach_pow_scalar_and_tensor(scalar, exponents):
    """Decompose _foreach_pow.ScalarAndTensor (scalar ** tensor_list)"""
    return [torch.pow(scalar, e) for e in exponents]


@register_decomposition([aten._foreach_neg.default])
def _foreach_neg_decomp(self):
    return [torch.neg(t) for t in self]


@register_decomposition([aten._foreach_reciprocal.default])
def _foreach_reciprocal_decomp(self):
    return [torch.reciprocal(t) for t in self]


@register_decomposition([aten._foreach_abs.default])
def _foreach_abs_decomp(self):
    return [torch.abs(t) for t in self]


@register_decomposition([aten.__rshift__.Scalar])
def rshift_scalar_decomp(x, shift):
    """Decompose scalar right shift into floor division by a power of two.

    Args:
        x (torch.Tensor): Integer tensor to shift.
        shift (int): Number of bits to shift right.

    Returns:
        torch.Tensor: Floor-divided values cast to the input dtype.
    """
    divisor = 2**shift
    return torch.div(x, divisor, rounding_mode="floor").to(x.dtype)


# aten::__lshift__ is the operator form (`x << y`) of bitwise_left_shift and is
# semantically identical to it. Only aten::__rshift__.Tensor has a StableHLO
# conversion pattern, so route the left shifts to bitwise_left_shift, whose
# pattern (stablehlo.shift_left) already exists — otherwise `x << y` under
# torch.compile fails to lower while `x >> y` succeeds.
@register_decomposition([aten.__lshift__.Tensor, aten.__lshift__.Scalar])
def lshift_decomp(x, shift):
    """Decompose operator-form left shift into ``bitwise_left_shift``.

    Args:
        x (torch.Tensor): Integer tensor to shift.
        shift (int | torch.Tensor): Number of bits to shift left.

    Returns:
        torch.Tensor: Bitwise left-shifted values.

    Note:
        The operator-form left shift lacks the StableHLO conversion available to the bitwise
            overload.
    """
    return torch.bitwise_left_shift(x, shift)


@register_decomposition([aten.as_strided_scatter.default])
def as_strided_scatter_decomp(input, src, size, stride, storage_offset=0):
    """Decompose ``as_strided_scatter`` into padding and selection or indexed copying.

    Args:
        input (torch.Tensor): Tensor providing the destination values and logical layout.
        src (torch.Tensor): Values written into the strided view.
        size (Sequence[int]): Shape of the destination view.
        stride (Sequence[int]): Storage strides of the destination view.
        storage_offset (int | None, optional): Starting storage offset. Defaults to ``0``.

    Returns:
        torch.Tensor: Updated tensor in the input's logical layout.

    Note:
        Contiguous writes pad ``src`` and select it into the destination span. Other layouts
        use ``index_copy`` with one index per written element.
    """
    if storage_offset is None:
        storage_offset = 0

    # The write addresses storage, not logical order; see _flatten_in_storage_order.
    input_flat, base_shape, inverse = _flatten_in_storage_order(input)

    if _is_static_contiguous_access(size, stride, storage_offset):
        numel_out = math.prod(size)
        # Defensive: a view past the end of storage is invalid per aten anyway.
        if storage_offset + numel_out <= input_flat.numel():
            result = _pad_select_span(
                input_flat,
                torch.reshape(src, (-1,)).to(input_flat.dtype),
                0,
                storage_offset,
                storage_offset + numel_out,
            )
            out = torch.reshape(result, base_shape)
            return out if inverse is None else out.permute(inverse)

    src_flat = src.flatten().to(input_flat.dtype)

    # Compute linear indices for strided view
    idx = input.new_zeros(size, dtype=torch.long)

    for dim, s in enumerate(size):
        arange = torch.arange(s, dtype=torch.long, device=input.device)
        view_shape = [1] * len(size)
        view_shape[dim] = -1
        idx = idx + arange.view(view_shape) * stride[dim]

    flat_indices = idx.flatten() + storage_offset

    out = input_flat.index_copy(0, flat_indices, src_flat).reshape(base_shape)
    return out if inverse is None else out.permute(inverse)


def _blocked_prefix_sum(x):
    # Inclusive prefix sum over a 1-D tensor. A flat cumsum lowers to an [N, N]
    # triangular matmul; block into [R, C] with C ~ sqrt(N) so compile cost is
    # ~sqrt(N), not N^2. Stays in fp32, like the flat cumsum.
    n = x.shape[0]
    c = int(math.isqrt(n - 1)) + 1  # ceil(sqrt(n)) for n >= 1
    r = (n + c - 1) // c
    pad = r * c - n
    if pad:
        x = torch.cat([x, x.new_zeros(pad)])
    xm = x.reshape(r, c)
    tri_c = torch.ones(c, c, dtype=xm.dtype, device=xm.device).triu()
    row_csum = torch.matmul(xm, tri_c)  # inclusive within each row
    tri_r = torch.ones(r, r, dtype=xm.dtype, device=xm.device).triu(1)  # exclusive over rows
    row_offset = torch.matmul(row_csum[:, -1], tri_r)
    full = row_csum + row_offset.unsqueeze(1)
    return full.reshape(-1)[:n]


def _true_rank(mask_flat):
    """Return ``(is_true, rank)``; ``rank[i]`` counts the True positions before ``i``."""
    if mask_flat.numel() == 0:
        return mask_flat.to(torch.bool), mask_flat.to(torch.int64)
    csum = _blocked_prefix_sum(mask_flat.to(torch.float32))
    prev = torch.cat([csum.new_zeros(1), csum[:-1]])
    return (csum - prev) > 0.5, torch.clamp(csum - 1.0, min=0).to(torch.int64)


# Above this one-hot size, the row backward uses index_add.
_ROW_ONEHOT_MAX_NUMEL = 1 << 24


def _is_row_broadcast(mask, shape):
    # A traced expand keeps stride 0.
    if mask.dim() == 0 or len(shape) == 0 or shape[-1] <= 1:
        return False
    if mask.shape[-1] == 1:
        return True
    return tuple(mask.shape) == tuple(shape) and mask.stride(-1) == 0


def _masked_scatter_rows(self, row_mask, source):
    """masked_scatter for a mask with one flag per row of ``self``."""
    shape = self.shape
    H = shape[-1]
    self_rows = self.reshape(-1, H)
    src_flat = source.flatten()
    n_src_rows = src_flat.numel() // H
    if self_rows.shape[0] == 0 or n_src_rows == 0:
        return self.clone()
    src_rows = src_flat[: n_src_rows * H].reshape(n_src_rows, H)
    is_true, rank = _true_rank(row_mask.broadcast_to(tuple(shape[:-1])).reshape(-1))
    picked = torch.index_select(src_rows, 0, torch.clamp(rank, max=n_src_rows - 1))
    return torch.where(is_true.unsqueeze(1), picked.to(self.dtype), self_rows).reshape(shape)


def _masked_scatter_backward_rows(grad_output, row_mask, sizes):
    """Gradient of :func:`_masked_scatter_rows` w.r.t. ``source``."""
    numel = math.prod(sizes)
    H = grad_output.shape[-1]
    n_src_rows = numel // H
    if numel == 0 or n_src_rows == 0:
        return grad_output.new_zeros(sizes)
    grad_rows = grad_output.reshape(-1, H)
    if grad_rows.shape[0] == 0:
        return grad_output.new_zeros(sizes)
    rows_shape = tuple(grad_output.shape[:-1])
    is_true, rank = _true_rank(row_mask.broadcast_to(rows_shape).reshape(-1))
    if n_src_rows * grad_rows.shape[0] <= _ROW_ONEHOT_MAX_NUMEL:
        # Exact: each output element sums one term.
        rows = torch.arange(n_src_rows, device=rank.device, dtype=torch.int64).unsqueeze(1)
        onehot = ((rank.unsqueeze(0) == rows) & is_true.unsqueeze(0)).to(grad_rows.dtype)
        target = torch.matmul(onehot, grad_rows)
    else:
        contrib = grad_rows * is_true.to(grad_rows.dtype).unsqueeze(1)
        target = grad_output.new_zeros(n_src_rows, H).index_add(
            0, torch.clamp(rank, max=n_src_rows - 1), contrib
        )
    flat = target.reshape(-1)
    if numel > n_src_rows * H:
        flat = torch.cat([flat, flat.new_zeros(numel - n_src_rows * H)])
    return flat.reshape(sizes)


@register_decomposition([aten.masked_scatter.default])
def masked_scatter_decomposition(self, mask, source):
    """Decompose ``masked_scatter`` into broadcasting, prefix ranks, gathering, and ``where``.

    Args:
        self (torch.Tensor): Input tensor to update functionally.
        mask (torch.Tensor): Boolean-compatible selection mask.
        source (torch.Tensor): Row-major values written at true mask positions.

    Returns:
        torch.Tensor: Broadcast result with selected positions replaced.

    Note:
        Intermediates use the common broadcast shape rather than ``self.shape`` to avoid the
            torch-mlir decomposition's invalid ``chlo.broadcast_add`` shape when the mask is
            larger than ``self``.
    """
    mask = mask.to(torch.bool)
    shape = torch.broadcast_shapes(self.shape, mask.shape)  # == result shape
    if _is_row_broadcast(mask, shape) and tuple(self.shape) == tuple(shape):
        return _masked_scatter_rows(self, mask[..., 0], source)
    self_flat = self.broadcast_to(shape).flatten()
    mask_flat = mask.broadcast_to(shape).flatten()
    if mask_flat.numel() == 0:
        return self_flat.reshape(shape)

    # Derive the select mask from the prefix sum, not from mask_flat directly. The
    # compiler mis-folds a select whose condition and whose gathered operand both
    # trace to one broadcast of the mask. For some partial broadcast masks the
    # fused select and gather then collapse toward source[0] and give wrong
    # results. The prefix-sum chain gives the condition a separate origin and
    # stops the fold.
    is_true, gather_idx = _true_rank(mask_flat)
    picked = torch.index_select(source.flatten(), 0, gather_idx)
    return torch.where(is_true, picked, self_flat).reshape(shape)


@register_decomposition([aten.masked_scatter_backward.default])
def masked_scatter_backward_decomposition(grad_output, mask, sizes):
    """Decompose masked-scatter source backward into ranked ``scatter_add`` operations.

    Args:
        grad_output (torch.Tensor): Gradient of the scattered output.
        mask (torch.Tensor): Forward selection mask.
        sizes (Sequence[int]): Shape of the forward source tensor.

    Returns:
        torch.Tensor: Source gradient populated in row-major true-mask order.
    """
    numel = math.prod(sizes)
    if numel == 0:
        return grad_output.new_zeros(sizes)

    if _is_row_broadcast(mask, grad_output.shape):
        return _masked_scatter_backward_rows(grad_output, mask.to(torch.bool)[..., 0], sizes)
    mask_b = mask.to(torch.bool).broadcast_to(grad_output.shape)
    flat_grad = grad_output.flatten()
    flat_mask = mask_b.flatten()

    _, rank = _true_rank(flat_mask)
    contrib = flat_grad * flat_mask.to(flat_grad.dtype)

    target = grad_output.new_zeros(numel)
    target = target.scatter_add(0, rank, contrib)
    return target.reshape(sizes)


def grouped_mm_decomposition(a, b, offs, bias=None, out_dtype=None):
    """Decompose grouped matmul for torch.compile/MLIR paths.

    2D x 2D: a (d1, t), b (t, d2), offs (g,) -> (g, d1, d2)
    2D x 3D: a (t, k), b (g, k, n), offs (g,) -> (t, n)

    Routes to the tiled grouped_mm NKI kernels, which take arbitrary ``offs``.
    """
    from torch_neuronx.python_ops.grouped_mm import (
        tiled_2d_2d_supported,
        tiled_2d_3d_supported,
    )

    if bias is not None or out_dtype not in (None, a.dtype):
        return NotImplemented
    if a.dim() != 2 or b.dim() not in (2, 3):
        return NotImplemented

    if b.dim() == 2 and tiled_2d_2d_supported(a, b, offs):
        from torch_neuronx.python_ops.nki_kernels.grouped_mm_tiled import (
            grouped_mm_tiled_2d_2d_nki,
        )

        return grouped_mm_tiled_2d_2d_nki(a, b, offs)

    if b.dim() == 3 and tiled_2d_3d_supported(a, b, offs):
        from torch_neuronx.python_ops.nki_kernels.grouped_mm_tiled import (
            grouped_mm_tiled_2d_3d_nki,
        )

        return grouped_mm_tiled_2d_3d_nki(a, b, offs)

    return NotImplemented


def ragged_grouped_mm_decomposition(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decompose ``_grouped_mm`` into the ragged NKI kernels that eager runs.

    The kernels read ``offs`` on device, so a new routing does not recompile.
    The core autograd formula gives the backward calls, which come here too.

    Returns:
        torch.Tensor: The grouped product.

    Raises:
        RuntimeError: If ``grouped_mm_traceable`` rejects the call. No other lowering of
            ``_grouped_mm`` exists, so the call cannot stay in the graph.
    """
    from torch_neuronx.python_ops.grouped_mm import grouped_mm_traceable, grouped_mm_traced

    if not grouped_mm_traceable(mat_a, mat_b, offs, bias, out_dtype):
        shapes = [
            (tuple(t.shape), tuple(t.stride()), t.dtype) if isinstance(t, torch.Tensor) else t
            for t in (mat_a, mat_b, offs)
        ]
        raise RuntimeError(
            f"aten._grouped_mm cannot lower in this graph: the ragged NKI kernels do not take "
            f"this call (shape, stride, dtype of a, b, offs: {shapes}). The Neuron graph-break "
            f"check sends such a call to eager, but it runs only for a backend named 'neuron'. "
            f"Compile with backend='neuron'."
        )
    return grouped_mm_traced(mat_a, mat_b, offs)


# Without the ragged or the tiled kernels, torch.compile breaks the graph at grouped_mm instead.
if use_dynamic_nki_kernels():
    ragged_grouped_mm_decomposition = register_decomposition([aten._grouped_mm.default])(
        ragged_grouped_mm_decomposition
    )
elif use_tiled_grouped_mm_kernels():
    grouped_mm_decomposition = register_decomposition([aten._grouped_mm.default])(
        grouped_mm_decomposition
    )


def _validate_convolution_inputs(
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """Common validation for convolution operations using PyTorch-style checks."""
    k = input.ndim
    weight_dim = weight.ndim
    dim = weight_dim - 2

    if dim <= 0:
        raise RuntimeError("weight should have at least three dimensions")

    if groups <= 0:
        raise RuntimeError("non-positive groups is not supported")

    if any(p < 0 for p in padding):
        raise RuntimeError("negative padding is not supported")

    if transposed and any(p < 0 for p in output_padding):
        raise RuntimeError("negative output_padding is not supported")

    if any(s <= 0 for s in stride):
        raise RuntimeError("non-positive stride is not supported")

    if any(d <= 0 for d in dilation):
        raise RuntimeError("dilation should be greater than zero")

    if weight_dim != k:
        raise RuntimeError(
            f"Expected {weight_dim}-dimensional input for {weight_dim}-dimensional weight "
            f"{list(weight.shape)}, but got {k}-dimensional input of size "
            f"{list(input.shape)} instead"
        )

    if weight.shape[0] < groups:
        raise RuntimeError(
            f"Given groups={groups}, expected weight to be at least {groups} "
            f"at dimension 0, but got weight of size {list(weight.shape)} instead"
        )

    if weight.shape[0] % groups != 0:
        raise RuntimeError(
            f"Given groups={groups}, expected weight to be divisible by {groups} "
            f"at dimension 0, but got weight of size {list(weight.shape)} instead"
        )

    if not transposed:
        expected_input_channels = weight.shape[1] * groups
        if input.shape[1] != expected_input_channels:
            raise RuntimeError(
                f"Given groups={groups}, weight of size {list(weight.shape)}, "
                f"expected input{list(input.shape)} to have {expected_input_channels} channels, "
                f"but got {input.shape[1]} channels instead"
            )

        for i in range(2, k):
            input_size = input.shape[i] + 2 * padding[i - 2]
            kernel_size = dilation[i - 2] * (weight.shape[i] - 1) + 1
            if input_size < kernel_size:
                raise RuntimeError(
                    f"Calculated padded input size per channel: ({input_size}). "
                    f"Kernel size: ({kernel_size}). Kernel size can't be greater than "
                    f"actual input size"
                )
    else:
        expected_input_channels = weight.shape[0]
        if input.shape[1] != expected_input_channels:
            raise RuntimeError(
                f"Given transposed=True, weight of size {list(weight.shape)}, "
                f"expected input{list(input.shape)} to have {expected_input_channels} channels, "
                f"but got {input.shape[1]} channels instead"
            )


def _validate_convolution_backward_inputs(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """Validate inputs for convolution backward operation."""
    _validate_convolution_inputs(
        input, weight, stride, padding, dilation, transposed, output_padding, groups
    )
    if grad_output.ndim != input.ndim:
        raise RuntimeError(
            f"Expected input and grad_output to have the same number of dimensions, "
            f"got: {input.ndim} and {grad_output.ndim}"
        )


def _tuple(x: list | tuple | int, ndim: int):
    """Convert x to a tuple of length ndim."""
    if isinstance(x, int):
        return (x,) * ndim
    # Convert to tuple, defaulting empty to zeros
    t = tuple(int(v) for v in x) if len(x) else (0,) * ndim
    # If shorter than ndim, repeat the last element to fill
    if len(t) < ndim:
        return t + (t[-1],) * (ndim - len(t))
    return t


def _zero_stuff(t, factors):
    """Insert factor - 1 zeros between the elements of each spatial dim."""
    for i, f in enumerate(factors):
        if f == 1:
            continue
        dim = 2 + i
        n = t.shape[dim]
        shape = list(t.shape)
        shape[dim] = n * f
        x = t.unsqueeze(dim + 1)
        x = F.pad(x, [0, 0] * (x.ndim - dim - 2) + [0, f - 1])
        t = x.reshape(shape).narrow(dim, 0, n * f - (f - 1))
    return t


def _split_stride_and_dilation(input, weight, stride, output_padding, dilation):
    """Rewrite a transposed convolution so its window has stride or dilation 1.

    neuronx-cc rejects a convolution window that has lhs_dilate (the stride) and
    rhs_dilate (the dilation) above 1 at the same time. Its HLO verifier fails
    with [NCC_EVRF010] "Operation convolution does not support both input
    dilation and kernel dilation simultaneously". For example, conv_transpose2d
    of a 1x1x4x4 input and a 1x1x3x3 weight with stride 2 and dilation 2 lowers
    to one stablehlo.convolution with lhs_dilate = [2, 2] and rhs_dilate =
    [2, 2]. The window is legal StableHLO. Either rewrite gives the same result:

    - Weight: insert dilation - 1 zero taps into the weight, so dilation is 1.
      With dilation 1, PyTorch needs output_padding below stride, so whole
      strides of output_padding become trailing zero rows of the input.
    - Input: insert stride - 1 zero rows into the input and append the
      output_padding rows, so stride is 1.

    1 and 2 spatial dims rewrite the weight. The input rewrite is cheaper when
    the dilation is large, but neuronx-cc gives wrong values for it on some
    shapes: grad_input of the grouped conv2d OpInfo sample (groups 2, stride
    (3, 2), dilation 4) is wrong. Neither rewrite compiles for every shape: a
    large stuffed kernel (49x49) hits [NCC_ITIN901] (NCC-9814). 3 spatial dims rewrite
    the input: a zero-stuffed 3d kernel hits [NCC_ITIN902] in neuronx-cc and compiles for
    minutes. The grouped conv_transpose3d OpInfo sample (kernel 4x4x4,
    dilation 4, stride (3, 2, 1)) still hits [NCC_IBCG901] (NCC-9728).

    Args:
        input (torch.Tensor): Transposed-convolution input.
        weight (torch.Tensor): Transposed-convolution weight.
        stride (Sequence[int]): Stride for each spatial dim.
        output_padding (Sequence[int]): Output padding for each spatial dim.
        dilation (Sequence[int]): Dilation for each spatial dim.

    Returns:
        tuple: ``(input, weight, stride, output_padding, dilation)`` for an
        equivalent transposed convolution.
    """
    ndim = len(stride)
    if ndim < 3:
        weight = _zero_stuff(weight, dilation)
        extra = [op // s for op, s in zip(output_padding, stride, strict=True)]
        input = F.pad(input, [v for e in reversed(extra) for v in (0, e)])
        output_padding = tuple(op % s for op, s in zip(output_padding, stride, strict=True))
        return input, weight, tuple(stride), output_padding, (1,) * ndim
    input = _zero_stuff(input, stride)
    input = F.pad(input, [v for op in reversed(output_padding) for v in (0, op)])
    return input, weight, (1,) * ndim, (0,) * ndim, tuple(dilation)


@register_decomposition([aten.convolution.default])
def _transposed_convolution_split_window(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    """Rewrite a transposed convolution with stride and dilation above 1.

    See _split_stride_and_dilation. Eager lowering and torch.compile share this
    table, so both take the rewrite; every other convolution is left as is. The
    compiler limitation is tracked in NCC-9728.

    TODO: Remove once neuronx-cc accepts both dilations in one window.
    """
    ndim = input.ndim - 2
    stride, dilation = _tuple(stride, ndim), _tuple(dilation, ndim)
    if not transposed or not (any(s > 1 for s in stride) and any(d > 1 for d in dilation)):
        return NotImplemented
    input, weight, stride, output_padding, dilation = _split_stride_and_dilation(
        input, weight, stride, _tuple(output_padding, ndim), dilation
    )
    return aten.convolution.default(
        input, weight, bias, stride, padding, dilation, True, output_padding, groups
    )


# A depthwise conv1d weight gradient with at most this many taps, over at least this many
# output steps, is computed as one multiply-reduce per tap (_depthwise_conv1d_weight_grad).
_DEPTHWISE_WGRAD_MAX_TAPS = 16
_DEPTHWISE_WGRAD_MIN_STEPS = 128


def _depthwise_conv1d_weight_grad(input, grad_output, taps, stride, padding, dilation):
    """Weight gradient of a depthwise conv1d, as one multiply-reduce per tap.

    ``grad_weight[c, 0, j] = sum_{n, t} input[n, c, t * stride + j * dilation - padding]
    * grad_output[n, c, t]``, accumulated in float32, where positions outside the input
    contribute nothing. The grouped-convolution form
    ``[1, C*N, L] x [C*N, 1, L_out] -> [1, C*N, K]`` has one feature per group and the
    whole output gradient as its kernel. neuronx-cc lays it out with K partitions and
    many transposes, which makes the compile very slow for long sequences: about 20
    minutes for the Mamba-Codestral-7B backward graph, ``[1, 5120, 8192] x [5120, 1, 8195]``.

    Each tap multiplies only the output steps whose input position lies inside the input,
    so the input is never padded. With a zero-padded copy, neuronx-cc built a kernel that
    read memory it did not write (NCC-10197). After other kernels ran, that kernel gave NaN
    weight gradients for 384, 576 and 1792 channels at 2048 steps, as in the Mamba2 conv1d
    of Nemotron-H and Falcon-H1.

    Args:
        input (torch.Tensor): Forward input ``[N, C, L]``.
        grad_output (torch.Tensor): Output gradient ``[N, C, L_out]``.
        taps (int): Kernel size K.
        stride (int): Forward stride.
        padding (int): Forward padding on each side.
        dilation (int): Forward dilation.

    Returns:
        torch.Tensor: Weight gradient ``[C, 1, K]`` in float32.
    """
    n, c, length = input.shape
    steps = grad_output.shape[-1]
    # One row per (channel, sample), each reduced over its own steps, then summed over N.
    # A reduce of [N, C, L] over dims (0, 2) compiles about 2x slower on Codestral: the
    # backend SBUF allocation of that layout takes 641 s, against 143 s for this one.
    x = input.transpose(0, 1).reshape(c * n, length).float()
    dy = grad_output.transpose(0, 1).reshape(c * n, steps).float()
    grads = []
    for j in range(taps):
        offset = j * dilation - padding
        # Output steps t with 0 <= t * stride + offset < length.
        first = max(0, -(offset // stride))
        last = min(steps, (length - 1 - offset) // stride + 1)
        if last <= first:
            grads.append(x.new_zeros(c * n))
            continue
        start = first * stride + offset
        window = x[:, start : start + (last - first - 1) * stride + 1 : stride]
        grads.append((window * dy[:, first:last]).sum(dim=-1))
    return torch.stack(grads, dim=-1).reshape(c, n, taps).sum(dim=1).unsqueeze(1)


@register_decomposition([aten.convolution_backward])
def torch_convolution_backward_overrideable(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
    **kwargs,
):
    """Return input, weight, and bias convolution gradients after validating arguments.

    Args:
        grad_output (torch.Tensor): Output gradient.
        input (torch.Tensor): Forward input.
        weight (torch.Tensor): Forward weights.
        bias_sizes (Sequence[int] | None): Bias shape, or ``None`` to omit the bias gradient.
        stride (Sequence[int]): Forward strides.
        padding (Sequence[int]): Forward padding.
        dilation (Sequence[int]): Forward dilations.
        transposed (bool): Whether the forward convolution was transposed.
        output_padding (Sequence[int]): Transposed-convolution output padding.
        groups (int): Channel-group count.
        output_mask (Sequence[bool]): Requested input, weight, and bias gradients.
        **kwargs (Any): Unused schema-compatible keywords.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]: Input, weight,
            and bias gradients. Unrequested values and absent bias return ``None``.

    Raises:
        RuntimeError: If dimensions, groups, convolution parameters, or channels are invalid.
    """
    dtype = input.dtype
    ndim = input.ndim - 2  # spatial dimensions (1, 2, or 3)

    stride = _tuple(stride, ndim)
    padding = _tuple(padding, ndim)
    dilation = _tuple(dilation, ndim)
    output_padding = _tuple(output_padding, ndim)

    _validate_convolution_backward_inputs(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )

    n, cin = input.shape[:2]
    cout = weight.shape[0] if not transposed else weight.shape[1]
    spatial_in = input.shape[2:]
    spatial_out = grad_output.shape[2:]
    kernel_size = weight.shape[2:]

    need_gi = bool(output_mask[0]) if len(output_mask) > 0 else True
    need_gw = bool(output_mask[1]) if len(output_mask) > 1 else True
    need_gb = bool(output_mask[2]) if len(output_mask) > 2 else True

    grad_input = grad_weight = grad_bias = None

    # Select conv functions based on ndim
    conv_fn = [F.conv1d, F.conv2d, F.conv3d][ndim - 1]
    conv_transpose_fn = [
        F.conv_transpose1d,
        F.conv_transpose2d,
        F.conv_transpose3d,
    ][ndim - 1]

    # --- grad_input ---
    if need_gi:
        if not transposed:
            # Compute output_padding to match input spatial size
            # output_size = (input_size - 1) * stride - 2 * padding +
            # dilation * (kernel - 1) + 1 + output_padding
            grad_input_output_padding = tuple(
                max(
                    0,
                    spatial_in[i]
                    - (
                        (spatial_out[i] - 1) * stride[i]
                        - 2 * padding[i]
                        + dilation[i] * (kernel_size[i] - 1)
                        + 1
                    ),
                )
                for i in range(ndim)
            )
            grad_input = conv_transpose_fn(
                grad_output,
                weight,
                bias=None,
                stride=stride,
                padding=padding,
                output_padding=grad_input_output_padding,
                groups=groups,
                dilation=dilation,
            ).to(dtype)
        else:
            # transposed conv: grad_input = conv(grad_output, weight)
            grad_input = conv_fn(
                grad_output,
                weight,
                bias=None,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ).to(dtype)

    # --- grad_bias ---
    if need_gb and bias_sizes is not None and len(bias_sizes) > 0:
        reduce_dims = (0, *tuple(range(2, input.ndim)))
        grad_bias = grad_output.sum(dim=reduce_dims).to(dtype)

    # --- grad_weight ---
    if need_gw:
        cin_per_group = cin // groups
        cout_per_group = cout // groups
        is_depthwise = groups == cin and cin == cout and cin_per_group == 1

        if not transposed:
            if (
                is_depthwise
                and ndim == 1
                and kernel_size[0] <= _DEPTHWISE_WGRAD_MAX_TAPS
                and spatial_out[0] >= _DEPTHWISE_WGRAD_MIN_STEPS
            ):
                grad_weight = _depthwise_conv1d_weight_grad(
                    input, grad_output, kernel_size[0], stride[0], padding[0], dilation[0]
                ).to(dtype)
            elif is_depthwise:
                # Depthwise convolution: use grouped conv trick for efficiency
                # Reshape: [N, C, *spatial] -> [C, N, *spatial] -> [1, C*N, *spatial]
                x_big = input.transpose(0, 1).reshape(1, cin * n, *spatial_in)
                k_big = grad_output.transpose(0, 1).reshape(cin * n, 1, *spatial_out).contiguous()

                # The forward stride is the dilation of the gradient as a kernel.
                dw_big = conv_fn(
                    x_big,
                    k_big,
                    bias=None,
                    stride=1,
                    padding=padding,
                    dilation=stride,
                    groups=cin * n,
                )

                # Subsample by dilation and slice to kernel_size
                if ndim == 1:
                    dw_big = dw_big[:, :, :: dilation[0]]
                    dw_big = dw_big[:, :, : kernel_size[0]]
                elif ndim == 2:
                    dw_big = dw_big[:, :, :: dilation[0], :: dilation[1]]
                    dw_big = dw_big[:, :, : kernel_size[0], : kernel_size[1]]
                else:
                    dw_big = dw_big[:, :, :: dilation[0], :: dilation[1], :: dilation[2]]
                    dw_big = dw_big[:, :, : kernel_size[0], : kernel_size[1], : kernel_size[2]]

                # Reshape to [C, N, *K], sum over N -> [C, *K], then unsqueeze -> [C, 1, *K]
                dw_cnk = dw_big.reshape(cin, n, *kernel_size)
                grad_weight = dw_cnk.sum(dim=1).unsqueeze(1).to(dtype)
            else:
                # General grouped convolution
                dw_groups = []
                for g in range(groups):
                    x_g = input[:, g * cin_per_group : (g + 1) * cin_per_group]
                    dy_g = grad_output[:, g * cout_per_group : (g + 1) * cout_per_group]

                    x_t = x_g.transpose(0, 1).contiguous()
                    dy_t = dy_g.transpose(0, 1).contiguous()

                    dw_g = conv_fn(x_t, dy_t, bias=None, stride=1, padding=padding, dilation=stride)

                    # Subsample by dilation and slice to kernel_size
                    if ndim == 1:
                        dw_g = dw_g[:, :, :: dilation[0]]
                        dw_g = dw_g[:, :, : kernel_size[0]]
                    elif ndim == 2:
                        dw_g = dw_g[:, :, :: dilation[0], :: dilation[1]]
                        dw_g = dw_g[:, :, : kernel_size[0], : kernel_size[1]]
                    else:
                        dw_g = dw_g[:, :, :: dilation[0], :: dilation[1], :: dilation[2]]
                        dw_g = dw_g[:, :, : kernel_size[0], : kernel_size[1], : kernel_size[2]]

                    dw_groups.append(dw_g.transpose(0, 1))

                grad_weight = torch.cat(dw_groups, dim=0).to(dtype)
        else:
            # Transposed conv: weight is [Cin, Cout/groups, *kernel_size]
            dw_groups = []
            for g in range(groups):
                x_g = input[:, g * cin_per_group : (g + 1) * cin_per_group]
                dy_g = grad_output[:, g * cout_per_group : (g + 1) * cout_per_group]

                x_t = x_g.transpose(0, 1).contiguous()
                dy_t = dy_g.transpose(0, 1).contiguous()

                dw_g = conv_fn(dy_t, x_t, bias=None, stride=1, padding=padding, dilation=stride)

                # Subsample by dilation and slice to kernel_size
                if ndim == 1:
                    dw_g = dw_g[:, :, :: dilation[0]]
                    dw_g = dw_g[:, :, : kernel_size[0]]
                elif ndim == 2:
                    dw_g = dw_g[:, :, :: dilation[0], :: dilation[1]]
                    dw_g = dw_g[:, :, : kernel_size[0], : kernel_size[1]]
                else:
                    dw_g = dw_g[:, :, :: dilation[0], :: dilation[1], :: dilation[2]]
                    dw_g = dw_g[:, :, : kernel_size[0], : kernel_size[1], : kernel_size[2]]

                dw_groups.append(dw_g.transpose(0, 1))

            grad_weight = torch.cat(dw_groups, dim=0).to(dtype)

    return grad_input, grad_weight, grad_bias


@register_decomposition([aten.value_selecting_reduction_backward.default])
def value_selecting_reduction_backward(grad, dim, indices, sizes, keepdim):
    """Decompose value_selecting_reduction_backward into scatter.

    Args:
        grad (torch.Tensor): Upstream gradient (shape of reduced output).
        dim (int): Dimension along which the forward reduction was performed.
        indices (torch.Tensor): Indices of selected values from the forward pass.
        sizes (list[int]): Shape of the original input tensor before reduction.
        keepdim (bool): Whether the forward op preserved the reduced dimension.

    Returns:
        torch.Tensor: Gradient with respect to the original input.
    """
    if dim < 0:
        dim = len(sizes) + dim
    grad_input = torch.zeros(sizes, dtype=grad.dtype, device=grad.device)
    if not keepdim and len(sizes) > 0:
        grad = grad.unsqueeze(dim)
        indices = indices.unsqueeze(dim)
    return grad_input.scatter(dim, indices, grad)


@register_decomposition([aten.searchsorted.Tensor])
def searchsorted_tensor_decomposition(
    sorted_sequence, values, *, out_int32=False, right=False, side=None, sorter=None
):
    """Decompose tensor ``searchsorted`` into broadcast comparisons and summation.

    Args:
        sorted_sequence (torch.Tensor): Sorted innermost-dimension boundaries.
        values (torch.Tensor): Values whose insertion positions are requested.
        out_int32 (bool, optional): Whether to return ``int32`` indices. Defaults to ``False``.
        right (bool, optional): Whether to select the upper insertion boundary. Defaults to
            ``False``.
        side (str | None, optional): ``"right"`` selects the upper boundary; every other
            non-``None`` value selects the lower boundary. Defaults to ``None``.
        sorter (torch.Tensor | None, optional): Optional permutation that sorts the sequence.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Insertion indices for ``values``.

    Note:
        This lowerable ``O(N*M)`` formulation materializes a broadcast comparison tensor and can
            consume substantial memory for large inputs.
    """
    if side is not None:
        right = side == "right"

    if sorter is not None:
        sorted_sequence = torch.gather(sorted_sequence, -1, sorter)

    # Broadcast: compare each value against all elements in sorted_sequence
    # sorted_sequence: [..., M], values: [..., N] -> compare [..., N, M]
    # NOTE: This creates an intermediate tensor of size batch * N * M.
    # For large M or N this may exceed device memory.
    seq_unsqueezed = sorted_sequence.unsqueeze(-2)  # [..., 1, M]
    val_unsqueezed = values.unsqueeze(-1)  # [..., N, 1]

    mask = seq_unsqueezed <= val_unsqueezed if right else seq_unsqueezed < val_unsqueezed

    result = mask.sum(dim=-1)

    if out_int32:
        return result.to(torch.int32)
    return result.to(torch.int64)


@register_decomposition([aten.searchsorted.Scalar])
def searchsorted_scalar_decomposition(
    sorted_sequence, value, *, out_int32=False, right=False, side=None, sorter=None
):
    """Decompose scalar ``searchsorted`` by promoting it to a one-element tensor.

    Args:
        sorted_sequence (torch.Tensor): Sorted innermost-dimension boundaries.
        value (Number): Scalar insertion value.
        out_int32 (bool, optional): Whether to return an ``int32`` index. Defaults to ``False``.
        right (bool, optional): Whether to select the upper insertion boundary. Defaults to
            ``False``.
        side (str | None, optional): ``"right"`` selects the upper boundary; every other
            non-``None`` value selects the lower boundary. Defaults to ``None``.
        sorter (torch.Tensor | None, optional): Optional permutation that sorts the sequence.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Scalar insertion index.

    Note:
        Uses ``torch.result_type`` so fractional values are not truncated against integer
            boundaries.
    """
    values = sorted_sequence.new_full((1,), value, dtype=torch.result_type(value, sorted_sequence))
    result = searchsorted_tensor_decomposition(
        sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter
    )
    return result.squeeze(-1)


@register_decomposition([aten.searchsorted.Scalar_out])
def searchsorted_scalar_out_decomposition(
    sorted_sequence, value, *, out_int32=False, right=False, side=None, sorter=None, out
):
    """Decompose scalar ``searchsorted.out`` through the functional scalar decomposition.

    Args:
        sorted_sequence (torch.Tensor): Sorted innermost-dimension boundaries.
        value (Number): Scalar insertion value.
        out_int32 (bool, optional): Whether to produce an ``int32`` index. Defaults to ``False``.
        right (bool, optional): Whether to select the upper insertion boundary. Defaults to
            ``False``.
        side (str | None, optional): ``"right"`` selects the upper boundary; every other
            non-``None`` value selects the lower boundary. Defaults to ``None``.
        sorter (torch.Tensor | None, optional): Optional permutation that sorts the sequence.
            Defaults to ``None``.
        out (torch.Tensor): Destination tensor that is mutated and returned.

    Returns:
        torch.Tensor: The same ``out`` tensor after copying the insertion index.
    """
    result = searchsorted_scalar_decomposition(
        sorted_sequence, value, out_int32=out_int32, right=right, side=side, sorter=sorter
    )
    out.copy_(result)
    return out


@register_decomposition([aten.bucketize.Scalar])
def bucketize_scalar_decomposition(a, boundaries, *, out_int32=False, right=False):
    """Decompose scalar ``bucketize`` through the statically shaped tensor overload.

    Args:
        a (Number): Scalar value to bucketize.
        boundaries (torch.Tensor): Monotonically increasing bucket boundaries.
        out_int32 (bool, optional): Whether to return an ``int32`` index. Defaults to ``False``.
        right (bool, optional): Whether to select the upper insertion boundary. Defaults to
            ``False``.

    Returns:
        torch.Tensor: Scalar bucket index.

    Note:
        Embeds ``a`` in a rank-1 ``full`` tensor to avoid an unbacked shape from the upstream
            0-D fake-tensor indexing path, and uses ``torch.result_type`` to preserve scalar
            promotion.
    """
    a_t = torch.full((1,), a, dtype=torch.result_type(a, boundaries), device=boundaries.device)
    result = aten.bucketize.Tensor(a_t, boundaries, out_int32=out_int32, right=right)
    return result.squeeze(0)


@_register_fake("aten::bucketize.Scalar_out", override=True)
def _bucketize_scalar_out_fake(a, boundaries, *, out_int32=False, right=False, out):
    """Fake impl for ``bucketize.Scalar_out``.

    Upstream ``meta_bucketize_scalar`` in ``torch/_meta_registrations.py`` is
    registered for both ``.Scalar`` and ``.Scalar_out`` but doesn't accept the
    ``out=`` kwarg (missing ``@out_wrapper``, unlike its sibling
    ``meta_bucketize`` for the ``.Tensor`` overloads). Dynamo invokes the meta
    before AOT decompositions fire, so the decomp below cannot rescue the
    call. Override the meta to accept ``out=`` and return it directly."""
    return out


@register_decomposition([aten.bucketize.Scalar_out])
def bucketize_scalar_out_decomposition(a, boundaries, *, out_int32=False, right=False, out):
    """Decompose scalar ``bucketize.out`` through the functional scalar decomposition.

    Args:
        a (Number): Scalar value to bucketize.
        boundaries (torch.Tensor): Monotonically increasing bucket boundaries.
        out_int32 (bool, optional): Whether to produce an ``int32`` index. Defaults to ``False``.
        right (bool, optional): Whether to select the upper insertion boundary. Defaults to
            ``False``.
        out (torch.Tensor): Destination tensor that is mutated and returned.

    Returns:
        torch.Tensor: The same ``out`` tensor after copying the bucket index.
    """
    result = bucketize_scalar_decomposition(a, boundaries, out_int32=out_int32, right=right)
    out.copy_(result)
    return out


@register_decomposition([aten.histc.default])
def histc_decomposition(input, bins=100, min=0, max=0):
    """Decompose ``histc`` into comparisons and reductions with the ATen CPU bin formula.

    Args:
        input (torch.Tensor): Values to count. The input is flattened.
        bins (int, optional): Number of equal-width bins. Defaults to ``100``.
        min (Number, optional): Lower histogram bound. Defaults to ``0``.
        max (Number, optional): Upper histogram bound. Defaults to ``0``.

    Returns:
        torch.Tensor: Per-bin counts in the input dtype.

    Note:
        Values outside ``[min, max]`` are ignored and ``max`` enters the last bin. When
        ``min == max`` the range comes from the data and expands by 1 on each side if it is
        still empty. The bin of ``x`` is ``trunc((x - min) * bins / (max - min))``, rounded to
        the input dtype after each operation as ATen does for float16 and bfloat16 (normal range).
        Past 65504, float16 ``(x - min) * bins`` keeps the true bin, where CPU overflows into bin 0.
        A range taken from the data stays a tensor, so it is not checked for being finite.
    """
    data = input.flatten()
    dtype = data.dtype
    if max == min and data.numel() > 0:
        # Tensor bounds: .item() would hit a data-dependent guard while tracing
        lo = data.min()
        hi = data.max()
        same = lo == hi
        lo, hi = torch.where(same, lo - 1, lo), torch.where(same, hi + 1, hi)
    else:
        check_histc_range(min, max)
        if max == min:
            min, max = min - 1, max + 1
        lo = torch.full((), min, dtype=dtype, device=data.device)
        hi = torch.full((), max, dtype=dtype, device=data.device)

    work = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    # neuronx-cc drops a float32 -> float16 -> float32 round trip, so round with int ops.
    drop = {torch.float16: 13, torch.bfloat16: 16}.get(dtype, 0)

    def round_bits(bits):
        return (bits + ((1 << (drop - 1)) - 1) + ((bits >> drop) & 1)) & -(1 << drop)

    def rounded(t):
        return round_bits(t.view(torch.int32)).view(torch.float32) if drop else t

    # ATen multiplies by bins converted to the input dtype.
    bins_w = bins
    if drop:
        bits = round_bits(struct.unpack("<i", struct.pack("<f", float(bins)))[0])
        bins_w = struct.unpack("<f", struct.pack("<i", bits))[0]

    lo_w, hi_w = lo.to(work), hi.to(work)
    x = data.to(work)
    if drop:
        # A bitcast that directly follows a float16/bfloat16 -> float32 convert is mis-lowered.
        x = torch.where(torch.isnan(x), float("nan"), x)
    pos = rounded(rounded(rounded(x - lo_w) * bins_w) / rounded(hi_w - lo_w))
    bin_indices = torch.clamp(torch.trunc(pos), 0, bins - 1).to(torch.int32)
    in_range_mask = (data >= lo) & (data <= hi)
    bin_range = torch.arange(bins, device=data.device, dtype=torch.int32)
    result_counts = torch.logical_and(
        in_range_mask.unsqueeze(0), bin_range.unsqueeze(1) == bin_indices.unsqueeze(0)
    )
    return torch.sum(result_counts, dim=1).to(dtype)


@register_decomposition([aten.index_select_backward])
def index_select_backward_decomposition(grad_output, input_sizes, dim, index):
    """Decompose ``index_select_backward`` into zero initialization and ``scatter_add``.

    Args:
        grad_output (torch.Tensor): Gradient of the selected output.
        input_sizes (Sequence[int]): Shape of the original input.
        dim (int): Dimension selected in the forward pass.
        index (torch.Tensor): Forward selection indices.

    Returns:
        torch.Tensor: Gradient accumulated into the original input shape.

    Note:
        This decomposition avoids an unsupported torch-mlir lowering.
    """
    if dim < 0:
        dim = len(input_sizes) + dim

    grad_input = torch.zeros(input_sizes, dtype=grad_output.dtype, device=grad_output.device)

    shape = [1] * grad_output.ndim
    shape[dim] = -1
    index_expanded = index.view(shape).expand_as(grad_output)

    return grad_input.scatter_add(dim, index_expanded, grad_output)


@register_decomposition([aten.repeat_interleave.Tensor])
def repeat_interleave_tensor_decomposition(repeats, output_size=None):
    """Decompose tensor ``repeat_interleave`` into cumulative-boundary comparisons.

    Args:
        repeats (torch.Tensor): Repeat count for each source position.
        output_size (int | None, optional): Total output length, used without validation.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Source indices repeated according to ``repeats`` in its dtype.

    Note:
        An omitted size remains a scalar tensor to avoid a graph break. A mismatched supplied
        size truncates or extends the generated indices; empty ``repeats`` returns empty.
    """
    if repeats.numel() == 0:
        return torch.empty_like(repeats)

    # Compute output size without graph break
    if output_size is None:
        output_size = repeats.sum()

    # Compute cumsum for indexing
    cumsum = repeats.cumsum(0)

    # Create result indices using arange and comparison
    indices = torch.arange(output_size, device=repeats.device)

    # For each position, find which repeat group it belongs to
    # by comparing against cumsum boundaries
    group_ids = (indices.unsqueeze(1) >= cumsum.unsqueeze(0)).sum(1)

    # return indices in the input ``repeats`` dtype
    return group_ids.to(repeats.dtype)


@register_decomposition([aten.select_scatter.default])
def select_scatter_decomposition(input, src, dim, index):
    """Normalize negative dimensions or indices for ``select_scatter``.

    Args:
        input (torch.Tensor): Input tensor.
        src (torch.Tensor): Source tensor to scatter.
        dim (int): Dimension along which to scatter.
        index (int): Index at which to scatter.

    Returns:
        torch.Tensor | NotImplemented: Result after normalizing either negative argument,
            or ``NotImplemented`` when both ``dim`` and ``index`` are nonnegative.
    """
    if index >= 0 and dim >= 0:
        return NotImplemented
    if dim < 0:
        dim += input.ndim
    if index < 0:
        index += input.shape[dim]
    return torch.ops.aten.select_scatter.default(input, src, dim, index)


def _scatter_reduce_via_scatter_reduce_two(input, dim, index, src, reduce):
    """Route aten.scatter(reduce="add") to aten.scatter_reduce.two(reduce="sum").

    torch-mlir lowers `scatter_reduce.two` but not the reduce variants of
    `scatter`. For "add" the two ops are equivalent (include_self=True keeps
    the original input value in the sum).

    "multiply" is intentionally NOT routed: scatter(reduce="multiply") and
    scatter_reduce(reduce="prod") differ in how repeated indices and the self
    value combine, which produced wrong results on Neuron. Return
    NotImplemented for it so it falls back to PyTorch. The shape registry only
    exercises reduce="add", so this covers the tested path.
    """
    if reduce != "add":
        return NotImplemented
    return torch.ops.aten.scatter_reduce.two(input, dim, index, src, "sum", include_self=True)


_SCATTER_COMBINE = {"amax": torch.maximum, "amin": torch.minimum, "prod": torch.mul}
_SCATTER_REDUCE = {"amax": torch.amax, "amin": torch.amin, "prod": torch.prod}
# Above this many (target, update) pairs, sort the updates instead of comparing every pair.
_DENSE_SCATTER_PAIRS = 1 << 30
# The device sort takes at most this many elements along the sorted dim.
_MAX_SORT_LEN = 16384


def _scatter_identity(reduce, dtype):
    if reduce == "prod":
        return 1
    if dtype.is_floating_point:
        return float("-inf") if reduce == "amax" else float("inf")
    info = torch.iinfo(dtype)
    return info.min if reduce == "amax" else info.max


def _scatter_reduce_dense(xt, it, st, reduce, include_self):
    rows = xt.shape[0]
    targets = torch.arange(rows, device=it.device).view((rows,) + (1,) * it.dim())
    hit = it.unsqueeze(0) == targets
    vals = torch.where(hit, st.unsqueeze(0), _scatter_identity(reduce, st.dtype))
    reduced = _SCATTER_REDUCE[reduce](vals, dim=1).to(xt.dtype)
    if include_self:
        return _SCATTER_COMBINE[reduce](xt, reduced)
    return torch.where(hit.any(dim=1), reduced, xt)


def _scatter_reduce_sorted_chunk(base, it, st, combine):
    n, rows = it.shape[0], base.shape[0]
    key, perm = torch.sort(it, dim=0, stable=True)
    val = torch.gather(st, 0, perm)
    step = 1
    while step < n:
        same = key[step:] == key[:-step]
        val = torch.cat(
            [val[:step], torch.where(same, combine(val[step:], val[:-step]), val[step:])], 0
        )
        step *= 2
    last = torch.cat([key[1:] != key[:-1], torch.ones_like(key[:1], dtype=torch.bool)], 0)
    target = torch.where(last, key, rows)
    padded = torch.cat([base, base[:1]], 0)
    val = combine(torch.gather(padded, 0, target), val)
    return padded.scatter(0, target, val)[:rows]


def _scatter_reduce_sorted(xt, it, st, reduce, include_self):
    combine = _SCATTER_COMBINE[reduce]
    base = xt if include_self else torch.full_like(xt, _scatter_identity(reduce, xt.dtype))
    for start in range(0, it.shape[0], _MAX_SORT_LEN):
        chunk = slice(start, start + _MAX_SORT_LEN)
        base = _scatter_reduce_sorted_chunk(base, it[chunk], st[chunk], combine)
    if include_self:
        return base
    hit = torch.zeros_like(xt, dtype=torch.bool).scatter(0, it, True)
    return torch.where(hit, base, xt)


@register_decomposition([aten.scatter_reduce.two])
def scatter_reduce_two_decomposition(input, dim, index, src, reduce, include_self=True):
    """Decompose ``scatter_reduce`` with ``amax``, ``amin`` or ``prod`` without a combining scatter.

    neuronx-cc lowers a combining scatter to an indirect accumulate, which only adds, so
    these reductions came out wrong. Reduce densely over (target, update) pairs when
    there are few, else sort the updates by target, combine each run of equal targets
    with a log-step segmented scan, and overwrite one value per target. ``sum`` and
    ``mean`` keep the direct lowering.
    """
    if reduce not in _SCATTER_COMBINE or input.dim() == 0 or index.numel() == 0:
        return NotImplemented
    dim = dim % input.dim()
    src = src[tuple(slice(0, n) for n in index.shape)]
    rest = (slice(None), *(slice(0, n) for n in index.shape[:dim] + index.shape[dim + 1 :]))
    xt = input.movedim(dim, 0)
    part = xt[rest]
    it, st = index.movedim(dim, 0), src.movedim(dim, 0)
    if part.shape[0] * it.numel() <= _DENSE_SCATTER_PAIRS:
        part = _scatter_reduce_dense(part, it, st, reduce, include_self)
    else:
        part = _scatter_reduce_sorted(part, it, st, reduce, include_self)
    if part.shape != xt.shape:
        grid = torch.meshgrid(
            [torch.arange(n, device=xt.device) for n in part.shape], indexing="ij"
        )
        part = torch.index_put(xt, grid, part)
    return part.movedim(0, dim)


@register_decomposition([aten.scatter.reduce])
def scatter_reduce_tensor_decomposition(input, dim, index, src, reduce):
    """Decompose reduced tensor scatter through ``scatter_reduce.two``.

    Args:
        input (torch.Tensor): Base tensor included in the reduction.
        dim (int): Scatter dimension.
        index (torch.Tensor): Destination indices.
        src (torch.Tensor): Values to reduce into ``input``.
        reduce (str): Legacy scatter reduction name.

    Returns:
        torch.Tensor | NotImplemented: Reduced tensor, or ``NotImplemented`` for unsupported
            reductions.

    Note:
        torch-mlir lowers ``scatter_reduce.two`` but not ``scatter.reduce``; only the equivalent
            ``add`` to ``sum`` route is used.
    """
    if isinstance(src, torch.Tensor) and src.dim() == 0:
        src = src.expand_as(index)
    return _scatter_reduce_via_scatter_reduce_two(input, dim, index, src, reduce)


@register_decomposition([aten.scatter.value_reduce])
def scatter_value_reduce_decomposition(input, dim, index, value, reduce):
    """Decompose reduced scalar scatter through a tensor source and ``scatter_reduce.two``.

    Args:
        input (torch.Tensor): Base tensor included in the reduction.
        dim (int): Scatter dimension.
        index (torch.Tensor): Destination indices.
        value (Number): Scalar value scattered at every index.
        reduce (str): Legacy scatter reduction name.

    Returns:
        torch.Tensor | NotImplemented: Reduced tensor, or ``NotImplemented`` for unsupported
            reductions.
    """
    src = torch.full_like(index, value, dtype=input.dtype)
    return _scatter_reduce_via_scatter_reduce_two(input, dim, index, src, reduce)


@register_decomposition([aten.index_reduce.default])
def index_reduce_decomposition(input, dim, index, source, reduce, include_self=True):
    """Decompose ``index_reduce`` into scatter operations and functional indexed updates.

    Args:
        input (torch.Tensor): Base tensor for the reduction.
        dim (int): Indexed dimension.
        index (torch.Tensor): One-dimensional destination indices.
        source (torch.Tensor): Source rows reduced at each index.
        reduce (str): Reduction name: ``prod``, ``mean``, ``amax``, or ``amin``.
        include_self (bool, optional): Include original values. Defaults to ``True``.

    Returns:
        torch.Tensor | NotImplemented: Reduced tensor, or ``NotImplemented`` for an unsupported
            reduction when ``input`` is not scalar.

    Raises:
        AttributeError: If ``input`` is scalar and ``reduce`` is unsupported.

    Note:
        Repeated indices accumulate, and untouched positions retain ``input``. A static Python loop
            preserves non-mean repeated-index semantics on a Neuron device.
    """
    if dim < 0:
        dim += input.ndim

    if input.ndim == 0:
        result = index_reduce_decomposition(
            input.unsqueeze(0),
            0,
            index,
            source.unsqueeze(0) if source.ndim == 0 else source,
            reduce,
            include_self,
        )
        return result.squeeze(0)

    n = source.shape[dim]

    # Reduction identity for filling positions that any index targets when
    # include_self=False.
    identity_map = {
        "prod": 1.0,
        "amax": float("-inf"),
        "amin": float("inf"),
        "mean": 0.0,
    }

    out = input
    if not include_self:
        # Mask of touched positions along `dim`.
        touched = torch.zeros(input.shape[dim], dtype=torch.bool, device=input.device)
        touched = touched.index_fill(0, index.to(torch.long), True)
        view_shape = [1] * input.ndim
        view_shape[dim] = -1
        ident = identity_map.get(reduce, 0.0)
        out = torch.where(
            touched.view(view_shape),
            torch.full_like(input, ident),
            input,
        )

    # For mean we need sums + counts; everything else is a one-shot reduction.
    if reduce == "mean":
        # Build per-row sums on top of `out` (which already has identity in touched
        # rows when include_self=False, or original self when True).
        # sum_view holds running sums; we add source rows into self[index[i]].
        sum_view = out
        # Build full broadcast index for scatter_add.
        idx_shape = [1] * source.ndim
        idx_shape[dim] = -1
        idx_full = index.to(torch.long).view(idx_shape).expand_as(source)
        sum_view = sum_view.scatter_add(dim, idx_full, source)

        # Per-target counts; +1 if include_self=True at touched rows.
        counts = torch.zeros(input.shape[dim], dtype=input.dtype, device=input.device)
        counts = counts.scatter_add(
            0, index.to(torch.long), torch.ones(n, dtype=input.dtype, device=input.device)
        )
        if include_self:
            # +1 for self at every position that has at least one index targeting it.
            touched = (counts > 0).to(input.dtype)
            counts = counts + touched
        # Avoid div-by-zero at untouched positions (they keep self anyway).
        denom_view = [1] * input.ndim
        denom_view[dim] = -1
        denom = torch.clamp(counts, min=1.0).view(denom_view)
        result = sum_view / denom

        if include_self:
            # Untouched positions: keep input as-is (we divided by 1, but the
            # numerator at those rows is also just `input`, so no change needed).
            return result
        else:
            # Untouched positions: should remain as original input (PyTorch
            # leaves them alone when include_self=False).
            count_full = counts.view(denom_view).expand_as(input)
            return torch.where(count_full > 0, result, input)

    # prod / amax / amin: iterate the source axis. Small n keeps this cheap.
    src_chunks = torch.unbind(source, dim=dim)
    for i in range(n):
        # Slice source row along `dim`, then expand back via index_copy-style scatter.
        src_row = src_chunks[i].unsqueeze(dim)  # shape with size 1 along `dim`
        target_idx = index[i : i + 1].to(torch.long)
        # Pull out the current value at the target row, reduce with src_row,
        # write back via index_copy.
        cur_row = out.index_select(dim, target_idx)
        if reduce == "prod":
            new_row = cur_row * src_row
        elif reduce == "amax":
            new_row = torch.maximum(cur_row, src_row)
        elif reduce == "amin":
            new_row = torch.minimum(cur_row, src_row)
        else:
            return NotImplemented
        out = out.index_copy(dim, target_idx, new_row)

    return out


@register_decomposition([aten.diagonal_scatter.default])
def diagonal_scatter_decomposition(input, src, offset=0, dim1=0, dim2=1):
    """Decompose ``diagonal_scatter`` into flat-index construction and functional scatter.

    Args:
        input (torch.Tensor): Tensor whose selected diagonal is replaced.
        src (torch.Tensor): Values written along the diagonal.
        offset (int, optional): Diagonal offset. Defaults to ``0``.
        dim1 (int, optional): First diagonal dimension. Defaults to ``0``.
        dim2 (int, optional): Second diagonal dimension. Defaults to ``1``.

    Returns:
        torch.Tensor: Copy of ``input`` with the selected diagonal replaced.
    """
    if dim1 < 0:
        dim1 += input.ndim
    if dim2 < 0:
        dim2 += input.ndim

    # Length of the diagonal along the (dim1, dim2) plane.
    d1 = input.shape[dim1]
    d2 = input.shape[dim2]
    if offset >= 0:
        diag_len = max(0, min(d1, d2 - offset))
        i_start, j_start = 0, offset
    else:
        diag_len = max(0, min(d1 + offset, d2))
        i_start, j_start = -offset, 0

    if diag_len == 0:
        return input.clone()

    # Compute strides for `input` to map (multi-index) → flat index.
    strides = []
    s = 1
    for size in reversed(input.shape):
        strides.insert(0, s)
        s *= size
    stride1 = strides[dim1]
    stride2 = strides[dim2]

    diag_arange = torch.arange(diag_len, device=input.device, dtype=torch.long)
    # Flat offset contributed by the (dim1, dim2) plane for each diagonal step.
    diag_flat = (i_start + diag_arange) * stride1 + (j_start + diag_arange) * stride2

    # Other dimensions form the "batch" axes that broadcast across the diagonal.
    other_dims = [d for d in range(input.ndim) if d not in (dim1, dim2)]
    other_shape = [input.shape[d] for d in other_dims]
    other_strides = [strides[d] for d in other_dims]

    if other_dims:
        # Build a flat-index grid over the batch dims.
        grids = []
        for i, size in enumerate(other_shape):
            view_shape = [1] * len(other_dims)
            view_shape[i] = -1
            grid = (
                torch.arange(size, device=input.device, dtype=torch.long).view(view_shape)
                * other_strides[i]
            )
            grids.append(grid)
        batch_flat = grids[0]
        for g in grids[1:]:
            batch_flat = batch_flat + g
        # Final shape: src has the batch dims followed by the diagonal length.
        # Flat indices: batch_flat (broadcast) + diag_flat (last-dim).
        full_indices = batch_flat.unsqueeze(-1) + diag_flat
    else:
        full_indices = diag_flat

    # `src` from PyTorch is shaped [*other_dims, diag_len]; matches full_indices.
    # Use functional torch.scatter (not scatter_) — aot_autograd requires
    # an entirely functional graph.
    flat_input = input.reshape(-1).contiguous()
    flat_input = torch.scatter(flat_input, 0, full_indices.reshape(-1), src.reshape(-1))
    return flat_input.reshape(input.shape)


def _segment_reduce_offsets_decomposition(data, reduce, offsets, initial=None):
    """Compute segment_reduce(data, reduce, offsets=offsets, initial=initial).

    Reduces along dim 0 (PyTorch's segment_reduce always reduces axis 0).
    Each segment i covers data[offsets[i]:offsets[i+1]]. Implemented via
    a per-position segment id (cumsum of one-hot at each boundary), then
    scatter_reduce into a result of shape [num_segments, *data.shape[1:]].
    """
    num_segments = offsets.numel() - 1
    n = data.shape[0]

    # segment_id[k] = number of boundaries <= k - 1 → 0..num_segments-1.
    pos = torch.arange(n, device=data.device, dtype=offsets.dtype)
    # Each row k: how many of offsets[1:] are ≤ k → that's its segment id.
    segment_id = (pos.unsqueeze(1) >= offsets[1:].unsqueeze(0)).sum(dim=1)
    segment_id = torch.clamp(segment_id, 0, num_segments - 1)

    out_shape = (num_segments, *data.shape[1:])

    if reduce == "sum":
        init = 0.0 if initial is None else float(initial)
        out = torch.full(out_shape, init, dtype=data.dtype, device=data.device)
        idx = segment_id.view(-1, *([1] * (data.ndim - 1))).expand_as(data)
        out = out.scatter_reduce(0, idx, data, "sum", include_self=(initial is not None))
        return out

    if reduce == "mean":
        init = 0.0 if initial is None else float(initial)
        sums = torch.full(out_shape, init, dtype=data.dtype, device=data.device)
        idx = segment_id.view(-1, *([1] * (data.ndim - 1))).expand_as(data)
        sums = sums.scatter_reduce(0, idx, data, "sum", include_self=(initial is not None))
        counts = torch.zeros(num_segments, dtype=data.dtype, device=data.device)
        counts = counts.scatter_add(0, segment_id, torch.ones_like(segment_id, dtype=data.dtype))
        counts = counts.view(num_segments, *([1] * (data.ndim - 1)))
        return sums / torch.clamp(counts, min=1.0)

    # max/min/prod via scatter_reduce produced incorrect results on Neuron
    # (identity-fill + include_self semantics did not match segment_reduce).
    # Return NotImplemented so these fall back to PyTorch's kernel; sum/mean
    # (the reductions exercised by the shape registry) are handled above.
    return NotImplemented

    return NotImplemented


@register_decomposition([aten.segment_reduce.default])
def segment_reduce_decomposition(
    data,
    reduce,
    *,
    lengths=None,
    indices=None,
    offsets=None,
    axis=0,
    unsafe=False,
    initial=None,
):
    """Decompose axis-zero segment reduction into offsets and scatter reductions.

    Args:
        data (torch.Tensor): Values partitioned into segments.
        reduce (str): Reduction name; only ``sum`` and ``mean`` are handled.
        lengths (torch.Tensor | None, optional): Segment lengths used when offsets are absent.
            Defaults to ``None``.
        indices (torch.Tensor | None, optional): Unsupported mode. Defaults to ``None``.
        offsets (torch.Tensor | None, optional): Segment boundaries, preferred over lengths.
            Defaults to ``None``.
        axis (int, optional): Reduction axis. Defaults to ``0``.
        unsafe (bool, optional): Unused bounds flag. Defaults to ``False``.
        initial (Number | None, optional): Value added before each reduction. Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Segment sums or means, or ``NotImplemented``.

    Note:
        Unsupported modes return ``NotImplemented``. Empty means without ``initial`` become zero.
    """
    if axis != 0 or indices is not None:
        return NotImplemented
    if offsets is None and lengths is None:
        return NotImplemented

    if offsets is None:
        # Convert lengths → offsets: offsets[0] = 0, offsets[i] = sum(lengths[:i]).
        zero = torch.zeros(1, dtype=lengths.dtype, device=lengths.device)
        offsets = torch.cat([zero, torch.cumsum(lengths, dim=0)])

    return _segment_reduce_offsets_decomposition(data, reduce, offsets, initial)


@register_decomposition([aten._segment_reduce_backward.default])
def _segment_reduce_backward_decomposition(
    grad,
    output,
    data,
    reduce,
    *,
    lengths=None,
    offsets=None,
    axis=0,
    initial=None,
):
    """Decompose _segment_reduce_backward for axis 0, lengths= or offsets= modes.

    For `sum`: grad flows uniformly to all positions in each segment.
    For `mean`: grad / segment_length to every position in each segment.
    Other reductions (max/min/prod) require argmax-style routing that we
    skip for now and return NotImplemented (PyTorch handles those via
    register_meta + the eager kernel when CPU fallback is allowed).
    """
    if axis != 0:
        return NotImplemented
    if offsets is None and lengths is None:
        return NotImplemented
    if reduce not in ("sum", "mean"):
        return NotImplemented

    if offsets is None:
        zero = torch.zeros(1, dtype=lengths.dtype, device=lengths.device)
        offsets = torch.cat([zero, torch.cumsum(lengths, dim=0)])

    num_segments = offsets.numel() - 1
    n = data.shape[0]
    pos = torch.arange(n, device=data.device, dtype=offsets.dtype)
    segment_id = (pos.unsqueeze(1) >= offsets[1:].unsqueeze(0)).sum(dim=1)
    segment_id = torch.clamp(segment_id, 0, num_segments - 1)

    # Pull the per-segment grad back into per-position gradients.
    idx = segment_id.view(-1, *([1] * (data.ndim - 1))).expand_as(data)
    grad_data = torch.gather(grad, 0, idx)

    if reduce == "mean":
        counts = torch.zeros(num_segments, dtype=data.dtype, device=data.device)
        counts = counts.scatter_add(0, segment_id, torch.ones_like(segment_id, dtype=data.dtype))
        counts = torch.clamp(counts, min=1.0)
        per_pos_count = torch.gather(counts, 0, segment_id)
        per_pos_count = per_pos_count.view(-1, *([1] * (data.ndim - 1)))
        grad_data = grad_data / per_pos_count

    return grad_data


@register_decomposition([aten.avg_pool3d.default])
def avg_pool3d_divisor_override_decomp(
    input,
    kernel_size,
    stride=(),
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    """Decompose ``avg_pool3d`` with ``divisor_override`` into a window sum and a division.

    The torch-mlir lowering ignores ``divisor_override``. The default lowering with
    ``count_include_pad=True``, times the PyTorch window count, gives the window sum with
    the same pooling geometry. The sum is in float32, so a 16-bit result rounds once.
    Integer inputs truncate the quotient, as on the CPU, and are exact while the window
    sum is below 2**24. Calls without ``divisor_override`` use the default lowering.
    """
    if divisor_override is None:
        return NotImplemented
    k = _tuple(kernel_size, 3)
    s = _tuple(stride, 3) if stride else k
    p = _tuple(padding, 3) if padding else (0, 0, 0)
    x = input if input.dtype == torch.float32 else input.float()
    avg = aten.avg_pool3d.default(x, k, s, p, ceil_mode, True, None)
    # The PyTorch window count for count_include_pad=True. It is the kernel size except at
    # the ceil-mode tail. Build it from constant runs: an iota-based count map makes
    # neuronx-cc hang in RelaxPredicates.
    counts = []
    for o, i, kd, sd, pd in zip(avg.shape[-3:], input.shape[-3:], k, s, p, strict=True):
        per_window = [min(j * sd + kd, i + 2 * pd) - j * sd for j in range(o)]
        runs = [(c, len(list(g))) for c, g in itertools.groupby(per_window)]
        counts.append(torch.cat([x.new_full((n,), c) for c, n in runs]))
    c_t, c_h, c_w = counts
    window_sum = avg * (c_t[:, None, None] * c_h[None, :, None] * c_w[None, None, :])
    if input.dtype.is_floating_point:
        return (window_sum / divisor_override).to(input.dtype)
    window_sum = torch.round(window_sum).to(input.dtype)
    return torch.div(window_sum, divisor_override, rounding_mode="trunc")


@register_decomposition([aten.avg_pool3d_backward.default])
def avg_pool3d_backward_decomposition(
    grad_output,
    input,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override=None,
):
    """Decompose batched 3-D average-pool backward into transposed convolution.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled output.
        input (torch.Tensor): Batched forward input tensor.
        kernel_size (Sequence[int]): Pooling kernel dimensions.
        stride (Sequence[int]): Pooling strides.
        padding (Sequence[int]): Pooling padding.
        ceil_mode (bool): Ignored forward setting.
        count_include_pad (bool): Ignored forward setting.
        divisor_override (int | None, optional): Optional fixed divisor. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient produced by the depthwise transposed convolution.

    Note:
        Channels are read from dimension one, so unbatched inputs fail. Ceil-mode geometry can
        exceed ``input``; no per-position divisor correction is applied.
    """
    kT, kH, kW = _tuple(kernel_size, 3)
    sT, sH, sW = _tuple(stride, 3) if stride else (kT, kH, kW)
    pT, pH, pW = _tuple(padding, 3) if padding else (0, 0, 0)

    divisor = float(divisor_override) if divisor_override is not None else float(kT * kH * kW)
    grad_scaled = grad_output / divisor

    C = input.shape[1]
    weight = torch.ones(
        (C, 1, kT, kH, kW),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )

    # conv_transpose3d output formula:
    #   out = (in - 1) * stride - 2 * padding + kernel + output_padding
    # We need out == input spatial size; solve for output_padding.
    in_T, in_H, in_W = input.shape[-3:]
    out_T, out_H, out_W = grad_output.shape[-3:]
    output_padding = (
        max(0, in_T - ((out_T - 1) * sT - 2 * pT + kT)),
        max(0, in_H - ((out_H - 1) * sH - 2 * pH + kH)),
        max(0, in_W - ((out_W - 1) * sW - 2 * pW + kW)),
    )

    return F.conv_transpose3d(
        grad_scaled,
        weight,
        bias=None,
        stride=(sT, sH, sW),
        padding=(pT, pH, pW),
        output_padding=output_padding,
        groups=C,
    )


@register_decomposition([aten.max_pool3d_with_indices.default])
def max_pool3d_with_indices_decomposition(
    input,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Decompose 3-D max pooling into window slices, maximum reduction, and flat indices.

    Args:
        input (torch.Tensor): Input tensor.
        kernel_size (Sequence[int]): Pooling kernel dimensions.
        stride (Sequence[int] | None, optional): Pooling strides, or the kernel size when omitted.
            Defaults to ``None``.
        padding (Sequence[int] | int, optional): Spatial padding. Defaults to ``0``.
        dilation (Sequence[int] | int, optional): Kernel dilation. Defaults to ``1``.
        ceil_mode (bool, optional): Whether to use ceil-mode output sizing. Defaults to ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Pooled values and per-channel
            spatial indices, or ``NotImplemented`` outside the supported case.

    Note:
        Handles dilation one and ``ceil_mode=False``; padded positions use negative infinity and
            ties follow stacked row-major kernel order.
    """
    kT, kH, kW = _tuple(kernel_size, 3)
    sT, sH, sW = _tuple(stride, 3) if stride else (kT, kH, kW)
    pT, pH, pW = _tuple(padding, 3) if padding else (0, 0, 0)
    dT, dH, dW = _tuple(dilation, 3) if dilation else (1, 1, 1)

    if (dT, dH, dW) != (1, 1, 1) or ceil_mode:
        return NotImplemented

    # Pad spatial dims with -inf so padded positions never win argmax.
    x = F.pad(input, (pW, pW, pH, pH, pT, pT), value=float("-inf")) if (pT or pH or pW) else input

    in_T, in_H, in_W = x.shape[-3:]
    oT = (in_T - kT) // sT + 1
    oH = (in_H - kH) // sH + 1
    oW = (in_W - kW) // sW + 1

    # Build kT*kH*kW slices, each [..., oT, oH, oW]; stack as a new last dim.
    val_tiles = []
    for kt in range(kT):
        for kh in range(kH):
            for kw in range(kW):
                val_tiles.append(
                    x[
                        ...,
                        kt : kt + (oT - 1) * sT + 1 : sT,
                        kh : kh + (oH - 1) * sH + 1 : sH,
                        kw : kw + (oW - 1) * sW + 1 : sW,
                    ]
                )
    stacked = torch.stack(val_tiles, dim=-1)
    values, local_argmax = torch.max(stacked, dim=-1)

    # Map kernel-local argmax (range [0, kT*kH*kW)) → absolute position in the
    # original (un-padded) input, then to a flat T*H*W index.
    H_orig = input.shape[-2]
    W_orig = input.shape[-1]

    kt_idx = local_argmax // (kH * kW)
    kh_idx = (local_argmax // kW) % kH
    kw_idx = local_argmax % kW

    prefix_shape = (1,) * (local_argmax.ndim - 3)
    t_grid = (
        torch.arange(oT, device=input.device, dtype=torch.long).reshape(*prefix_shape, oT, 1, 1)
        * sT
        - pT
    )
    h_grid = (
        torch.arange(oH, device=input.device, dtype=torch.long).reshape(*prefix_shape, 1, oH, 1)
        * sH
        - pH
    )
    w_grid = (
        torch.arange(oW, device=input.device, dtype=torch.long).reshape(*prefix_shape, 1, 1, oW)
        * sW
        - pW
    )

    indices = (t_grid + kt_idx) * (H_orig * W_orig) + (h_grid + kh_idx) * W_orig + (w_grid + kw_idx)

    return values, indices


@register_decomposition([aten.max_pool3d_with_indices_backward.default])
def max_pool3d_with_indices_backward_decomposition(
    grad_output,
    input,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    indices,
):
    """Decompose 3-D max-pool backward into flat spatial ``scatter_add``.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled values.
        input (torch.Tensor): Forward input tensor.
        kernel_size (Sequence[int]): Unused forward kernel dimensions.
        stride (Sequence[int]): Unused forward strides.
        padding (Sequence[int]): Unused forward padding.
        dilation (Sequence[int]): Unused forward dilation.
        ceil_mode (bool): Unused forward ceil-mode setting.
        indices (torch.Tensor): Forward per-channel flat spatial indices.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    # Unused — kept to match the op signature.
    del kernel_size, stride, padding, dilation, ceil_mode

    spatial_in = input.shape[-3:]
    flat_size = spatial_in[0] * spatial_in[1] * spatial_in[2]
    leading = input.shape[:-3]

    grad_in_flat = torch.zeros(
        (*leading, flat_size),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    idx_flat = indices.reshape(*leading, -1).to(torch.long)
    grad_out_flat = grad_output.reshape(*leading, -1)

    grad_in_flat = grad_in_flat.scatter_add(-1, idx_flat, grad_out_flat)
    return grad_in_flat.reshape(input.shape)


def _adaptive_window_index(o_size, i_size, device):
    """Per-output-index window map for adaptive pooling along one dim.

    Output index ``o`` pools the input range ``[floor(o*I/O), ceil((o+1)*I/O))``.
    Windows are non-uniform in length (differ by at most 1), so we build a
    fixed-width ``(O, max_w)`` index grid padded to the largest window and a
    boolean ``valid`` mask marking the real members. ``max_w`` is computed in
    pure Python from the static sizes (no tensor ``.item()``, which would force
    a data-dependent guard).
    """
    o = torch.arange(o_size, device=device)
    start = (o * i_size) // o_size
    end = ((o + 1) * i_size + (o_size - 1)) // o_size  # ceil division
    max_w = max(
        ((oo + 1) * i_size + (o_size - 1)) // o_size - (oo * i_size) // o_size
        for oo in range(o_size)
    )
    offs = torch.arange(max_w, device=device)
    idx = start.unsqueeze(1) + offs.unsqueeze(0)  # (O, max_w)
    valid = idx < end.unsqueeze(1)  # (O, max_w); padded positions are False
    idx = torch.minimum(idx, idx.new_full((), i_size - 1))  # clamp OOB to last
    return idx, valid, max_w


def _neg_fill(x):
    """A scalar 'lose-the-max' sentinel matching x's dtype."""
    neg = float("-inf") if x.dtype.is_floating_point else torch.iinfo(x.dtype).min
    return torch.full_like(x, neg)


@register_decomposition([aten.adaptive_max_pool2d.default])
def adaptive_max_pool2d_decomposition(self, output_size):
    """Decompose adaptive 2-D max pooling into window gathers and masked maxima.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output height and width.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Pooled values and flat per-channel spatial indices.

    Note:
        Fixed-width gathered windows are masked to represent nonuniform adaptive windows; ties
            choose the first row-major element as ATen does.
    """
    iH, iW = self.shape[-2], self.shape[-1]
    oH, oW = int(output_size[0]), int(output_size[1])
    device = self.device

    idxH, validH, wH = _adaptive_window_index(oH, iH, device)
    idxW, validW, wW = _adaptive_window_index(oW, iW, device)

    # Gather windows: (..., iH, iW) -> (..., oH, wH, iW) -> (..., oH, wH, oW, wW)
    xH = self.index_select(-2, idxH.reshape(-1)).reshape(*self.shape[:-2], oH, wH, iW)
    xHW = xH.index_select(-1, idxW.reshape(-1)).reshape(*xH.shape[:-1], oW, wW)
    xHW = xHW.movedim(-3, -2)  # (..., oH, oW, wH, wW)

    mask = validH.reshape(oH, 1, wH, 1) & validW.reshape(1, oW, 1, wW)
    xHW = torch.where(mask, xHW, _neg_fill(xHW))

    win = xHW.reshape(*xHW.shape[:-2], wH * wW)  # (..., oH, oW, wH*wW)
    values, win_argmax = win.max(-1)  # (..., oH, oW)

    # Absolute flat (iH*iW) index per window slot, then select the argmax slot.
    flat_idx = (idxH.reshape(oH, 1, wH, 1) * iW + idxW.reshape(1, oW, 1, wW)).reshape(
        oH, oW, wH * wW
    )
    lead = values.ndim - 2
    flat_idx = flat_idx.reshape((1,) * lead + (oH, oW, wH * wW)).expand(*values.shape, wH * wW)
    indices = torch.gather(flat_idx, -1, win_argmax.unsqueeze(-1)).squeeze(-1)
    return values, indices


@register_decomposition([aten.adaptive_max_pool2d_backward.default])
def adaptive_max_pool2d_backward_decomposition(grad_output, self, indices):
    """Decompose adaptive 2-D max-pool backward into flat spatial ``scatter_add``.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled values.
        self (torch.Tensor): Forward input tensor.
        indices (torch.Tensor): Forward per-channel flat spatial indices.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    iH, iW = self.shape[-2], self.shape[-1]
    leading = self.shape[:-2]
    grad_in = torch.zeros((*leading, iH * iW), dtype=grad_output.dtype, device=grad_output.device)
    idx_flat = indices.reshape(*leading, -1).to(torch.long)
    go_flat = grad_output.reshape(*leading, -1)
    grad_in = grad_in.scatter_add(-1, idx_flat, go_flat)
    return grad_in.reshape(self.shape)


@register_decomposition([aten.adaptive_max_pool3d.default])
def adaptive_max_pool3d_decomposition(self, output_size):
    """Decompose adaptive 3-D max pooling into window gathers and masked maxima.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output depth, height, and width.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Pooled values and flat per-channel spatial indices.

    Note:
        Fixed-width gathered windows are masked to represent nonuniform adaptive windows.
    """
    iD, iH, iW = self.shape[-3], self.shape[-2], self.shape[-1]
    oD, oH, oW = int(output_size[0]), int(output_size[1]), int(output_size[2])
    device = self.device

    idxD, validD, wD = _adaptive_window_index(oD, iD, device)
    idxH, validH, wH = _adaptive_window_index(oH, iH, device)
    idxW, validW, wW = _adaptive_window_index(oW, iW, device)

    # Gather each spatial dim's window in turn.
    xD = self.index_select(-3, idxD.reshape(-1)).reshape(*self.shape[:-3], oD, wD, iH, iW)
    xDH = xD.index_select(-2, idxH.reshape(-1)).reshape(*xD.shape[:-2], oH, wH, iW)
    xDHW = xDH.index_select(-1, idxW.reshape(-1)).reshape(*xDH.shape[:-1], oW, wW)
    # xDHW: (..., oD, wD, oH, wH, oW, wW) -> (..., oD, oH, oW, wD, wH, wW).
    # Move the window dims (wD,wH,wW = -5,-3,-1) to the trailing 3 positions in
    # one shot; a chained movedim interleaves them and maxes over wrong axes.
    xDHW = xDHW.movedim((-5, -3, -1), (-3, -2, -1))

    mask = (
        validD.reshape(oD, 1, 1, wD, 1, 1)
        & validH.reshape(1, oH, 1, 1, wH, 1)
        & validW.reshape(1, 1, oW, 1, 1, wW)
    )
    xDHW = torch.where(mask, xDHW, _neg_fill(xDHW))

    win = xDHW.reshape(*xDHW.shape[:-3], wD * wH * wW)  # (..., oD, oH, oW, wD*wH*wW)
    values, win_argmax = win.max(-1)

    flat_idx = (
        idxD.reshape(oD, 1, 1, wD, 1, 1) * (iH * iW)
        + idxH.reshape(1, oH, 1, 1, wH, 1) * iW
        + idxW.reshape(1, 1, oW, 1, 1, wW)
    ).reshape(oD, oH, oW, wD * wH * wW)
    lead = values.ndim - 3
    flat_idx = flat_idx.reshape((1,) * lead + (oD, oH, oW, wD * wH * wW)).expand(
        *values.shape, wD * wH * wW
    )
    indices = torch.gather(flat_idx, -1, win_argmax.unsqueeze(-1)).squeeze(-1)
    return values, indices


@register_decomposition([aten.adaptive_max_pool3d_backward.default])
def adaptive_max_pool3d_backward_decomposition(grad_output, self, indices):
    """Decompose adaptive 3-D max-pool backward into flat spatial ``scatter_add``.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled values.
        self (torch.Tensor): Forward input tensor.
        indices (torch.Tensor): Forward per-channel flat spatial indices.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    iD, iH, iW = self.shape[-3], self.shape[-2], self.shape[-1]
    leading = self.shape[:-3]
    grad_in = torch.zeros(
        (*leading, iD * iH * iW), dtype=grad_output.dtype, device=grad_output.device
    )
    idx_flat = indices.reshape(*leading, -1).to(torch.long)
    go_flat = grad_output.reshape(*leading, -1)
    grad_in = grad_in.scatter_add(-1, idx_flat, go_flat)
    return grad_in.reshape(self.shape)


@register_decomposition([aten.max_pool2d_with_indices_backward.default])
def max_pool2d_with_indices_backward_decomposition(
    grad_output,
    self,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    indices,
):
    """Decompose 2-D max-pool backward into flat spatial ``scatter_add``.

    Args:
        grad_output (torch.Tensor): Gradient of the pooled values.
        self (torch.Tensor): Forward input tensor.
        kernel_size (Sequence[int]): Unused forward kernel dimensions.
        stride (Sequence[int]): Unused forward strides.
        padding (Sequence[int]): Unused forward padding.
        dilation (Sequence[int]): Unused forward dilation.
        ceil_mode (bool): Unused forward ceil-mode setting.
        indices (torch.Tensor): Forward per-channel flat spatial indices.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    del kernel_size, stride, padding, dilation, ceil_mode

    iH, iW = self.shape[-2], self.shape[-1]
    leading = self.shape[:-2]
    grad_in = torch.zeros((*leading, iH * iW), dtype=grad_output.dtype, device=grad_output.device)
    idx_flat = indices.reshape(*leading, -1).to(torch.long)
    go_flat = grad_output.reshape(*leading, -1)
    grad_in = grad_in.scatter_add(-1, idx_flat, go_flat)
    return grad_in.reshape(self.shape)


def _fractional_starts(samples, i_size, o_size, pool_size):
    """Per-output window start indices for fractional max pooling along one dim.

    Faithful port of aten's generate_intervals (FractionalMaxPooling.h): with
    ``alpha = (I - pool) / (O - 1)``, output ``i < O-1`` starts at
    ``int((i + u) * alpha) - int(u * alpha)`` (truncation toward zero); the last
    start is pinned to ``I - pool``. ``samples`` is the per-(N,C) random value
    tensor of shape ``(N, C)``; returns ``(N, C, O)`` long start indices.
    Windows are fixed size (= pool_size); only the starts vary.
    """
    if o_size == 1:
        return samples.new_full((*samples.shape, 1), i_size - pool_size).to(torch.long)
    alpha = float(i_size - pool_size) / float(o_size - 1)
    i = torch.arange(o_size, device=samples.device, dtype=samples.dtype)  # (O,)
    u = samples.unsqueeze(-1)  # (N, C, 1)
    # truncation toward zero (positive operands) == trunc; matches static_cast<int>
    seq = torch.trunc((i + u) * alpha) - torch.trunc(u * alpha)  # (N, C, O)
    last = samples.new_full((*samples.shape, 1), i_size - pool_size)
    seq = torch.cat([seq[..., :-1], last], dim=-1)
    return seq.to(torch.long)


@register_decomposition([aten.fractional_max_pool2d.default])
def fractional_max_pool2d_decomposition(self, kernel_size, output_size, random_samples):
    """Decompose fractional 2-D max pooling into sampled-window gathers and maxima.

    Args:
        self (torch.Tensor): Four-dimensional input tensor.
        kernel_size (Sequence[int]): Fixed pooling window dimensions.
        output_size (Sequence[int]): Requested output height and width.
        random_samples (torch.Tensor): Per-batch, per-channel width and height samples.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Pooled values and flat spatial
            indices, or ``NotImplemented`` for non-4-D inputs.

    Note:
        Ports ATen's sampled interval construction; sample component zero selects width and
            component one selects height.
    """
    if self.ndim != 4:
        return NotImplemented
    N, C, iH, iW = self.shape
    kH, kW = _tuple(kernel_size, 2)
    oH, oW = int(output_size[0]), int(output_size[1])

    sW = random_samples[..., 0]  # (N, C) — index 0 is width
    sH = random_samples[..., 1]  # index 1 is height
    start_h = _fractional_starts(sH, iH, oH, kH)  # (N, C, oH)
    start_w = _fractional_starts(sW, iW, oW, kW)  # (N, C, oW)

    ar_h = torch.arange(kH, device=self.device)
    ar_w = torch.arange(kW, device=self.device)
    idx_h = (start_h.unsqueeze(-1) + ar_h).reshape(N, C, oH * kH)
    idx_w = (start_w.unsqueeze(-1) + ar_w).reshape(N, C, oW * kW)

    gh = torch.gather(self, 2, idx_h.unsqueeze(-1).expand(N, C, oH * kH, iW))
    gh = gh.reshape(N, C, oH, kH, iW)
    gw = torch.gather(gh, 4, idx_w.reshape(N, C, 1, 1, oW * kW).expand(N, C, oH, kH, oW * kW))
    win = gw.reshape(N, C, oH, kH, oW, kW).movedim(3, 4)  # (N,C,oH,oW,kH,kW)

    flat = win.reshape(N, C, oH, oW, kH * kW)
    values, argmax = flat.max(-1)

    abs_h = start_h.reshape(N, C, oH, 1, 1, 1) + ar_h.reshape(1, 1, 1, 1, kH, 1)
    abs_w = start_w.reshape(N, C, 1, oW, 1, 1) + ar_w.reshape(1, 1, 1, 1, 1, kW)
    flat_pos = (abs_h * iW + abs_w).reshape(N, C, oH, oW, kH * kW)
    indices = torch.gather(flat_pos, -1, argmax.unsqueeze(-1)).squeeze(-1)
    return values, indices


@register_decomposition([aten.fractional_max_pool3d.default])
def fractional_max_pool3d_decomposition(self, kernel_size, output_size, random_samples):
    """Decompose fractional 3-D max pooling into sampled-window gathers and maxima.

    Args:
        self (torch.Tensor): Five-dimensional input tensor.
        kernel_size (Sequence[int]): Fixed pooling window dimensions.
        output_size (Sequence[int]): Requested output depth, height, and width.
        random_samples (torch.Tensor): Per-batch, per-channel depth, height, and width samples.

    Returns:
        tuple[torch.Tensor, torch.Tensor] | NotImplemented: Pooled values and flat spatial
            indices, or ``NotImplemented`` for non-5-D inputs.

    Note:
        Ports ATen's sampled interval construction; sample components zero, one, and two select
            depth, height, and width.
    """
    if self.ndim != 5:
        return NotImplemented
    N, C, iD, iH, iW = self.shape
    kD, kH, kW = _tuple(kernel_size, 3)
    oD, oH, oW = int(output_size[0]), int(output_size[1]), int(output_size[2])

    start_d = _fractional_starts(random_samples[..., 0], iD, oD, kD)  # (N,C,oD)
    start_h = _fractional_starts(random_samples[..., 1], iH, oH, kH)
    start_w = _fractional_starts(random_samples[..., 2], iW, oW, kW)

    ar_d = torch.arange(kD, device=self.device)
    ar_h = torch.arange(kH, device=self.device)
    ar_w = torch.arange(kW, device=self.device)
    idx_d = (start_d.unsqueeze(-1) + ar_d).reshape(N, C, oD * kD)
    idx_h = (start_h.unsqueeze(-1) + ar_h).reshape(N, C, oH * kH)
    idx_w = (start_w.unsqueeze(-1) + ar_w).reshape(N, C, oW * kW)

    gd = torch.gather(self, 2, idx_d.reshape(N, C, oD * kD, 1, 1).expand(N, C, oD * kD, iH, iW))
    gd = gd.reshape(N, C, oD, kD, iH, iW)
    gh = torch.gather(
        gd, 4, idx_h.reshape(N, C, 1, 1, oH * kH, 1).expand(N, C, oD, kD, oH * kH, iW)
    )
    gh = gh.reshape(N, C, oD, kD, oH, kH, iW)
    gw = torch.gather(
        gh,
        6,
        idx_w.reshape(N, C, 1, 1, 1, 1, oW * kW).expand(N, C, oD, kD, oH, kH, oW * kW),
    )
    win = gw.reshape(N, C, oD, kD, oH, kH, oW, kW)
    # (N,C,oD,kD,oH,kH,oW,kW) -> (N,C,oD,oH,oW,kD,kH,kW)
    win = win.movedim((3, 5, 7), (5, 6, 7))
    flat = win.reshape(N, C, oD, oH, oW, kD * kH * kW)
    values, argmax = flat.max(-1)

    # start_* has no kernel axis; reshape with kD/kH/kW=1 and let ar_* broadcast.
    abs_d = start_d.reshape(N, C, oD, 1, 1, 1, 1, 1) + ar_d.reshape(1, 1, 1, 1, 1, kD, 1, 1)
    abs_h = start_h.reshape(N, C, 1, oH, 1, 1, 1, 1) + ar_h.reshape(1, 1, 1, 1, 1, 1, kH, 1)
    abs_w = start_w.reshape(N, C, 1, 1, oW, 1, 1, 1) + ar_w.reshape(1, 1, 1, 1, 1, 1, 1, kW)
    flat_pos = (abs_d * (iH * iW) + abs_h * iW + abs_w).reshape(N, C, oD, oH, oW, kD * kH * kW)
    indices = torch.gather(flat_pos, -1, argmax.unsqueeze(-1)).squeeze(-1)
    return values, indices


@register_decomposition([aten.argsort.default, aten.argsort.stable])
def argsort_decomposition(input, dim=-1, descending=False, stable=False):
    """Decompose ``argsort`` into the indices returned by ``sort``.

    Args:
        input (torch.Tensor): Values to order.
        dim (int, optional): Sorting dimension. Defaults to ``-1``.
        descending (bool, optional): Whether to sort greatest first. Defaults to ``False``.
        stable (bool, optional): Whether equal values preserve input order. Defaults to
            ``False``.

    Returns:
        torch.Tensor: Indices that order ``input`` along ``dim``.
    """
    if _use_device_sort(input, dim):
        return device_sort.sort(input, dim, descending)[1]
    return torch.sort(input, dim=dim, descending=descending, stable=stable)[1]


def _on_neuron(x):
    """False for a CPU tensor, which the NKI kernel cannot take."""
    return x.device.type != "cpu"


def _use_device_sort(x, dim, k=None):
    """True when a sort (``k is None``) or a topk of ``k`` along ``dim`` uses the device sort.

    It serves every int32 and int64 call it can, because the compiler TopK rounds them to fp32.
    int64 keys sort on their low 32 bits. It also serves the calls that the compiler TopK cannot
    compile, a sort of ``MIN_SORT_NUMEL`` or more, and a topk of ``MIN_TOPK_K`` or more over
    ``MIN_NUMEL`` or more.
    """
    # graph_break_ops imports this module while it collects the block list.
    from torch_neuronx.neuron_dynamo_backend.graph_break_ops import compiler_topk_fits

    n = x.size(dim) if x.dim() > 0 else 1
    if not isinstance(n, int) or k == 0:
        return False
    if x.dtype in (torch.int32, torch.int64):
        return _on_neuron(x) and device_sort.serves(x, dim)
    if k is None:
        fast = n >= device_sort.MIN_SORT_NUMEL
        k = n
    else:
        fast = n >= device_sort.MIN_NUMEL and k >= device_sort.MIN_TOPK_K
    if compiler_topk_fits(n, k) and not fast:
        return False
    return device_sort.supported(x, dim)


@register_decomposition([aten.sort.default, aten.sort.stable])
def sort_decomposition(self, dim=-1, descending=False, *, stable=None):
    """Decompose ``sort`` into the device sort for long rows, else into full-length ``topk``.

    Args:
        self (torch.Tensor): Values to sort.
        dim (int, optional): Sorting dimension. Defaults to ``-1``.
        descending (bool, optional): Whether to sort greatest first. Defaults to ``False``.
        stable (bool | None, optional): The device sort is always stable. The ``topk`` path
            ignores it. Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Sorted values and their indices.
    """
    k = self.size(dim) if self.dim() > 0 else 1
    if _use_device_sort(self, dim):
        return device_sort.sort(self, dim, descending)
    return torch.topk(self, k, dim=dim, largest=descending, sorted=True)


@register_decomposition([aten.mode.default])
def mode_decomposition(self, dim=-1, keepdim=False):
    """Decompose ``mode`` into pairwise frequency counts and reductions.

    Args:
        self (torch.Tensor): Input values.
        dim (int, optional): Reduction dimension. Defaults to ``-1``.
        keepdim (bool, optional): Whether to retain the reduced dimension. Defaults to
            ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Modal values and their last occurrence indices.

    Note:
        Frequency ties choose the smallest value to match ATen. The pairwise equality matrix
            costs ``O(N**2)`` along the reduced dimension. The ``mode.values`` out variant
            functionalizes to ``mode.default`` and is also covered by this decomposition.
    """
    # 0-d: the scalar is its own mode at index 0.
    if self.dim() == 0:
        return self.clone(), torch.zeros((), dtype=torch.long, device=self.device)
    if dim < 0:
        dim += self.dim()

    # Move the reduced axis last so the pairwise comparison is over the trailing
    # dim; movedim preserves the order of the other axes, so the reduced shape
    # already matches aten's "dim removed" layout.
    xm = self.movedim(dim, -1)
    n = xm.shape[-1]

    # counts[..., i] = number of elements in the slice equal to xm[..., i].
    counts = (xm.unsqueeze(-1) == xm.unsqueeze(-2)).sum(-1)
    is_max = counts == counts.max(-1, keepdim=True).values

    # Among the max-frequency positions, pick the smallest value. Fill the
    # non-candidate positions with the per-slice max (a real value >= every
    # element) so they can never win the min.
    slice_max = xm.max(-1, keepdim=True).values
    mode_val = torch.where(is_max, xm, slice_max).min(-1).values

    # Index: last occurrence of mode_val along the reduced axis.
    is_modeval = xm == mode_val.unsqueeze(-1)
    idx_range = torch.arange(n, device=self.device)
    mode_idx = (
        torch.where(is_modeval, idx_range, torch.full_like(idx_range, -1))
        .max(-1)
        .values.to(torch.long)
    )

    if keepdim:
        mode_val = mode_val.unsqueeze(dim)
        mode_idx = mode_idx.unsqueeze(dim)
    return mode_val, mode_idx


@register_decomposition([aten.median.dim, aten.median.dim_values])
def median_dim_decomposition(input, dim=-1, keepdim=False, **kwargs):
    """Decompose dimensional ``median`` into smallest-value ``topk`` and selection.

    Args:
        input (torch.Tensor): Input values.
        dim (int, optional): Reduction dimension. Defaults to ``-1``.
        keepdim (bool, optional): Whether to retain the reduced dimension. Defaults to
            ``False``.
        **kwargs (Any): Unused schema-compatible keyword arguments.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Selected lower-middle values and source indices.

    Raises:
        IndexError: If the reduced dimension is empty.

    Note:
        NaNs follow ``topk`` ordering instead of ATen median's NaN propagation.
    """
    if input.ndim == 0:
        return input.clone(), torch.zeros((), dtype=torch.int64, device=input.device)
    if dim < 0:
        dim = input.ndim + dim
    n = input.shape[dim]
    k = (n - 1) // 2 + 1
    # topk with largest=False gives the k smallest elements in sorted order;
    # the last one (index k-1) is the median.
    topk_vals, topk_indices = torch.topk(input, k, dim=dim, largest=False, sorted=True)
    values = topk_vals.select(dim, k - 1)
    indices = topk_indices.select(dim, k - 1)
    if keepdim:
        values = values.unsqueeze(dim)
        indices = indices.unsqueeze(dim)
    return values, indices


@register_decomposition([aten.median.default])
def median_decomposition(input):
    """Decompose nondimensional ``median`` into flattened smallest-value ``topk``.

    Args:
        input (torch.Tensor): Input values.

    Returns:
        torch.Tensor: Selected lower-middle value of the flattened input.

    Raises:
        IndexError: If ``input`` is empty.

    Note:
        NaNs follow ``topk`` ordering instead of ATen median's NaN propagation.
    """
    flat = input.flatten()
    n = flat.shape[0]
    k = (n - 1) // 2 + 1
    topk_vals = torch.topk(flat, k, dim=0, largest=False, sorted=True)[0]
    return topk_vals[k - 1]


@register_decomposition([aten.nanmedian.dim, aten.nanmedian.dim_values])
def nanmedian_dim_decomposition(input, dim=-1, keepdim=False, **kwargs):
    """Decompose dimensional ``nanmedian`` into NaN replacement, ``topk``, and gathering.

    Args:
        input (torch.Tensor): Input values.
        dim (int, optional): Reduction dimension. Defaults to ``-1``.
        keepdim (bool, optional): Whether to retain the reduced dimension. Defaults to
            ``False``.
        **kwargs (Any): Unused schema-compatible keyword arguments.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Non-NaN lower medians and source indices.

    Raises:
        RuntimeError: If the reduced dimension is empty.

    Note:
        All-NaN slices return NaN with index zero.
    """
    if input.ndim == 0:
        return input.clone(), torch.zeros((), dtype=torch.int64, device=input.device)
    if dim < 0:
        dim = input.ndim + dim
    filled = torch.where(torch.isnan(input), torch.full_like(input, float("inf")), input)
    n = input.shape[dim]
    non_nan_count = (~torch.isnan(input)).to(torch.int64).sum(dim=dim, keepdim=True)
    all_nan_mask = non_nan_count == 0
    # Clamp to 0 so gather index is valid even when all elements are NaN
    k_idx = torch.clamp((non_nan_count - 1) // 2, min=0).to(torch.int64)
    topk_vals, topk_indices = torch.topk(filled, n, dim=dim, largest=False, sorted=True)
    values = torch.gather(topk_vals, dim, k_idx)
    indices = torch.gather(topk_indices, dim, k_idx)
    # Return NaN (and index 0) for all-NaN slices to match PyTorch semantics
    values = torch.where(all_nan_mask, torch.full_like(values, float("nan")), values)
    indices = torch.where(all_nan_mask, torch.zeros_like(indices), indices)
    if not keepdim:
        values = values.squeeze(dim)
        indices = indices.squeeze(dim)
    return values, indices


@register_decomposition([aten.nanmedian.default])
def nanmedian_decomposition(input):
    """Decompose scalar ``nanmedian`` into NaN replacement and flattened ``topk``.

    Args:
        input (torch.Tensor): Input values.

    Returns:
        torch.Tensor: Lower median of the non-NaN flattened values, or NaN when all values are
            NaN.

    Raises:
        RuntimeError: If ``input`` is empty.
    """
    flat = input.flatten()
    filled = torch.where(torch.isnan(flat), torch.full_like(flat, float("inf")), flat)
    n = flat.shape[0]
    non_nan_count = (~torch.isnan(flat)).to(torch.int64).sum()
    k_idx = torch.clamp((non_nan_count - 1) // 2, min=0).reshape(1)
    topk_vals = torch.topk(filled, n, dim=0, largest=False, sorted=True)[0]
    result = torch.gather(topk_vals, 0, k_idx).squeeze(0)
    return torch.where(non_nan_count == 0, torch.full_like(result, float("nan")), result)


@register_decomposition([aten.native_dropout.default])
def native_dropout_decomposition(input, p: float, train: bool = True):
    """Decompose native dropout into seeded uniform sampling and masking.

    Args:
        input (torch.Tensor): Tensor to mask.
        p (float): Drop probability.
        train (bool, optional): Whether to apply dropout. Defaults to ``True``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Scaled output and Boolean keep mask.

    Raises:
        RuntimeError: If training is enabled and ``p`` lies outside ``[0, 1]``.
    """
    if train and not (0.0 <= float(p) <= 1.0):
        raise RuntimeError(f"dropout probability has to be between 0 and 1, but got {p}")

    if not train or p == 0.0:
        mask = torch.ones(input.shape, dtype=torch.bool, device=input.device)
        scale = 1.0
    elif p == 1.0:
        mask = torch.zeros(input.shape, dtype=torch.bool, device=input.device)
        scale = 0.0
    else:
        keep_prob = 1.0 - p
        if _has_nki_rng:
            mask = rand(input, list(input.shape)) < keep_prob
        else:
            mask = (
                torch.rand(list(input.shape), dtype=torch.float32, device=input.device) < keep_prob
            )
        scale = 1.0 / keep_prob

    y = input * mask.to(input.dtype) * scale
    return y, mask


# ── on-device sampling from continuous / discrete distributions ────────────
# All ops in this block reuse the on-device uniform RNG that native_dropout
# uses (nkilib.experimental.rng, exposed via ``rand`` and ``_generate_raw``).
# Normal samples are produced by the inverse-CDF (probit) transform of the
# uniform samples: for U ~ Uniform[0, 1), Z = sqrt(2) * erfinv(2*U - 1) is
# N(0, 1). ``erfinv`` is itself decomposed above via a rational-polynomial
# approximation, so the whole chain lowers with primitives the backend
# already supports.
#
# Correctness note: the coverage suite compares against a CPU oracle, which
# uses PyTorch's own (Mersenne Twister) RNG — so bit-for-bit agreement is
# impossible for these stochastic ops regardless of what we produce. The
# suite reports ``status='supported'`` iff compilation + execution succeed,
# and marks ``correctness='fail'`` when the values diverge; the ``fail``
# on these ops is expected and documents the divergence, not a bug.


def _standard_normal(ref: torch.Tensor, shape, dtype: torch.dtype = torch.float32):
    """Generate N(0, 1) samples on-device via probit(uniform).

    Args:
        ref: reference tensor (only ``ref.device`` is used).
        shape: output shape (iterable of ints).
        dtype: output dtype.

    Returns:
        Tensor of shape ``shape`` with iid N(0, 1) samples cast to ``dtype``.
    """
    return normal_fill(ref, shape, 0.0, 1.0, dtype)


def _normal_from_std(mean, std, shape, ref, dtype):
    """Return ``mean + std * z`` where ``z ~ N(0, 1)`` has the given shape.

    ``mean`` and ``std`` may be tensors or Python scalars; broadcasting is
    handled by the arithmetic on ``z``. ``ref`` supplies the device.
    """
    return normal_fill(ref, shape, mean, std, dtype)


def _standard_uniform(
    ref: torch.Tensor, shape, dtype: torch.dtype, low: float = 0.0, high: float = 1.0
):
    """Uniform samples in ``[low, high)`` via the seeded on-device RNG.

    Routes through the seeded ``rand`` HOP (``nki_kernels.rand``), the same path
    ``normal`` / ``native_dropout`` use. Ops that fall through to torch-mlir's
    ``stablehlo.rng`` instead are NOT threaded with the ``manual_seed`` GPSIMD
    state and are non-reproducible once compiled; these decompositions move the
    whole ``rand``/``randn``/``uniform``/``bernoulli`` family onto the seeded
    path so they reproduce under ``torch.manual_seed`` in the compiled graph.
    """
    return uniform_fill(ref, shape, low, high, dtype)


@register_decomposition([aten.rand.default])
def rand_decomp(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    """Decompose ``rand`` into seeded on-device uniform sampling.

    Args:
        size (Sequence[int]): Requested output shape.
        dtype (torch.dtype | None, optional): Output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout. Defaults to ``None``.
        device (torch.device | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinning option. Defaults to ``None``.

    Returns:
        torch.Tensor: Uniform samples in ``[0, 1)`` for real floating output dtypes.

    Note:
        Complex dtype fills and returns the scalar reference instead of honoring ``size``.
    """
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    ref = torch.empty((), device=device, dtype=out_dtype)
    return _standard_uniform(ref, size, out_dtype)


@register_decomposition([aten.rand_like.default])
def rand_like_decomp(
    self, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    """Decompose ``rand_like`` into seeded on-device uniform sampling.

    Args:
        self (torch.Tensor): Tensor supplying output shape, device, and default dtype.
        dtype (torch.dtype | None, optional): Output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout. Defaults to ``None``.
        device (torch.device | None, optional): Unused device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinning option. Defaults to ``None``.
        memory_format (torch.memory_format | None, optional): Unused format. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Uniform samples shaped like ``self`` for real floating output dtypes.

    Note:
        Complex ``self`` is mutated and returned; complex dtype with real ``self`` fails.
    """
    return _standard_uniform(self, self.shape, dtype if dtype is not None else self.dtype)


@register_decomposition([aten.randn.default])
def randn_decomp(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    """Decompose ``randn`` into seeded uniform sampling and a Box-Muller transform.

    Args:
        size (Sequence[int]): Output shape.
        dtype (torch.dtype | None, optional): Optional output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout placeholder. Defaults to ``None``.
        device (torch.device | None, optional): Optional output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory placeholder. Defaults to ``None``.

    Returns:
        torch.Tensor: Standard-normal samples.
    """
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    ref = torch.empty((), device=device, dtype=out_dtype)
    return _standard_normal(ref, size, out_dtype)


@register_decomposition([aten.randn_like.default])
def randn_like_decomp(
    self, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    """Decompose ``randn_like`` through seeded Box-Muller sampling.

    Args:
        self (torch.Tensor): Tensor supplying output shape, device, and default dtype.
        dtype (torch.dtype | None, optional): Output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout. Defaults to ``None``.
        device (torch.device | None, optional): Unused device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinning option. Defaults to ``None``.
        memory_format (torch.memory_format | None, optional): Unused format. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Standard-normal samples shaped like ``self`` for real floating dtypes.

    Note:
        Complex ``self`` is mutated and returned; complex dtype with real ``self`` fails.
    """
    return _standard_normal(self, self.shape, dtype if dtype is not None else self.dtype)


@register_decomposition([aten.rand.generator])
def rand_generator_decomp(
    size, *, generator=None, dtype=None, layout=None, device=None, pin_memory=None
):
    """Decompose generator-overload ``rand`` through the default overload.

    Args:
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.
        dtype (torch.dtype | None, optional): Optional output dtype. Defaults to ``None``.
        layout (torch.layout | None, optional): Optional output layout. Defaults to ``None``.
        device (torch.device | None, optional): Optional output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Optional pinned-memory setting. Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Random tensor, or ``NotImplemented`` for an explicit
            generator.
    """
    if generator is not None:
        return NotImplemented
    return aten.rand.default(size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory)


@register_decomposition([aten.randint.generator])
def randint_generator_decomp(
    high, size, *, generator=None, dtype=torch.long, layout=None, device=None, pin_memory=None
):
    """Decompose generator-overload ``randint`` through the default overload.

    Args:
        high (int): Exclusive upper bound.
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.
        dtype (torch.dtype, optional): Output dtype. Defaults to ``torch.long``.
        layout (torch.layout | None, optional): Optional output layout. Defaults to ``None``.
        device (torch.device | None, optional): Optional output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Optional pinned-memory setting. Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Integer samples in ``[0, high)``, or ``NotImplemented``
            for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return aten.randint.default(
        high, size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


@register_decomposition([aten.randint.generator_out])
def randint_generator_out_decomp(high, size, *, generator=None, out):
    """Decompose generator-overload ``randint.out`` through the non-generator out overload.

    Args:
        high (int): Exclusive upper bound.
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.
        out (torch.Tensor): Destination tensor.

    Returns:
        torch.Tensor | NotImplemented: ``out`` filled from ``[0, high)``, or ``NotImplemented``
            for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return aten.randint.out(high, size, out=out)


@register_decomposition([aten.randint.low_generator])
def randint_low_generator_decomp(
    low, high, size, *, generator=None, dtype=torch.long, layout=None, device=None, pin_memory=None
):
    """Decompose bounded generator-overload ``randint`` through the default bounded overload.

    Args:
        low (int): Inclusive lower bound.
        high (int): Exclusive upper bound.
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.
        dtype (torch.dtype, optional): Output dtype. Defaults to ``torch.long``.
        layout (torch.layout | None, optional): Optional output layout. Defaults to ``None``.
        device (torch.device | None, optional): Optional output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Optional pinned-memory setting. Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Integer samples in ``[low, high)``, or ``NotImplemented``
            for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return aten.randint.low(
        low, high, size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )


@register_decomposition([aten.randint.low_generator_out])
def randint_low_generator_out_decomp(low, high, size, *, generator=None, out):
    """Decompose bounded generator-overload ``randint.out`` through the bounded out overload.

    Args:
        low (int): Inclusive lower bound.
        high (int): Exclusive upper bound.
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.
        out (torch.Tensor): Destination tensor.

    Returns:
        torch.Tensor | NotImplemented: ``out`` filled from ``[low, high)``, or
            ``NotImplemented`` for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return aten.randint.low_out(low, high, size, out=out)


@register_decomposition([aten.uniform.default])
def uniform_decomp(self, from_=0.0, to=1.0, *, generator=None):
    """Decompose functional uniform sampling into the seeded on-device RNG path.

    Args:
        self (torch.Tensor): Tensor supplying output shape, dtype, and device.
        from_ (float, optional): Inclusive lower bound. Defaults to ``0.0``.
        to (float, optional): Exclusive upper bound. Defaults to ``1.0``.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults
            to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Uniform samples, or ``NotImplemented`` for an explicit
            generator.

    Note:
        Endpoint ordering is not validated. Complex ``self`` is filled in place and returned,
        despite this overload's functional contract.
    """
    if generator is not None:
        return NotImplemented
    return _standard_uniform(self, self.shape, self.dtype, float(from_), float(to))


@register_decomposition([aten.bernoulli.default])
def bernoulli_decomp(self, *, generator=None):
    """Decompose tensor-probability Bernoulli sampling into seeded uniform comparison.

    Args:
        self (torch.Tensor): Values compared as success probabilities without range validation.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.

    Returns:
        torch.Tensor | NotImplemented: Zero-one samples in ``self.dtype``, or ``NotImplemented``
            for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return (_standard_uniform(self, self.shape, self.dtype) < self).to(self.dtype)


@register_decomposition([aten.bernoulli.p])
def bernoulli_p_decomp(self, p=0.5, *, generator=None):
    """Decompose scalar-probability Bernoulli sampling into seeded uniform comparison.

    Args:
        self (torch.Tensor): Tensor supplying output shape, dtype, and device.
        p (float, optional): Success probability, used without range validation. Defaults to
            ``0.5``.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.

    Returns:
        torch.Tensor | NotImplemented: Zero-one samples in ``self.dtype``, or ``NotImplemented``
            for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    return (_standard_uniform(self, self.shape, self.dtype) < float(p)).to(self.dtype)


@register_decomposition([aten.multinomial.default])
def multinomial_decomp(self, num_samples, replacement=False, *, generator=None):
    """Decompose ``multinomial`` into seeded Gumbel sampling.

    Each sample adds Gumbel noise to the log-probabilities. With replacement, every sample takes
    the argmax over its own noise draw. Without replacement, the top-k of one noise draw gives the
    samples. Memory is linear in the number of categories.

    Args:
        self (torch.Tensor): 1-D or 2-D non-negative weights, one category for each element
            of the last dim. The weights are not validated.
        num_samples (int): Number of samples for each row.
        replacement (bool, optional): Draw with replacement. Defaults to ``False``.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults to
            ``None``.

    Returns:
        torch.Tensor | NotImplemented: ``int64`` category indices with the shape
            ``(*self.shape[:-1], num_samples)``, or ``NotImplemented`` for an explicit generator.
    """
    if generator is not None:
        return NotImplemented
    log_probs = torch.log(self.to(torch.float32))
    ref = torch.empty((), device=self.device, dtype=torch.float32)
    if replacement and num_samples > 1:
        log_probs = log_probs.unsqueeze(-2)
        shape = (*self.shape[:-1], num_samples, self.shape[-1])
    else:
        shape = self.shape
    u = _standard_uniform(ref, shape, torch.float32).clamp_min(torch.finfo(torch.float32).tiny)
    scores = log_probs - torch.log(-torch.log(u))
    if replacement and num_samples > 1:
        return torch.argmax(scores, dim=-1)
    return torch.topk(scores, num_samples, dim=-1).indices


@register_decomposition([aten.normal.Tensor_Tensor])
def normal_tensor_tensor(mean, std, *, generator=None):
    """Generate normal samples from tensor means and scales.

    Args:
        mean (torch.Tensor): Per-element means and random-sample metadata source.
        std (torch.Tensor): Per-element scales, used without nonnegative validation.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults
            to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Broadcast samples in ``mean.dtype``, or
            ``NotImplemented`` when ``generator`` is provided.

    Note:
        Complex ``mean`` can fail when the helper's trailing real/imag axis does not broadcast.
    """
    if generator is not None:
        return NotImplemented
    shape = torch.broadcast_shapes(mean.shape, std.shape)
    return _normal_from_std(mean, std, shape, mean, mean.dtype)


@register_decomposition([aten.normal.Tensor_Tensor_out])
def normal_tensor_tensor_out(mean, std, *, generator=None, out):
    """Write tensor-parameter normal samples to an output tensor.

    Args:
        mean (torch.Tensor): Per-element means and random-sample metadata source.
        std (torch.Tensor): Per-element scales, used without nonnegative validation.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults
            to ``None``.
        out (torch.Tensor): Destination tensor to mutate and return.

    Returns:
        torch.Tensor | NotImplemented: ``out`` after copying real-valued broadcast samples, or
            ``NotImplemented`` when ``generator`` is provided.

    Note:
        Complex ``mean`` can fail before ``out`` is written because of helper broadcasting.
    """
    if generator is not None:
        return NotImplemented
    result = normal_tensor_tensor(mean, std)
    out.copy_(result)
    return out


@register_decomposition([aten.normal.Tensor_float])
def normal_tensor_float(mean, std=1.0, *, generator=None):
    """Generate normal samples from tensor means and a scalar standard deviation.

    Args:
        mean (torch.Tensor): Per-element means, output shape, dtype, and device source.
        std (float, optional): Shared standard deviation, used without nonnegative
            validation. Defaults to ``1.0``.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Samples shaped like ``mean``, or ``NotImplemented``
            when ``generator`` is provided.
    """
    if generator is not None:
        return NotImplemented
    return _normal_from_std(mean, std, mean.shape, mean, mean.dtype)


@register_decomposition([aten.normal.Tensor_float_out])
def normal_tensor_float_out(mean, std=1.0, *, generator=None, out):
    """Write tensor-mean and scalar-scale normal samples to an output tensor.

    Args:
        mean (torch.Tensor): Per-element means and random-sample metadata source.
        std (float, optional): Shared scale, used without nonnegative validation. Defaults to
            ``1.0``.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults
            to ``None``.
        out (torch.Tensor): Destination tensor to mutate and return.

    Returns:
        torch.Tensor | NotImplemented: ``out`` after copying samples for a real-valued mean,
            or ``NotImplemented`` when ``generator`` is provided.

    Note:
        Complex ``mean`` can fail before ``out`` is written because of helper broadcasting.
    """
    if generator is not None:
        return NotImplemented
    result = normal_tensor_float(mean, std)
    out.copy_(result)
    return out


@register_decomposition([aten.normal.float_Tensor])
def normal_float_tensor(mean, std, *, generator=None):
    """Generate normal samples from a scalar mean and tensor standard deviations.

    Args:
        mean (float): Shared mean.
        std (torch.Tensor): Per-element standard deviations and output metadata source, used without
            nonnegative validation.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Samples shaped like ``std``, or ``NotImplemented``
            when ``generator`` is provided.
    """
    if generator is not None:
        return NotImplemented
    return _normal_from_std(mean, std, std.shape, std, std.dtype)


@register_decomposition([aten.normal.float_float])
def normal_float_float(
    mean,
    std,
    size,
    *,
    generator=None,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    """Generate normal samples from scalar parameters and an explicit size.

    Args:
        mean (float): Shared mean.
        std (float): Shared standard deviation, used without nonnegative validation.
        size (Sequence[int]): Output shape.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device, or the default device when
            ``None``. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Samples with ``size``, or ``NotImplemented`` when
            ``generator`` is provided.
    """
    if generator is not None:
        return NotImplemented
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    ref = torch.empty((), device=device, dtype=out_dtype)
    return _normal_from_std(mean, std, size, ref, out_dtype)


@register_decomposition([aten.normal.float_float_out])
def normal_float_float_out(mean, std, size, *, generator=None, out):
    """Write scalar-parameter normal samples of an explicit size to an output tensor.

    Args:
        mean (float): Shared mean.
        std (float): Shared standard deviation, used without nonnegative validation.
        size (Sequence[int]): Sample shape.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.
        out (torch.Tensor): Destination and output metadata source.

    Returns:
        torch.Tensor | NotImplemented: ``out`` after copying samples, or ``NotImplemented``
            when ``generator`` is provided.
    """
    if generator is not None:
        return NotImplemented
    z = _standard_normal(out, size, out.dtype)
    out.copy_(mean + std * z)
    return out


@register_decomposition([aten.normal_functional.default])
def normal_functional_decomp(self, mean=0.0, std=1.0, *, generator=None):
    """Generate functionalized in-place normal samples.

    Args:
        self (torch.Tensor): Tensor supplying shape, dtype, and device.
        mean (float, optional): Distribution mean. Defaults to ``0.0``.
        std (float, optional): Distribution scale, used without nonnegative validation.
            Defaults to ``1.0``.
        generator (torch.Generator | None, optional): Unsupported explicit generator. Defaults
            to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Fresh normal samples, or ``NotImplemented`` when an
            explicit generator is provided.

    Note:
        The shared eager Box-Muller fill avoids the bfloat16 ``erfinv`` NaN produced by the
        generic fallback.
    """
    if generator is not None:
        return NotImplemented
    return _normal_from_std(mean, std, self.shape, self, self.dtype)


# ── in-place ``random_`` (fill self with random values) ─────────────────────
# ``random_(self)`` (no args) fills with values uniformly over the dtype's
# representable range; ``random_.to(self, to)`` fills with integers in
# [0, to). Both are in-place and preserve the aliasing on ``self``. The
# coverage suite's correctness comparison against CPU will report ``fail``
# for the same stochastic-divergence reason described above.


def _random_int32_raw(self):
    """Return an int32 tensor shaped like ``self`` with raw random bits."""
    if _has_nki_rng:
        return _generate_raw(self, list(self.shape))
    # trn1 fallback — CPU RNG is fine here since the graph is not compiled
    # on trn1 (dropout takes the same fallback).
    info = torch.iinfo(torch.int32)
    return torch.randint(
        info.min, info.max, list(self.shape), device=self.device, dtype=torch.int32
    )


def _random_functional_full_range(self):
    """Return a fresh tensor shaped like ``self`` filled with random values.

    Semantics mirror ``torch.Tensor.random_(from=0, to=None)``: each element
    is drawn uniformly from the dtype's representable range (or the
    ``[0, 2**mantissa_bits)`` window for float dtypes, per PyTorch).

    Implementation notes:

    * The Neuron backend rejects 64-bit constants outside the int32 range,
      so we never build a modulus larger than ``2**31``. For int32 and
      float dtypes that means using the raw int32 bits directly (int32 is
      already the natural width; floats sample in ``[0, 2**24)`` which
      fits). For int8/int16/uint8/bool we mod down to fit the dtype.
    * Neuron's compile pipeline casts int64 to int32 internally, so int64
      ``random_`` produces values in the int32 range then cast — matches
      the "some random tensor" contract without needing 64-bit constants.
    """
    raw = _random_int32_raw(self)  # int32, uniformly distributed
    if self.dtype == torch.bool:
        return (raw & 1).to(torch.bool)
    if self.dtype in (torch.int32, torch.int64):
        # int32: mask off the sign bit so bare random_() stays non-negative
        # (ATen from=0 default), matching the eager lowering.
        # int64: Neuron casts to int32 internally, so the natural width is int32.
        return (raw & 0x7FFFFFFF).to(self.dtype)
    if self.dtype.is_floating_point:
        # Sample in [0, 2**24) so every integer is exactly representable in
        # every float dtype we care about (float32 mantissa = 23 bits, bf16
        # mantissa = 7 bits — the cast rounds gracefully). No 64-bit
        # arithmetic needed.
        return ((raw & ((1 << 24) - 1)).to(torch.float32)).to(self.dtype)
    # int8 / int16 / uint8: bare random_() defaults from=0, so fold the raw bits
    # into [0, iinfo.max] with a bitmask (iinfo.max is 2**k - 1), staying
    # non-negative to match the eager lowering and ATen semantics.
    iinfo = torch.iinfo(self.dtype)
    return (raw & int(iinfo.max)).to(self.dtype)


@register_decomposition([aten.random_.default])
def random_inplace(self, *, generator=None):
    """Fill a tensor in place with random values for its dtype.

    Args:
        self (torch.Tensor): Tensor to mutate.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: The mutated ``self``, or ``NotImplemented`` when
            ``generator`` is provided.

    Note:
        Integer outputs use ``[0, iinfo.max]`` except ``int64``, which is limited to
        ``[0, int32.max]``; floating outputs convert integers sampled from ``[0, 2**24)``.
    """
    if generator is not None:
        return NotImplemented
    self.copy_(_random_functional_full_range(self))
    return self


@register_decomposition([aten.random_.to])
def random_inplace_to(self, to, *, generator=None):
    """Fill a tensor in place from masked ``int32`` values modulo ``to``.

    Args:
        self (torch.Tensor): Tensor to mutate and whose dtype receives the values.
        to (int): Modulus divisor converted with ``int`` without positivity validation.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: The mutated ``self``, or ``NotImplemented`` when
            ``generator`` is provided.

    Note:
        Positive ``to`` values produce integers in ``[0, to)`` before conversion to
        ``self.dtype``.
    """
    if generator is not None:
        return NotImplemented
    raw = _random_int32_raw(self)
    # Take absolute value via bit mask (drops the sign bit) then mod.
    # This avoids int64 arithmetic on Neuron.
    vals = ((raw & 0x7FFFFFFF) % int(to)).to(self.dtype)
    self.copy_(vals)
    return self


# The functional counterparts of ``random_`` / ``random_.to`` are what AOT
# autograd's functionalization pass rewrites the in-place ops into inside the
# compiled FX graph — same math, no mutation on ``self``, returns a fresh
# tensor. Without these entries the graph reaches torch-mlir with a raw
# ``torch.aten.random`` op and fails to legalize.


@register_decomposition([aten.random.default])
def random_functional(self, *, generator=None):
    """Create a random tensor for the functionalized unbounded ``random_`` operation.

    Args:
        self (torch.Tensor): Tensor supplying output shape, dtype, and device.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: A fresh random tensor, or ``NotImplemented`` when
            ``generator`` is provided.

    Note:
        ``int64`` output is limited to ``[0, 2**31)``; floating output converts integers
        sampled from ``[0, 2**24)``.
    """
    if generator is not None:
        return NotImplemented
    return _random_functional_full_range(self)


@register_decomposition([aten.random.to])
def random_functional_to(self, to, *, generator=None):
    """Create random values from masked ``int32`` values modulo ``to``.

    Args:
        self (torch.Tensor): Tensor supplying output shape, dtype, and device.
        to (int): Modulus divisor converted with ``int`` without positivity validation.
        generator (torch.Generator | None, optional): Explicit generator, which is unsupported.
            Defaults to ``None``.

    Returns:
        torch.Tensor | NotImplemented: Fresh modulo results in ``self.dtype``, or
            ``NotImplemented`` when ``generator`` is provided.

    Note:
        Positive ``to`` values produce integers in ``[0, to)`` before dtype conversion.
    """
    if generator is not None:
        return NotImplemented
    raw = _random_int32_raw(self)
    return ((raw & 0x7FFFFFFF) % int(to)).to(self.dtype)


@register_decomposition([aten.addbmm.default])
def addbmm(self, batch1, batch2, *, beta=1, alpha=1):
    """Compute a scaled batch matrix-product sum plus a scaled input.

    Args:
        self (torch.Tensor): Additive input tensor.
        batch1 (torch.Tensor): First batch of matrices.
        batch2 (torch.Tensor): Second batch of matrices.
        beta (Number, optional): Multiplier for ``self``. Defaults to ``1``.
        alpha (Number, optional): Multiplier for the summed batch products. Defaults to ``1``.

    Returns:
        torch.Tensor: ``beta * self + alpha * bmm(batch1, batch2).sum(0)``.

    Note:
        When ``beta`` is zero, ``self`` is not read and its NaNs do not affect the result.
    """
    bmm_result = torch.bmm(batch1, batch2).sum(dim=0)
    if alpha != 1:
        bmm_result = bmm_result * alpha
    if beta == 0:
        return bmm_result
    if beta != 1:
        self = self * beta
    return self + bmm_result


@register_decomposition([aten.hypot.default])
def hypot(self, other):
    """Compute an elementwise hypotenuse from scaled magnitudes.

    Args:
        self (torch.Tensor): First input tensor.
        other (torch.Tensor): Second input tensor.

    Returns:
        torch.Tensor: Larger magnitude times ``sqrt(1 + (smaller / larger)**2)``.

    Note:
        Two zero operands return zero. Two infinite operands produce NaN because their
        magnitude ratio is undefined.
    """
    a = torch.abs(self)
    b = torch.abs(other)
    max_val = torch.maximum(a, b)
    min_val = torch.minimum(a, b)
    ratio = min_val / max_val
    return torch.where(max_val == 0, max_val, max_val * torch.sqrt(1 + ratio * ratio))


@register_decomposition([aten.batch_norm_stats.default])
def batch_norm_stats_decomposition(input, eps):
    """Compute per-channel batch-normalization mean and inverse standard deviation.

    Args:
        input (torch.Tensor): Input whose non-channel dimensions are reduced.
        eps (float): Value added to the biased variance before reciprocal square root.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Per-channel mean and inverse standard deviation.

    """
    # Reduction axes: all except channel dimension (index 1)
    reduction_axes = tuple(i for i in range(input.ndim) if i != 1)

    # Calculate mean and variance
    mean = torch.mean(input, dim=reduction_axes, keepdim=False)
    var = torch.var(input, dim=reduction_axes, unbiased=False, keepdim=False)

    # Calculate inverse standard deviation
    invstd = torch.rsqrt(var + eps)

    return mean, invstd


@register_decomposition([aten.batch_norm_elemt.default])
def batch_norm_elemt_decomposition(input, weight, bias, mean, invstd, eps):
    """Normalize batch elements with optional per-channel affine parameters.

    Args:
        input (torch.Tensor): Batch input.
        weight (torch.Tensor | None): Per-channel scale, or no scaling when ``None``.
        bias (torch.Tensor | None): Per-channel offset, or no offset when ``None``.
        mean (torch.Tensor): Per-channel mean.
        invstd (torch.Tensor): Per-channel inverse standard deviation.
        eps (float): Schema argument not used by this decomposition.

    Returns:
        torch.Tensor: Normalized input after optional affine scaling and offset.
    """
    shape = [1] * input.ndim
    shape[1] = -1
    mean_reshaped = mean.view(shape)
    invstd_reshaped = invstd.view(shape)
    weight_reshaped = weight.view(shape) if weight is not None else 1.0
    bias_reshaped = bias.view(shape) if bias is not None else 0.0
    normalized = (input - mean_reshaped) * invstd_reshaped
    return normalized * weight_reshaped + bias_reshaped


@register_decomposition([aten.batch_norm_backward_elemt.default])
def batch_norm_backward_elemt_decomposition(
    grad_output, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count
):
    """Compute the batch-normalization gradient with respect to the input.

    Args:
        grad_output (torch.Tensor): Gradient with respect to normalized output.
        input (torch.Tensor): Original batch input.
        mean (torch.Tensor): Per-channel mean.
        invstd (torch.Tensor): Per-channel inverse standard deviation.
        weight (torch.Tensor | None): Per-channel scale, or no scaling when ``None``.
        sum_dy (torch.Tensor): Per-channel sum of output gradients.
        sum_dy_xmu (torch.Tensor): Per-channel sum of gradients times centered inputs.
        count (torch.Tensor | Number): Count tensor summed to obtain the normalization count,
            or a scalar normalization count.

    Returns:
        torch.Tensor: Gradient with respect to ``input``.
    """
    shape = [1] * input.ndim
    shape[1] = -1
    mean_reshaped = mean.reshape(shape)
    invstd_reshaped = invstd.reshape(shape)
    weight_reshaped = weight.reshape(shape) if weight is not None else 1.0
    sum_dy_reshaped = sum_dy.reshape(shape)
    sum_dy_xmu_reshaped = sum_dy_xmu.reshape(shape)
    total_count = count.sum() if torch.is_tensor(count) else count
    xmu = input - mean_reshaped
    k = sum_dy_xmu_reshaped * invstd_reshaped * invstd_reshaped / total_count
    grad_input = (
        (grad_output - sum_dy_reshaped / total_count - xmu * k) * invstd_reshaped * weight_reshaped
    )
    return grad_input


@register_decomposition([aten.batch_norm_backward_reduce.default])
def batch_norm_backward_reduce_decomposition(
    grad_output, input, mean, invstd, weight, input_g, weight_g, bias_g
):
    """Reduce batch-normalization backward intermediates and affine gradients.

    Args:
        grad_output (torch.Tensor): Gradient with respect to normalized output.
        input (torch.Tensor): Original batch input.
        mean (torch.Tensor): Per-channel mean.
        invstd (torch.Tensor): Per-channel inverse standard deviation.
        weight (torch.Tensor | None): Schema argument not used by this decomposition.
        input_g (bool): Requested input-gradient flag, currently ignored.
        weight_g (bool): Requested weight-gradient flag, currently ignored.
        bias_g (bool): Requested bias-gradient flag, currently ignored.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Reduced gradient
            sums, centered-gradient sums, weight gradients, and bias gradients.
    """
    # input_g, weight_g, bias_g are unused here because we unconditionally
    # return the grads - may be worth optimizing in the future

    reduction_axes = tuple(i for i in range(input.ndim) if i != 1)
    shape = [1] * input.ndim
    shape[1] = -1
    mean_reshaped = mean.view(shape)
    invstd_reshaped = invstd.view(shape)
    xmu = input - mean_reshaped
    xhat = xmu * invstd_reshaped
    sum_dy = torch.sum(grad_output, dim=reduction_axes, keepdim=False)
    sum_dy_xmu = torch.sum(grad_output * xmu, dim=reduction_axes, keepdim=False)
    grad_weight = torch.sum(grad_output * xhat, dim=reduction_axes, keepdim=False)
    grad_bias = sum_dy.clone()
    return sum_dy, sum_dy_xmu, grad_weight, grad_bias


@register_decomposition([aten.batch_norm_gather_stats_with_counts.default])
def batch_norm_gather_stats_with_counts_decomposition(
    input, mean, invstd, running_mean, running_var, momentum, eps, counts
):
    """Pool per-worker batch-normalization statistics using element counts.

    Args:
        input (torch.Tensor): Schema input not used by the pooling calculation.
        mean (torch.Tensor): Per-worker channel means.
        invstd (torch.Tensor): Per-worker channel inverse standard deviations.
        running_mean (torch.Tensor | None): Optional running mean updated in place.
        running_var (torch.Tensor | None): Optional running variance updated in place.
        momentum (float): Running-statistics update factor.
        eps (float): Epsilon used to recover and normalize variances.
        counts (torch.Tensor): Scalar, per-worker, or per-worker-per-channel counts.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Pooled mean and inverse standard deviation.

    Note:
        The CUDA-reference pooled-variance formula guards zero total counts. Running stats
        use momentum and an unbiased correction above one; functionalization lifts their
        in-place updates to functional copies in the compiled graph.
    """
    dtype = mean.dtype
    counts_f = counts.to(dtype)

    # Broadcast counts to per-channel shape (num_workers, 1). When callers
    # pass a per-channel-per-worker counts tensor we accept it as-is.
    if counts_f.ndim == 0:
        counts_bc = counts_f.reshape(1, 1).expand_as(mean)
    elif counts_f.ndim == 1:
        counts_bc = counts_f.unsqueeze(-1)
    else:
        counts_bc = counts_f

    n_total = counts_bc.sum(dim=0)  # (num_channels,) or scalar
    # Guard against divide-by-zero when every worker had an empty batch.
    n_safe = torch.where(n_total > 0, n_total, torch.ones_like(n_total))

    mean_g = (counts_bc * mean).sum(dim=0) / n_safe
    var_per_worker = invstd.to(dtype).reciprocal().square() - eps
    diff = mean - mean_g.unsqueeze(0)
    var_g = (counts_bc * (var_per_worker + diff * diff)).sum(dim=0) / n_safe
    invstd_g = torch.rsqrt(var_g + eps)

    if running_mean is not None:
        new_running_mean = (1.0 - momentum) * running_mean + momentum * mean_g.to(
            running_mean.dtype
        )
        running_mean.copy_(new_running_mean)
    if running_var is not None:
        denom = torch.where(n_total > 1, n_total - 1, torch.ones_like(n_total))
        unbiased_var = var_g * n_total / denom
        new_running_var = (1.0 - momentum) * running_var + momentum * unbiased_var.to(
            running_var.dtype
        )
        running_var.copy_(new_running_var)

    return mean_g, invstd_g


@register_decomposition([aten._batch_norm_with_update.default])
def _batch_norm_with_update_decomposition(
    input, weight, bias, running_mean, running_var, momentum, eps
):
    """Decompose ``_batch_norm_with_update`` in training mode.

    Rationale: PyTorch's built-in decomposition for this op calls
    ``_get_batch_norm_reserve_tensor`` -> ``_select_batch_norm_backend``,
    which does not accept ``None`` for ``weight``/``bias`` and raises
    ``TypeError`` under fake-tensor tracing. Neuron never dispatches to
    cudnn, so the reserve tensor is always empty (uint8) and we can bypass
    that helper entirely.

    We compute the batch stats, apply the momentum update to running
    ``mean``/``var`` in-place, then normalize the input. Delegating to
    ``native_batch_norm`` would double-mutate the running-stat buffers
    (both the wrapper and the callee mark them as ``Tensor(a!)``), which
    trips ``assert_functional_graph`` in AOT autograd; doing the math
    explicitly leaves exactly one mutation on each buffer.

    Returns ``(output, save_mean, save_invstd, reserve)``. Running stats
    are updated in-place; functionalization lifts the mutation on the
    compile path.
    """
    # Reduction axes: all except channel dim (index 1).
    reduction_axes = tuple(i for i in range(input.ndim) if i != 1)
    input_f = input.to(torch.float32) if input.dtype != torch.float32 else input
    batch_mean = torch.mean(input_f, dim=reduction_axes)
    batch_var_biased = torch.var(input_f, dim=reduction_axes, unbiased=False)
    save_invstd = torch.rsqrt(batch_var_biased + eps)

    # Running-stats update (in-place). Unbiased-variance correction to match
    # native_batch_norm's behaviour.
    n = input.numel() // input.size(1)
    batch_var_unbiased = batch_var_biased * n / (n - 1) if n > 1 else batch_var_biased
    running_mean.copy_(
        (1.0 - momentum) * running_mean + momentum * batch_mean.to(running_mean.dtype)
    )
    running_var.copy_(
        (1.0 - momentum) * running_var + momentum * batch_var_unbiased.to(running_var.dtype)
    )

    # Broadcasting shape for per-channel affine params: (1, C, 1, 1, ...).
    view_shape = [1] * input.ndim
    view_shape[1] = -1
    normalized = (input_f - batch_mean.view(view_shape)) * save_invstd.view(view_shape)
    if weight is not None:
        normalized = normalized * weight.to(torch.float32).view(view_shape)
    if bias is not None:
        normalized = normalized + bias.to(torch.float32).view(view_shape)
    output = normalized.to(input.dtype)

    save_mean = batch_mean.to(input.dtype if input.is_floating_point() else torch.float32)
    save_invstd_out = save_invstd.to(input.dtype if input.is_floating_point() else torch.float32)
    reserve = torch.empty(0, dtype=torch.uint8, device=input.device)
    return output, save_mean, save_invstd_out, reserve


@register_decomposition([aten._batch_norm_with_update_functional.default])
def _batch_norm_with_update_functional_decomposition(
    input, weight, bias, running_mean, running_var, momentum, eps
):
    """Functionalized variant of ``_batch_norm_with_update``.

    Returns ``(output, save_mean, save_invstd, reserve,
    running_mean_out, running_var_out)`` — the running-stats updates are
    surfaced as SSA outputs rather than in-place mutations. Math mirrors
    ``_batch_norm_with_update_decomposition``.
    """
    reduction_axes = tuple(i for i in range(input.ndim) if i != 1)
    input_f = input.to(torch.float32) if input.dtype != torch.float32 else input
    batch_mean = torch.mean(input_f, dim=reduction_axes)
    batch_var_biased = torch.var(input_f, dim=reduction_axes, unbiased=False)
    save_invstd = torch.rsqrt(batch_var_biased + eps)

    n = input.numel() // input.size(1)
    batch_var_unbiased = batch_var_biased * n / (n - 1) if n > 1 else batch_var_biased
    new_running_mean = (1.0 - momentum) * running_mean + momentum * batch_mean.to(
        running_mean.dtype
    )
    new_running_var = (1.0 - momentum) * running_var + momentum * batch_var_unbiased.to(
        running_var.dtype
    )

    view_shape = [1] * input.ndim
    view_shape[1] = -1
    normalized = (input_f - batch_mean.view(view_shape)) * save_invstd.view(view_shape)
    if weight is not None:
        normalized = normalized * weight.to(torch.float32).view(view_shape)
    if bias is not None:
        normalized = normalized + bias.to(torch.float32).view(view_shape)
    output = normalized.to(input.dtype)

    save_mean = batch_mean.to(input.dtype if input.is_floating_point() else torch.float32)
    save_invstd_out = save_invstd.to(input.dtype if input.is_floating_point() else torch.float32)
    reserve = torch.empty(0, dtype=torch.uint8, device=input.device)
    return (
        output,
        save_mean,
        save_invstd_out,
        reserve,
        new_running_mean,
        new_running_var,
    )


def _replace_builtin_decomposition(op, fn):
    """Replace PyTorch's built-in decomposition for ``op`` with ``fn``.

    Dynamo/AOT autograd runs fake-tensor tracing BEFORE our per-backend
    ``neuron_decompositions`` table is applied, and ``FakeTensorMode.dispatch``
    consults two globals that PyTorch's ``@register_decomposition`` decorator
    populates in tandem:

    1. ``torch._decomp.decomposition_table`` (the global dict), checked before
       falling through to a Meta kernel.
    2. ``op.py_kernels[Meta]``, hit by the ``func(*args, **kwargs)`` call at
       the end of the dispatch when (1) doesn't short-circuit.

    Both entries have to be replaced or fake-tensor tracing still routes
    through PyTorch's version. ``py_impl(Meta)`` refuses to overwrite an
    existing registration, so we poke ``py_kernels`` directly and invalidate
    the dispatch cache; this is only safe because we're replacing an entry
    PyTorch itself owns.

    Currently used for a small set of ``_batch_norm_*`` "with-update" ops
    whose built-in decomps call
    ``_get_batch_norm_reserve_tensor`` → ``_select_batch_norm_backend(input,
    weight, bias, ...)``. The C++ binding for ``_select_batch_norm_backend``
    rejects ``None`` weight/bias with a ``TypeError``, which is a common case
    for ``affine=False`` BatchNorm layers. Neuron never dispatches to cuDNN so
    the reserve tensor is always empty and the backend-selection call is
    unnecessary work for us anyway.

    Broader architectural context on the ``_batch_norm_with_update`` dispatch
    stack (dead-code path in ``Normalization.cpp``, schema-vs-``None``
    mismatch, optional in-place tensor problem) is discussed in
    https://dev-discuss.pytorch.org/t/rfc-adding-a-batch-norm-backend-revisiting-dispatch-stack-issues/3327
    -- if that migration lands upstream, these replacements can be dropped.
    """
    from torch._C import DispatchKey

    decomp.decomposition_table[op] = fn
    op.py_kernels[DispatchKey.Meta] = fn
    op._dispatch_cache.clear()


_replace_builtin_decomposition(
    aten._batch_norm_with_update.default, _batch_norm_with_update_decomposition
)
_replace_builtin_decomposition(
    aten._batch_norm_with_update_functional.default,
    _batch_norm_with_update_functional_decomposition,
)


def _trilu_checks(name: str, row: int, col: int, dtype: torch.dtype):
    torch._check(row >= 0, lambda: f"row must be non-negative, got {row}")
    torch._check(col >= 0, lambda: f"col must be non-negative, got {col}")
    torch._check(
        dtype in (torch.int32, torch.int64),
        lambda: f"\"{name}\" not implemented for '{dtype}'",
    )


@register_decomposition([aten.tril_indices.default])
def tril_indices_decomposition(
    row: int,
    col: int,
    offset: int = 0,
    *,
    dtype: torch.dtype = torch.long,
    device=None,
    **kwargs,
) -> torch.Tensor:
    """Generate lower-triangular matrix indices with integer-exact fences.

    Args:
        row (int): Number of matrix rows.
        col (int): Number of matrix columns.
        offset (int, optional): Diagonal offset. Defaults to ``0``.
        dtype (torch.dtype, optional): Output integer dtype. Defaults to ``torch.long``.
        device (torch.device | None, optional): Output device. Defaults to ``None``.
        **kwargs (Any): Unused schema-compatible keyword arguments.

    Returns:
        torch.Tensor: Index pairs with shape ``(2, N)``.

    Raises:
        RuntimeError: If a dimension is negative or ``dtype`` is not int32 or int64.
        NotImplementedError: If the kernel's int32 index arithmetic would overflow.

    Note:
        Exact integer fences correct float32 square-root rounding at triangular boundaries.
    """
    dtype = torch.long if dtype is None else dtype
    _trilu_checks("tril_indices", row, col, dtype)
    if trilu_numel(row, col, offset, False) == 0:
        return torch.empty((2, 0), dtype=dtype, device=device)
    if not trilu_nki_eligible(row, col, offset, False):
        trilu_raise_oversize("tril_indices", row, col, offset)
    return trilu_nki_indices(False, row, col, offset, dtype, device)


@register_decomposition([aten.triu_indices.default])
def triu_indices_decomposition(
    row: int,
    col: int,
    offset: int = 0,
    *,
    dtype: torch.dtype = torch.long,
    device=None,
    **kwargs,
) -> torch.Tensor:
    """Generate upper-triangular matrix indices with integer-exact fences.

    Args:
        row (int): Number of matrix rows.
        col (int): Number of matrix columns.
        offset (int, optional): Diagonal offset. Defaults to ``0``.
        dtype (torch.dtype, optional): Output integer dtype. Defaults to ``torch.long``.
        device (torch.device | None, optional): Output device. Defaults to ``None``.
        **kwargs (Any): Unused schema-compatible keyword arguments.

    Returns:
        torch.Tensor: Index pairs with shape ``(2, N)``.

    Raises:
        RuntimeError: If a dimension is negative or ``dtype`` is not int32 or int64.
        NotImplementedError: If the kernel's int32 index arithmetic would overflow.

    Note:
        Exact integer fences correct float32 square-root rounding at triangular boundaries.
    """
    dtype = torch.long if dtype is None else dtype
    _trilu_checks("triu_indices", row, col, dtype)
    if trilu_numel(row, col, offset, True) == 0:
        return torch.empty((2, 0), dtype=dtype, device=device)
    if not trilu_nki_eligible(row, col, offset, True):
        trilu_raise_oversize("triu_indices", row, col, offset)
    return trilu_nki_indices(True, row, col, offset, dtype, device)


@register_decomposition([aten.frexp.Tensor])
def frexp_decomposition(self):
    """Split floating-point values into binary mantissas and exponents.

    Args:
        self (torch.Tensor): Floating-point input values.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Mantissas computed by dividing finite nonzero
            inputs by ``2**(floor(log2(abs(self))) + 1)`` and the corresponding ``int32``
            exponents.

    Note:
        Zeros, infinities, and NaNs retain their input mantissa and receive exponent zero.
    """
    is_finite_nonzero = torch.isfinite(self) & (self != 0)
    abs_self = torch.abs(self)
    # Substitute 1.0 in the "special" lanes so log2 doesn't produce -inf/inf/NaN
    # that could poison the finite lane through subsequent arithmetic even
    # though we mask it out at the end.
    safe_abs = torch.where(is_finite_nonzero, abs_self, torch.ones_like(abs_self))
    log2_abs = torch.log2(safe_abs)
    exponent_f = torch.floor(log2_abs) + 1.0
    # 2**exponent for the finite lane; 1.0 otherwise (so the division below
    # is a no-op and mantissa = self for specials).
    scale = torch.where(
        is_finite_nonzero,
        torch.exp2(exponent_f),
        torch.ones_like(exponent_f),
    )
    mantissa = self / scale
    # Specials: mantissa = self, exponent = 0.
    mantissa = torch.where(is_finite_nonzero, mantissa, self)
    exponent = torch.where(
        is_finite_nonzero,
        exponent_f.to(torch.int32),
        torch.zeros_like(exponent_f, dtype=torch.int32),
    )
    return mantissa, exponent


@register_decomposition([aten.addcmul.default])
def addcmul_decomposition(input, tensor1, tensor2, value=1):
    """Compute an elementwise scaled product added to an input.

    Args:
        input (torch.Tensor): Additive input.
        tensor1 (torch.Tensor): First multiplicative input.
        tensor2 (torch.Tensor): Second multiplicative input.
        value (Number, optional): Product multiplier. Defaults to ``1``.

    Returns:
        torch.Tensor: ``input + value * tensor1 * tensor2``.
    """
    return input + value * tensor1 * tensor2


@register_decomposition([aten.addcdiv.default])
def addcdiv_decomposition(input, tensor1, tensor2, value=1):
    """Compute an elementwise scaled quotient added to an input.

    Args:
        input (torch.Tensor): Additive input.
        tensor1 (torch.Tensor): Quotient numerator.
        tensor2 (torch.Tensor): Quotient denominator.
        value (Number, optional): Quotient multiplier. Defaults to ``1``.

    Returns:
        torch.Tensor: ``input + value * tensor1 / tensor2``.
    """
    return input + value * tensor1 / tensor2


@register_decomposition([aten.erfinv.default])
def erfinv_decomposition(y):
    """Approximate the inverse error function elementwise.

    Args:
        y (torch.Tensor): Input values, promoted to float32 when non-floating.

    Returns:
        torch.Tensor: Approximate values ``x`` satisfying ``erf(x) = y``; values outside
            ``[-1, 1]`` become NaN and endpoints become signed infinity.

    Note:
        The implementation uses a rational polynomial in ``y**2`` for ``abs(y) <= 0.7``
        and a rational expression in ``sqrt(-log((1 - abs(y)) / 2))`` above that range.
    """
    if not y.is_floating_point():
        y = y.to(torch.float32)

    a = [0.886226899, -1.645349621, 0.914624893, -0.140543331]
    b = [-2.118377725, 1.442710462, -0.329097515, 0.012229801]
    c = [-1.970840454, -1.624906493, 3.429567803, 1.641345311]
    d = [3.543889200, 1.637067800]

    y_abs = torch.abs(y)
    result = torch.where(
        torch.isnan(y) | (y_abs > 1.0), y * float("nan"), torch.sign(y) * float("inf")
    )

    mask_valid = y_abs < 1.0
    z_low = y * y
    num_low = ((a[3] * z_low + a[2]) * z_low + a[1]) * z_low + a[0]
    dem_low = (((b[3] * z_low + b[2]) * z_low + b[1]) * z_low + b[0]) * z_low + 1.0
    x_low = y * num_low / dem_low

    z_high = torch.sqrt(-torch.log((1.0 - y_abs) / 2.0))
    num_high = ((c[3] * z_high + c[2]) * z_high + c[1]) * z_high + c[0]
    dem_high = (d[1] * z_high + d[0]) * z_high + 1.0
    x_high = torch.sign(y) * num_high / dem_high

    result = torch.where(mask_valid & (y_abs <= 0.7), x_low, result)
    result = torch.where(mask_valid & (y_abs > 0.7), x_high, result)

    return result


@register_decomposition([aten.argmin.default])
def argmin_decomposition(self, dim=None, keepdim=False):
    """Find indices of minimum values through the ``min`` reduction.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int | None, optional): Reduction dimension, or all elements when ``None``. Defaults to
            ``None``.
        keepdim (bool, optional): Whether to retain a specified reduction dimension. Defaults to
            ``False``.

    Returns:
        torch.Tensor: Indices of minimum values.

    Note:
        When ``dim`` is ``None``, the implementation flattens the input and ignores
        ``keepdim``.
    """
    if dim is None:
        return self.reshape(-1).min(dim=0).indices
    return self.min(dim=dim, keepdim=keepdim).indices


@register_decomposition([aten.kthvalue.default])
def kthvalue_decomposition(self, k, dim=-1, keepdim=False):
    """Select the k-th smallest values and their indices through ascending ``topk``.

    Args:
        self (torch.Tensor): Input tensor.
        k (int): One-based order statistic.
        dim (int, optional): Selection dimension. Defaults to ``-1``.
        keepdim (bool, optional): Whether to retain the selected dimension. Defaults to
            ``False``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: K-th values and their source indices.

    Note:
        Ascending ``topk`` avoids an unlegalized constant. A scalar input returns a clone and
        scalar index zero without validating ``k`` or ``dim``.
    """
    # 0-d input: only k==1 is valid; the result is the scalar itself at index 0.
    if self.dim() == 0:
        return self.clone(), torch.zeros((), dtype=torch.long, device=self.device)
    if dim < 0:
        dim += self.dim()
    vals, idxs = torch.topk(self, k, dim=dim, largest=False, sorted=True)
    values = vals.select(dim, k - 1)
    indices = idxs.select(dim, k - 1)
    if keepdim:
        values = values.unsqueeze(dim)
        indices = indices.unsqueeze(dim)
    return values, indices


def _diagonal_flat_indices(rows, cols, offset, num_cols, device):
    """Flat (row-major) indices of the ``offset`` diagonal of a rows x cols block."""
    if offset >= 0:
        n = max(min(rows, num_cols - offset), 0)
        r = torch.arange(n, device=device)
        c = r + offset
    else:
        n = max(min(rows + offset, num_cols), 0)
        c = torch.arange(n, device=device)
        r = c - offset
    return r * num_cols + c, n


@register_decomposition([aten.diagonal_copy.default])
def diagonal_copy_decomposition(self, offset=0, dim1=0, dim2=1):
    """Extract a tensor diagonal through permutation, flattening, and index selection.

    Args:
        self (torch.Tensor): Input tensor.
        offset (int, optional): Diagonal offset. Defaults to ``0``.
        dim1 (int, optional): First diagonal dimension. Defaults to ``0``.
        dim2 (int, optional): Second diagonal dimension. Defaults to ``1``.

    Returns:
        torch.Tensor: Selected diagonal with nondiagonal dimensions preserved.

    Note:
        Flattened index selection avoids the unlegalized integer constants in the direct
        lowering. Composite matrix extraction reaches this op; vector construction uses
        ``diag_embed`` instead.
    """
    nd = self.dim()
    dim1 %= nd
    dim2 %= nd
    perm = [d for d in range(nd) if d not in (dim1, dim2)] + [dim1, dim2]
    x = self.permute(perm)
    rows, cols = x.shape[-2], x.shape[-1]
    flat_idx, n = _diagonal_flat_indices(rows, cols, offset, cols, self.device)
    x2 = x.reshape(-1, rows * cols)
    out = x2.index_select(1, flat_idx)
    return out.reshape(*x.shape[:-2], n)


def _prefix_sum(x, dim):
    """Cumulative sum along ``dim`` via an upper-triangular matmul.

    The Neuron pipeline explicitly marks ``aten.cumsum`` illegal, so we express
    the prefix sum as ``x @ triu(ones(n, n))`` (matmul always lowers). For the
    moved-to-last axis of length n, ``out[..., i] = sum_{j<=i} x[..., j]``.
    """
    xm = x.movedim(dim, -1)
    n = xm.shape[-1]
    tri = torch.ones(n, n, dtype=xm.dtype, device=xm.device).triu()
    return torch.matmul(xm, tri).movedim(-1, dim)


# ``aten::_logcumsumexp`` (the private op ``logcumsumexp`` calls into) ships no
# meta/fake kernel, so Dynamo can't propagate fake tensors through it and graph-
# breaks ("Could not deduce type from value info") *before* AOTAutograd ever
# applies the decomposition below. Give it (and its .out overload) a fake impl —
# logcumsumexp is shape/dtype-preserving — so tracing reaches the decomposition.
@_register_fake("aten::_logcumsumexp")
def _logcumsumexp_fake(self, dim):
    return torch.empty_like(self)


@_register_fake("aten::_logcumsumexp.out")
def _logcumsumexp_out_fake(self, dim, *, out):
    return out


@register_decomposition([aten.logcumsumexp.default, aten._logcumsumexp.default])
def logcumsumexp_decomposition(self, dim):
    """Compute cumulative log-sum-exp values without using ``cumsum``.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int): Dimension along which prefixes are accumulated.

    Returns:
        torch.Tensor: Logarithms of cumulative exponential sums.

    Note:
        Scalar input is cloned without validating ``dim``. For nonscalars, a stabilized
        upper-triangular matmul avoids banned ``cumsum`` and guards all-``-inf`` slices.
    """
    # logcumsumexp over a 0-d tensor is identity (single element); _prefix_sum
    # would index a nonexistent last axis (IndexError).
    if self.dim() == 0:
        return self.clone()
    m = torch.amax(self, dim=dim, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    e = torch.exp(self - m)
    return torch.log(_prefix_sum(e, dim)) + m


# ── foreach decompositions ───────────────────────────────────────────────────
# Decompose foreach ops into per-tensor NKI kernel calls with elementwise op
# fallback for small/empty/mismatched tensors.

_FOREACH_OPS = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}
_FOREACH_HAS_ALPHA = {"add", "sub"}
_FOREACH_TENSOR_KERNELS = {}
_FOREACH_SCALAR_KERNELS = {}
if _has_nki_foreach:
    _FOREACH_TENSOR_KERNELS = {
        "add": _add_tensor_kernel,
        "sub": _sub_tensor_kernel,
        "mul": _mul_tensor_kernel,
        "div": _div_tensor_kernel,
    }
    _FOREACH_SCALAR_KERNELS = {
        "add": _add_scalar_kernel,
        "sub": _sub_scalar_kernel,
        "mul": _mul_scalar_kernel,
        "div": _div_scalar_kernel,
    }


def _make_foreach_list_decomp(op):
    has_alpha = op in _FOREACH_HAS_ALPHA
    torch_op = _FOREACH_OPS[op]
    nki_kernel = _FOREACH_TENSOR_KERNELS.get(op)

    def decomp(self, other, alpha=1):
        """Apply a foreach binary operation to paired tensor lists.

        Args:
            self (Sequence[torch.Tensor]): Left operand tensors.
            other (Sequence[torch.Tensor]): Right operand tensors.
            alpha (Number, optional): Multiplier used by add and subtract. Defaults to ``1``.

        Returns:
            list[torch.Tensor]: Per-pair results.

        Note:
            Pairing stops at the shorter input. Empty left operands alias the input; eligible
            shapes use NKI, and kernel failures fall back to torch.
        """
        grid = (int(get_logical_neuron_cores()),)
        result = []
        for a, b in zip(self, other, strict=False):
            if a.numel() == 0:
                result.append(a)
                continue
            if _has_nki_foreach and a.numel() > 1 and a.shape == b.shape:
                try:
                    out_dtype = torch.promote_types(a.dtype, b.dtype)
                    if has_alpha:
                        alpha_t = torch.full(
                            (_FOREACH_P_SIZE, 1), alpha, dtype=out_dtype, device=a.device
                        )
                        result.append(
                            nki_kernel[grid](a.to(out_dtype), b.to(out_dtype), alpha_t, a.numel())
                        )
                    else:
                        result.append(nki_kernel[grid](a.to(out_dtype), b.to(out_dtype), a.numel()))
                    continue
                except Exception:
                    logger.debug(
                        "NKI foreach list kernel failed; falling back to torch op", exc_info=True
                    )
            result.append(torch_op(a, b, alpha=alpha) if has_alpha else torch_op(a, b))
        return result

    return decomp


def _make_foreach_scalar_decomp(op):
    torch_op = _FOREACH_OPS[op]
    nki_kernel = _FOREACH_SCALAR_KERNELS.get(op)

    def decomp(self, scalar):
        """Apply a foreach binary operation between tensors and a scalar.

        Args:
            self (Sequence[torch.Tensor]): Input tensors.
            scalar (Number): Shared right operand.

        Returns:
            list[torch.Tensor]: Per-tensor results using promoted compute dtypes.

        Note:
            Nontrivial tensors use an NKI kernel when available; integer division promotes
            to float32, and kernel failures fall back to the torch operation.
        """
        grid = (int(get_logical_neuron_cores()),)
        result = []
        for t in self:
            compute_dtype = torch.result_type(t, scalar)
            if op == "div" and not compute_dtype.is_floating_point:
                compute_dtype = torch.float32
            if t.numel() == 0:
                result.append(torch.empty_like(t, dtype=compute_dtype))
                continue
            if _has_nki_foreach and t.numel() > 1:
                try:
                    scalar_t = torch.full(
                        (_FOREACH_P_SIZE, 1), scalar, dtype=compute_dtype, device=t.device
                    )
                    result.append(nki_kernel[grid](t.to(compute_dtype), scalar_t, t.numel()))
                    continue
                except Exception:
                    logger.debug(
                        "NKI foreach scalar kernel failed; falling back to torch op", exc_info=True
                    )
            result.append(torch_op(t.to(compute_dtype), scalar))
        return result

    return decomp


def _make_foreach_tensor_decomp(op):
    has_alpha = op in _FOREACH_HAS_ALPHA
    torch_op = _FOREACH_OPS[op]
    nki_kernel = _FOREACH_SCALAR_KERNELS.get(op)

    def decomp(self, other, alpha=1):
        """Apply a foreach binary operation between tensors and a scalar tensor.

        Args:
            self (Sequence[torch.Tensor]): Input tensors.
            other (torch.Tensor): Shared scalar tensor operand.
            alpha (Number, optional): Multiplier used by add operations. Defaults to ``1``.

        Returns:
            list[torch.Tensor]: Per-tensor results.

        Note:
            Empty inputs are returned directly and alias their corresponding input. Nontrivial
            tensors use an NKI scalar kernel when available and otherwise fall back to torch.
        """
        grid = (int(get_logical_neuron_cores()),)
        effective = other * alpha if has_alpha else other
        result = []
        for t in self:
            if t.numel() == 0:
                result.append(t)
                continue
            if _has_nki_foreach and t.numel() > 1:
                try:
                    compute_dtype = torch.promote_types(t.dtype, effective.dtype)
                    scalar_t = (
                        effective.to(compute_dtype)
                        .reshape(1, 1)
                        .expand(_FOREACH_P_SIZE, 1)
                        .contiguous()
                    )
                    result.append(nki_kernel[grid](t.to(compute_dtype), scalar_t, t.numel()))
                    continue
                except Exception:
                    logger.debug(
                        "NKI foreach tensor kernel failed; falling back to torch op",
                        exc_info=True,
                    )
            result.append(torch_op(t, other, alpha=alpha) if has_alpha else torch_op(t, other))
        return result

    return decomp


def _make_foreach_list_inplace_decomp(op):
    has_alpha = op in _FOREACH_HAS_ALPHA
    torch_op = _FOREACH_OPS[op]

    if has_alpha:

        def decomp(self, other, alpha=1):
            """Apply pairwise foreach operations in place with an optional multiplier.

            Args:
                self (Sequence[torch.Tensor]): Tensors to mutate.
                other (Sequence[torch.Tensor]): Per-position right operands.
                alpha (Number, optional): Multiplier for each right operand. Defaults to ``1``.
            """
            for s, o in zip(self, other, strict=False):
                torch_op(s, o, alpha=alpha, out=s)
    else:

        def decomp(self, other):
            """Apply pairwise foreach operations in place.

            Args:
                self (Sequence[torch.Tensor]): Tensors to mutate.
                other (Sequence[torch.Tensor]): Per-position right operands.
            """
            for s, o in zip(self, other, strict=False):
                torch_op(s, o, out=s)

    return decomp


def _make_foreach_scalar_inplace_decomp(op):
    torch_op = _FOREACH_OPS[op]

    def decomp(self, scalar):
        """Apply a foreach scalar operation in place.

        Args:
            self (Sequence[torch.Tensor]): Tensors to mutate.
            scalar (Number): Shared right operand.
        """
        for s in self:
            torch_op(s, scalar, out=s)

    return decomp


for _op in ("add", "sub", "mul", "div"):
    register_decomposition([getattr(aten, f"_foreach_{_op}").List])(_make_foreach_list_decomp(_op))
    register_decomposition([getattr(aten, f"_foreach_{_op}").Scalar])(
        _make_foreach_scalar_decomp(_op)
    )
    register_decomposition([getattr(aten, f"_foreach_{_op}_").List])(
        _make_foreach_list_inplace_decomp(_op)
    )
    register_decomposition([getattr(aten, f"_foreach_{_op}_").Scalar])(
        _make_foreach_scalar_inplace_decomp(_op)
    )

for _op in ("add", "mul", "div"):
    register_decomposition([getattr(aten, f"_foreach_{_op}").Tensor])(
        _make_foreach_tensor_decomp(_op)
    )


@register_decomposition([aten._foreach_sqrt.default])
def _foreach_sqrt_decomp(self):
    grid = (int(get_logical_neuron_cores()),)
    result = []
    for t in self:
        if t.numel() == 0:
            result.append(t)
            continue
        if _has_nki_foreach and t.numel() > 1:
            try:
                result.append(_sqrt_kernel[grid](t, t.numel()))
                continue
            except Exception:
                logger.debug(
                    "NKI foreach sqrt kernel failed; falling back to torch.sqrt",
                    exc_info=True,
                )
        result.append(torch.sqrt(t))
    return result


@register_decomposition([aten._foreach_sqrt_.default])
def _foreach_sqrt_inplace_decomp(self):
    for s in self:
        torch.sqrt(s, out=s)


# addcmul/addcdiv variants (Scalar, ScalarList, Tensor + inplace)
_FOREACH_ADDCOP = {"addcmul": (torch.addcmul, "mul"), "addcdiv": (torch.addcdiv, "div")}

for _cop_name, (_cop_fn, _cop_binop) in _FOREACH_ADDCOP.items():

    def _make_addcop_scalar(cop_fn):
        def decomp(self, tensor1, tensor2, value=1):
            """Apply scalar-valued foreach addcmul or addcdiv operations.

            Args:
                self (Sequence[torch.Tensor]): Additive input tensors.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                value (Number, optional): Shared multiplier. Defaults to ``1``.

            Returns:
                list[torch.Tensor]: Per-position addcmul or addcdiv results.
            """
            return [
                cop_fn(s, t1, t2, value=value)
                for s, t1, t2 in zip(self, tensor1, tensor2, strict=False)
            ]

        return decomp

    def _make_addcop_scalar_inplace(cop_name):
        inplace_fn = getattr(torch.Tensor, f"{cop_name}_")

        def decomp(self, tensor1, tensor2, value=1):
            """Apply scalar-valued foreach addcmul or addcdiv operations in place.

            Args:
                self (Sequence[torch.Tensor]): Additive tensors to mutate.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                value (Number, optional): Shared multiplier. Defaults to ``1``.
            """
            for s, t1, t2 in zip(self, tensor1, tensor2, strict=False):
                inplace_fn(s, t1, t2, value=value)

        return decomp

    def _make_addcop_scalarlist(cop_fn):
        def decomp(self, tensor1, tensor2, scalars):
            """Apply scalar-list foreach addcmul or addcdiv operations.

            Args:
                self (Sequence[torch.Tensor]): Additive input tensors.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                scalars (Sequence[Number]): Per-position multipliers.

            Returns:
                list[torch.Tensor]: Per-position addcmul or addcdiv results.
            """
            return [
                cop_fn(s, t1, t2, value=v)
                for s, t1, t2, v in zip(self, tensor1, tensor2, scalars, strict=False)
            ]

        return decomp

    def _make_addcop_scalarlist_inplace(cop_name):
        inplace_fn = getattr(torch.Tensor, f"{cop_name}_")

        def decomp(self, tensor1, tensor2, scalars):
            """Apply scalar-list foreach addcmul or addcdiv operations in place.

            Args:
                self (Sequence[torch.Tensor]): Additive tensors to mutate.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                scalars (Sequence[Number]): Per-position multipliers.

            Note:
                Processing stops at the shortest input without validating equal lengths.
            """
            for s, t1, t2, v in zip(self, tensor1, tensor2, scalars, strict=False):
                inplace_fn(s, t1, t2, value=v)

        return decomp

    def _make_addcop_tensor(binop):
        def decomp(self, tensor1, tensor2, scalars):
            """Apply tensor-scaled foreach addcmul or addcdiv operations.

            Args:
                self (Sequence[torch.Tensor]): Additive input tensors.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                scalars (torch.Tensor): Indexed multipliers.

            Returns:
                list[torch.Tensor]: Per-position product- or quotient-based sums.

            Note:
                Tensor-list processing stops at the shortest list; scalar count is not validated.
            """
            if binop == "mul":
                return [
                    s + scalars[i] * t1 * t2
                    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=False))
                ]
            else:
                return [
                    s + scalars[i] * t1 / t2
                    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=False))
                ]

        return decomp

    def _make_addcop_tensor_inplace(binop):
        def decomp(self, tensor1, tensor2, scalars):
            """Apply tensor-scaled foreach addcmul or addcdiv operations in place.

            Args:
                self (Sequence[torch.Tensor]): Additive tensors to mutate.
                tensor1 (Sequence[torch.Tensor]): First product or quotient inputs.
                tensor2 (Sequence[torch.Tensor]): Second product or quotient inputs.
                scalars (torch.Tensor): Indexed multipliers.

            Note:
                Tensor-list processing stops at the shortest list; scalar count is not validated.
            """
            for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=False)):
                if binop == "mul":
                    s.add_(scalars[i] * t1 * t2)
                else:
                    s.add_(scalars[i] * t1 / t2)

        return decomp

    register_decomposition([getattr(aten, f"_foreach_{_cop_name}").Scalar])(
        _make_addcop_scalar(_cop_fn)
    )
    register_decomposition([getattr(aten, f"_foreach_{_cop_name}_").Scalar])(
        _make_addcop_scalar_inplace(_cop_name)
    )
    register_decomposition([getattr(aten, f"_foreach_{_cop_name}").ScalarList])(
        _make_addcop_scalarlist(_cop_fn)
    )
    register_decomposition([getattr(aten, f"_foreach_{_cop_name}_").ScalarList])(
        _make_addcop_scalarlist_inplace(_cop_name)
    )
    register_decomposition([getattr(aten, f"_foreach_{_cop_name}").Tensor])(
        _make_addcop_tensor(_cop_binop)
    )
    register_decomposition([getattr(aten, f"_foreach_{_cop_name}_").Tensor])(
        _make_addcop_tensor_inplace(_cop_binop)
    )


# ScalarList variants
def _make_foreach_scalarlist_decomp(op):
    has_alpha = op in _FOREACH_HAS_ALPHA
    torch_op = _FOREACH_OPS[op]
    nki_kernel = _FOREACH_SCALAR_KERNELS.get(op)

    def decomp(self, scalars, alpha=1):
        """Apply per-position scalar foreach operations.

        Args:
            self (Sequence[torch.Tensor]): Input tensors.
            scalars (Sequence[Number]): Per-position scalar operands.
            alpha (Number, optional): Multiplier used by add and subtract operations. Defaults to
                ``1``.

        Returns:
            list[torch.Tensor]: Per-position results using promoted compute dtypes.

        Note:
            Nontrivial tensors use an NKI kernel when available; integer division promotes
            to float32, and failures fall back to the torch operation.
        """
        grid = (int(get_logical_neuron_cores()),)
        result = []
        for t, s in zip(self, scalars, strict=False):
            effective_s = s * alpha if has_alpha else s
            compute_dtype = torch.result_type(t, effective_s)
            if op == "div" and not compute_dtype.is_floating_point:
                compute_dtype = torch.float32
            if t.numel() == 0:
                result.append(torch.empty_like(t, dtype=compute_dtype))
                continue
            if _has_nki_foreach and t.numel() > 1:
                try:
                    scalar_t = torch.full(
                        (_FOREACH_P_SIZE, 1), effective_s, dtype=compute_dtype, device=t.device
                    )
                    result.append(nki_kernel[grid](t.to(compute_dtype), scalar_t, t.numel()))
                    continue
                except Exception as exc:
                    # Optional NKI fast-path failed; fall back to torch op implementation.
                    logger.debug(
                        "NKI foreach scalarlist kernel failed; falling back to torch op: %s", exc
                    )
            result.append(torch_op(t.to(compute_dtype), effective_s))
        return result

    return decomp


def _make_foreach_scalarlist_inplace_decomp(op):
    has_alpha = op in _FOREACH_HAS_ALPHA
    torch_op = _FOREACH_OPS[op]

    if has_alpha:

        def decomp(self, scalars, alpha=1):
            """Apply per-position scalar foreach operations in place with a multiplier.

            Args:
                self (Sequence[torch.Tensor]): Tensors to mutate.
                scalars (Sequence[Number]): Per-position scalar operands.
                alpha (Number, optional): Multiplier for each scalar. Defaults to ``1``.
            """
            for s, sc in zip(self, scalars, strict=False):
                torch_op(s, sc * alpha, out=s)
    else:

        def decomp(self, scalars):
            """Apply per-position scalar foreach operations in place.

            Args:
                self (Sequence[torch.Tensor]): Tensors to mutate.
                scalars (Sequence[Number]): Per-position scalar operands.
            """
            for s, sc in zip(self, scalars, strict=False):
                torch_op(s, sc, out=s)

    return decomp


for _op in ("add", "sub", "mul", "div"):
    register_decomposition([getattr(aten, f"_foreach_{_op}").ScalarList])(
        _make_foreach_scalarlist_decomp(_op)
    )
    register_decomposition([getattr(aten, f"_foreach_{_op}_").ScalarList])(
        _make_foreach_scalarlist_inplace_decomp(_op)
    )


# Unary foreach ops
_FOREACH_UNARY_OPS = {
    "acos": torch.acos,
    "asin": torch.asin,
    "atan": torch.atan,
    "ceil": torch.ceil,
    "cos": torch.cos,
    "cosh": torch.cosh,
    "erf": torch.erf,
    "erfc": torch.erfc,
    "exp": torch.exp,
    "expm1": torch.expm1,
    "floor": torch.floor,
    "frac": torch.frac,
    "lgamma": torch.lgamma,
    "log": torch.log,
    "log10": torch.log10,
    "log1p": torch.log1p,
    "log2": torch.log2,
    "round": torch.round,
    "rsqrt": torch.rsqrt,
    "sigmoid": torch.sigmoid,
    "sign": torch.sign,
    "sin": torch.sin,
    "sinh": torch.sinh,
    "tan": torch.tan,
    "tanh": torch.tanh,
    "trunc": torch.trunc,
}

for _op_name, _torch_op in _FOREACH_UNARY_OPS.items():

    def _make_unary(torch_op):
        def decomp(self):
            """Apply a unary torch operation to each tensor.

            Args:
                self (Sequence[torch.Tensor]): Input tensors.

            Returns:
                list[torch.Tensor]: Per-tensor unary results.
            """
            return [torch_op(t) for t in self]

        return decomp

    def _make_unary_inplace(torch_op):
        def decomp(self):
            """Apply a unary torch operation to each tensor in place.

            Args:
                self (Sequence[torch.Tensor]): Tensors to mutate.
            """
            for s in self:
                torch_op(s, out=s)

        return decomp

    register_decomposition([getattr(aten, f"_foreach_{_op_name}").default])(_make_unary(_torch_op))
    register_decomposition([getattr(aten, f"_foreach_{_op_name}_").default])(
        _make_unary_inplace(_torch_op)
    )


# clamp_max / clamp_min (.List and .Scalar variants)
@register_decomposition([aten._foreach_clamp_max.List])
def _foreach_clamp_max_list_decomp(self, other):
    return [torch.clamp(a, max=b) for a, b in zip(self, other, strict=False)]


@register_decomposition([aten._foreach_clamp_max.Scalar])
def _foreach_clamp_max_scalar_decomp(self, scalar):
    return [torch.clamp(t, max=scalar) for t in self]


@register_decomposition([aten._foreach_clamp_max_.List])
def _foreach_clamp_max_list_inplace_decomp(self, other):
    for s, o in zip(self, other, strict=False):
        torch.clamp(s, max=o, out=s)


@register_decomposition([aten._foreach_clamp_max_.Scalar])
def _foreach_clamp_max_scalar_inplace_decomp(self, scalar):
    for s in self:
        torch.clamp(s, max=scalar, out=s)


@register_decomposition([aten._foreach_clamp_min.List])
def _foreach_clamp_min_list_decomp(self, other):
    return [torch.clamp(a, min=b) for a, b in zip(self, other, strict=False)]


@register_decomposition([aten._foreach_clamp_min.Scalar])
def _foreach_clamp_min_scalar_decomp(self, scalar):
    return [torch.clamp(t, min=scalar) for t in self]


@register_decomposition([aten._foreach_clamp_min_.List])
def _foreach_clamp_min_list_inplace_decomp(self, other):
    for s, o in zip(self, other, strict=False):
        torch.clamp(s, min=o, out=s)


@register_decomposition([aten._foreach_clamp_min_.Scalar])
def _foreach_clamp_min_scalar_inplace_decomp(self, scalar):
    for s in self:
        torch.clamp(s, min=scalar, out=s)


# maximum / minimum
@register_decomposition([aten._foreach_maximum.List])
def _foreach_maximum_list_decomp(self, other):
    return [torch.maximum(a, b) for a, b in zip(self, other, strict=False)]


@register_decomposition([aten._foreach_minimum.List])
def _foreach_minimum_list_decomp(self, other):
    return [torch.minimum(a, b) for a, b in zip(self, other, strict=False)]


@register_decomposition([aten._foreach_maximum_.List])
def _foreach_maximum_list_inplace_decomp(self, other):
    for s, o in zip(self, other, strict=False):
        torch.maximum(s, o, out=s)


@register_decomposition([aten._foreach_minimum_.List])
def _foreach_minimum_list_inplace_decomp(self, other):
    for s, o in zip(self, other, strict=False):
        torch.minimum(s, o, out=s)


@register_decomposition([aten._foreach_maximum.Scalar])
def _foreach_maximum_scalar_decomp(self, scalar):
    return [torch.maximum(a, torch.full_like(a, scalar)) for a in self]


@register_decomposition([aten._foreach_minimum.Scalar])
def _foreach_minimum_scalar_decomp(self, scalar):
    return [torch.minimum(a, torch.full_like(a, scalar)) for a in self]


# lerp
@register_decomposition([aten._foreach_lerp.Scalar])
def _foreach_lerp_scalar_decomp(self, other, weight):
    return [torch.lerp(a, b, weight) for a, b in zip(self, other, strict=False)]


@register_decomposition([aten._foreach_lerp.List])
def _foreach_lerp_list_decomp(self, other, weight):
    return [torch.lerp(a, b, w) for a, b, w in zip(self, other, weight, strict=False)]


@register_decomposition([aten._foreach_lerp_.Scalar])
def _foreach_lerp_scalar_inplace_decomp(self, other, weight):
    for s, o in zip(self, other, strict=False):
        s.lerp_(o, weight)


@register_decomposition([aten._foreach_lerp_.List])
def _foreach_lerp_list_inplace_decomp(self, other, weight):
    for s, o, w in zip(self, other, weight, strict=False):
        s.lerp_(o, w)


# pow .List
@register_decomposition([aten._foreach_pow.List])
def _foreach_pow_list_decomp(self, other):
    return [torch.pow(a, b) for a, b in zip(self, other, strict=False)]


# zero_ and copy_
@register_decomposition([aten._foreach_zero_.default])
def _foreach_zero_inplace_decomp(self):
    for s in self:
        s.zero_()


@register_decomposition([aten._foreach_zero.default])
def _foreach_zero_decomp(self):
    return [torch.zeros_like(s) for s in self]


@register_decomposition([aten._foreach_copy_.default])
def _foreach_copy_inplace_decomp(self, other):
    for s, o in zip(self, other, strict=False):
        s.copy_(o)


@register_decomposition([aten._foreach_copy.default])
def _foreach_copy_decomp(self, other):
    return [o.to(s.dtype) for s, o in zip(self, other, strict=False)]


# norm
_FOREACH_NORM_KERNELS = {}
if _has_nki_norm_kernels:
    _FOREACH_NORM_KERNELS = {
        1: _l1_norm_kernel,
        2: _l2_norm_kernel,
        float("inf"): _linf_norm_kernel,
    }


@register_decomposition([aten._foreach_norm.Scalar])
def _foreach_norm_decomp(self, ord=2):
    nki_kernel = _FOREACH_NORM_KERNELS.get(ord)
    result = []
    for t in self:
        if t.numel() == 0:
            result.append(torch.zeros((), dtype=t.dtype, device=t.device))
            continue
        # numel==1: NKI kernels need ndim>=1; a 0-d scalar's norm is just |x|.
        if nki_kernel is None or t.numel() == 1:
            result.append(torch.linalg.vector_norm(t.flatten(), ord=ord))
            continue
        try:
            data = t.float() if t.dtype == torch.float64 else t
            out = nki_kernel(data, data.numel())[0, 0]
            result.append(out.to(torch.float64) if t.dtype == torch.float64 else out)
        except Exception:
            # Fall back to the torch op if the NKI kernel fails
            logger.debug("NKI foreach_norm kernel failed; falling back to torch op", exc_info=True)
            result.append(torch.linalg.vector_norm(t.flatten(), ord=ord))
    return result


@register_decomposition([aten.threshold_backward.default, aten.threshold_backward.grad_input])
@out_wrapper("grad_input")
def threshold_backward_decomposition(grad_output, self, threshold):
    """Decompose threshold_backward.

    threshold keeps x where x > threshold, so the gradient passes through there
    and at NaN, as in PyTorch: (x <= threshold) ? 0 : grad_output. `x > threshold`
    is false for NaN, so OR in an explicit isnan for floating-point inputs; the
    `x <= threshold` form is miscompiled for NaN by neuronx-cc (NCC-9739). The
    torch-mlir threshold decomposition has the same workaround.

    TODO: Use the le form once the compiler is fixed (NCC-9739).

    Args:
        grad_output (torch.Tensor): Upstream gradient.
        self (torch.Tensor): Forward input used to form the mask.
        threshold (Number): Threshold value.

    Returns:
        torch.Tensor: ``grad_output`` where ``self > threshold`` or ``self`` is NaN,
        and zero elsewhere.
    """
    keep = self > threshold
    if self.dtype.is_floating_point:
        keep = keep | self.isnan()
    return torch.where(keep, grad_output, 0)


@register_decomposition([aten.hardshrink_backward.default])
def hardshrink_backward_decomposition(grad_out, self, lambd):
    """Propagate hard-shrinkage gradients outside the threshold interval.

    hardshrink zeros values in [-lambd, lambd], so the gradient is zero there and
    passes through elsewhere, including at NaN, as in PyTorch:
    (self >= -lambd && self <= lambd) ? 0 : grad_out. The mask is built from
    `gt`/`lt` plus an explicit isnan because neuronx-cc miscompiles a NaN
    through a `le` select (NCC-9739); see threshold_backward_decomposition.

    Args:
        grad_out (torch.Tensor): Upstream gradient.
        self (torch.Tensor): Forward input used to form the mask.
        lambd (Number): Symmetric threshold.

    Returns:
        torch.Tensor: zero where ``-lambd <= self <= lambd`` and ``grad_out``
        elsewhere (including NaN).
    """
    keep = (self > lambd) | (self < -lambd) | self.isnan()
    return torch.where(keep, grad_out, 0)


@register_decomposition([aten.softshrink_backward.default])
def softshrink_backward_decomposition(grad_output, self, lambd):
    """Propagate soft-shrinkage gradients outside the threshold interval.

    Args:
        grad_output (torch.Tensor): Upstream gradient.
        self (torch.Tensor): Forward input used to form the mask.
        lambd (Number): Symmetric threshold.

    Returns:
        torch.Tensor: ``grad_output`` where ``abs(self) > lambd`` and zero elsewhere.
    """
    mask = (self > lambd) | (self < -lambd)
    return grad_output * mask.to(grad_output.dtype)


# ── Windowing functions ──────────────────────────────────────────
# bartlett/blackman/hamming/hann/kaiser windows have no PyTorch decomposition
# and fail to legalize in torch-mlir. They are pure analytic functions of an
# arange, so we lower them to arange + cos/abs/sqrt/i0. Each follows PyTorch's
# convention: window_length<=0 -> empty, ==1 -> [1.0], and `periodic` computes
# the symmetric window of length M+1 and drops the last point.


def _window_arange(window_length, periodic, dtype, device):
    """Return (n, denom) for a window of M=window_length points.

    ``n`` is arange(M) and ``denom`` is the symmetric-window length minus one
    (``M`` for periodic, ``M-1`` for symmetric) used in the cosine argument.
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    n = torch.arange(window_length, dtype=dtype, device=device)
    denom = window_length if periodic else window_length - 1
    return n, dtype, denom


def _window_trivial(window_length, dtype, device):
    """Handle the shared window_length<=0 / ==1 edge cases.

    Returns the result tensor, or None if window_length needs the full formula.
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()
    if window_length <= 0:
        return torch.empty(0, dtype=dtype, device=device)
    if window_length == 1:
        return torch.ones(1, dtype=dtype, device=device)
    return None


@register_decomposition([aten.hann_window.default, aten.hann_window.periodic])
def hann_window_decomposition(
    window_length, periodic=True, *, dtype=None, layout=None, device=None, pin_memory=None
):
    """Construct a Hann window from its cosine formula.

    Args:
        window_length (int): Number of output points.
        periodic (bool, optional): Whether to produce a periodic window. Defaults to ``True``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor: Values ``0.5 - 0.5 * cos(2*pi*n/denominator)``.

    Note:
        Nonpositive lengths return empty tensors, length one returns one, and periodic
        mode uses the symmetric window denominator ``window_length``.
    """
    trivial = _window_trivial(window_length, dtype, device)
    if trivial is not None:
        return trivial
    n, _, denom = _window_arange(window_length, periodic, dtype, device)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * n / denom)


@register_decomposition(
    [
        aten.hamming_window.default,
        aten.hamming_window.periodic,
        aten.hamming_window.periodic_alpha,
        aten.hamming_window.periodic_alpha_beta,
    ]
)
def hamming_window_decomposition(
    window_length,
    periodic=True,
    alpha=0.54,
    beta=0.46,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    """Construct a Hamming window from its cosine formula.

    Args:
        window_length (int): Number of output points.
        periodic (bool, optional): Whether to produce a periodic window. Defaults to ``True``.
        alpha (float, optional): Constant coefficient. Defaults to ``0.54``.
        beta (float, optional): Cosine coefficient. Defaults to ``0.46``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor: Values ``alpha - beta * cos(2*pi*n/denominator)``.

    Note:
        Nonpositive lengths return empty tensors, length one returns one, and periodic
        mode uses denominator ``window_length``.
    """
    trivial = _window_trivial(window_length, dtype, device)
    if trivial is not None:
        return trivial
    n, _, denom = _window_arange(window_length, periodic, dtype, device)
    return alpha - beta * torch.cos(2 * math.pi * n / denom)


@register_decomposition([aten.bartlett_window.default, aten.bartlett_window.periodic])
def bartlett_window_decomposition(
    window_length, periodic=True, *, dtype=None, layout=None, device=None, pin_memory=None
):
    """Construct a Bartlett triangular window.

    Args:
        window_length (int): Number of output points.
        periodic (bool, optional): Whether to produce a periodic window. Defaults to ``True``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor: Values ``1 - abs(2*n/denominator - 1)``.

    Note:
        Nonpositive lengths return empty tensors, length one returns one, and periodic
        mode uses denominator ``window_length``.
    """
    trivial = _window_trivial(window_length, dtype, device)
    if trivial is not None:
        return trivial
    n, _, denom = _window_arange(window_length, periodic, dtype, device)
    return 1.0 - torch.abs(2.0 * n / denom - 1.0)


@register_decomposition([aten.blackman_window.default, aten.blackman_window.periodic])
def blackman_window_decomposition(
    window_length, periodic=True, *, dtype=None, layout=None, device=None, pin_memory=None
):
    """Construct a Blackman window from two cosine harmonics.

    Args:
        window_length (int): Number of output points.
        periodic (bool, optional): Whether to produce a periodic window. Defaults to ``True``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor: Values ``0.42 - 0.5*cos(x) + 0.08*cos(2*x)``.

    Note:
        Here ``x = 2*pi*n/denominator``; periodic mode uses ``window_length`` as the
        denominator, and nonpositive lengths or length one use shared trivial results.
    """
    trivial = _window_trivial(window_length, dtype, device)
    if trivial is not None:
        return trivial
    n, _, denom = _window_arange(window_length, periodic, dtype, device)
    x = 2 * math.pi * n / denom
    return 0.42 - 0.5 * torch.cos(x) + 0.08 * torch.cos(2 * x)


def _i0_approx(x):
    """Modified Bessel function I0 via the Abramowitz & Stegun polynomial
    approximation (9.8.1 / 9.8.2).

    aten lowers ``kaiser_window`` to ``aten.i0``, which torch-mlir cannot
    legalize. This polynomial form uses only primitives the backend supports
    and matches torch.special.i0 to <1e-6 over the kaiser-relevant range
    (|x| up to ~12). Uses the |x|<3.75 series and the |x|>=3.75 asymptotic
    form, selected with torch.where.
    """
    ax = torch.abs(x)
    t = x / 3.75
    t2 = t * t
    small = 1.0 + t2 * (
        3.5156229
        + t2 * (3.0899424 + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813))))
    )
    u = 3.75 / ax
    large = (torch.exp(ax) / torch.sqrt(ax)) * (
        0.39894228
        + u
        * (
            0.01328592
            + u
            * (
                0.00225319
                + u
                * (
                    -0.00157565
                    + u
                    * (
                        0.00916281
                        + u * (-0.02057706 + u * (0.02635537 + u * (-0.01647633 + u * 0.00392377)))
                    )
                )
            )
        )
    )
    return torch.where(ax < 3.75, small, large)


@register_decomposition(
    [aten.kaiser_window.default, aten.kaiser_window.periodic, aten.kaiser_window.beta]
)
def kaiser_window_decomposition(
    window_length,
    periodic=True,
    beta=12.0,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    """Construct a Kaiser window from the modified Bessel function ``I0``.

    Args:
        window_length (int): Number of output points.
        periodic (bool, optional): Whether to produce a periodic window. Defaults to ``True``.
        beta (float, optional): Shape parameter. Defaults to ``12.0``.
        dtype (torch.dtype | None, optional): Output dtype, or the default dtype when ``None``.
            Defaults to ``None``.
        layout (torch.layout | None, optional): Unused layout argument. Defaults to ``None``.
        device (torch.device | str | None, optional): Output device. Defaults to ``None``.
        pin_memory (bool | None, optional): Unused pinned-memory argument. Defaults to ``None``.

    Returns:
        torch.Tensor: Values ``I0(beta * sqrt(1 - ratio**2)) / I0(beta)``.

    Note:
        ``I0`` uses a polynomial below magnitude ``3.75`` and an asymptotic expression
        otherwise; nonpositive lengths and length one use shared trivial results.
    """
    trivial = _window_trivial(window_length, dtype, device)
    if trivial is not None:
        return trivial
    n, _, denom = _window_arange(window_length, periodic, dtype, device)
    a = denom / 2.0
    ratio = (n - a) / a
    arg = beta * torch.sqrt(1.0 - ratio * ratio)
    # Derive the I0(beta) normalizer tensor from n (matches dtype/device, and
    # traces to new_full rather than a lift_fresh_copy of a tensor literal).
    beta_t = n.new_full((), beta)
    return _i0_approx(arg) / _i0_approx(beta_t)


# ── Special function decompositions ─────────────────────────────────────────
# Bessel / modified-Bessel / normal-CDF / Laguerre / polygamma ops all fail
# torch-mlir lowering natively. Each here reduces to primitives Neuron
# supports (elementary math, erf/erfc/erfinv, special_zeta). Bessel-family
# lowerings use the Abramowitz & Stegun polynomial approximations (same style
# as _i0_approx); bf16/fp16 upcast to fp32 internally for accuracy.


def _i0e_approx(x):
    """exp(-|x|) * I0(x) via A&S 9.8.1/9.8.2. Large-|x| branch drops exp(|x|)
    so I0e stays finite where I0 itself would overflow."""
    ax = torch.abs(x)
    t = x / 3.75
    t2 = t * t
    small = torch.exp(-ax) * (
        1.0
        + t2
        * (
            3.5156229
            + t2
            * (3.0899424 + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813))))
        )
    )
    u = 3.75 / ax
    large = (1.0 / torch.sqrt(ax)) * (
        0.39894228
        + u
        * (
            0.01328592
            + u
            * (
                0.00225319
                + u
                * (
                    -0.00157565
                    + u
                    * (
                        0.00916281
                        + u * (-0.02057706 + u * (0.02635537 + u * (-0.01647633 + u * 0.00392377)))
                    )
                )
            )
        )
    )
    return torch.where(ax < 3.75, small, large)


def _i1_approx(x):
    """I1(x) via A&S 9.8.3/9.8.4. Odd function."""
    ax = torch.abs(x)
    t = x / 3.75
    t2 = t * t
    small = x * (
        0.5
        + t2
        * (
            0.87890594
            + t2
            * (
                0.51498869
                + t2 * (0.15084934 + t2 * (0.02658733 + t2 * (0.00301532 + t2 * 0.00032411)))
            )
        )
    )
    u = 3.75 / ax
    large_mag = (torch.exp(ax) / torch.sqrt(ax)) * (
        0.39894228
        + u
        * (
            -0.03988024
            + u
            * (
                -0.00362018
                + u
                * (
                    0.00163801
                    + u
                    * (
                        -0.01031555
                        + u * (0.02282967 + u * (-0.02895312 + u * (0.01787654 + u * -0.00420059)))
                    )
                )
            )
        )
    )
    large = torch.sign(x) * large_mag
    return torch.where(ax < 3.75, small, large)


def _bessel_j0_approx(x):
    """J0(x) via A&S 9.4.1/9.4.3. Even function."""
    ax = torch.abs(x)
    y = (ax / 3.0) * (ax / 3.0)
    small = 1.0 + y * (
        -2.2499997
        + y * (1.2656208 + y * (-0.3163866 + y * (0.0444479 + y * (-0.0039444 + y * 0.00021))))
    )
    u = 3.0 / ax
    f0 = 0.79788456 + u * (
        -0.00000077
        + u
        * (-0.00552740 + u * (-0.00009512 + u * (0.00137237 + u * (-0.00072805 + u * 0.00014476))))
    )
    theta0 = (
        ax
        - 0.78539816
        + u
        * (
            -0.04166397
            + u
            * (
                -0.00003954
                + u * (0.00262573 + u * (-0.00054125 + u * (-0.00029333 + u * 0.00013558)))
            )
        )
    )
    large = f0 * torch.cos(theta0) / torch.sqrt(ax)
    return torch.where(ax <= 3.0, small, large)


def _bessel_j1_approx(x):
    """J1(x) via A&S 9.4.4/9.4.6. Odd function."""
    ax = torch.abs(x)
    y = (ax / 3.0) * (ax / 3.0)
    small = x * (
        0.5
        + y
        * (
            -0.56249985
            + y
            * (
                0.21093573
                + y * (-0.03954289 + y * (0.00443319 + y * (-0.00031761 + y * 0.00001109)))
            )
        )
    )
    u = 3.0 / ax
    f1 = 0.79788456 + u * (
        0.00000156
        + u
        * (0.01659667 + u * (0.00017105 + u * (-0.00249511 + u * (0.00113653 + u * -0.00020033))))
    )
    theta1 = (
        ax
        - 2.35619449
        + u
        * (
            0.12499612
            + u
            * (
                0.00005650
                + u * (-0.00637879 + u * (0.00074348 + u * (0.00079824 + u * -0.00029166)))
            )
        )
    )
    large = torch.sign(x) * f1 * torch.cos(theta1) / torch.sqrt(ax)
    return torch.where(ax <= 3.0, small, large)


def _special_upcast(fn):
    """Upcast bf16/fp16 to fp32 for A&S polynomial evaluation, cast back at the end."""

    def wrapper(x, *args, **kwargs):
        """Evaluate a special function with low-precision inputs promoted to float32.

        Args:
            x (torch.Tensor): Primary input tensor.
            *args (Any): Additional positional arguments forwarded to the wrapped function.
            **kwargs (Any): Additional keyword arguments forwarded to the wrapped function.

        Returns:
            torch.Tensor: Wrapped result, cast back to the original dtype after promotion.

        Note:
            Only float16 and bfloat16 inputs are promoted.
        """
        orig = x.dtype
        if orig in (torch.float16, torch.bfloat16):
            return fn(x.to(torch.float32), *args, **kwargs).to(orig)
        return fn(x, *args, **kwargs)

    return wrapper


@register_decomposition([aten.i0.default])
def i0_decomp(x):
    """Evaluate the modified Bessel function ``I0`` elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate ``I0(x)`` values.

    Note:
        The implementation uses an Abramowitz-Stegun polynomial for ``abs(x) < 3.75``
        and an exponential asymptotic expression otherwise, with low-precision upcasting.
    """
    return _special_upcast(_i0_approx)(x)


@register_decomposition([aten.special_i0e.default])
def special_i0e_decomp(x):
    """Evaluate the exponentially scaled modified Bessel function ``I0e`` elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate ``exp(-abs(x)) * I0(x)`` values.

    Note:
        The implementation uses a scaled polynomial for ``abs(x) < 3.75`` and drops the
        exponential from the asymptotic branch otherwise, with low-precision upcasting.
    """
    return _special_upcast(_i0e_approx)(x)


@register_decomposition([aten.special_i1.default])
def special_i1_decomp(x):
    """Evaluate the modified Bessel function ``I1`` elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate odd-function values ``I1(x)``.

    Note:
        The implementation uses an Abramowitz-Stegun polynomial for ``abs(x) < 3.75``
        and a signed exponential asymptotic expression otherwise, with low-precision upcasting.
    """
    return _special_upcast(_i1_approx)(x)


@register_decomposition([aten.special_bessel_j0.default])
def special_bessel_j0_decomp(x):
    """Evaluate the Bessel function ``J0`` of the first kind elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate even-function values ``J0(x)``.

    Note:
        The implementation uses an Abramowitz-Stegun polynomial for ``abs(x) <= 3``
        and an oscillatory amplitude-phase asymptotic expression otherwise, with
        low-precision upcasting.
    """
    return _special_upcast(_bessel_j0_approx)(x)


@register_decomposition([aten.special_bessel_j1.default])
def special_bessel_j1_decomp(x):
    """Evaluate the Bessel function ``J1`` of the first kind elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate odd-function values ``J1(x)``.

    Note:
        The implementation uses an Abramowitz-Stegun polynomial for ``abs(x) <= 3``
        and a signed amplitude-phase asymptotic expression otherwise. It promotes
        float16 and bfloat16 inputs to float32 during evaluation.
    """
    return _special_upcast(_bessel_j1_approx)(x)


def _spherical_bessel_j0_impl(x):
    """sinc(x) = sin(x)/x with Taylor series near x=0 to avoid the 0/0."""
    ax = torch.abs(x)
    x2 = x * x
    near_zero = 1.0 - x2 / 6.0 + x2 * x2 / 120.0
    safe_x = torch.where(ax < 1e-4, torch.ones_like(x), x)
    away = torch.sin(x) / safe_x
    return torch.where(ax < 1e-4, near_zero, away)


@register_decomposition([aten.special_spherical_bessel_j0.default])
def special_spherical_bessel_j0_decomp(x):
    """Evaluate the spherical Bessel function ``j0(x) = sin(x) / x`` elementwise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate spherical Bessel values.

    Note:
        The implementation uses a fourth-order Taylor expression for ``abs(x) < 1e-4``
        and the sine quotient elsewhere. It promotes low-precision inputs to float32.
    """
    return _special_upcast(_spherical_bessel_j0_impl)(x)


@register_decomposition([aten.special_ndtri.default])
def special_ndtri_decomp(p):
    """Evaluate the inverse standard-normal cumulative distribution function.

    Args:
        p (torch.Tensor): Cumulative probabilities.

    Returns:
        torch.Tensor: Quantiles computed as ``sqrt(2) * erfinv(2 * p - 1)``.

    Note:
        The ``erfinv`` decomposition uses its piecewise rational approximation.
    """
    return math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)


def _log_ndtr_impl(x):
    """log(Phi(x)) via erfc for x > -8; Mills-ratio asymptotic tail below where
    erfc underflows in fp32."""
    main = torch.log(0.5 * torch.erfc(-x * (1.0 / math.sqrt(2.0))))
    z = 1.0 / (x * x)
    tail = torch.log1p(-z + 3.0 * z * z - 15.0 * z * z * z)
    asymp = -0.5 * x * x - torch.log(torch.abs(x)) - 0.5 * math.log(2 * math.pi) + tail
    return torch.where(x > -8.0, main, asymp)


@register_decomposition([aten.special_log_ndtr.default])
def special_log_ndtr_decomp(x):
    """Evaluate the logarithm of the standard-normal cumulative distribution function.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Approximate ``log(Phi(x))`` values.

    Note:
        The implementation uses an ``erfc`` identity for ``x > -8`` and a
        Mills-ratio asymptotic expansion for the lower tail. Low-precision inputs
        are evaluated in float32.
    """
    return _special_upcast(_log_ndtr_impl)(x)


# ── Regularized incomplete gamma (igamma / igammac / gammainc / gammaincc) ───
# There is no CHLO op and no primitive breakdown (PyTorch's _refs.igamma just
# calls the leaf ``prims.igamma``), so torch-mlir sees an opaque
# ``torch.operator``. Implement the standard Numerical-Recipes / Cephes split
# that PyTorch's own kernel uses: a power series for the lower branch
# (x < a+1) and a continued fraction (modified Lentz) for the upper branch
# (x >= a+1). Both are unrolled to a fixed iteration count so the graph stays
# static, both branches are always evaluated, and the natively-accurate one is
# selected per element with torch.where. ``lgamma``/``exp``/``log`` all lower.
#
#   igamma(a, x)  == special_gammainc(a, x)   = P(a, x)  (lower, regularized)
#   igammac(a, x) == special_gammaincc(a, x)  = Q(a, x)  = 1 - P(a, x)
#
# ITMAX=100 matches Numerical Recipes and reaches fp32 accuracy across the
# a,x domain exercised here; FPMIN guards the continued fraction against a
# zero pivot (modified-Lentz).
_IGAMMA_ITERS = 100
_IGAMMA_FPMIN = 1e-30


def _igamma_series_lower(a, x):
    """Lower regularized incomplete gamma P(a, x) via the power series
    (accurate for x < a+1), unrolled ``_IGAMMA_ITERS`` terms.

    P(a,x) = exp(a*ln(x) - x - lgamma(a)) * sum_{n>=0} x^n / (a(a+1)...(a+n)).
    At x == 0 the prefactor is 0 so P = 0 (handled explicitly to avoid 0*inf).
    """
    safe_x = torch.where(x > 0, x, torch.ones_like(x))
    pref = torch.exp(a * torch.log(safe_x) - x - torch.lgamma(a))
    pref = torch.where(x > 0, pref, torch.zeros_like(x))
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(_IGAMMA_ITERS):
        ap = ap + 1.0
        term = term * x / ap
        total = total + term
    return pref * total


def _igammac_cf_upper(a, x):
    """Upper regularized incomplete gamma Q(a, x) via the continued fraction
    (modified Lentz, accurate for x >= a+1), unrolled ``_IGAMMA_ITERS`` steps."""
    pref = torch.exp(a * torch.log(x) - x - torch.lgamma(a))
    fpmin = _IGAMMA_FPMIN
    b = x + 1.0 - a
    c = torch.full_like(x, 1.0 / fpmin)
    d = 1.0 / torch.where(torch.abs(b) < fpmin, torch.full_like(b, fpmin), b)
    h = d
    for i in range(1, _IGAMMA_ITERS + 1):
        an = -i * (i - a)
        b = b + 2.0
        d = an * d + b
        d = torch.where(torch.abs(d) < fpmin, torch.full_like(d, fpmin), d)
        c = b + an / c
        c = torch.where(torch.abs(c) < fpmin, torch.full_like(c, fpmin), c)
        d = 1.0 / d
        h = h * (d * c)
    return pref * h


def _igamma_impl(a, x, *, upper):
    """Return Q(a,x) (``upper``) or P(a,x), selecting the natively-accurate
    branch per element and matching eager's NaN domain exactly. bf16/fp16
    inputs are computed in fp32 and cast back.

    Eager NaN domain (verified against torch.igamma):
      a>0, x>=0  -> finite in [0,1]
      a==0, x>0  -> P=1, Q=0   (limit as a->0+)
      a<0, or x<0, or (a==0 & x==0) -> NaN
    """
    result_dtype = torch.promote_types(a.dtype, x.dtype)
    compute = torch.float32 if result_dtype in (torch.float16, torch.bfloat16) else result_dtype
    a = a.to(compute)
    x = x.to(compute)

    # Evaluate the series/CF on a domain-safe a>0 so ``1/a`` and ``lgamma(a)``
    # never see a<=0; out-of-domain lanes are overwritten by the mask below.
    a_safe = torch.where(a > 0, a, torch.ones_like(a))
    use_cf = x >= (a_safe + 1.0)
    lower_P = _igamma_series_lower(a_safe, x)
    upper_Q = _igammac_cf_upper(a_safe, x)
    P = torch.where(use_cf, 1.0 - upper_Q, lower_P)
    Q = torch.where(use_cf, upper_Q, 1.0 - lower_P)
    out = Q if upper else P

    # a==0, x>0 boundary: P=1, Q=0.
    a0 = (a == 0) & (x > 0)
    out = torch.where(a0, torch.zeros_like(out) if upper else torch.ones_like(out), out)

    finite_domain = ((a > 0) & (x >= 0)) | a0
    # Defensive: a device transcendental (exp/log/lgamma) can overflow to
    # inf/nan at an extreme saturated input where the CPU kernel stays finite.
    # On the finite domain replace any non-finite result with the saturated
    # bound (P->1 when x dominates a, else 0; Q is the complement) so we never
    # emit a one-sided NaN vs eager.
    sat_lower = (x >= a_safe).to(out.dtype)
    sat = (1.0 - sat_lower) if upper else sat_lower
    out = torch.where(finite_domain & ~torch.isfinite(out), sat, out)

    out = torch.where(finite_domain, out, torch.full_like(out, float("nan")))
    return out.to(result_dtype)


@register_decomposition([aten.igamma.default, aten.special_gammainc.default])
def igamma_decomp(a, x):
    """Evaluate the regularized lower incomplete gamma function ``P(a, x)``.

    Args:
        a (torch.Tensor): Shape parameter.
        x (torch.Tensor): Integration limit.

    Returns:
        torch.Tensor: Regularized lower incomplete gamma values.

    Note:
        The lower branch uses 100 recurrence updates for ``x < a + 1``; otherwise it
        complements a 100-step continued fraction. When the promoted result dtype is float16
        or bfloat16, evaluation uses float32. Invalid domains return NaN; ``a == 0, x > 0``
        returns one.
    """
    return _igamma_impl(a, x, upper=False)


@register_decomposition([aten.igammac.default, aten.special_gammaincc.default])
def igammac_decomp(a, x):
    """Evaluate the regularized upper incomplete gamma function ``Q(a, x)``.

    Args:
        a (torch.Tensor): Shape parameter.
        x (torch.Tensor): Integration limit.

    Returns:
        torch.Tensor: Regularized upper incomplete gamma values.

    Note:
        The lower branch uses 100 recurrence updates for ``x < a + 1`` and is complemented;
        otherwise a 100-step continued fraction is used. When the promoted result dtype is
        float16 or bfloat16, evaluation uses float32. Invalid domains return NaN;
        ``a == 0, x > 0`` returns zero.
    """
    return _igamma_impl(a, x, upper=True)


def _laguerre_impl(x, n):
    """L_n(x) via the 3-term recurrence, unrolled since n is compile-time."""
    if n == 0:
        return torch.ones_like(x)
    if n == 1:
        return 1.0 - x
    Lm1, L = torch.ones_like(x), 1.0 - x
    for k in range(1, n):
        Lm1, L = L, ((2.0 * k + 1.0 - x) * L - k * Lm1) / (k + 1.0)
    return L


def _extract_int_scalar(n):
    """Return n as a Python int only if it's already a Python scalar; else None.

    Tensor n (including 0-d) returns None so the caller routes to the tensor-n
    path. .item() on a FakeTensor during trace raises DataDependentOutputException;
    keeping decomp behavior explicit is cleaner than relying on that exception.
    """
    if isinstance(n, int | float):
        return int(n)
    return None


# Fixed order cap for the per-element (tensor n) Laguerre path. The effective
# order is trunc(n), which is tiny in practice (sample n in [-5,5] -> orders
# 0..4); 16 covers all realistic orders with a small graph and no fp32 overflow
# for x in the tested range. Exact for trunc(n) <= this cap; higher orders are
# out of contract and return NaN (see _laguerre_tensor_n_impl) — supporting them
# would need a data-dependent loop length (dynamic shapes, NCF-1791).
_LAGUERRE_MAX_ORDER = 16


def _laguerre_tensor_n_impl(x, n):
    """L_n(x) for a per-element tensor order ``n``, matching eager's kernel
    semantics exactly (verified against laguerre_polynomial_l_forward):

      * effective order m = trunc(n)  (round toward zero; the kernel casts n to
        int64), so e.g. n=2.7 -> L_2 and n=-0.5 -> L_0=1;
      * m < 0 (i.e. n <= -1) returns 0;
      * otherwise the standard 3-term recurrence, with L_n(0)=1 falling out.

    Evaluated with a fixed-depth (``_LAGUERRE_MAX_ORDER``) unrolled recurrence
    plus a per-element select, since a data-dependent loop length can't be
    traced under static shapes. x and n broadcast against each other. bf16/fp16
    inputs are computed in fp32 and cast back.

    Orders above ``_LAGUERRE_MAX_ORDER`` are out of contract (the unroll doesn't
    reach them). Such lanes are set to NaN rather than left holding the last
    computed ``L_MAX_ORDER`` value: the loop's ``m == k`` selects only fire for
    ``k <= _LAGUERRE_MAX_ORDER``, so without this an order-17+ element would
    silently return a plausible-but-wrong finite number. NaN makes the
    out-of-range failure detectable instead. ``n`` is a runtime tensor, so this
    can't be a trace-time error; the mask is the compile-safe equivalent.
    """
    orig = x.dtype
    compute = torch.float32 if orig in (torch.float16, torch.bfloat16) else orig
    x = x.to(compute)
    m = torch.trunc(n.to(compute))  # integer-valued order (toward zero)

    L0 = torch.ones_like(x)
    L1 = 1.0 - x
    result = torch.where(m == 0, L0, L1)  # m==0 -> L0; m>=1 tentatively L1
    Lkm1, Lk = L0, L1
    for k in range(2, _LAGUERRE_MAX_ORDER + 1):
        Lkp1 = ((2.0 * (k - 1) + 1.0 - x) * Lk - (k - 1) * Lkm1) / k
        result = torch.where(m == float(k), Lkp1, result)
        Lkm1, Lk = Lk, Lkp1
    result = torch.where(m < 0, torch.zeros_like(result), result)  # n<=-1 -> 0
    # Out-of-contract orders (m > cap): the unroll never selected them, so emit
    # NaN instead of the stale L_MAX_ORDER carried in ``result``.
    result = torch.where(m > _LAGUERRE_MAX_ORDER, torch.full_like(result, float("nan")), result)
    return result.to(orig)


@register_decomposition([aten.special_laguerre_polynomial_l.default])
def laguerre_polynomial_l_default_decomp(x, n):
    """Evaluate the Laguerre polynomial ``L_n(x)`` with scalar or tensor orders.

    Args:
        x (torch.Tensor): Polynomial input.
        n (int | float | torch.Tensor): Scalar or per-element polynomial order.

    Returns:
        torch.Tensor: Laguerre polynomial values.

    Raises:
        ValueError: If a Python scalar order is NaN.
        OverflowError: If a Python scalar order is infinite.

    Note:
        Scalar orders are truncated; negative orders return zero. Tensor orders are truncated
        toward zero and return zero below zero. Orders above 16 produce NaN for floating-point
        ``x``; tensor-order results are otherwise converted to ``x.dtype``.
    """
    n_int = _extract_int_scalar(n)
    if n_int is not None:
        # Compile-time scalar order: exact unroll (any order); n<0 -> 0.
        if n_int < 0:
            return torch.zeros_like(x)
        return _special_upcast(_laguerre_impl)(x, n_int)
    # Per-element tensor order.
    return _laguerre_tensor_n_impl(x, n)


@register_decomposition([aten.special_laguerre_polynomial_l.n_scalar])
def laguerre_polynomial_l_n_scalar_decomp(x, n):
    """Evaluate ``L_n(x)`` for a Python scalar order.

    Args:
        x (torch.Tensor): Polynomial input.
        n (int | float): Polynomial order converted to an integer.

    Returns:
        torch.Tensor: Laguerre recurrence result.

    Raises:
        ValueError: If ``n`` is NaN.
        OverflowError: If ``n`` is infinite.

    Note:
        Float16 and bfloat16 inputs are promoted during evaluation and restored afterward. A
        negative order returns ``1 - x``. Integer ``x`` stays integer only for order zero;
        other orders follow arithmetic promotion.
    """
    return _special_upcast(_laguerre_impl)(x, int(n))


@register_decomposition([aten.special_laguerre_polynomial_l.x_scalar])
def laguerre_polynomial_l_x_scalar_decomp(x, n):
    # x is a Python scalar; n is a per-element tensor of orders. Broadcast x to
    # n's shape (as fp32) and reuse the tensor-n recurrence.
    """Evaluate Laguerre polynomials for a scalar input and tensor orders.

    Args:
        x (Number): Shared polynomial input.
        n (torch.Tensor): Per-element polynomial orders.

    Returns:
        torch.Tensor: Float32 Laguerre polynomial values shaped like ``n``.

    Note:
        The scalar input is broadcast in float32. Tensor orders are truncated toward zero
        and evaluated through order 16. Orders whose truncation is negative return zero.
        Orders whose truncation exceeds 16 return NaN.
    """
    x_t = torch.full_like(n, float(x), dtype=torch.float32)
    return _laguerre_tensor_n_impl(x_t, n)


def _polygamma_cot_poly(t, n):
    """Return ``d^n/dx^n cot(pi x) / (n! * pi^n)`` as a polynomial in ``t = cot(pi x)``.

    ``P_0 = t`` and ``P_{k+1} = -(1 + t^2) P_k'``. The coefficients of ``P_n`` have one
    sign, so Horner in ``t^2`` does not cancel.
    """
    p = [0, 1]
    for _ in range(n):
        d = [k * p[k] for k in range(1, len(p))] + [0, 0]
        p = [-(d[k] + (d[k - 2] if k >= 2 else 0)) for k in range(len(d))]
    scale = math.factorial(n)
    coeffs = [c / scale for c in p[(n + 1) % 2 :: 2]]
    u = t * t
    acc = coeffs[-1]
    for c in reversed(coeffs[:-1]):
        acc = acc * u + c
    return acc if n % 2 else acc * t


@register_decomposition([aten.polygamma.default])
def polygamma_decomp(n, x):
    """Evaluate positive-order polygamma through the Hurwitz zeta function.

    Args:
        n (int | float): Derivative order available as a Python scalar.
        x (torch.Tensor): Function input.

    Returns:
        torch.Tensor | NotImplemented: Polygamma values, or ``NotImplemented`` for
            tensor orders and complex inputs.

    Raises:
        ValueError: If ``int(n)`` is negative.

    Note:
        Order zero is digamma. For ``x >= 0`` evaluates
        ``(-1)**(n + 1) * n! * zeta(n + 1, x)``. The zeta lowering is wrong for negative
        ``q``, so ``x < 0`` uses the reflection
        ``psi_n(x) = (-1)**n * psi_n(1 - x) - pi * d^n/dx^n cot(pi x)``. Poles return
        ``(-1)**(n + 1) * inf`` and infinities match eager. bf16/fp16 compute in fp32,
        and integer inputs return the default float dtype.
    """
    if not isinstance(n, int | float) or x.is_complex():
        # n must be a Python scalar for the trace-time factorial; eager rejects complex x.
        return NotImplemented
    n = int(n)
    if n == 0:
        return aten.digamma.default(x)
    out_dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    x = x.to(torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype)
    sign = 1.0 if n % 2 else -1.0
    neg = x < 0
    z = aten.special_zeta.default(torch.full_like(x, float(n + 1)), torch.where(neg, 1.0 - x, x))
    # floats with |x| >= 2**23 are integers, and the device rounds through int32
    r = torch.where(torch.abs(x) < 2.0**23, x - torch.round(x), 0.0)
    # cos(pi r) as sin(pi (0.5 - |r|)) keeps cot exactly 0 at half-integers
    t = torch.sin(math.pi * (0.5 - torch.abs(r))) / torch.sin(math.pi * r)
    reflected = -z - math.pi ** (n + 1) * _polygamma_cot_poly(t, n)
    out = float(math.factorial(n)) * torch.where(neg, reflected, sign * z)
    pole = (x <= 0) & (r == 0)
    if n == 1:
        # eager trigamma gives 0 at +inf and nan at -inf
        out = torch.where(x == math.inf, 0.0, out)
        pole = pole & (x != -math.inf)
    # neuronx-cc saturates -inf constants, so build inf with a divide; r * r is +0
    return torch.where(pole, sign / (r * r), out).to(out_dtype)


def _linear_resample_matrix(in_size, out_size, scale, align_corners, antialias, device, dtype):
    """Build a 1-D linear resampling weight matrix of shape ``(out_size, in_size)``.

    Fully vectorized (no Python loops or in-place writes) so it traces cleanly
    into the FX graph — an earlier scalar-loop version emitted per-element
    ``copy_`` ops the backend rejected.

    Each output row holds the normalized triangular-filter weights over the
    input samples, matching aten's source-index mapping:

    * ``align_corners=False``: ``center = s * (out_idx + 0.5)`` with
      ``s = in/out`` (or ``1/scale``). When ``antialias`` and downsampling
      (``s > 1``), the filter support widens by ``s`` — this produces the
      anti-aliasing. Otherwise it is the plain triangular filter of radius 1.
    * ``align_corners=True``: ``center = s * out_idx`` with
      ``s = (in-1)/(out-1)`` and no anti-aliasing (matches aten, which ignores
      AA in this mode).
    """
    if align_corners and not antialias:
        # Plain linear align_corners path: endpoints map exactly, no AA.
        if out_size == 1:
            # Degenerate: every output maps to source index 0.
            w = torch.zeros(1, in_size, dtype=torch.float64, device=device)
            w[0, 0] = 1.0
            return w.to(dtype)
        s = (in_size - 1) / (out_size - 1)
        i = torch.arange(out_size, dtype=torch.float64, device=device)
        j = torch.arange(in_size, dtype=torch.float64, device=device)
        center = s * i
        w = torch.clamp(1.0 - torch.abs(j[None, :] - center[:, None]), min=0.0)
        return (w / w.sum(-1, keepdim=True)).to(dtype)

    # Anti-aliased path (and the plain align_corners=False linear path). aten's
    # AA kernel uses the area-pixel center/offset/window regardless of
    # align_corners; only the scale differs: (in-1)/(out-1) when align_corners
    # else in/out (or 1/scale). NOTE: aten's AA + align_corners=True output is
    # position-degenerate on downsampling shapes — this formula reproduces it
    # bit-exactly, which is what the coverage correctness check compares against.
    if align_corners:
        s = (in_size - 1) / (out_size - 1) if out_size > 1 else 0.0
    else:
        s = (in_size / out_size) if scale is None else (1.0 / scale)
    if antialias and s > 1.0:
        support = s
        invscale = 1.0 / s
    else:
        support = 1.0
        invscale = 1.0

    i = torch.arange(out_size, dtype=torch.float64, device=device)
    j = torch.arange(in_size, dtype=torch.float64, device=device)
    center = s * (i + 0.5)  # (out,)
    t = (j[None, :] - center[:, None] + 0.5) * invscale  # (out, in)
    w = torch.clamp(1.0 - torch.abs(t), min=0.0)

    # Restrict to aten's clamped contribution window [xmin, xmax).
    xmin = torch.clamp(torch.floor(center - support + 0.5), min=0)[:, None]
    xmax = torch.clamp(torch.floor(center + support + 0.5), max=in_size)[:, None]
    within = (j[None, :] >= xmin) & (j[None, :] < xmax)
    w = torch.where(within, w, torch.zeros_like(w))

    w = w / w.sum(-1, keepdim=True)
    return w.to(dtype)


def _resolve_vec_sizes(in_spatial, output_size, scale_factors):
    """Resolve (output_sizes, scales) for a .vec overload.

    Exactly one of ``output_size`` / ``scale_factors`` is provided. Returns a
    tuple ``(sizes, scales)`` of equal length over the spatial dims.
    """
    if output_size is not None:
        return list(output_size), [None] * len(in_spatial)
    sizes = [int(d * s) for d, s in zip(in_spatial, scale_factors, strict=True)]
    return sizes, list(scale_factors)


# --- upsample / interpolate: forward + backward ---
# Thin wrappers over _interpolation_maps.py (shared with the eager path).


@register_decomposition([aten.upsample_nearest1d.default])
def upsample_nearest1d_decomposition(self, output_size, scales=None):
    """Decompose one-dimensional nearest-neighbor upsampling into index gathering.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output length.
        scales (float | None, optional): Optional explicit scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Nearest-neighbor resampled tensor.
    """
    return interpolation_maps.nearest_forward(
        self, output_size, [scales], exact=False, short_circuit=False
    )


@register_decomposition([aten.upsample_nearest1d.vec])
def upsample_nearest1d_vec_decomposition(input, output_size, scale_factors):
    """Decompose vector-form one-dimensional nearest-neighbor upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested output length; when non-``None``,
            this takes precedence over ``scale_factors``.
        scale_factors (Sequence[float] | None): Scale used to derive the output length
            when ``output_size`` is ``None``.

    Returns:
        torch.Tensor: Nearest-neighbor resampled tensor.

    Note:
        A scale-derived length is computed as ``int(input_length * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-1:], output_size, scale_factors)
    return upsample_nearest1d_decomposition(input, sizes, scales[0])


@register_decomposition([aten._upsample_nearest_exact1d.default])
def upsample_nearest_exact1d_decomposition(self, output_size, scales=None):
    """Decompose exact one-dimensional nearest-neighbor upsampling into index gathering.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output length.
        scales (float | None, optional): Optional explicit scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Tensor resampled with exact-nearest source coordinates.
    """
    return interpolation_maps.nearest_forward(
        self, output_size, [scales], exact=True, short_circuit=False
    )


@register_decomposition([aten._upsample_nearest_exact1d.vec])
def upsample_nearest_exact1d_vec_decomposition(input, output_size, scale_factors):
    """Decompose vector-form exact one-dimensional nearest-neighbor upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested output length; when non-``None``,
            this takes precedence over ``scale_factors``.
        scale_factors (Sequence[float] | None): Scale used to derive the output length
            when ``output_size`` is ``None``.

    Returns:
        torch.Tensor: Tensor resampled with exact-nearest source coordinates.

    Note:
        A scale-derived length is computed as ``int(input_length * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-1:], output_size, scale_factors)
    return upsample_nearest_exact1d_decomposition(input, sizes, scales[0])


@register_decomposition([aten.upsample_nearest2d.default])
def upsample_nearest2d_decomposition(self, output_size, scales_h=None, scales_w=None):
    """Decompose two-dimensional nearest-neighbor upsampling into separable gathers.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output height and width.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Nearest-neighbor resampled tensor.
    """
    return interpolation_maps.nearest_forward(
        self, output_size, [scales_h, scales_w], exact=False, short_circuit=True
    )


@register_decomposition([aten.upsample_nearest2d.vec])
def upsample_nearest2d_vec_decomposition(input, output_size, scale_factors):
    """Decompose vector-form two-dimensional nearest-neighbor upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested height and width; when non-``None``,
            these take precedence over ``scale_factors``.
        scale_factors (Sequence[float] | None): Per-dimension scales used to derive the
            output size when ``output_size`` is ``None``.

    Returns:
        torch.Tensor: Nearest-neighbor resampled tensor.

    Note:
        Each scale-derived extent is computed as ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-2:], output_size, scale_factors)
    return upsample_nearest2d_decomposition(input, sizes, scales[0], scales[1])


@register_decomposition([aten._upsample_nearest_exact2d.default])
def upsample_nearest_exact2d_decomposition(self, output_size, scales_h=None, scales_w=None):
    """Decompose exact two-dimensional nearest-neighbor upsampling into separable gathers.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output height and width.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Tensor resampled with exact-nearest source coordinates.
    """
    return interpolation_maps.nearest_forward(
        self, output_size, [scales_h, scales_w], exact=True, short_circuit=False
    )


@register_decomposition([aten._upsample_nearest_exact2d.vec])
def upsample_nearest_exact2d_vec_decomposition(input, output_size, scale_factors):
    """Decompose vector-form exact two-dimensional nearest-neighbor upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested height and width; when non-``None``,
            these take precedence over ``scale_factors``.
        scale_factors (Sequence[float] | None): Per-dimension scales used to derive the
            output size when ``output_size`` is ``None``.

    Returns:
        torch.Tensor: Tensor resampled with exact-nearest source coordinates.

    Note:
        Each scale-derived extent is computed as ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-2:], output_size, scale_factors)
    return upsample_nearest_exact2d_decomposition(input, sizes, scales[0], scales[1])


@register_decomposition([aten.upsample_linear1d.default])
def upsample_linear1d_decomposition(self, output_size, align_corners, scales=None):
    """Decompose one-dimensional linear upsampling into two-tap interpolation.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output length.
        align_corners (bool): Whether input and output corner points align.
        scales (float | None, optional): Optional explicit scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Linearly resampled tensor.
    """
    return interpolation_maps.bimode_forward(
        self, output_size, align_corners, [scales], cubic=False
    )


@register_decomposition([aten.upsample_linear1d.vec])
def upsample_linear1d_vec_decomposition(input, output_size, align_corners, scale_factors):
    """Decompose vector-form one-dimensional linear upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested output length; when non-``None``,
            this takes precedence over ``scale_factors``.
        align_corners (bool): Whether input and output corner points align.
        scale_factors (Sequence[float] | None): Scale used to derive the output length
            when ``output_size`` is ``None``.

    Returns:
        torch.Tensor: Linearly resampled tensor.

    Note:
        A scale-derived length is computed as ``int(input_length * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-1:], output_size, scale_factors)
    return upsample_linear1d_decomposition(input, sizes, align_corners, scales[0])


@register_decomposition([aten.upsample_bilinear2d.default])
def upsample_bilinear2d_decomposition(
    self, output_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose two-dimensional bilinear upsampling into separable two-tap interpolation.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output height and width.
        align_corners (bool): Whether input and output corner points align.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Bilinearly resampled tensor.
    """
    return interpolation_maps.bimode_forward(
        self, output_size, align_corners, [scales_h, scales_w], cubic=False
    )


@register_decomposition([aten.upsample_bilinear2d.vec])
def upsample_bilinear2d_vec_decomposition(input, output_size, align_corners, scale_factors):
    """Decompose vector-form two-dimensional bilinear upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested height and width, or ``None`` when
            ``scale_factors`` supplies them.
        align_corners (bool): Whether input and output corner points align.
        scale_factors (Sequence[float] | None): Height and width scales, or ``None`` when
            ``output_size`` supplies the extents.

    Returns:
        torch.Tensor: Bilinearly resampled tensor.

    Note:
        Scale-derived extents use ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-2:], output_size, scale_factors)
    return upsample_bilinear2d_decomposition(input, sizes, align_corners, scales[0], scales[1])


@register_decomposition([aten.upsample_bicubic2d.default])
def upsample_bicubic2d_decomposition(
    self, output_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose two-dimensional bicubic upsampling into separable four-tap interpolation.

    Args:
        self (torch.Tensor): Input tensor.
        output_size (Sequence[int]): Requested output height and width.
        align_corners (bool): Whether input and output corner points align.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Bicubically resampled tensor.
    """
    return interpolation_maps.bimode_forward(
        self, output_size, align_corners, [scales_h, scales_w], cubic=True
    )


@register_decomposition([aten.upsample_bicubic2d.vec])
def upsample_bicubic2d_vec_decomposition(input, output_size, align_corners, scale_factors):
    """Decompose vector-form two-dimensional bicubic upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested height and width, or ``None`` when
            ``scale_factors`` supplies them.
        align_corners (bool): Whether input and output corner points align.
        scale_factors (Sequence[float] | None): Height and width scales, or ``None`` when
            ``output_size`` supplies the extents.

    Returns:
        torch.Tensor: Bicubically resampled tensor.

    Note:
        Scale-derived extents use ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-2:], output_size, scale_factors)
    return upsample_bicubic2d_decomposition(input, sizes, align_corners, scales[0], scales[1])


@register_decomposition([aten.upsample_nearest1d_backward.default])
def upsample_nearest1d_backward_decomposition(grad_output, output_size, input_size, scales=None):
    """Decompose one-dimensional nearest-neighbor backward into indexed gradient scatter.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output length.
        input_size (Sequence[int]): Full forward input shape.
        scales (float | None, optional): Optional forward scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    return interpolation_maps.nearest_backward(
        grad_output, output_size, input_size, [scales], exact=False
    )


@register_decomposition([aten._upsample_nearest_exact1d_backward.default])
def upsample_nearest_exact1d_backward_decomposition(
    grad_output, output_size, input_size, scales=None
):
    """Decompose exact one-dimensional nearest-neighbor backward into gradient scatter.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output length.
        input_size (Sequence[int]): Full forward input shape.
        scales (float | None, optional): Optional forward scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated with exact-nearest source coordinates.
    """
    return interpolation_maps.nearest_backward(
        grad_output, output_size, input_size, [scales], exact=True
    )


@register_decomposition([aten.upsample_nearest2d_backward.default])
def upsample_nearest2d_backward_decomposition(
    grad_output, output_size, input_size, scales_h=None, scales_w=None
):
    """Decompose two-dimensional nearest-neighbor backward into separable gradient scatters.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output height and width.
        input_size (Sequence[int]): Full forward input shape.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.
    """
    return interpolation_maps.nearest_backward(
        grad_output, output_size, input_size, [scales_h, scales_w], exact=False
    )


@register_decomposition([aten._upsample_nearest_exact2d_backward.default])
def upsample_nearest_exact2d_backward_decomposition(
    grad_output, output_size, input_size, scales_h=None, scales_w=None
):
    """Decompose exact two-dimensional nearest-neighbor backward into gradient scatters.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output height and width.
        input_size (Sequence[int]): Full forward input shape.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated with exact-nearest source coordinates.
    """
    return interpolation_maps.nearest_backward(
        grad_output, output_size, input_size, [scales_h, scales_w], exact=True
    )


@register_decomposition([aten.upsample_linear1d_backward.default])
def upsample_linear1d_backward_decomposition(
    grad_output, output_size, input_size, align_corners, scales=None
):
    """Decompose one-dimensional linear backward into weighted gradient scatter.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output length.
        input_size (Sequence[int]): Full forward input shape.
        align_corners (bool): Forward corner-alignment setting.
        scales (float | None, optional): Optional forward scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated with two-tap linear weights.
    """
    return interpolation_maps.bimode_backward(
        grad_output, output_size, input_size, align_corners, [scales], cubic=False
    )


@register_decomposition([aten.upsample_bilinear2d_backward.default])
def upsample_bilinear2d_backward_decomposition(
    grad_output, output_size, input_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose two-dimensional bilinear backward into weighted gradient scatters.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output height and width.
        input_size (Sequence[int]): Full forward input shape.
        align_corners (bool): Forward corner-alignment setting.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated with separable two-tap weights.
    """
    return interpolation_maps.bimode_backward(
        grad_output, output_size, input_size, align_corners, [scales_h, scales_w], cubic=False
    )


@register_decomposition([aten.upsample_bicubic2d_backward.default])
def upsample_bicubic2d_backward_decomposition(
    grad_output, output_size, input_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose two-dimensional bicubic backward into weighted gradient scatters.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output height and width.
        input_size (Sequence[int]): Full forward input shape.
        align_corners (bool): Forward corner-alignment setting.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated with separable four-tap weights.
    """
    return interpolation_maps.bimode_backward(
        grad_output, output_size, input_size, align_corners, [scales_h, scales_w], cubic=True
    )


_UPSAMPLE_FORWARD_PACKETS = (
    aten.upsample_nearest1d,
    aten.upsample_nearest2d,
    aten._upsample_nearest_exact1d,
    aten._upsample_nearest_exact2d,
    aten.upsample_linear1d,
    aten.upsample_bilinear2d,
    aten.upsample_bicubic2d,
    aten.upsample_trilinear3d,
)


def _release_upsample_builtin_python_decompositions():
    """Stop PyTorch's own upsample decompositions from shadowing ours.

    PyTorch publishes these decompositions both in the global decomposition table
    (which a backend table overrides) and as ``py_impl(Autograd)`` /
    ``py_impl(CompositeImplicitAutograd)`` kernels on the op. AOTAutograd traces
    under ``enable_python_dispatcher()``, where those kernels resolve above
    ``__torch_dispatch__`` (the only place the decomposition table is consulted),
    so the registrations above are dead until these keys are removed.

    We pop rather than repoint: popping restores the C++ CompositeImplicitAutograd
    route (``.vec`` -> ``.default`` -> our decomposition), leaves PyTorch's global
    table intact for other backends, and keeps ``Meta`` for fake-tensor tracing.
    ``make_fx`` runs without the python dispatcher and so will not reveal the
    shadowing; only a real compile does. Pinned by ``TestDecompositionRouting``.
    """
    from torch._C import DispatchKey

    shadowing_keys = (DispatchKey.Autograd, DispatchKey.CompositeImplicitAutograd)
    for packet in _UPSAMPLE_FORWARD_PACKETS:
        for overload_name in packet.overloads():
            overload = getattr(packet, overload_name)
            popped = False
            for key in shadowing_keys:
                if key in overload.py_kernels:
                    del overload.py_kernels[key]
                    popped = True
            if popped:
                overload._dispatch_cache.clear()


_release_upsample_builtin_python_decompositions()


def _trilinear_resample_matrix(in_size, out_size, scale, align_corners, device, dtype):
    """Per-axis linear resample matrix; identity when the axis size is unchanged.

    aten copies an unchanged axis and ignores its scale. Identity reproduces that
    copy, so a passed-but-ignored scale cannot perturb the result.
    """
    if in_size == out_size:
        return torch.eye(in_size, device=device, dtype=dtype)
    return _linear_resample_matrix(in_size, out_size, scale, align_corners, False, device, dtype)


@register_decomposition([aten.upsample_trilinear3d.default])
def upsample_trilinear3d_decomposition(
    self, output_size, align_corners, scales_d=None, scales_h=None, scales_w=None
):
    """Decompose three-dimensional trilinear upsampling into separable matrix products.

    Args:
        self (torch.Tensor): Input of shape ``(N, C, D, H, W)``.
        output_size (Sequence[int]): Requested output depth, height, and width.
        align_corners (bool): Whether input and output corner points align.
        scales_d (float | None, optional): Optional depth scale. Defaults to ``None``.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Resampled tensor of shape ``(N, C, *output_size)``.

    Note:
        The implementation builds one linear resampling matrix per spatial dimension.
    """
    od, oh, ow = output_size
    in_d, in_h, in_w = self.shape[-3:]
    wd = _trilinear_resample_matrix(in_d, od, scales_d, align_corners, self.device, self.dtype)
    wh = _trilinear_resample_matrix(in_h, oh, scales_h, align_corners, self.device, self.dtype)
    ww = _trilinear_resample_matrix(in_w, ow, scales_w, align_corners, self.device, self.dtype)
    # input dims p,q,r -> output d,h,w; n,m are batch/channel
    return torch.einsum("dp,hq,wr,nmpqr->nmdhw", wd, wh, ww, self)


@register_decomposition([aten.upsample_trilinear3d.vec])
def upsample_trilinear3d_vec_decomposition(input, output_size, align_corners, scale_factors):
    """Decompose vector-form three-dimensional trilinear upsampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested depth, height, and width, or ``None``
            when ``scale_factors`` supplies them.
        align_corners (bool): Whether input and output corner points align.
        scale_factors (Sequence[float] | None): Depth, height, and width scales, or ``None``
            when ``output_size`` supplies the extents.

    Returns:
        torch.Tensor: Trilinearly resampled tensor.

    Note:
        Scale-derived extents use ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-3:], output_size, scale_factors)
    return upsample_trilinear3d_decomposition(input, sizes, align_corners, *scales)


@register_decomposition([aten.upsample_trilinear3d_backward.default])
def upsample_trilinear3d_backward_decomposition(
    grad_output, output_size, input_size, align_corners, scales_d=None, scales_h=None, scales_w=None
):
    """Compute trilinear upsampling gradients with transposed resampling matrices.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Forward output depth, height, and width.
        input_size (Sequence[int]): Forward input shape.
        align_corners (bool): Whether forward input and output corners align.
        scales_d (float | None, optional): Optional forward depth scale. Defaults to ``None``.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated into the forward input shape.
    """
    od, oh, ow = output_size
    in_d, in_h, in_w = input_size[-3:]
    dtype, device = grad_output.dtype, grad_output.device
    wd = _trilinear_resample_matrix(in_d, od, scales_d, align_corners, device, dtype)
    wh = _trilinear_resample_matrix(in_h, oh, scales_h, align_corners, device, dtype)
    ww = _trilinear_resample_matrix(in_w, ow, scales_w, align_corners, device, dtype)
    return torch.einsum("dp,hq,wr,nmdhw->nmpqr", wd, wh, ww, grad_output)


@register_decomposition([aten._upsample_bilinear2d_aa.default])
def upsample_bilinear2d_aa_decomposition(
    self, output_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose anti-aliased bilinear resampling into separable matrix products.

    Args:
        self (torch.Tensor): Input of shape ``(N, C, H, W)``.
        output_size (Sequence[int]): Requested output height and width.
        align_corners (bool): Whether input and output corner points align.
        scales_h (float | None, optional): Optional height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Resampled tensor of shape ``(N, C, *output_size)``.

    Note:
        Downsampling widens the triangular filters. Float16 and bfloat16 inputs
        accumulate in float32 and narrow at the output. Uint8 inputs are rounded
        into range after the width pass before the height pass. With corner alignment,
        the weights reproduce ATen's position-degenerate anti-aliased behavior.
    """
    oh, ow = output_size
    in_h, in_w = self.shape[-2:]
    acc = interpolation_maps.resample_dtype(self)
    wh = _linear_resample_matrix(in_h, oh, scales_h, align_corners, True, self.device, acc)
    ww = _linear_resample_matrix(in_w, ow, scales_w, align_corners, True, self.device, acc)
    result = self if self.dtype == acc else self.to(acc)
    result = torch.einsum("ncij,wj->nciw", result, ww)  # width (innermost) first
    if not self.is_floating_point():
        result = interpolation_maps.round_into_range(result, self.dtype)
    result = torch.einsum("oi,nciw->ncow", wh, result)
    return interpolation_maps.to_result_dtype(result, self.dtype)


@register_decomposition([aten._upsample_bilinear2d_aa.vec])
def upsample_bilinear2d_aa_vec_decomposition(input, output_size, align_corners, scale_factors):
    """Decompose vector-form anti-aliased bilinear resampling.

    Args:
        input (torch.Tensor): Input tensor.
        output_size (Sequence[int] | None): Requested height and width, or ``None`` when
            ``scale_factors`` supplies them.
        align_corners (bool): Whether input and output corner points align.
        scale_factors (Sequence[float] | None): Height and width scales, or ``None`` when
            ``output_size`` supplies the extents.

    Returns:
        torch.Tensor: Anti-aliased bilinearly resampled tensor.

    Note:
        Scale-derived extents use ``int(input_extent * scale)``.
    """
    sizes, scales = _resolve_vec_sizes(input.shape[-2:], output_size, scale_factors)
    return upsample_bilinear2d_aa_decomposition(input, sizes, align_corners, scales[0], scales[1])


@register_decomposition([aten._upsample_bilinear2d_aa_backward.default])
def upsample_bilinear2d_aa_backward_decomposition(
    grad_output, output_size, input_size, align_corners, scales_h=None, scales_w=None
):
    """Decompose anti-aliased bilinear backward with transposed resampling matrices.

    Args:
        grad_output (torch.Tensor): Gradient of the resampled output.
        output_size (Sequence[int]): Unused schema argument; output extents come from
            ``grad_output``.
        input_size (Sequence[int]): Forward input shape whose height and width set the
            destination spatial extents.
        align_corners (bool): Forward corner-alignment setting.
        scales_h (float | None, optional): Optional forward height scale. Defaults to ``None``.
        scales_w (float | None, optional): Optional forward width scale. Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient accumulated into the input shape.

    Note:
        The backward products use the transposes of the widened forward filters.
        Float16 and bfloat16 gradients accumulate in float32 and narrow once.
    """
    N, C, H, W = input_size
    oh, ow = grad_output.shape[-2:]
    acc = interpolation_maps.resample_dtype(grad_output)
    wh = _linear_resample_matrix(H, oh, scales_h, align_corners, True, grad_output.device, acc)
    ww = _linear_resample_matrix(W, ow, scales_w, align_corners, True, grad_output.device, acc)
    grad = grad_output if grad_output.dtype == acc else grad_output.to(acc)
    result = torch.einsum("oi,ncow,wj->ncij", wh, grad, ww)
    return interpolation_maps.to_result_dtype(result, grad_output.dtype)


# im2col / col2im (F.unfold / F.fold). Thin wrappers over _im2col_maps.py, which
# the eager path also calls. col2im replaces PyTorch's builtin decomposition,
# which mismatched on Neuron (NCF-486).


@register_decomposition([aten.im2col.default])
def im2col_decomposition(self, kernel_size, dilation, padding, stride):
    """Decompose ``im2col`` into block reshaping or indexed gathering.

    Args:
        self (torch.Tensor): Batched or unbatched image tensor.
        kernel_size (Sequence[int]): Two-dimensional kernel size.
        dilation (Sequence[int]): Two-dimensional kernel dilation.
        padding (Sequence[int]): Two-dimensional input padding.
        stride (Sequence[int]): Two-dimensional block stride.

    Returns:
        torch.Tensor: Sliding image blocks arranged as columns.

    Note:
        Nonoverlapping unit-dilation tiles use a reshape-and-permute path. Other
        configurations gather from a flattened padded image.
    """
    return im2col_maps.im2col_forward(self, kernel_size, dilation, padding, stride)


@register_decomposition([aten.col2im.default])
def col2im_decomposition(self, output_size, kernel_size, dilation, padding, stride):
    """Decompose ``col2im`` into indexed accumulation of image blocks.

    Args:
        self (torch.Tensor): Batched or unbatched columns tensor.
        output_size (Sequence[int]): Two-dimensional output image size.
        kernel_size (Sequence[int]): Two-dimensional kernel size.
        dilation (Sequence[int]): Two-dimensional kernel dilation.
        padding (Sequence[int]): Two-dimensional output padding.
        stride (Sequence[int]): Two-dimensional block stride.

    Returns:
        torch.Tensor: Reconstructed image with overlapping blocks summed.

    Note:
        The implementation accumulates through an axis-zero index addition.
    """
    return im2col_maps.col2im_forward(self, output_size, kernel_size, dilation, padding, stride)


# ── _trilinear — 3-input tensor contraction used by nn.Bilinear ──────────
@register_decomposition([aten._trilinear.default])
def _trilinear_decomp(i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim=1):
    """Decompose ``_trilinear`` into unsqueeze + broadcast multiply + sum + squeeze.

    ``_trilinear`` (used internally by ``torch.nn.Bilinear`` with three inputs)
    inserts size-1 dims at each ``expand{1,2,3}`` position of the
    corresponding input, then computes the elementwise product ``i1 * i2 * i3``
    and reduces over the ``sumdim`` axes. See ``aten/src/ATen/native/Linear.cpp``.

    ``unroll_dim`` is a CUDA-kernel-only optimization hint and has no effect
    on the mathematical output; ignored here.
    """
    del unroll_dim
    # aten's reference iterates ``expand`` lists in ascending order because
    # each unsqueeze shifts higher dim indices right.
    for d in sorted(expand1):
        i1 = i1.unsqueeze(d)
    for d in sorted(expand2):
        i2 = i2.unsqueeze(d)
    for d in sorted(expand3):
        i3 = i3.unsqueeze(d)
    out = i1 * i2 * i3
    # Sum with keepdim so ``sumdim`` indices remain valid across iterations,
    # then squeeze from largest to smallest to keep indices consistent.
    for d in sumdim:
        out = out.sum(d, keepdim=True)
    for d in sorted(sumdim, reverse=True):
        out = out.squeeze(d)
    return out


@register_decomposition([aten._trilinear.out])
def _trilinear_out_decomp(i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim=1, *, out):
    """``.out`` variant — compute functional result, copy into ``out``."""
    result = _trilinear_decomp(i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim)
    out.copy_(result)
    return out


# --- grid_sampler_2d: nkilib kernel on trn2, else forward with one row gather ---
# PyTorch's decomposition reads each tap with an element gather of N * C * oH * oW scalars.
# The single gather computes the source index once for each output pixel. It reads all taps
# of a sample with one row gather (``index_select``) from a channels-last copy of the input.
_BUILTIN_GRID_SAMPLER_2D = get_decompositions([aten.grid_sampler_2d])[aten.grid_sampler_2d.default]
_GRID_QUAD_MAX_BYTES = 2 << 30  # the quad layout is not built past this
# The quad layout copies the input 4 times to save 3 gathered rows for each sample. This is
# faster only for narrow rows, and for inputs that are small against the number of samples.
# At an odd input width, neuronx-cc fuses the channels-last copy of the plain layout into the
# gather, which then reads element by element. The quad layout prevents this fusion.
_GRID_QUAD_ENTRIES_PER_SAMPLE = 3
_GRID_QUAD_MAX_ROW_BYTES = 512
_GRID_INT32_MAX = (1 << 31) - 1
# For inputs with more pixels than this, neuronx-cc compiles the single gather slowly, and
# PyTorch's decomposition compiles faster. 16-bit inputs also compile slower below this
# limit. They use the same limit, because the single gather is faster on each later call.
_GRID_SINGLE_GATHER_MAX_PIXELS = 1 << 22


def _grid_2d_source_index(coords, size, padding_mode, align_corners):
    """Map one normalized grid axis to source coordinates, as the built-in decomposition does.

    Zeros padding clamps to ``[-1, size]``: every tap of a coordinate outside the
    input then reads the zero border of the padded copy, so no per-tap mask is needed.

    Args:
        coords (torch.Tensor): Normalized coordinates of one axis.
        size (int): Input extent of that axis.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.

    Returns:
        torch.Tensor: Source coordinates.
    """
    mul = (size * 0.5 - 0.5) if align_corners else (size * 0.5)
    c = coords * mul + (size * 0.5 - 0.5)
    if padding_mode == 1:
        return torch.clamp(c, 0, size - 1)
    if padding_mode == 2:
        twice_low, twice_high = (0, 2 * (size - 1)) if align_corners else (-1, 2 * size - 1)
        if twice_low == twice_high:
            return torch.zeros_like(c)
        low = twice_low / 2
        span = (twice_high - twice_low) / 2
        shifted = (c - low).abs()
        extra = torch.fmod(shifted, span)
        # flip parity in float: no integer cast, whatever the number of flips
        even = torch.fmod((shifted / span).floor(), 2.0) == 0
        c = torch.where(even, extra + low, span + low - extra)
        return torch.clamp(c, 0, size - 1)
    return torch.clamp(c, -1, size)


def _grid_2d_rows(rows_per_batch, iy, ix, width):
    """Flat row of padded pixel ``(iy + 1, ix + 1)`` in each batch's ``rows_per_batch`` rows.

    The rows are int32, or int64 when the layout has more rows than int32 holds.

    Args:
        rows_per_batch (int): Rows of one batch in the flattened layout.
        iy (torch.Tensor): ``(N, P)`` whole-number row coordinates.
        ix (torch.Tensor): ``(N, P)`` whole-number column coordinates.
        width (int): Row length of the padded layout.

    Returns:
        torch.Tensor: ``(N, P)`` flat row indices.
    """
    n = iy.shape[0]
    index_dtype = torch.int32 if n * rows_per_batch <= _GRID_INT32_MAX else torch.int64
    row = (iy.to(index_dtype) + 1) * width + (ix.to(index_dtype) + 1)
    base = torch.arange(n, device=iy.device, dtype=index_dtype).view(n, 1) * rows_per_batch
    return row + base


def _grid_2d_quad_layout(padded):
    """The quad layout of a padded channels-last input: one row of ``4 C`` values per pixel.

    Row ``(n, y, x)`` holds ``p[y, x], p[y, x + 1], p[y + 1, x], p[y + 1, x + 1]``, the
    2 x 2 neighbourhood of padded pixel ``(y, x)``.

    Args:
        padded (torch.Tensor): ``(N, Hp, Wp, C)`` padded channels-last input.

    Returns:
        torch.Tensor: ``(N * (Hp - 1) * (Wp - 1), 4 C)`` rows.
    """
    n, hp, wp, c = padded.shape
    layout = torch.cat(
        [padded[:, :-1, :-1], padded[:, :-1, 1:], padded[:, 1:, :-1], padded[:, 1:, 1:]], dim=-1
    )
    return layout.reshape(n * (hp - 1) * (wp - 1), 4 * c)


def _grid_sampler_2d_single_gather(input, grid, interpolation_mode, padding_mode, align_corners):
    """Sample a 4D input with one row gather for all of the call's taps.

    Bilinear builds a quad layout whose entry ``(y, x)`` holds the 2 x 2 neighbourhood
    of padded pixel ``(y, x)``, ``4 C`` contiguous values, so a sample is one gathered
    row. Rows past 512 bytes at an even input width, an input large against the number
    of samples (the quad would cost more to build than it saves) or a quad past 2 GiB
    gather four rows of ``C`` per sample instead. Nearest gathers one row of ``C`` (the
    quad's, at an odd width with rows past 512 bytes). Bicubic uses the
    built-in decomposition. The coordinate and weight expressions are the built-in
    decomposition's, in float32 for 16-bit inputs; the taps are gathered in the input
    dtype.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest, ``2`` bicubic.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.

    Returns:
        torch.Tensor: Sampled tensor of shape ``(N, C, oH, oW)``.
    """
    torch._check(
        interpolation_mode in (0, 1, 2), lambda: f"Invalid interpolation mode {interpolation_mode}"
    )
    torch._check(padding_mode in (0, 1, 2), lambda: f"Invalid padding mode {padding_mode}")
    if interpolation_mode == 2:
        return _BUILTIN_GRID_SAMPLER_2D(
            input, grid, interpolation_mode, padding_mode, align_corners
        )
    N, C, H, W = input.shape
    _, oH, oW, two = grid.shape
    torch._check(two == 2, lambda: f"grid last dimension must be 2 (for x,y coords), got {two}")
    opmath = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
    g = grid.to(opmath).reshape(N, oH * oW, 2)
    ix = _grid_2d_source_index(g[..., 0], W, padding_mode, align_corners)
    iy = _grid_2d_source_index(g[..., 1], H, padding_mode, align_corners)
    samples = N * oH * oW
    # channels-last, one zero row and column before and two after: every clamped tap lands inside
    Hp, Wp = H + 3, W + 3
    padded = F.pad(input, (1, 2, 1, 2)).permute(0, 2, 3, 1)
    item = input.element_size()
    quad_rows = N * (Hp - 1) * (Wp - 1)
    if interpolation_mode == 1:
        fits = quad_rows * 4 * C * item <= _GRID_QUAD_MAX_BYTES
        if W % 2 == 1 and C * item > _GRID_QUAD_MAX_ROW_BYTES and fits:
            # the sample's value is the first C columns of its quad layout row
            layout = _grid_2d_quad_layout(padded)
            idx = _grid_2d_rows((Hp - 1) * (Wp - 1), iy.round(), ix.round(), Wp - 1)
            out = torch.index_select(layout, 0, idx.reshape(samples))[:, :C]
        else:
            idx = _grid_2d_rows(Hp * Wp, iy.round(), ix.round(), Wp).reshape(samples)
            out = torch.index_select(padded.reshape(N * Hp * Wp, C), 0, idx)
        return out.reshape(N, oH, oW, C).permute(0, 3, 1, 2).contiguous()
    ix_nw = ix.floor()
    iy_nw = iy.floor()
    ix_se = ix_nw + 1
    iy_se = iy_nw + 1
    # the built-in decomposition's weights, in tap order nw, ne, sw, se
    w_nw = (ix_se - ix) * (iy_se - iy)
    w_ne = (ix - ix_nw) * (iy_se - iy)
    w_sw = (ix_se - ix) * (iy - iy_nw)
    w_se = (ix - ix_nw) * (iy - iy_nw)
    quad = (
        (C * item <= _GRID_QUAD_MAX_ROW_BYTES or W % 2 == 1)
        and quad_rows <= _GRID_QUAD_ENTRIES_PER_SAMPLE * samples
        and quad_rows * 4 * C * item <= _GRID_QUAD_MAX_BYTES
    )
    if quad:
        layout = _grid_2d_quad_layout(padded)
        idx = _grid_2d_rows((Hp - 1) * (Wp - 1), iy_nw, ix_nw, Wp - 1).reshape(samples)
        taps = torch.index_select(layout, 0, idx).view(samples, 4, C)
    else:
        nw = _grid_2d_rows(Hp * Wp, iy_nw, ix_nw, Wp)
        idx = torch.stack([nw, nw + 1, nw + Wp, nw + Wp + 1], dim=-1).reshape(samples * 4)
        taps = torch.index_select(padded.reshape(N * Hp * Wp, C), 0, idx).view(samples, 4, C)
    taps = taps.to(opmath)
    out = (
        taps[:, 0] * w_nw.reshape(samples, 1)
        + taps[:, 1] * w_ne.reshape(samples, 1)
        + taps[:, 2] * w_sw.reshape(samples, 1)
        + taps[:, 3] * w_se.reshape(samples, 1)
    )
    return out.to(input.dtype).view(N, oH, oW, C).permute(0, 3, 1, 2).contiguous()


def _grid_sampler_2d(input, grid, interpolation_mode, padding_mode, align_corners):
    """Sample with nkilib's kernel where it applies, else with the single gather, or with the
    built-in decomposition for inputs past ``_GRID_SINGLE_GATHER_MAX_PIXELS``.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest, ``2`` bicubic.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.

    Returns:
        torch.Tensor: Sampled tensor of shape ``(N, C, oH, oW)``.
    """
    if grid_sample_nki_eligible(input, grid, interpolation_mode, padding_mode):
        try:
            return grid_sample_nki(input, grid, interpolation_mode, padding_mode, align_corners)
        except Exception as e:
            logger.debug("grid_sampler_2d NKI kernel call failed, using the decomposition: %s", e)
    n, _, h, w = input.shape
    if n * h * w > _GRID_SINGLE_GATHER_MAX_PIXELS:
        return _BUILTIN_GRID_SAMPLER_2D(
            input, grid, interpolation_mode, padding_mode, align_corners
        )
    return _grid_sampler_2d_single_gather(
        input, grid, interpolation_mode, padding_mode, align_corners
    )


@register_decomposition([aten.grid_sampler_2d.default])
def grid_sampler_2d_decomp(input, grid, interpolation_mode, padding_mode, align_corners):
    """Decompose two-dimensional grid sampling: nkilib's kernel on trn2, else one row gather.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest, ``2`` bicubic.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.

    Returns:
        torch.Tensor: Sampled tensor of shape ``(N, C, oH, oW)``.
    """
    return _grid_sampler_2d(input, grid, interpolation_mode, padding_mode, align_corners)


@register_decomposition([aten.grid_sampler_2d.out])
def grid_sampler_2d_out_decomp(
    input, grid, interpolation_mode, padding_mode, align_corners, *, out
):
    """Write decomposed two-dimensional grid sampling into an output tensor.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest, ``2`` bicubic.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.
        out (torch.Tensor): Destination tensor.

    Returns:
        torch.Tensor: ``out`` after copying the result.
    """
    out.copy_(_grid_sampler_2d(input, grid, interpolation_mode, padding_mode, align_corners))
    return out


# ── grid_sampler_3d — 3D variant of grid_sample ─────────────────────────
def _grid_sample_3d_impl(input, grid, interpolation_mode, padding_mode, align_corners):
    """Decompose 3D grid sampling.

    Mirrors PyTorch's built-in 2D decomposition (``_decomp/decompositions.py``
    ``_grid_sampler_2d``) with an extra spatial axis. Supports
    ``interpolation_mode=0`` (trilinear) and ``=1`` (nearest); bicubic (=2)
    is not defined for 3D input by aten itself, so we return ``NotImplemented``
    and let the caller fall back.

    Args:
        input: (N, C, D, H, W)
        grid : (N, oD, oH, oW, 3) — normalized (x, y, z) coords in [-1, 1]
        interpolation_mode: 0 = trilinear, 1 = nearest
        padding_mode:       0 = zeros, 1 = border, 2 = reflection
        align_corners: whether ±1 maps to voxel corners or centers

    Returns:
        (N, C, oD, oH, oW) resampled tensor.
    """
    if interpolation_mode not in (0, 1):
        return NotImplemented
    if padding_mode not in (0, 1, 2):
        return NotImplemented

    def unnormalize(coords, size):
        """Map normalized grid coordinates to source coordinates.

        Args:
            coords (torch.Tensor): Coordinates in the normalized grid space.
            size (int): Source extent for one spatial dimension.

        Returns:
            torch.Tensor: Source coordinates for the captured corner-alignment mode.
        """
        mul = (size * 0.5 - 0.5) if align_corners else (size * 0.5)
        ofs = size * 0.5 - 0.5
        return coords * mul + ofs

    def reflect(coords, twice_low, twice_high):
        """Reflect coordinates between two doubled boundary values.

        Args:
            coords (torch.Tensor): Source coordinates to reflect.
            twice_low (int): Twice the lower reflection boundary.
            twice_high (int): Twice the upper reflection boundary.

        Returns:
            torch.Tensor: Coordinates folded into the reflection interval.
        """
        if twice_low == twice_high:
            return torch.zeros_like(coords)
        coords_min = twice_low / 2
        coords_span = (twice_high - twice_low) / 2
        coords2 = (coords - coords_min).abs()
        extra = torch.fmod(coords2, coords_span)
        flips = (coords2 / coords_span).floor().to(dtype=torch.int8)
        return torch.where(flips & 1 == 0, extra + coords_min, coords_span + coords_min - extra)

    def compute_coordinates(coords, size):
        """Apply the captured grid-padding rule to source coordinates.

        Args:
            coords (torch.Tensor): Unnormalized source coordinates.
            size (int): Source extent for one spatial dimension.

        Returns:
            torch.Tensor: Unchanged, clamped, or reflected coordinates for zero, border,
                or reflection padding.
        """
        if padding_mode == 0:
            return coords
        if padding_mode == 1:
            return torch.clamp(coords, 0, size - 1)
        # Reflection
        if align_corners:
            coords_reflected = reflect(coords, 0, 2 * (size - 1))
        else:
            coords_reflected = reflect(coords, -1, 2 * size - 1)
        return torch.clamp(coords_reflected, 0, size - 1)

    def compute_source_index(coords, size):
        """Convert normalized grid coordinates to padded source indices.

        Args:
            coords (torch.Tensor): Coordinates in the normalized grid space.
            size (int): Source extent for one spatial dimension.

        Returns:
            torch.Tensor: Unnormalized coordinates after the captured padding transform.
        """
        return compute_coordinates(unnormalize(coords, size), size)

    N, C, iD, iH, iW = input.shape
    _, oD, oH, oW, three = grid.shape

    if three != 3:
        raise AssertionError(f"grid last dimension must be 3 (x, y, z) for 3D, got {three}")

    # Gather each corner with one 2D gather over [N*C, iD*iH*iW]. A 5D advanced
    # index lowers to costly HLO on neuronx-cc. A linear spatial index has no
    # channel axis, so it lowers to a simple 2D gather. Out-of-bounds corners map to 0.
    input_flat = input.reshape(N * C, iD * iH * iW)
    M = oD * oH * oW

    def in_bounds(xs, ys, zs):
        """Test whether three-dimensional source coordinates are in bounds.

        Args:
            xs (torch.Tensor): Width coordinates.
            ys (torch.Tensor): Height coordinates.
            zs (torch.Tensor): Depth coordinates.

        Returns:
            torch.Tensor: Boolean mask for coordinates inside the captured input shape.
        """
        return (xs >= 0) & (xs < iW) & (ys >= 0) & (ys < iH) & (zs >= 0) & (zs < iD)

    def summand(ix, iy, iz, w):
        """Gather and weight one corner of a three-dimensional interpolation window.

        Args:
            ix (torch.Tensor): Width coordinates.
            iy (torch.Tensor): Height coordinates.
            iz (torch.Tensor): Depth coordinates.
            w (torch.Tensor): Corner weights.

        Returns:
            torch.Tensor: Gathered input values multiplied by valid corner weights.
        """
        cond = in_bounds(ix, iy, iz)
        cz = torch.where(cond, iz.to(dtype=torch.int64), 0)
        cy = torch.where(cond, iy.to(dtype=torch.int64), 0)
        cx = torch.where(cond, ix.to(dtype=torch.int64), 0)
        lin = cz * (iH * iW) + cy * iW + cx
        index = lin.view(N, 1, M).expand(N, C, M).reshape(N * C, M)
        gathered = torch.gather(input_flat, 1, index).reshape(N, C, oD, oH, oW)
        return gathered * torch.where(cond, w, 0).view(N, 1, oD, oH, oW)

    x = grid[..., 0]
    y = grid[..., 1]
    z = grid[..., 2]

    if interpolation_mode == 0:  # Trilinear
        ix = compute_source_index(x, iW)
        iy = compute_source_index(y, iH)
        iz = compute_source_index(z, iD)

        ix0, iy0, iz0 = ix.floor(), iy.floor(), iz.floor()
        ix1, iy1, iz1 = ix0 + 1, iy0 + 1, iz0 + 1

        # Per-corner weights (trilinear interpolation).
        wx0, wx1 = ix1 - ix, ix - ix0
        wy0, wy1 = iy1 - iy, iy - iy0
        wz0, wz1 = iz1 - iz, iz - iz0

        # 8 corners
        corners = [
            (ix0, iy0, iz0, wx0 * wy0 * wz0),
            (ix1, iy0, iz0, wx1 * wy0 * wz0),
            (ix0, iy1, iz0, wx0 * wy1 * wz0),
            (ix1, iy1, iz0, wx1 * wy1 * wz0),
            (ix0, iy0, iz1, wx0 * wy0 * wz1),
            (ix1, iy0, iz1, wx1 * wy0 * wz1),
            (ix0, iy1, iz1, wx0 * wy1 * wz1),
            (ix1, iy1, iz1, wx1 * wy1 * wz1),
        ]
        result = summand(*corners[0])
        for c in corners[1:]:
            result = result + summand(*c)
        return result

    # interpolation_mode == 1, Nearest
    ix = compute_source_index(x, iW).round()
    iy = compute_source_index(y, iH).round()
    iz = compute_source_index(z, iD).round()
    return summand(ix, iy, iz, torch.ones_like(ix))


@register_decomposition([aten.grid_sampler_3d.default])
def grid_sampler_3d_decomp(input, grid, interpolation_mode, padding_mode, align_corners):
    """Decompose three-dimensional grid sampling into gather-based interpolation.

    Args:
        input (torch.Tensor): Input tensor of shape ``(N, C, D, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oD, oH, oW, 3)``.
        interpolation_mode (int): Zero for trilinear or one for nearest interpolation.
        padding_mode (int): ``0`` for zero, ``1`` for border, or ``2`` for reflection
            padding.
        align_corners (bool): Whether normalized endpoints map to voxel corners.

    Returns:
        torch.Tensor | NotImplemented: Resampled tensor, or ``NotImplemented`` for
            an unsupported interpolation or padding mode.

    Raises:
        AssertionError: If supported interpolation and padding modes are requested and the
            grid's final dimension is not three.
    """
    return _grid_sample_3d_impl(input, grid, interpolation_mode, padding_mode, align_corners)


@register_decomposition([aten.grid_sampler_3d.out])
def grid_sampler_3d_out_decomp(
    input, grid, interpolation_mode, padding_mode, align_corners, *, out
):
    """Write decomposed three-dimensional grid sampling into an output tensor.

    Args:
        input (torch.Tensor): Input tensor of shape ``(N, C, D, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oD, oH, oW, 3)``.
        interpolation_mode (int): Zero for trilinear or one for nearest interpolation.
        padding_mode (int): ``0`` for zero, ``1`` for border, or ``2`` for reflection
            padding.
        align_corners (bool): Whether normalized endpoints map to voxel corners.
        out (torch.Tensor): Destination tensor.

    Returns:
        torch.Tensor | NotImplemented: ``out`` after copying the result, or
            ``NotImplemented`` for an unsupported mode.

    Raises:
        AssertionError: If supported interpolation and padding modes are requested and the
            grid's final dimension is not three.
    """
    result = _grid_sample_3d_impl(input, grid, interpolation_mode, padding_mode, align_corners)
    if result is NotImplemented:
        return NotImplemented
    out.copy_(result)
    return out


# ── grid_sampler_{2,3}d_backward — analytic adjoint of the forward ───────
# grad_input scatter-adds the per-corner weighted grad_output; grad_grid sums
# the value-weighted coord-weight derivatives over C and scales by the coord
# transform gradient. The trace runs under torch.no_grad, so this vjp is analytic.
_GRID_CUBIC_A = -0.75


def _grid_unnorm_mul(size, align_corners):
    return (size * 0.5 - 0.5) if align_corners else (size * 0.5)


def _grid_unnormalize(coord, size, align_corners):
    return coord * _grid_unnorm_mul(size, align_corners) + (size * 0.5 - 0.5)


def _grid_clip_and_grad(coord, size):
    outside = (coord <= 0) | (coord >= (size - 1))
    clipped = torch.clamp(coord, 0, size - 1)
    gmult = torch.where(outside, torch.zeros_like(coord), torch.ones_like(coord))
    return clipped, gmult


def _grid_reflect_and_grad(coord, twice_low, twice_high):
    if twice_low == twice_high:
        return torch.zeros_like(coord), torch.zeros_like(coord)
    coords_min = twice_low / 2
    span = (twice_high - twice_low) / 2
    shifted = coord - coords_min
    sign = torch.where(shifted < 0, -torch.ones_like(coord), torch.ones_like(coord))
    shifted = shifted.abs()
    extra = torch.fmod(shifted, span)
    # floor before the int cast so neuronx-cc does not sample the wrong parity.
    flips = (shifted / span).floor()
    even = (flips.to(torch.int64) & 1) == 0
    reflected = torch.where(even, extra + coords_min, span - extra + coords_min)
    gmult = torch.where(even, sign, -sign)
    return reflected, gmult


def _grid_source_index_and_grad(coord, size, padding_mode, align_corners):
    mul = _grid_unnorm_mul(size, align_corners)
    unnorm = coord * mul + (size * 0.5 - 0.5)
    if padding_mode == 0:
        return unnorm, torch.full_like(unnorm, mul)
    if padding_mode == 1:
        clipped, gclip = _grid_clip_and_grad(unnorm, size)
        return clipped, mul * gclip
    if align_corners:
        reflected, grefl = _grid_reflect_and_grad(unnorm, 0, 2 * (size - 1))
    else:
        reflected, grefl = _grid_reflect_and_grad(unnorm, -1, 2 * size - 1)
    clipped, gclip = _grid_clip_and_grad(reflected, size)
    return clipped, mul * grefl * gclip


def _grid_compute_coordinates(coord, size, padding_mode, align_corners):
    if padding_mode == 0:
        return coord
    if padding_mode == 1:
        return torch.clamp(coord, 0, size - 1)
    if align_corners:
        reflected, _ = _grid_reflect_and_grad(coord, 0, 2 * (size - 1))
    else:
        reflected, _ = _grid_reflect_and_grad(coord, -1, 2 * size - 1)
    return torch.clamp(reflected, 0, size - 1)


def _grid_cubic_convolution1(x, a):
    return ((a + 2) * x - (a + 3)) * x * x + 1


def _grid_cubic_convolution2(x, a):
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a


def _grid_cubic_dconvolution1(x, a):
    return 3 * (a + 2) * x * x - 2 * (a + 3) * x


def _grid_cubic_dconvolution2(x, a):
    return 3 * a * x * x - 10 * a * x + 8 * a


def _grid_cubic_weights(t):
    A = _GRID_CUBIC_A
    return (
        _grid_cubic_convolution2(t + 1, A),
        _grid_cubic_convolution1(t, A),
        _grid_cubic_convolution1(1 - t, A),
        _grid_cubic_convolution2(2 - t, A),
    )


def _grid_cubic_weight_grads(t):
    A = _GRID_CUBIC_A
    return (
        _grid_cubic_dconvolution2(t + 1, A),
        _grid_cubic_dconvolution1(t, A),
        -_grid_cubic_dconvolution1(1 - t, A),
        -_grid_cubic_dconvolution2(2 - t, A),
    )


def _grid_sampler_2d_backward_impl(
    grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
):
    N, C, iH, iW = input.shape
    _, oH, oW, _ = grid.shape
    device = input.device
    x = grid[..., 0]
    y = grid[..., 1]
    N_idx = torch.arange(N, device=device).view(N, 1, 1, 1)
    C_idx = torch.arange(C, device=device).view(1, C, 1, 1)
    go = grad_output

    grad_input = input.new_zeros(input.shape) if output_mask[0] else None
    grad_grid = None

    def bcast_idx(coord, cond):
        """Broadcast valid spatial coordinates across channels.

        Args:
            coord (torch.Tensor): Spatial coordinates.
            cond (torch.Tensor): In-bounds mask.

        Returns:
            torch.Tensor: Int64 indices shaped ``(N, C, oH, oW)`` with invalid entries zeroed.
        """
        idx = torch.where(cond, coord, torch.zeros_like(coord)).to(torch.int64)
        return idx.view(N, 1, oH, oW).expand(N, C, oH, oW)

    def gather(cx, cy, cond):
        """Gather input values at valid two-dimensional coordinates.

        Args:
            cx (torch.Tensor): Width coordinates.
            cy (torch.Tensor): Height coordinates.
            cond (torch.Tensor): In-bounds mask.

        Returns:
            torch.Tensor: Gathered values with out-of-bounds positions zeroed.
        """
        val = input[N_idx, C_idx, bcast_idx(cy, cond), bcast_idx(cx, cond)]
        return torch.where(cond.view(N, 1, oH, oW), val, torch.zeros_like(val))

    if interpolation_mode == 1:  # nearest
        ix, _ = _grid_source_index_and_grad(x, iW, padding_mode, align_corners)
        iy, _ = _grid_source_index_and_grad(y, iH, padding_mode, align_corners)
        cx = ix.round()
        cy = iy.round()
        cond = (cx >= 0) & (cx < iW) & (cy >= 0) & (cy < iH)
        if output_mask[0]:
            contrib = torch.where(cond.view(N, 1, oH, oW), go, torch.zeros_like(go))
            grad_input = torch.index_put(
                grad_input, (N_idx, C_idx, bcast_idx(cy, cond), bcast_idx(cx, cond)), contrib, True
            )
        if output_mask[1]:
            grad_grid = grid.new_zeros(grid.shape)
        return grad_input, grad_grid

    if interpolation_mode == 0:  # bilinear
        ix, gix_mul = _grid_source_index_and_grad(x, iW, padding_mode, align_corners)
        iy, giy_mul = _grid_source_index_and_grad(y, iH, padding_mode, align_corners)
        ix0 = ix.floor()
        iy0 = iy.floor()
        fx = ix - ix0
        fy = iy - iy0
        gix = torch.zeros(N, oH, oW, device=device, dtype=input.dtype)
        giy = torch.zeros_like(gix)
        for bx in (0, 1):
            for by in (0, 1):
                cx = ix0 + bx
                cy = iy0 + by
                wx = (1 - fx) if bx == 0 else fx
                wy = (1 - fy) if by == 0 else fy
                sx = -1.0 if bx == 0 else 1.0
                sy = -1.0 if by == 0 else 1.0
                cond = (cx >= 0) & (cx < iW) & (cy >= 0) & (cy < iH)
                if output_mask[0]:
                    contrib = torch.where(
                        cond.view(N, 1, oH, oW),
                        go * (wx * wy).view(N, 1, oH, oW),
                        torch.zeros_like(go),
                    )
                    grad_input = torch.index_put(
                        grad_input,
                        (N_idx, C_idx, bcast_idx(cy, cond), bcast_idx(cx, cond)),
                        contrib,
                        True,
                    )
                if output_mask[1]:
                    val = gather(cx, cy, cond)
                    gix = gix + (go * val * (sx * wy).view(N, 1, oH, oW)).sum(1)
                    giy = giy + (go * val * (wx * sy).view(N, 1, oH, oW)).sum(1)
        if output_mask[1]:
            grad_grid = torch.stack([gix * gix_mul, giy * giy_mul], dim=-1)
        return grad_input, grad_grid

    # interpolation_mode == 2, bicubic
    ix = _grid_unnormalize(x, iW, align_corners)
    iy = _grid_unnormalize(y, iH, align_corners)
    ix0 = ix.floor()
    iy0 = iy.floor()
    tx = ix - ix0
    ty = iy - iy0
    wx = _grid_cubic_weights(tx)
    wy = _grid_cubic_weights(ty)
    dwx = _grid_cubic_weight_grads(tx)
    dwy = _grid_cubic_weight_grads(ty)
    gtx = torch.zeros(N, oH, oW, device=device, dtype=input.dtype)
    gty = torch.zeros_like(gtx)
    for i in range(4):
        for j in range(4):
            cx = _grid_compute_coordinates(ix0 + (i - 1), iW, padding_mode, align_corners)
            cy = _grid_compute_coordinates(iy0 + (j - 1), iH, padding_mode, align_corners)
            cond = (cx >= 0) & (cx < iW) & (cy >= 0) & (cy < iH)
            if output_mask[0]:
                w = (wx[i] * wy[j]).view(N, 1, oH, oW)
                contrib = torch.where(cond.view(N, 1, oH, oW), go * w, torch.zeros_like(go))
                grad_input = torch.index_put(
                    grad_input,
                    (N_idx, C_idx, bcast_idx(cy, cond), bcast_idx(cx, cond)),
                    contrib,
                    True,
                )
            if output_mask[1]:
                val = gather(cx, cy, cond)
                gtx = gtx + (go * val * (dwx[i] * wy[j]).view(N, 1, oH, oW)).sum(1)
                gty = gty + (go * val * (wx[i] * dwy[j]).view(N, 1, oH, oW)).sum(1)
    if output_mask[1]:
        grad_grid = torch.stack(
            [gtx * _grid_unnorm_mul(iW, align_corners), gty * _grid_unnorm_mul(iH, align_corners)],
            dim=-1,
        )
    return grad_input, grad_grid


@register_decomposition([aten.grid_sampler_2d_backward.default])
def grid_sampler_2d_backward_decomp(
    grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
):
    """Compute two-dimensional grid-sampler input and grid gradients.

    Args:
        grad_output (torch.Tensor): Gradient of the sampled output.
        input (torch.Tensor): Forward input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Forward normalized sampling grid.
        interpolation_mode (int): Nearest, bilinear, or bicubic mode identifier.
        padding_mode (int): Zero, border, or reflection padding identifier.
        align_corners (bool): Whether normalized endpoints map to input corners.
        output_mask (Sequence[bool]): Requested input and grid gradients.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None]: Input and grid gradients, each
            ``None`` when its output-mask entry is false.
    """
    return _grid_sampler_2d_backward_impl(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
    )


@register_decomposition([aten.grid_sampler_2d_backward.out])
def grid_sampler_2d_backward_out_decomp(
    grad_output,
    input,
    grid,
    interpolation_mode,
    padding_mode,
    align_corners,
    output_mask,
    *,
    out0,
    out1,
):
    """Write two-dimensional grid-sampler gradients into output tensors.

    Args:
        grad_output (torch.Tensor): Gradient of the sampled output.
        input (torch.Tensor): Forward input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Forward normalized sampling grid.
        interpolation_mode (int): Nearest, bilinear, or bicubic mode identifier.
        padding_mode (int): Zero, border, or reflection padding identifier.
        align_corners (bool): Whether normalized endpoints map to input corners.
        output_mask (Sequence[bool]): Requested input and grid gradients.
        out0 (torch.Tensor): Input-gradient destination.
        out1 (torch.Tensor): Grid-gradient destination.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``out0`` and ``out1`` after copying requested
            gradients; an unrequested destination is returned unchanged.
    """
    grad_input, grad_grid = _grid_sampler_2d_backward_impl(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
    )
    if grad_input is not None:
        out0.copy_(grad_input)
    if grad_grid is not None:
        out1.copy_(grad_grid)
    return out0, out1


def _grid_sampler_3d_backward_impl(
    grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
):
    """Analytic adjoint of the 3D grid sampler forward.

    Trilinear uses 8 corners (grads gix/giy/giz); nearest gives a zero grad_grid.
    aten does not define bicubic for 3D, so only modes 0 and 1 are handled.
    """
    N, C, iD, iH, iW = input.shape
    _, oD, oH, oW, _ = grid.shape
    device = input.device
    x = grid[..., 0]
    y = grid[..., 1]
    z = grid[..., 2]
    go = grad_output
    M = oD * oH * oW
    input_flat = input.reshape(N * C, iD * iH * iW)

    grad_input_flat = input.new_zeros(N * C, iD * iH * iW) if output_mask[0] else None
    grad_grid = None

    def lin_index(cx, cy, cz, cond):
        # [N*C, oD*oH*oW] linear spatial index for a 2D gather or scatter_add.
        # The index has no channel axis, so neuronx-cc avoids the 5D scatter
        # that triggers a compiler assertion. Out-of-bounds corners map to 0.
        """Build flattened valid voxel indices for each channel.

        Args:
            cx (torch.Tensor): Width coordinates.
            cy (torch.Tensor): Height coordinates.
            cz (torch.Tensor): Depth coordinates.
            cond (torch.Tensor): In-bounds mask.

        Returns:
            torch.Tensor: Int64 indices shaped ``(N * C, oD * oH * oW)`` with invalid entries
                mapped to zero.
        """
        cz_ = torch.where(cond, cz.to(torch.int64), 0)
        cy_ = torch.where(cond, cy.to(torch.int64), 0)
        cx_ = torch.where(cond, cx.to(torch.int64), 0)
        lin = cz_ * (iH * iW) + cy_ * iW + cx_
        return lin.view(N, 1, M).expand(N, C, M).reshape(N * C, M)

    def gather(cx, cy, cz, cond):
        """Gather input values at valid three-dimensional coordinates.

        Args:
            cx (torch.Tensor): Width coordinates.
            cy (torch.Tensor): Height coordinates.
            cz (torch.Tensor): Depth coordinates.
            cond (torch.Tensor): In-bounds mask.

        Returns:
            torch.Tensor: Gathered values with out-of-bounds positions zeroed.
        """
        val = torch.gather(input_flat, 1, lin_index(cx, cy, cz, cond)).reshape(N, C, oD, oH, oW)
        return torch.where(cond.view(N, 1, oD, oH, oW), val, torch.zeros_like(val))

    if interpolation_mode == 1:  # nearest
        ix, _ = _grid_source_index_and_grad(x, iW, padding_mode, align_corners)
        iy, _ = _grid_source_index_and_grad(y, iH, padding_mode, align_corners)
        iz, _ = _grid_source_index_and_grad(z, iD, padding_mode, align_corners)
        cx = ix.round()
        cy = iy.round()
        cz = iz.round()
        cond = (cx >= 0) & (cx < iW) & (cy >= 0) & (cy < iH) & (cz >= 0) & (cz < iD)
        if output_mask[0]:
            contrib = torch.where(cond.view(N, 1, oD, oH, oW), go, torch.zeros_like(go))
            grad_input_flat = torch.scatter_add(
                grad_input_flat, 1, lin_index(cx, cy, cz, cond), contrib.reshape(N * C, M)
            )
        if output_mask[1]:
            grad_grid = grid.new_zeros(grid.shape)
        grad_input = grad_input_flat.reshape(N, C, iD, iH, iW) if output_mask[0] else None
        return grad_input, grad_grid

    # interpolation_mode == 0, trilinear
    ix, gix_mul = _grid_source_index_and_grad(x, iW, padding_mode, align_corners)
    iy, giy_mul = _grid_source_index_and_grad(y, iH, padding_mode, align_corners)
    iz, giz_mul = _grid_source_index_and_grad(z, iD, padding_mode, align_corners)
    ix0 = ix.floor()
    iy0 = iy.floor()
    iz0 = iz.floor()
    fx = ix - ix0
    fy = iy - iy0
    fz = iz - iz0
    gix = torch.zeros(N, oD, oH, oW, device=device, dtype=input.dtype)
    giy = torch.zeros_like(gix)
    giz = torch.zeros_like(gix)
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                cx = ix0 + bx
                cy = iy0 + by
                cz = iz0 + bz
                wx = (1 - fx) if bx == 0 else fx
                wy = (1 - fy) if by == 0 else fy
                wz = (1 - fz) if bz == 0 else fz
                sx = -1.0 if bx == 0 else 1.0
                sy = -1.0 if by == 0 else 1.0
                sz = -1.0 if bz == 0 else 1.0
                cond = (cx >= 0) & (cx < iW) & (cy >= 0) & (cy < iH) & (cz >= 0) & (cz < iD)
                if output_mask[0]:
                    contrib = torch.where(
                        cond.view(N, 1, oD, oH, oW),
                        go * (wx * wy * wz).view(N, 1, oD, oH, oW),
                        torch.zeros_like(go),
                    )
                    grad_input_flat = torch.scatter_add(
                        grad_input_flat, 1, lin_index(cx, cy, cz, cond), contrib.reshape(N * C, M)
                    )
                if output_mask[1]:
                    val = gather(cx, cy, cz, cond)
                    gix = gix + (go * val * (sx * wy * wz).view(N, 1, oD, oH, oW)).sum(1)
                    giy = giy + (go * val * (wx * sy * wz).view(N, 1, oD, oH, oW)).sum(1)
                    giz = giz + (go * val * (wx * wy * sz).view(N, 1, oD, oH, oW)).sum(1)
    grad_input = grad_input_flat.reshape(N, C, iD, iH, iW) if output_mask[0] else None
    if output_mask[1]:
        grad_grid = torch.stack([gix * gix_mul, giy * giy_mul, giz * giz_mul], dim=-1)
    return grad_input, grad_grid


@register_decomposition([aten.grid_sampler_3d_backward.default])
def grid_sampler_3d_backward_decomp(
    grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
):
    """Compute three-dimensional grid-sampler input and grid gradients.

    Args:
        grad_output (torch.Tensor): Gradient of the sampled output.
        input (torch.Tensor): Forward input of shape ``(N, C, D, H, W)``.
        grid (torch.Tensor): Forward normalized sampling grid.
        interpolation_mode (int): Nearest or trilinear mode identifier.
        padding_mode (int): Zero, border, or reflection padding identifier.
        align_corners (bool): Whether normalized endpoints map to input corners.
        output_mask (Sequence[bool]): Requested input and grid gradients.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None]: Input and grid gradients, each
            ``None`` when its output-mask entry is false.
    """
    return _grid_sampler_3d_backward_impl(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
    )


@register_decomposition([aten.grid_sampler_3d_backward.out])
def grid_sampler_3d_backward_out_decomp(
    grad_output,
    input,
    grid,
    interpolation_mode,
    padding_mode,
    align_corners,
    output_mask,
    *,
    out0,
    out1,
):
    """Write three-dimensional grid-sampler gradients into output tensors.

    Args:
        grad_output (torch.Tensor): Gradient of the sampled output.
        input (torch.Tensor): Forward input of shape ``(N, C, D, H, W)``.
        grid (torch.Tensor): Forward normalized sampling grid.
        interpolation_mode (int): Nearest or trilinear mode identifier.
        padding_mode (int): Zero, border, or reflection padding identifier.
        align_corners (bool): Whether normalized endpoints map to input corners.
        output_mask (Sequence[bool]): Requested input and grid gradients.
        out0 (torch.Tensor): Input-gradient destination.
        out1 (torch.Tensor): Grid-gradient destination.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``out0`` and ``out1`` after copying requested
            gradients; an unrequested destination is returned unchanged.
    """
    grad_input, grad_grid = _grid_sampler_3d_backward_impl(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask
    )
    if grad_input is not None:
        out0.copy_(grad_input)
    if grad_grid is not None:
        out1.copy_(grad_grid)
    return out0, out1


# ── _embedding_bag — bag-reduce embeddings by offsets ──────────────────
def _compute_offset2bag(offsets, num_bags, indices_len, device):
    """For each input index position, return which bag it belongs to.

    ``bag[i] = j`` such that ``offsets[j] <= i < offsets[j + 1]`` (with the
    virtual sentinel ``offsets[num_bags] = indices_len``). Implemented as
    ``count(offsets[:num_bags] <= i) - 1`` via broadcast + sum.
    """
    positions = torch.arange(indices_len, device=device, dtype=offsets.dtype)
    # (num_bags, indices_len) comparison.
    leading_offsets = offsets[:num_bags]
    mask = leading_offsets.unsqueeze(-1) <= positions.unsqueeze(0)
    bag = mask.sum(dim=0) - 1
    return torch.clamp(bag, 0, num_bags - 1)


def _embedding_bag_impl(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    """Shared body for the ``_embedding_bag.default`` / ``.out`` decompositions.

    Supports ``mode=0`` (sum), ``mode=1`` (mean), and ``mode=2`` (max).

    Returns ``(output, offset2bag, bag_size, max_indices)``:
      * ``output``: (num_bags, embedding_dim)
      * ``offset2bag``: (indices_len,) — bag index for each input position
      * ``bag_size``: (offsets_len,) — count of non-padded indices per bag. This
        matches the non-CPU meta: with ``include_last_offset`` the last slot is 0.
      * ``max_indices``: (num_bags, embedding_dim) weight-row index that
        provided the max for ``mode=2``; empty tensor otherwise

    Implementation note: several idioms below avoid Python-literal casts /
    redundant ``.to(...)`` calls. Dynamo captures those as ``_to_copy`` +
    ``detach_`` nodes, which AOT autograd's functionalization check rejects.
    """
    if mode not in (0, 1, 2):
        return NotImplemented
    _ = scale_grad_by_freq  # only affects backward
    _ = sparse  # sparse-gradient mode unused during forward

    embed_dim = weight.shape[1]
    indices_len = indices.shape[0]
    num_bags = offsets.shape[0] - (1 if include_last_offset else 0)

    if indices_len == 0:
        output = torch.zeros((num_bags, embed_dim), dtype=weight.dtype, device=weight.device)
        offset2bag = torch.zeros(0, dtype=indices.dtype, device=indices.device)
        bag_size = torch.zeros(offsets.shape[0], dtype=indices.dtype, device=indices.device)
        max_indices = (
            torch.zeros((num_bags, embed_dim), dtype=indices.dtype, device=indices.device)
            if mode == 2
            else indices.new_empty(0)
        )
        return output, offset2bag, bag_size, max_indices

    if include_last_offset:
        offsets_full = offsets
    else:
        # Append a sentinel so bag-size uses one uniform expression below.
        # ``new_full`` (not ``torch.tensor([literal])``) keeps the graph
        # functional — see impl note in the docstring.
        sentinel = offsets.new_full((1,), indices_len)
        offsets_full = torch.cat([offsets, sentinel])

    offset2bag = _compute_offset2bag(offsets_full, num_bags, indices_len, indices.device)

    # Raw count of positions per bag; overwritten below when padding_idx>=0.
    bag_size = offsets_full[1 : num_bags + 1] - offsets_full[:num_bags]

    # Use ``torch.embedding`` (already has a built-in decomp) rather than
    # ``weight[indices]``; the advanced-indexing path inserts an implicit
    # ``.long()`` cast on ``indices`` that turns into ``aten.detach_`` under
    # tracing. ``padding_idx=-1`` disables built-in masking — we handle it
    # ourselves below to also fix up ``bag_size``.
    emb = torch.embedding(weight, indices, padding_idx=-1)

    valid_mask = None  # (indices_len,) bool — set when padding_idx >= 0
    if padding_idx >= 0:
        valid_mask = indices != padding_idx
        bag_size = torch.zeros(num_bags, dtype=offsets.dtype, device=offsets.device)
        bag_size = bag_size.scatter_add(0, offset2bag, valid_mask.to(offsets.dtype))

    if mode == 2:
        bag_range = torch.arange(num_bags, device=offset2bag.device, dtype=offset2bag.dtype)
        per_bag_mask = offset2bag.unsqueeze(0) == bag_range.unsqueeze(-1)
        if valid_mask is not None:
            per_bag_mask = per_bag_mask & valid_mask.unsqueeze(0)
        neg_inf = torch.full(
            (), torch.finfo(weight.dtype).min, dtype=weight.dtype, device=weight.device
        )
        masked = torch.where(per_bag_mask.unsqueeze(-1), emb.unsqueeze(0), neg_inf)
        output = masked.amax(dim=1)
        argmax_pos = masked.argmax(dim=1)
        indices_i64 = indices.to(torch.int64)
        max_indices = indices_i64.index_select(0, argmax_pos.reshape(-1)).reshape(
            num_bags, embed_dim
        )
        empty_bag = (bag_size == 0).unsqueeze(-1)
        output = torch.where(empty_bag, torch.zeros_like(output), output)
        max_indices = torch.where(empty_bag, torch.zeros_like(max_indices), max_indices)
    else:
        if valid_mask is not None:
            emb = emb * valid_mask.to(emb.dtype).unsqueeze(-1)
        if per_sample_weights is not None:
            emb = emb * per_sample_weights.unsqueeze(-1).to(emb.dtype)
        # Accumulate fp16/bf16 bags in fp32 and round once, as the reference sum does.
        # A low-precision accumulator rounds each partial sum and can miss by 1 ulp.
        acc_dtype = (
            torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
        )
        if emb.dtype != acc_dtype:
            emb = emb.to(acc_dtype)
        output = torch.zeros((num_bags, embed_dim), dtype=acc_dtype, device=weight.device)
        idx_2d = offset2bag.unsqueeze(-1).expand(indices_len, embed_dim)
        output = output.scatter_add(0, idx_2d, emb)
        if mode == 1:
            denom = torch.clamp(bag_size, min=1).to(output.dtype).unsqueeze(-1)
            output = output / denom
        if output.dtype != weight.dtype:
            output = output.to(weight.dtype)
        max_indices = indices.new_empty(0)

    if include_last_offset:
        bag_size = torch.cat([bag_size, bag_size.new_zeros(1)])

    # Match ``indices`` integer width, but only cast when actually different
    # to avoid emitting a no-op ``_to_copy`` into the graph.
    if offset2bag.dtype != indices.dtype:
        offset2bag = offset2bag.to(indices.dtype)
    if bag_size.dtype != indices.dtype:
        bag_size = bag_size.to(indices.dtype)
    if max_indices.dtype != indices.dtype:
        max_indices = max_indices.to(indices.dtype)

    return output, offset2bag, bag_size, max_indices


@register_decomposition([aten._embedding_bag.default])
def _embedding_bag_decomp(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )


@register_decomposition([aten._embedding_bag.out])
def _embedding_bag_out_decomp(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
    *,
    out0,
    out1,
    out2,
    out3,
):
    result = _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
    if result is NotImplemented:
        return NotImplemented
    output, offset2bag, bag_size, max_indices = result
    out0.copy_(output)
    out1.copy_(offset2bag)
    out2.copy_(bag_size)
    # max_indices may be empty; only copy if the out buffer has matching numel.
    if out3.numel() == max_indices.numel():
        out3.copy_(max_indices)
    return out0, out1, out2, out3


@register_decomposition([aten._embedding_bag_forward_only.default])
def _embedding_bag_forward_only_decomp(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )


@register_decomposition([aten._embedding_bag_per_sample_weights_backward.default])
def _embedding_bag_per_sample_weights_backward_decomp(
    grad,
    weight,
    indices,
    offsets,
    offset2bag,
    mode,
    padding_idx=-1,
):
    """Gradient of _embedding_bag w.r.t. per_sample_weights (mode=sum only)."""
    if mode != 0:
        return NotImplemented
    if indices.shape[0] == 0:
        return torch.zeros(0, dtype=grad.dtype, device=grad.device)
    offset2bag = offset2bag.reshape(-1).to(torch.int64)
    if offset2bag.numel() == 0:
        offset2bag = _compute_offset2bag(offsets, grad.shape[0], indices.shape[0], indices.device)
    grad_per_index = grad.index_select(0, offset2bag)
    weight_rows = weight.index_select(0, indices.to(torch.int64))
    result = (grad_per_index * weight_rows).sum(dim=-1)
    if padding_idx is not None and padding_idx >= 0:
        # -1 is the aten "no padding" sentinel; only a real row must mask.
        result = torch.where(indices == padding_idx, torch.zeros_like(result), result)
    return result


@register_decomposition([aten._embedding_bag_backward])
def _embedding_bag_backward_decomp(
    grad,
    indices,
    offsets,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights=None,
    padding_idx=-1,
):
    """Weight gradient of ``_embedding_bag`` (dense, sum/mean/max); sparse falls through."""
    if sparse:
        return NotImplemented

    if indices.shape[0] == 0:
        return torch.zeros((num_weights, grad.shape[1]), dtype=grad.dtype, device=grad.device)

    # With include_last_offset, bag_size has one more slot than grad has bags.
    bag_size = bag_size[: grad.shape[0]]

    if mode == 2:
        grad_scatter = torch.where((bag_size == 0).unsqueeze(-1), torch.zeros_like(grad), grad)
        grad_weight = torch.zeros(
            (num_weights, grad.shape[1]), dtype=grad.dtype, device=grad.device
        )
        grad_weight = grad_weight.scatter_add(0, maximum_indices.to(torch.int64), grad_scatter)
        return grad_weight

    offset2bag = offset2bag.reshape(-1).to(torch.int64)
    if offset2bag.numel() == 0:
        offset2bag = _compute_offset2bag(offsets, grad.shape[0], indices.shape[0], indices.device)

    grad_per_index = grad.index_select(0, offset2bag)

    if mode == 1:
        denom = torch.clamp(bag_size, min=1).to(grad.dtype)
        grad_per_index = grad_per_index / denom.index_select(0, offset2bag).unsqueeze(-1)

    if per_sample_weights is not None:
        grad_per_index = grad_per_index * per_sample_weights.reshape(-1, 1).to(grad.dtype)

    return embedding_dense_backward_decomposition(
        grad_per_index, indices, num_weights, padding_idx, scale_grad_by_freq
    )


# ── multilabel_margin_loss_forward.output — cast is_target to correct dtype ─
# PyTorch's built-in decomposition for ``multilabel_margin_loss_forward``
# returns ``is_target`` cast to ``input.dtype`` (float), but the ``.output``
# out-variant expects it in ``target.dtype`` (typically ``int64``). Under
# fake-tensor tracing the safety check ("Attempting to cast from float to
# int64 ... not safe") fires. Overriding the ``.output`` overload with a
# decomp that runs the default and re-casts fixes the ``.output`` path
# without touching the ``.default`` path (which is already supported).
@register_decomposition([aten.multilabel_margin_loss_forward.output])
def multilabel_margin_loss_forward_output_decomp(input, target, reduction, *, output, is_target):
    """Write multilabel margin-loss results into their destination tensors.

    Args:
        input (torch.Tensor): Loss input tensor.
        target (torch.Tensor): Multilabel target tensor.
        reduction (int): Loss reduction mode.
        output (torch.Tensor): Destination for the loss result.
        is_target (torch.Tensor): Destination for the target-membership mask.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The mutated ``output`` and ``is_target``
            destination tensors.

    Note:
        The default decomposition creates ``is_target`` in the input dtype. This
        wrapper casts it to the destination dtype before the copy.
    """
    z, ist = aten.multilabel_margin_loss_forward.default(input, target, reduction)
    output.copy_(z)
    is_target.copy_(ist.to(is_target.dtype))
    return output, is_target


# Fake-tensor tracing consults ``torch._decomp.decomposition_table`` and
# ``py_kernels[Meta]`` BEFORE our per-backend table is applied, so registering
# on ``neuron_decompositions`` alone isn't enough — the buggy PyTorch decomp
# still fires during shape inference. Replace both entries here so fake-
# tensor dispatch also takes the corrected path.
decomp.decomposition_table[aten.multilabel_margin_loss_forward.output] = (
    multilabel_margin_loss_forward_output_decomp
)
aten.multilabel_margin_loss_forward.output.py_kernels[torch._C.DispatchKey.Meta] = (
    multilabel_margin_loss_forward_output_decomp
)
aten.multilabel_margin_loss_forward.output._dispatch_cache.clear()


# torch-mlir reduces a uint8 any/all bitwise, so it returns the value, not 0 or 1. It also
# rejects dim 0 and -1 on a rank-0 input, where the reduction does nothing.
def _any_all(reduce, self, dim=None, keepdim=False):
    rank0_dim = dim is not None and self.dim() == 0
    if self.dtype != torch.uint8 and not rank0_dim:
        return NotImplemented
    x = self != 0 if self.dtype == torch.uint8 else self
    out = reduce(x) if dim is None or rank0_dim else reduce(x, dim, keepdim)
    return out.to(torch.uint8) if self.dtype == torch.uint8 else out


@register_decomposition([aten.any.default])
def any_decomp(self):
    """Reduce a uint8 input through a bool ``!= 0`` mask."""
    return _any_all(torch.any, self)


@register_decomposition([aten.any.dim])
def any_dim_decomp(self, dim, keepdim=False):
    """Fix a uint8 input and a rank-0 input along ``dim``."""
    return _any_all(torch.any, self, dim, keepdim)


@register_decomposition([aten.all.default])
def all_decomp(self):
    """Reduce a uint8 input through a bool ``!= 0`` mask."""
    return _any_all(torch.all, self)


@register_decomposition([aten.all.dim])
def all_dim_decomp(self, dim, keepdim=False):
    """Fix a uint8 input and a rank-0 input along ``dim``."""
    return _any_all(torch.all, self, dim, keepdim)


# ── put / put_ — write source values at flat-indexed positions ──────────


def _put_impl(self, index, source, accumulate=False):
    """Functional core: return a copy of ``self`` with ``source`` written at
    the flat positions specified by ``index``.

    ``put`` treats ``self`` as flat and writes ``source[i]`` at
    ``self.flatten()[index[i]]``. With ``accumulate=True`` it uses += instead
    of assignment (undefined behaviour on repeated indices otherwise, per
    PyTorch docs).
    """
    flat_self = self.contiguous().reshape(-1)
    flat_index = index.reshape(-1).to(torch.int64)
    # put accepts negative indices. scatter does not, so wrap them first. An index out of
    # range fails at run time with an NRT error, not with the CPU IndexError.
    flat_index = torch.where(flat_index < 0, flat_index + flat_self.numel(), flat_index)
    flat_source = source.reshape(-1).to(flat_self.dtype)
    if accumulate:
        result = flat_self.scatter_add(0, flat_index, flat_source)
    else:
        result = flat_self.scatter(0, flat_index, flat_source)
    return result.reshape(self.shape)


@register_decomposition([aten.put.default])
def put_decomp(self, index, source, accumulate=False):
    """Write source values into a flat-indexed functional copy.

    Args:
        self (torch.Tensor): Input tensor to copy.
        index (torch.Tensor): Flat destination indices converted to int64.
        source (torch.Tensor): Flattened values converted to the input dtype.
        accumulate (bool, optional): Whether to add source values to current destinations
            instead of replacing them. Defaults to ``False``.

    Returns:
        torch.Tensor: Updated tensor with the original shape.

    Note:
        Repeated indices are summed when ``accumulate`` is true; when false, the
        winning source value is undefined.
    """
    return _put_impl(self, index, source, accumulate)


@register_decomposition([aten.put_.default])
def put_inplace_decomp(self, index, source, accumulate=False):
    """Write source values into a tensor in place through the functional helper.

    Args:
        self (torch.Tensor): Tensor to mutate.
        index (torch.Tensor): Flat destination indices converted to int64.
        source (torch.Tensor): Flattened values converted to the input dtype.
        accumulate (bool, optional): Whether to add source values to current destinations
            instead of replacing them. Defaults to ``False``.

    Returns:
        torch.Tensor: The mutated ``self`` tensor.

    Note:
        Repeated indices are summed when ``accumulate`` is true; when false, the
        winning source value is undefined.
    """
    self.copy_(_put_impl(self, index, source, accumulate))
    return self


# ── Factory ``.out`` variants: full_like / ones_like / zeros_like / new_full /
#    new_ones / new_zeros ─────────────────────────────────────────────────
# PyTorch's ``torch._subclasses.fake_impls.constructors()`` handler catches
# every factory op (including the ``.out`` variants) and injects
# ``device=meta`` into the kwargs before re-dispatching. The ``.default``
# variants declare a ``device`` kwarg in their schema, so the injection is
# harmless; the ``.out`` variants don't (they inherit device from ``out=``),
# so the extra kwarg fails schema validation during Dynamo FakeTensor
# propagation:
#
#     RuntimeError: aten::<op>() expected at most N argument(s) but received
#     N+1 argument(s). Declaration: aten::<op>.out(...)
#
# Because the bug lives inside FakeTensor's own dispatch, neither
# ``register_meta`` / ``py_kernels[Meta]`` nor ``register_decomposition``
# fixes it — the buggy handler runs before either kicks in. Overwriting
# ``fake_impls.op_implementations_dict`` with a routing wrapper that calls
# the ``.default`` variant (which ``constructors()`` handles correctly) and
# drops the ``out=`` kwarg is the workable path.
#
# We still register a decomposition on ``neuron_decompositions`` so that
# once the FakeTensor probe succeeds, AOT autograd lowers the ``.out`` call
# to a plain ``out.copy_(<functional_result>)`` sequence that the Neuron
# backend can compile end-to-end.


def _factory_out_decomp_full_like(self, fill_value, *, memory_format=None, out):
    result = torch.full_like(self, fill_value, memory_format=memory_format)
    return out.copy_(result)


def _factory_out_decomp_ones_like(self, *, memory_format=None, out):
    return out.copy_(torch.ones_like(self, memory_format=memory_format))


def _factory_out_decomp_zeros_like(self, *, memory_format=None, out):
    return out.copy_(torch.zeros_like(self, memory_format=memory_format))


def _factory_out_decomp_new_full(self, size, fill_value, *, out):
    return out.copy_(self.new_full(size, fill_value))


def _factory_out_decomp_new_ones(self, size, *, out):
    return out.copy_(self.new_ones(size))


def _factory_out_decomp_new_zeros(self, size, *, out):
    return out.copy_(self.new_zeros(size))


def _factory_out_fake_impl(fake_mode, func, self, *args, **kwargs):
    """FakeTensor op impl for factory ``.out`` overloads.

    Routes the ``.out`` call to the corresponding ``.default`` variant (whose
    ``constructors()`` dispatch is intact) and drops the ``out=`` kwarg —
    Dynamo needs only the returned FakeTensor's shape/dtype, and AOT
    autograd's decomposition (registered below on ``neuron_decompositions``)
    then rewrites ``.out`` to ``out.copy_(<default_result>)`` for lowering.
    Sidesteps the fake_impls.constructors() bug that unconditionally injects
    ``device=meta`` into kwargs the ``.out`` schema doesn't accept.
    """
    kwargs.pop("out", None)
    default_op = func.overloadpacket.default
    return default_op(self, *args, **kwargs)


from torch._subclasses import fake_impls as _fake_impls

for _op, _decomp_fn in (
    (aten.full_like.out, _factory_out_decomp_full_like),
    (aten.ones_like.out, _factory_out_decomp_ones_like),
    (aten.zeros_like.out, _factory_out_decomp_zeros_like),
    (aten.new_full.out, _factory_out_decomp_new_full),
    (aten.new_ones.out, _factory_out_decomp_new_ones),
    (aten.new_zeros.out, _factory_out_decomp_new_zeros),
):
    # 1. Fix FakeTensor propagation (Dynamo trace stage). Overwrite in place
    #    — ``register_op_impl`` refuses duplicates and the pre-existing entry
    #    routes to the buggy ``constructors()`` handler.
    _fake_impls.op_implementations_dict[_op] = _factory_out_fake_impl
    # 2. Provide AOT autograd with a decomposition that produces a lowerable
    #    ``.default + copy_`` sequence for the Neuron backend.
    neuron_decompositions[_op] = _decomp_fn


# ── _foreach_addc{div,mul}.Tensor / .Tensor_out / _.Tensor  ─────────────
# The ``.Tensor`` foreach overloads take a real ``scalars: Tensor`` argument
# whose meta kernel asserts ``scalars.device == cpu``. Under Dynamo
# FakeTensor propagation every input lives on ``meta``, so the assertion
# always fires:
#
#     RuntimeError: Expected scalars to be on CPU, got meta instead.
#
# The check belongs at kernel runtime, not at meta / FakeTensor time —
# ``scalars`` carries per-element scale metadata, not compute data — so this
# is an upstream PyTorch bug in the meta kernel.
#
# Fix: register FakeTensor op impls that construct outputs from the input
# tensor list (same shape/dtype) instead of dispatching to the buggy meta,
# and register decompositions that expand the vectorized call into per-index
# elementwise arithmetic (``self_i + scalars[i] * (t1_i / t2_i)`` /
# ``... * (t1_i * t2_i)``) so the Neuron backend can lower them.


def _foreach_addc_tensor_fake_impl(fake_mode, func, self, *args, **kwargs):
    """FakeTensor impl for ``_foreach_addc{div,mul}.Tensor`` overloads.

    Sidesteps the meta's ``scalars.device == cpu`` check by never calling
    into it. Output shape/dtype matches ``self`` element-wise; the
    ``.Tensor_out`` and ``_.Tensor`` mutating variants have a unit return
    type ``()``.
    """
    schema = func._schema
    if not schema.returns:
        return None
    if "out" in kwargs:
        return kwargs["out"]
    return [torch.empty_like(t) for t in self]


for _op in (
    aten._foreach_addcdiv.Tensor,
    aten._foreach_addcdiv.Tensor_out,
    aten._foreach_addcdiv_.Tensor,
    aten._foreach_addcmul.Tensor,
    aten._foreach_addcmul.Tensor_out,
    aten._foreach_addcmul_.Tensor,
):
    _fake_impls.op_implementations_dict[_op] = _foreach_addc_tensor_fake_impl


# For the in-place ``_.Tensor`` overloads only: the op_implementations_dict
# entry above is FakeTensorMode-only, but AOTAutograd's functionalization
# metadata pass bypasses it and runs the meta kernel (``scalars.device == cpu``
# assert). A canonical ``register_fake`` is honored there; the decomposition
# below still lowers the math.
@_register_fake("aten::_foreach_addcdiv_.Tensor")
def _foreach_addcdiv_inplace_tensor_fake(self, tensor1, tensor2, scalars):
    return None


@_register_fake("aten::_foreach_addcmul_.Tensor")
def _foreach_addcmul_inplace_tensor_fake(self, tensor1, tensor2, scalars):
    return None


def _foreach_addcdiv_tensor_decomp(self, tensor1, tensor2, scalars):
    """``self_i + scalars[i] * (tensor1_i / tensor2_i)`` per index."""
    return [
        s + scalars[i] * (t1 / t2)
        for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True))
    ]


def _foreach_addcmul_tensor_decomp(self, tensor1, tensor2, scalars):
    """``self_i + scalars[i] * (tensor1_i * tensor2_i)`` per index."""
    return [
        s + scalars[i] * (t1 * t2)
        for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True))
    ]


def _foreach_addcdiv_tensor_out_decomp(self, tensor1, tensor2, scalars, *, out):
    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True)):
        out[i].copy_(s + scalars[i] * (t1 / t2))


def _foreach_addcmul_tensor_out_decomp(self, tensor1, tensor2, scalars, *, out):
    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True)):
        out[i].copy_(s + scalars[i] * (t1 * t2))


def _foreach_addcdiv_inplace_tensor_decomp(self, tensor1, tensor2, scalars):
    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True)):
        s.add_(scalars[i] * (t1 / t2))


def _foreach_addcmul_inplace_tensor_decomp(self, tensor1, tensor2, scalars):
    for i, (s, t1, t2) in enumerate(zip(self, tensor1, tensor2, strict=True)):
        s.add_(scalars[i] * (t1 * t2))


for _op, _decomp_fn in (
    (aten._foreach_addcdiv.Tensor, _foreach_addcdiv_tensor_decomp),
    (aten._foreach_addcdiv.Tensor_out, _foreach_addcdiv_tensor_out_decomp),
    (aten._foreach_addcdiv_.Tensor, _foreach_addcdiv_inplace_tensor_decomp),
    (aten._foreach_addcmul.Tensor, _foreach_addcmul_tensor_decomp),
    (aten._foreach_addcmul.Tensor_out, _foreach_addcmul_tensor_out_decomp),
    (aten._foreach_addcmul_.Tensor, _foreach_addcmul_inplace_tensor_decomp),
):
    neuron_decompositions[_op] = _decomp_fn


# ── _foreach_{clamp_max,clamp_min,lerp,maximum,minimum,pow}.ScalarList[_out|_]
# ────────────────────────────────────────────────────────────────────────
# Every ``.ScalarList`` foreach overload has a ``Scalar[]`` argument, which
# torch-mlir's FX importer can't lower because ``TORCH_TYPE_TO_PY_TYPE`` in
# ``fx_importer.py`` has no entry for ``torch.NumberType``. The importer
# raises
#
#     KeyError: <class 'torch.NumberType'>
#
# which the Neuron backend wraps as
#
#     RuntimeError: Neuron backend NEFF execution setup failed with
#     unexpected error: <class 'torch.NumberType'>
#
# FakeTensor propagation and AOT tracing both succeed for these ops (verified
# via ``torch.compile(backend="aot_eager")``); the failure is strictly in
# the StableHLO import path. Decomposing each vectorized ScalarList call
# into per-index elementwise ops with a plain Python scalar argument avoids
# the unlowerable ``!torch.list<number>`` operand entirely — the resulting
# per-index ops (``clamp.Scalar``, ``pow.Scalar``, ``lerp.Scalar``,
# ``maximum``, ``minimum``) lower cleanly.


# clamp_max / clamp_min: element-wise clamp with per-tensor scalar bound.


def _foreach_clamp_max_scalarlist_decomp(self, scalars):
    return [t.clamp(max=s) for t, s in zip(self, scalars, strict=True)]


def _foreach_clamp_min_scalarlist_decomp(self, scalars):
    return [t.clamp(min=s) for t, s in zip(self, scalars, strict=True)]


def _foreach_clamp_max_scalarlist_out_decomp(self, scalars, *, out):
    for i, (t, s) in enumerate(zip(self, scalars, strict=True)):
        out[i].copy_(t.clamp(max=s))


def _foreach_clamp_min_scalarlist_out_decomp(self, scalars, *, out):
    for i, (t, s) in enumerate(zip(self, scalars, strict=True)):
        out[i].copy_(t.clamp(min=s))


def _foreach_clamp_max_inplace_scalarlist_decomp(self, scalars):
    for t, s in zip(self, scalars, strict=True):
        t.clamp_(max=s)


def _foreach_clamp_min_inplace_scalarlist_decomp(self, scalars):
    for t, s in zip(self, scalars, strict=True):
        t.clamp_(min=s)


# lerp: linear interpolation with per-index scalar weight.
# torch.lerp(start, end, weight) = start + weight * (end - start).


def _foreach_lerp_scalarlist_decomp(self, tensors1, weight):
    return [torch.lerp(s, e, w) for s, e, w in zip(self, tensors1, weight, strict=True)]


def _foreach_lerp_scalarlist_out_decomp(self, tensors1, weight, *, out):
    for i, (s, e, w) in enumerate(zip(self, tensors1, weight, strict=True)):
        out[i].copy_(torch.lerp(s, e, w))


def _foreach_lerp_inplace_scalarlist_decomp(self, tensors1, weight):
    for s, e, w in zip(self, tensors1, weight, strict=True):
        s.lerp_(e, w)


# maximum / minimum: element-wise binary max/min against a per-tensor scalar.
# torch.maximum / minimum require two tensors, so we broadcast the scalar
# via torch.full_like — preserves NaN propagation semantics.
#
# We register the ``.ScalarList`` (functional) variant even though only
# ``.ScalarList_out`` is a coverage target: AOT autograd's functionalization
# pass rewrites ``.ScalarList_out(..., out=X)`` into a functional
# ``.ScalarList(...)`` call followed by ``X.copy_(...)``, so it's the
# functional decomp that actually fires during lowering.


def _foreach_maximum_scalarlist_decomp(self, scalars):
    return [torch.maximum(t, torch.full_like(t, s)) for t, s in zip(self, scalars, strict=True)]


def _foreach_minimum_scalarlist_decomp(self, scalars):
    return [torch.minimum(t, torch.full_like(t, s)) for t, s in zip(self, scalars, strict=True)]


def _foreach_maximum_scalarlist_out_decomp(self, scalars, *, out):
    for i, (t, s) in enumerate(zip(self, scalars, strict=True)):
        out[i].copy_(torch.maximum(t, torch.full_like(t, s)))


def _foreach_minimum_scalarlist_out_decomp(self, scalars, *, out):
    for i, (t, s) in enumerate(zip(self, scalars, strict=True)):
        out[i].copy_(torch.minimum(t, torch.full_like(t, s)))


# pow: element-wise power with per-tensor scalar exponent.


def _foreach_pow_scalarlist_decomp(self, exponent):
    return [torch.pow(t, e) for t, e in zip(self, exponent, strict=True)]


def _foreach_pow_scalarlist_out_decomp(self, exponent, *, out):
    for i, (t, e) in enumerate(zip(self, exponent, strict=True)):
        out[i].copy_(torch.pow(t, e))


def _foreach_pow_inplace_scalarlist_decomp(self, exponent):
    for t, e in zip(self, exponent, strict=True):
        t.pow_(e)


for _op, _decomp_fn in (
    (aten._foreach_clamp_max.ScalarList, _foreach_clamp_max_scalarlist_decomp),
    (aten._foreach_clamp_max.ScalarList_out, _foreach_clamp_max_scalarlist_out_decomp),
    (aten._foreach_clamp_max_.ScalarList, _foreach_clamp_max_inplace_scalarlist_decomp),
    (aten._foreach_clamp_min.ScalarList, _foreach_clamp_min_scalarlist_decomp),
    (aten._foreach_clamp_min.ScalarList_out, _foreach_clamp_min_scalarlist_out_decomp),
    (aten._foreach_clamp_min_.ScalarList, _foreach_clamp_min_inplace_scalarlist_decomp),
    (aten._foreach_lerp.ScalarList, _foreach_lerp_scalarlist_decomp),
    (aten._foreach_lerp.ScalarList_out, _foreach_lerp_scalarlist_out_decomp),
    (aten._foreach_lerp_.ScalarList, _foreach_lerp_inplace_scalarlist_decomp),
    (aten._foreach_maximum.ScalarList, _foreach_maximum_scalarlist_decomp),
    (aten._foreach_maximum.ScalarList_out, _foreach_maximum_scalarlist_out_decomp),
    (aten._foreach_minimum.ScalarList, _foreach_minimum_scalarlist_decomp),
    (aten._foreach_minimum.ScalarList_out, _foreach_minimum_scalarlist_out_decomp),
    (aten._foreach_pow.ScalarList, _foreach_pow_scalarlist_decomp),
    (aten._foreach_pow.ScalarList_out, _foreach_pow_scalarlist_out_decomp),
    (aten._foreach_pow_.ScalarList, _foreach_pow_inplace_scalarlist_decomp),
):
    neuron_decompositions[_op] = _decomp_fn


def get_decomposition_table(decompose_all: bool = False) -> dict:
    """Get the base decomposition table for the Neuron backend.

    Args:
        decompose_all (bool, optional): Unused compatibility argument. Defaults to ``False``.

    Returns:
        dict: Shared mapping from ATen operators to decomposition functions.

    Note:
        The returned object is ``neuron_decompositions`` itself; mutating it changes
        the process-wide registration table.
    """
    return neuron_decompositions


def _prims_fma_decomp(a, b, c):
    """Compute ``a * b + c`` for ``prims.fma``. See get_compile_decomposition_table."""
    return a * b + c


def _cross_entropy_loss_decomp(
    input, target, weight=None, reduction=1, ignore_index=-100, label_smoothing=0.0
):
    """Lower cross_entropy_loss with the chunked forward that the eager kernel traces.

    Peak memory is O(N * chunk) instead of O(N * V). The autograd Function in
    ``loss.py`` saves only the logits, target and weight, and its backward lowers
    through ``_cross_entropy_loss_backward_decomp``.
    """
    _validate_ce_inputs(input, target, weight, ignore_index, label_smoothing)
    return _ce_fwd(input, target, weight, reduction, ignore_index, label_smoothing)


def _cross_entropy_loss_backward_decomp(
    input, grad_output, target, weight=None, reduction=1, ignore_index=-100, label_smoothing=0.0
):
    """Lower cross_entropy_loss_backward with the chunked eager backward.

    The table call omits arguments that have schema defaults, so supply them here.
    """
    return _ce_bwd(input, grad_output, target, weight, reduction, ignore_index, label_smoothing)


def _one_hot_gather_decomp(self, dim, index, sparse_grad=False):
    """Run a narrow last-dim ``gather`` with the one-hot planner. See ``one_hot_reduce``."""
    form = one_hot_reduce.plan(self, dim, index, None, op="gather")
    if sparse_grad or form not in one_hot_reduce.IMPLEMENTED:
        return NotImplemented
    return one_hot_reduce.apply(form, self, index, None, op="gather")


def _one_hot_scatter_add_decomp(self, dim, index, src):
    """Run a narrow last-dim ``scatter_add`` with the one-hot planner. See ``one_hot_reduce``."""
    form = one_hot_reduce.plan(self, dim, index, src)
    if form not in one_hot_reduce.IMPLEMENTED:
        return NotImplemented
    return one_hot_reduce.apply(form, self, index, src)


def _bounds_check_mask_decomp(index, hi, lo):
    """Lower the bounds-check custom op to its NKI kernel.

    The custom op becomes the kernel only under functionalization. A decomposition
    runs below functionalization, so a decomposition that emits the op needs this entry.
    """
    return wrapped_mask_bounds_check(index=index, hi=hi, lo=lo)


# ── Linalg ops ────────────────────────────────────────────────────
# _linalg_det / _linalg_slogdet fail torch-mlir legalization. These are LAPACK
# kernels with no PyTorch reference decomposition, so we implement LU with
# partial pivoting with every loop bound fixed to a compile-time constant (from
# the static matrix size) and written fully functionally — no in-place slice
# assignment, which traces to copy_ ops the backend rejects.


def _lu_factor_unrolled(a):
    """LU with partial pivoting, fixed N-step unrolled loop, fully functional.

    Returns (lu, sign, pivots) matching aten's getrf convention:
    * ``lu`` packs unit-diagonal L below the diagonal and U on/above, on the
      row-pivoted matrix.
    * ``sign`` is (-1)**(num row swaps) per batch element (for det).
    * ``pivots`` is the 1-indexed LAPACK pivot vector: ``pivots[k] = j+1`` where
      ``j`` is the row swapped with row k at step k.
    Each step selects a pivot via argmax over a column (a value reduction, not a
    data-dependent shape), swaps rows by gathering a permuted index vector, and
    eliminates the rows below using torch.where (no in-place writes).
    """
    *batch, n, _ = a.shape
    dev, dt = a.device, a.dtype
    lu = a
    sign = (
        torch.ones(batch, dtype=dt, device=dev) if batch else torch.ones((), dtype=dt, device=dev)
    )
    rows = torch.arange(n, device=dev)  # (n,) row indices for masks
    pivot_steps = []  # per-step pivot row (0-indexed), collected then stacked

    for k in range(n):
        # Partial pivot: row (>= k) with the largest |lu[..., :, k]| at/below k.
        col_k = lu[..., k]  # (*batch, n)
        masked = torch.where(rows >= k, torch.abs(col_k), torch.full_like(col_k, -1.0))
        piv = torch.max(masked, dim=-1).indices  # (*batch,)
        pivot_steps.append(piv)

        # Build a row permutation that swaps row k <-> row piv, then gather.
        perm = rows.expand(*batch, n)  # (*batch, n)
        is_k = perm == k
        is_piv = perm == piv.unsqueeze(-1)
        perm = torch.where(is_k, piv.unsqueeze(-1), perm)
        perm = torch.where(is_piv, torch.full_like(perm, k), perm)
        lu = torch.gather(lu, -2, perm.unsqueeze(-1).expand(*batch, n, n))
        sign = torch.where(piv == k, sign, -sign)

        # Eliminate rows below k: row_i -= (lu[i,k]/lu[k,k]) * row_k, for i > k.
        pivot_val = lu[..., k, k].unsqueeze(-1)  # (*batch, 1)
        col_below = lu[..., k]  # (*batch, n) current column k
        mult = col_below / pivot_val  # multipliers per row (*batch, n)
        mult = torch.where(rows > k, mult, torch.zeros_like(mult))  # only rows > k
        row_k = lu[..., k, :]  # (*batch, n)
        # update[i, j] = mult[i] * row_k[j], applied only to rows > k
        update = mult.unsqueeze(-1) * row_k.unsqueeze(-2)  # (*batch, n, n)
        lu = lu - update
        # Below the diagonal in column k we store the multiplier, not 0.
        col_mask = (rows > k).unsqueeze(-1) & (rows == k)  # (n, n): rows>k, col==k
        lu = torch.where(col_mask, mult.unsqueeze(-1).expand(*batch, n, n), lu)

    # Stack per-step pivots into the (*batch, n) LAPACK 1-indexed pivot vector.
    pivots = torch.stack(pivot_steps, dim=-1).to(torch.int32) + 1  # (*batch, n)
    return lu, sign, pivots


def _lu_diagonal(lu):
    n = lu.shape[-1]
    idx = torch.arange(n, device=lu.device)
    return lu[..., idx, idx]  # (*batch, n)


@register_decomposition([aten._linalg_det.default, aten._linalg_det.result])
def linalg_det_decomposition(a):
    """Decompose ``_linalg_det`` for nonempty nonsingular real matrices.

    Args:
        a (torch.Tensor): Nonempty nonsingular real square matrix or batch of such matrices.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Determinants, packed LU factors, and
            one-based int32 pivot vectors.

    Raises:
        RuntimeError: If ``a`` is complex or its matrix dimension is zero.

    Note:
        Partial pivoting uses a static loop, and the determinant product is evaluated in the
        log domain. Zero pivots are unguarded and can propagate NaNs.
    """
    lu, sign, pivots = _lu_factor_unrolled(a)
    diag = _lu_diagonal(lu)
    # Compute det in the log domain to avoid fp32 overflow/underflow: the naive
    # product of N diagonal entries blows up for large N. Mirrors the stable
    # slogdet path: det = sign * prod(sign(diag)) * exp(sum log|diag|).
    diag_sign = torch.prod(torch.sign(diag), dim=-1)
    logabs = torch.sum(torch.log(torch.abs(diag)), dim=-1)
    det = sign * diag_sign * torch.exp(logabs)
    return det, lu, pivots


@register_decomposition([aten._linalg_slogdet.default, aten._linalg_slogdet.sign])
def linalg_slogdet_decomposition(a):
    """Decompose ``_linalg_slogdet`` for nonempty nonsingular real matrices.

    Args:
        a (torch.Tensor): Nonempty nonsingular real square matrix or batch of such matrices.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Determinant signs, log
            absolute determinants, packed LU factors, and one-based int32 pivot vectors.

    Raises:
        RuntimeError: If ``a`` is complex or its matrix dimension is zero.

    Note:
        Partial pivoting uses a static loop. The sign includes row swaps and diagonal signs.
        Zero pivots are unguarded and can propagate NaNs.
    """
    lu, sign, pivots = _lu_factor_unrolled(a)
    diag = _lu_diagonal(lu)
    sign_out = sign * torch.prod(torch.sign(diag), dim=-1)
    logabsdet = torch.sum(torch.log(torch.abs(diag)), dim=-1)
    return sign_out, logabsdet, lu, pivots


# Packed-weight quantized matmuls. torch.compile traces these CPU/CUDA-only
# kernels as opaque ``torch.operator`` ops that the Neuron pipeline cannot lower.
# The decompositions share their math with the eager lowering (linear_algebra.py).


@register_decomposition([aten._weight_int8pack_mm.default])
def _weight_int8pack_mm_decomposition(x, w, scales):
    quantized_matmul.check_weight_int8pack_mm(x, w, scales)
    return quantized_matmul.weight_int8pack_mm(x, w, scales)


@register_decomposition([aten._convert_weight_to_int4pack.default])
def _convert_weight_to_int4pack_decomposition(w, inner_k_tiles):
    quantized_matmul.check_convert_weight_to_int4pack(w, inner_k_tiles)
    return quantized_matmul.convert_weight_to_int4pack(w, inner_k_tiles)


@register_decomposition([aten._weight_int4pack_mm.default])
def _weight_int4pack_mm_decomposition(x, w, q_group_size, q_scale_and_zeros):
    quantized_matmul.check_weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros)
    return quantized_matmul.weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros)


@register_decomposition([aten._dyn_quant_pack_4bit_weight.default])
def _dyn_quant_pack_4bit_weight_decomposition(
    weights, scales_zeros, bias, block_size, in_features, out_features
):
    quantized_matmul.check_dyn_quant_pack_4bit_weight(
        weights, scales_zeros, bias, block_size, in_features, out_features
    )
    return quantized_matmul.dyn_quant_pack_4bit_weight(
        weights, scales_zeros, bias, block_size, in_features, out_features
    )


@register_decomposition([aten._dyn_quant_matmul_4bit.default])
def _dyn_quant_matmul_4bit_decomposition(
    inp, packed_weights, block_size, in_features, out_features
):
    quantized_matmul.check_dyn_quant_matmul_4bit(
        inp, packed_weights, block_size, in_features, out_features
    )
    return quantized_matmul.dyn_quant_matmul_4bit(
        inp, packed_weights, block_size, in_features, out_features
    )


_SCALED_MM_FAST_ACCUM_IGNORED_MESSAGE = (
    "torch._scaled_mm: use_fast_accum=True is ignored on Neuron, so the result is identical to"
    " use_fast_accum=False."
)
_warned_scaled_mm_fast_accum_ignored = False


def _warn_scaled_mm_fast_accum_ignored():
    """Warn, once per process, that ``_scaled_mm`` ignores ``use_fast_accum=True``."""
    global _warned_scaled_mm_fast_accum_ignored
    if _warned_scaled_mm_fast_accum_ignored:
        return
    _warned_scaled_mm_fast_accum_ignored = True
    # stacklevel=2 reports the caller's line, so the warning shows the call to this function.
    warnings.warn(_SCALED_MM_FAST_ACCUM_IGNORED_MESSAGE, UserWarning, stacklevel=2)


# Scaled matmul on Neuron. Both entry ops select one of two paths from the scaling recipe.
# aten._scaled_mm infers the recipe from the scale dtype. aten._scaled_mm_v2 gives it explicitly.
#
#   Recipe                               Path
#   tensorwise or rowwise, float32       _decompose_tensorwise_rowwise: f32 matmul, then the scales
#   MXFP8, BlockWise1x32 float8_e8m0fnu  _lower_mxfp8: neuron::mxfp8_scaled_mm, which TorchToNeuron
#                                        lowers to the block_scaled_dot custom call
def _lower_mxfp8(self, mat2, scale_a, scale_b, bias, out_dtype):
    """Emit an MXFP8 matmul as ``neuron::mxfp8_scaled_mm``, plus the bias.

    The scales are unswizzled (M, K/32) and (N, K/32) e8m0 tensors.
    """
    check_mxfp8(self, mat2, scale_a, scale_b, bias, out_dtype)
    if bias is None:
        return torch.ops.neuron.mxfp8_scaled_mm(self, mat2, scale_a, scale_b, out_dtype)
    # Add the bias in float32 and round once, as the CPU reference does.
    out = torch.ops.neuron.mxfp8_scaled_mm(self, mat2, scale_a, scale_b, torch.float32)
    return (out + bias.reshape(-1)).to(out_dtype)


def _scaled_mm_tensorwise_rowwise(
    mat1, mat2, scale_a, scale_b, bias, scale_result, out_dtype, output_dtype_is_supported_fp8
):
    """Tensorwise/rowwise ``_scaled_mm`` math.

    Local names mirror PyTorch's CPU reference ``_scaled_mm_out_cpu_emulated`` in
    ``ScaledBlas.cpp`` (the decomp's schema arg ``self`` is passed here as ``mat1``).
    ``output_dtype_is_supported_fp8`` (set by the decomp) gates the fp8-output requantize.

    Args:
        mat1 (torch.Tensor): Left fp8 matrix (the schema's ``self``).
        mat2 (torch.Tensor): Right fp8 matrix.
        scale_a (torch.Tensor): Float32 scale for ``mat1`` (tensorwise scalar or rowwise ``[M,1]``).
        scale_b (torch.Tensor): Float32 scale for ``mat2`` (tensorwise scalar or rowwise ``[1,N]``).
        bias (torch.Tensor or None): Optional bias of size ``N``.
        scale_result (torch.Tensor or None): Optional float32 scalar requantize scale.
        out_dtype (torch.dtype): Concrete output dtype (the decomp resolves the None default).
        output_dtype_is_supported_fp8 (bool): Whether ``out_dtype`` is a supported fp8 type.

    Returns:
        torch.Tensor: The scaled matrix product cast to ``out_dtype``.
    """
    out_tmp = mat1.to(torch.float32) @ mat2.to(torch.float32)
    # Scale after the matmul for increased accuracy (avoids rounding scaled operands).
    out_tmp = out_tmp * scale_a.reshape(-1, 1) * scale_b.reshape(1, -1)
    if bias is not None:
        out_tmp = out_tmp + bias
    # Requantize for fp8 output only.
    if output_dtype_is_supported_fp8 and scale_result is not None:
        out_tmp = out_tmp * (1.0 / scale_result)
    return out_tmp.to(out_dtype)


@register_decomposition([aten._scaled_mm.default])
def _scaled_mm_decomp(
    self, mat2, scale_a, scale_b, bias=None, scale_result=None, out_dtype=None, use_fast_accum=False
):
    """Route ``aten._scaled_mm`` by the scale dtype (see the table above ``_lower_mxfp8``).

    Args:
        self (torch.Tensor): Left fp8 matrix.
        mat2 (torch.Tensor): Right fp8 matrix.
        scale_a (torch.Tensor): Float32 tensorwise or rowwise scale, or float8_e8m0fnu MXFP8
            block scale, for ``self``.
        scale_b (torch.Tensor): Scale for ``mat2``, of the same kind as ``scale_a``.
        bias (torch.Tensor, optional): Bias of shape ``[N]`` or ``[1, N]``. Defaults to ``None``.
        scale_result (torch.Tensor, optional): Float32 requantize scale. Defaults to ``None``.
        out_dtype (torch.dtype, optional): Output dtype. Defaults to ``None`` (the input dtype).
        use_fast_accum (bool, optional): Ignored on Neuron, so the result is identical to
            ``use_fast_accum=False``; a one-time warning says so. Defaults to ``False``.

    Returns:
        torch.Tensor or NotImplemented: The scaled product, or ``NotImplemented`` to decline.

    Raises:
        NotImplementedError: If MXFP8 scales come with a ``scale_result``, or see ``check_mxfp8``.
        RuntimeError: See ``check_mxfp8`` and ``_decompose_tensorwise_rowwise``.
    """
    if is_mxfp8(scale_a, scale_b):
        if scale_result is not None:
            raise NotImplementedError(
                "_scaled_mm on Neuron does not support scale_result for MXFP8. Remove scale_result."
            )
        return _lower_mxfp8(self, mat2, scale_a, scale_b, bias, out_dtype)
    return _decompose_tensorwise_rowwise(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum
    )


def _decompose_tensorwise_rowwise(
    self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum
):
    """Decompose a tensorwise or rowwise scaled matmul to an f32 matmul and the scales.

    The math lives in ``_scaled_mm_tensorwise_rowwise``.

    Args:
        self (torch.Tensor): Left fp8 matrix.
        mat2 (torch.Tensor): Right fp8 matrix.
        scale_a (torch.Tensor): Float32 scale for ``self``.
        scale_b (torch.Tensor): Float32 scale for ``mat2``.
        bias (torch.Tensor or None): Bias of shape ``[N]`` or ``[1, N]``.
        scale_result (torch.Tensor or None): Float32 requantize scale.
        out_dtype (torch.dtype or None): Output dtype. ``None`` means the input dtype.
        use_fast_accum (bool): Ignored on Neuron, so the result is identical to
            ``use_fast_accum=False``; a one-time warning says so.

    Returns:
        torch.Tensor or NotImplemented: The scaled product, or ``NotImplemented`` to decline.

    Raises:
        RuntimeError: If ``self`` or ``mat2`` is not fp8, is not a matrix (2-D), or if their shapes
            cannot be multiplied; if a provided ``scale_result`` is not a float32 scalar or if a
            provided ``bias`` does not have shape ``[N]`` or ``[1, N]``.
    """
    # Matrices must have fp8 entries, but fp8 may not be supported on all devices.
    operand_support = utils.get_fp8_support(self.dtype) and utils.get_fp8_support(mat2.dtype)
    torch._check(
        operand_support is not None,
        lambda: f"mat1 and mat2 must be fp8, got {self.dtype} and {mat2.dtype}",
    )
    if operand_support is False:
        return NotImplemented

    if out_dtype is None:
        out_dtype = self.dtype

    out_dtype_support = utils.get_fp8_support(out_dtype)
    if out_dtype_support is False:
        return NotImplemented
    output_dtype_is_supported_fp8 = out_dtype_support is True

    # TODO: Support reduced-precision accumulation mode.
    if use_fast_accum:
        _warn_scaled_mm_fast_accum_ignored()

    # Error text uses mat1/mat2 (clearer than the schema's "self"), but params stay self/mat2.
    torch._check(self.dim() == 2, lambda: "mat1 must be a matrix")
    torch._check(mat2.dim() == 2, lambda: "mat2 must be a matrix")
    torch._check(self.size(1) == mat2.size(0), lambda: "mat1 and mat2 shapes cannot be multiplied")

    # Tensorwise/rowwise scaling uses f32 scales. Other scale dtypes decline.
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        return NotImplemented

    # Tensorwise keys on numel()==1 (not dim): a single-value scale may be (), (1,), (1,1), etc.
    tensorwise = scale_a.numel() == 1 and scale_b.numel() == 1
    rowwise = (
        scale_a.dim() == 2
        and scale_b.dim() == 2
        and scale_a.size(0) == self.size(0)
        and scale_a.size(1) == 1
        and scale_b.size(0) == 1
        and scale_b.size(1) == mat2.size(1)
    )
    # No stride(1)==1 check: _scaled_mm_out_cpu_emulated requires contiguous scales, but our
    # StableHLO multiply is layout-agnostic, so any stride (incl. stride-0 broadcast) is correct.
    if not (tensorwise or rowwise):
        return NotImplemented

    if scale_result is not None:
        torch._check(
            scale_result.numel() == 1 and scale_result.dtype == torch.float32,
            lambda: "scale_result must be a float scalar",
        )
    check_bias(bias, mat2.size(1))

    # Neuron currently cannot convert e8m0fnu to/from f32, which the below math requires.
    if torch.float8_e8m0fnu in (self.dtype, mat2.dtype, out_dtype):
        return NotImplemented

    return _scaled_mm_tensorwise_rowwise(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, output_dtype_is_supported_fp8
    )


def _nan_to_num_integer_decomp(x, nan=None, posinf=None, neginf=None):
    """``nan_to_num`` on integer and bool input is a copy, as in ``torch._refs``.

    torch-mlir decomposes only floating ``nan_to_num``. Floating input keeps that path.
    """
    if x.is_floating_point() or x.is_complex():
        return NotImplemented
    return torch.ops.aten.clone.default(x)


@register_decomposition([aten._scaled_mm_v2.default])
def _scaled_mm_v2_decomp(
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
    use_fast_accum=False,
):
    """Route ``aten._scaled_mm_v2`` by the recipe (see the table above ``_lower_mxfp8``).

    Raises:
        ValueError, NotImplementedError: See ``check_scaled_mm_v2``.
        NotImplementedError, RuntimeError: See ``check_mxfp8``, for the MXFP8 recipe.
    """
    recipe = check_scaled_mm_v2(
        self, mat2, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b, bias, out_dtype,
        contraction_dim,
    )  # fmt: skip
    if recipe is Recipe.MXFP8:
        return _lower_mxfp8(self, mat2, scale_a[0], scale_b[0], bias, out_dtype)
    return _decompose_tensorwise_rowwise(
        self, mat2, scale_a[0], scale_b[0], bias, None, out_dtype, use_fast_accum
    )


def _deterministic_scatter_add_decomp(out, index, src):
    """Decompose ``torchtitan::deterministic_scatter_add`` = ``out.scatter_add(0, index, src)``.

    The op has no Neuron lowering. An index that is one column broadcast over the
    trailing dims, as in a MoE combine, becomes an accumulating ``index_put`` with a 1-D
    index, which keeps the trailing dims contiguous.

    Args:
        out (torch.Tensor): Destination tensor.
        index (torch.Tensor): Row index of every element of ``src``.
        src (torch.Tensor): Values to add.

    Returns:
        torch.Tensor: ``out`` plus the scattered ``src``.
    """
    from torch._dynamo.utils import counters

    row_broadcast = (
        index.dim() >= 2
        and index.shape == src.shape
        and index.shape[1:] == out.shape[1:]
        and all(s == 0 for s in index.stride()[1:])
    )
    if row_broadcast:
        counters["neuron"]["deterministic_scatter_add_index_put"] += 1
        rows = index[(slice(None),) + (0,) * (index.dim() - 1)]
        # index_put counts a negative row from the end, scatter_add rejects it.
        rows = torch.where(rows < 0, out.shape[0], rows)
        return aten.index_put.default(out, [rows], src, True)
    counters["neuron"]["deterministic_scatter_add_scatter_add"] += 1
    return aten.scatter_add.default(out, 0, index, src)


def library_op_decompositions() -> dict:
    """Decompositions of ops that training libraries register, for the ones registered so far.

    Returns:
        dict: Mapping from each registered op overload to its decomposition.
    """
    table = {}
    op = getattr(torch.ops.torchtitan, "deterministic_scatter_add", None)
    if op is not None:
        table[op.default] = _deterministic_scatter_add_decomp
    return table


def get_compile_decomposition_table() -> dict:
    """Get the decomposition table used by the Dynamo backend during compilation.

    Returns:
        dict: Base Neuron decompositions plus compile-only loss, one-hot index, MoE combine,
            permute_gather and flex_attention sinks decompositions, and the decompositions of the
            training-library ops registered so far, with the ``NATIVE`` references of
            ``op_contract.py`` applied last.

    Note:
        The compile-only loss entries decompose ``nll_loss_forward``,
        ``cross_entropy_loss`` and ``cross_entropy_loss_backward`` during AOT autograd
        tracing, avoiding nested FX tracing. Cross entropy uses the same chunked
        ``O(N * chunk_size)`` functions as the eager kernels. The flex_attention sinks
        entries decompose ``neuron_fx::flex_sinks_fwd`` and ``flex_sinks_bwd`` into the
        attention kernels.
    """
    compile_decomps = get_decompositions(
        [
            aten.nll_loss_forward,
            aten.channel_shuffle,
        ]
    )
    from torch_neuronx.neuron_dynamo_backend.fx.passes import flex_attention_sinks as fs
    from torch_neuronx.neuron_dynamo_backend.fx.passes import moe_combine, permute_gather

    compile_decomps[aten.cross_entropy_loss.default] = _cross_entropy_loss_decomp
    compile_decomps[permute_gather.PERMUTE_GATHER] = permute_gather.permute_gather_decomp
    compile_decomps[aten.cross_entropy_loss_backward.default] = _cross_entropy_loss_backward_decomp
    compile_decomps[torch.ops.nki_kernels.bounds_check_mask.default] = _bounds_check_mask_decomp
    # Dynamo emits prims.fma for add_ with a 0-D tensor alpha, and for addcmul_ and addcdiv_ with a
    # value. The FX importer has no mapping for prims.fma, so StableHLO legalization fails.
    # Neuron eager also rounds the product before the add, so mul + add matches it in float32.
    # Import inductor_prims here to register prims.fma. Module scope is too early: this module
    # loads during the device-backend autoload.
    from torch._inductor import inductor_prims  # noqa: F401

    compile_decomps[torch.ops.prims.fma.default] = _prims_fma_decomp
    compile_decomps[aten.nan_to_num.default] = _nan_to_num_integer_decomp
    compile_decomps[aten.gather.default] = _one_hot_gather_decomp
    compile_decomps[aten.scatter_add.default] = _one_hot_scatter_add_decomp
    compile_decomps[moe_combine.SEGMENT_REDUCE_ROWS] = moe_combine.segment_reduce_rows_decomp
    compile_decomps[moe_combine.MOE_GATHER] = moe_combine.moe_gather_decomp
    compile_decomps[aten._flash_attention_forward.default] = _flash_attention_forward_decomp
    compile_decomps[aten._flash_attention_backward.default] = _flash_attention_backward_decomp
    # torch_attn ops exist from torch 2.10, after torch.nn.attention.varlen is imported.
    # import_module does not bind a local `torch`, which would shadow the module-level import.
    try:
        importlib.import_module("torch.nn.attention.varlen")
    except ImportError:
        pass
    else:
        compile_decomps[torch.ops.torch_attn._varlen_attn.default] = _varlen_attn_decomp
        compile_decomps[torch.ops.torch_attn._varlen_attn_backward.default] = (
            _varlen_attn_backward_decomp
        )
        # _varlen_attn_out mutates out, so it needs a rule under functionalization, not an entry.
        from torch._subclasses.functional_tensor import FunctionalTensorMode

        torch.library.register_torch_dispatch(
            "torch_attn::_varlen_attn_out", FunctionalTensorMode, _varlen_attn_out_functional
        )
    compile_decomps[fs.FLEX_SINKS_FWD] = fs.flex_sinks_fwd_decomp
    compile_decomps[fs.FLEX_SINKS_BWD] = fs.flex_sinks_bwd_decomp
    table = {**neuron_decompositions, **compile_decomps, **library_op_decompositions()}
    # Apply the NATIVE references of the per-op contract last, over the entries above.
    # See op_contract.py.
    from torch_neuronx.neuron_dynamo_backend.op_contract import compile_contract_decompositions

    table.update(compile_contract_decompositions(table))
    return table


_GELU_TANH_BETA = math.sqrt(2.0 / math.pi)
_GELU_TANH_KAPPA = 0.044715


@register_decomposition([aten.gelu_backward])
def _gelu_backward_fallback(grad_output, self, approximate="none"):
    """Decompose the tanh gelu_backward in float32. Keep the exact mode for TorchToNeuron.

    The sigmoid form prevents cancellation where ``tanh(u)`` rounds to -1 or 1.

    Args:
        grad_output (torch.Tensor): Output gradient.
        self (torch.Tensor): Forward input tensor.
        approximate (str): ``"none"`` or ``"tanh"``.

    Returns:
        torch.Tensor: Input gradient in the promoted input dtype, or ``NotImplemented``
        for the exact mode.
    """
    if approximate == "none":
        return NotImplemented
    out_dtype = torch.promote_types(grad_output.dtype, self.dtype)
    x = self.to(torch.float32)
    x_sq = x * x
    inner = _GELU_TANH_BETA * (x + _GELU_TANH_KAPPA * x_sq * x)
    sig_pos = torch.sigmoid(2.0 * inner)
    sig_neg = torch.sigmoid(-2.0 * inner)
    inner_d = _GELU_TANH_BETA * (1.0 + 3.0 * _GELU_TANH_KAPPA * x_sq)
    d_input = sig_pos + 2.0 * x * sig_pos * sig_neg * inner_d
    return (grad_output.to(torch.float32) * d_input).to(out_dtype)

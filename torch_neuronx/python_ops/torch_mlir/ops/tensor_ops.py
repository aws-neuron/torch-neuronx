"""Tensor manipulation operations (shape, stacking, etc.)."""

import torch

from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds

from ..operation_registry import Preprocessing, register_aten
from .unary import _validate_float_promoting_out


def _wrap_dim(dim, ndim):
    """Validate/normalize `dim` like ATen's maybe_wrap_dim so invalid-dimension cases
    raise the same IndexError messages native torch.roll does (see test_errors_roll)
    instead of "IndexError: tuple index out of range" from x.shape[dim].

    Note: these are TORCH_CHECK_INDEX failures in ATen, so they raise IndexError —
    unlike the shifts/dims alignment checks in torch_roll, which are RuntimeError."""
    if ndim == 0:
        # A 0-dim (scalar) tensor has no dimensions to index.
        raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    return dim % ndim


def _roll_one_dim(x, shift, dim):
    """Roll a single dim by `shift` using narrow+cat (on-device slice+concatenate)."""
    dim = _wrap_dim(dim, x.dim())
    n = x.shape[dim]
    if n == 0:
        return x
    shift = int(shift) % n
    if shift == 0:
        return x
    tail = x.narrow(dim, n - shift, shift)  # last `shift` elements wrap to front
    head = x.narrow(dim, 0, n - shift)
    return torch.cat([tail, head], dim=dim)


@register_aten(["aten::roll", "aten::roll.out"], static_argnums=(1, 2), output_params=("out",))
def torch_roll(self, shifts, dims=(), out=None):
    """Roll tensor values along selected dimensions on a Neuron device.

    Args:
        self (torch.Tensor): Tensor whose values are rolled.
        shifts (Sequence[int]): Number of positions to roll along each dimension.
        dims (Sequence[int], optional): Dimensions to roll. Defaults to ``()``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Tensor rolled along ``dims``; empty ``dims`` rolls flattened
            values before restoring the input shape.

    Raises:
        RuntimeError: If shifts are empty or do not align with dimensions.
        IndexError: If a dimension is invalid for the input rank.

    Note:
        Avoids CPU fallback by lowering ``narrow`` and ``cat`` to slice and concatenate.
        Static shifts and dimensions compile once per shape and shift configuration.
        Autograd expresses the backward pass as a roll with negated shifts.
    """
    # Validate inputs exactly like native torch.roll so error cases raise the correct
    # RuntimeError (matching the aten::roll TORCH_CHECK messages) rather than an
    # IndexError from shifts[0] during meta/dtype inference — see test_errors_roll.
    if len(shifts) == 0:
        raise RuntimeError("`shifts` required")
    if not dims:
        # dims empty -> native requires exactly one shift; flatten, roll dim 0, reshape back.
        if len(shifts) != 1:
            raise RuntimeError(f"shifts and dimensions must align. shifts: {len(shifts)}, dims:0")
        orig_shape = self.shape
        flat = self.reshape(-1)
        flat = _roll_one_dim(flat, shifts[0], 0)
        return flat.reshape(orig_shape)
    if len(shifts) != len(dims):
        raise RuntimeError(
            f"shifts and dimensions must align. shifts: {len(shifts)}, dims:{len(dims)}"
        )
    result = self
    for shift, dim in zip(shifts, dims, strict=False):
        result = _roll_one_dim(result, shift, dim)
    return result


@register_aten(["aten::cat", "aten::cat.out"], static_argnums=(1,))
def torch_cat(tensors, dim=0, out=None):
    """Concatenate tensors, omitting empty inputs when any input is nonempty.

    Args:
        tensors (Sequence[torch.Tensor]): Tensors to concatenate.
        dim (int, optional): Concatenation dimension. Defaults to ``0``.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Concatenated tensor.

    Note:
        Delegates when every tensor is empty and clones a sole nonempty tensor.
    """
    non_empty = [t for t in tensors if t.numel() > 0]
    if not non_empty:
        return torch.cat(tensors, dim)
    if len(non_empty) == 1:
        return non_empty[0].clone()
    return _cat_as_3d(non_empty, dim)


# Row limits of the rank-3 cat. TryCreateSlice in Transformations.cpp uses the same limits.
_SMALL_ROW_MIN_BYTES = 256
_SMALL_ROW_MAX_BYTES = 512


def _cat_as_3d(tensors, dim):
    """Run a last-dim cat of rank-4 tensors with 256-512 byte rows as a rank-3 cat.

    neuronx-cc is slow for the rank-4 form of this cat.
    """
    shape = tensors[0].shape
    if len(shape) != 4 or _wrap_dim(dim, 4) != 3:
        return torch.cat(tensors, dim)
    if any(t.shape[:-1] != shape[:-1] for t in tensors):
        return torch.cat(tensors, dim)
    row_bytes = (shape[2] * t.shape[-1] * t.element_size() for t in tensors)
    if not all(_SMALL_ROW_MIN_BYTES <= b <= _SMALL_ROW_MAX_BYTES for b in row_bytes):
        return torch.cat(tensors, dim)
    flat = torch.cat([t.reshape(-1, shape[2], t.shape[-1]) for t in tensors], 2)
    return flat.reshape(*shape[:-1], -1)


@register_aten(
    ["aten::stack", "aten::stack.out", "aten::_stack", "aten::_stack.out"],
    static_argnums=(1,),
)
def torch_stack(tensors, dim=0, out=None):
    """Stack tensors along a new dimension.

    Args:
        tensors (Sequence[torch.Tensor]): Tensors to stack.
        dim (int, optional): Dimension at which to insert the new axis. Defaults to ``0``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Stacked tensor.
    """
    return torch.stack(tensors, dim)


# @register_aten(["aten::vstack", "aten::vstack.out"])
def torch_vstack(tensors):
    """Stack tensors vertically.

    Args:
        tensors (Sequence[torch.Tensor]): Tensors to stack.

    Returns:
        torch.Tensor: Vertically stacked tensor.
    """
    return torch.vstack(tensors)


def _clamp_diagonal(x, diagonal):
    # A diagonal outside the int32 range lowers to a 64-bit constant, which neuronx-cc truncates.
    bound = max(x.shape[-2:], default=0)
    return max(-bound, min(diagonal, bound))


@register_aten(
    ["aten::triu", "aten::triu.out"],
    static_argnums=(1,),
    validate_static_inputs=_validate_float_promoting_out,
)
def torch_triu(m, diagonal=0, out=None):
    """Extract the upper triangular part of a matrix or batch of matrices.

    Args:
        m (torch.Tensor): Matrix or batch of matrices.
        diagonal (int, optional): Diagonal offset. Defaults to ``0``.
        out (torch.Tensor, optional): Validated output buffer accepted but not forwarded.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Upper triangular result.

    Raises:
        RuntimeError: If ``m`` has fewer than two dimensions or floating-point ``m`` uses a
            non-floating-point ``out``.
    """
    return torch.triu(m, _clamp_diagonal(m, diagonal))


@register_aten(
    ["aten::tril", "aten::tril.out"],
    static_argnums=(1,),
    validate_static_inputs=_validate_float_promoting_out,
)
def torch_tril(x, diagonal=0, out=None):
    """Extract the lower triangular part of a matrix or batch of matrices.

    Args:
        x (torch.Tensor): Matrix or batch of matrices.
        diagonal (int, optional): Diagonal offset. Defaults to ``0``.
        out (torch.Tensor, optional): Validated output buffer accepted but not forwarded.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Lower triangular result.

    Raises:
        RuntimeError: If ``x`` has fewer than two dimensions or floating-point ``x`` uses a
            non-floating-point ``out``.
    """
    return torch.tril(x, _clamp_diagonal(x, diagonal))


@register_aten(["aten::flip", "aten::flip.out"], static_argnums=(1,))
def torch_flip(x, dims, out=None):
    """Reverse tensor values along selected dimensions.

    Args:
        x (torch.Tensor): Tensor whose values are reversed.
        dims (Sequence[int]): Dimensions to reverse.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Tensor reversed along ``dims``.
    """
    # torch-mlir has no rank-0 flip pattern. A 0-d flip is a copy. Leave a bad or
    # repeated dim to torch.flip so it raises the CPU error.
    if x.dim() == 0 and len(dims) <= 1 and all(d in (0, -1) for d in dims):
        return x.clone()
    return torch.flip(x, dims)


@register_aten(["aten::constant_pad_nd"], static_argnums=(1, 2))
def torch_constant_pad_nd(input, pad, value=0):
    """Pad tensor dimensions with a constant value.

    Args:
        input (torch.Tensor): Tensor to pad.
        pad (Sequence[int]): Padding widths beginning with the last dimension.
        value (Number, optional): Fill value. Defaults to ``0``.

    Returns:
        torch.Tensor: Constant-padded tensor.
    """
    return torch.nn.functional.pad(input, pad, mode="constant", value=value)


def _check_reflection_pad_dims(input, valid_dims, padding, expected_pad_len, out=None):
    # A direct ``aten::reflection_padNd`` call must reject wrong-rank inputs and
    # wrong-length padding with the same messages as eager (the nn.* module path
    # is intercepted earlier by ``F.pad``'s own "Padding size N is not supported
    # for MD input tensor" check, so this only fires on the direct-aten path).
    if len(padding) != expected_pad_len:
        raise RuntimeError(
            f"padding size is expected to be {expected_pad_len}, but got: {len(padding)}"
        )
    if input.dim() not in valid_dims:
        lo, hi = valid_dims
        raise RuntimeError(
            f"Expected {lo}D or {hi}D (batch mode) tensor with possibly 0 batch "
            f"size and other non-zero dimensions for input, but got: {list(input.shape)}"
        )


@register_aten(
    ["aten::reflection_pad1d", "aten::reflection_pad1d.out"],
    static_argnums=(1,),
)
def torch_reflection_pad1d(input, padding, out=None):
    """Apply one-dimensional reflection padding.

    Args:
        input (torch.Tensor): Two- or three-dimensional input tensor.
        padding (Sequence[int]): Left and right padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Reflection-padded tensor.

    Raises:
        RuntimeError: If the input rank, padding length, or padding width is invalid.
    """
    _check_reflection_pad_dims(input, (2, 3), padding, 2)
    return torch.nn.functional.pad(input, padding, mode="reflect")


@register_aten(
    ["aten::reflection_pad2d", "aten::reflection_pad2d.out"],
    static_argnums=(1,),
)
def torch_reflection_pad2d(input, padding, out=None):
    """Apply two-dimensional reflection padding.

    Args:
        input (torch.Tensor): Three- or four-dimensional input tensor.
        padding (Sequence[int]): Left, right, top, and bottom padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Reflection-padded tensor.

    Raises:
        RuntimeError: If the input rank, padding length, or padding width is invalid.
    """
    _check_reflection_pad_dims(input, (3, 4), padding, 4)
    return torch.nn.functional.pad(input, padding, mode="reflect")


@register_aten(
    ["aten::reflection_pad3d", "aten::reflection_pad3d.out"],
    static_argnums=(1,),
)
def torch_reflection_pad3d(input, padding, out=None):
    """Apply three-dimensional reflection padding.

    Args:
        input (torch.Tensor): Four- or five-dimensional input tensor.
        padding (Sequence[int]): Left, right, top, bottom, front, and back padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Reflection-padded tensor.

    Raises:
        RuntimeError: If the input rank, padding length, or padding width is invalid.
    """
    _check_reflection_pad_dims(input, (4, 5), padding, 6)
    return torch.nn.functional.pad(input, padding, mode="reflect")


@register_aten(
    ["aten::reflection_pad1d_backward", "aten::reflection_pad1d_backward.grad_input"],
    static_argnums=(2,),
    output_params=("grad_input",),
)
def torch_reflection_pad1d_backward(grad_output, self, padding, grad_input=None):
    """Compute the input gradient for one-dimensional reflection padding.

    Args:
        grad_output (torch.Tensor): Gradient of the padded output.
        self (torch.Tensor): Original unpadded input.
        padding (Sequence[int]): Static left and right padding widths.
        grad_input (torch.Tensor, optional): Dispatch destination, unused here.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient with the same shape as ``self``.
    """
    return torch.ops.aten.reflection_pad1d_backward.default(grad_output, self, padding)


@register_aten(
    ["aten::reflection_pad2d_backward", "aten::reflection_pad2d_backward.grad_input"],
    static_argnums=(2,),
    output_params=("grad_input",),
)
def torch_reflection_pad2d_backward(grad_output, self, padding, grad_input=None):
    """Compute the input gradient for two-dimensional reflection padding.

    Args:
        grad_output (torch.Tensor): Gradient of the padded output.
        self (torch.Tensor): Original unpadded input.
        padding (Sequence[int]): Static left, right, top, and bottom padding widths.
        grad_input (torch.Tensor, optional): Dispatch destination, unused here.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient with the same shape as ``self``.
    """
    return torch.ops.aten.reflection_pad2d_backward.default(grad_output, self, padding)


@register_aten(
    ["aten::reflection_pad3d_backward", "aten::reflection_pad3d_backward.grad_input"],
    static_argnums=(2,),
    output_params=("grad_input",),
)
def torch_reflection_pad3d_backward(grad_output, self, padding, grad_input=None):
    """Compute the input gradient for three-dimensional reflection padding.

    Args:
        grad_output (torch.Tensor): Gradient of the padded output.
        self (torch.Tensor): Original unpadded input.
        padding (Sequence[int]): Static padding widths for all three dimensions.
        grad_input (torch.Tensor, optional): Dispatch destination, unused here.
            Defaults to ``None``.

    Returns:
        torch.Tensor: Gradient with the same shape as ``self``.
    """
    return torch.ops.aten.reflection_pad3d_backward.default(grad_output, self, padding)


@register_aten(["aten::replication_pad1d", "aten::replication_pad1d.out"], static_argnums=(1,))
def torch_replication_pad1d(input, padding, out=None):
    """Apply one-dimensional replication padding.

    Args:
        input (torch.Tensor): Two- or three-dimensional input tensor.
        padding (Sequence[int]): Left and right padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Replication-padded tensor.
    """
    return torch.nn.functional.pad(input, padding, mode="replicate")


@register_aten(["aten::replication_pad2d", "aten::replication_pad2d.out"], static_argnums=(1,))
def torch_replication_pad2d(input, padding, out=None):
    """Apply two-dimensional replication padding.

    Args:
        input (torch.Tensor): Three- or four-dimensional input tensor.
        padding (Sequence[int]): Left, right, top, and bottom padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Replication-padded tensor.
    """
    return torch.nn.functional.pad(input, padding, mode="replicate")


@register_aten(
    ["aten::replication_pad3d", "aten::replication_pad3d.out"],
    static_argnums=(1,),
)
def torch_replication_pad3d(input, padding, out=None):
    """Apply three-dimensional replication padding.

    Args:
        input (torch.Tensor): Four- or five-dimensional input tensor.
        padding (Sequence[int]): Left, right, top, bottom, front, and back padding widths.
        out (torch.Tensor, optional): Output tensor accepted but not forwarded by
            this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Replication-padded tensor.
    """
    return torch.nn.functional.pad(input, padding, mode="replicate")


# Note: aten::_pad_circular is not registered here because it's marked as
# CompositeImplicitAutograd in PyTorch. Registering it would intercept the operation
# before PyTorch can decompose it into CopySlices operations, breaking the autograd
# chain. By not registering it, PyTorch naturally decomposes circular padding and
# preserves grad_fn=<CopySlices>.


@register_aten(["aten::repeat", "aten::repeat.out"], static_argnums=(1,), output_params=("out",))
def torch_repeat(x, repeats, out=None):
    """Repeat tensor data along each dimension.

    Args:
        x (torch.Tensor): Tensor whose data is repeated.
        repeats (Sequence[int]): Per-dimension counts; extra leading counts add dimensions.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Repeated tensor.
    """
    return x.repeat(repeats)


# NOTE: repeat_interleave.self_int and repeat_interleave.self_Tensor are NOT registered
# because they are CompositeImplicitAutograd ops that naturally decompose with autograd preserved.
# - self_int decomposes to: unsqueeze -> expand -> clone -> flatten (grad_fn=<ViewBackward0>)
# - self_Tensor decomposes to: index_select (grad_fn=<IndexSelectBackward0>)
# Registering them would break the autograd chain.
# Reference: https://github.com/pytorch/pytorch/blob/8e65dfa6f2c451dc3c71d76d68796d1271c72772/aten/src/ATen/native/Repeat.cpp#L54


# Above this many (output_size x len(repeats)) compare elements, use a binary search.
_RI_COMPARE_MAX_ELEMS = 1 << 24
# fp32 holds every integer up to 2**24, so the fp32 cumsum and arange are exact up to it.
_RI_FP32_EXACT_MAX = 1 << 24


def _repeat_interleave_size_error_handler(ctx):
    """Raise the ATen size error for a failed in-graph ``sum(repeats) == output_size`` check."""
    raise RuntimeError("allocated size does not match required size")


def _repeat_interleave_indices(repeats, output_size, check_size):
    """Repeated source indices in ``[0, len(repeats))`` without a host read.

    Args:
        repeats (torch.Tensor): One-dimensional repetition counts.
        output_size (int): Output length.
        check_size (bool): Fault in-graph when ``sum(repeats) != output_size``.

    Returns:
        torch.Tensor: Indices in the dtype of ``repeats``.
    """
    n = repeats.shape[0]
    # The device int cumsum loses values >= 256 when n > 128 and n % 128 != 0. fp32 does not.
    cumsum = torch.cumsum(repeats.to(torch.float32), dim=0)
    pos = torch.arange(output_size, device=repeats.device, dtype=cumsum.dtype)
    if n * output_size <= _RI_COMPARE_MAX_ELEMS:
        ids = (pos.unsqueeze(1) >= cumsum.unsqueeze(0)).sum(1, dtype=torch.int32)
    else:
        ids = torch.searchsorted(cumsum, pos, right=True).to(torch.int32)
    ids = ids.clamp(0, n - 1)
    if check_size:
        ids = ids + assert_index_in_bounds(cumsum[-1:] - output_size, 1, lo=0)
    return ids.to(repeats.dtype)


@register_aten(
    [
        "aten::repeat_interleave.Tensor",
        "aten::repeat_interleave.Tensor_out",
    ],
    static_argnames=("output_size", "check_size"),
    preprocessing=Preprocessing.VALUE_DEPENDENT,
    # An explicit output_size makes the call shape-only, so the dispatcher can cache it.
    cache_if_set_argnames=("output_size",),
    error_handler=_repeat_interleave_size_error_handler,
)
def torch_repeat_interleave_tensor(repeats, output_size=None, out=None):
    """Prepare a repeat-interleave index lowering.

    Args:
        repeats (torch.Tensor): Repetition count for each source index.
        output_size (int, optional): Expected number of output indices. Defaults to ``None``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        tuple: Lowering callable, ``(repeats,)`` positional arguments, and keyword arguments.

    Raises:
        RuntimeError: On a lowering where ``output_size`` differs from the sum of ``repeats``.
        NotImplementedError: If ``output_size`` is more than ``2**24``. The op then runs on CPU.

    Note:
        Without ``output_size`` the size is read on the host and the op re-lowers each call.
        With ``output_size`` the lowering is cached: only a cache miss reads the sum on the
        host, and every execution checks it in-graph.
    """
    if repeats.dim() != 1:
        raise RuntimeError("repeat_interleave only accept 1D vector as repeat")
    check_size = output_size is not None
    # The device sum is not exact above 2**24.
    total = int(repeats.cpu().sum()) if repeats.numel() else 0
    if output_size is None:
        output_size = total
    elif output_size != total:
        raise RuntimeError("allocated size does not match required size")
    if output_size > _RI_FP32_EXACT_MAX:
        raise NotImplementedError(
            f"repeat_interleave output_size={output_size} is more than 2**24. The neuron lowering "
            "uses fp32 indices, which are not exact above 2**24. Compute on CPU."
        )

    def repeat_interleave_fn(repeats, output_size=None, check_size=False):
        """Build repeated source indices.

        Args:
            repeats (torch.Tensor): Repetition count for each source index.
            output_size (int, optional): Number of output indices. Defaults to ``None``.
            check_size (bool, optional): Check ``sum(repeats) == output_size`` in-graph.
                Defaults to ``False``.

        Returns:
            torch.Tensor: One-dimensional repeated source indices in the dtype of ``repeats``.
        """
        return _repeat_interleave_indices(repeats, output_size, check_size)

    return (
        repeat_interleave_fn,
        (repeats,),
        {"output_size": output_size, "check_size": check_size},
    )

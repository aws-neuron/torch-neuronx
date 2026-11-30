"""Indexing, slicing, and selection operations."""

import math

import torch
from torch._prims_common import canonicalize_dim

from torch_neuronx.dtype_utils import torch_dtype_to_scalar_type_name, torch_dtype_to_type_meta_name
from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds
from torch_neuronx.python_ops.nki_kernels.scatter_add import _has_nki_dedup_scatter_add
from torch_neuronx.utils import get_logical_neuron_cores, skip_op_preconditions

from ... import one_hot_reduce
from ..operation_registry import Preprocessing, register_aten
from ..validation import validate_inplace_broadcast
from .unary import _validate_float_promoting_out


def convert_indices(indices):
    """Convert index entries to the representation used by Neuron lowering.

    Args:
        indices (list[torch.Tensor | None]): Index tensors and ``None`` placeholders.

    Returns:
        tuple: Boolean indices expanded with ``nonzero``; other tensors moved to the Neuron device.
    """
    integer_indices = []
    for index in indices:
        if index is None:
            integer_indices.append(index)
        elif index.dtype == torch.bool:
            integer_indices.extend(torch.nonzero(index, as_tuple=True))
        else:
            integer_indices.append(index.to("neuron"))
    return tuple(integer_indices)


def index_checking(tensor, indices):
    """Reject floating-point tensors used as indices.

    Args:
        tensor (torch.Tensor): Indexed tensor, retained for callback compatibility.
        indices (list[torch.Tensor | None]): Index entries to validate.

    Raises:
        IndexError: If an index tensor has a floating-point dtype.

    Note:
        Bounds checking runs in-graph to avoid a host synchronization.
    """
    for _, idx in enumerate(indices):
        if idx is None or idx.dtype == torch.bool:
            continue

        # Index dtype check
        if idx.is_floating_point():
            raise IndexError("tensors used as indices must be long, int, byte or bool tensors")


def _device_bounds_check(data, dim, index, *, wrap) -> torch.Tensor:
    """Device bounds check (no host sync); returns the checked index.

    Int32-exact, any ``dim``, any dim size. The check window is [-n, n) for wrap
    ops (negatives accepted) or [0, n) otherwise, applied directly via the
    kernel's lower bound (no host ``torch.where`` normalization). On an OOB fault
    the runtime invokes the op's registered ``error_handler`` (with the op's
    inputs reconstructed from the OperationContext) to raise the exact
    op-specific exception; no host precondition is needed.

    Issued inside the op's compute_fn: the caller MUST consume the returned
    index (the data dependency keeps the in-graph check alive through DCE — see
    bound_check._mask_bounds_check).
    """
    ndim = data.dim()
    # 0-d (scalar) self has an effective bound of 1 (one addressable element);
    # this also avoids a `dim % 0`. n == 0 (empty dim) is handled by the kernel
    # (every index is out of [0, 0) -> faults).
    n = data.shape[dim % ndim] if ndim >= 1 else 1

    return assert_index_in_bounds(index, n, lo=(-n if wrap else 0))


def _assert_no_internal_overlap(tensor, op_name=""):
    """Raise RuntimeError if tensor has internal memory overlap.

    Matches CPU PyTorch's ``assert_no_internal_overlap`` semantics: a tensor
    whose strides cause multiple elements to alias the same memory location
    cannot be used as an output.
    """
    if tensor is None:
        return
    for stride, size in zip(tensor.stride(), tensor.shape, strict=False):
        if stride == 0 and size > 1:
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to "
                "tensor refers to a single memory location. Please clone() the "
                "tensor before performing the operation."
            )


def _validate_index_select(x, dim, index, out=None):
    """Validate index_select dtypes on raw args."""
    if index.dtype not in [torch.int32, torch.int64]:
        raise TypeError("index_select(): Expected dtype int32 or int64 for index")


def _index_select_error_handler(ctx):
    """Raise index_select's exact out-of-bounds exception on an OOB device fault
    (see op_error_handlers.py). index_select uses a fixed message with no index
    value, so the context is not needed."""
    raise IndexError("index out of range in self")


@register_aten(
    ["aten::index_select", "aten::index_select.out"],
    static_argnums=(1,),
    preprocessing=Preprocessing.SHAPE_ONLY,
    validate_static_inputs=_validate_index_select,
    error_handler=_index_select_error_handler,
)
def torch_index_select(x, dim, index, out=None):
    """Prepare an index-select operation for shape-only preprocessing.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension to index.
        index (torch.Tensor): Scalar or one-dimensional integer indices.
        out (torch.Tensor, optional): Output tensor checked for overlap. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, and empty keyword arguments.

    Raises:
        IndexError: If ``index`` has invalid rank or contains an out-of-bounds value.
        RuntimeError: If scalar input receives multiple indices or ``out`` overlaps internally.
        TypeError: If ``index`` is not ``int32`` or ``int64``.
    """
    _assert_no_internal_overlap(out)
    if index.dim() == 0:
        index = index.reshape(1)
    elif index.dim() != 1:
        raise IndexError("index_select(): Index is supposed to be a vector")

    # 0-d (scalar) input: at most one index is allowed. This check is
    # shape-based, so it is safe at trace time (shape is part of the compile
    # cache key -> a different numel re-traces and re-checks). The *value*
    # bounds check must NOT be eager here: this function only runs on a cache
    # miss, so a value-dependent host check is skipped when a same-shape call
    # (e.g. index [0], then [1]) hits the cache. The bounds are enforced
    # in-graph below for every rank: for 0-d self the effective bound is 1
    # (window [-1, 1)), see _device_bounds_check.
    if not skip_op_preconditions() and x.dim() == 0 and index.numel() > 1:
        raise RuntimeError(
            f"index_select(): Index to scalar can have only 1 value, got {index.numel()} value(s)"
        )

    def index_select_fn(x, dim, index):
        """Select indexed values after enforcing bounds in the compiled graph.

        Args:
            x (torch.Tensor): Input tensor.
            dim (int): Dimension to index.
            index (torch.Tensor): Integer indices.

        Returns:
            torch.Tensor: Values selected from ``x``.

        Raises:
            IndexError: If ``index`` contains an out-of-bounds value.
        """
        # In-graph bounds check (no host sync): the gather consumes the checked
        # index, so the check survives DCE and faults on an OOB index;
        # _index_select_error_handler then surfaces the exact exception.
        # Window [-n, n) matches the host check (n == 1 for 0-d self).
        # Skipped under skip_op_preconditions.
        if not skip_op_preconditions():
            index = _device_bounds_check(x, dim, index, wrap=True)
            if x.dim() == 0:
                # A gather from 0-d self folds to a reshape (any in-bounds
                # index selects the single element), dropping the checked
                # index — the backend then dead-stores the whole check (the
                # HLO-level has_side_effect attr does not survive NKI inlining,
                # see neuronx-cc DeadCodeElim/eliminateDeadStore). Consume the
                # checked index through a gather the compiler CANNOT fold: pad
                # self to 2 rows and gather with clamp(index, min=0) — a
                # runtime index into a size-2 dim. Valid checked values
                # {-1, 0} both clamp to row 0 (== x); an OOB value faults in
                # the check before this gather's result is consumed.
                x2 = torch.cat([x.reshape(1), torch.zeros_like(x.reshape(1))])
                idx0 = torch.clamp(index, min=0)
                return torch.index_select(x2, 0, idx0).reshape(x.shape)
        return torch.index_select(x, dim, index)

    return index_select_fn, (x, dim, index), {}


def _validate_index_copy(x, dim, indexes, source, out=None):
    """Validate index_copy dtypes on raw args."""
    if indexes.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("index_copy_(): Expected a long tensor for index, but got Float")


@register_aten(
    ["aten::index_copy", "aten::index_copy_", "aten::index_copy.out"],
    static_argnums=(1,),
    validate_static_inputs=_validate_index_copy,
)
def torch_index_copy(x, dim, indexes, source, out=None):
    """Copy source values into selected indices.

    Args:
        x (torch.Tensor): Destination tensor.
        dim (int): Dimension to index.
        indexes (torch.Tensor): Integer destination indices.
        source (torch.Tensor): Values to copy.
        out (torch.Tensor, optional): Output buffer accepted but not forwarded. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Copy of ``x`` with selected values replaced.

    Raises:
        IndexError: If ``dim`` is invalid, an index is out of bounds, or scalar ``source`` is
            paired with multiple index values.
        RuntimeError: If ``indexes`` does not have an integer dtype.
        ValueError: If ``source`` has an incompatible shape.
    """
    # 0-d tensor: index_copy on a scalar is valid when dim=0, index has
    # exactly one element (value 0), and source is also 0-d.  CPU PyTorch
    # handles this by treating the scalar as a 1-element container.
    # Skip the shape validation that assumes at least 1 dimension, but
    # still reject the cases CPU rejects (e.g. multiple indices into a
    # single-element scalar destination when source is also a scalar).
    if x.dim() == 0:
        if source.dim() == 0 and indexes.numel() > 1:
            raise IndexError(
                f"index_copy_(): When source is scalar, index should "
                f"have one element (got {indexes.numel()})"
            )
    else:
        actual_dim = dim if dim >= 0 else x.dim() + dim
        expected_shape = list(x.shape)
        expected_shape[actual_dim] = indexes.numel()
        if x.dim() == 1 and source.dim() == 0 and indexes.numel() == 1:
            source = source.reshape(1)
        elif list(source.shape) != expected_shape:
            raise ValueError(
                f"Incompatible shapes for broadcasting: {tuple(source.shape)}"
                f" and requested shape {tuple(expected_shape)}"
            )
    return torch.index_copy(x, dim, indexes, source)


# The nkilib kernel compares row indices as fp32, which is exact below 2^24.
_NKI_INDEX_ADD_MAX_ROWS = 1 << 24
# The NKI path copies the input once more than the StableHLO scatter. With 8192-wide rows, that
# copy costs more than the faster kernel saves below one source row for each 4 input rows.
_NKI_INDEX_ADD_MAX_ROWS_PER_SOURCE_ROW = 4


@register_aten(
    ["aten::index_add", "aten::index_add_", "aten::index_add.out"],
    static_argnums=(1,),
    static_argnames=("alpha",),
    validate_static_inputs=_validate_float_promoting_out,
)
def torch_index_add(x, dim, index, source, alpha=1, out=None):
    """Add scaled source values at selected indices.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension to index.
        index (torch.Tensor): Integer destination indices.
        source (torch.Tensor): Values to add.
        alpha (Number, optional): Source multiplier. Defaults to ``1``.
        out (torch.Tensor, optional): Output buffer validated but not forwarded. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Indexed addition result.

    Raises:
        RuntimeError: If floating-point ``x`` has a non-floating-point ``out``.
    """
    # A StableHLO scatter is several times slower than the NKI kernel for repeated rows.
    if (
        _has_nki_dedup_scatter_add
        and x.dim() == 2
        and index.dim() == 1
        and dim in (0, -2)
        and alpha == 1
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and source.dtype == x.dtype
        and index.dtype in (torch.int32, torch.int64)
        and source.shape == (index.numel(), x.shape[1])
        and x.shape[0] <= _NKI_INDEX_ADD_MAX_ROWS_PER_SOURCE_ROW * index.numel()
        and 0 < x.shape[0] < _NKI_INDEX_ADD_MAX_ROWS
        and x.shape[1] % int(get_logical_neuron_cores()) == 0
    ):
        from torch_neuronx.python_ops.nki_kernels.scatter_add import scatter_add_dedup_

        if not skip_op_preconditions():
            index = assert_index_in_bounds(index, x.shape[0])
        out = x.clone()
        scatter_add_dedup_(out, index.to(torch.int32), source)
        return out
    return torch.index_add(x, dim, index, source, alpha=alpha)


def lift_scalar_operands(*operands):
    """Lift 0-d operands to rank 1 when gather/scatter ranks mix 0 and 1.

    ATen treats every 0-d operand of gather, scatter and scatter_add as rank 1
    (``ensure_nonempty_dim``), so a 0-d input, index or src can meet a 1-d one.
    The StableHLO conversion needs equal ranks ("`index` and `input` param should
    have the same rank"). Non-tensor operands pass through.

    Args:
        *operands: The op's tensor operands, in any order.

    Returns:
        tuple: The operands, with 0-d tensors reshaped to rank 1 when lifted, and
        whether any were lifted. When lifted, ``dim`` is 0 and the caller restores
        the ATen result rank.
    """
    ranks = [t.dim() for t in operands if isinstance(t, torch.Tensor)]
    if min(ranks) == max(ranks) or max(ranks) > 1:
        return operands, False
    lifted = tuple(
        t.reshape(1) if isinstance(t, torch.Tensor) and t.dim() == 0 else t for t in operands
    )
    return lifted, True


def _validate_index_fill(self, dim, index, value, out=None, **_kwargs):
    if index.dtype != torch.int64:
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    if isinstance(value, torch.Tensor) and value.dim() != 0:
        raise RuntimeError(
            "index_fill_ only supports a 0-dimensional value tensor, but got tensor "
            f"with {value.dim()} dimension(s)."
        )
    value_is_complex = isinstance(value, complex) or (
        isinstance(value, torch.Tensor) and value.is_complex()
    )
    if value_is_complex and not self.is_complex():
        raise RuntimeError(
            "index_fill_(): Converting complex Scalar to non-complex type is not supported"
        )


@register_aten(
    [
        "aten::index_fill.int_Scalar",
        "aten::index_fill.int_Tensor",
        "aten::index_fill.int_Scalar_out",
        "aten::index_fill.int_Tensor_out",
        "aten::index_fill_.int_Scalar",
        "aten::index_fill_.int_Tensor",
    ],
    static_argnums=(1,),
    validate_static_inputs=_validate_index_fill,
)
def torch_index_fill(self, dim, index, value, out=None):
    """Fill selected indices with a scalar value.

    Args:
        self (torch.Tensor): Input tensor.
        dim (int): Dimension to index.
        index (torch.Tensor): ``int64`` destination indices.
        value (Number or torch.Tensor): Scalar fill value.
        out (torch.Tensor, optional): Output buffer accepted but not forwarded. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Filled copy of ``self``.

    Raises:
        IndexError: If ``index`` is not ``int64``.
        RuntimeError: If a tensor value is non-scalar or complex for a real input.
    """
    # index_copy needs source.dtype == self.dtype; index_fill does not promote.
    if isinstance(value, torch.Tensor) and value.dtype != self.dtype:
        value = value.to(self.dtype)
    return torch.index_fill(self, dim, index, value)


def _validate_gather(x, dim, index, *, sparse_grad=False, out=None):
    """Apply the out= and index-size checks ATen makes before gather runs."""
    out_tensor = out[0] if isinstance(out, tuple | list) and out else out
    if isinstance(out_tensor, torch.Tensor) and out_tensor.dtype != x.dtype:
        expected = torch_dtype_to_type_meta_name(x.dtype) or x.dtype
        actual = torch_dtype_to_type_meta_name(out_tensor.dtype) or out_tensor.dtype
        raise RuntimeError(
            f"Expected out tensor to have dtype {expected}, but got {actual} instead"
        )
    if x.dim() > 0 and index.dim() == x.dim():
        axis = dim % x.dim()
        for other in range(x.dim()):
            if other != axis and index.size(other) > x.size(other):
                raise RuntimeError(
                    f"Size does not match at dimension {other} expected index "
                    f"{list(index.shape)} to be no larger than self {list(x.shape)} "
                    f"apart from dimension {axis}"
                )
    # Every index is out of bounds on an empty gather axis. stablehlo.gather fails to
    # lower a zero-sized operand, so raise CPU's error for the first index here (this
    # validator sees the real tensors, so the value can be read).
    if x.dim() > 0 and x.size(dim % x.dim()) == 0 and index.numel() > 0:
        first = index.reshape(-1)[0].item()
        raise RuntimeError(
            f"index {first} is out of bounds for dimension {dim % x.dim()} with size 0"
        )


def _gather_index_bcast_dims(x, dim, index):
    """Return the dims where the index is broadcast. Return None if there is no such dim.

    out[i] = x[i with i_dim = index[i]]. If the index is constant over each other dim
    where x varies, out reads rows of x that index selects. C++ PreprocessArgs makes the
    index dense, so the decision must use the caller's strides.
    """
    if x.dim() == 0 or index.dim() != x.dim() or index.numel() == 0 or x.is_complex():
        return None
    if index.dtype not in (torch.int32, torch.int64):
        return None
    if not -x.dim() <= dim < x.dim():
        return None
    dim = dim % x.dim()
    bcast = []
    for d in range(x.dim()):
        if d == dim or index.size(d) == 1:
            continue
        if index.stride(d) == 0:
            bcast.append(d)
        elif x.stride(d) != 0:
            return None
    return tuple(bcast) or None


def _gather_rows_fn(x, dim, index, index_bcast_dims):
    out_shape = index.shape
    ndim = x.dim()
    dim = dim % ndim
    for d in range(ndim):
        if d in index_bcast_dims:
            x = x.narrow(d, 0, index.size(d))
            index = index.narrow(d, 0, 1)
        elif d != dim:
            x = x.narrow(d, 0, 1)
    rows = x.index_select(dim, index.reshape(-1))
    rows = rows.reshape(*x.shape[:dim], *index.shape, *x.shape[dim + 1 :])
    # Put each x dim next to its index dim. One of each pair has size 1.
    order = []
    for d in range(ndim):
        order.append(dim + d)
        if d != dim:
            order.append(d if d < dim else ndim + d - 1)
    return rows.permute(order).reshape(out_shape).contiguous()


def _gather_broadcast(x, dim, index, *, sparse_grad=False):
    """Run a row-lookup gather as eager index_select on the compact index.

    Returns:
        torch.Tensor | None: The gathered values, or ``None`` to use the compiled gather.
    """
    index_bcast_dims = _gather_index_bcast_dims(x, dim, index)
    if index_bcast_dims is None:
        return None
    _validate_gather(x, dim, index)
    return _gather_rows_fn(x, dim, index, index_bcast_dims)


@register_aten(
    ["aten::gather", "aten::gather.out"],
    static_argnums=(1,),
    validate_static_inputs=_validate_gather,
    broadcast_fn=_gather_broadcast,
)
def torch_gather(x, dim, index, *, sparse_grad=False, out=None):
    """Gather values along one dimension.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension to gather.
        index (torch.Tensor): Indices of values to gather.
        sparse_grad (bool, optional): Accepted for schema compatibility. Defaults to ``False``.
        out (torch.Tensor, optional): Destination populated and returned by registered dispatch;
            ignored by this function body and not forwarded to ``torch.gather``. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Gathered values with scalar ranks normalized to ATen behavior.

    Raises:
        RuntimeError: If ``out`` has the wrong dtype or non-gather dimensions are too large.
    """
    # stablehlo.gather crashes on a zero-sized operand, and an empty index needs no
    # gather: the result is empty with the index's shape.
    # TODO: Raise CPU's "index i is out of bounds for dimension d with size 0" for an
    # empty input with a non-empty index, which still reaches stablehlo.gather and fails
    # to lower. CPU's message names the index value, so the check belongs in input
    # validation (real tensors), not in this traced body (P537086946).
    if index.numel() == 0:
        return x.new_zeros(index.shape)
    # The gather result follows the index rank.
    (x1, index1), lifted = lift_scalar_operands(x, index)
    if lifted:
        canonicalize_dim(1, dim)  # ATen treats the 0-d operands as rank 1
        result = torch.gather(x1, 0, index1)
        return result.reshape(()) if index.dim() == 0 else result
    return torch.gather(x, dim, index)


def _scatter_error_handler(ctx):
    """Raise scatter's exact out-of-bounds exception. Invoked by the C++ error
    path on an OOB device fault (see op_error_handlers.py) with a lazy context
    over scatter's inputs (x, dim, index, value/src) — it does not re-run the
    op. Only the index is copied to CPU; the size comes from metadata. Negatives
    are accepted in [-size, size) to match scatter.
    """
    dim = ctx.scalar(1)
    shape = ctx.shape(0)
    size = shape[dim] if len(shape) > 0 else 1
    index = ctx.tensor(2)
    raise RuntimeError(
        f"index {torch.max(index.abs()).item()} is out of "
        f"bounds for dimension {dim} with size {size}"
    )


@register_aten(
    ["aten::scatter", "aten::scatter.value_out"],
    static_argnums=(1,),
    preprocessing=Preprocessing.SHAPE_ONLY,
    error_handler=_scatter_error_handler,
    validate_static_inputs=_validate_float_promoting_out,
)
def torch_scatter_value(x, dim, index, value, out=None):
    """Prepare scalar-value scatter for shape-only preprocessing.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension to scatter along.
        index (torch.Tensor): Destination indices.
        value (Number or torch.Tensor): Value to scatter.
        out (torch.Tensor, optional): Output buffer forwarded to the compute function. Defaults to
            ``None``.

    Returns:
        tuple: Compute function, normalized arguments, and output keyword arguments.

    Raises:
        RuntimeError: If an index is out of bounds or floating-point ``x`` has a
            non-floating-point ``out``.
    """
    # Convert scalar to tensor with matching dtype
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value, dtype=x.dtype, device=x.device)

    def torch_scatter_value_fn(x, dim, index, value, out=None):
        """Scatter value entries after enforcing bounds in-graph.

        Args:
            x (torch.Tensor): Input tensor.
            dim (int): Dimension to scatter along.
            index (torch.Tensor): Destination indices.
            value (torch.Tensor): Values to scatter.
            out (torch.Tensor, optional): Accepted but not forwarded. Defaults to ``None``.

        Returns:
            torch.Tensor: Scatter result.

        Raises:
            RuntimeError: If ``index`` contains an out-of-bounds value.
        """
        form = one_hot_reduce.plan(x, dim, index, value, op="assign")
        if form is one_hot_reduce.Form.LAST_DIM:
            return one_hot_reduce.apply(form, x, index, value, op="assign")
        # In-graph bounds check: scatter consumes the checked index (keeps the
        # check alive through DCE, ordered before the scatter).
        if not skip_op_preconditions():
            index = _device_bounds_check(x, dim, index, wrap=True)
        if value.dim() == 0:
            # without expanding, we hit dimension mismatch issues
            value = value.expand_as(index)
        if value.dtype != x.dtype:
            value = value.to(x.dtype)
        (x1, index1, value1), lifted = lift_scalar_operands(x, index, value)
        if lifted:
            canonicalize_dim(1, dim)  # ATen treats the 0-d operands as rank 1
            return torch.scatter(x1, 0, index1, value1).reshape(x.shape)
        return torch.scatter(x, dim, index, value)

    return torch_scatter_value_fn, (x, dim, index, value), {"out": out}


@register_aten(
    [
        "aten::scatter.src",
        "aten::scatter.src_out",
        "aten::scatter.reduce",
        "aten::scatter.value_reduce_out",
        "aten::scatter.reduce_out",
    ],
    static_argnums=(1,),
    static_argnames=("reduce",),
    preprocessing=Preprocessing.SHAPE_ONLY,
    error_handler=_scatter_error_handler,
)
def torch_scatter_src(x, dim, index, src, out=None, reduce=None):
    """Prepare source-tensor scatter for shape-only preprocessing.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension to scatter along.
        index (torch.Tensor): Destination indices.
        src (torch.Tensor or Number): Source values.
        out (torch.Tensor, optional): Output buffer forwarded to the compute function. Defaults to
            ``None``.
        reduce (str, optional): ``"add"`` or ``"multiply"`` reduction. Defaults to ``None``.

    Returns:
        tuple: Compute function, arguments, and output or reduction keyword arguments.

    Raises:
        RuntimeError: If ``reduce`` is unsupported or an index is out of bounds.

    Note:
        ``"multiply"`` does not combine duplicate destinations before multiplying by ``x``.
    """

    def torch_scatter_src_fn(x, dim, index, src, out=None, reduce=None):
        """Scatter source values with optional reduction and in-graph bounds checks.

        Args:
            x (torch.Tensor): Input tensor.
            dim (int): Dimension to scatter along.
            index (torch.Tensor): Destination indices.
            src (torch.Tensor or Number): Source values.
            out (torch.Tensor, optional): Accepted but not forwarded. Defaults to ``None``.
            reduce (str, optional): ``"add"`` or ``"multiply"`` reduction. Defaults to ``None``.

        Returns:
            torch.Tensor: Scatter result.

        Raises:
            RuntimeError: If ``reduce`` is unsupported or an index is out of bounds.

        Note:
            ``"multiply"`` does not combine duplicate destinations before multiplying by ``x``.
        """
        # In-graph bounds check: scatter consumes the checked index.
        if not skip_op_preconditions():
            index = _device_bounds_check(x, dim, index, wrap=True)
        if isinstance(src, torch.Tensor) and src.dim() == 0:
            # without expanding, we hit dimension mismatch issues
            src = src.expand_as(index)
        (x1, index1, src1), lifted = lift_scalar_operands(x, index, src)
        if lifted:
            canonicalize_dim(1, dim)  # ATen treats the 0-d operands as rank 1
            return _scatter_src(x1, 0, index1, src1, reduce).reshape(x.shape)
        return _scatter_src(x, dim, index, src, reduce)

    def _scatter_src(x, dim, index, src, reduce):
        if reduce is None:
            return torch.scatter(x, dim, index, src)

        # Fallback/workaround for unsupported reduce operations
        if reduce == "add":
            # scatter_add requires a tensor src whose dtype matches x.dtype.
            # Upstream scatter(..., reduce='add') tolerates dtype mismatches
            # (e.g. scalar float src with integer self, or a 0-dim src tensor
            # of a different dtype), so replicate that behavior here by
            # casting src to x.dtype before dispatching to scatter_add.
            if not isinstance(src, torch.Tensor):
                src = torch.full_like(index, src, dtype=x.dtype)
            if src.dtype != x.dtype:
                src = src.to(x.dtype)
            return torch.scatter_add(x, dim, index, src)
        elif reduce == "multiply":
            # Use scatter with multiplication: multiplier = ones at positions
            # that aren't scattered, src at positions that are. Upstream
            # scatter(..., reduce='multiply') tolerates dtype mismatches, so
            # normalize src to x.dtype here so the inner scatter doesn't fail
            # the meta-level self.dtype == src.dtype check.
            if not isinstance(src, torch.Tensor):
                src = torch.full_like(index, src, dtype=x.dtype)
            if src.dtype != x.dtype:
                src = src.to(x.dtype)
            ones = torch.ones_like(x)
            multiplier = torch.scatter(ones, dim, index, src)
            return x * multiplier
        else:
            raise RuntimeError(f"reduce argument must be either add or multiply. Got {reduce}")

    # handle out and reduce kwargs
    out_kwargs = {}
    if out is not None:
        out_kwargs["out"] = out
    if reduce is not None:
        if reduce not in ("add", "multiply"):
            raise RuntimeError(f"reduce argument must be either add or multiply. Got {reduce}")
        out_kwargs["reduce"] = reduce

    return torch_scatter_src_fn, (x, dim, index, src), out_kwargs


@register_aten(
    ["aten::masked_select", "aten::masked_select.out", "aten::masked_select.Tensor_out"],
    static_argnums=(2,),
    preprocessing=Preprocessing.VALUE_DEPENDENT,
    # Output size is mask.sum().item(), which the raw cache key cannot capture, so
    # re-lower every call and key on the resolved size. That size usually differs
    # per call, so the NEFF recompiles whenever the count changes.
    validate_static_inputs=_validate_float_promoting_out,
)
def torch_masked_select(x, mask, out=None):
    """Prepare masked selection using a value-dependent output size.

    Args:
        x (torch.Tensor): Input tensor.
        mask (torch.Tensor): Boolean selection mask broadcastable with ``x``.
        out (torch.Tensor, optional): Validated output buffer forwarded to the compute function.
            Defaults to ``None``.

    Returns:
        tuple: Compute function, arguments including the selected size, and output keywords.

    Raises:
        RuntimeError: If ``mask`` is not Boolean, the inputs cannot broadcast, or floating-point
            ``x`` has a non-floating-point ``out``.
    """
    if mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_select: expected BoolTensor for mask, but got {mask.dtype} tensor"
        )
    size = mask.sum().item()

    # Correct size after broadcast outside kernel function to ensure it is traced correctly
    broadcast_shape = torch.broadcast_shapes(x.shape, mask.shape)
    size = int(size * broadcast_shape.numel() / mask.shape.numel())

    def masked_select_fn(x, mask, size, out=None):
        """Select broadcast input values at true mask positions.

        Args:
            x (torch.Tensor): Input tensor.
            mask (torch.Tensor): Boolean selection mask broadcastable with ``x``.
            size (int): Number of selected output elements.
            out (torch.Tensor, optional): Accepted but not forwarded. Defaults to ``None``.

        Returns:
            torch.Tensor: One-dimensional selected values.

        Raises:
            RuntimeError: If ``x`` and ``mask`` cannot broadcast.
        """
        broadcast_shape = torch.broadcast_shapes(x.shape, mask.shape)

        # A 0-d broadcast shape (both self and mask are scalars) has no
        # coordinate axes, which nonzero_static cannot express: the size==0 path
        # stacks an empty coordinate list ("stack expects a non-empty
        # TensorList") and the size==1 path indexes shape[-1] (IndexError).
        # Viewing both operands as 1-element vectors gives the same result --
        # masked_select always returns a 1-d tensor.
        if not broadcast_shape:
            broadcast_shape = torch.Size([1])

        if x.shape != broadcast_shape:
            x = x.broadcast_to(broadcast_shape)
        if mask.shape != broadcast_shape:
            mask = mask.broadcast_to(broadcast_shape)

        indices = torch.nonzero_static(mask, size=size, fill_value=-1)
        return x[tuple(indices[:, i] for i in range(indices.shape[1]))]

    return masked_select_fn, (x, mask, size), {"out": out}


def _validate_masked_fill(x, mask, value, out=None, **_kwargs):
    """Enforce masked_fill's input contract before the lowering runs.

    Raising here (rather than letting the traced ``torch.masked_fill`` fail and
    the dispatcher retry on CPU) keeps the exact ATen message: with
    ``TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1`` the fallback layer
    replaces the op's own error with "CPU fallback disabled ...".
    """
    if isinstance(mask, torch.Tensor) and mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_fill_ only supports boolean masks, but got mask with dtype {mask.dtype}"
        )
    if isinstance(value, torch.Tensor) and value.dim() != 0:
        raise RuntimeError(
            "masked_fill_ only supports a 0-dimensional value tensor, but got tensor "
            f"with {value.dim()} dimension(s)."
        )


def _validate_masked_fill_inplace(x, mask, value, out=None, **kwargs):
    """masked_fill_: the input contract plus the no-expanding-destination rule."""
    _validate_masked_fill(x, mask, value, out=out, **kwargs)
    validate_inplace_broadcast(x, mask, **kwargs)


# masked_fill has four overloads plus two in-place ones. Only the ``_`` variants
# have a backend dispatch entry in native_functions.yaml; ``masked_fill.Scalar``,
# ``.Tensor`` and the two ``_out`` forms are CompositeExplicitAutograd. They are
# registered anyway so each lowers as a single Neuron kernel instead of
# decomposing into clone/copy_ + masked_fill_, and so the executed-op log names
# the overload that actually ran.
#
# The result always keeps ``self.dtype`` — masked_fill does not type-promote
# against ``value`` — so the lowering must not run ``result_type``.
#
# The functional and ``_out`` overloads share one registration (the ``_out``
# forms alias their ``out=`` buffer through the standard out-tensor path, so no
# ``output_params`` is needed). Only the in-place ``_`` variants take a separate
# decorator, for the no-expanding-destination validator.
@register_aten(
    [
        "aten::masked_fill.Scalar",
        "aten::masked_fill.Tensor",
        "aten::masked_fill.Scalar_out",
        "aten::masked_fill.Tensor_out",
    ],
    validate_static_inputs=_validate_masked_fill,
)
@register_aten(
    ["aten::masked_fill_.Scalar", "aten::masked_fill_.Tensor"],
    validate_static_inputs=_validate_masked_fill_inplace,
)
def torch_masked_fill(x, mask, value, out=None):
    """Fill masked positions with a scalar value.

    Args:
        x (torch.Tensor): Input tensor.
        mask (torch.Tensor): Boolean mask broadcastable to ``x``.
        value (Number or torch.Tensor): Scalar fill value.
        out (torch.Tensor, optional): Output buffer handled by registered dispatch. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Mask-filled tensor preserving ``x`` dtype.

    Raises:
        RuntimeError: If the mask is non-boolean, value is non-scalar, or in-place broadcast expands
            ``x``.
    """
    return torch.masked_fill(x, mask, value)


def _validate_masked_scatter(self, mask, source, out=None, **_kwargs):
    if isinstance(mask, torch.Tensor) and mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_scatter_ only supports boolean masks, but got mask with dtype {mask.dtype}"
        )


def _masked_scatter_error_handler(ctx):
    """Raise the source-too-small error for the _check_source_size fault."""
    mask = ctx.tensor(1)
    shape = torch.broadcast_shapes(tuple(ctx.shape(0)), tuple(mask.shape))
    n_source, n_true = math.prod(ctx.shape(2)), int(mask.broadcast_to(shape).sum())
    raise RuntimeError(
        f"masked_scatter: source has {n_source} elements, but the mask "
        f"needs {n_true}. Provide a source with at least {n_true} elements."
    )


def _check_source_size(self, mask, source):
    """Fault in-graph if the mask needs more than source has; the op must use the result."""
    if skip_op_preconditions():
        return mask
    shape = torch.broadcast_shapes(self.shape, mask.shape)
    repeat = math.prod(shape) // max(mask.numel(), 1)
    needed = mask.to(torch.int32).sum(dtype=torch.int32) * repeat
    # needed - 1 is in [-1, numel) exactly when the source is large enough.
    checked = assert_index_in_bounds((needed - 1).reshape(1), source.numel(), lo=-1)
    return mask & (checked >= -1).reshape(())


def _validate_masked_scatter_inplace(self, mask, source, out=None, **kwargs):
    """masked_scatter_: the mask contract plus the no-expanding-destination rule."""
    _validate_masked_scatter(self, mask, source, out=out, **kwargs)
    validate_inplace_broadcast(self, mask, **kwargs)


def _expanded_over_last_dim(mask, shape):
    # The trace sees a stride-0 mask as dense; only the raw strides show it.
    return (
        mask.dim() > 0
        and tuple(mask.shape) == tuple(shape)
        and shape[-1] > 1
        and mask.stride(-1) == 0
    )


def _masked_scatter_row_mask_fn(self, mask, source):
    # A [..., 1] mask selects the row path in masked_scatter_decomposition.
    mask = _check_source_size(self, mask[..., :1], source)
    return torch.ops.aten.masked_scatter(self, mask, source)


def _masked_scatter_fn(self, mask, source):
    mask = _check_source_size(self, mask, source)
    return torch.ops.aten.masked_scatter(self, mask, source)


@register_aten(
    ["aten::masked_scatter", "aten::masked_scatter.out"],
    preprocessing=Preprocessing.SHAPE_ONLY,
    validate_static_inputs=_validate_masked_scatter,
    error_handler=_masked_scatter_error_handler,
)
@register_aten(
    ["aten::masked_scatter_"],
    preprocessing=Preprocessing.SHAPE_ONLY,
    validate_static_inputs=_validate_masked_scatter_inplace,
    error_handler=_masked_scatter_error_handler,
)
def torch_masked_scatter(self, mask, source, out=None):
    """Prepare a masked-scatter operation for shape-only preprocessing.

    Args:
        self (torch.Tensor): Input tensor.
        mask (torch.Tensor): Boolean mask broadcastable to ``self``.
        source (torch.Tensor): Source elements consumed in order.
        out (torch.Tensor, optional): Output buffer handled by registered dispatch. Defaults to
            ``None``.

    Returns:
        tuple: Compute function, arguments, and empty keyword arguments.

    Raises:
        RuntimeError: If the mask is non-boolean, source is too short, or in-place broadcast expands
            ``self``.
    """
    if _expanded_over_last_dim(mask, self.shape):
        return _masked_scatter_row_mask_fn, (self, mask, source), {}
    return _masked_scatter_fn, (self, mask, source), {}


def _masked_scatter_backward_row_mask_fn(grad_output, mask, sizes):
    return torch.ops.aten.masked_scatter_backward(grad_output, mask[..., :1], sizes)


def _masked_scatter_backward_fn(grad_output, mask, sizes):
    return torch.ops.aten.masked_scatter_backward(grad_output, mask, sizes)


@register_aten(
    ["aten::masked_scatter_backward"],
    static_argnums=(2,),
    preprocessing=Preprocessing.SHAPE_ONLY,
)
def torch_masked_scatter_backward(grad_output, mask, sizes):
    """Prepare the masked-scatter source gradient for shape-only preprocessing.

    Args:
        grad_output (torch.Tensor): Gradient with respect to the output.
        mask (torch.Tensor): Boolean mask used by the forward operation.
        sizes (list[int]): Shape of the forward source tensor.

    Returns:
        tuple: Compute function, arguments, and empty keyword arguments.
    """
    if _expanded_over_last_dim(mask, grad_output.shape):
        return _masked_scatter_backward_row_mask_fn, (grad_output, mask, sizes), {}
    return _masked_scatter_backward_fn, (grad_output, mask, sizes), {}


# NOTE: where.ScalarOther, where.ScalarSelf, and where.Scalar are NOT registered
# because they are CompositeImplicitAutograd ops that decompose to where.self:
# - ScalarOther: converts scalar to tensor, calls where.self
# - ScalarSelf: converts scalar to tensor, calls where.self
# - Scalar: converts both scalars to tensors, calls where.self
# Registering them would break the autograd chain.
# Reference: https://github.com/pytorch/pytorch/blob/8e65dfa6f2c451dc3c71d76d68796d1271c72772/aten/src/ATen/native/TensorCompare.cpp#L642


@register_aten(
    [
        "aten::where.self",
        "aten::where.self_out",
    ],
    validate_static_inputs=lambda condition, x=None, y=None, out=None, **kw: (
        _validate_float_promoting_out(x if x is not None else condition, out=out)
    ),
)
def torch_where(condition, x=None, y=None, out=None):
    """Select elements from two tensors according to a condition.

    Args:
        condition (torch.Tensor): Boolean selection condition.
        x (torch.Tensor): Values selected where ``condition`` is true.
        y (torch.Tensor): Values selected where ``condition`` is false.
        out (torch.Tensor, optional): Validated output buffer accepted but not forwarded. Defaults
            to ``None``.

    Returns:
        torch.Tensor: Elementwise selection from ``x`` and ``y``.

    Raises:
        RuntimeError: If floating-point ``x`` has a non-floating-point ``out``.
    """
    return torch.where(condition, x, y)


def _validate_nonzero_static(
    tensor, size=None, fill_value=-1, out=None, with_count=False, dtype=None
):
    """Validate nonzero_static dtypes on raw (pre-downcast) args."""
    if (dtype is not None and dtype != torch.int64) or (
        out is not None and out.dtype != torch.int64
    ):
        raise RuntimeError(
            "nonzero_static: Expected out tensor to have scalar type Long "
            "but got scalar type " + str(out.dtype if out is not None else dtype)
        )


@register_aten(
    ["aten::nonzero_static", "aten::nonzero_static.out"],
    static_argnames=("size", "fill_value", "dtype"),
    validate_static_inputs=_validate_nonzero_static,
)
def torch_nonzero_static(tensor, size=None, fill_value=-1, out=None, with_count=False, dtype=None):
    """Return a fixed-size tensor of nonzero coordinates.

    Args:
        tensor (torch.Tensor): Input tensor.
        size (int): Required number of coordinate rows.
        fill_value (int, optional): Padding value. Defaults to ``-1``.
        out (torch.Tensor, optional): Output tensor used for dtype validation. Defaults to ``None``.
        with_count (bool, optional): Ignored lowering argument. Defaults to ``False``.
        dtype (torch.dtype, optional): Requested output dtype used for validation. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Fixed-size nonzero coordinates.

    Raises:
        RuntimeError: If a requested or output dtype is not ``torch.int64``.
    """
    return torch.nonzero_static(tensor, size=size, fill_value=fill_value)


def _topk_on_cpu(x, k, dim=-1, largest=True, sorted=True, values=None, indices=None):
    """Return True for an integer topk that no exact Neuron path serves.

    The compiler TopK compares as fp32, so int32 needs the device sort. int64 runs on CPU,
    except in the packed int64 mode, which keeps the low 32 bits by contract and so takes the
    int32 path.
    """
    from torch_neuronx.int64_policy import is_packed_int64_mode
    from torch_neuronx.python_ops import device_sort

    if not isinstance(x, torch.Tensor) or x.dtype not in (torch.int32, torch.int64):
        return False
    n = x.shape[dim] if x.dim() > 0 else 1
    if k == 0 or n <= 1:
        return False
    if x.dtype == torch.int64:
        if not is_packed_int64_mode():
            return True
        x = torch.empty(x.shape, dtype=torch.int32, device="meta")
    return not device_sort.serves(x, dim)


@register_aten(
    ["aten::topk", "aten::topk.values"],
    static_argnums=(1, 2, 3, 4),
    cpu_fallback_if=_topk_on_cpu,
)
def torch_topk(x, k, dim=-1, largest=True, sorted=True, values=None, indices=None):
    """Return the largest or smallest ``k`` values and indices.

    Args:
        x (torch.Tensor): Input tensor.
        k (int): Number of values to select.
        dim (int, optional): Selection dimension. Defaults to ``-1``.
        largest (bool, optional): Select largest values when true. Defaults to ``True``.
        sorted (bool, optional): Sort selected values when true. Defaults to ``True``.
        values (torch.Tensor, optional): Value output buffer handled by dispatch. Defaults to
            ``None``.
        indices (torch.Tensor, optional): Index output buffer handled by dispatch. Defaults to
            ``None``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Selected values and their indices.
    """
    if x.ndim == 0:
        vals, idxs = torch.topk(x.unsqueeze(0), k, dim=0, largest=largest, sorted=sorted)
        return vals.squeeze(0), idxs.squeeze(0)
    return torch.topk(x, k, dim, largest=largest, sorted=sorted)


def _translate_index_put_args(*args, **kwargs):
    """Move CPU index tensors to device before can_handle."""
    if len(args) >= 2 and isinstance(args[1], list | tuple):
        x = args[0]
        indices = args[1]
        moved = [
            idx.to(x.device) if isinstance(idx, torch.Tensor) and idx.device != x.device else idx
            for idx in indices
        ]
        args = (x, moved, *args[2:])
    return args, kwargs


def _index_put_error_handler(ctx):
    """Raise index_put's exact out-of-bounds exception. Invoked by the C++ error
    path on an OOB device fault (see op_error_handlers.py) with a lazy context
    over index_put's inputs (x, indices, values) — it does not re-run the op.
    Only the index tensors are copied to CPU; the sizes come from metadata.
    Iterates the index list to report the offending dim/value; negatives are
    accepted in [-size, size) to match index_put.
    """
    shape = ctx.shape(0)
    indices = ctx.tensor_list(1)
    for dim, idx in enumerate(indices):
        if idx is None or not isinstance(idx, torch.Tensor) or idx.dtype == torch.bool:
            continue
        size = shape[dim]
        if bool(torch.any(idx >= size)) or bool(torch.any(idx < -size)):
            raise IndexError(
                f"index {torch.max(idx).item()} is out of bounds "
                f"for dimension {dim} with size {size}"
            )


def _bool_mask_true_count(idx):
    """True-count of a boolean index, or None if ``idx`` is not one.

    This count is the only tensor *value* index_put's preprocessing reads. It is
    the length of the integer indices the mask expands into, which the raw cache
    key cannot see. That is why the op is VALUE_DEPENDENT.
    """
    if isinstance(idx, torch.Tensor) and idx.dtype == torch.bool:
        return int(idx.sum().item())
    return None


def _expanded_index_specs(indices, mask_counts):
    """Per-slot shapes of the integer indices the graph will use, ``None`` kept.

    A boolean mask of rank ``n`` with ``k`` True entries expands to ``n`` slots of
    shape ``(k,)`` — the shapes ``torch.nonzero(mask, as_tuple=True)`` would
    produce. A rank-0 mask expands to no slots at all. ``None`` slots are kept
    because they say which dimension the later slots index.
    """
    specs = []
    for idx, count in zip(indices, mask_counts, strict=True):
        if idx is None:
            specs.append(None)
        elif count is None:
            specs.append(tuple(idx.shape))
        else:
            specs.extend([(count,)] * idx.dim())
    return specs


def _indexing_result_shape(x, specs):
    """Shape ``values`` has to be expandable to, i.e. ATen's ``info.src.sizes()``.

    Derived by running ``aten::index`` on meta tensors so PyTorch owns the
    advanced-indexing rule rather than this file restating it. With no indexing
    slot the result is ``x`` itself, which is what ATen reports too (``a[True]`` on
    a ``(2, 3)`` tensor reports ``[2, 3]``, and an empty index list on a 0-dim
    ``x`` reports ``[]``).
    """
    if all(s is None for s in specs):
        return tuple(x.shape)
    # ATen raises IndexError here; aten::index's meta kernel raises RuntimeError with
    # the same text, so the check is done before the meta call rather than after.
    if len(specs) > x.dim():
        raise IndexError(f"too many indices for tensor of dimension {x.dim()} (got {len(specs)})")
    meta_x = torch.empty(x.shape, dtype=x.dtype, device="meta")
    meta_indices = [
        None if s is None else torch.empty(s, dtype=torch.int64, device="meta") for s in specs
    ]
    return tuple(torch.ops.aten.index(meta_x, meta_indices).shape)


def _check_index_put_shape(x, values, index_shapes):
    """``values`` must be expandable to the indexing result shape.

    ATen enforces this per backend rather than in a shared layer, so replacing the
    implementation means owning it: CPU in ``make_index_put_iterator``
    (``TensorAdvancedIndexing.cpp``), CUDA again in ``cuda/Indexing.cu``. Both raise
    ``RuntimeError`` synchronously with this message (measured on an H200), and
    without the check an invalid call reaches the compiler instead and surfaces a
    ``TorchMlirCompilerError``, which is not a ``RuntimeError``.
    """
    result_shape = _indexing_result_shape(x, index_shapes)
    # ATen's is_expandable_to (ExpandUtils.h). Deliberately not
    # torch.broadcast_shapes(...) == result_shape, which decides the same question but
    # raises for two non-1 unequal dims instead of returning False, hiding the message
    # below for the most common mismatch.
    value_shape = tuple(values.shape)
    expandable = len(value_shape) <= len(result_shape) and all(
        v in (r, 1) for v, r in zip(reversed(value_shape), reversed(result_shape), strict=False)
    )
    if not expandable:
        raise RuntimeError(
            f"shape mismatch: value tensor of shape {list(values.shape)} "
            f"cannot be broadcast to indexing result of shape {list(result_shape)}"
        )


def _dtype_category(dtype):
    """bool / integral / floating / complex, the coarse half of a dtype."""
    if dtype == torch.bool:
        return "bool"
    if dtype.is_complex:
        return "complex"
    if dtype.is_floating_point:
        return "floating"
    return "integral"


def _check_index_put_dtype(x, values):
    """``values`` and ``x`` must be in the same dtype category.

    ATen requires exact equality here (same sites as the shape check). Categories are
    deliberately looser, for the reason in the TODO below. They still catch an integral
    source into a floating destination or the reverse, at any width.
    """
    # TODO: compare dtypes exactly, like ATen, once 0-dim promotion is fixed. A 0-dim int32
    # times a Python int returns int64 here, int32 on CPU, because PreprocessArgs rebuilds the
    # Python int as a real 0-dim int64 tensor. index_add's decomposition does that multiply and
    # calls index_put, so an exact compare would raise on a valid call. Only errors differ.
    if _dtype_category(values.dtype) != _dtype_category(x.dtype):
        dst = torch_dtype_to_scalar_type_name(x.dtype) or str(x.dtype)
        src = torch_dtype_to_scalar_type_name(values.dtype) or str(values.dtype)
        raise RuntimeError(
            "Index put requires the source and destination dtypes match, got "
            f"{dst} for the destination and {src} for the source."
        )


@register_aten(
    ["aten::_index_put_impl_"],
    # Matched against the preprocessed kwargs by name, so the synthesized ones count.
    static_argnames=("accumulate", "unsafe", "use_masked_fill", "mask_counts"),
    # A boolean mask's True-count is not in the raw cache key, so the dispatch
    # entry must not be replayed.
    preprocessing=Preprocessing.VALUE_DEPENDENT,
    translate_args_fn=_translate_index_put_args,
    error_handler=_index_put_error_handler,
)
def torch_index_put_impl(x, indices, values, accumulate=False, unsafe=False, out=None):
    """Prepare indexed assignment with value-dependent mask expansion.

    Args:
        x (torch.Tensor): Destination tensor.
        indices (list[torch.Tensor | None]): Advanced-index entries.
        values (torch.Tensor): Values assigned at indexed positions.
        accumulate (bool, optional): Add instead of overwrite when true. Defaults to ``False``.
        unsafe (bool, optional): Skip floating-point index rejection and index-bounds checks when
            true. Defaults to ``False``.
        out (torch.Tensor, optional): Output buffer forwarded to compute. Defaults to ``None``.

    Returns:
        tuple: Compute function, raw arguments, and static preprocessing keywords.

    Raises:
        IndexError: If indices have invalid dtype, rank, shape, or bounds.
        RuntimeError: If values have incompatible shape or dtype.

    Note:
        Boolean masks may use a ``where`` fast path or expand to integer indices in-graph.
    """
    # Validate index dtypes eagerly (raises before dispatch). The bounds check is
    # fused into _index_put_fn below (in-graph), so an OOB index faults as
    # aten::_index_put_impl_ and its error handler surfaces the exact exception.
    # Both are skipped for unsafe=True.
    if not unsafe:
        for idx in indices:
            if (
                isinstance(idx, torch.Tensor)
                and idx.dtype != torch.bool
                and idx.is_floating_point()
            ):
                raise IndexError("tensors used as indices must be long, int, byte or bool tensors")

    def can_dispatch_to_masked_fill(x, indices, values):
        """Report whether indexed assignment can use masked fill.

        Args:
            x (torch.Tensor): Destination tensor.
            indices (list[torch.Tensor | None]): Advanced-index entries.
            values (torch.Tensor): Values to assign.

        Returns:
            bool: ``True`` for one compatible boolean mask and one value in overwrite mode.
        """
        if values.numel() != 1 or accumulate:
            return False

        num_defined_indices = 0
        mask = None

        for index in indices:
            if index is not None:
                if hasattr(index, "dtype") and index.dtype == torch.bool:
                    if mask is not None:  # Already found a mask
                        return False
                    mask = index
                    # Check shape compatibility
                    for j in range(index.ndim):
                        if index.shape[j] != x.shape[num_defined_indices + j]:
                            return False
                    num_defined_indices += index.ndim
                else:
                    return False  # Non-boolean index found
            else:
                num_defined_indices += 1

        return mask is not None

    # Check if we can dispatch to masked_fill optimization
    can_dispatch = can_dispatch_to_masked_fill(x, indices, values)

    # The where route rewrites values in-graph, so it would accept a rank ATen
    # rejects. Its result has rank x.dim() - mask.dim() + 1, and every dim of a
    # one-element values is 1, so the rank alone decides expandability here.
    if can_dispatch:
        mask = next(i for i in indices if i is not None)
        if values.dim() > x.dim() - mask.dim() + 1:
            can_dispatch = False  # fall through and be validated with the counts

    # Reading the counts costs a host sync, so only do it on the scatter route —
    # the masked_fill route consumes the mask directly and needs no count.
    mask_counts = None if can_dispatch else tuple(_bool_mask_true_count(i) for i in indices)

    def _index_put_fn(
        x,
        indices,
        values,
        accumulate=False,
        unsafe=False,
        use_masked_fill=False,
        mask_counts=None,
        out=None,
    ):
        if use_masked_fill:
            dim = next(i for i, idx in enumerate(indices) if idx is not None)
            mask = indices[dim]
            # Line the mask up with the dims it indexes — [dim, dim + mask.dim()) —
            # so the select broadcasts over the rest. In-graph, so the mask stays
            # the runtime input the raw arguments declare.
            aligned = (1,) * dim + tuple(mask.shape) + (1,) * (x.dim() - dim - mask.dim())
            # Cannot directly call torch.masked_fill since it only takes float object for value
            return torch.where(mask.reshape(aligned), values.to(x.dtype), x)

        # A mask that selects nothing writes nothing, and index_put returns self.
        # Expanding it would put a zero-size tensor in the graph, which the Neuron
        # compiler cannot lower.
        if any(count == 0 for count in mask_counts):
            return x.clone()

        # Expand boolean masks to integer indices. nonzero_static rather than
        # nonzero because mask_counts makes the size a compile-time constant, so
        # the expansion traces to a static shape. fill_value is unreachable (the
        # size is exact) but 0 keeps any padding in bounds.
        expanded = []
        for idx, count in zip(indices, mask_counts, strict=True):
            if count is None:
                expanded.append(idx)
                continue
            coords = torch.nonzero_static(idx, size=count, fill_value=0)
            expanded.extend(coords[:, c] for c in range(coords.shape[1]))

        # Normalize negative indices and ensure proper tensor format
        normalized_indices = []
        for i, idx in enumerate(expanded):
            if idx is not None and isinstance(idx, torch.Tensor):
                dim_size = x.shape[i]
                idx = torch.where(idx < 0, idx + dim_size, idx)
                # In-graph bounds check (post-normalization -> [0, dim_size)):
                # index_put is a genuine scatter that consumes the index, so the
                # check survives DCE and faults as aten::_index_put_impl_ on an
                # OOB index; its error handler then surfaces the exact exception.
                # Skipped for unsafe.
                if not unsafe and not skip_op_preconditions():
                    idx = assert_index_in_bounds(idx, dim_size, lo=0)
                # Ensure scalar indices are properly shaped for MLIR
                if idx.dim() == 0:
                    idx = idx.unsqueeze(0)  # Convert scalar to [1] shape
            normalized_indices.append(idx)

        return torch.ops.aten.index_put(x, tuple(normalized_indices), values, accumulate=accumulate)

    # Preconditions, in ATen's order: make_info broadcasts the indices together,
    # then make_index_put_iterator checks values against the result.
    if not can_dispatch:
        # Check if the indexing tensors can be broadcast together, on the shapes
        # the in-graph expansion will produce.
        specs = _expanded_index_specs(indices, mask_counts)
        expanded_shapes = [s for s in specs if s is not None]
        if len(expanded_shapes) > 1:
            try:
                torch.broadcast_shapes(*expanded_shapes)
            except RuntimeError:
                # Incompatible shape cause IndexError for index_put
                shapes_str = ", ".join(str(list(s)) for s in expanded_shapes)
                raise IndexError(
                    "shape mismatch: indexing tensors could not be broadcast together "
                    f"with shapes {shapes_str}"
                ) from None
        _check_index_put_shape(x, values, specs)
    _check_index_put_dtype(x, values)

    return (
        _index_put_fn,
        (x, indices, values),
        {
            "accumulate": accumulate,
            "unsafe": unsafe,
            "use_masked_fill": can_dispatch,
            "mask_counts": mask_counts,
            "out": out,
        },
    )


def _validate_index_select_backward(grad, input_sizes, dim, index):
    """Validate index_select_backward dtypes on raw args. The 1-d+ bounds check
    is fused in-graph (see index_select_backward_fn) to avoid a host sync; the
    0-d scalar case is a cheap single-element check kept here."""
    if index.dtype not in [torch.int32, torch.int64]:
        raise TypeError(
            f"index_select_backward(): Expected dtype int32/int64 for index but got: {index.dtype}"
        )

    if skip_op_preconditions():
        return

    # 0-d self (input_sizes empty): the scalar grad holds a single element
    # addressable only at index 0. CPU rejects negatives and multiple indices.
    # Only the shape-based numel check is safe here: this validator runs at
    # lowering (compile-cache miss) only, and shape is part of the cache key.
    # The *value* bounds check is enforced in-graph (index_select_backward_fn)
    # so it runs on every call, including cache hits.
    if len(input_sizes) == 0 and index.numel() > 1:
        raise IndexError(
            f"index_select_backward(): Index to scalar can have only 1 value, "
            f"got {index.numel()} value(s)"
        )


def _index_select_backward_error_handler(ctx):
    """Raise index_select_backward's exact out-of-bounds exception on an OOB
    device fault (see op_error_handlers.py). Args: (grad, input_sizes, dim,
    index); input_sizes/dim are static scalars, index is the copied tensor."""
    input_sizes = ctx.scalar(1)
    dim = ctx.scalar(2)
    index = ctx.tensor(3)
    # 0-d self: input_sizes is empty; the single element gives an effective size 1.
    size = input_sizes[dim] if len(input_sizes) > 0 else 1
    oob = int(torch.min(index)) if bool(torch.any(index < 0)) else int(torch.max(index))
    raise IndexError(f"index {oob} is out of bounds for dimension {dim} with size {size}")


@register_aten(
    ["aten::index_select_backward"],
    static_argnums=(1, 2),
    preprocessing=Preprocessing.SHAPE_ONLY,
    validate_static_inputs=_validate_index_select_backward,
    error_handler=_index_select_backward_error_handler,
)
def torch_index_select_backward(grad, input_sizes, dim, index):
    """Prepare an index-select backward operation for shape-only preprocessing.

    Args:
        grad (torch.Tensor): Gradient with respect to selected output.
        input_sizes (list[int]): Forward input shape.
        dim (int): Selected dimension.
        index (torch.Tensor): Forward integer indices.

    Returns:
        tuple: Compute function, raw arguments, and empty keyword arguments.

    Raises:
        IndexError: If scalar input receives multiple indices.
        TypeError: If ``index`` is not ``int32`` or ``int64``.
    """

    def index_select_backward_fn(grad, input_sizes, dim, index):
        """Scatter selected gradients back to the forward input shape.

        Args:
            grad (torch.Tensor): Gradient with respect to selected output.
            input_sizes (list[int]): Forward input shape.
            dim (int): Selected dimension.
            index (torch.Tensor): Forward integer indices.

        Returns:
            torch.Tensor: Gradient with shape ``input_sizes``.
        """
        # 0-d self (input_sizes empty): CPU identity-returns the scalar grad,
        # but only index 0 is valid (CPU rejects negatives). Enforce in-graph
        # (window [0, 1)) and consume the checked index through a gather the
        # compiler cannot fold (pad grad to 2 rows, runtime index) — a gather
        # from the 0-d/size-1 grad folds to a reshape and the backend then
        # dead-stores the check (see torch_index_select).
        if len(input_sizes) == 0:
            if skip_op_preconditions():
                return grad
            index = assert_index_in_bounds(index, 1, lo=0)
            g2 = torch.cat([grad.reshape(1), torch.zeros_like(grad.reshape(1))])
            return torch.index_select(g2, 0, index.reshape(1)).reshape(grad.shape)
        # In-graph bounds check (no host sync); window [0, dim_size) rejects
        # negatives. Consumed by (index == arange) below, so it survives DCE and
        # faults on an OOB index; _index_select_backward_error_handler then
        # surfaces the exact exception.
        if not skip_op_preconditions():
            index = assert_index_in_bounds(index, input_sizes[dim], lo=0)
        arange = torch.arange(input_sizes[dim], dtype=index.dtype, device=index.device).unsqueeze(1)
        one_hot = (index == arange).to(grad.dtype)
        # 1-d grad (forward input was 1-d): movedim(dim, -2) has no second-to-last
        # dim. Note: 0-d grad is already handled by the len(input_sizes) == 0
        # short-circuit above, so this branch only fires for 1-d.
        # dim must be 0 here; [input_size, idx_numel] @ [idx_numel] -> [input_size].
        if grad.dim() == 1:
            return one_hot @ grad
        return (one_hot @ grad.movedim(dim, -2)).movedim(-2, dim)

    return index_select_backward_fn, (grad, input_sizes, dim, index), {}


@register_aten(["aten::slice_backward"], static_argnums=(1, 2, 3, 4, 5))
def torch_slice_backward(grad_output, input_sizes, dim, start, end, step):
    """Place a slice gradient into a zero tensor of the input shape.

    Args:
        grad_output (torch.Tensor): Gradient with respect to the slice output.
        input_sizes (list[int]): Forward input shape.
        dim (int): Sliced dimension.
        start (int): Slice start.
        end (int): Slice end.
        step (int): Slice step.

    Returns:
        torch.Tensor: Gradient with shape ``input_sizes``.
    """
    return torch.ops.aten.slice_backward.default(grad_output, input_sizes, dim, start, end, step)


@register_aten(["aten::select_backward"], static_argnums=(1, 2, 3))
def torch_select_backward(grad_output, input_sizes, dim, index):
    """Place a select gradient at its original input position.

    Args:
        grad_output (torch.Tensor): Gradient with respect to the selected output.
        input_sizes (list[int]): Forward input shape.
        dim (int): Selected dimension.
        index (int): Selected position.

    Returns:
        torch.Tensor: Zero-padded gradient with shape ``input_sizes``.
    """
    # Backward of select: place grad_output at position `index` along `dim` in a
    # zero tensor of shape input_sizes, zeros everywhere else. Decompose to
    # unsqueeze + pad so it lowers to stablehlo.pad rather than stablehlo.scatter
    # (which also carries an i64 index tensor).
    ndim = len(input_sizes)
    dim = dim % ndim
    size = input_sizes[dim]
    index = index % size
    grad = grad_output.unsqueeze(dim)  # restore the dim that select dropped (size 1)

    # F.pad reads (low, high) pairs from the last dim backward, so the slot for
    # `dim` is mirrored: index zero-slices before, size-index-1 zero-slices after.
    pad = [0, 0] * ndim
    pos = 2 * (ndim - 1 - dim)
    pad[pos] = index
    pad[pos + 1] = size - index - 1
    return torch.nn.functional.pad(grad, pad)


@register_aten(
    [
        "aten::searchsorted.Tensor",
        "aten::searchsorted.Tensor_out",
    ],
    static_argnames=("out_int32", "right", "side"),
)
def torch_searchsorted_tensor(
    sorted_sequence, values, *, out_int32=False, right=False, side=None, sorter=None, out=None
):
    """Find insertion indices with a comparison-and-sum decomposition.

    Args:
        sorted_sequence (torch.Tensor): Sorted innermost sequences.
        values (torch.Tensor): Values whose insertion positions are requested.
        out_int32 (bool, optional): Return ``int32`` indices when true. Defaults to ``False``.
        right (bool, optional): Choose the upper bound when true. Defaults to ``False``.
        side (str, optional): ``"left"`` or ``"right"`` override. Defaults to ``None``.
        sorter (torch.Tensor, optional): Indices that sort ``sorted_sequence``. Defaults to
            ``None``.
        out (torch.Tensor, optional): Output buffer accepted but not forwarded. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Insertion indices.

    Note:
        The linear scan creates an intermediate with shape ``[..., M, N]``, where ``M`` is the
        number of values and ``N`` is the innermost sorted-sequence length.
    """
    if side is not None:
        right = side == "right"
    if sorter is not None:
        sorted_sequence = torch.gather(sorted_sequence, -1, sorter)
    seq = sorted_sequence.unsqueeze(-2)
    val = values.unsqueeze(-1)
    mask = seq <= val if right else seq < val
    result = mask.sum(dim=-1)
    return result.to(torch.int32) if out_int32 else result.to(torch.int64)


@register_aten(
    [
        "aten::searchsorted.Scalar",
        "aten::searchsorted.Scalar_out",
    ],
    static_argnames=("out_int32", "right", "side"),
)
def torch_searchsorted_scalar(
    sorted_sequence, value, *, out_int32=False, right=False, side=None, sorter=None, out=None
):
    """Find the insertion index for a scalar value.

    Args:
        sorted_sequence (torch.Tensor): Sorted innermost sequences.
        value (Number): Scalar insertion value.
        out_int32 (bool, optional): Return ``int32`` indices when true. Defaults to ``False``.
        right (bool, optional): Choose the upper bound when true. Defaults to ``False``.
        side (str, optional): ``"left"`` or ``"right"`` override. Defaults to ``None``.
        sorter (torch.Tensor, optional): Indices that sort ``sorted_sequence``. Defaults to
            ``None``.
        out (torch.Tensor, optional): Output buffer accepted but not forwarded. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Scalar insertion indices with the temporary value dimension removed.
    """
    values = (
        torch.as_tensor(value, dtype=sorted_sequence.dtype).reshape(1).to(sorted_sequence.device)
    )
    result = torch_searchsorted_tensor(
        sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter
    )
    return result.squeeze(-1)

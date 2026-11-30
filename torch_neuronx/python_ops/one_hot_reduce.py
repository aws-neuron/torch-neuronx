"""One scatter-reduce planner for the eager lowerings, the compile decompositions and the passes.

neuronx-cc runs an accumulating scatter as a serial loop. ``plan`` picks the form from the op and
the shapes, and every call site goes through it:

- ``Form.LAST_DIM``: a narrow last dim. ``where`` puts each value into its one-hot slot. ``sum``
  adds the slots (``scatter_add``) or picks the one slot (``gather``). ``any`` marks the slots
  that get a scalar (``scatter`` of a value).
- ``Form.DIM0``: a ``scatter_add`` into a short dim 0 with an index of the shape of ``src``.
  ``where`` + ``sum`` over the source rows.
- ``Form.ROWS``: a dim-0 sum with few target rows and many source rows, for example
  ``index_put(x, [idx], v, accumulate=True)``. A one-hot matmul adds the rows.
- ``Form.VECTOR``: a long 1-D sum. With unique targets it is one gather, one add, one scatter.
  The uniqueness check reads one flag on the host, so only eager dispatch runs it
  (``vector_unique`` and ``vector_add_``). It is not in ``IMPLEMENTED``.
- ``Form.SPLIT``: a wide last dim. Not implemented here. The eager ``scatter_add`` runs it as
  the split one-hot matmul when that pays off. The other call sites keep their current path.
- ``Form.ROW_KERNEL``: a dim-0 sum with many targets. The call site keeps its current path.
- ``Form.SCATTER``: none of the above. The call site keeps the compiler scatter or gather.

Every implemented form follows the same rules:

- Precision: a sum is in fp32, and the result rounds once to the output dtype, ``self`` included.
- Non-finite values: a NaN or an Inf changes only the target cells that it is added to.
- Signed zero: a cell that gets no value keeps its bits, ``-0.0`` included. A select keeps the
  bits of the value. A sum that is zero is ``+0.0``.
- Indices: with ``wrap=True`` a negative index counts from the end. The in-graph bound check faults
  on an index outside the range unless ``TORCH_NEURONX_SKIP_OP_PRECONDITIONS=1`` or
  ``check_bounds=False``. An unchecked index outside the range adds nothing.

One exception: ``ROWS`` with ``x_zero=True`` is the plain one-hot matmul. There 0 * Inf is NaN, so
a NaN or an Inf value can turn every cell of its column NaN.
"""

from __future__ import annotations

import enum

import torch
from torch._dynamo.utils import counters

from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds
from torch_neuronx.utils import skip_op_preconditions

# LAST_DIM: wider rows are slower as a one-hot sum than as a scatter.
LAST_DIM_MAX_WIDTH = 1024
# LAST_DIM scatter of a value: from 257 wide the select is not faster than the scatter.
ASSIGN_MAX_WIDTH = 256
# LAST_DIM gather: from 257 wide, neuronx-cc can return wrong topk ids when they feed the compare.
GATHER_MAX_WIDTH = 256
GATHER_MAX_ROW_ELEMS = 2048
# Keep the one-hot intermediate at 256 MiB in fp32. Compile time grows above this size.
MAX_ONE_HOT_ELEMS = 1 << 26
# ROWS: more target rows make the one-hot matmul slower than the scatter.
ROWS_MAX_TARGETS = 1024
# ROWS: fewer source rows per target row leave the scatter fast enough.
ROWS_MIN_PER_TARGET = 4
# VECTOR: shorter 1-D sums are fast enough as a scatter. The [T] target marks must stay small.
VECTOR_MIN_ELEMS = 1 << 16
VECTOR_MAX_TABLE_RATIO = 8


class Form(enum.Enum):
    LAST_DIM = "last_dim"
    DIM0 = "dim0"
    ROWS = "rows"
    VECTOR = "vector"
    SPLIT = "split"
    # TODO: duplicate-merging NKI row kernels.
    ROW_KERNEL = "row_kernel"
    SCATTER = "scatter"


IMPLEMENTED = (Form.LAST_DIM, Form.DIM0, Form.ROWS)
OPS = ("sum", "gather", "assign")


def _static(*sizes) -> bool:
    return all(isinstance(s, int) for s in sizes)


def plan(
    x: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor | None, op: str = "sum"
) -> Form:
    """Return the form for one indexed op on ``x``.

    Args:
        x (torch.Tensor): The tensor that is read (``gather``) or that receives the values.
        dim (int): Dim of ``x`` that ``index`` addresses.
        index (torch.Tensor): For ``op="sum"``, a 1-D row index with ``dim == 0`` (``index_add``) or
            an index with the shape of ``src`` (``scatter_add``). Else an index along the last dim.
        src (torch.Tensor | None): The values (``sum``), a 0-d value (``assign``), or ``None``
            (``gather``).
        op (str, optional): ``"sum"``, ``"gather"`` or ``"assign"``. Defaults to ``"sum"``.

    Returns:
        Form: The form. Only the forms in ``IMPLEMENTED`` run in this module.
    """
    if x.dim() < 1 or x.is_complex() or index.dtype not in (torch.int32, torch.int64):
        return Form.SCATTER
    if not _static(*x.shape, *index.shape, *(() if src is None else src.shape)):
        return Form.SCATTER
    last = dim in (-1, x.dim() - 1) and index.dim() == x.dim() and index.shape[:-1] == x.shape[:-1]
    width = x.shape[-1]
    small = index.numel() * width <= MAX_ONE_HOT_ELEMS
    if op == "gather":
        row = index.shape[-1] * width if index.dim() else width
        # A pick of one value per row (K = 1) breaks neuronx-cc in the compiled cross entropy.
        ok = x.is_floating_point() and last and width <= GATHER_MAX_WIDTH and index.shape[-1] >= 2
        ok = ok and row <= GATHER_MAX_ROW_ELEMS and small
        return Form.LAST_DIM if ok else Form.SCATTER
    if op == "assign":
        ok = src is not None and src.dim() == 0 and last and 0 < width <= ASSIGN_MAX_WIDTH and small
        return Form.LAST_DIM if ok else Form.SCATTER
    if not x.is_floating_point() or src is None or src.dtype != x.dtype:
        return Form.SCATTER
    if index.dim() == 1 and dim == 0 and x.dim() == 2 and src.dim() == 2:
        e, d = x.shape
        n = index.shape[0]
        if tuple(src.shape) != (n, d):
            return Form.SCATTER
        if (
            0 < e <= ROWS_MAX_TARGETS
            and n >= ROWS_MIN_PER_TARGET * e
            and e * n <= MAX_ONE_HOT_ELEMS
        ):
            return Form.ROWS
        return Form.ROW_KERNEL
    if x.dim() == 1 and index.dim() == 1 and src.shape == index.shape and dim in (0, -1):
        n, t = index.shape[0], x.shape[0]
        # More values than targets always repeat a target.
        wide = t > LAST_DIM_MAX_WIDTH and VECTOR_MIN_ELEMS <= n <= t < 1 << 31
        if wide and n * VECTOR_MAX_TABLE_RATIO >= t:
            return Form.VECTOR
    if (
        x.dim() == 2
        and index.dim() == 2
        and dim in (0, -2)
        and index.shape == src.shape
        and index.shape[1] == x.shape[1]
    ):
        # A row index broadcast along dim 1 is a row sum. RewriteRowScatterAdd routes it.
        if index.shape[1] > 1 and index.stride(1) == 0:
            return Form.ROW_KERNEL
        if x.shape[0] <= LAST_DIM_MAX_WIDTH and index.numel() * x.shape[0] <= MAX_ONE_HOT_ELEMS:
            return Form.DIM0
        return Form.ROW_KERNEL
    if last and index.shape == src.shape:
        if width <= LAST_DIM_MAX_WIDTH and small:
            return Form.LAST_DIM
        return Form.SPLIT
    return Form.SCATTER


def _checked_index(index, size, wrap, check_bounds):
    """Return int32 indices in ``[0, size]``. ``size`` marks an index that adds nothing."""
    # The check is a device kernel, so a CPU tensor takes the unchecked form.
    if check_bounds and index.device.type != "cpu" and not skip_op_preconditions():
        index = assert_index_in_bounds(index, size, lo=-size if wrap else 0)
        return torch.where(index < 0, index + size, index) if wrap else index
    if wrap:
        index = torch.where(index < 0, index + size, index)
    keep = (index >= 0) & (index < size)
    return torch.where(keep, index, size).to(torch.int32)


def _one_hot(index: torch.Tensor, size: int) -> torch.Tensor:
    """``[..., K]`` int index to ``[..., K, size]`` bool, compared in int32."""
    positions = torch.arange(size, device=index.device, dtype=torch.int32)
    return index.to(torch.int32).unsqueeze(-1) == positions


def _acc_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.promote_types(x.dtype, torch.float32)


def _round_once(x: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    return (x.to(acc.dtype) + acc).to(x.dtype)


def _last_dim_sum(x, index, src):
    one_hot = _one_hot(index, x.shape[-1])
    acc = torch.where(one_hot, src.unsqueeze(-1), 0).sum(-2, dtype=_acc_dtype(x))
    return torch.where(one_hot.any(-2), _round_once(x, acc), x)


def _dim0_sum(x, index, src):
    # [N, D] index into dim 0: the one-hot is [N, D, E], summed over the N source rows.
    one_hot = _one_hot(index, x.shape[0])
    acc = torch.where(one_hot, src.unsqueeze(-1), 0).sum(0, dtype=_acc_dtype(x)).t()
    return torch.where(one_hot.any(0).t(), _round_once(x, acc), x)


def _last_dim_gather(x, index):
    one_hot = _one_hot(index, x.shape[-1])
    picked = torch.where(one_hot, x.unsqueeze(-2), 0).sum(-1)
    # A sum turns a picked -0.0 into +0.0, so the sign of a picked zero comes from a flag.
    xf = x.float()
    neg_zero = (xf == 0) & (torch.reciprocal(xf) < 0)
    picked_neg_zero = (one_hot & neg_zero.unsqueeze(-2)).any(-1)
    picked = picked.float()
    zero = torch.where(picked_neg_zero, -0.0, 0.0)
    return torch.where(picked == 0, zero, picked).to(x.dtype)


def _last_dim_assign(x, index, value):
    hit = _one_hot(index, x.shape[-1]).any(-2)
    return torch.where(hit, value.to(x.dtype), x)


def _rows(x, index, src, x_zero=False):
    e, d = x.shape
    rows = torch.arange(e, device=index.device, dtype=torch.int32).unsqueeze(1)
    hot = rows == index.to(torch.int32)
    if x_zero:
        return x + torch.mm(hot.to(src.dtype), src)
    # 0 * inf is NaN in a matmul, so the value matmul adds only the finite values. One 0/1
    # flag matmul counts the +inf and the -inf values of each target cell. A NaN sets both.
    nan = torch.isnan(src)
    pos = ((src == float("inf")) | nan).to(src.dtype)
    neg = ((src == float("-inf")) | nan).to(src.dtype)
    finite = torch.where((src - src) == 0, src, 0)
    pos_cnt, neg_cnt = torch.mm(hot.to(src.dtype), torch.cat([pos, neg], 1)).split(d, 1)
    acc = torch.mm(hot.to(_acc_dtype(x)), finite.to(_acc_dtype(x)))
    inf = torch.full_like(acc, float("inf"))
    # +inf and -inf in one cell give inf - inf = NaN.
    acc = acc + (torch.where(pos_cnt > 0, inf, 0.0) - torch.where(neg_cnt > 0, inf, 0.0))
    return torch.where(hot.any(1, keepdim=True), _round_once(x, acc), x)


def apply(
    form: Form,
    x: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor | None,
    op: str = "sum",
    *,
    wrap: bool = False,
    check_bounds: bool = True,
    x_zero: bool = False,
) -> torch.Tensor:
    """Run ``form``, as returned by ``plan`` for the same arguments.

    Args:
        form (Form): A form in ``IMPLEMENTED``.
        x (torch.Tensor): See ``plan``.
        index (torch.Tensor): See ``plan``.
        src (torch.Tensor | None): See ``plan``.
        op (str, optional): See ``plan``. Defaults to ``"sum"``.
        wrap (bool, optional): Count a negative index from the end. Defaults to ``False``.
        check_bounds (bool, optional): Fault in graph on an index outside the range. Defaults to
            ``True``.
        x_zero (bool, optional): ``x`` is all +0.0 (``ROWS`` only). The sum is then the plain
            one-hot matmul, and an Inf or a NaN value can turn its column NaN. Defaults to
            ``False``.

    Returns:
        torch.Tensor: The result in the dtype of ``x``.
    """
    if form not in IMPLEMENTED:
        raise ValueError(
            f"one_hot_reduce: form {form} has no implementation here. Keep the current path."
        )
    counters["neuron"][f"one_hot_{form.value}_{op}"] += 1
    size = x.shape[-1] if form is Form.LAST_DIM else x.shape[0]
    index = _checked_index(index, size, wrap, check_bounds)
    if form is Form.ROWS:
        return _rows(x, index, src, x_zero)
    if form is Form.DIM0:
        return _dim0_sum(x, index, src)
    if op == "gather":
        return _last_dim_gather(x, index)
    if op == "assign":
        return _last_dim_assign(x, index, src)
    return _last_dim_sum(x, index, src)


def _vector_unique_fn(words, *, t, wrap, check):
    """(int32 targets in [0, t], 1 if they are unique and in range). ``words`` is ``[n, w]`` int32:
    the index, or the ``[low, high]`` words of an int64 index."""
    index = words[:, 0]
    if words.shape[1] == 2:
        # A high word other than the sign of the low word is out of range.
        index = torch.where(words[:, 1] == torch.bitwise_right_shift(index, 31), index, t)
    index = _checked_index(index, t, wrap, check).to(torch.int32)
    pos = torch.arange(index.shape[0], dtype=torch.int32, device=index.device)
    seen = torch.full((t + 1,), -1, dtype=torch.int32, device=index.device)
    seen = seen.index_put((index,), pos)
    return index, ((seen[index] == pos) & (index < t)).all()


def _vector_add_fn(x, src, index):
    x.index_put_((index,), x[index] + src)
    return x


_vector_kernels = {}


def _vector_kernel(name):
    if name not in _vector_kernels:
        from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

        if name == "unique":
            kernel = TorchMlirKernel(
                _vector_unique_fn,
                op_name="one_hot_reduce::vector_unique",
                static_argnames=("t", "wrap", "check"),
            )
        else:
            kernel = TorchMlirKernel(_vector_add_fn, op_name="one_hot_reduce::vector_add_")
            # One NEFF output that aliases x (operand 0), so the NEFF updates x in place.
            kernel.alias_outputs_in_place = True
            kernel.operand_output_aliases = {0: 0}
        _vector_kernels[name] = kernel
    return _vector_kernels[name]


def vector_unique(
    x: torch.Tensor, index: torch.Tensor, *, wrap: bool = True, check_bounds: bool = True
) -> torch.Tensor | None:
    """Return the targets of a ``Form.VECTOR`` sum if unique and in range, else ``None``.

    One graph marks the targets with a non-accumulating scatter. One flag read on the host tells
    if every target got its own value.
    """
    if index.device.type == "cpu":
        n, t = index.shape[0], x.shape[0]
        index = _checked_index(index, t, wrap, False)
        pos = torch.arange(n, dtype=torch.int32)
        seen = torch.full((t + 1,), -1, dtype=torch.int32).index_put((index,), pos)
        return index if bool(((seen[index] == pos) & (index < t)).all()) else None
    from torch_neuronx.python_ops.shared.context import ExecutionContext

    index = index.contiguous()
    if index.dtype == torch.int64:
        from torch_neuronx import _C

        words = _C._packed_int64_physical_view(index)
    else:
        words = index.to(torch.int32).reshape(-1, 1)
    kwargs = {
        "t": int(x.shape[0]),
        "wrap": wrap,
        "check": check_bounds and not skip_op_preconditions(),
    }
    ctx = ExecutionContext(original_inputs=(words,), original_kwargs=kwargs)
    targets, unique = _vector_kernel("unique")(words, context=ctx, **kwargs)
    return targets if bool(unique.item()) else None


def vector_add_(x: torch.Tensor, src: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Add ``src`` into ``x`` in place at the unique targets from ``vector_unique``.

    Each target gets one add, so the result rounds once. Untouched cells keep their bits.
    """
    if x.device.type == "cpu" or not x.is_contiguous():
        return x.index_put_((index,), x[index] + src)
    from torch_neuronx import _C
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
        _compile_or_load_neff,
    )

    inputs = (x, src.contiguous(), index)
    key = ("vector_add_", tuple(x.shape), x.dtype, tuple(src.shape), src.dtype, index.shape[0])
    if key not in _vector_kernels:
        meta = tuple(torch.empty_like(t, device="meta") for t in inputs)
        _vector_kernels[key] = _compile_or_load_neff(
            _vector_kernel("add"), "one_hot_reduce_vector_add", meta, meta[0]
        )[1]
    _C.execute_compiled_graph("vector_add_", _vector_kernels[key], list(inputs), [x], False)
    return x

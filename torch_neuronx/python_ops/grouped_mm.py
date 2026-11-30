"""Grouped matrix multiplication with NKI and MLIR implementations.

The aligned path reads ``offs`` on host only to round each group up to whole tiles, then
pads to a row count fixed by ``(t, g)`` and runs padding, product and unpadding as
separate fixed-shape kernels, so a new ``offs`` never recompiles.
"""

import logging
from typing import NamedTuple

import torch

from torch_neuronx.dtype_utils import scalar_type_to_torch_dtype
from torch_neuronx.utils import (
    get_logical_neuron_cores,
    use_dynamic_nki_kernels,
    use_tiled_grouped_mm_kernels,
)

from .auto_registration import neuron_op
from .base import ExecutionResult, OperationImplementation
from .shared.context import ExecutionContext
from .torch_mlir.op_impl import TorchMlirOpImpl

logger = logging.getLogger(__name__)

_RAGGED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TILED_DTYPES = _RAGGED_DTYPES
_TILE = 128
# Moving-operand free-dim limit on the Tensor Engine. Both kernels tile their output
# width against this, so it bounds a resident buffer, not the caller's shape.
_MOVING_FMAX = 512
# SBUF is 192 KiB per partition; leave headroom for the per-iteration scratch.
_SBUF_BUDGET = 160 * 1024
# The 2Dx2D kernel holds four (partition-block, ceil(t/128)) int32 schedule tables in
# SBUF at once, so ceil(t/128) is bounded but g is not.
_SCHED_TABLES = 4
# Largest SBUF free-dimension extent an access pattern may address.
_FREE_MAX = 32767
# Small (1, g) int32 bookkeeping vectors (per-expert starts/ends/counts). They are tiny
# and live on a single partition, so a single loose upper bound suffices — no need to
# track each kernel's exact vector count.
_SCHED_VECS = 8
# Token-tile / chunk unroll factors. MUST match U_SAFE / U_WG in _grouped_mm_ragged.py:
# the unrolled bodies keep this many live buffer slots in SBUF at once, so the budget
# check must multiply the per-slot buffers by these.
_U_SAFE = 4
_U_WG = 4


def _translate_grouped_mm_args(self, mat2, offs=None, *args, **kwargs):
    """Translate ATen _grouped_mm args to (a, b, offs).

    The dispatcher omits trailing default arguments. The parameter names match
    the ATen schema. ``_grouped_mm_options`` reads ``bias`` and ``out_dtype``.
    """
    return (self, mat2, offs), {}


def _grouped_mm_options(*args, **kwargs):
    """``bias`` and ``out_dtype`` from the ATen call, positional or keyword.

    Schema: ``_grouped_mm(self, mat2, offs=None, bias=None, out_dtype=None)``.
    """
    bias = kwargs.get("bias", args[3] if len(args) > 3 else None)
    out_dtype = kwargs.get("out_dtype", args[4] if len(args) > 4 else None)
    # The dispatcher passes a ScalarType as an integer. Decode it before callers compare it
    # with ``a.dtype``.
    return bias, scalar_type_to_torch_dtype(out_dtype)


def _common_ok(a, b, offs) -> bool:
    """Dtype and rank gate shared by both tiled variants.

    Must not read values in ``offs``: it lives on device, so any predicate over it
    forces the host transfer this path exists to remove. The kernels accept any sorted
    ``offs``, so there is nothing to check.
    """
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.dtype != b.dtype or a.dtype not in _TILED_DTYPES:
        return False
    if not isinstance(offs, torch.Tensor) or offs.dim() != 1:
        return False
    if a.dim() != 2:
        return False
    # Per-group offsets are read one at a time, but g still indexes a free dim.
    return offs.shape[0] <= _FREE_MAX


def _tiled_2d_3d_ok(a, b, offs) -> bool:
    """Shape/dtype gate for the tiled 2Dx3D kernel.

    a (t, k), b (g, k, n), offs (g,) -> (t, n). The kernel streams one contraction
    chunk of ``b`` at a time, so the widest resident buffers are the fp32 accumulator
    and the streamed b chunk, both at the per-core output width.
    """
    if not _common_ok(a, b, offs):
        return False
    if b.dim() != 3:
        return False
    _t, k = a.shape
    g, kb, n = b.shape
    if k != kb or offs.shape[0] != g:
        return False
    # The kernels shard the output's free dim across one program per logical
    # NeuronCore, so that dim must divide evenly.
    lnc = int(get_logical_neuron_cores())
    if n % lnc != 0:
        return False
    prog_n = n // lnc
    if prog_n > _FREE_MAX:
        return False
    itemsize = a.element_size()
    # Resident per partition: the fp32 accumulator, one streamed b chunk, one narrowed
    # output tile, and the a chunk plus its transpose.
    resident = 4 * prog_n + itemsize * (2 * prog_n + 2 * _TILE)
    return resident <= _SBUF_BUDGET


def _tiled_2d_2d_ok(a, b, offs) -> bool:
    """Shape/dtype gate for the tiled 2Dx2D kernel.

    a (d1, t), b (t, d2), offs (g,) -> (g, d1, d2). The fp32 accumulator has to
    outlive the token loop, so the kernel tiles the output width outside it and the
    accumulator spans ``ceil(d1 / 128) * min(d2 / lnc, 512)`` rather than the full
    per-core width.
    """
    if not _common_ok(a, b, offs):
        return False
    if b.dim() != 2:
        return False
    d1, t = a.shape
    tb, d2 = b.shape
    if t != tb:
        return False
    lnc = int(get_logical_neuron_cores())
    if d2 % lnc != 0:
        return False
    prog_d2 = d2 // lnc
    tiles = (d1 + _TILE - 1) // _TILE
    tile_d2 = min(prog_d2, _MOVING_FMAX)
    if tiles * tile_d2 > _FREE_MAX:
        return False
    itemsize = a.element_size()
    # Resident per partition: the fp32 accumulator over every d1 tile, one streamed b
    # tile, one narrowed output tile, and the a tile plus its transpose.
    resident = 4 * tiles * tile_d2 + itemsize * (2 * tile_d2 + 2 * _TILE)
    return resident <= _SBUF_BUDGET


def tiled_2d_2d_supported(a, b, offs) -> bool:
    """Whether the tiled 2Dx2D NKI kernel accepts this call.

    Shared by eager dispatch and the torch.compile decomposition.
    """
    return _tiled_2d_2d_ok(a, b, offs)


def tiled_2d_3d_supported(a, b, offs) -> bool:
    """Whether the tiled 2Dx3D NKI kernel accepts this call.

    Shared by eager dispatch and the torch.compile decomposition.
    """
    return _tiled_2d_3d_ok(a, b, offs)


def tiled_grouped_mm_supported(a, b, offs) -> bool:
    """Whether either tiled kernel accepts this call's shapes and dtypes."""
    if not isinstance(b, torch.Tensor):
        return False
    if b.dim() == 3:
        return _tiled_2d_3d_ok(a, b, offs)
    if b.dim() == 2:
        return _tiled_2d_2d_ok(a, b, offs)
    return False


def _ragged_2d3d_fits(d1, d2, g, lnc, itemsize) -> bool:
    """Whether the per-expert 2Dx3D kernel fits per-core SBUF, in bytes per partition.

    Weights are split across cores along the output columns (each core keeps d2 / lnc of
    them). The token tile is replicated on every core. The unrolled loop keeps U_SAFE
    token-tile slots live at once.
    """
    contraction_tiles = (d1 + _TILE - 1) // _TILE  # number of 128-row tiles along d1
    cols_per_core = d2 // lnc  # output columns this core owns
    # Widest free dims: the token tile spans d1, and the resident weights span
    # (d1 / 128) * (d2 / lnc). Byte budget alone does not imply either fits.
    if d1 > _FREE_MAX or contraction_tiles * cols_per_core > _FREE_MAX:
        return False
    token_tile_bytes = itemsize * (
        2 * contraction_tiles * _TILE  # one token tile [128, d1] + its transpose
        + min(cols_per_core, _MOVING_FMAX)  # + the narrowed output store buffer
    )
    resident = itemsize * contraction_tiles * cols_per_core  # resident expert weights
    resident += _U_SAFE * token_tile_bytes  # U_SAFE live token-tile slots
    resident += _SCHED_VECS * g * 4  # per-expert bookkeeping vectors
    return resident <= _SBUF_BUDGET


def _ragged_2d2d_fits(plan, d1, d2, chunks, g, lnc, itemsize) -> bool:
    """Whether the per-expert 2Dx2D kernel fits per-core SBUF for ``plan``.

    ``chunks`` is ``ceil(t / 128)``.
    """
    if plan.swap:
        d1, d2 = d2, d1
    if d2 % lnc != 0:
        return False
    tiles = (d1 + _TILE - 1) // _TILE
    # Widest free dims: the schedule tables span ceil(t/128), the token block spans
    # ceil(d1 / 128) * 128, and the accumulator spans ceil(d1 / 128) * (d2 / lnc).
    if chunks > _FREE_MAX or tiles * _TILE > _FREE_MAX:
        return False
    if tiles * (d2 // lnc) > _FREE_MAX:
        return False
    # Per-core SBUF bytes per partition, mirroring the kernel's shard choice: d1 / lnc
    # rows when transpose_a shards d1, else d2 / lnc columns.
    if plan.transpose_a and d1 % (lnc * _TILE) == 0 and d1 // lnc >= _TILE:
        rows_per_core, cols_per_core = d1 // lnc, d2
    else:
        rows_per_core, cols_per_core = d1, d2 // lnc
    row_tiles = (rows_per_core + _TILE - 1) // _TILE
    # Per slot: one block of a, plus its transposed copy with transpose_a.
    blocks_per_slot = 2 if plan.transpose_a else 1
    token_block_bytes = itemsize * (
        blocks_per_slot * row_tiles * _TILE  # block(s) of a
        + cols_per_core  # + the masked moving tile of b
    )
    resident = row_tiles * cols_per_core * 4  # fp32 output accumulator
    resident += _U_WG * token_block_bytes  # U_WG live token-block slots
    resident += itemsize * min(cols_per_core, _MOVING_FMAX)  # epilogue output store buffer
    resident += (_SCHED_TABLES * chunks + _SCHED_VECS * g) * 4  # schedule tables + vectors
    return resident <= _SBUF_BUDGET


def _ragged_shapes_ok(a, b, offs) -> bool:
    """Shape/dtype gate for the ragged kernels.

    Must not read values in ``offs``: it lives on device, so any predicate over it
    forces the host transfer this path exists to remove. The kernels accept any sorted
    ``offs``, so there is nothing to check.
    """
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.dtype != b.dtype or a.dtype not in _RAGGED_DTYPES:
        return False
    if not isinstance(offs, torch.Tensor) or offs.dim() != 1:
        return False
    if a.dim() != 2:
        return False
    # The per-expert kernels fail to compile at g == 1 (a zero-length offs shift). The flat
    # kernels can take g == 1.
    if offs.shape[0] < 2 and (b.dim() not in (2, 3) or _flat_variant(a, b, offs) is None):
        return False
    # Per-group schedule vectors put g on a free dim.
    if offs.shape[0] > _FREE_MAX:
        return False
    itemsize = a.element_size()
    # The kernels shard the output's free dim across one SPMD program per logical
    # NeuronCore, so that dim must divide evenly.
    lnc = int(get_logical_neuron_cores())
    if b.dim() == 3:  # 2Dx3D: a (r, d1) @ b (g, d1, d2) -> (r, d2)
        r, d1 = a.shape
        g, d1b, d2 = b.shape
        if d1 != d1b or offs.shape[0] != g:
            return False
        if d2 % lnc != 0:
            return False
        # Untested below one tile; decline rather than guess.
        if r < _TILE:
            return False
        # The flat kernels can take a call over the per-expert kernel's SBUF budget.
        return _ragged_2d3d_fits(d1, d2, g, lnc, itemsize) or _flat_variant(a, b, offs) is not None
    if b.dim() == 2:  # 2Dx2D: a (d1, t) @ b (t, d2) -> (g, d1, d2)
        d1, t = a.shape
        tb, d2 = b.shape
        g = offs.shape[0]
        if t != tb or t < _TILE:
            return False
        if _flat_variant(a, b, offs) is not None:
            return True
        # Size for the kernel call the dispatch will make.
        plan = _ragged_2d2d_plan(a, b, lnc)
        return _ragged_2d2d_fits(plan, d1, d2, (t + _TILE - 1) // _TILE, g, lnc, itemsize)
    return False


def _flat_variant(a, b, offs):
    """Return the flat kernel for a call, or ``None``.

    ``None`` keeps the per-expert ragged kernel. The plan reads only shapes, strides and
    dtypes. The dispatcher cache key holds the strides of a non-contiguous input.
    """
    from .nki_kernels._grouped_mm_flat_plan import _flat_plan, fits_2d2d

    variant = _flat_plan(a, b, offs)
    if variant == "2d2d_flat" and not fits_2d2d(a, b, offs, int(get_logical_neuron_cores())):
        return None
    return variant


def _transposes_in(node):
    """Return 1 for a last-two-dim transpose, 0 for an alias, else ``None``."""
    aten = torch.ops.aten
    if node.op != "call_function" or not node.args or not isinstance(node.args[0], torch.fx.Node):
        return None
    val = node.args[0].meta.get("val")
    nd = val.dim() if isinstance(val, torch.Tensor) else 3
    if node.target is aten.transpose.int:
        return 1 if sorted(d % nd for d in node.args[1:3]) == [nd - 2, nd - 1] else None
    if node.target is aten.permute.default:
        last_two = [*range(nd - 2), nd - 1, nd - 2]
        return 1 if [d % nd for d in node.args[1]] == last_two else None
    if node.target is aten.t.default:
        return 1 if nd == 2 else None
    if node.target is aten.alias.default:
        return 0
    return None


def _traced_source(b):
    """Return the traced tensor that holds the data of ``b``, and the count of last-two-dim
    transposes from it to ``b``. Return ``(None, 0)`` if the trace does not show it."""
    from torch.fx.experimental.proxy_tensor import get_proxy_mode, get_proxy_slot

    mode = get_proxy_mode()
    slot = None if mode is None else get_proxy_slot(b, mode.tracer, None)
    if slot is None:
        return None, 0
    node, count = slot.proxy.node, 0
    while (step := _transposes_in(node)) is not None:
        node, count = node.args[0], count + step
    if node is slot.proxy.node:
        return b, 0
    for tensor, proxy in mode.tracer.tensor_tracker.items():
        if proxy.proxy.node is node:
            return tensor, count
    return None, 0


_warned_weight_transpose = False


def _traced_weight(b):
    """Return the 2Dx3D weight operand for a traced graph.

    A traced graph stores each value row-major in its own shape. A weight operand that is
    an odd number of transposes away from its source costs an in-graph transpose. neuronx-cc
    can place that transpose in the HBM range of a live NKI output, which corrupts the output.
    So the kernel reads the source itself when the source has the same layout. Then the AOT
    partitioner saves or recomputes the source, not a transposed copy of it.
    """
    source, count = _traced_source(b)
    if source is None:
        return b
    if count % 2 == 0:
        return source
    global _warned_weight_transpose
    if not _warned_weight_transpose:
        _warned_weight_transpose = True
        logger.warning(
            "grouped_mm reads an expert weight through an in-graph transpose. neuronx-cc can "
            "place a live NKI output in the memory of that transpose. Compile with "
            "backend='neuron', which runs this call in eager."
        )
    return b


def ragged_grouped_mm_supported(a, b, offs) -> bool:
    """Check whether ragged grouped-matrix-multiplication kernels accept a call.

    Args:
        a (torch.Tensor): Left matrix operand.
        b (torch.Tensor): Right matrix operand.
        offs (torch.Tensor): One-dimensional cumulative group offsets.

    Returns:
        bool: ``True`` when the operand shapes and dtypes satisfy kernel limits.

    Note:
        This check neither reads offset values nor checks whether dynamic kernels
        are enabled.
    """
    return _ragged_shapes_ok(a, b, offs)


class _Ragged2d2dPlan(NamedTuple):
    """How the 2Dx2D kernel runs ``grouped_mm(a (D1, T), b (T, D2))``; see ``_ragged_2d2d_plan``."""

    transpose_a: bool
    swap: bool


def _ragged_2d2d_plan(a, b, lnc) -> _Ragged2d2dPlan:
    """Decide how the 2Dx2D kernel runs ``grouped_mm(a (D1, T), b (T, D2)) -> (E, D1, D2)``.

    The kernel contracts over T with both operands in ``(T, ...)`` layout, T on the
    partition axis; ``a`` is the stationary operand and ``b`` the moving one. ``b`` is always
    ``(T, D2)``. Two choices remain, made from shapes, strides and ``lnc`` alone:

    ``transpose_a`` -- which layout of ``a`` the kernel reads:

    - True when ``a`` is contiguous, i.e. in its natural ``(D1, T)`` layout. The kernel reads
      it as-is and transposes each 128-row block to ``(T, D1)`` on-chip, which is cheaper than
      a separate HBM transpose of all of ``a``.
    - False otherwise: the kernel reads ``a.mT``, which is ``(T, D1)``. For a transposed view
      of a contiguous ``(T, D1)`` tensor, as autograd passes it, that needs no copy.

    ``swap`` -- which operand is stationary:

    - True when ``a`` is read as ``a.mT``, ``d1 > d2`` and ``d1 % lnc == 0``. The call runs as
      ``grouped_mm(b.mT, a.mT).mT``, so the smaller dim is stationary (fewer tiles, wider
      matmul) and ``d1``, now the output column dim, splits evenly across the cores.
    - Always False with ``transpose_a``: the kernel applies its on-chip transpose to the
      stationary operand, so ``a`` stays stationary.
    """
    transpose_a = a.is_contiguous()
    d1, d2 = a.shape[0], b.shape[1]
    swap = not transpose_a and d1 > d2 and d1 % lnc == 0
    return _Ragged2d2dPlan(transpose_a=transpose_a, swap=swap)


def _ragged_2d2d_run(plan, a, b, offs, traced=False):
    """Run ``grouped_mm(a (D1, T), b (T, D2))`` on the 2Dx2D kernel as ``plan`` decides.

    ``traced`` calls the NKI kernels directly, as in ``_ragged_fn``.
    """
    from .nki_kernels import grouped_mm_ragged as ops

    if traced:
        grouped_mm_ragged_2d_2d_at_op = ops.grouped_mm_ragged_2d_2d_at_nki
        grouped_mm_ragged_2d_2d_op = ops.grouped_mm_ragged_2d_2d_nki
    else:
        grouped_mm_ragged_2d_2d_at_op = ops.grouped_mm_ragged_2d_2d_at_op
        grouped_mm_ragged_2d_2d_op = ops.grouped_mm_ragged_2d_2d_op

    if plan.transpose_a:
        return grouped_mm_ragged_2d_2d_op(a, b, offs)
    if plan.swap:
        # grouped_mm(a, b) == grouped_mm(b.mT, a.mT).mT: bit-identical in bf16, within
        # fp32 rounding in fp32.
        return grouped_mm_ragged_2d_2d_at_op(b, a.mT, offs).transpose(-2, -1)
    return grouped_mm_ragged_2d_2d_at_op(a.mT, b, offs)


def _ragged_fn(variant: str, plan: _Ragged2d2dPlan | None = None, traced: bool = False):
    """Return the function that runs ``variant`` of the ragged grouped multiplication.

    A ``"2d2d"`` function runs ``plan``, or the plan of its inputs when ``plan`` is ``None``.
    ``traced`` gives the form for a decomposition: it calls the NKI kernels directly, so
    the trace holds the NKI HOP and not an opaque custom op.
    """
    from .nki_kernels import grouped_mm_ragged as ops

    if traced:
        grouped_mm_ragged_2d_3d_op = ops.grouped_mm_ragged_2d_3d_nki
    else:
        grouped_mm_ragged_2d_3d_op = ops.grouped_mm_ragged_2d_3d_op

    if variant == "2d3d":
        # The kernel returns exactly (R, D2) via its exact-count ragged tail tile; no
        # spare rows, so no slice.
        if not traced:
            return grouped_mm_ragged_2d_3d_op

        def fn(a, b, offs):
            weight = _traced_weight(b)
            return grouped_mm_ragged_2d_3d_op(a, weight, offs)

        return fn
    if variant == "2d2d":

        def fn(a, b, offs):
            p = _ragged_2d2d_plan(a, b, int(get_logical_neuron_cores())) if plan is None else plan
            return _ragged_2d2d_run(p, a, b, offs, traced)

        return fn
    from .nki_kernels._grouped_mm_flat_plan import kernel_fn

    return kernel_fn(variant, traced)


def _ragged_variant(a, b, offs) -> str:
    """Return the kernel variant for a call that the ragged gate accepted: flat when the
    flat plan takes it, else ``"2d3d"`` or ``"2d2d"`` by the rank of ``b``."""
    return _flat_variant(a, b, offs) or ("2d3d" if b.dim() == 3 else "2d2d")


def grouped_mm_traceable(a, b, offs, bias=None, out_dtype=None) -> bool:
    """Check whether a traced graph can hold a ``_grouped_mm`` call as NKI kernels.

    The ragged kernels read ``offs`` on device, so a new ``offs`` value does not recompile.
    The NKI frontend needs static shapes. The aligned kernels read ``offs`` on host, so a
    call outside the ragged gate cannot go in a graph.
    The backward formula saves the strides of ``b``, and the Neuron forward graph cannot
    return a symbolic stride, so the strides must be static too.
    """
    if not use_dynamic_nki_kernels():
        return False
    tensors = (a, b, offs)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return False
    if not all(isinstance(d, int) for t in tensors for d in (*t.shape, *t.stride())):
        return False
    if offs.dtype not in (torch.int32, torch.int64):
        return False
    if bias is not None or out_dtype not in (None, a.dtype):
        return False
    return _ragged_shapes_ok(a, b, offs)


def _in_graph_call_ok(a, b, offs, b_transposed) -> bool:
    """Check one traced call: the ragged gate takes it, and it needs no in-graph transpose
    of a 2Dx3D weight that is a transpose of its source."""
    if not _ragged_shapes_ok(a, b, offs):
        return False
    if b.dim() != 3 or not b_transposed:
        return True
    from .nki_kernels._grouped_mm_flat_plan import reads_source

    return _flat_variant(a, b, offs) is not None and reads_source(b)


def _graph_calls(a, b, offs):
    """Return ``(a, b, b_transposed)`` for the call and for each backward call that autograd
    adds, or ``None`` if a backward call has no ragged kernel.

    The core autograd formula picks the backward calls by layout. Meta tensors stand in for
    the backward operands, so only their shapes count.
    """
    grad = torch.is_grad_enabled()

    def meta(*shape):
        return torch.empty(shape, dtype=a.dtype, device="meta")

    g = offs.shape[0]
    if b.dim() == 3:
        (r, k), n = a.shape, b.shape[2]
        transposed = b.mT.is_contiguous() and not b.is_contiguous()
        calls = [(a, b, transposed)]
        if grad and a.requires_grad:
            calls.append((meta(r, n), meta(g, n, k), not transposed))
        if grad and b.requires_grad:
            x, y = (meta(r, n), meta(r, k)) if transposed else (meta(r, k), meta(r, n))
            calls.append((x.mT, y, False))
        return calls
    (d1, t), d2 = a.shape, b.shape[1]
    calls = [(a, b, False)]
    if grad and a.requires_grad:
        # For any other layout of ``a`` the grad of ``a`` is a 3Dx2D call.
        if not (a.mT.is_contiguous() and not a.is_contiguous()):
            return None
        calls.append((meta(t, d2), meta(g, d2, d1), True))
    if grad and b.requires_grad:
        calls.append((meta(t, d1), meta(g, d1, d2), False))
    return calls


def grouped_mm_in_graph(a, b, offs, bias=None, out_dtype=None) -> bool:
    """Check whether a ``_grouped_mm`` call and its backward calls can all go in a graph.

    Each call needs the ragged gate, and none may need an in-graph transpose of an expert
    weight (see ``_traced_weight``). The strides of ``b`` show its layout, so this check
    runs before AOTAutograd, on the call that the user wrote.
    """
    if not grouped_mm_traceable(a, b, offs, bias, out_dtype):
        return False
    # The torch fake kernel of _grouped_mm takes 16-bit inputs only.
    if a.dtype not in (torch.bfloat16, torch.float16):
        return False
    calls = _graph_calls(a, b, offs)
    return calls is not None and all(_in_graph_call_ok(x, y, offs, t) for x, y, t in calls)


def grouped_mm_reads_weight_source(a, b, offs, bias=None, out_dtype=None) -> bool:
    """Check whether a traced 2Dx3D call reads a transposed weight ``b`` in its stored
    layout ``b.mT``."""
    if not isinstance(b, torch.Tensor) or b.dim() != 3:
        return False
    if not grouped_mm_traceable(a, b, offs, bias, out_dtype):
        return False
    from .nki_kernels._grouped_mm_flat_plan import reads_stored_weight

    return _flat_variant(a, b, offs) is not None and reads_stored_weight(b)


def grouped_mm_reads_token_rows(a, b, offs, bias=None, out_dtype=None) -> bool:
    """Check whether a traced 2Dx2D call reads a transposed ``a`` in place, as the token rows
    ``a.mT``."""
    if not isinstance(a, torch.Tensor) or a.dim() != 2 or a.is_contiguous():
        return False
    if not a.mT.is_contiguous() or not grouped_mm_traceable(a, b, offs, bias, out_dtype):
        return False
    return b.dim() == 2 and _flat_variant(a, b, offs) is not None


def grouped_mm_traced(a, b, offs):
    """Run a call that ``grouped_mm_traceable`` accepts, in a form for a traced graph."""
    offs = offs.to(torch.int32)
    return _ragged_fn(_ragged_variant(a, b, offs), traced=True)(a, b, offs)


_RAGGED_KERNELS: dict[tuple[str, _Ragged2d2dPlan | None], object] = {}


def _ragged_kernel(variant: str, plan: _Ragged2d2dPlan | None = None):
    """Kernel whose traced graph contains the ragged NKI custom call.

    Built lazily so ``import torch_neuronx`` does not pull in NKI. ``variant`` comes from
    ``_ragged_variant``; a ``"2d2d"`` kernel also takes its ``plan`` (see
    ``_ragged_2d2d_plan``), and each plan gets its own traced kernel.
    """
    key = (variant, plan)
    if key not in _RAGGED_KERNELS:
        from .torch_mlir.kernel import TorchMlirKernel

        _RAGGED_KERNELS[key] = TorchMlirKernel(
            _ragged_fn(variant, plan), op_name="aten::_grouped_mm"
        )
    return _RAGGED_KERNELS[key]


class GroupedMMRaggedNKIImpl(TorchMlirOpImpl):
    """Provide the dynamic NKI implementation for ragged grouped matrix multiplication.

    Note:
        This pad-free implementation accepts unaligned, sorted ``offs`` without
        host transfer. ``TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`` turns it off.
    """

    def __init__(self):
        # out_dtype (arg 4) is a ScalarType, not data: keep it a Python int, not a device tensor.
        super().__init__(
            aten_op_name="aten::_grouped_mm", torch_fn=torch._grouped_mm, static_argnums=(4,)
        )

    def translate_args(self, *args, **kwargs):
        """Translate ATen arguments for ragged implementation selection.

        Args:
            *args (Any): Positional ``_grouped_mm`` arguments.
            **kwargs (Any): Keyword ``_grouped_mm`` arguments.

        Returns:
            tuple[tuple, dict]: ``(a, b, offs)`` and an options mapping containing
            ``bias`` and ``out_dtype``.
        """
        (a, b, offs), _ = _translate_grouped_mm_args(*args, **kwargs)
        bias, out_dtype = _grouped_mm_options(*args, **kwargs)
        return (a, b, offs), {"bias": bias, "out_dtype": out_dtype}

    def can_handle(self, a, b, offs, bias=None, out_dtype=None) -> bool:
        # The kernels add no bias and always return the input dtype.
        """Check whether the dynamic ragged kernels can handle a call.

        Args:
            a (torch.Tensor): Left matrix operand.
            b (torch.Tensor): Right matrix operand.
            offs (torch.Tensor): Cumulative group offsets.
            bias (torch.Tensor | None, optional): Bias tensor. Defaults to ``None``.
            out_dtype (torch.dtype | None, optional): Requested output dtype. Defaults to ``None``.

        Returns:
            bool: ``True`` when the options and operand constraints pass.

        Note:
            Ragged kernels do not support bias or an output dtype differing from ``a``.
            This shape gate does not read offset values; callers must provide sorted offsets.
        """
        if bias is not None or out_dtype not in (None, a.dtype):
            return False
        return _ragged_shapes_ok(a, b, offs)

    def get_lower_func(self):
        """Return the cache-miss lowering function for the ragged NKI kernel.

        Returns:
            Callable: A lowering function that runs the kernel ``_ragged_variant`` selects.

        Note:
            Lowering, not ``execute()``, is the dispatch hook. Using the inherited
            ``TorchMlirOpImpl`` kernel would route to the aligned-only MLIR lowering.
        """

        def grouped_mm_ragged_lower(*args, **kwargs):
            """Lower a grouped-matrix-multiplication call to a ragged NKI kernel.

            Args:
                *args (Any): Positional ``_grouped_mm`` arguments.
                **kwargs (Any): Keyword ``_grouped_mm`` arguments.

            Returns:
                Any: The selected ragged kernel's lowered representation.
            """
            (a, b, offs), _ = self.translate_args(*args, **kwargs)
            variant = _ragged_variant(a, b, offs)
            plan = None
            if variant == "2d2d":
                plan = _ragged_2d2d_plan(a, b, int(get_logical_neuron_cores()))
            return _ragged_kernel(variant, plan).lower(a, b, offs)

        return grouped_mm_ragged_lower

    def execute(self, *args, **kwargs) -> ExecutionResult:
        """Execute the selected ragged NKI kernel.

        Args:
            *args (Any): Positional kernel arguments beginning with ``a``, ``b``, and ``offs``.
            **kwargs (Any): Keyword arguments accepted for interface compatibility.

        Returns:
            ExecutionResult: The kernel output, or the caught exception message on failure.
        """
        try:
            a, b, offs = args[0], args[1], args[2]
            out = _ragged_fn(_ragged_variant(a, b, offs))(a, b, offs)
            return ExecutionResult(success=True, output=out)
        except Exception as e:
            return ExecutionResult(success=False, error_msg=str(e))

    def _execute_impl(self, *args, **kwargs) -> ExecutionResult:
        raise NotImplementedError("GroupedMMRaggedNKIImpl uses execute(), not _execute_impl()")


class GroupedMMTiledImpl(TorchMlirOpImpl):
    """Lowers ``torch._grouped_mm`` through ``grouped_mm_decomposition``.

    The decomposition calls the tiled NKI kernels, so eager and torch.compile take the
    same path. Declines a call that carries a ``bias`` or a non-default ``out_dtype``,
    since the kernels add no bias and always return the input dtype. Enabled by
    TORCH_NEURONX_USE_TILED_GROUPED_MM_KERNELS=1.
    """

    def __init__(self):
        super().__init__(
            aten_op_name="aten::_grouped_mm",
            torch_fn=torch._grouped_mm,
            static_argnames=("out_dtype",),
        )

    def can_handle(self, *args, **kwargs) -> bool:
        if len(args) < 3:
            return False
        a, b, offs = args[0], args[1], args[2]
        bias, out_dtype = _grouped_mm_options(*args, **kwargs)
        if bias is not None or out_dtype not in (None, a.dtype):
            return False
        return tiled_grouped_mm_supported(a, b, offs)


def _padded_rows(t, g):
    """Rows of the padded operand for ``t`` rows split into ``g`` groups, for any ``offs``.

    Each group rounds up to whole tiles, adding at most ``_TILE - 1`` rows, and rows past
    ``offs[-1]`` are dropped. Padding every call to this bound keeps the shapes the
    compiled graphs see independent of the routing, so a new ``offs`` never recompiles.
    """
    return -(-(t + (_TILE - 1) * g) // _TILE) * _TILE


def _padded_offs(offs):
    """Group ends after rounding every group up to whole tiles, computed on host.

    Reading ``offs`` costs a sync, but the result is only ``g`` integers; the per-row maps
    are built on device from it.
    """
    padded_offs, prev, total = [], 0, 0
    for end in offs.detach().to("cpu", torch.int64).tolist():
        total += -(-(end - prev) // _TILE) * _TILE
        padded_offs.append(total)
        prev = end
    return torch.tensor(padded_offs, dtype=torch.int32).to(offs.device)


def _row_maps(offs, padded_offs, t):
    """Map rows between the caller's layout and the padded one.

    Returns ``src``, the row of ``a`` that feeds each padded row (-1 for padding), and
    ``dst``, the padded row that holds each of the ``t`` output rows (-1 past ``offs[-1]``).
    """
    g = offs.shape[0]
    padded = _padded_rows(t, g)
    zero = offs.new_zeros(1)
    starts = torch.cat([zero, offs[:-1]])
    padded_starts = torch.cat([zero, padded_offs[:-1]])
    lengths = offs - starts

    rows = torch.arange(padded, dtype=offs.dtype, device=offs.device)
    group = (padded_offs[None, :] <= rows[:, None]).sum(1).to(offs.dtype)
    clamped = group.clamp(max=g - 1)
    local = rows - padded_starts[clamped]
    src = torch.where((group < g) & (local < lengths[clamped]), starts[clamped] + local, -1)

    rows = torch.arange(t, dtype=offs.dtype, device=offs.device)
    group = (offs[None, :] <= rows[:, None]).sum(1).to(offs.dtype)
    clamped = group.clamp(max=g - 1)
    dst = torch.where(group < g, padded_starts[clamped] + rows - starts[clamped], -1)
    return src, dst


def _take_rows(x, index, dim):
    """``x`` gathered along ``dim`` at ``index``, with zeros where ``index`` is -1."""
    picked = x.index_select(dim, index.clamp(min=0))
    shape = [1] * x.dim()
    shape[dim] = -1
    return torch.where((index >= 0).reshape(shape), picked, 0)


def _pad_2d3d(a, offs, padded_offs):
    src, dst = _row_maps(offs, padded_offs, a.shape[0])
    return _take_rows(a, src, 0), dst


def _pad_2d2d(a, b, offs, padded_offs):
    src, _ = _row_maps(offs, padded_offs, a.shape[1])
    return _take_rows(a, src, 1), _take_rows(b, src, 0)


def _grouped_mm_aligned_2d3d_compute(padded_a, b, padded_offs):
    """2Dx3D product over tile-aligned groups. Padding rows of ``padded_a`` are zero."""
    t, d1 = padded_a.shape
    g, _, d2 = b.shape
    b_index = (
        padded_offs[:, None] // _TILE <= torch.arange(t // _TILE, device=padded_a.device)
    ).sum(0)
    b_index = torch.clamp(b_index, 0, g - 1)
    a_batched = padded_a.reshape(t // _TILE, _TILE, d1)
    r_batched = (a_batched.float() @ b[b_index].float()).to(padded_a.dtype)
    return r_batched.reshape(t, d2)


def _grouped_mm_aligned_2d2d_compute(padded_a, padded_b, padded_offs):
    """2Dx2D product over tile-aligned groups. Padding columns are zero."""
    from .nki_kernels.grouped_mm import grouped_mm_2d_2d_op

    columns = padded_b.shape[-1]
    padding = -columns % int(get_logical_neuron_cores())
    if padding:
        padded_b = torch.nn.functional.pad(padded_b, (0, padding))
    result = grouped_mm_2d_2d_op(padded_a, padded_b, padded_offs)
    return result[..., :columns] if padding else result


def _grouped_mm_3d3d_compute(a, b):
    return (a.float() @ b.float()).to(a.dtype)


def _unpad_3d2d(padded_out, dst):
    return _take_rows(padded_out, dst, 0).mT.contiguous()


def _unpad_2d3d(padded_out, dst):
    return _take_rows(padded_out, dst, 0)


_ALIGNED_KERNELS: dict[str, object] = {}


def _aligned_kernel(fn):
    """Fixed-shape ``TorchMlirKernel`` for ``fn``. Its inputs never encode ``offs`` values,
    so it compiles once per shape."""
    if fn.__name__ not in _ALIGNED_KERNELS:
        from .torch_mlir.kernel import TorchMlirKernel

        _ALIGNED_KERNELS[fn.__name__] = TorchMlirKernel(fn, op_name=f"grouped_mm::{fn.__name__}")
    return _ALIGNED_KERNELS[fn.__name__]


def _run(fn, *args):
    context = ExecutionContext(original_inputs=args, original_kwargs={})
    return _aligned_kernel(fn)(*args, context=context)


def torch_grouped_mm(a, b, offs, bias=None, out_dtype=None):
    """Aligned ``aten::_grouped_mm`` for all 2D/3D operand combinations.

    The 3Dx3D case is a batched product without offsets. The 3Dx2D case uses
    the transposed 2Dx3D identity; its offsets partition output columns.
    Pads every group to whole tiles, then pads the total to ``_padded_rows`` so the
    padding, product and unpadding graphs all see shapes fixed by ``(t, g)`` and never by
    ``offs`` values. Each compiles once per shape. It serves every call when the dynamic and the
    tiled kernels are off, and the shapes that the ragged kernels decline when the dynamic kernels
    are on.
    """
    if bias is not None:
        raise NotImplementedError("aten::_grouped_mm on Neuron does not support bias")
    if out_dtype is not None and out_dtype != a.dtype:
        raise NotImplementedError(
            f"aten::_grouped_mm on Neuron requires out_dtype == a.dtype "
            f"(got out_dtype={out_dtype}, a.dtype={a.dtype})"
        )
    if a.dim() not in (2, 3) or b.dim() not in (2, 3):
        raise RuntimeError("aten::_grouped_mm requires 2D or 3D operands")
    if a.dtype != b.dtype:
        raise RuntimeError("aten::_grouped_mm requires operands with the same dtype")
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError("aten::_grouped_mm requires float16, bfloat16 or float32 operands")
    a_is_3d, b_is_3d = a.dim() == 3, b.dim() == 3
    if (a_is_3d or b_is_3d) and a.shape[-1] != b.shape[-2]:
        raise RuntimeError("aten::_grouped_mm contraction dimensions must match")
    if (offs is None) != (a_is_3d and b_is_3d):
        raise RuntimeError("aten::_grouped_mm requires offsets exactly when an operand is 2D")
    if a_is_3d and b_is_3d:
        if a.shape[0] != b.shape[0]:
            raise RuntimeError("aten::_grouped_mm batch dimensions must match")
        return _run(_grouped_mm_3d3d_compute, a, b)
    if offs.dim() != 1 or offs.dtype != torch.int32 or offs.stride(0) != 1:
        raise RuntimeError("aten::_grouped_mm requires contiguous 1D int32 offsets")
    if a_is_3d:
        if offs.shape[0] != a.shape[0]:
            raise RuntimeError("aten::_grouped_mm batch dimensions must match offsets")
        # (A[g] @ B[:, start:end]).T == B[:, start:end].T @ A[g].T.
        a, b = b.mT, a.mT
    elif b_is_3d and offs.shape[0] != b.shape[0]:
        raise RuntimeError("aten::_grouped_mm batch dimensions must match offsets")

    padded_offs = _padded_offs(offs)
    if b.dim() == 3:
        padded_a, dst = _run(_pad_2d3d, a, offs, padded_offs)
        padded_out = _run(_grouped_mm_aligned_2d3d_compute, padded_a, b, padded_offs)
        return _run(_unpad_3d2d if a_is_3d else _unpad_2d3d, padded_out, dst)
    padded_a, padded_b = _run(_pad_2d2d, a, b, offs, padded_offs)
    return _run(_grouped_mm_aligned_2d2d_compute, padded_a, padded_b, padded_offs)


class GroupedMMAlignedImpl(OperationImplementation):
    """Aligned grouped_mm, run as a sequence of fixed-shape kernels.

    No lowering of its own: the C++ dispatch cache keys on shapes, and this op's padding
    depends on ``offs`` values, so it runs on the Python path and each kernel it calls is
    cached instead.
    """

    def translate_args(self, *args, **kwargs):
        (a, b, offs), _ = _translate_grouped_mm_args(*args, **kwargs)
        bias, out_dtype = _grouped_mm_options(*args, **kwargs)
        return (a, b, offs), {"bias": bias, "out_dtype": out_dtype}

    def can_handle(self, a, b, offs, bias=None, out_dtype=None) -> bool:
        if bias is not None or out_dtype not in (None, a.dtype) or b.dim() not in (2, 3):
            return False
        return super().can_handle(a, b, offs)

    def _execute_impl(self, a, b, offs, bias=None, out_dtype=None) -> ExecutionResult:
        return ExecutionResult(
            success=True, output=torch_grouped_mm(a, b, offs, bias=bias, out_dtype=out_dtype)
        )


# Select the ragged dynamic kernels or the tiled kernels. The padded static lowering serves the
# shapes that the ragged kernels decline, and every call when neither is on.
if use_dynamic_nki_kernels():
    GroupedMMRaggedNKIImpl = neuron_op("aten::_grouped_mm", priority=70)(GroupedMMRaggedNKIImpl)
elif use_tiled_grouped_mm_kernels():
    GroupedMMTiledImpl = neuron_op("aten::_grouped_mm", priority=60)(GroupedMMTiledImpl)
if use_dynamic_nki_kernels() or not use_tiled_grouped_mm_kernels():
    GroupedMMAlignedImpl = neuron_op(
        "aten::_grouped_mm", disable_dtype_autocast=True, disable_empty_shortcircuit=True
    )(GroupedMMAlignedImpl)

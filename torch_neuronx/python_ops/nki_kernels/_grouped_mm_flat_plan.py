"""Plan and schedule tables of the grouped_mm kernels in ``_grouped_mm_flat.py``.

``grouped_mm.py`` gates a call with ``_flat_plan`` and ``fits_2d2d``, and runs it with the
function ``kernel_fn`` returns. The kernels build the schedule tables on device.
"""

import os

import torch

from torch_neuronx.python_ops import grouped_mm as _gm
from torch_neuronx.python_ops.grouped_mm import (
    _FREE_MAX,
    _MOVING_FMAX,
    _SBUF_BUDGET,
    _TILE,
    _Ragged2d2dPlan,
    _ragged_2d2d_fits,
    _ragged_2d3d_fits,
    _traced_source,
)
from torch_neuronx.python_ops.grouped_mm import _traced_weight as _ragged_traced_weight

# Flat-schedule kernels (_grouped_mm_flat.py). A block or a group is _FLAT_U tiles.
_FLAT_U = 8
_FLAT_ROWS = _FLAT_U * _TILE
_FLAT_DTYPES = (torch.bfloat16, torch.float16)
# Contraction widths up to this load a whole block of rows in one DMA; wider ones load
# one tile per DMA.
_FLAT_BLOCK_MAX_D = 1024
# The kernels' schedule build holds a few float32 values per expert on every partition.
# At 1024 experts they fit in the SBUF headroom over _SBUF_BUDGET.
_FLAT_MAX_EXPERTS = 1024
# The schedule build computes rows in float32, which is exact below this.
_FLAT_MAX_ROWS = 1 << 23
_FLAT_RUN = _FLAT_ROWS // 2
# Calls with at most this many output columns give each core its own work items.
_FLAT_SPLIT_MAX_N = 1024
# PSUM accumulators of one 2Dx2D round: 2 KiB banks of 512 float32 columns.
_FLAT_PSUM_BANKS = 8
# Most work items per loop iteration: block items, tile items, split tile items, groups.
_FLAT_PB_MAX = 4
_FLAT_PT_MAX = 4
_FLAT_PT_SPLIT_MAX = 8
_FLAT_PG_MAX = 4
# Fewest block items per row for two full block-table rows per loop iteration before trn3.
_FLAT_U2_BLOCKS = 3
# Each item in a loop iteration holds one register per run or tile and one for its expert.
# The compiler cannot spill registers.
_FLAT_REGISTERS = 32
# A transposing weight load moves an expert in groups of 16 rows.
_FLAT_WT_ROWS = 16
# Cap unrolled rows and their PE instructions to bound compile time.
_FLAT_UNROLL_ROWS = 64
_FLAT_UNROLL_PE = 8192
_FLAT_UNROLL_ROW_PE = 512


def _flat_2d3d_bytes(d, d2, lnc, itemsize):
    """Per-partition SBUF bytes of the 2Dx3D flat kernel's loop body."""
    contraction_tiles = (d + _TILE - 1) // _TILE
    cols = d2 // lnc
    width = min(cols, _MOVING_FMAX)
    out_tiles = (cols + width - 1) // width
    # U token tiles and their transposes, one expert's weights, and U output tiles.
    rows = _FLAT_U * (d + contraction_tiles * _TILE + out_tiles * width)
    return itemsize * (rows + contraction_tiles * cols)


def _flat_item_bytes(d, cols, tiles, itemsize):
    """Per-partition SBUF bytes of one 2Dx3D work item of ``tiles`` token tiles."""
    contraction_tiles = (d + _TILE - 1) // _TILE
    width = min(cols, _MOVING_FMAX)
    out_tiles = (cols + width - 1) // width
    rows = tiles * (d + contraction_tiles * _TILE + out_tiles * width)
    return itemsize * (rows + contraction_tiles * cols)


def _flat_2d3d_config(d, d2, lnc, itemsize):
    """Return ``(p_block, p_tile, ut, split)`` for the 2Dx3D flat kernel.

    ``split`` gives each core its own items over all output columns. Each loop iteration
    runs the most items that fit in SBUF. A tile item has the size that gives the most
    tiles per iteration, and the smaller size on a tie, which recomputes fewer rows.
    """
    split = lnc > 1 and d2 <= _FLAT_SPLIT_MAX_N
    split = split and _flat_item_bytes(d, d2, _FLAT_U, itemsize) <= _SBUF_BUDGET
    cols = d2 if split else d2 // lnc

    def most(tiles, limit, registers):
        per_item = _flat_item_bytes(d, cols, tiles, itemsize)
        limit = min(limit, _FLAT_REGISTERS // registers)
        return max([0] + [p for p in range(1, limit + 1) if p * per_item <= _SBUF_BUDGET])

    p_block = max(1, most(2 * (_FLAT_RUN // _TILE), _FLAT_PB_MAX, 3))
    limit = _FLAT_PT_SPLIT_MAX if split else _FLAT_PT_MAX
    p_tile, ut = max(
        ((most(ut, limit, ut + 1), ut) for ut in (_FLAT_U // 2, _FLAT_U)),
        key=lambda c: (c[0] * c[1], -c[1]),
    )
    return p_block, p_tile, ut, split


def _dma_transpose_off():
    """The DMA transpose does not compile with NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE=true (HostCC)."""
    return os.environ.get("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "").lower() == "true"


def _trn3_or_later():
    from torch_neuronx.utils import get_platform_target

    return get_platform_target() not in ("trn1", "trn2")


def _transposing_load_ok(b, lnc):
    """Whether the 2Dx3D kernel can load the weight ``b`` from ``b.mT`` by DMA transpose."""
    # The DMA transpose moves 2-byte elements.
    if b.element_size() != 2 or _dma_transpose_off():
        return False
    return b.shape[2] % (_FLAT_WT_ROWS * lnc) == 0


def _flat_a_t(a):
    """Whether the 2Dx3D kernel loads its token tiles by DMA transpose, which moves 2-byte
    elements. Only trn3 and later: on trn2 the DMA transposes are slower than the PE ones."""
    if a.element_size() != 2 or _dma_transpose_off():
        return False
    return _trn3_or_later()


def _flat_x2():
    """Whether the 2Dx3D kernel runs two table rows per loop iteration. Only trn3 and later:
    on trn2 it does not pay at the model level."""
    return _trn3_or_later()


def _flat_u2(block, p_block):
    """Return ``(u2_block, u2_tile)``: whether the 2Dx3D kernel's block and tile loops run two
    full table rows per iteration. Only before trn3, where ``_flat_x2`` is off. A call that runs
    the block table does it in both loops only with at least _FLAT_U2_BLOCKS items per block
    row."""
    if _trn3_or_later():
        return False, False
    if block:
        on = p_block >= _FLAT_U2_BLOCKS
        return on, on
    return False, True


def _flat_hw_rows():
    """Whether the 2Dx3D kernel reads its schedule table rows with the hardware DGE. Only
    before trn3."""
    return not _trn3_or_later()


def _flat_w_t(b, lnc):
    """Return ``b.mT`` if ``b`` is a transposed view that the 2Dx3D kernel can load by DMA
    transpose, else ``None``. The kernel then reads each expert in its stored layout."""
    if b.is_contiguous() or not b.mT.is_contiguous():
        return None
    return b.mT if _transposing_load_ok(b, lnc) else None


def _flat_unroll(rows, pe):
    """Unrolled rows: at most ``rows``, and none if a row has more than _FLAT_UNROLL_ROW_PE
    PE instructions."""
    if pe > _FLAT_UNROLL_ROW_PE:
        return 0
    return min(rows, _FLAT_UNROLL_ROWS, _FLAT_UNROLL_PE // pe)


def _flat_unroll_2d3d(r, g, block, ut, s, p_block, p_tile, d, cols):
    """Rows of the block and the tile table to unroll: ``(k_block, k_tile)``.

    These are rows that every routing of all ``r`` rows fills. The kernel checks the row
    count on device and runs every row in the loop if it is smaller. A tile table split
    across the cores (``s > 1``) is not unrolled: it measured slower.
    """
    pe_per_tile = -(-d // _TILE) * (1 + -(-cols // _MOVING_FMAX))
    if block:
        rows = max(0, r - g * (_FLAT_RUN - 1)) // _FLAT_ROWS // (s * p_block)
        return _flat_unroll(rows, p_block * _FLAT_U * pe_per_tile), 0
    if s > 1:
        return 0, 0
    rows = max(0, r - g * (_TILE - 1)) // (ut * _TILE) // (s * p_tile)
    return 0, _flat_unroll(rows, p_tile * ut * pe_per_tile)


def _flat_2d2d_shard(d1, d2, lnc):
    """Per-core output ``(rows, cols)`` of the 2Dx2D flat kernel."""
    if d1 % (lnc * _TILE) == 0 and d1 // lnc >= _TILE:
        return d1 // lnc, d2
    return d1, d2 // lnc


def _flat_2d2d_keeps_order(d1, d2, lnc, itemsize):
    """Whether a 2Dx2D call with ``d1 > d2`` keeps its operand order, so the kernel writes the
    result in its requested layout and the caller needs no transposed copy.

    The kernel otherwise swaps, putting the narrower width on the stationary side. It keeps the
    order when the wider width splits over the cores in whole row tiles and fits in SBUF: each core
    then loads half of the wider operand, as after a swap. Without the split each core would load
    all of it. Only before trn3.
    """
    if _trn3_or_later():
        return False
    rows, _ = _flat_2d2d_shard(d1, d2, lnc)
    return rows < d1 and _flat_2d2d_bytes(d1, d2, lnc, itemsize) <= _SBUF_BUDGET


def _flat_unroll_2d2d(t, p, d1, d2, lnc):
    """Rows of the 2Dx2D first loop to unroll: rows that every routing of ``t`` rows fills."""
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    pe = p * _FLAT_U * -(-rows // _TILE) * -(-cols // _MOVING_FMAX)
    return _flat_unroll(t // _FLAT_ROWS // p, pe)


def _flat_2d2d_bytes(d1, d2, lnc, itemsize):
    """Per-partition SBUF bytes of the 2Dx2D flat kernel's loop body and accumulator."""
    if d1 % (lnc * _TILE) == 0 and d1 // lnc >= _TILE:
        rows, cols = d1 // lnc, d2
    else:
        rows, cols = d1, d2 // lnc
    row_tiles = (rows + _TILE - 1) // _TILE
    body = itemsize * _FLAT_U * (rows + cols) + itemsize * min(cols, _MOVING_FMAX)
    return body + 4 * row_tiles * cols


def _flat_2d2d_groups(d1, d2, lnc, itemsize):
    """Groups in one 2Dx2D loop iteration: the most that fit in SBUF."""
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    acc = 4 * ((rows + _TILE - 1) // _TILE) * cols
    group = itemsize * (_FLAT_U * (rows + cols) + min(cols, _MOVING_FMAX))
    return max([1] + [p for p in range(1, _FLAT_PG_MAX + 1) if acc + p * group <= _SBUF_BUDGET])


def _flat_2d2d_store_rows(d1, d2, lnc):
    """Output row tiles that the 2Dx2D kernel accumulates and stores at a time: the most whole
    row tiles whose 512-column tiles fit in the PSUM banks. Their bf16 copy then takes at most
    8 KiB per partition, loop-body scratch that the SBUF headroom over _SBUF_BUDGET holds.
    Return 0 if one row tile does not fit, and on trn3 and later: the kernel then stores each
    512-column tile on its own.
    """
    if _trn3_or_later():
        return 0
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    return min(-(-rows // _TILE), _FLAT_PSUM_BANKS // -(-cols // _MOVING_FMAX))


def _flat_2d2d_chunks(d1, d2, lnc, itemsize):
    """Return the output ``(rows, cols)`` per pass of a 2Dx2D call over the SBUF budget.

    Return ``None`` if no chunk fits. A pass reads every group again, so take the fewest
    passes, and on a tie the widest columns.
    """
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    # The kernel masks rows in 32-bit words.
    if rows % 2 or cols % 2:
        return None
    best = None
    for nr in range(1, -(-rows // _TILE) + 1):
        rc = min(rows, _TILE * -(-rows // (nr * _TILE)))
        for nc in range(1, cols // 2 + 1):
            cc = 2 * -(-cols // (2 * nc))
            body = itemsize * (_FLAT_U * (rc + cc) + min(cc, _MOVING_FMAX))
            acc = 4 * -(-rc // _TILE) * cc
            free = max(_FLAT_U * rc, _FLAT_U * cc, -(-rc // _TILE) * cc)
            if body + acc <= _SBUF_BUDGET and free <= _FREE_MAX:
                key = (-(-rows // rc) * -(-cols // cc), -cc)
                if best is None or key < best[0]:
                    best = (key, rc, cc)
                break
    return None if best is None else best[1:]


def _flat_2d3d_chunks(d, d2, lnc, itemsize):
    """Return ``(ut, cols)``: tiles per item and weight columns per chunk, for a 2Dx3D call
    whose expert weights do not fit in SBUF. Return ``None`` if no chunk fits.

    An item loads all its expert's weights once, so take the most tiles per item. Then take
    the widest chunk that divides the core's columns. A transposing weight load moves
    ``_FLAT_WT_ROWS`` columns at a time. A chunk is whole moving-operand tiles, or one tile.
    """
    cols = d2 // lnc
    contraction_tiles = (d + _TILE - 1) // _TILE
    # The token tile and its transpose span the whole contraction on a free dim.
    if contraction_tiles * _TILE > _FREE_MAX:
        return None
    step = _FLAT_WT_ROWS if cols % _FLAT_WT_ROWS == 0 else 1
    chunks = [
        c
        for c in range(cols, 0, -step)
        if cols % c == 0 and (c <= _MOVING_FMAX or c % _MOVING_FMAX == 0)
    ]
    for ut in (_FLAT_U, _FLAT_U // 2, 2, 1):
        for cc in chunks:
            tile = d + contraction_tiles * _TILE + min(cc, _MOVING_FMAX)
            if itemsize * (ut * tile + contraction_tiles * cc) <= _SBUF_BUDGET:
                return ut, cc
    return None


def _flat_plan(a, b, offs):
    """Return the flat kernel for a call, or ``None``.

    ``None`` leaves the call to the per-expert ragged kernel's gate. This reads only shapes,
    strides and dtypes. The dispatcher cache key holds the strides of a non-contiguous input.
    """
    if not 0 < offs.shape[0] <= _FLAT_MAX_EXPERTS:
        return None
    if max(a.shape) >= _FLAT_MAX_ROWS:
        return None
    if a.dtype not in _FLAT_DTYPES and not (b.dim() == 3 and a.dtype == torch.float32):
        return None
    lnc = int(_gm.get_logical_neuron_cores())
    if b.dim() == 3:
        d, d2 = b.shape[1], b.shape[2]
        # A block's runs are static-size DMAs, so ``a`` must hold one run.
        block = d <= _FLAT_BLOCK_MAX_D and a.shape[0] >= _FLAT_ROWS // 2
        if _flat_2d3d_bytes(d, d2, lnc, a.element_size()) <= _SBUF_BUDGET:
            return "2d3d_block" if block else "2d3d_tile"
        # 4-tile items may still fit. The per-expert kernel is faster where it fits.
        isz = a.element_size()
        if _ragged_2d3d_fits(d, d2, offs.shape[0], lnc, isz):
            return None
        if _flat_item_bytes(d, d2 // lnc, _FLAT_U // 2, isz) <= _SBUF_BUDGET:
            return "2d3d_tile"
        return "2d3d_chunked" if _flat_2d3d_chunks(d, d2, lnc, isz) else None
    d1, t = a.shape
    if t < _FLAT_ROWS:
        return None
    # The narrower width goes on the kernel's stationary side. The kernel masks rows in
    # 32-bit words, so each core's widths must be even.
    narrow, wide = sorted((d1, b.shape[1]))
    if narrow % 2 or wide % (2 * lnc):
        return None
    if _flat_2d2d_bytes(narrow, wide, lnc, a.element_size()) > _SBUF_BUDGET:
        return "2d2d_flat" if _flat_2d2d_chunks(d1, b.shape[1], lnc, a.element_size()) else None
    return "2d2d_flat"


def kernel_fn(variant, traced=False):
    """Return the function that runs ``variant``, a variant that ``_flat_plan`` returned.

    ``traced`` is as in ``grouped_mm._ragged_fn``.
    """
    from . import grouped_mm_flat as ops

    if traced:
        grouped_mm_flat_2d_2d_op = ops.grouped_mm_flat_2d_2d_nki
        grouped_mm_flat_2d_3d_op = ops.grouped_mm_flat_2d_3d_nki
    else:
        grouped_mm_flat_2d_2d_op = ops.grouped_mm_flat_2d_2d_op
        grouped_mm_flat_2d_3d_op = ops.grouped_mm_flat_2d_3d_op

    if variant == "2d2d_flat":

        def fn(a, b, offs):
            lnc = int(_gm.get_logical_neuron_cores())
            isz = a.element_size()
            rc, cc = 0, 0
            if _flat_2d2d_bytes(*sorted((a.shape[0], b.shape[1])), lnc, isz) > _SBUF_BUDGET:
                # Output passes fit either side. A swap would copy the whole result.
                swap = False
                rc, cc = _flat_2d2d_chunks(a.shape[0], b.shape[1], lnc, isz)
            else:
                swap = a.shape[0] > b.shape[1] and not _flat_2d2d_keeps_order(
                    a.shape[0], b.shape[1], lnc, isz
                )
            rows = a.mT
            if traced:
                # A transposed graph input reaches the kernel as the source that it transposes.
                source, count = _traced_source(a)
                rows = source if source is not None and count % 2 else rows
            x, y = (b, rows) if swap else (rows, b)
            d1, d2 = x.shape[1], y.shape[1]
            p = 1 if rc else _flat_2d2d_groups(d1, d2, lnc, isz)
            k = 0 if rc else _flat_unroll_2d2d(a.shape[1], p, d1, d2, lnc)
            s = 0 if rc else _flat_2d2d_store_rows(d1, d2, lnc)
            out = grouped_mm_flat_2d_2d_op(x, y, offs.to(torch.int32), p, k, rc, cc, s)[:-1]
            return out.transpose(-2, -1) if swap else out

        return fn
    block = variant == "2d3d_block"
    chunked = variant == "2d3d_chunked"

    def fn(a, b, offs):
        lnc = int(_gm.get_logical_neuron_cores())
        cc = 0
        if chunked:
            ut, cc = _flat_2d3d_chunks(b.shape[1], b.shape[2], lnc, a.element_size())
            p_block, p_tile, split = 1, 1, False
        else:
            p_block, p_tile, ut, split = _flat_2d3d_config(
                b.shape[1], b.shape[2], lnc, a.element_size()
            )
        s = lnc if split else 1
        cols = b.shape[2] if split else b.shape[2] // lnc
        k_block, k_tile = (
            (0, 0)
            if chunked
            else _flat_unroll_2d3d(
                a.shape[0], offs.shape[0], block, ut, s, p_block, p_tile, b.shape[1], cols
            )
        )
        if traced:
            weight, w_t = _traced_weight(b, lnc)
        else:
            w_t = _flat_w_t(b, lnc)
            weight, w_t = (b, False) if w_t is None else (w_t, True)
        return grouped_mm_flat_2d_3d_op(
            a,
            weight,
            offs.to(torch.int32),
            block,
            ut,
            p_block,
            p_tile,
            split,
            w_t,
            k_block,
            k_tile,
            cc,
            _flat_a_t(a),
            _flat_x2(),
            *_flat_u2(block, p_block),
            _flat_hw_rows(),
        )

    return fn


def fits_2d2d(a, b, offs, lnc):
    """Gate a 2Dx2D call that ``_flat_plan`` took. In the SBUF budget, the flat kernel takes the
    widths and expert counts of the transposing per-expert kernel, which it replaces, at any t,
    because it keeps its schedule in HBM. A call over the budget runs in output passes."""
    d1, d2, itemsize = a.shape[0], b.shape[1], a.element_size()
    narrow, wide = sorted((d1, d2))
    if _flat_2d2d_bytes(narrow, wide, lnc, itemsize) > _SBUF_BUDGET:
        return True
    return _ragged_2d2d_fits(_Ragged2d2dPlan(True, False), d1, d2, 0, offs.shape[0], lnc, itemsize)


def _traced_weight(b, lnc):
    """Return the 2Dx3D weight operand for a traced graph, and ``w_t``.

    A weight that is an odd number of transposes away from its source loads from the source
    by DMA transpose (see ``grouped_mm._traced_weight``). The in-graph transpose it avoids can
    land in the HBM range of an output that a runtime-trip-count loop wrote.
    """
    source, count = _traced_source(b)
    if source is None:
        w_t = _flat_w_t(b, lnc)
        return (b, False) if w_t is None else (w_t, True)
    if count % 2 and _transposing_load_ok(b, lnc):
        return source, True
    return _ragged_traced_weight(b), False


def reads_source(b):
    """Whether a traced 2Dx3D call reads the transposed weight ``b`` from its source."""
    return _transposing_load_ok(b, int(_gm.get_logical_neuron_cores()))


def reads_stored_weight(b):
    """Whether the 2Dx3D kernel reads the transposed weight ``b`` in its stored layout."""
    return _flat_w_t(b, int(_gm.get_logical_neuron_cores())) is not None

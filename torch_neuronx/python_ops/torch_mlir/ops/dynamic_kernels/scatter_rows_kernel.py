"""Row scatter-add with a runtime row count: target[index[i], :] += src[i, :] for i in [0, n).

The programs of a logical core split the columns. When hidden does not split evenly, target holds
one [rows, hidden] copy per program and each program updates only its own copy. The tiles run in
order. Inside a tile, a same-target matmul gives each row the fp32 sum of all rows with its
target, so duplicate rows write the same value. An inf or a NaN reaches only its own target
row, as on CPU. The unused partitions of the last partial tile repeat row n - 1 and add nothing
to the sums. An int64 index arrives as its [lo, hi] int32 view, and the index DMA reads the low
word.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .kernel_utils import (
    _DTYPE_BYTES,
    _TILE_M,
    _load_tile,
    free_dim_tiles,
    trip_stages,
    unroll_factor,
)

_COPY_ROWS = 1024
_MATMUL_N = 512
_FLT_MAX = 3.4028234663852886e38
_FINITE_MAX = {nl.bfloat16: 3.3895313892515355e38, nl.float16: 65504.0, nl.float32: _FLT_MAX}


def _load_index(index, idx_w, row, rows, wrap_rows, num_rows):
    """[128, 1] int32 target rows: ``index`` rows from ``row`` on, or the rows listed in ``rows``.

    A nonzero ``wrap_rows`` maps a negative index i to i + wrap_rows, as index_put does. A row
    out of [0, num_rows) is clamped into it, so no update lands outside the target. The bound check
    before the kernel raises for such an index.
    """
    idx = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
    if rows is None:
        nisa.dma_copy(
            dst=idx,
            src=index.ap(pattern=[[idx_w, _TILE_M], [1, 1]], scalar_offset=row, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
        )
    else:
        nisa.dma_copy(
            dst=idx,
            src=index.ap(pattern=[[idx_w, _TILE_M], [1, 1]], vector_offset=rows, indirect_dim=0),
        )
    if wrap_rows != 0:
        wrap = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
        nisa.tensor_scalar(
            dst=wrap,
            data=idx,
            op0=nl.less,
            operand0=0.0,
            op1=nl.multiply,
            operand1=float(wrap_rows),
        )
        wrapped = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
        nisa.tensor_tensor(dst=wrapped, data1=idx, data2=wrap, op=nl.add)
        idx = wrapped
    clamped = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
    nisa.tensor_scalar(
        dst=clamped,
        data=idx,
        op0=nl.maximum,
        operand0=0.0,
        op1=nl.minimum,
        operand1=float(num_rows - 1),
    )
    return clamped


def _gather_src(src, rows, hidden, h_start, h_width):
    tile = nl.ndarray((_TILE_M, h_width), src.dtype, nl.sbuf)
    nisa.dma_copy(
        dst=tile,
        src=src.ap(
            pattern=[[hidden, _TILE_M], [1, h_width]],
            offset=h_start,
            vector_offset=rows,
            indirect_dim=0,
        ),
    )
    return tile


def _same_target(idx, dtype, valid=None):
    """[128, 128] tile: same[j, p] = 1 when rows j and p have the same target and row j is real."""
    idx_f = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx)
    rows = nl.ndarray((_TILE_M, _TILE_M), nl.float32, nl.sbuf)
    nisa.memset(rows, 0.0)
    nisa.tensor_scalar(dst=rows, data=rows, op0=nl.add, operand0=idx_f)
    cols = nl.ndarray((_TILE_M, _TILE_M), nl.float32, nl.psum)
    nisa.nc_transpose(dst=cols, data=rows)
    same = nl.ndarray((_TILE_M, _TILE_M), dtype, nl.sbuf)
    if valid is None:
        nisa.tensor_scalar(dst=same, data=cols, op0=nl.equal, operand0=idx_f)
    else:
        nisa.tensor_scalar(
            dst=same, data=cols, op0=nl.equal, operand0=idx_f, op1=nl.multiply, operand1=valid
        )
    return same


def _add_into(target, idx, same, src_tile, hidden, h_start, h_width, t_off):
    """target[idx[p], h_start : h_start + h_width] += the src_tile rows j with same[j, p].

    ``t_off`` is the element offset of this program's target rows.
    """
    cur = nl.ndarray((_TILE_M, h_width), target.dtype, nl.sbuf)
    nisa.dma_copy(
        dst=cur,
        src=target.ap(
            pattern=[[hidden, _TILE_M], [1, h_width]],
            offset=h_start + t_off,
            vector_offset=idx,
            indirect_dim=0,
        ),
    )
    # 0 * inf and 0 * NaN are NaN in a matmul. One matmul adds the finite values. Two more count
    # the +inf (or NaN) and the -inf (or NaN) values of each target, which then add +inf and -inf.
    big = _FINITE_MAX[src_tile.dtype]
    fin = nl.ndarray((_TILE_M, h_width), src_tile.dtype, nl.sbuf)
    nisa.tensor_tensor(dst=fin, data1=src_tile, data2=src_tile, op=nl.subtract)
    non_finite = nl.ndarray((_TILE_M, h_width), nl.uint8, nl.sbuf)
    nisa.tensor_scalar(dst=non_finite, data=fin, op0=nl.not_equal, operand0=0.0)
    nisa.tensor_copy(dst=fin, src=src_tile)
    nisa.tensor_copy_predicated(fin, 0.0, non_finite)
    # -1 for +inf or NaN, else 0; and -1 for -inf or NaN, else 0.
    pos = nl.ndarray((_TILE_M, h_width), src_tile.dtype, nl.sbuf)
    nisa.tensor_scalar(
        dst=pos, data=src_tile, op0=nl.less_equal, operand0=big, op1=nl.subtract, operand1=1.0
    )
    neg = nl.ndarray((_TILE_M, h_width), src_tile.dtype, nl.sbuf)
    nisa.tensor_scalar(
        dst=neg, data=src_tile, op0=nl.greater_equal, operand0=-big, op1=nl.subtract, operand1=1.0
    )
    total = nl.ndarray((_TILE_M, h_width), target.dtype, nl.sbuf)
    for n0 in range(0, h_width, _MATMUL_N):
        nw = min(_MATMUL_N, h_width - n0)
        merged = nl.ndarray((_TILE_M, nw), nl.float32, nl.psum)
        nisa.nc_matmul(
            dst=merged,
            stationary=same,
            moving=fin[0:_TILE_M, n0 : n0 + nw],
            is_stationary_onezero=True,
        )
        pos_cnt = nl.ndarray((_TILE_M, nw), nl.float32, nl.psum)
        nisa.nc_matmul(
            dst=pos_cnt,
            stationary=same,
            moving=pos[0:_TILE_M, n0 : n0 + nw],
            is_stationary_onezero=True,
        )
        neg_cnt = nl.ndarray((_TILE_M, nw), nl.float32, nl.psum)
        nisa.nc_matmul(
            dst=neg_cnt,
            stationary=same,
            moving=neg[0:_TILE_M, n0 : n0 + nw],
            is_stationary_onezero=True,
        )
        acc = nl.ndarray((_TILE_M, nw), nl.float32, nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=cur[0:_TILE_M, n0 : n0 + nw], data2=merged, op=nl.add)
        # A count of -k gives k * 2 * FLT_MAX in fp32, which is +inf for k >= 1 and 0 for k == 0.
        inf = nl.ndarray((_TILE_M, nw), nl.float32, nl.sbuf)
        nisa.tensor_scalar(
            dst=inf,
            data=pos_cnt,
            op0=nl.multiply,
            operand0=-_FLT_MAX,
            op1=nl.multiply,
            operand1=2.0,
        )
        nisa.tensor_tensor(dst=acc, data1=acc, data2=inf, op=nl.add)
        nisa.tensor_scalar(
            dst=inf, data=neg_cnt, op0=nl.multiply, operand0=_FLT_MAX, op1=nl.multiply, operand1=2.0
        )
        nisa.tensor_tensor(dst=total[0:_TILE_M, n0 : n0 + nw], data1=acc, data2=inf, op=nl.add)
    nisa.dma_copy(
        dst=target.ap(
            pattern=[[hidden, _TILE_M], [1, h_width]],
            offset=h_start + t_off,
            vector_offset=idx,
            indirect_dim=0,
        ),
        src=total,
    )


def _emit_trip(width, row, src, index, idx_w, target, hidden, h_starts, h_widths, wrap_rows, view):
    """Add the ``width`` full tiles from ``row`` on. All loads go out before the updates."""
    idx_tiles = []
    src_tiles = []
    for slot in range(width):
        slot_row = row
        if slot > 0:
            slot_row = row + slot * _TILE_M
        idx_tiles.append(_load_index(index, idx_w, slot_row, None, wrap_rows, view[0]))
        seg_tiles = []
        for seg in range(len(h_starts)):
            seg_tiles.append(_load_tile(src, slot_row, hidden, h_starts[seg], h_widths[seg]))
        src_tiles.append(seg_tiles)
    for slot in range(width):
        same = _same_target(idx_tiles[slot], src.dtype)
        for seg in range(len(h_starts)):
            _add_into(
                target,
                idx_tiles[slot],
                same,
                src_tiles[slot][seg],
                hidden,
                h_starts[seg],
                h_widths[seg],
                view[1],
            )


def _emit_tail(rows, valid, src, index, idx_w, target, hidden, h_starts, h_widths, wrap_rows, view):
    idx = _load_index(index, idx_w, None, rows, wrap_rows, view[0])
    same = _same_target(idx, src.dtype, valid)
    for seg in range(len(h_starts)):
        tile = _gather_src(src, rows, hidden, h_starts[seg], h_widths[seg])
        _add_into(target, idx, same, tile, hidden, h_starts[seg], h_widths[seg], view[1])


def _copy_columns(base, out, hidden, h_starts, h_widths):
    """out[:, cols] = base[:, cols] for this program's columns, HBM to HBM."""
    num_rows = base.shape[0]
    for seg in range(len(h_starts)):
        for row in range(0, num_rows, _COPY_ROWS):
            rows = min(_COPY_ROWS, num_rows - row)
            nisa.dma_copy(
                dst=out.ap(
                    pattern=[[hidden, rows], [1, h_widths[seg]]],
                    offset=row * hidden + h_starts[seg],
                ),
                src=base.ap(
                    pattern=[[hidden, rows], [1, h_widths[seg]]],
                    offset=row * hidden + h_starts[seg],
                ),
            )


def _scatter_rows(src, index, target, ctrl, tail_rows, wrap_negative, base=None):
    num_rows, hidden = target.shape
    idx_w = index.shape[1]
    num_progs = nl.num_programs(axes=0)
    # (target rows, element offset of this program's copy)
    view = (num_rows, 0)
    if hidden % num_progs != 0:
        assert base is None and num_rows % num_progs == 0, "one target copy per program"
        view = (num_rows // num_progs, nl.program_id(axis=0) * (num_rows // num_progs) * hidden)
    wrap_rows = view[0] if wrap_negative else 0
    h_starts, h_widths = free_dim_tiles(hidden, target.dtype)
    if base is not None:
        _copy_columns(base, target, hidden, h_starts, h_widths)
    # A trip slot holds a src tile, its 3 matmul inputs, a NaN mask and two update tiles.
    unroll, log2_unroll = unroll_factor(h_widths, 7 * _DTYPE_BYTES.get(target.dtype, 2))

    ctrl_sbuf = nl.ndarray((1, 2), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ctrl_sbuf, src=ctrl[0:1, 0:2])
    num_full = nisa.scalar_load(ctrl_sbuf.ap([[2, 1], [1, 1]], 0))
    has_tail = nisa.scalar_load(ctrl_sbuf.ap([[2, 1], [1, 1]], 1))

    stages = trip_stages(unroll, log2_unroll)
    first_row = 0
    for stage in range(len(stages)):
        width = stages[stage][0]
        shift = stages[stage][1]
        mask = stages[stage][2]
        # (num_full >> shift) & mask trips; a zero mask keeps all the high bits.
        trips = num_full
        if shift > 0:
            trips = trips // (1 << shift)
        if mask > 0:
            trips = trips % (mask + 1)
        trip_rows = width * _TILE_M

        # Default-bound: later stages rebind these names.
        def body(i, width=width, first_row=first_row, trip_rows=trip_rows):
            row = i * trip_rows + first_row
            _emit_trip(
                width, row, src, index, idx_w, target, hidden, h_starts, h_widths, wrap_rows, view
            )

        nl.fori_loop(0, trips, body)
        first_row = trips * trip_rows + first_row

    rows = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
    nisa.dma_copy(dst=rows, src=tail_rows[0:_TILE_M, 0:1], dge_mode=nisa.dge_mode.hwdge)
    real = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
    nisa.dma_copy(dst=real, src=tail_rows[0:_TILE_M, 1:2], dge_mode=nisa.dge_mode.hwdge)
    valid = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.tensor_copy(dst=valid, src=real)

    def tail_body(_i):
        _emit_tail(
            rows, valid, src, index, idx_w, target, hidden, h_starts, h_widths, wrap_rows, view
        )

    nl.fori_loop(0, has_tail, tail_body)
    return target


@nki.jit()
def scatter_rows_kernel(src, index, target, ctrl, tail_rows):
    """Add ``src`` rows into ``target`` rows in place.

    Args:
        src (tensor): ``[128, hidden]`` at trace time and ``[n, hidden]`` at run time.
        index (tensor): Int32 ``[128, w]`` at trace time and ``[n, w]`` at run time. ``w == 2``
            is the ``[lo, hi]`` view of an int64 index.
        target (tensor): ``[rows, hidden]``, updated in place.
        ctrl (tensor): Int32 ``[1, 2]``: ``n // 128``, and 1 if ``n % 128 != 0`` else 0.
        tail_rows (tensor): Int32 ``[128, 2]``: ``min(128 * (n // 128) + p, n - 1)``, and 1 if
            that row is ``128 * (n // 128) + p`` else 0.

    Returns:
        tensor: ``target``.
    """
    return _scatter_rows(src, index, target, ctrl, tail_rows, wrap_negative=False)


@nki.jit()
def index_put_rows_kernel(src, index, target, ctrl, tail_rows):
    """``scatter_rows_kernel`` where a negative index counts from the end, as in index_put."""
    return _scatter_rows(src, index, target, ctrl, tail_rows, wrap_negative=True)


@nki.jit()
def scatter_rows_into_kernel(src, index, base, ctrl, tail_rows):
    """Out-of-place ``scatter_rows_kernel``: a new tensor equal to ``base`` plus the src rows.

    Args:
        src (tensor): ``[128, hidden]`` at trace time and ``[n, hidden]`` at run time.
        index (tensor): Int32 ``[128, w]`` at trace time and ``[n, w]`` at run time.
        base (tensor): ``[rows, hidden]``, not modified.
        ctrl (tensor): Int32 ``[1, 2]``, as in ``scatter_rows_kernel``.
        tail_rows (tensor): Int32 ``[128, 2]``, as in ``scatter_rows_kernel``.

    Returns:
        tensor: A new ``[rows, hidden]`` tensor.
    """
    out = nl.ndarray(base.shape, base.dtype, nl.shared_hbm)
    return _scatter_rows(src, index, out, ctrl, tail_rows, wrap_negative=False, base=base)

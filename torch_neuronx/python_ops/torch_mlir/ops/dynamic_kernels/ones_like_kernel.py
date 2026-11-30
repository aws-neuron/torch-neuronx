"""ones_like Kernel: output = 1 (same shape/dtype as input).

Dynamic m-dim with single block size = 128. The output value is independent of
the input data — each tile is filled with 1 via nisa.memset — but input_tensor
still defines the [m_static, hidden] shape/dtype baked into the NEFF, and the
runtime row count drives the dynamic-M loop. H is a compile-time constant,
tiled at trace time (a dtype-sized tile + a final short tile), so arbitrary H
needs no padding.

The adapter relies on the operand being unread: it passes the output buffer in
arg0's place rather than padding/copying the caller's tensor (elementwise.py's
``reads_input``).
"""

import nki
import nki.isa as nisa
import nki.language as nl

_UNROLL = 8
_TRIP_SBUF_BUDGET = 128 * 1024


def _run_ones_loop(
    count_reg,
    tiles_per_trip,
    result,
    hidden,
    tile_size_m,
    h_starts,
    h_widths,
    m_tile_start,
    row_start,
):
    """Fill and store several consecutive row tiles per dynamic loop trip."""

    def body(_i):
        """Fill and store one unrolled ones loop iteration.

        Args:
            _i (int): Loop iteration index.
        """
        for slot in range(1, tiles_per_trip):
            nisa.tensor_scalar(
                dst=row_start[slot],
                data=m_tile_start,
                op0=nl.add,
                operand0=slot * tile_size_m,
            )

        out_tiles = []
        for _slot in range(tiles_per_trip):
            seg_tiles = []
            for seg in range(len(h_starts)):
                h_width = h_widths[seg]
                out_tile = nl.ndarray((tile_size_m, h_width), result.dtype, nl.sbuf)
                nisa.memset(dst=out_tile, value=1.0)
                seg_tiles.append(out_tile)
            out_tiles.append(seg_tiles)

        for slot in range(tiles_per_trip):
            for seg in range(len(h_starts)):
                h_width = h_widths[seg]
                nisa.dma_copy(
                    dst=result.ap(
                        pattern=[[hidden, tile_size_m], [1, h_width]],
                        offset=h_starts[seg],
                        scalar_offset=row_start[slot],
                        indirect_dim=0,
                    ),
                    src=out_tiles[slot][seg],
                )

        nisa.tensor_scalar(
            dst=m_tile_start,
            data=m_tile_start,
            op0=nl.add,
            operand0=tiles_per_trip * tile_size_m,
        )

    nl.fori_loop(0, count_reg, body)


@nki.jit()
def ones_like_kernel(input_tensor, num_rows):
    """Create a tensor of ones over a runtime-dynamic row dimension.

    Args:
        input_tensor (tensor): ``[m_static, hidden]`` shape and dtype prototype in HBM.
        num_rows (tensor): Int32 ``[1, 1]`` count of rows to process.

    Returns:
        tensor: HBM tensor with the prototype shape and dtype whose first
            ``num_rows[0]`` rows contain ones.

    Note:
        ``num_programs`` is the launch-grid width. Later rows are left unwritten, and the
        input values are not read, so the adapter may pass the output buffer as arg0.
    """
    m_static, hidden = input_tensor.shape

    tile_size_m = 128
    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)

    if hidden % num_programs == 0:
        h_span = hidden // num_programs
        h_base = program_id * h_span
    else:
        h_span = hidden
        h_base = 0

    # Free-dim tile width ~4 KB/partition (DMA saturation knee): bf16/fp16 -> 2048,
    # fp32 -> 1024. H compile-time constant -> resolved at trace time; tile_size_h-
    # wide tiles plus a final short tile of `hidden % tile_size_h` — arbitrary H.
    _dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(input_tensor.dtype), 2)
    tile_size_h = min(h_span, 4096 // _dtype_bytes)
    h_starts, h_widths = [], []
    _off = 0
    while _off < h_span:
        _w = min(tile_size_h, h_span - _off)
        h_starts.append(h_base + _off)
        h_widths.append(_w)
        _off += _w

    _trip_bytes = len(h_starts) * tile_size_h * _dtype_bytes
    unroll = 1
    log2_unroll = 0
    while unroll * 2 <= _UNROLL and 2 * unroll * _trip_bytes <= _TRIP_SBUF_BUDGET:
        unroll *= 2
        log2_unroll += 1

    result = nl.ndarray((m_static, hidden), input_tensor.dtype, nl.shared_hbm)

    num_rows_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=num_rows_sbuf, src=num_rows[0])
    num_full_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=num_full_sbuf, data=num_rows_sbuf, op0=nl.add, operand0=-1)
    nisa.tensor_scalar(dst=num_full_sbuf, data=num_full_sbuf, op0=nl.right_shift, operand0=7)

    m_tile_start = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.memset(m_tile_start, 0.0)

    row_start = [m_tile_start]
    for k in range(1, unroll):
        row_start.append(nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf, name=f"row_start_{k}"))

    # A bulk stage removes most loop fences. A scalar stage handles all residual
    # full tiles; adding intermediate stages hurts small-M latency even at zero trips.
    widths = [unroll]
    shifts = [log2_unroll]
    masks = [0]
    if unroll > 1:
        widths.append(1)
        shifts.append(0)
        masks.append(unroll - 1)

    for stage in range(len(widths)):
        count_sbuf = num_full_sbuf
        if shifts[stage] > 0:
            shifted = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf, name=f"n_shr{stage}")
            nisa.tensor_scalar(
                dst=shifted,
                data=count_sbuf,
                op0=nl.right_shift,
                operand0=shifts[stage],
            )
            count_sbuf = shifted
        if masks[stage] > 0:
            masked = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf, name=f"n_msk{stage}")
            nisa.tensor_scalar(
                dst=masked,
                data=count_sbuf,
                op0=nl.bitwise_and,
                operand0=masks[stage],
            )
            count_sbuf = masked

        count_reg = nisa.register_alloc()
        nisa.register_load(count_reg, count_sbuf)
        _run_ones_loop(
            count_reg,
            widths[stage],
            result,
            hidden,
            tile_size_m,
            h_starts,
            h_widths,
            m_tile_start,
            row_start,
        )

    full_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=full_rows,
        data=num_full_sbuf,
        op0=nl.multiply,
        operand0=tile_size_m,
    )
    tail_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=tail_rows,
        data1=num_rows_sbuf,
        data2=full_rows,
        op=nl.subtract,
    )
    tail_rows_reg = nisa.register_alloc()
    nisa.register_load(dst=tail_rows_reg, src=tail_rows)

    for seg in range(len(h_starts)):
        h_start = h_starts[seg]
        h_width = h_widths[seg]
        out_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
        nisa.memset(dst=out_tile, value=1.0)
        nisa.dma_copy(
            dst=result.ap(
                pattern=[[hidden, tail_rows_reg], [1, h_width]],
                offset=h_start,
                scalar_offset=full_rows,
                indirect_dim=0,
            ),
            src=out_tile.ap(pattern=[[h_width, tail_rows_reg], [1, h_width]]),
        )

    return result

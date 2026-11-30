"""Shared skeleton for the no-pad dynamic elementwise kernels: bake H, split the free dim
per program, walk a runtime row count with an unrolled fori_loop, close with an overlapping
tail tile. A kernel supplies only ``compute(dst, in_tiles, aux, h_width)``, which must be
module-level -- NKI rejects calls to functions nested inside a jit kernel.
"""

import nki.isa as nisa
import nki.language as nl

_TILE_M = 128
_TILE_BYTES = 4096  # free-dim tile size per partition: the DMA saturation knee
_DTYPE_BYTES = {nl.bfloat16: 2, nl.float16: 2, nl.float32: 4, nl.int16: 2, nl.bool_: 1}

# Row tiles per trip. Each trip pays a ~7us back-edge fence that does not scale with the
# data it moves, so fatter trips is the only lever. Swept 1..32: 8 is the knee (see the PR
# tables). Power of two -- the trip-count split shifts.
_UNROLL_MAX = 8

# Per-partition SBUF ceiling for one trip (trn2 has 192 KB). Phase batching keeps every
# slot's tiles live, so a large H drops the unroll factor instead of overflowing SBUF.
_TRIP_SBUF_BUDGET = 128 * 1024


def free_dim_tiles(hidden, dtype):
    """Split a hidden dimension into this program's compile-time tiles.

    Args:
        hidden (int): Width of each input row.
        dtype (object): NKI element dtype used to determine the byte-limited tile width.

    Returns:
        tuple: Lists of tile start offsets and corresponding widths.

    Note:
        The free dimension, rather than rows, is split so runtime row counts remain unpadded;
        unequal per-program trip counts can hang the Neuron device.
    """
    num_progs = nl.num_programs(axes=0)
    prog_id = nl.program_id(axis=0)
    if hidden % num_progs == 0:
        h_span = hidden // num_progs
        h_base = prog_id * h_span
    else:
        h_span = hidden
        h_base = 0

    tile_size_h = min(h_span, _TILE_BYTES // _DTYPE_BYTES.get(dtype, 2))
    h_starts, h_widths = [], []
    off = 0
    while off < h_span:
        width = min(tile_size_h, h_span - off)
        h_starts.append(h_base + off)
        h_widths.append(width)
        off += width
    return h_starts, h_widths


def unroll_factor(h_widths, live_bytes_per_element):
    """Choose a power-of-two unroll factor using the SBUF budget.

    Args:
        h_widths (Sequence): Compile-time widths of the hidden-dimension segments.
        live_bytes_per_element (int): Bytes held per element for operands, output, and scratch.

    Returns:
        tuple: Selected unroll factor and its base-two logarithm.

    Note:
        Only compile-time values participate, so every program selects the same factor. The
        base factor remains one even when a single slot exceeds the trip budget.
    """
    per_slot = len(h_widths) * max(h_widths) * live_bytes_per_element
    unroll, log2_unroll = 1, 0
    while unroll * 2 <= _UNROLL_MAX and (unroll * 2) * per_slot <= _TRIP_SBUF_BUDGET:
        unroll *= 2
        log2_unroll += 1
    return unroll, log2_unroll


def trip_stages(unroll, log2_unroll):
    """Build the staged loop widths, shifts, and masks for an unroll factor.

    Args:
        unroll (int): Power-of-two maximum number of row tiles per trip.
        log2_unroll (int): Base-two logarithm of ``unroll``.

    Returns:
        list: ``(width, shift, mask)`` tuples for full trips, leftover bits, and mop-up.

    Note:
        Each stage pays a loop-entry fence even for zero trips, so the cascade stops at width
        four before a width-one mop-up.
    """
    if unroll == 1:
        return [(1, 0, 0)]
    if unroll <= 4:
        return [(unroll, log2_unroll, 0), (1, 0, unroll - 1)]
    stages, width, shift = [], unroll, log2_unroll
    while width >= 4:
        stages.append((width, shift, 0 if width == unroll else 1))
        width //= 2
        shift -= 1
    stages.append((1, 0, 3))  # the width-4 stage took bit 2; bits 0-1 remain
    return stages


def _row_controls(ctrl, narrow):
    """Full-tile count and tail row from ``_ctrl_tensor``. ``narrow`` is for an unroll of 4+."""
    ctrl_sbuf = nl.ndarray((1, 3), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ctrl_sbuf, src=ctrl[0:1, 0:3])
    num_full = nisa.scalar_load(ctrl_sbuf.ap([[3, 1], [1, 1]], 1 if narrow else 0))
    tail_row = nisa.scalar_load(ctrl_sbuf.ap([[3, 1], [1, 1]], 2))
    return num_full, tail_row


def _load_tile(src, row, hidden, h_start, h_width):
    tile = nl.ndarray((_TILE_M, h_width), src.dtype, nl.sbuf)
    nisa.dma_copy(
        dst=tile,
        src=src.ap(
            pattern=[[hidden, _TILE_M], [1, h_width]],
            offset=h_start,
            scalar_offset=row,
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.hwdge,
    )
    return tile


def _load_column(src, row):
    """[128, 1] tile of a [m_static, 1] operand at row offset ``row`` (row stride 1)."""
    tile = nl.ndarray((_TILE_M, 1), src.dtype, nl.sbuf)
    nisa.dma_copy(
        dst=tile,
        src=src.ap(pattern=[[1, _TILE_M], [1, 1]], scalar_offset=row, indirect_dim=0),
        dge_mode=nisa.dge_mode.hwdge,
    )
    return tile


def _load_and_compute(
    width, row, inputs, out_dtype, hidden, h_starts, h_widths, compute, aux, column
):
    """Compute the ``width`` tiles from ``row`` on. All loads go out before the compute.

    Plain loops: the NKI parser rejects comprehensions and starred unpacking.
    """
    in_tiles = []
    for slot in range(width):
        slot_row = row
        if slot > 0:
            slot_row = row + slot * _TILE_M
        col = None
        if column is not None:
            col = _load_column(column, slot_row)
        seg_tiles = []
        for seg in range(len(h_starts)):
            tiles = []
            for src_idx in range(len(inputs)):
                tiles.append(
                    _load_tile(inputs[src_idx], slot_row, hidden, h_starts[seg], h_widths[seg])
                )
            if col is not None:
                tiles.append(col)
            seg_tiles.append(tiles)
        in_tiles.append(seg_tiles)

    out_tiles = []
    for slot in range(width):
        seg_tiles = []
        for seg in range(len(h_starts)):
            dst = nl.ndarray((_TILE_M, h_widths[seg]), out_dtype, nl.sbuf)
            compute(dst, in_tiles[slot][seg], aux, h_widths[seg])
            seg_tiles.append(dst)
        out_tiles.append(seg_tiles)
    return out_tiles


def _store(width, row, out_tiles, result, hidden, h_starts, h_widths):
    for slot in range(width):
        slot_row = row
        if slot > 0:
            slot_row = row + slot * _TILE_M
        for seg in range(len(h_starts)):
            nisa.dma_copy(
                dst=result.ap(
                    pattern=[[hidden, _TILE_M], [1, h_widths[seg]]],
                    offset=h_starts[seg],
                    scalar_offset=slot_row,
                    indirect_dim=0,
                ),
                src=out_tiles[slot][seg],
                dge_mode=nisa.dge_mode.hwdge,
            )


def run_dynamic_m_loop(
    ctrl,
    inputs,
    result,
    out_dtype,
    hidden,
    h_starts,
    h_widths,
    compute,
    live_bytes_per_element,
    aux=None,
    column=None,
):
    """Process every row for a runtime-sized leading dimension.

    Args:
        ctrl (nl.NkiTensor): Runtime full-tile count and tail-row control tensor.
        inputs (Sequence): Full-width source tensors.
        result (nl.NkiTensor): Destination tensor in shared HBM modified in place.
        out_dtype (object): NKI dtype for destination tiles.
        hidden (int): Full hidden width and row stride.
        h_starts (Sequence): Hidden-segment start offsets.
        h_widths (Sequence): Hidden-segment widths.
        compute (Callable): Module-level function that fills one destination tile.
        live_bytes_per_element (int): Per-element live storage used to choose unroll.
        aux (object, optional): Auxiliary value passed to ``compute``. Defaults to ``None``.
        column (nl.NkiTensor, optional): Column operand broadcast over the free dimension.
            Defaults to ``None``.

    Note:
        The unconditional tail starts at ``M - 128`` and can overlap the full tiles (see
        ``_ctrl_tensor``). Every access stays within ``[0, M)``, so no padding is required and
        ``out=`` can back ``result``. The tail loads before the loops to overlap the first trip.
    """
    unroll, log2_unroll = unroll_factor(h_widths, live_bytes_per_element)
    num_full, tail_row = _row_controls(ctrl, unroll >= 4)
    tail = _load_and_compute(
        1, tail_row, inputs, out_dtype, hidden, h_starts, h_widths, compute, aux, column
    )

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
            tiles = _load_and_compute(
                width, row, inputs, out_dtype, hidden, h_starts, h_widths, compute, aux, column
            )
            _store(width, row, tiles, result, hidden, h_starts, h_widths)

        nl.fori_loop(0, trips, body)
        first_row = trips * trip_rows + first_row

    _store(1, tail_row, tail, result, hidden, h_starts, h_widths)


def run_dynamic_m_sweep(
    ctrl, enable, inputs, result, out_dtype, hidden, h_starts, h_widths, compute
):
    """Compute every row again, one tile per trip, if the runtime ``enable`` is 1."""
    num_full, tail_row = _row_controls(ctrl, False)

    def body(i):
        row = i * _TILE_M
        tiles = _load_and_compute(
            1, row, inputs, out_dtype, hidden, h_starts, h_widths, compute, None, None
        )
        _store(1, row, tiles, result, hidden, h_starts, h_widths)

    def tail_body(_i):
        tiles = _load_and_compute(
            1, tail_row, inputs, out_dtype, hidden, h_starts, h_widths, compute, None, None
        )
        _store(1, tail_row, tiles, result, hidden, h_starts, h_widths)

    nl.fori_loop(0, num_full * enable, body)
    nl.fori_loop(0, enable, tail_body)

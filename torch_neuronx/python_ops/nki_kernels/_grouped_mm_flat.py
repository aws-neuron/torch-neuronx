"""Flat-schedule grouped_mm NKI kernels.

  grouped_mm_flat_2d_3d  a(R, D) @ b(E, D, F) -> (R, F)            forward, dgrad
  grouped_mm_flat_2d_2d  a(T, D1)^T @ b(T, D2) -> (E, D1, D2)      weight gradient

Each kernel builds its schedule tables from ``offs`` on device, in HBM scratch, before
its loops (``_Schedule``). Each kind of work runs in one ``fori_loop`` over its table, with
a trip count computed on device, so the kernel body does not grow with the number of
experts and a new routing does not recompile. The rows that every routing of all rows fills can
also run unrolled before the loop, so their loads and stores overlap across rows.

Every write is independent of the store order. The last block or tile of an expert
moves back to end at the expert's last row, and an unused tile slot repeats the last
tile, so a repeated write puts identical values in rows of the same expert. Partial
weight-gradient sums go to a scratch expert slot that the caller drops.
"""
# ruff: noqa: N803, N806
# nl.fori_loop traces its body immediately, so closing over the enclosing loop
# variable is safe here.
# ruff: noqa: B023

import nki
import nki.isa as nisa
import nki.language as nl

U = 8  # token tiles per block, tile-table row, and weight-gradient group
H = U // 2  # token tiles per run of a block
M_TILE = 128
LOG_U = U.bit_length() - 1
LOG_M_TILE = M_TILE.bit_length() - 1
DC = 128
D1T = 128
TOK = 128
PSUM_ACC = 8  # 2 KiB PSUM banks per partition, one (128, 512) fp32 accumulator each
P = 128  # partitions: the schedule build puts one table row on each
EB = 128  # experts per block on the free axis of the schedule build


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype, nl.sbuf)


def _col(t, width, c):
    """Column ``c`` of a ``(P, width)`` tile."""
    return t.ap([[width, P], [1, 1]], c)


class _Schedule:
    """Builds the schedule tables of a flat kernel from ``offs`` on device.

    Every partition holds the experts on its free axis, ``EB`` at a time, and table rows
    go on the partitions, ``P`` at a time. Expert ``e`` owns a run of consecutive table
    rows, so a row's expert is the number of experts whose runs end at or before it, and
    sums over the experts before it give its offsets. The engines compute in float32,
    which is exact for these integers: the plan keeps them below ``2**23``.
    """

    def __init__(self, offs):
        (E,) = offs.shape
        self.E = E
        self.blocks = []
        self.fcounts = []
        for e0 in range(0, E, EB):
            n = min(EB, E - e0)
            ends = _sb((P, n), nl.int32)
            nisa.dma_copy(ends, offs.ap([[0, P], [1, n]], e0))
            starts = _sb((P, n), nl.int32)
            if e0:
                nisa.dma_copy(starts, offs.ap([[0, P], [1, n]], e0 - 1))
            else:
                nisa.memset(_col(starts, n, 0), 0)
                if n > 1:
                    nisa.dma_copy(
                        starts.ap([[n, P], [1, n - 1]], 1), offs.ap([[0, P], [1, n - 1]], 0)
                    )
            counts = _sb((P, n), nl.int32)
            nisa.tensor_tensor(counts, ends, starts, nl.subtract)
            fcounts = _sb((P, n))
            nisa.tensor_copy(fcounts, counts)
            self.blocks.append((n, counts))
            self.fcounts.append(fcounts)
            if e0 + n == E:
                self.end = _col(ends, n, n - 1)
        self.zero = _sb((P, EB))
        nisa.memset(self.zero, 0.0)

    @staticmethod
    def ceil_shift(counts, shift):
        """``(counts + 2**shift - 1) >> shift``, int32."""
        out = _sb(counts.shape, nl.int32)
        nisa.tensor_scalar(out, counts, nl.add, (1 << shift) - 1)
        nisa.tensor_scalar(out, out, nl.right_shift, shift)
        return out

    def slots(self, items_fn, rows, clamp=False):
        """Map ``rows`` table rows to experts. Expert ``e`` owns ``items_fn(counts)[e]``
        consecutive rows. ``items_fn`` gets and returns one int32 block of experts.

        Returns the item total as a scalar and ``chunk(k)``, which gives for rows
        ``k * P + p`` the float32 ``(P, 1)`` tiles ``(e, j, start, count, items)``: the
        row's expert, its index in the expert, and the expert's start row, row count and
        item count. Past the total, ``e`` is the last expert and the rest is unused. With
        ``clamp``, a row at or past the total is the last live row ``max(total - 1, 0)``.
        """
        E = self.E
        kept = []
        carry = 0.0
        for n, counts in self.blocks:
            # The reducing instructions below read float32 operands.
            items = _sb((P, n))
            nisa.tensor_copy(items, items_fn(counts))
            ends = _sb((P, n))
            nisa.tensor_tensor_scan(
                ends, items, self.zero.ap([[EB, P], [1, n]]), carry, nl.add, nl.add
            )
            starts = _sb((P, n))
            nisa.tensor_tensor(starts, ends, items, nl.subtract)
            carry = _col(ends, n, n - 1)
            kept.append((n, self.fcounts[len(kept)], items, ends, starts))
        self.last_total = carry
        last = _sb((1, 1), nl.int32)
        nisa.tensor_copy(last, ends.ap([[n, 1], [1, 1]], n - 1))
        total = nisa.scalar_load(last)

        def chunk(k):
            s = _sb((P, 1))
            nisa.iota(s, [[1, 1]], k * P, channel_multiplier=1)
            if (k + 1) * P > rows:
                nisa.tensor_scalar(s, s, nl.minimum, float(rows - 1))
            if clamp:
                last = _sb((P, 1))
                nisa.tensor_scalar(last, carry, nl.add, -1.0)
                nisa.tensor_tensor(s, s, last, nl.minimum)
                nisa.tensor_scalar(s, s, nl.maximum, 0.0)
            # Sums over the experts whose runs end at or before s, and over those whose
            # runs start at or before s (one more: the row's own expert).
            acc = None
            for n, counts, items, ends, starts in kept:
                tmp = _sb((P, n))
                got = [_sb((P, 1)) for _ in range(5)]
                nisa.tensor_scalar_reduce(tmp, ends, nl.less_equal, s, nl.add, reduce_res=got[0])
                for g, edge, val in (
                    (got[1], ends, items),
                    (got[2], ends, counts),
                    (got[3], starts, items),
                    (got[4], starts, counts),
                ):
                    nisa.scalar_tensor_tensor(
                        tmp, edge, nl.less_equal, s, nl.multiply, val, reduce_res=g
                    )
                if acc is None:
                    acc = got
                else:
                    for x, y in zip(acc, got, strict=True):
                        nisa.tensor_tensor(x, x, y, nl.add)
            e, first, start, upto, start_next = acc
            nisa.tensor_scalar(e, e, nl.minimum, float(E - 1))
            j = _sb((P, 1))
            nisa.tensor_tensor(j, s, first, nl.subtract)
            count = _sb((P, 1))
            nisa.tensor_tensor(count, start_next, start, nl.subtract)
            items = _sb((P, 1))
            nisa.tensor_tensor(items, upto, first, nl.subtract)
            return s, e, j, start, count, items

        return total, chunk

    @staticmethod
    def store(table, row, k, width):
        """Store rows ``k * P ..`` of ``table``, read as rows of ``width``, from the int32
        ``(P, width)`` tile ``row``."""
        rows = table.shape[0] * table.shape[1] // width
        nr = min(P, rows - k * P)
        nisa.dma_copy(
            table.ap([[width, nr], [1, width]], k * P * width), row.ap([[width, nr], [1, width]])
        )


def _chunks(rows):
    return range((rows + P - 1) // P)


def _rows_of(total, per, rows):
    """``ceil(total / per)`` for a ``(P, 1)`` float32 total below ``rows * per``, as a scalar."""
    if per == 1:
        return None
    steps = _sb((P, rows), nl.int32)
    nisa.iota(steps, [[per, rows]], 0)
    fsteps = _sb((P, rows))
    nisa.tensor_copy(fsteps, steps)
    tmp = _sb((P, rows))
    out = _sb((P, 1))
    nisa.tensor_scalar_reduce(tmp, fsteps, nl.less, total, nl.add, reduce_res=out)
    one = _sb((1, 1), nl.int32)
    nisa.tensor_copy(one, out.ap([[1, 1], [1, 1]]))
    return nisa.scalar_load(one)


def _unroll(rows, k):
    """``(rows >= k, (rows >= k) * k)``: the kernel runs ``k`` unrolled rows only if all exist."""
    if not k:
        return None, None
    flag = rows >= k
    return flag, flag * k


def schedule_2d3d(offs, R, use_block, ut, per_b, per_t, k_block, k_tile, pad=0):
    """Build the 2Dx3D tables in HBM scratch, and return them and their loop bounds.

    A block item is two runs of ``H * 128`` rows. Experts with at least ``H * 128`` rows run
    as blocks with ``use_block``. The other experts with at least one tile run as tile
    items of ``ut`` tiles. Smaller experts run with exact-count DMAs. A run or a tile never
    passes its expert's last row: the last one moves back to end there, and unused tile
    slots repeat it. The block and the tile table hold ``per_b`` and ``per_t`` items per
    row. Slots past the live items repeat the last live item, which writes the same
    values to the same rows. Each table has ``pad`` spare rows past its last row, which a
    loop reads ahead and does not compute.

    Returns ``(blocks, tiles, small, bounds)``. ``bounds`` holds the table row counts
    ``n_blocks``, ``n_tiles``, ``n_small`` and the unroll bounds ``flag_block``,
    ``lo_block``, ``flag_tile``, ``lo_tile`` (``None`` where unused).
    """
    sc = _Schedule(offs)
    E = sc.E
    half, rows = H * M_TILE, U * M_TILE
    log_ut = ut.bit_length() - 1
    assert 1 << log_ut == ut, f"{ut=} must be a power of two"

    def blocks_of(counts):
        out = sc.ceil_shift(counts, LOG_U + LOG_M_TILE)
        nisa.scalar_tensor_tensor(out, counts, nl.greater_equal, float(half), nl.multiply, out)
        return out

    def tiles_of(counts):
        tiled = _sb(counts.shape, nl.int32)
        nisa.tensor_scalar(tiled, counts, nl.greater_equal, float(M_TILE))
        if use_block:
            nisa.scalar_tensor_tensor(tiled, counts, nl.less, float(half), nl.multiply, tiled)
        out = sc.ceil_shift(counts, LOG_M_TILE)
        nisa.tensor_tensor(out, out, tiled, nl.multiply)
        return sc.ceil_shift(out, log_ut)

    def small_of(counts):
        out = _sb(counts.shape, nl.int32)
        nisa.tensor_scalar(out, counts, nl.greater, 0.0)
        nisa.scalar_tensor_tensor(out, counts, nl.less, float(M_TILE), nl.multiply, out)
        return out

    def packed(items_fn, slots, per, width, row_fn):
        """Table of ``ceil(slots / per)`` rows of ``per`` items, and its row count."""
        n_rows = -(-slots // per)
        table = nl.ndarray((n_rows + pad, per * width), nl.int32, nl.private_hbm)
        n, chunk = sc.slots(items_fn, (n_rows + pad) * per, clamp=True)
        for k in _chunks((n_rows + pad) * per):
            row = _sb((P, width), nl.int32)
            row_fn(row, *chunk(k)[1:])
            sc.store(table, row, k, width)
        total = sc.last_total
        rows_n = _rows_of(total, per, n_rows)
        return table, n if rows_n is None else rows_n

    def block_row(row, e, j, start, count, _items):
        first = _sb((P, 1))
        nisa.tensor_scalar(first, j, nl.multiply, float(rows))
        last = _sb((P, 1))
        nisa.tensor_scalar(last, count, nl.add, float(-half))
        for h in range(2):
            t = _sb((P, 1))
            nisa.tensor_scalar(t, first, nl.add, float(h * half), op1=nl.minimum, operand1=last)
            # An empty table's row is read ahead but not computed: keep its rows inside ``a``.
            nisa.tensor_tensor(t, t, start, nl.add)
            nisa.tensor_scalar(_col(row, 3, h), t, nl.maximum, 0.0)
        nisa.tensor_copy(_col(row, 3, 2), e)

    steps = _sb((P, ut), nl.int32)
    nisa.iota(steps, [[M_TILE, ut]], 0)

    def tile_row(row, e, j, start, count, _items):
        first = _sb((P, 1))
        nisa.tensor_scalar(first, j, nl.multiply, float(ut * M_TILE))
        last = _sb((P, 1))
        nisa.tensor_scalar(last, count, nl.add, float(-M_TILE))
        t = _sb((P, ut))
        nisa.tensor_scalar(t, steps, nl.add, first, op1=nl.minimum, operand1=last)
        nisa.tensor_scalar(
            row.ap([[ut + 1, P], [1, ut]], 0), t, nl.add, start, op1=nl.maximum, operand1=0.0
        )
        nisa.tensor_copy(_col(row, ut + 1, ut), e)

    bounds = {}
    blocks = None
    if use_block:
        nb = -(-R // rows) + min(E, R // half)
        blocks, bounds["n_blocks"] = packed(blocks_of, nb, per_b, 3, block_row)
        bounds["flag_block"], bounds["lo_block"] = _unroll(bounds["n_blocks"], k_block)
    nt = -(-R // (ut * M_TILE)) + E + -(-E // ut)
    tiles, bounds["n_tiles"] = packed(tiles_of, nt, per_t, ut + 1, tile_row)
    bounds["flag_tile"], bounds["lo_tile"] = _unroll(bounds["n_tiles"], k_tile)

    small = nl.ndarray((E, 3), nl.int32, nl.private_hbm)
    bounds["n_small"], chunk = sc.slots(small_of, E)
    for k in _chunks(E):
        _, e, _, start, count, _ = chunk(k)
        row = _sb((P, 3), nl.int32)
        for c, v in enumerate((start, count, e)):
            nisa.tensor_copy(_col(row, 3, c), v)
        sc.store(small, row, k, 3)
    return blocks, tiles, small, bounds


def schedule_2d2d(offs, T, per, k_group):
    """Build the 2Dx2D group table and the empty-expert list in HBM scratch.

    Each expert gets ``ceil(count / (U * 128))`` groups, so an empty expert gets none. The
    last group of an expert stores its sum. The other groups store to the scratch slot
    ``E``. A group window never passes ``offs[-1]`` once ``offs[-1] >= U * 128``. Otherwise
    it starts at row 0 and reads rows past ``offs[-1]``, which the kernel masks. A table row
    holds ``per`` groups. A slot past the live groups counts no rows, so it adds zero, and
    it stores to the scratch slot.

    Returns ``(groups, empty, bounds)``: ``empty`` lists the experts with no rows, and
    ``bounds`` holds ``n_groups``, ``flag``, ``lo`` and ``n_empty``.
    """
    sc = _Schedule(offs)
    E = sc.E
    rows = U * M_TILE

    def groups_of(counts):
        return sc.ceil_shift(counts, LOG_U + LOG_M_TILE)

    def empty_of(counts):
        out = _sb(counts.shape, nl.int32)
        nisa.tensor_scalar(out, counts, nl.equal, 0.0)
        return out

    slots = -(-T // rows) + E
    n_rows = -(-slots // per)
    groups = nl.ndarray((n_rows, per * 5), nl.int32, nl.private_hbm)
    n_groups, chunk = sc.slots(groups_of, slots)
    total = sc.last_total
    end_m = _sb((P, 1))
    nisa.tensor_scalar(end_m, sc.end, nl.add, float(-rows))
    for k in _chunks(n_rows * per):
        s, e, j, start, count, items = chunk(k)
        row = _sb((P, 5), nl.int32)
        base = _sb((P, 1))
        nisa.tensor_scalar(base, j, nl.multiply, float(rows), op1=nl.add, operand1=start)
        window = _sb((P, 1))
        nisa.tensor_scalar(window, base, nl.minimum, end_m, op1=nl.maximum, operand1=0.0)
        lo = _sb((P, 1))
        nisa.tensor_tensor(lo, base, window, nl.subtract)
        rem = _sb((P, 1))
        nisa.tensor_scalar(rem, j, nl.multiply, float(-rows), op1=nl.add, operand1=count)
        nisa.tensor_scalar(rem, rem, nl.maximum, 0.0, op1=nl.minimum, operand1=float(rows))
        hi = _sb((P, 1))
        nisa.tensor_tensor(hi, lo, rem, nl.add)
        # The last group of an expert stores to the expert, the others to slot E.
        last = _sb((P, 1))
        nisa.tensor_scalar(last, items, nl.add, -1.0)
        nisa.tensor_tensor(last, j, last, nl.equal)
        store = _sb((P, 1))
        nisa.scalar_tensor_tensor(store, e, nl.add, float(-E), nl.multiply, last)
        keep = _sb((P, 1))
        nisa.tensor_scalar(keep, j, nl.greater, 0.0)
        # A slot past the live groups: (E, window, 1, 0, 0).
        live = _sb((P, 1))
        nisa.tensor_tensor(live, s, total, nl.less)
        nisa.tensor_tensor(store, store, live, nl.multiply)
        nisa.tensor_scalar(_col(row, 5, 0), store, nl.add, float(E))
        nisa.tensor_copy(_col(row, 5, 1), window)
        nisa.scalar_tensor_tensor(keep, keep, nl.subtract, 1.0, nl.multiply, live)
        nisa.tensor_scalar(_col(row, 5, 2), keep, nl.add, 1.0)
        nisa.tensor_tensor(_col(row, 5, 3), lo, live, nl.multiply)
        nisa.tensor_tensor(_col(row, 5, 4), hi, live, nl.multiply)
        sc.store(groups, row, k, 5)
    rows_n = _rows_of(total, per, n_rows)
    bounds = {"n_groups": n_groups if rows_n is None else rows_n}
    bounds["flag"], bounds["lo"] = _unroll(bounds["n_groups"], k_group)

    empty = nl.ndarray((E, 1), nl.int32, nl.private_hbm)
    bounds["n_empty"], chunk = sc.slots(empty_of, E)
    for k in _chunks(E):
        e = chunk(k)[1]
        row = _sb((P, 1), nl.int32)
        nisa.tensor_copy(row, e)
        sc.store(empty, row, k, 1)
    return groups, empty, bounds


@nki.jit()
def grouped_mm_flat_2d_3d(
    a,
    b,
    offs,
    use_block,
    ut,
    p_block,
    p_tile,
    split,
    w_t,
    k_block,
    k_tile,
    col_chunk,
    a_t=False,
    x2=False,
    u2_block=False,
    u2_tile=False,
    hw_rows=False,
):
    """Multiply token rows by expert matrices over a flat schedule.

    With ``x2``, the block and tile loops run two table rows per iteration with two buffer
    sets. Set A holds row ``i``, loaded during the iteration before. An iteration loads row
    ``i + 1`` into set B, computes set A, refills set A with row ``i + 2`` for the next iteration,
    and computes set B; a loop of 0 or 1 iterations runs a last odd row. A table row holds
    half of the items of an iteration (half the tiles of a one-item row), so an iteration
    holds the SBUF of ``p_block`` or ``p_tile`` items. With ``u2_block`` or ``u2_tile`` and not
    ``x2``, the loop runs two full table rows per iteration with no state carried across
    iterations, and a loop of 0 or 1 iterations runs a last odd row. All loads of a row are issued
    before its matmuls. The first ``k_block`` and ``k_tile`` rows' worth of items run
    unrolled, without loop boundaries, if the table has that many rows.

    Args:
        a (nl.ndarray): Token rows with shape ``(R, D)``.
        b (nl.ndarray): Expert matrices with shape ``(E, D, F)``, or ``(E, F, D)`` if ``w_t``.
        offs (nl.ndarray): int32 cumulative expert end offsets with shape ``(E,)``. The kernel
            builds three tables from them (``schedule_2d3d``). Block rows hold ``S * p_block``
            items ``(base_0, base_1, expert)``, two runs of ``H * 128`` rows. Tile rows hold
            ``S * p_tile`` items ``(row_0, ..., row_{ut-1}, expert)``, ``ut`` tiles of 128
            rows. Small rows ``(base, count, expert)`` hold experts with fewer than 128 rows.
        use_block (bool): Run the block table. A kernel argument keeps it in the NKI cache key.
        ut (int): Tiles per tile item.
        p_block (int): Block items per core in one table row.
        p_tile (int): Tile items per core in one table row.
        split (bool): Each core runs its own items over all ``F`` columns
            (``S`` = the program count). Otherwise each core computes ``F / S`` columns
            of every item (``S = 1``).
        w_t (bool): ``b`` holds each expert as ``(F, D)``. The kernel transposes it by DMA.
        k_block (int): Block-table rows to unroll.
        k_tile (int): Tile-table rows to unroll.
        col_chunk (int): If nonzero, an item loads its expert's weights in chunks of
            ``col_chunk`` columns, one chunk at a time. Each element sums in the same order.
        a_t (bool): Tile items load their token tiles by DMA transpose, already in the layout
            of the matmul, instead of transposing them on the PE.
        x2 (bool): The block and tile loops run two table rows per iteration (see above);
            otherwise one row of ``p_block`` or ``p_tile`` items per iteration.
        u2_block (bool): Without ``x2``, the block loop runs two full rows per iteration.
        u2_tile (bool): Without ``x2``, the tile loop runs two full rows per iteration.
        hw_rows (bool): Read the schedule table rows with the hardware DGE.

    Returns:
        nl.ndarray: Result with shape ``(R, F)``. Rows past ``offs[-1]`` are not written.
    """
    R, D = a.shape
    if w_t:
        E, F, _d = b.shape
    else:
        E, _d, F = b.shape
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    assert F % num_progs == 0, f"{F=} must be divisible by {num_progs=}"
    NDC = (D + DC - 1) // DC
    NFULL = D // DC
    S = num_progs if split else 1
    PF = F if split else F // num_progs
    COL0 = 0 if split else prog_id * PF
    FT = min(PF, 512)
    NFT = (PF + FT - 1) // FT
    RB = 2
    BW = RB + 1
    UT = ut
    TW = UT + 1
    out = nl.ndarray((R, F), b.dtype, nl.shared_hbm)

    # Two buffer sets of half the items (or half the tiles of a one-item row) per iteration.
    x2_block = x2 and p_block >= 2
    x2_tile = x2 and (p_tile >= 2 or ut >= 2) and not col_chunk
    pb = p_block // 2 if x2_block else p_block
    ptl = p_tile // 2 if x2_tile and p_tile >= 2 else p_tile
    if x2_tile and p_tile == 1:
        UT = ut // 2
        TW = UT + 1
    kb = 2 * k_block if x2_block else k_block
    kt = 2 * k_tile if x2_tile else k_tile
    pad = 2 if x2_block or x2_tile else 0
    blocks, tiles, small, bounds = schedule_2d3d(
        offs, R, use_block, UT, S * pb, S * ptl, kb, kt, pad
    )
    n_tiles, n_small = bounds["n_tiles"], bounds["n_small"]
    row_mode = {"dge_mode": nisa.dge_mode.hwdge} if hw_rows else {}

    def load_w(expert, pf, col0, hw, w=None):
        if w is None:
            w = nl.ndarray((DC, NDC * pf), b.dtype, nl.sbuf)
        if w_t:
            # Column o of chunk c is row o of the expert: 16 rows per transposed group.
            for c0, nc, kc in ((0, NFULL, DC), (NFULL, 1, D - NFULL * DC)):
                if nc and kc:
                    nisa.dma_transpose(
                        w.ap([[NDC * pf, kc], [pf, nc], [16, pf // 16], [1, 16]], c0 * pf),
                        b.ap(
                            [[D, 16], [DC, nc], [16 * D, pf // 16], [1, kc]],
                            col0 * D + c0 * DC,
                            scalar_offset=expert,
                            indirect_dim=0,
                        ),
                        axes=(3, 1, 2, 0),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
            return w
        mode = {"dge_mode": nisa.dge_mode.hwdge} if hw else {}
        if NFULL:
            nisa.dma_copy(
                w.ap([[NDC * pf, DC], [pf, NFULL], [1, pf]]),
                b.ap(
                    [[F, DC], [DC * F, NFULL], [1, pf]], col0, scalar_offset=expert, indirect_dim=0
                ),
                **mode,
            )
        if NFULL < NDC:
            nisa.dma_copy(
                w.ap([[NDC * pf, D - NFULL * DC], [1, pf]], NFULL * pf),
                b.ap(
                    [[F, D - NFULL * DC], [1, pf]],
                    NFULL * DC * F + col0,
                    scalar_offset=expert,
                    indirect_dim=0,
                ),
                **mode,
            )
        return w

    def load_tile_t(aT, base):
        """Load 128 token rows from ``base`` into ``aT`` in the matmul layout, by DMA transpose:
        column ``q`` of chunk ``c`` holds row ``q``'s elements ``c * DC ..``."""
        for c0, nc, kc in ((0, NFULL, DC), (NFULL, 1, D - NFULL * DC)):
            if nc and kc:
                nisa.dma_transpose(
                    aT.ap(
                        [[NDC * M_TILE, kc], [M_TILE, nc], [16, M_TILE // 16], [1, 16]], c0 * M_TILE
                    ),
                    a.ap(
                        [[D, 16], [DC, nc], [16 * D, M_TILE // 16], [1, kc]],
                        c0 * DC,
                        scalar_offset=base,
                        indirect_dim=0,
                    ),
                    axes=(3, 1, 2, 0),
                    dge_mode=nisa.dge_mode.hwdge,
                )

    def mm_tile(src, w, dst, aT=None):
        """``dst[j](128, fw) = src(128, D) @ w`` for each output-column tile ``j``. With ``aT``,
        the token tile is already in the matmul layout and ``src`` is not read."""
        transpose = aT is None
        if transpose:
            aT = nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf)
            ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
        psum = [nl.ndarray((M_TILE, FT), nl.float32, nl.psum) for _ in range(NFT)]
        for c in range(NDC if transpose else 0):
            kc = min(DC, D - c * DC)
            nisa.nc_transpose(ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]), src(c * DC, kc))
            nisa.tensor_copy(
                aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
            )
        for j in range(NFT):
            fw = min(FT, PF - j * FT)
            psum_ap = psum[j].ap([[FT, M_TILE], [1, fw]])
            for c in range(NDC):
                kc = min(DC, D - c * DC)
                nisa.nc_matmul(
                    psum_ap,
                    aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                    w.ap([[NDC * PF, kc], [1, fw]], c * PF + j * FT),
                    accumulate=(c > 0),
                )
            nisa.tensor_copy(dst(j, fw), psum_ap)

    def meta_row(table, row, i, r, plus=0, meta=None):
        """Load this core's part of table row ``i + plus``, or of the static row ``r``."""
        if meta is None:
            meta = nl.ndarray((1, row), nl.int32, nl.sbuf)
        off = (prog_id * row if split else 0) + plus * S * row
        if r is None:
            src = table.ap([[S * row, 1], [1, row]], off, scalar_offset=i, indirect_dim=0)
        else:
            src = table.ap([[S * row, 1], [1, row]], r * S * row + off)
        nisa.dma_copy(dst=meta, src=src, **row_mode)
        return meta

    def block_bufs(pp):
        return [
            (
                nl.ndarray((DC, NDC * PF), b.dtype, nl.sbuf),
                nl.ndarray((M_TILE, RB * H * D), a.dtype, nl.sbuf),
            )
            for _ in range(pp)
        ]

    def block_load(meta, pp, bufs=None):
        """Issue the weight and token loads of the ``pp`` block items in ``meta``."""
        row = pp * BW
        items = []
        for p in range(pp):
            base = [nisa.register_alloc() for _ in range(RB)]
            expert = nisa.register_alloc()
            for h in range(RB):
                nisa.register_load(base[h], meta.ap([[row, 1], [1, 1]], p * BW + h))
            nisa.register_load(expert, meta.ap([[row, 1], [1, 1]], p * BW + RB))
            w_buf, a_all = bufs[p] if bufs else (None, None)
            w = load_w(expert, PF, COL0, True, w_buf)
            if a_all is None:
                a_all = nl.ndarray((M_TILE, RB * H * D), a.dtype, nl.sbuf)
            # Row k * 128 + q of run h goes to partition q, slot h * H + k.
            for h in range(RB):
                nisa.dma_copy(
                    a_all.ap([[RB * H * D, M_TILE], [D, H], [1, D]], h * H * D),
                    a.ap(
                        [[D, M_TILE], [M_TILE * D, H], [1, D]],
                        0,
                        scalar_offset=base[h],
                        indirect_dim=0,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            items.append((base, w, a_all))
        return items

    def block_rebase(meta, pp, bufs):
        """Run registers from ``meta`` for block items loaded in the iteration before."""
        row = pp * BW
        items = []
        for p, (w, a_all) in enumerate(bufs):
            base = [nisa.register_alloc() for _ in range(RB)]
            for h in range(RB):
                nisa.register_load(base[h], meta.ap([[row, 1], [1, 1]], p * BW + h))
            items.append((base, w, a_all))
        return items

    def block_compute(items):
        for base, w, a_all in items:
            narrow = [nl.ndarray((M_TILE, RB * H * FT), b.dtype, nl.sbuf) for _ in range(NFT)]
            for k in range(RB * H):
                mm_tile(
                    lambda c0, kc: a_all.ap([[RB * H * D, M_TILE], [1, kc]], k * D + c0),
                    w,
                    lambda j, fw: narrow[j].ap([[RB * H * FT, M_TILE], [1, fw]], k * FT),
                )
            for h in range(RB):
                for j in range(NFT):
                    fw = min(FT, PF - j * FT)
                    nisa.dma_copy(
                        out.ap(
                            [[F, M_TILE], [M_TILE * F, H], [1, fw]],
                            j * FT + COL0,
                            scalar_offset=base[h],
                            indirect_dim=0,
                        ),
                        narrow[j].ap([[RB * H * FT, M_TILE], [FT, H], [1, fw]], h * H * FT),
                        dge_mode=nisa.dge_mode.hwdge,
                    )

    tile_shape = (DC, NDC * M_TILE) if a_t else (M_TILE, D)

    def tile_bufs(pp):
        return [
            (
                nl.ndarray((DC, NDC * PF), b.dtype, nl.sbuf),
                [nl.ndarray(tile_shape, a.dtype, nl.sbuf) for _ in range(UT)],
            )
            for _ in range(pp)
        ]

    def tile_load(meta, pp, bufs=None):
        """Issue the weight and token loads of the ``pp`` tile items in ``meta``."""
        row = pp * TW
        items = []
        for p in range(pp):
            expert = nisa.register_alloc()
            nisa.register_load(expert, meta.ap([[row, 1], [1, 1]], p * TW + UT))
            w_buf, a_tile = bufs[p] if bufs else (None, None)
            w = load_w(expert, PF, COL0, True, w_buf)
            if a_tile is None:
                a_tile = [nl.ndarray(tile_shape, a.dtype, nl.sbuf) for _ in range(UT)]
            base = [nisa.register_alloc() for _ in range(UT)]
            for k in range(UT):
                nisa.register_load(base[k], meta.ap([[row, 1], [1, 1]], p * TW + k))
                if a_t:
                    load_tile_t(a_tile[k], base[k])
                    continue
                nisa.dma_copy(
                    a_tile[k],
                    a.ap([[D, M_TILE], [1, D]], 0, scalar_offset=base[k], indirect_dim=0),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            items.append((base, w, a_tile))
        return items

    def tile_rebase(meta, pp, bufs):
        """Row registers from ``meta`` for tile items loaded in the iteration before."""
        row = pp * TW
        items = []
        for p, (w, a_tile) in enumerate(bufs):
            base = [nisa.register_alloc() for _ in range(UT)]
            for k in range(UT):
                nisa.register_load(base[k], meta.ap([[row, 1], [1, 1]], p * TW + k))
            items.append((base, w, a_tile))
        return items

    def tile_compute(items):
        for base, w, a_tile in items:
            for k in range(UT):
                narrow = [nl.ndarray((M_TILE, FT), b.dtype, nl.sbuf) for _ in range(NFT)]
                mm_tile(
                    lambda c0, kc: a_tile[k].ap([[D, M_TILE], [1, kc]], c0),
                    w,
                    lambda j, fw: narrow[j].ap([[FT, M_TILE], [1, fw]]),
                    a_tile[k] if a_t else None,
                )
                for j in range(NFT):
                    fw = min(FT, PF - j * FT)
                    nisa.dma_copy(
                        out.ap(
                            [[F, M_TILE], [1, fw]],
                            j * FT + COL0,
                            scalar_offset=base[k],
                            indirect_dim=0,
                        ),
                        narrow[j].ap([[FT, M_TILE], [1, fw]]),
                        dge_mode=nisa.dge_mode.hwdge,
                    )

    def run_rows(table, width, pp, load, rebase, compute, bufs, k, flag, lo, hi, x2, u2):
        """Rows ``[0, k)`` unrolled if ``flag``, then rows ``[lo, hi)`` in a loop: two rows per
        iteration with two buffer sets if ``x2``, two rows per iteration with one buffer set
        each if ``u2``, else one row per iteration."""
        row = pp * width
        if k:

            def unrolled(_):
                for r in range(k):
                    compute(load(meta_row(table, row, None, r), pp))

            nl.fori_loop(0, flag, unrolled)
        lo = lo if k else 0
        if not x2 and u2:

            def body2(i):
                compute(load(meta_row(table, row, i, None), pp))
                compute(load(meta_row(table, row, i, None, 1), pp))

            nl.fori_loop(lo, hi - 1, body2, step=2)
            nl.fori_loop(
                0, (hi - lo) % 2, lambda _: compute(load(meta_row(table, row, hi - 1, None), pp))
            )
            return
        if not x2:
            nl.fori_loop(lo, hi, lambda i: compute(load(meta_row(table, row, i, None), pp)))
            return
        meta_a = nl.ndarray((1, row), nl.int32, nl.sbuf)
        meta_b = nl.ndarray((1, row), nl.int32, nl.sbuf)
        set_a, set_b = bufs(pp), bufs(pp)
        if isinstance(lo, int):
            meta_row(table, row, None, lo, 0, meta_a)
        else:
            meta_row(table, row, lo, None, 0, meta_a)
        load(meta_a, pp, set_a)

        def body(i):
            items_b = load(meta_row(table, row, i, None, 1, meta_b), pp, set_b)
            compute(rebase(meta_a, pp, set_a))
            load(meta_row(table, row, i, None, 2, meta_a), pp, set_a)
            compute(items_b)

        nl.fori_loop(lo, hi - 1, body, step=2)
        nl.fori_loop(0, (hi - lo) % 2, lambda _: compute(rebase(meta_a, pp, set_a)))

    def small_body(i):
        PS = F // num_progs
        FS = min(PS, 512)
        meta = nl.ndarray((1, 3), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=meta, src=small.ap([[3, 1], [1, 3]], 0, scalar_offset=i, indirect_dim=0), **row_mode
        )
        base = nisa.register_alloc()
        count = nisa.register_alloc()
        expert = nisa.register_alloc()
        nisa.register_load(base, meta.ap([[3, 1], [1, 1]], 0))
        nisa.register_load(count, meta.ap([[3, 1], [1, 1]], 1))
        nisa.register_load(expert, meta.ap([[3, 1], [1, 1]], 2))
        w = load_w(expert, PS, prog_id * PS, False)
        a_tile = nl.ndarray((M_TILE, D), a.dtype, nl.sbuf)
        aT = nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf)
        narrow = nl.ndarray((M_TILE, FS), b.dtype, nl.sbuf)
        ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
        psum = nl.ndarray((M_TILE, FS), nl.float32, nl.psum)
        nisa.dma_copy(
            a_tile.ap([[D, count], [1, D]]),
            a.ap([[D, count], [1, D]], 0, scalar_offset=base, indirect_dim=0),
        )
        for c in range(NDC):
            kc = min(DC, D - c * DC)
            nisa.nc_transpose(
                ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
                a_tile.ap([[D, M_TILE], [1, kc]], c * DC),
            )
            nisa.tensor_copy(
                aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
            )
        for j in range((PS + FS - 1) // FS):
            fw = min(FS, PS - j * FS)
            psum_ap = psum.ap([[FS, M_TILE], [1, fw]])
            for c in range(NDC):
                kc = min(DC, D - c * DC)
                nisa.nc_matmul(
                    psum_ap,
                    aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                    w.ap([[NDC * PS, kc], [1, fw]], c * PS + j * FS),
                    accumulate=(c > 0),
                )
            nisa.tensor_copy(narrow.ap([[FS, M_TILE], [1, fw]]), psum_ap)
            nisa.dma_copy(
                out.ap(
                    [[F, count], [1, fw]],
                    j * FS + prog_id * PS,
                    scalar_offset=base,
                    indirect_dim=0,
                ),
                narrow.ap([[FS, count], [1, fw]]),
            )

    def chunked_body(i, is_small):
        """Run one tile item, or one small expert, with its weights in column chunks.

        Each token tile is transposed once. Then each chunk of ``col_chunk`` columns of the
        expert's weights is loaded and multiplied with every tile of the item.
        """
        width = 3 if is_small else TW
        meta = nl.ndarray((1, width), nl.int32, nl.sbuf)
        table = small if is_small else tiles
        nisa.dma_copy(
            dst=meta,
            src=table.ap([[width, 1], [1, width]], 0, scalar_offset=i, indirect_dim=0),
            **row_mode,
        )
        expert = nisa.register_alloc()
        nisa.register_load(expert, meta.ap([[width, 1], [1, 1]], width - 1))
        count = None
        if is_small:
            count = nisa.register_alloc()
            nisa.register_load(count, meta.ap([[width, 1], [1, 1]], 1))
        n_t = 1 if is_small else UT
        base, aT = [], []
        for k in range(n_t):
            base.append(nisa.register_alloc())
            nisa.register_load(base[k], meta.ap([[width, 1], [1, 1]], k if not is_small else 0))
            a_tile = nl.ndarray((M_TILE, D), a.dtype, nl.sbuf)
            if is_small:
                nisa.dma_copy(
                    a_tile.ap([[D, count], [1, D]]),
                    a.ap([[D, count], [1, D]], 0, scalar_offset=base[k], indirect_dim=0),
                )
            else:
                nisa.dma_copy(
                    a_tile,
                    a.ap([[D, M_TILE], [1, D]], 0, scalar_offset=base[k], indirect_dim=0),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            t_k = nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf)
            ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
            for c in range(NDC):
                kc = min(DC, D - c * DC)
                nisa.nc_transpose(
                    ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
                    a_tile.ap([[D, M_TILE], [1, kc]], c * DC),
                )
                nisa.tensor_copy(
                    t_k.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                    ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
                )
            aT.append(t_k)
        CW = col_chunk
        CT = min(CW, 512)
        for q in range(PF // CW):
            col = COL0 + q * CW
            w = load_w(expert, CW, col, not is_small)
            for k in range(n_t):
                for j in range((CW + CT - 1) // CT):
                    fw = min(CT, CW - j * CT)
                    psum = nl.ndarray((M_TILE, CT), nl.float32, nl.psum)
                    psum_ap = psum.ap([[CT, M_TILE], [1, fw]])
                    for c in range(NDC):
                        kc = min(DC, D - c * DC)
                        nisa.nc_matmul(
                            psum_ap,
                            aT[k].ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                            w.ap([[NDC * CW, kc], [1, fw]], c * CW + j * CT),
                            accumulate=(c > 0),
                        )
                    narrow = nl.ndarray((M_TILE, CT), b.dtype, nl.sbuf)
                    nisa.tensor_copy(narrow.ap([[CT, M_TILE], [1, fw]]), psum_ap)
                    rows = count if is_small else M_TILE
                    nisa.dma_copy(
                        out.ap(
                            [[F, rows], [1, fw]],
                            col + j * CT,
                            scalar_offset=base[k],
                            indirect_dim=0,
                        ),
                        narrow.ap([[CT, rows], [1, fw]]),
                        **({} if is_small else {"dge_mode": nisa.dge_mode.hwdge}),
                    )

    if col_chunk:
        assert not (use_block or split) and p_tile == 1, "column chunks run one tile item per row"
        assert PF % col_chunk == 0, f"{PF=} must be divisible by {col_chunk=}"
        nl.fori_loop(0, n_tiles, lambda i: chunked_body(i, False))
        nl.fori_loop(0, n_small, lambda i: chunked_body(i, True))
        return out

    if use_block:
        run_rows(
            blocks,
            BW,
            pb,
            block_load,
            block_rebase,
            block_compute,
            block_bufs,
            kb,
            bounds["flag_block"],
            bounds["lo_block"],
            bounds["n_blocks"],
            x2_block,
            u2_block,
        )
    run_rows(
        tiles,
        TW,
        ptl,
        tile_load,
        tile_rebase,
        tile_compute,
        tile_bufs,
        kt,
        bounds["flag_tile"],
        bounds["lo_tile"],
        n_tiles,
        x2_tile,
        u2_tile,
    )
    nl.fori_loop(0, n_small, small_body)
    return out


@nki.jit()
def grouped_mm_flat_2d_2d(a, b, offs, p_group, k_group, row_chunk, col_chunk, store_rows):
    """Accumulate per-expert weight gradients over a flat schedule of row groups.

    Args:
        a (nl.ndarray): Token rows with shape ``(T, D1)``.
        b (nl.ndarray): Token rows with shape ``(T, D2)``.
        offs (nl.ndarray): int32 cumulative expert end offsets with shape ``(E,)``. The kernel
            builds from them (``schedule_2d2d``) rows of ``p_group`` groups
            ``(store, base, keep, lo, hi)``, and the list of experts with no rows. A group
            covers rows ``[base, base + U * 128)``, and rows ``[base + lo, base + hi)`` count.
            ``keep = 0`` starts a new sum. ``store`` is the expert on its last group and the
            scratch slot ``E`` on the other groups. An expert with no rows has no group, and
            the kernel stores zeros for it.
        p_group (int): Groups in one table row. All their loads are issued before their
            matmuls.
        k_group (int): Table rows to unroll, if the table has that many rows.
        row_chunk (int): If nonzero, compute ``row_chunk`` output rows of this core in each
            pass over the table. Each element sums in the same order.
        col_chunk (int): If nonzero, compute ``col_chunk`` output columns in each pass.
        store_rows (int): If nonzero, accumulate ``store_rows`` whole output row tiles at a time,
            and store them with one DMA, plus one for a partial last row tile. Zero stores each
            row tile in 512-column parts.

    Returns:
        nl.ndarray: Per-expert result with shape ``(E + 1, D1, D2)``. Slot ``E`` is scratch.
    """
    T, D1 = a.shape
    _t, D2 = b.shape
    (E,) = offs.shape
    GW = 5
    RW = p_group * GW
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    if (D1 % (num_progs * D1T) == 0) and (D1 // num_progs) >= D1T:
        PD1, D1_0, PCOLS, PCOL0 = D1 // num_progs, prog_id * (D1 // num_progs), D2, 0
    else:
        assert D2 % num_progs == 0, f"{D2=} must be divisible by {num_progs=}"
        PD1, D1_0, PCOLS, PCOL0 = D1, 0, D2 // num_progs, prog_id * (D2 // num_progs)
    assert PD1 % 2 == 0 and PCOLS % 2 == 0, f"{PD1=} and {PCOLS=} must be even"
    assert a.dtype == b.dtype and a.dtype in (nl.bfloat16, nl.float16), f"{a.dtype=} is not 2 bytes"
    out = nl.ndarray((E + 1, D1, D2), b.dtype, nl.shared_hbm)
    groups, empty, bounds = schedule_2d2d(offs, T, p_group, k_group)
    Z_PD1, Z_D1_0, Z_PCOLS, Z_PCOL0, Z_F2T = PD1, D1_0, PCOLS, PCOL0, min(PCOLS, 512)
    RC, CC = row_chunk or PD1, col_chunk or PCOLS
    passes = [
        (min(RC, PD1 - r0), D1_0 + r0, min(CC, PCOLS - c0), PCOL0 + c0)
        for r0 in range(0, PD1, RC)
        for c0 in range(0, PCOLS, CC)
    ]
    for PD1, D1_0, PCOLS, PCOL0 in passes:
        NDT = (PD1 + D1T - 1) // D1T
        F2T = min(PCOLS, 512)
        NF2 = (PCOLS + F2T - 1) // F2T
        if store_rows:
            assert store_rows * NF2 <= PSUM_ACC, f"{store_rows=} row tiles of {NF2=} exceed PSUM"
            rounds = [
                [(i, j) for i in range(r0, min(NDT, r0 + store_rows)) for j in range(NF2)]
                for r0 in range(0, NDT, store_rows)
            ]
        else:
            pairs = [(i, j) for i in range(NDT) for j in range(NF2)]
            rounds = [pairs[r : r + PSUM_ACC] for r in range(0, len(pairs), PSUM_ACC)]

        acc = nl.ndarray((D1T, NDT * PCOLS), nl.float32, nl.sbuf)
        nisa.memset(acc, 0.0)

        def group_src(pattern, off, q):
            """Table row ``q``, or the static row ``q[0]``."""
            if isinstance(q, tuple):
                return groups.ap(pattern, q[0] * RW + off)
            return groups.ap(pattern, off, scalar_offset=q, indirect_dim=0)

        def load(q, p):
            meta = nl.ndarray((1, GW), nl.int32, nl.sbuf)
            nisa.dma_copy(dst=meta, src=group_src([[RW, 1], [1, GW]], p * GW, q))
            store = nisa.register_alloc()
            base = nisa.register_alloc()
            nisa.register_load(store, meta.ap([[GW, 1], [1, 1]], 0))
            nisa.register_load(base, meta.ap([[GW, 1], [1, 1]], 1))
            # One broadcast DMA puts (keep, lo, hi) on every partition.
            bounds = nl.ndarray((TOK, 3), nl.int32, nl.sbuf)
            nisa.dma_copy(bounds, group_src([[0, TOK], [1, 3]], p * GW + 2, q))
            a_all = nl.ndarray((TOK, U * PD1), a.dtype, nl.sbuf)
            nisa.dma_copy(
                a_all.ap([[U * PD1, TOK], [PD1, U], [1, PD1]]),
                a.ap(
                    [[D1, TOK], [TOK * D1, U], [1, PD1]], D1_0, scalar_offset=base, indirect_dim=0
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
            b_all = nl.ndarray((TOK, U * PCOLS), b.dtype, nl.sbuf)
            nisa.dma_copy(
                b_all.ap([[U * PCOLS, TOK], [PCOLS, U], [1, PCOLS]]),
                b.ap(
                    [[D2, TOK], [TOK * D2, U], [1, PCOLS]],
                    PCOL0,
                    scalar_offset=base,
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
            # pos[p, k] = p + 128 k is the row of the group that partition p holds in slot k.
            pos = nl.ndarray((TOK, U), nl.int32, nl.sbuf)
            nisa.iota(pos, [[TOK, U]], 0, channel_multiplier=1)
            ge = nl.ndarray((TOK, U), nl.int32, nl.sbuf)
            lt = nl.ndarray((TOK, U), nl.int32, nl.sbuf)
            nisa.tensor_tensor(ge, pos, bounds.ap([[3, TOK], [0, U]], 1), nl.greater_equal)
            nisa.tensor_tensor(lt, pos, bounds.ap([[3, TOK], [0, U]], 2), nl.less)
            mask = nl.ndarray((TOK, U), nl.uint8, nl.sbuf)
            nisa.tensor_tensor(mask, ge, lt, nl.multiply)
            # Zero the rows outside [lo, hi) of both operands by select, two bf16 values per
            # 32-bit word. The PE gives NaN for 0 x NaN.
            for buf, cols in ((a_all, PD1 // 2), (b_all, PCOLS // 2)):
                nisa.tensor_copy_predicated(
                    buf.ap([[U * cols, TOK], [cols, U], [1, cols]], 0, dtype=nl.float32),
                    0.0,
                    mask.ap([[U, TOK], [1, U], [0, cols]]),
                    reverse_pred=True,
                )
            return store, bounds, a_all, b_all

        def store_round(store, rnd, psg):
            """Add a round of whole row tiles into ``acc``, cast each row tile once, and store the
            full row tiles with one DMA and a partial last row tile with another."""
            rows = list(dict.fromkeys(i for i, _ in rnd))
            r0, width = rows[0], len(rows) * PCOLS
            narrow = nl.ndarray((D1T, width), b.dtype, nl.sbuf)
            for s, (i, j) in enumerate(rnd):
                dw = min(D1T, PD1 - i * D1T)
                fw = min(F2T, PCOLS - j * F2T)
                acc_i = acc.ap([[NDT * PCOLS, dw], [1, fw]], i * PCOLS + j * F2T)
                nisa.tensor_tensor(acc_i, acc_i, psg[s].ap([[F2T, dw], [1, fw]]), nl.add)
                if j == NF2 - 1:
                    nisa.tensor_copy(
                        narrow.ap([[width, dw], [1, PCOLS]], (i - r0) * PCOLS),
                        acc.ap([[NDT * PCOLS, dw], [1, PCOLS]], i * PCOLS),
                        engine=nisa.engine.scalar,
                    )
            full = [i for i in rows if PD1 - i * D1T >= D1T]
            if full:
                nisa.dma_copy(
                    out.ap(
                        [[D2, D1T], [D1T * D2, len(full)], [1, PCOLS]],
                        (D1_0 + full[0] * D1T) * D2 + PCOL0,
                        scalar_offset=store,
                        indirect_dim=0,
                    ),
                    narrow.ap(
                        [[width, D1T], [PCOLS, len(full)], [1, PCOLS]], (full[0] - r0) * PCOLS
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            for i in rows[len(full) :]:
                dw = PD1 - i * D1T
                nisa.dma_copy(
                    out.ap(
                        [[D2, dw], [1, PCOLS]],
                        (D1_0 + i * D1T) * D2 + PCOL0,
                        scalar_offset=store,
                        indirect_dim=0,
                    ),
                    narrow.ap([[width, dw], [1, PCOLS]], (i - r0) * PCOLS),
                    dge_mode=nisa.dge_mode.hwdge,
                )

        def compute(store, bounds, a_all, b_all):
            # Reset by bitwise AND with 0 or ~0: a multiply keeps NaN.
            keep = nl.ndarray((D1T, 1), nl.int32, nl.sbuf)
            nisa.tensor_scalar(keep, bounds.ap([[3, TOK], [1, 1]], 0), nl.multiply, -1)
            acc_bits = acc.ap([[NDT * PCOLS, D1T], [1, NDT * PCOLS]], 0, dtype=nl.int32)
            nisa.tensor_scalar(acc_bits, acc_bits, nl.bitwise_and, keep)
            for rnd in rounds:
                psg = [nl.ndarray((D1T, F2T), nl.float32, nl.psum) for _ in rnd]
                for k in range(U):
                    for s, (i, j) in enumerate(rnd):
                        dw = min(D1T, PD1 - i * D1T)
                        fw = min(F2T, PCOLS - j * F2T)
                        nisa.nc_matmul(
                            psg[s].ap([[F2T, dw], [1, fw]]),
                            a_all.ap([[U * PD1, TOK], [1, dw]], k * PD1 + i * D1T),
                            b_all.ap([[U * PCOLS, TOK], [1, fw]], k * PCOLS + j * F2T),
                            accumulate=(k > 0),
                        )
                if store_rows:
                    store_round(store, rnd, psg)
                    continue
                for s, (i, j) in enumerate(rnd):
                    dw = min(D1T, PD1 - i * D1T)
                    fw = min(F2T, PCOLS - j * F2T)
                    acc_i = acc.ap([[NDT * PCOLS, dw], [1, fw]], i * PCOLS + j * F2T)
                    nisa.tensor_tensor(acc_i, acc_i, psg[s].ap([[F2T, dw], [1, fw]]), nl.add)
                    narrow = nl.ndarray((D1T, F2T), b.dtype, nl.sbuf)
                    narrow_ap = narrow.ap([[F2T, dw], [1, fw]])
                    nisa.tensor_copy(narrow_ap, acc_i)
                    nisa.dma_copy(
                        out.ap(
                            [[D2, dw], [1, fw]],
                            (D1_0 + i * D1T) * D2 + PCOL0 + j * F2T,
                            scalar_offset=store,
                            indirect_dim=0,
                        ),
                        narrow_ap,
                        dge_mode=nisa.dge_mode.hwdge,
                    )

        def body(q):
            loaded = [load(q, p) for p in range(p_group)]
            for item in loaded:
                compute(*item)

        if k_group:

            def unrolled(_):
                for r in range(k_group):
                    body((r,))

            nl.fori_loop(0, bounds["flag"], unrolled)
        nl.fori_loop(bounds["lo"] if k_group else 0, bounds["n_groups"], body)

    def zero_body(i):
        # The zero tile is set inside the loop body, so the stores below depend on it.
        zero = nl.ndarray((D1T, Z_F2T), b.dtype, nl.sbuf)
        nisa.memset(zero, 0.0)
        meta = nl.ndarray((1, 1), nl.int32, nl.sbuf)
        nisa.dma_copy(dst=meta, src=empty.ap([[1, 1], [1, 1]], 0, scalar_offset=i, indirect_dim=0))
        expert = nisa.register_alloc()
        nisa.register_load(expert, meta.ap([[1, 1], [1, 1]]))
        for i_t in range((Z_PD1 + D1T - 1) // D1T):
            for j in range((Z_PCOLS + Z_F2T - 1) // Z_F2T):
                dw = min(D1T, Z_PD1 - i_t * D1T)
                fw = min(Z_F2T, Z_PCOLS - j * Z_F2T)
                nisa.dma_copy(
                    out.ap(
                        [[D2, dw], [1, fw]],
                        (Z_D1_0 + i_t * D1T) * D2 + Z_PCOL0 + j * Z_F2T,
                        scalar_offset=expert,
                        indirect_dim=0,
                    ),
                    zero.ap([[Z_F2T, dw], [1, fw]]),
                    dge_mode=nisa.dge_mode.hwdge,
                )

    nl.fori_loop(0, bounds["n_empty"], zero_body)
    return out

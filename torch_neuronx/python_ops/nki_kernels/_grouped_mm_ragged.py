"""Ragged grouped_mm NKI kernels: arbitrary ``offs``, no padding, no host transfer.

  grouped_mm_ragged_2d_3d  a(R, D)  @ b(E, D, F) -> (R, F)        forward, dgrad
  grouped_mm_ragged_2d_2d  a(T, D1) or a(D1, T) @ b(T, D2) -> (E, D1, D2)  weight gradient

Each derives its per-expert schedule on device from ``offs``. The full token tiles
use compile-time-constant access-pattern counts; the ragged tail tile reads and
writes its exact per-expert remainder row count (a runtime value), so the output is
exactly (R, F) with no spare rows. Only loop bounds, offsets, and the tail count are
data-dependent, so routing changes do not recompile.
"""
# ruff: noqa: N806
# nl.fori_loop traces its body immediately, so closing over the enclosing loop
# variable is safe here.
# ruff: noqa: B023

import nki
import nki.isa as nisa
import nki.language as nl

M_TILE = 128  # token tile = stationary free dim limit
U_SAFE = 4  # token-tiles processed per safe-loop fori iteration (unroll to amortize fence)
_LOG2_U_SAFE = 2  # log2(U_SAFE)
U_WG = 4  # chunks per wgrad (2d_2d) reduction-loop iteration (unroll to amortize fence)
_LOG2_U_WG = 2  # log2(U_WG)
DC = 128  # contraction chunk = partition dim limit
TOK = 128  # K2: token chunk = contraction tile
D1T = 128  # K2: D1 tile = stationary free dim limit
PART = 128  # SBUF partitions; K2 blocks its schedule by this


@nki.jit()
def grouped_mm_ragged_2d_3d(a, b, offs):
    """Multiply token rows by expert-specific matrices using ragged offsets.

    Args:
        a (nl.ndarray): Left operand with shape ``(R, D)``.
        b (nl.ndarray): Expert matrices with shape ``(E, D, F)``.
        offs (nl.ndarray): Cumulative expert end offsets with shape ``(E,)``.

    Returns:
        nl.ndarray: Result with shape ``(R, F)``. The ragged tail tile writes its exact
        per-expert remainder row count, so there are no spare rows.

    Raises:
        AssertionError: If ``F`` is not divisible by the number of programs.

    Note:
        Offsets need no padding or alignment, and accumulation uses ``float32``.
    """
    R, D = a.shape
    E, _d1b, F = b.shape

    # F-SHARDING: each program (logical NeuronCore) owns a disjoint slice PF of the
    # output columns F and computes it over the full contraction D (no cross-core
    # reduction).
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    NDC = (D + DC - 1) // DC
    assert F % num_progs == 0, f"{F=} must be divisible by {num_progs=}"
    PF = F // num_progs  # F-sharding: each core owns a disjoint F slice
    FT = min(PF, 512)
    NFT = (PF + FT - 1) // FT
    # PSUM accumulates fp32; only the store narrows to the input dtype.
    out = nl.ndarray((R, F), b.dtype, nl.shared_hbm)

    # Per-expert schedule along the free dim: a compute instruction reading one
    # partition must start at a multiple of 32, so values cannot sit on partition g.
    starts = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.memset(starts, 0)
    if E > 1:
        nisa.dma_copy(starts.ap([[E, 1], [1, E - 1]], 1), offs.ap([[E, 1], [1, E - 1]], 0))
    ends = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.dma_copy(ends, offs.ap([[E, 1], [1, E]]))
    ntiles = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_tensor(ntiles, ends, starts, nl.subtract)
    nisa.tensor_scalar(ntiles, ntiles, nl.add, M_TILE - 1)
    nisa.tensor_scalar(ntiles, ntiles, nl.right_shift, 7)
    # nfull = floor(count/128): exact full token tiles (never over-read). The ragged
    # remainder is one tail tile that reads/writes exactly tail_counts rows.
    nfull = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_tensor(nfull, ends, starts, nl.subtract)
    nisa.tensor_scalar(nfull, nfull, nl.right_shift, 7)
    tail_counts = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(tail_counts, nfull, nl.left_shift, 7)
    nisa.tensor_tensor(tail_counts, starts, tail_counts, nl.add)
    nisa.tensor_tensor(tail_counts, ends, tail_counts, nl.subtract)
    # UNROLL: process U_SAFE full tiles per fori_loop iteration to amortize the
    # per-iteration sequencer fence and give the compiler independent slots to pipeline
    # (DMA of slot k+1 overlaps compute of slot k). Split the full-tile count:
    # bulk = nfull >> log2(U), handled U-wide; remainder = nfull & (U-1), handled 1-wide.
    # nfull_u = bulk iteration count; nfull_lo = first remainder tile index.
    nfull_u = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(nfull_u, nfull, nl.right_shift, _LOG2_U_SAFE)
    nfull_lo = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(nfull_lo, nfull_u, nl.left_shift, _LOG2_U_SAFE)

    # Loop bounds are loaded per-expert as on-chip NkiScalars (nisa.scalar_load)
    # below, so the fori_loop induction var is a NkiScalar usable in scalar arithmetic.

    for g in range(E):
        lo_s = nisa.scalar_load(nfull.ap([[E, 1], [1, 1]], g))
        hi_s = nisa.scalar_load(ntiles.ap([[E, 1], [1, 1]], g))
        lo_u_s = nisa.scalar_load(nfull_u.ap([[E, 1], [1, 1]], g))
        lo_lo_s = nisa.scalar_load(nfull_lo.ap([[E, 1], [1, 1]], g))
        starts_s = nisa.scalar_load(starts.ap([[E, 1], [1, 1]], g))

        # F-SHARD: each core owns a disjoint output slice PF of F.
        # Hoist the expert weight load out of the per-token-tile body: b[g] is
        # loop-invariant across expert g's token tiles, so it is loaded once per expert
        # into SBUF-resident b_all_g and read by the bodies via closure (a loop-invariant
        # operand must live in SBUF between the pre-load and the fori_loop).
        b_all_g = nl.ndarray((DC, NDC * PF), b.dtype, nl.sbuf)
        _NFULL = D // DC
        if _NFULL:
            nisa.dma_copy(
                b_all_g.ap([[NDC * PF, DC], [PF, _NFULL], [1, PF]]),
                b.ap([[F, DC], [DC * F, _NFULL], [1, PF]], g * D * F + prog_id * PF),
            )
        if _NFULL < NDC:
            nisa.dma_copy(
                b_all_g.ap([[NDC * PF, D - _NFULL * DC], [1, PF]], _NFULL * PF),
                b.ap(
                    [[F, D - _NFULL * DC], [1, PF]],
                    g * D * F + _NFULL * DC * F + prog_id * PF,
                ),
            )

        # Duplicated because the tracer forbids calling inner functions; the bodies
        # differ only in the A load.
        def safe_body(i, g=g, b_all=b_all_g, starts_s=starts_s):
            """Process one full (128-row) token tile fully within expert g.

            Args:
                i (NkiScalar): Expert-local tile index from the fori_loop.
                g (int, optional): Expert index captured by the traced loop body.
                b_all (nl.ndarray, optional): Expert g's resident weights, hoisted once per expert.
                starts_s (NkiScalar, optional): Expert g's start row, loaded once per expert.
            """
            a_tile = nl.ndarray((M_TILE, D), a.dtype, nl.sbuf)
            aT = nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf)
            narrow = nl.ndarray((M_TILE, FT), b.dtype, nl.sbuf)
            ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
            psum = nl.ndarray((M_TILE, FT), nl.float32, nl.psum)

            # base row = starts[g] + i*M_TILE, computed on-chip (RegisterAlu) and used
            # directly as the DMA scalar_offset.
            base_sb = i * M_TILE + starts_s
            nisa.dma_copy(
                a_tile,
                a.ap([[D, M_TILE], [1, D]], 0, scalar_offset=base_sb, indirect_dim=0),
                dge_mode=nisa.dge_mode.hwdge,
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
            for j in range(NFT):
                fw = min(FT, PF - j * FT)  # PF, not F: the per-core slice is what exists
                psum_ap = psum.ap([[FT, M_TILE], [1, fw]])
                for c in range(NDC):
                    kc = min(DC, D - c * DC)
                    nisa.nc_matmul(
                        psum_ap,
                        aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                        b_all.ap([[NDC * PF, kc], [1, fw]], c * PF + j * FT),
                        accumulate=(c > 0),
                    )
                nisa.tensor_copy(narrow.ap([[FT, M_TILE], [1, fw]]), psum_ap)
                nisa.dma_copy(
                    out.ap(
                        [[F, M_TILE], [1, fw]],
                        j * FT + prog_id * PF,
                        scalar_offset=base_sb,
                        indirect_dim=0,
                    ),
                    narrow.ap([[FT, M_TILE], [1, fw]]),
                    dge_mode=nisa.dge_mode.hwdge,
                )

        # UNROLLED F-shard safe body: U_SAFE tiles/iter, per-slot buffers, phase-batched
        # loads (fence-amortization + pipelining). Each core owns a disjoint F slice PF.
        def safe_body_u4(i, g=g, b_all=b_all_g, starts_s=starts_s):
            """Process U_SAFE full token tiles per iteration (unrolled safe body).

            Per-slot buffers and phase-batched loads let the slots' loads/compute pipeline.

            Args:
                i (NkiScalar): Unrolled-group index from the fori_loop (covers tiles i*U_SAFE+k).
                g (int, optional): Expert index captured by the traced loop body.
                b_all (nl.ndarray, optional): Expert g's resident weights, hoisted once per expert.
                starts_s (NkiScalar, optional): Expert g's start row, loaded once per expert.
            """
            U = U_SAFE
            # base[k] row = starts[g] + (i*U_SAFE + k)*M_TILE, computed on-chip as a
            # scalar (RegisterAlu) and used directly as the DMA scalar_offset.
            base = [i * (U_SAFE * M_TILE) + (k * M_TILE) + starts_s for k in range(U)]
            a_tile = [nl.ndarray((M_TILE, D), a.dtype, nl.sbuf) for _ in range(U)]
            aT = [nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf) for _ in range(U)]
            narrow = [nl.ndarray((M_TILE, FT), b.dtype, nl.sbuf) for _ in range(U)]
            for k in range(U):
                nisa.dma_copy(
                    a_tile[k],
                    a.ap([[D, M_TILE], [1, D]], 0, scalar_offset=base[k], indirect_dim=0),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            for k in range(U):
                ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
                psum = nl.ndarray((M_TILE, FT), nl.float32, nl.psum)
                for c in range(NDC):
                    kc = min(DC, D - c * DC)
                    nisa.nc_transpose(
                        ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
                        a_tile[k].ap([[D, M_TILE], [1, kc]], c * DC),
                    )
                    nisa.tensor_copy(
                        aT[k].ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                        ps_t[c % 2].ap([[M_TILE, kc], [1, M_TILE]]),
                    )
                for j in range(NFT):
                    fw = min(FT, PF - j * FT)
                    psum_ap = psum.ap([[FT, M_TILE], [1, fw]])
                    for c in range(NDC):
                        kc = min(DC, D - c * DC)
                        nisa.nc_matmul(
                            psum_ap,
                            aT[k].ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                            b_all.ap([[NDC * PF, kc], [1, fw]], c * PF + j * FT),
                            accumulate=(c > 0),
                        )
                    nisa.tensor_copy(narrow[k].ap([[FT, M_TILE], [1, fw]]), psum_ap)
                    nisa.dma_copy(
                        out.ap(
                            [[F, M_TILE], [1, fw]],
                            j * FT + prog_id * PF,
                            scalar_offset=base[k],
                            indirect_dim=0,
                        ),
                        narrow[k].ap([[FT, M_TILE], [1, fw]]),
                        dge_mode=nisa.dge_mode.hwdge,
                    )

        def tail_body(i, g=g, b_all=b_all_g, starts_s=starts_s):
            """Process expert g's final (ragged) token tile, reading/writing its exact row count.

            The tail reads and stores exactly the per-expert remainder rows (a runtime count),
            so no spare rows are produced and the output is exactly (R, F).

            Args:
                i (NkiScalar): Expert-local tile index of the tail tile.
                g (int, optional): Expert index captured by the traced loop body.
                b_all (nl.ndarray, optional): Expert g's resident weights, hoisted once per expert.
                starts_s (NkiScalar, optional): Expert g's start row, loaded once per expert.
            """
            # Ragged last tile: `count` (a runtime NkiScalar) is the expert's remaining
            # rows, 1..M_TILE. The load and store use count-limited DMAs, so only those
            # `count` rows are read from `a` and written to `out`. The matmul still spans
            # the full M_TILE partitions; rows >= count hold unspecified values but map to
            # output rows the count-limited store never writes, so they cannot affect the
            # result (rows are the output/partition axis, not the contraction).
            # base = i*M_TILE + starts[g], a NkiScalar used directly as the DMA offset.
            count = nisa.register_alloc()
            nisa.register_load(count, tail_counts.ap([[E, 1], [1, 1]], g))
            base_sb = i * M_TILE + starts_s
            a_tile = nl.ndarray((M_TILE, D), a.dtype, nl.sbuf)
            aT = nl.ndarray((DC, NDC * M_TILE), a.dtype, nl.sbuf)
            narrow = nl.ndarray((M_TILE, FT), b.dtype, nl.sbuf)
            ps_t = [nl.ndarray((DC, M_TILE), a.dtype, nl.psum) for _ in range(2)]
            psum = nl.ndarray((M_TILE, FT), nl.float32, nl.psum)

            nisa.dma_copy(
                a_tile.ap([[D, count], [1, D]]),
                a.ap([[D, count], [1, D]], 0, scalar_offset=base_sb, indirect_dim=0),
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
            for j in range(NFT):
                fw = min(FT, PF - j * FT)  # PF, not F: the per-core slice is what exists
                psum_ap = psum.ap([[FT, M_TILE], [1, fw]])
                for c in range(NDC):
                    kc = min(DC, D - c * DC)
                    nisa.nc_matmul(
                        psum_ap,
                        aT.ap([[NDC * M_TILE, kc], [1, M_TILE]], c * M_TILE),
                        b_all.ap([[NDC * PF, kc], [1, fw]], c * PF + j * FT),
                        accumulate=(c > 0),
                    )
                nisa.tensor_copy(narrow.ap([[FT, M_TILE], [1, fw]]), psum_ap)
                nisa.dma_copy(
                    out.ap(
                        [[F, count], [1, fw]],
                        j * FT + prog_id * PF,
                        scalar_offset=base_sb,
                        indirect_dim=0,
                    ),
                    narrow.ap([[FT, count], [1, fw]]),
                )

        if R >= M_TILE:
            # F-shard: same unrolled bulk + 1-wide remainder.
            nl.fori_loop(0, lo_u_s, safe_body_u4)
            nl.fori_loop(lo_lo_s, lo_s, safe_body)
            nl.fori_loop(lo_s, hi_s, tail_body)
        else:
            nl.fori_loop(0, hi_s, tail_body)
    return out


def _mask_only_partial_chunk(t, e):
    """Whether the 2Dx2D kernel masks only an expert's partial chunk, in a third loop.

    The third loop costs one fori_loop entry per expert. It pays for itself when experts
    average U_WG chunks or more; below that the remainder loop masks every chunk it runs.
    """
    return t >= U_WG * TOK * e


@nki.jit()
def grouped_mm_ragged_2d_2d(a, b, offs, transpose_a):
    """Accumulate ragged token products into per-expert weight gradients.

    Args:
        a (nl.ndarray): Stationary operand. With ``transpose_a=True`` it is in its natural
            ``(D1, T)`` layout and the kernel transposes each 128-row block to ``(T, D1)``
            on-chip. With ``transpose_a=False`` it is already ``(T, D1)`` and read as-is.
        b (nl.ndarray): Moving operand with shape ``(T, D2)``.
        offs (nl.ndarray): Cumulative expert end offsets with shape ``(E,)``.
        transpose_a (bool): Layout of ``a``, as above. Compile-time constant.

    Returns:
        nl.ndarray: Per-expert result with shape ``(E, D1, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the number of programs.

    Note:
        Offsets need no padding or alignment, and accumulation uses ``float32``.
    """
    if transpose_a:
        D1, T = a.shape
    else:
        T, D1 = a.shape
    _tb, D2 = b.shape
    assert _tb == T, f"a and b must share the contraction dim T: got {T=} and {_tb=}"
    (E,) = offs.shape

    LOAD_T = min(TOK, T)
    C_MAX = (T + TOK - 1) // TOK
    W = 4
    # D1 tiles. The last is short when D1 % D1T != 0; its extent stays a constant.
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    # Each core owns D2 / num_progs output columns. With transpose_a, shard D1 instead when
    # it splits into per-core 128-row tiles: each core then transposes half the tiles.
    SHARD_D1 = transpose_a and (D1 % (num_progs * D1T) == 0) and (D1 // num_progs) >= D1T
    if SHARD_D1:
        PD1_LOCAL = D1 // num_progs
        D1_0 = prog_id * PD1_LOCAL
        PCOLS = D2
        PCOL0 = 0
    else:
        assert D2 % num_progs == 0, f"{D2=} must be divisible by {num_progs=}"
        PD1_LOCAL = D1
        D1_0 = 0
        PCOLS = D2 // num_progs
        PCOL0 = prog_id * PCOLS
    NDT = (PD1_LOCAL + D1T - 1) // D1T
    NFULL_D1 = PD1_LOCAL // D1T
    # Output width tiles: PCOLS is the moving operand free dim, limited to 512.
    F2T = min(PCOLS, 512)
    NF2 = (PCOLS + F2T - 1) // F2T
    # Accumulator stays fp32; only the store narrows to the input dtype.
    out = nl.ndarray((E, D1, D2), b.dtype, nl.shared_hbm)

    # Free-dim layout for the partition-start-multiple-of-32 rule.
    ends_r = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.dma_copy(ends_r, offs.ap([[E, 1], [1, E]]))
    starts_r = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.memset(starts_r, 0)
    if E > 1:
        nisa.dma_copy(starts_r.ap([[E, 1], [1, E - 1]], 1), offs.ap([[E, 1], [1, E - 1]], 0))
    # Whole chunks (nfull) and all chunks (counts) per expert; an empty expert runs none.
    rows_sb = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_tensor(rows_sb, ends_r, starts_r, nl.subtract)
    counts_sb = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(counts_sb, rows_sb, nl.add, TOK - 1)
    nisa.tensor_scalar(counts_sb, counts_sb, nl.right_shift, 7)
    nfull_sb = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(nfull_sb, rows_sb, nl.right_shift, 7)
    # UNROLL the per-expert chunk (reduction) loop by U_WG to amortize the per-chunk
    # fori_loop fence and pipeline the U_WG chunks' independent loads/transposes/matmuls
    # (they accumulate into the same acc, but the loads+GEMMs are independent). Split:
    # bulk = nfull >> log2(U_WG) whole chunks, U_WG-wide and unmasked; remainder 1-wide.
    counts_u = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(counts_u, nfull_sb, nl.right_shift, _LOG2_U_WG)
    counts_lo = nl.ndarray((1, E), nl.int32, nl.sbuf)
    nisa.tensor_scalar(counts_lo, counts_u, nl.left_shift, _LOG2_U_WG)

    # Per-chunk window [base_c, base_c + TOK) and the rows of it this chunk owns,
    # [r_lo, r_hi). Derived with experts on the partition dim and chunks on the free
    # dim, in blocks of PART experts so E is not bounded by the partition count. The
    # table itself lives in HBM, which has no such limit.
    chunks = nl.ndarray((E, C_MAX, W), nl.int32, nl.private_hbm)
    for eb in range(0, E, PART):
        EB = min(PART, E - eb)

        ends = nl.ndarray((EB, 1), nl.int32, nl.sbuf)
        nisa.dma_copy(ends, offs.ap([[1, EB], [1, 1]], eb))
        starts = nl.ndarray((EB, 1), nl.int32, nl.sbuf)
        if eb == 0:
            nisa.memset(starts, 0)
            if EB > 1:
                nisa.dma_copy(
                    starts.ap([[1, EB - 1], [1, 1]], 1), offs.ap([[1, EB - 1], [1, 1]], 0)
                )
        else:
            nisa.dma_copy(starts, offs.ap([[1, EB], [1, 1]], eb - 1))

        base = nl.ndarray((EB, C_MAX), nl.int32, nl.sbuf)
        nisa.iota(base, [[1, C_MAX]], 0, channel_multiplier=0)  # base[g][c] = c
        nisa.tensor_scalar(base, base, nl.left_shift, 7)
        nisa.tensor_tensor(base, base, starts.ap([[1, EB], [0, C_MAX]]), nl.add)

        base_c = nl.ndarray((EB, C_MAX), nl.int32, nl.sbuf)
        nisa.tensor_scalar(base_c, base, nl.minimum, max(0, T - TOK))

        r_lo = nl.ndarray((EB, C_MAX), nl.int32, nl.sbuf)
        nisa.tensor_tensor(r_lo, base, base_c, nl.subtract)

        r_hi = nl.ndarray((EB, C_MAX), nl.int32, nl.sbuf)
        nisa.tensor_scalar(r_hi, base, nl.add, TOK)
        nisa.tensor_tensor(r_hi, r_hi, ends.ap([[1, EB], [0, C_MAX]]), nl.minimum)
        nisa.tensor_tensor(r_hi, r_hi, base_c, nl.subtract)

        cols = [base_c, r_lo, r_hi]
        for j in range(3):
            nisa.dma_copy(
                chunks.ap([[C_MAX * W, EB], [W, C_MAX]], eb * C_MAX * W + j),
                cols[j].ap([[C_MAX, EB], [1, C_MAX]]),
            )

    # Chunk-iteration bounds are loaded per-expert as on-chip NkiScalars (nisa.scalar_load)
    # below, so the fori_loop induction var is a NkiScalar usable in scalar arithmetic.

    for g in range(E):
        n_s = nisa.scalar_load(counts_sb.ap([[E, 1], [1, 1]], g))
        n_u_s = nisa.scalar_load(counts_u.ap([[E, 1], [1, 1]], g))
        n_lo_s = nisa.scalar_load(counts_lo.ap([[E, 1], [1, 1]], g))
        n_full_s = nisa.scalar_load(nfull_sb.ap([[E, 1], [1, 1]], g))

        # Per group, not hoisted: a buffer live across the E loops is rejected
        acc = nl.ndarray((D1T, NDT * PCOLS), nl.float32, nl.sbuf)
        nisa.memset(acc, 0.0)

        def body(c, g=g, masked=True):
            """Accumulate one token chunk into expert g's weight gradient.

            Args:
                c (NkiScalar): Expert-local token-chunk index from the fori_loop.
                g (int, optional): Expert index captured by the traced loop body.
                masked (bool, optional): Zero the rows outside the expert. Defaults to ``True``.
            """
            base_sb = nl.ndarray((1, 1), nl.int32, nl.sbuf)
            lo_bc = nl.ndarray((TOK, 1), nl.int32, nl.sbuf)
            hi_bc = nl.ndarray((TOK, 1), nl.int32, nl.sbuf)
            iot = nl.ndarray((TOK, 1), nl.int32, nl.sbuf)
            ge = nl.ndarray((TOK, 1), nl.int32, nl.sbuf)
            lt = nl.ndarray((TOK, 1), nl.int32, nl.sbuf)
            mask = nl.ndarray((TOK, 1), nl.uint8, nl.sbuf)
            b_tile = nl.ndarray((TOK, PCOLS), b.dtype, nl.sbuf)
            if transpose_a:
                # All NDT D1 slices in one dma_copy; per-slice copies saturate DMA issue.
                a_all = nl.ndarray((D1T, NDT * TOK), a.dtype, nl.sbuf)
                aT = nl.ndarray((TOK, D1T), a.dtype, nl.sbuf)
                ps_t = [nl.ndarray((TOK, D1T), a.dtype, nl.psum) for _ in range(2)]
            else:
                # a is (T, D1): all D1 tiles, loaded as-is.
                aT = nl.ndarray((TOK, NDT * D1T), a.dtype, nl.sbuf)
            ps = [nl.ndarray((D1T, F2T), nl.float32, nl.psum) for _ in range(2)]

            c_sb = c  # chunk index c is an on-chip NkiScalar; used directly as scalar_offset
            base_row = g * C_MAX * W
            nisa.dma_copy(
                base_sb,
                chunks.ap([[W, 1], [1, 1]], base_row, scalar_offset=c_sb, indirect_dim=1),
            )
            if masked:
                # mask over rows r of the window: r in [r_lo, r_hi)
                nisa.iota(iot, [[0, 1]], 0, channel_multiplier=1)
                nisa.dma_copy(
                    lo_bc,
                    chunks.ap([[0, TOK], [1, 1]], base_row + 1, scalar_offset=c_sb, indirect_dim=1),
                )
                nisa.dma_copy(
                    hi_bc,
                    chunks.ap([[0, TOK], [1, 1]], base_row + 2, scalar_offset=c_sb, indirect_dim=1),
                )
                nisa.tensor_tensor(ge, iot, lo_bc, nl.greater_equal)
                nisa.tensor_tensor(lt, iot, hi_bc, nl.less)
                nisa.tensor_tensor(mask, ge, lt, nl.multiply)

            if T < TOK:
                nisa.memset(b_tile, 0)
                nisa.memset(a_all if transpose_a else aT, 0)
            nisa.dma_copy(
                b_tile.ap([[PCOLS, LOAD_T], [1, PCOLS]]),
                b.ap(
                    [[D2, LOAD_T], [1, PCOLS]],
                    PCOL0,
                    scalar_offset=base_sb,
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
            if masked:
                # Select, not multiply: the PE gives NaN for 0 x NaN.
                nisa.tensor_copy_predicated(
                    b_tile, 0.0, mask.ap([[1, TOK], [0, PCOLS]]), reverse_pred=True
                )

            if transpose_a:
                if NFULL_D1:
                    nisa.dma_copy(
                        a_all.ap([[NDT * TOK, D1T], [TOK, NFULL_D1], [1, LOAD_T]]),
                        a.ap(
                            [[T, D1T], [D1T * T, NFULL_D1], [1, LOAD_T]],
                            D1_0 * T,
                            scalar_offset=base_sb,
                            indirect_dim=1,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                if NFULL_D1 < NDT:
                    nisa.dma_copy(
                        a_all.ap(
                            [[NDT * TOK, PD1_LOCAL - NFULL_D1 * D1T], [1, LOAD_T]], NFULL_D1 * TOK
                        ),
                        a.ap(
                            [[T, PD1_LOCAL - NFULL_D1 * D1T], [1, LOAD_T]],
                            D1_0 * T + NFULL_D1 * D1T * T,
                            scalar_offset=base_sb,
                            indirect_dim=1,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
            else:
                # a is (T, D1): same access pattern as the b load above, with D1 for D2.
                nisa.dma_copy(
                    aT.ap([[NDT * D1T, LOAD_T], [1, PD1_LOCAL]]),
                    a.ap(
                        [[D1, LOAD_T], [1, PD1_LOCAL]],
                        D1_0,
                        scalar_offset=base_sb,
                        indirect_dim=0,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )

            for i in range(NDT):
                dw = min(D1T, PD1_LOCAL - i * D1T)
                if transpose_a:
                    aT_ap = aT.ap([[D1T, TOK], [1, dw]])
                    nisa.nc_transpose(
                        ps_t[i % 2].ap([[D1T, TOK], [1, dw]]),
                        a_all.ap([[NDT * TOK, dw], [1, TOK]], i * TOK),
                    )
                    nisa.tensor_copy(aT_ap, ps_t[i % 2].ap([[D1T, TOK], [1, dw]]))
                else:
                    aT_ap = aT.ap([[NDT * D1T, TOK], [1, dw]], i * D1T)
                if masked:
                    nisa.tensor_copy_predicated(
                        aT_ap, 0.0, mask.ap([[1, TOK], [0, dw]]), reverse_pred=True
                    )
                for j in range(NF2):
                    fw = min(F2T, PCOLS - j * F2T)
                    ps_ap = ps[(i * NF2 + j) % 2].ap([[F2T, dw], [1, fw]])
                    nisa.nc_matmul(
                        ps_ap,
                        aT_ap,
                        b_tile.ap([[PCOLS, TOK], [1, fw]], j * F2T),
                        accumulate=False,
                    )
                    acc_i = acc.ap([[NDT * PCOLS, dw], [1, fw]], i * PCOLS + j * F2T)
                    nisa.tensor_tensor(acc_i, acc_i, ps_ap, nl.add)

        # UNROLLED wgrad body: U_WG chunks per iteration. Per-slot SBUF buffers so the
        # independent per-chunk loads/transposes/matmuls pipeline; each chunk's partial is
        # accumulated into the shared acc (reduction). Amortizes the fori_loop fence U_WG x.
        def body_u4(q, g=g):
            """Accumulate U_WG token chunks per iteration into expert g's weight gradient.

            Per-slot buffers pipeline the chunks' independent loads/transposes/matmuls; all
            slots reduce into the shared accumulator.

            Args:
                q (NkiScalar): Unrolled-group index from the fori_loop (covers chunks q*U_WG+k).
                g (int, optional): Expert index captured by the traced loop body.
            """
            U = U_WG
            # chunk indices c = q*U_WG + k as on-chip NkiScalars (RegisterAlu), used
            # directly as scalar_offset.
            cbase = q * U_WG
            c_sb = [cbase + k for k in range(U)]
            base_sb = [nl.ndarray((1, 1), nl.int32, nl.sbuf) for _ in range(U)]
            b_tile = [nl.ndarray((TOK, PCOLS), b.dtype, nl.sbuf) for _ in range(U)]
            if transpose_a:
                a_all = [nl.ndarray((D1T, NDT * TOK), a.dtype, nl.sbuf) for _ in range(U)]
            aT = [nl.ndarray((TOK, NDT * D1T), a.dtype, nl.sbuf) for _ in range(U)]
            base_row = g * C_MAX * W
            # Phase 1: per-slot metadata + grad-out (b) + activation (a) loads, unmasked.
            for k in range(U):
                nisa.dma_copy(
                    base_sb[k],
                    chunks.ap([[W, 1], [1, 1]], base_row, scalar_offset=c_sb[k], indirect_dim=1),
                )
                if T < TOK:
                    nisa.memset(b_tile[k], 0)
                    nisa.memset(a_all[k] if transpose_a else aT[k], 0)
                nisa.dma_copy(
                    b_tile[k].ap([[PCOLS, LOAD_T], [1, PCOLS]]),
                    b.ap(
                        [[D2, LOAD_T], [1, PCOLS]],
                        PCOL0,
                        scalar_offset=base_sb[k],
                        indirect_dim=0,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
                if transpose_a:
                    if NFULL_D1:
                        nisa.dma_copy(
                            a_all[k].ap([[NDT * TOK, D1T], [TOK, NFULL_D1], [1, LOAD_T]]),
                            a.ap(
                                [[T, D1T], [D1T * T, NFULL_D1], [1, LOAD_T]],
                                D1_0 * T,
                                scalar_offset=base_sb[k],
                                indirect_dim=1,
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                    if NFULL_D1 < NDT:
                        nisa.dma_copy(
                            a_all[k].ap(
                                [[NDT * TOK, PD1_LOCAL - NFULL_D1 * D1T], [1, LOAD_T]],
                                NFULL_D1 * TOK,
                            ),
                            a.ap(
                                [[T, PD1_LOCAL - NFULL_D1 * D1T], [1, LOAD_T]],
                                D1_0 * T + NFULL_D1 * D1T * T,
                                scalar_offset=base_sb[k],
                                indirect_dim=1,
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                else:
                    # a is (T, D1): same access pattern as the b load above, with D1 for D2.
                    nisa.dma_copy(
                        aT[k].ap([[NDT * D1T, LOAD_T], [1, PD1_LOCAL]]),
                        a.ap(
                            [[D1, LOAD_T], [1, PD1_LOCAL]],
                            D1_0,
                            scalar_offset=base_sb[k],
                            indirect_dim=0,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
            # Phase 2: transpose+copy ALL D1 tiles (2a), then matmul ALL (2b). Keeps the PE
            # issuing transposes back-to-back (double-buffered ps_t hides the PSUM->SBUF copy),
            # then matmuls back-to-back -- instead of stalling PE on the per-tile copy in an
            # interleaved transpose->copy->matmul chain.
            for k in range(U):
                ps = [nl.ndarray((D1T, F2T), nl.float32, nl.psum) for _ in range(2)]
                if transpose_a:
                    ps_t = [nl.ndarray((TOK, D1T), a.dtype, nl.psum) for _ in range(2)]
                    for i in range(NDT):
                        dw = min(D1T, PD1_LOCAL - i * D1T)
                        nisa.nc_transpose(
                            ps_t[i % 2].ap([[D1T, TOK], [1, dw]]),
                            a_all[k].ap([[NDT * TOK, dw], [1, TOK]], i * TOK),
                        )
                        nisa.tensor_copy(
                            aT[k].ap([[NDT * D1T, TOK], [1, dw]], i * D1T),
                            ps_t[i % 2].ap([[D1T, TOK], [1, dw]]),
                        )
                for i in range(NDT):
                    dw = min(D1T, PD1_LOCAL - i * D1T)
                    aT_ap = aT[k].ap([[NDT * D1T, TOK], [1, dw]], i * D1T)
                    for j in range(NF2):
                        fw = min(F2T, PCOLS - j * F2T)
                        ps_ap = ps[(i * NF2 + j) % 2].ap([[F2T, dw], [1, fw]])
                        nisa.nc_matmul(
                            ps_ap,
                            aT_ap,
                            b_tile[k].ap([[PCOLS, TOK], [1, fw]], j * F2T),
                            accumulate=False,
                        )
                        acc_i = acc.ap([[NDT * PCOLS, dw], [1, fw]], i * PCOLS + j * F2T)
                        nisa.tensor_tensor(acc_i, acc_i, ps_ap, nl.add)

        nl.fori_loop(0, n_u_s, body_u4)
        if _mask_only_partial_chunk(T, E):
            nl.fori_loop(n_lo_s, n_full_s, lambda c: body(c, masked=False))
            nl.fori_loop(n_full_s, n_s, body)
        else:
            nl.fori_loop(n_lo_s, n_s, body)

        narrow = nl.ndarray((D1T, F2T), b.dtype, nl.sbuf)
        for i in range(NDT):
            dw = min(D1T, PD1_LOCAL - i * D1T)
            for j in range(NF2):
                fw = min(F2T, PCOLS - j * F2T)
                narrow_ap = narrow.ap([[F2T, dw], [1, fw]])
                nisa.tensor_copy(
                    narrow_ap, acc.ap([[NDT * PCOLS, dw], [1, fw]], i * PCOLS + j * F2T)
                )
                nisa.dma_copy(
                    out.ap(
                        [[D2, dw], [1, fw]],
                        g * D1 * D2 + (D1_0 + i * D1T) * D2 + PCOL0 + j * F2T,
                    ),
                    narrow_ap,
                )
    return out

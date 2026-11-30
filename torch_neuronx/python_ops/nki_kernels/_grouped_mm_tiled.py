"""Ragged grouped_mm NKI kernels: arbitrary ``offs``, no host transfer.

  grouped_mm_tiled_2d_3d  a(T, K)  @ b(G, K, N)  -> (T, N)     forward, dgrad
  grouped_mm_tiled_2d_2d  a(D1, T) @ b(T, D2)    -> (G, D1, D2) weight gradient

Each kernel walks the per-expert token range with ``nl.fori_loop`` over ``offs``, so
it accepts any sorted ``offs`` with no ``t % align == 0`` precondition. Both stream
one contraction chunk at a time instead of holding an expert's whole weight slice
resident, so the widest access pattern is the per-core output width alone.

Tiling is single-level. Macro/micro tiling and double buffering are follow-ups.

Accumulation is fp32 end to end: both kernels add each matmul's PSUM result into an
fp32 SBUF accumulator, and only the final store narrows to the input dtype. A PSUM
tile cannot be live across ``nl.fori_loop`` (NCC_IBIR092), so where the contraction
is the dynamic loop the accumulator has to sit in SBUF.

The caller pads the token dimension of ``a`` so a tile that starts inside the last
group cannot read or write past the end; the wrapper slices the padding back off.
"""
# ruff: noqa: N806
# nl.fori_loop traces its body immediately, so closing over the enclosing loop
# variable is safe here.
# ruff: noqa: B023

import nki
import nki.isa as nisa
import nki.language as nl


def div_ceil(n, d):
    return (n + d - 1) // d


@nki.jit()
def grouped_mm_tiled_2d_3d(a, b, offs):
    T, K = a.shape
    G_, K_, N = b.shape
    (G,) = offs.shape
    assert G == G_, f"G dimension mismatch: b has {G_=}, offs has {G=}"
    assert K == K_, f"K dimension mismatch: a has {K=}, b has {K_=}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype=}, {b.dtype=}"
    dtype = a.dtype

    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)

    PROG_N = N // num_progs
    # The wrapper pads the token dim to at least pmax, so a full tile always fits.
    TILE_T = nl.tile_size.pmax
    TILE_K = nl.tile_size.pmax
    TILE_N = nl.tile_size.gemm_moving_fmax

    assert N % num_progs == 0, f"{N=} must be divisible by {num_progs=}"

    # No output zero-init: groups are contiguous from row 0, so every row below
    # offs[-1] is written by its owning expert, and rows above it are undefined per
    # the ATen contract.
    r = nl.ndarray((T, N), dtype, nl.shared_hbm)

    for g in range(G):
        if g == 0:
            group_start = nisa.register_alloc(0)
        else:
            start_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
            nisa.dma_copy(start_sbuf, offs.ap([[1, 1], [1, 1]], g - 1))
            group_start = nisa.register_alloc()
            nisa.register_load(group_start, start_sbuf)

        end_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
        nisa.dma_copy(end_sbuf, offs.ap([[1, 1], [1, 1]], g))
        group_end = nisa.register_alloc()
        nisa.register_load(group_end, end_sbuf)

        def body(t, g=g):
            # fp32 accumulator across the K contraction; narrowed once on the store.
            r_tile = nl.ndarray((TILE_T, PROG_N), nl.float32, nl.sbuf)
            nisa.memset(r_tile, 0)

            for kk in range(div_ceil(K, TILE_K)):
                MASKED_TILE_K = min(TILE_K, K - kk * TILE_K)

                # Load a tile: a[t:t+TILE_T, kk*TILE_K:(kk+1)*MASKED_TILE_K]
                a_tile = nl.ndarray((TILE_T, MASKED_TILE_K), dtype, nl.sbuf)
                a_ap = a.ap(
                    [[K, TILE_T], [1, MASKED_TILE_K]],
                    offset=kk * TILE_K,
                    scalar_offset=t,
                    indirect_dim=0,
                )
                nisa.dma_copy(a_tile, a_ap)

                # transpose a from a[t, k] -> a[k, t]
                a_T_tile = nl.ndarray((MASKED_TILE_K, TILE_T), dtype, nl.sbuf)
                nisa.dma_transpose(a_T_tile, a_tile)

                # Load b tile: b[g, kk*TILE_K:(kk+1)*MASKED_TILE_K, prog_start:prog_end]
                b_tile = nl.ndarray((MASKED_TILE_K, PROG_N), dtype, nl.sbuf)
                b_ap = b.ap(
                    [[N, MASKED_TILE_K], [1, PROG_N]],
                    g * K * N + kk * TILE_K * N + prog_id * PROG_N,
                )
                nisa.dma_copy(b_tile, b_ap)

                # Matmul: a_T_tile (MASKED_TILE_K x TILE_T) @ b_tile (MASKED_TILE_K x PROG_N)
                for j in range(div_ceil(PROG_N, TILE_N)):
                    MASKED_TILE_N = min(TILE_N, PROG_N - j * TILE_N)
                    r_psum_tile = nl.ndarray((TILE_T, MASKED_TILE_N), nl.float32, nl.psum)
                    b_tile_ap = b_tile.ap([[PROG_N, MASKED_TILE_K], [1, MASKED_TILE_N]], j * TILE_N)
                    nisa.nc_matmul(r_psum_tile, a_T_tile, b_tile_ap)

                    r_tile_ap = r_tile.ap([[PROG_N, TILE_T], [1, MASKED_TILE_N]], j * TILE_N)
                    nisa.tensor_tensor(r_tile_ap, r_tile_ap, r_psum_tile, nl.add)

            # Narrow to the input dtype, then write the tile out.
            narrow = nl.ndarray((TILE_T, PROG_N), dtype, nl.sbuf)
            nisa.tensor_copy(narrow, r_tile)
            r_ap = r.ap([[N, TILE_T], [1, PROG_N]], prog_id * PROG_N, scalar_offset=t)
            nisa.dma_copy(r_ap, narrow)

        nl.fori_loop(group_start, group_end, body, step=TILE_T)

    return r


@nki.jit()
def grouped_mm_tiled_2d_2d(a, b, offs):
    D1, T = a.shape
    T_, D2 = b.shape
    (G,) = offs.shape
    assert T == T_, f"T dimension mismatch: a has {T=}, b has {T_=}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype=}, {b.dtype=}"
    dtype = a.dtype

    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    assert D2 % num_progs == 0, f"{D2=} must be divisible by {num_progs=}"
    PROG_D2 = D2 // num_progs

    # The wrapper pads the token dim to at least pmax, so a full tile always fits.
    TILE_T = nl.tile_size.pmax
    TILE_D1 = nl.tile_size.gemm_stationary_fmax
    TILE_D2 = min(PROG_D2, nl.tile_size.gemm_moving_fmax)
    NDT = div_ceil(D1, TILE_D1)
    NF2 = div_ceil(PROG_D2, TILE_D2)

    r = nl.ndarray((G, D1, D2), dtype, nl.shared_hbm)

    for g in range(G):
        if g == 0:
            group_start = nisa.register_alloc(0)
        else:
            start_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
            nisa.dma_copy(start_sbuf, offs.ap([[1, 1], [1, 1]], g - 1))
            group_start = nisa.register_alloc()
            nisa.register_load(group_start, start_sbuf)

        end_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
        nisa.dma_copy(end_sbuf, offs.ap([[1, 1], [1, 1]], g))
        group_end = nisa.register_alloc()
        nisa.register_load(group_end, end_sbuf)

        # The accumulator must outlive the fori_loop over tokens, so the output-width
        # tile is a compile-time loop outside it. That bounds the accumulator by
        # NDT * TILE_D2 instead of NDT * PROG_D2.
        for jt in range(NF2):
            fw = min(TILE_D2, PROG_D2 - jt * TILE_D2)

            acc = nl.ndarray((TILE_D1, NDT * TILE_D2), nl.float32, nl.sbuf)
            nisa.memset(acc, 0)

            def body(k, g=g, jt=jt, fw=fw, acc=acc):
                group_end_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
                nisa.register_store(group_end_sbuf, group_end)
                k_sbuf = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
                nisa.register_store(k_sbuf, k)

                # valid_count = group_end - k
                valid_count = nl.ndarray((1, 1), offs.dtype, nl.sbuf)
                nisa.tensor_tensor(valid_count, group_end_sbuf, k_sbuf, nl.subtract)
                valid_count_hbm = nl.ndarray((1, 1), offs.dtype, nl.private_hbm)
                nisa.dma_copy(valid_count_hbm, valid_count)
                valid_count_bc = nl.ndarray((TILE_T, 1), offs.dtype, nl.sbuf)
                nisa.dma_copy(valid_count_bc, valid_count_hbm.ap([[0, TILE_T], [1, 1]]))

                # Each expert owns its own r[g] slot, so a partial tail tile has to be
                # masked: unmasked rows past group_end would add the next expert's
                # tokens into this expert's accumulator.
                row_idx = nl.ndarray((TILE_T, 1), offs.dtype, nl.sbuf)
                nisa.iota(row_idx, [[0, 1]], 0, channel_multiplier=1)
                row_mask = nl.ndarray((TILE_T, 1), offs.dtype, nl.sbuf)
                nisa.tensor_tensor(row_mask, row_idx, valid_count_bc, nl.less)
                row_mask_cast = nl.ndarray((TILE_T, 1), dtype, nl.sbuf)
                nisa.tensor_scalar(row_mask_cast, row_mask, nl.add, 0)

                b_tile = nl.ndarray((TILE_T, TILE_D2), dtype, nl.sbuf)
                b_tile_ap = b_tile.ap([[TILE_D2, TILE_T], [1, fw]])
                nisa.dma_copy(
                    b_tile_ap,
                    b.ap(
                        [[D2, TILE_T], [1, fw]],
                        offset=prog_id * PROG_D2 + jt * TILE_D2,
                        scalar_offset=k,
                    ),
                )
                mask_bc = row_mask_cast.ap([[1, TILE_T], [0, fw]])
                nisa.tensor_tensor(b_tile_ap, b_tile_ap, mask_bc, nl.multiply)

                for i in range(NDT):
                    dw = min(TILE_D1, D1 - i * TILE_D1)

                    a_raw = nl.ndarray((dw, TILE_T), dtype, nl.sbuf)
                    nisa.dma_copy(
                        a_raw,
                        a.ap(
                            [[T, dw], [1, TILE_T]],
                            offset=i * TILE_D1 * T,
                            scalar_offset=k,
                            indirect_dim=1,
                        ),
                    )
                    a_T_tile = nl.ndarray((TILE_T, TILE_D1), dtype, nl.sbuf)
                    a_T_ap = a_T_tile.ap([[TILE_D1, TILE_T], [1, dw]])
                    nisa.dma_transpose(a_T_ap, a_raw.ap([[TILE_T, dw], [1, TILE_T]]))

                    ps = nl.ndarray((TILE_D1, TILE_D2), nl.float32, nl.psum)
                    ps_ap = ps.ap([[TILE_D2, dw], [1, fw]])
                    nisa.nc_matmul(ps_ap, a_T_ap, b_tile_ap, accumulate=False)

                    acc_i = acc.ap([[NDT * TILE_D2, dw], [1, fw]], i * TILE_D2)
                    nisa.tensor_tensor(acc_i, acc_i, ps_ap, nl.add)

            nl.fori_loop(group_start, group_end, body, step=TILE_T)

            # Narrow to the input dtype once per output tile. An empty group leaves the
            # accumulator at its memset zero, which is what ATen returns for that slot.
            narrow = nl.ndarray((TILE_D1, TILE_D2), dtype, nl.sbuf)
            for i in range(NDT):
                dw = min(TILE_D1, D1 - i * TILE_D1)
                narrow_ap = narrow.ap([[TILE_D2, dw], [1, fw]])
                nisa.tensor_copy(narrow_ap, acc.ap([[NDT * TILE_D2, dw], [1, fw]], i * TILE_D2))
                nisa.dma_copy(
                    r.ap(
                        [[D2, dw], [1, fw]],
                        g * D1 * D2 + i * TILE_D1 * D2 + prog_id * PROG_D2 + jt * TILE_D2,
                    ),
                    narrow_ap,
                )

    return r

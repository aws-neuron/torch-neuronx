"""Dynamic-K matmul: out[M,N] = x_eᵀ @ dout, contracting over K.

K is the dynamic contraction dim (via num_rows); M, N are baked. Operands are
K-major (x_e=[K,M], dout=[K,N]). Full K tiles use a dynamic loop and the final
K tile uses a runtime row count, so one NEFF compiled at K=128 serves every K.

M and N are baked, so neither one needs tile alignment. Full tiles keep their
``affine_range`` loops, and the kernel peels a short final tile at trace time. The tile
helpers are at module level, because a traced body cannot call a kernel-local function.
"""

import nki
import nki.isa as nisa
import nki.language as nl


def _load_k_rows(dst, dst_stride, src, src_stride, offset, width, tile_k, k_off, k_rows):
    """Load ``src[k_off:+rows, offset:+width]`` into ``dst``.

    With ``k_rows=None`` a full ``tile_k``-row stripe is copied. Otherwise ``k_rows`` is a
    runtime row-count register; ``dst`` is zeroed first so the rows past it contribute
    nothing to the contraction.
    """
    if k_rows is None:
        nisa.dma_copy(
            dst=dst[0:tile_k, 0:width],
            src=src.ap(
                pattern=[[src_stride, tile_k], [1, width]],
                offset=offset,
                scalar_offset=k_off,
                indirect_dim=0,
            ),
        )
    else:
        nisa.memset(dst=dst, value=0.0)
        nisa.dma_copy(
            dst=dst.ap(pattern=[[dst_stride, k_rows], [1, width]]),
            src=src.ap(
                pattern=[[src_stride, k_rows], [1, width]],
                offset=offset,
                scalar_offset=k_off,
                indirect_dim=0,
            ),
        )


def _accumulate_tile(
    dout,
    out,
    x_tile,
    d_tile,
    n_stride,
    tile_k,
    tile_n,
    m_start,
    m_w,
    n_start,
    n_w,
    k_off,
    k_rows=None,
):
    """``out[m_start:+m_w, n_start:+n_w] += x_tile.T @ dout[k_off:+tile_k, n_start:+n_w]``.

    Each call allocates PSUM, so the live range ends with the tile (NCC_IBIR092). PSUM
    cannot stay live across ``fori_loop`` iterations. Therefore the sum goes back to HBM.
    ``k_rows`` selects the runtime-row-count tail load (see ``_load_k_rows``).
    """
    _load_k_rows(
        dst=d_tile,
        dst_stride=tile_n,
        src=dout,
        src_stride=n_stride,
        offset=n_start,
        width=n_w,
        tile_k=tile_k,
        k_off=k_off,
        k_rows=k_rows,
    )
    psum = nl.ndarray((m_w, n_w), nl.float32, nl.psum)
    nisa.nc_matmul(
        dst=psum[0:m_w, 0:n_w],
        stationary=x_tile[0:tile_k, 0:m_w],
        moving=d_tile[0:tile_k, 0:n_w],
    )
    rt = nl.ndarray((m_w, n_w), out.dtype, nl.sbuf)
    nisa.dma_copy(
        dst=rt[0:m_w, 0:n_w],
        src=out[m_start : m_start + m_w, n_start : n_start + n_w],
    )
    nisa.tensor_tensor(
        dst=rt[0:m_w, 0:n_w],
        data1=rt[0:m_w, 0:n_w],
        data2=psum[0:m_w, 0:n_w],
        op=nl.add,
    )
    nisa.dma_copy(
        dst=out[m_start : m_start + m_w, n_start : n_start + n_w],
        src=rt[0:m_w, 0:n_w],
    )


def _accumulate_row_band(
    x_e,
    dout,
    out,
    x_tile,
    d_tile,
    m_stride,
    n_stride,
    tile_k,
    tile_m,
    tile_n,
    m_start,
    m_w,
    num_full_n,
    tail_n,
    n_tail_start,
    k_off,
    k_rows=None,
):
    """Load the x stripe of one m-tile. Then add every n-tile of that output row band."""
    # x_e[k_off:+tile_k, m_start:+m_w]: partition stride m_stride (static), base k_off.
    _load_k_rows(
        dst=x_tile,
        dst_stride=tile_m,
        src=x_e,
        src_stride=m_stride,
        offset=m_start,
        width=m_w,
        tile_k=tile_k,
        k_off=k_off,
        k_rows=k_rows,
    )
    if num_full_n:
        for nb in nl.affine_range(num_full_n):
            _accumulate_tile(
                dout=dout,
                out=out,
                x_tile=x_tile,
                d_tile=d_tile,
                n_stride=n_stride,
                tile_k=tile_k,
                tile_n=tile_n,
                m_start=m_start,
                m_w=m_w,
                n_start=nb * tile_n,
                n_w=tile_n,
                k_off=k_off,
                k_rows=k_rows,
            )
    if tail_n:
        _accumulate_tile(
            dout=dout,
            out=out,
            x_tile=x_tile,
            d_tile=d_tile,
            n_stride=n_stride,
            tile_k=tile_k,
            tile_n=tile_n,
            m_start=m_start,
            m_w=m_w,
            n_start=n_tail_start,
            n_w=tail_n,
            k_off=k_off,
            k_rows=k_rows,
        )


@nki.jit()
def dynamic_k_matmul_kernel(x_e, dout, num_rows):
    """Multiply K-major matrices over a runtime-dynamic contraction dimension.

    Args:
        x_e (tensor): ``[K_compile, M]`` operand whose selected rows are transposed.
        dout (tensor): ``[K_compile, N]`` right operand.
        num_rows (tensor): Int32 ``[1, 1]`` count of K rows to contract.

    Returns:
        tensor: ``[M, N]`` product with the ``x_e`` dtype in HBM.

    Raises:
        AssertionError: If the compiled K dimensions differ.

    Note:
        M and N need not be tile-aligned, but N must fit the resident
        zero-initialization buffer budget.
    """
    K_compile, M = x_e.shape  # noqa: N806
    K_compile_, N = dout.shape  # noqa: N806
    assert K_compile == K_compile_

    tile_k, tile_m, tile_n = 128, 128, 512

    # M and N are baked, so a short final tile has a trace-time constant width.
    num_full_m, tail_m = divmod(M, tile_m)
    num_full_n, tail_n = divmod(N, tile_n)
    m_tail_start = num_full_m * tile_m
    n_tail_start = num_full_n * tile_n

    out = nl.ndarray((M, N), x_e.dtype, nl.shared_hbm)

    # Zero-init output; we accumulate into it across K tiles.
    z = nl.ndarray((tile_m, N), x_e.dtype, nl.sbuf)
    nisa.memset(z, 0.0)
    for mi in range(num_full_m):
        nisa.dma_copy(dst=out[mi * tile_m : (mi + 1) * tile_m, :], src=z)
    if tail_m:
        nisa.dma_copy(dst=out[m_tail_start:M, :], src=z[0:tail_m, :])

    num_rows_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=num_rows_sbuf, src=num_rows)
    nt_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nt_sbuf, data=num_rows_sbuf, op0=nl.add, operand0=-1)
    nisa.tensor_scalar(dst=nt_sbuf, data=nt_sbuf, op0=nl.right_shift, operand0=7)
    nt_reg = nisa.register_alloc()
    nisa.register_load(nt_reg, nt_sbuf)

    k_off = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)  # dynamic K-row offset
    nisa.memset(k_off, 0.0)

    x_tile = nl.ndarray((tile_k, tile_m), x_e.dtype, nl.sbuf)
    d_tile = nl.ndarray((tile_k, tile_n), dout.dtype, nl.sbuf)

    def body(_i):
        """Accumulate one dynamic K-tile iteration.

        Args:
            _i (int): Loop iteration index accepted but not used.
        """
        if num_full_m:
            for mb in nl.affine_range(num_full_m):
                _accumulate_row_band(
                    x_e=x_e,
                    dout=dout,
                    out=out,
                    x_tile=x_tile,
                    d_tile=d_tile,
                    m_stride=M,
                    n_stride=N,
                    tile_k=tile_k,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    m_start=mb * tile_m,
                    m_w=tile_m,
                    num_full_n=num_full_n,
                    tail_n=tail_n,
                    n_tail_start=n_tail_start,
                    k_off=k_off,
                )
        if tail_m:
            _accumulate_row_band(
                x_e=x_e,
                dout=dout,
                out=out,
                x_tile=x_tile,
                d_tile=d_tile,
                m_stride=M,
                n_stride=N,
                tile_k=tile_k,
                tile_m=tile_m,
                tile_n=tile_n,
                m_start=m_tail_start,
                m_w=tail_m,
                num_full_n=num_full_n,
                tail_n=tail_n,
                n_tail_start=n_tail_start,
                k_off=k_off,
            )
        nisa.tensor_scalar(k_off, k_off, nl.add, tile_k)

    nl.fori_loop(0, nt_reg, body)

    full_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=full_rows, data=nt_sbuf, op0=nl.multiply, operand0=tile_k)
    tail_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=tail_rows,
        data1=num_rows_sbuf,
        data2=full_rows,
        op=nl.subtract,
    )
    tail_rows_reg = nisa.register_alloc()
    nisa.register_load(dst=tail_rows_reg, src=tail_rows)

    # Final K tile: 1..128 rows at k_off, a runtime count (num_rows is never padded).
    tail_x_tile = nl.ndarray((tile_k, tile_m), x_e.dtype, nl.sbuf)
    tail_d_tile = nl.ndarray((tile_k, tile_n), dout.dtype, nl.sbuf)
    if num_full_m:
        for mb in nl.affine_range(num_full_m):
            _accumulate_row_band(
                x_e=x_e,
                dout=dout,
                out=out,
                x_tile=tail_x_tile,
                d_tile=tail_d_tile,
                m_stride=M,
                n_stride=N,
                tile_k=tile_k,
                tile_m=tile_m,
                tile_n=tile_n,
                m_start=mb * tile_m,
                m_w=tile_m,
                num_full_n=num_full_n,
                tail_n=tail_n,
                n_tail_start=n_tail_start,
                k_off=k_off,
                k_rows=tail_rows_reg,
            )
    if tail_m:
        _accumulate_row_band(
            x_e=x_e,
            dout=dout,
            out=out,
            x_tile=tail_x_tile,
            d_tile=tail_d_tile,
            m_stride=M,
            n_stride=N,
            tile_k=tile_k,
            tile_m=tile_m,
            tile_n=tile_n,
            m_start=m_tail_start,
            m_w=tail_m,
            num_full_n=num_full_n,
            tail_n=tail_n,
            n_tail_start=n_tail_start,
            k_off=k_off,
            k_rows=tail_rows_reg,
        )

    return out

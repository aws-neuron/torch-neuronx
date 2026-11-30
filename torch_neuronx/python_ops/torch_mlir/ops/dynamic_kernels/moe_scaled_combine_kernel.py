"""Fused MoE combine kernels: scale, cast and top-k reduce in one pass over the routed rows.

Forward: ``out[t] = sum_k bf16(fp32(routed[inv[t, k]]) * scale[inv[t, k]])``, summed in fp32 in
slot order and rounded once. Each output row has one writer.

Backward, per routed row ``r`` with token ``t = token_idx[r]``:
``d_routed[r] = bf16(fp32(grad[t]) * scale[r])`` and
``d_scale[r] = sum_d fp32(grad[t, d]) * fp32(routed[r, d])``.

The score gradient uses the summation order of the unfused fp32 last-dim sum, so it is bitwise equal
to it. The kernel sums each ``sum_width`` chunk in order, then adds the chunk sums in order. The
default sum lowering uses ``STATIC_SUM_WIDTH`` chunks and sum_kernel uses ``DYNAMIC_SUM_WIDTH``.
The one exception is the sign of a zero sum of zero products. The default lowering picks it per
shape.

Both are LNC-sharded over rows like combine_gather_reduce_kernel: one loop iteration of program p
owns ``unroll`` consecutive 128-row tiles, and the programs own disjoint rows.
"""

import nki
import nki.isa as nisa
import nki.language as nl

_TILE_M = 128
STATIC_SUM_WIDTH = 512
DYNAMIC_SUM_WIDTH = 1024


def _segments(D, dtype):  # noqa: N803
    dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(dtype), 2)
    tile_d = min(D, 4096 // dtype_bytes)
    starts, widths, off = [], [], 0
    while off < D:
        w = min(tile_d, D - off)
        starts.append(off)
        widths.append(w)
        off += w
    return starts, widths


def pick_unroll(tiles_per_program):
    """Row tiles of one loop iteration: the largest of 4, 2, 1 that divides the program tiles."""
    return next(u for u in (4, 2, 1) if tiles_per_program % u == 0)


@nki.jit()
def scaled_gather_reduce_kernel(routed, scale, inv_idx):
    """Scaled top-k gather-reduce of routed rows.

    Args:
        routed (tensor): ``[N, D]`` routed expert-output rows.
        scale (tensor): ``[N, 1]`` float32 per-row router scores.
        inv_idx (tensor): Int32 ``[T, top_k]`` routed-row indices of each output row.

    Returns:
        tensor: ``[T, D]`` combined rows in the routed dtype.
    """
    T, top_k = inv_idx.shape  # noqa: N806
    _N, D = routed.shape  # noqa: N806
    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)
    unroll = pick_unroll(T // (_TILE_M * num_programs))
    d_starts, d_widths = _segments(D, routed.dtype)
    out = nl.ndarray((T, D), routed.dtype, nl.shared_hbm)
    step = _TILE_M * num_programs * unroll

    def body(i):
        row_step = i * step
        for u in range(unroll):
            row = (program_id * unroll + u) * _TILE_M
            idx_all = nl.ndarray((_TILE_M, top_k), nl.int32, nl.sbuf)
            nisa.dma_copy(
                dst=idx_all[0:_TILE_M, 0:top_k],
                src=inv_idx.ap(
                    pattern=[[top_k, _TILE_M], [1, top_k]],
                    offset=(row + row_step) * top_k,
                ),
            )
            idx_tiles, s_tiles = [], []
            for k in range(top_k):
                idx_tile = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
                nisa.tensor_copy(dst=idx_tile[0:_TILE_M, 0:1], src=idx_all[0:_TILE_M, k : k + 1])
                s_tile = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
                nisa.dma_copy(
                    dst=s_tile[0:_TILE_M, 0:1],
                    src=scale.ap(
                        pattern=[[1, _TILE_M], [1, 1]],
                        offset=0,
                        vector_offset=idx_tile,
                        indirect_dim=0,
                    ),
                )
                idx_tiles.append(idx_tile)
                s_tiles.append(s_tile)
            for seg in range(len(d_starts)):
                ds, dw = d_starts[seg], d_widths[seg]
                acc = nl.ndarray((_TILE_M, dw), nl.float32, nl.sbuf)
                nisa.memset(acc, 0.0)
                for k in range(top_k):
                    g = nl.ndarray((_TILE_M, dw), routed.dtype, nl.sbuf)
                    nisa.dma_copy(
                        dst=g[0:_TILE_M, 0:dw],
                        src=routed.ap(
                            pattern=[[D, _TILE_M], [1, dw]],
                            offset=ds,
                            vector_offset=idx_tiles[k],
                            indirect_dim=0,
                        ),
                    )
                    z = nl.ndarray((_TILE_M, dw), routed.dtype, nl.sbuf)
                    nisa.tensor_scalar(
                        dst=z[0:_TILE_M, 0:dw],
                        data=g[0:_TILE_M, 0:dw],
                        op0=nl.multiply,
                        operand0=s_tiles[k][0:_TILE_M, 0:1],
                        engine=nisa.engine.scalar,
                    )
                    nisa.tensor_tensor(
                        dst=acc[0:_TILE_M, 0:dw],
                        data1=acc[0:_TILE_M, 0:dw],
                        data2=z[0:_TILE_M, 0:dw],
                        op=nl.add,
                    )
                res = nl.ndarray((_TILE_M, dw), routed.dtype, nl.sbuf)
                nisa.tensor_copy(dst=res[0:_TILE_M, 0:dw], src=acc[0:_TILE_M, 0:dw])
                nisa.dma_copy(
                    dst=out.ap(
                        pattern=[[D, _TILE_M], [1, dw]],
                        offset=(row + row_step) * D + ds,
                    ),
                    src=res[0:_TILE_M, 0:dw],
                )

    for i in nl.affine_range(T // step):
        body(i)
    return out


@nki.jit()
def scaled_gather_rowdot_kernel(grad, routed, scale, token_idx, d_scale):
    """Backward of the scaled combine, with the score-gradient order of the default sum lowering.

    See ``_rowdot`` for the arguments.
    """
    return _rowdot(grad, routed, scale, token_idx, d_scale, STATIC_SUM_WIDTH)


@nki.jit()
def scaled_gather_rowdot_w1024_kernel(grad, routed, scale, token_idx, d_scale):
    """Backward of the scaled combine, with the score-gradient order of sum_kernel.

    See ``_rowdot`` for the arguments.
    """
    return _rowdot(grad, routed, scale, token_idx, d_scale, DYNAMIC_SUM_WIDTH)


def _rowdot(grad, routed, scale, token_idx, d_scale, sum_width):
    """Backward of the scaled combine for each routed row.

    Args:
        grad (tensor): ``[T, D]`` gradient of the combined output.
        routed (tensor): ``[N, D]`` routed expert-output rows saved by the forward.
        scale (tensor): ``[N, 1]`` float32 per-row router scores.
        token_idx (tensor): Int32 ``[N, 2]`` view of the int64 token index (column 0 = low word).
        d_scale (tensor): ``[N, 1]`` float32 score gradient, written in place.
        sum_width (int): Chunk width of the score-gradient sum.

    Returns:
        tensor: ``[N, D]`` routed-row gradient in the grad dtype.
    """
    N, D = routed.shape  # noqa: N806
    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)
    unroll = pick_unroll(N // (_TILE_M * num_programs))
    d_starts, d_widths = _segments(D, routed.dtype)
    nseg = len(d_starts)
    nchunk = -(-D // sum_width)
    d_routed = nl.ndarray((N, D), grad.dtype, nl.shared_hbm)
    step = _TILE_M * num_programs * unroll

    def body(i):
        row_step = i * step
        rows = [(program_id * unroll + u) * _TILE_M for u in range(unroll)]
        idx_t, s_t, g_t, y_t = [], [], [], []
        for u in range(unroll):
            idx_tile = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
            nisa.dma_copy(
                dst=idx_tile[0:_TILE_M, 0:1],
                src=token_idx.ap(
                    pattern=[[2, _TILE_M], [1, 1]],
                    offset=(rows[u] + row_step) * 2,
                ),
            )
            s_tile = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
            nisa.dma_copy(
                dst=s_tile[0:_TILE_M, 0:1],
                src=scale.ap(
                    pattern=[[1, _TILE_M], [1, 1]],
                    offset=rows[u] + row_step,
                ),
            )
            idx_t.append(idx_tile)
            s_t.append(s_tile)
        for u in range(unroll):
            for seg in range(nseg):
                ds, dw = d_starts[seg], d_widths[seg]
                g = nl.ndarray((_TILE_M, dw), grad.dtype, nl.sbuf)
                nisa.dma_copy(
                    dst=g[0:_TILE_M, 0:dw],
                    src=grad.ap(
                        pattern=[[D, _TILE_M], [1, dw]],
                        offset=ds,
                        vector_offset=idx_t[u],
                        indirect_dim=0,
                    ),
                )
                y = nl.ndarray((_TILE_M, dw), routed.dtype, nl.sbuf)
                nisa.dma_copy(
                    dst=y[0:_TILE_M, 0:dw],
                    src=routed.ap(
                        pattern=[[D, _TILE_M], [1, dw]],
                        offset=(rows[u] + row_step) * D + ds,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
                g_t.append(g)
                y_t.append(y)
        for u in range(unroll):
            parts = nl.ndarray((_TILE_M, nchunk), nl.float32, nl.sbuf)
            for seg in range(nseg):
                ds, dw = d_starts[seg], d_widths[seg]
                g, y = g_t[u * nseg + seg], y_t[u * nseg + seg]
                dy = nl.ndarray((_TILE_M, dw), grad.dtype, nl.sbuf)
                nisa.tensor_scalar(
                    dst=dy[0:_TILE_M, 0:dw],
                    data=g[0:_TILE_M, 0:dw],
                    op0=nl.multiply,
                    operand0=s_t[u][0:_TILE_M, 0:1],
                    engine=nisa.engine.scalar,
                )
                nisa.dma_copy(
                    dst=d_routed.ap(
                        pattern=[[D, _TILE_M], [1, dw]],
                        offset=(rows[u] + row_step) * D + ds,
                    ),
                    src=dy[0:_TILE_M, 0:dw],
                    dge_mode=nisa.dge_mode.hwdge,
                )
                prod = nl.ndarray((_TILE_M, dw), nl.float32, nl.sbuf)
                nisa.tensor_tensor(
                    dst=prod[0:_TILE_M, 0:dw],
                    data1=g[0:_TILE_M, 0:dw],
                    data2=y[0:_TILE_M, 0:dw],
                    op=nl.multiply,
                )
                # The segment holds whole chunks: segment starts are multiples of sum_width.
                first = ds // sum_width
                full = dw // sum_width
                if full:
                    nisa.tensor_reduce(
                        dst=parts.ap([[nchunk, _TILE_M], [1, full]], first),
                        op=nl.add,
                        data=prod.ap([[dw, _TILE_M], [sum_width, full], [1, sum_width]]),
                        axis=2,
                    )
                if dw % sum_width:
                    k = first + full
                    nisa.tensor_reduce(
                        dst=parts[0:_TILE_M, k : k + 1],
                        data=prod[0:_TILE_M, full * sum_width : dw],
                        op=nl.add,
                        axis=[1],
                    )
            dot = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
            nisa.tensor_reduce(
                dst=dot[0:_TILE_M, 0:1], data=parts[0:_TILE_M, 0:nchunk], op=nl.add, axis=[1]
            )
            if sum_width == DYNAMIC_SUM_WIDTH:
                # sum_kernel starts from a zeroed accumulator, which turns a -0 row sum into +0.
                nisa.tensor_scalar(dst=dot, data=dot, op0=nl.add, operand0=0.0)
            nisa.dma_copy(
                dst=d_scale.ap(
                    pattern=[[1, _TILE_M], [1, 1]],
                    offset=rows[u] + row_step,
                ),
                src=dot[0:_TILE_M, 0:1],
            )

    for i in nl.affine_range(N // step):
        body(i)
    return d_routed

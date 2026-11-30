"""Row gather-reduce: out_buffer[t,:] += sum_{k<top_k} routed[inv_idx[t,k], :].

Conflict-free replacement for a many-to-one row scatter-add. Each output row is produced
by exactly one tile (gather its top_k source rows, sum in an fp32 accumulator, add into
the buffer, write once). There is no shared-target read-modify-write, so duplicate
targets cannot race.

LNC-sharded over the row dim like add_kernel. One loop iteration of program p owns
at most _UNROLL consecutive row tiles, and the programs own disjoint rows. top_k and D are
static; num_t_tiles is the iteration count of each program.
"""

import nki
import nki.isa as nisa
import nki.language as nl

_TILE_M = 128
# Independent row tiles in one loop iteration let the DMAs of one tile overlap another.
_UNROLL = 4


def unroll_for(rows_per_program):
    """Row tiles of one loop iteration for a program that owns rows_per_program rows."""
    return max(1, min(_UNROLL, -(-rows_per_program // _TILE_M)))


def row_layout(num_rows, programs):
    """Return ``(padded_rows, num_t_tiles)`` for ``num_rows`` output rows on ``programs`` cores."""
    rows = _TILE_M * programs * unroll_for(-(-num_rows // programs))
    padded = -(-num_rows // rows) * rows
    return padded, padded // rows


@nki.jit()
def combine_gather_reduce_kernel(routed, inv_idx, out_buffer, num_t_tiles):
    """Accumulate gathered source rows into a destination buffer.

    Args:
        routed (tensor): Source rows with shape ``[N, D]``.
        inv_idx (tensor): Int32 source-row indices with shape ``[T, top_k]``.
        out_buffer (tensor): ``[T, D]`` destination modified in place.
        num_t_tiles (tensor): Int32 ``[1, 1]`` loop iteration count per program.

    Returns:
        tensor: The updated ``out_buffer``.

    Note:
        Each row adds the sum of its gathered rows using a float32 accumulator.
    """
    return _gather_reduce_rows(routed, inv_idx, out_buffer, num_t_tiles, accumulate=True)


@nki.jit()
def gather_reduce_kernel(routed, inv_idx, num_t_tiles):
    """Sum the gathered source rows of each destination row into a new output.

    Args:
        routed (tensor): Source rows with shape ``[N, D]``.
        inv_idx (tensor): Int32 source-row indices with shape ``[T, top_k]``.
        num_t_tiles (tensor): Int32 ``[1, 1]`` loop iteration count per program.

    Returns:
        tensor: ``[T, D]`` rows in the dtype of ``routed``.

    Note:
        The kernel owns its output, so a compiled graph has no aliased operand to merge.
    """
    out = nl.ndarray((inv_idx.shape[0], routed.shape[1]), routed.dtype, buffer=nl.shared_hbm)
    return _gather_reduce_rows(routed, inv_idx, out, num_t_tiles, accumulate=False)


def _gather_reduce_rows(routed, inv_idx, out_buffer, num_t_tiles, accumulate):
    """Write the gathered row sums to ``out_buffer``, or add them to it if ``accumulate``."""
    T, top_k = inv_idx.shape  # noqa: N806
    _N, D = routed.shape  # noqa: N806

    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)
    unroll = unroll_for(T // num_programs)

    _dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(routed.dtype), 2)
    tile_d = min(D, 4096 // _dtype_bytes)
    d_starts, d_widths, _off = [], [], 0
    while _off < D:
        w = min(tile_d, D - _off)
        d_starts.append(_off)
        d_widths.append(w)
        _off += w

    nt_sb = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nt_sb, src=num_t_tiles[0])
    nt_reg = nisa.register_alloc()
    nisa.register_load(nt_reg, nt_sb)

    # Row advance of each loop iteration, used as a dim-0 scalar_offset.
    row_step = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.memset(row_step, 0.0)

    def body(_i):
        """Process the row tiles of one loop iteration.

        Args:
            _i (int): Unused loop iteration index.
        """
        for u in range(unroll):
            row = (program_id * unroll + u) * _TILE_M
            idx_all = nl.ndarray((_TILE_M, top_k), nl.int32, nl.sbuf)
            nisa.dma_copy(
                dst=idx_all[0:_TILE_M, 0:top_k],
                src=inv_idx.ap(
                    pattern=[[top_k, _TILE_M], [1, top_k]],
                    offset=row * top_k,
                    scalar_offset=row_step,
                    indirect_dim=0,
                ),
            )
            for seg in range(len(d_starts)):
                ds, dw = d_starts[seg], d_widths[seg]
                acc = nl.ndarray((_TILE_M, dw), nl.float32, nl.sbuf)
                nisa.memset(acc, -0.0)
                for k in range(top_k):
                    idx_tile = nl.ndarray((_TILE_M, 1), nl.int32, nl.sbuf)
                    nisa.tensor_copy(
                        dst=idx_tile[0:_TILE_M, 0:1], src=idx_all[0:_TILE_M, k : k + 1]
                    )
                    g = nl.ndarray((_TILE_M, dw), routed.dtype, nl.sbuf)
                    nisa.dma_copy(
                        dst=g[0:_TILE_M, 0:dw],
                        src=routed.ap(
                            pattern=[[D, _TILE_M], [1, dw]],
                            offset=ds,
                            vector_offset=idx_tile,
                            indirect_dim=0,
                        ),
                    )
                    nisa.tensor_tensor(
                        dst=acc[0:_TILE_M, 0:dw],
                        data1=acc[0:_TILE_M, 0:dw],
                        data2=g[0:_TILE_M, 0:dw],
                        op=nl.add,
                    )
                out_ap = {
                    "pattern": [[D, _TILE_M], [1, dw]],
                    "offset": row * D + ds,
                    "scalar_offset": row_step,
                    "indirect_dim": 0,
                }
                res = nl.ndarray((_TILE_M, dw), out_buffer.dtype, nl.sbuf)
                if accumulate:
                    cur = nl.ndarray((_TILE_M, dw), out_buffer.dtype, nl.sbuf)
                    nisa.dma_copy(dst=cur[0:_TILE_M, 0:dw], src=out_buffer.ap(**out_ap))
                    nisa.tensor_tensor(
                        dst=res[0:_TILE_M, 0:dw],
                        data1=cur[0:_TILE_M, 0:dw],
                        data2=acc[0:_TILE_M, 0:dw],
                        op=nl.add,
                    )
                else:
                    nisa.tensor_copy(dst=res[0:_TILE_M, 0:dw], src=acc[0:_TILE_M, 0:dw])
                nisa.dma_copy(dst=out_buffer.ap(**out_ap), src=res[0:_TILE_M, 0:dw])
        nisa.tensor_scalar(row_step, row_step, nl.add, _TILE_M * num_programs * unroll)

    nl.fori_loop(0, nt_reg, body)
    return out_buffer

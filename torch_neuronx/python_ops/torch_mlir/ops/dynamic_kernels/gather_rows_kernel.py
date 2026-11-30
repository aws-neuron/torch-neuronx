"""Row gather with a runtime row count: out[i, :] = source[index[i], :] for i in [0, n).

An int64 index arrives as its [lo, hi] int32 view, and the index DMA reads only the low word.
Each program gathers an equal window in one loop, because each loop entry costs a fence. The
last trip moves back to end at the window end, and writes some rows again with the same values.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .adapter_utils import _ROW_GATHER_CHUNKS
from .kernel_utils import _TILE_M


def _gather_chunks(u, m, rows, source, index, idx_w, result, hidden):
    """Gather ``u`` chunks of ``128 * m`` rows that start at the runtime ``rows``.

    NKI rejects calls to nested functions, so this is module-level. The loads and gathers go out
    before the stores, so the DMAs of the chunks overlap.
    """
    idx_tiles = []
    for c in range(u):
        idx_tile = nl.ndarray((_TILE_M, m), nl.int32, nl.sbuf)
        # idx_tile[p, j] = index[row + 128 * j + p]. The gather reads the tile column-major, so
        # the output rows stay in index order.
        nisa.dma_copy(
            dst=idx_tile[0:_TILE_M, 0:m],
            src=index.ap(
                pattern=[[idx_w, _TILE_M], [_TILE_M * idx_w, m]],
                offset=0,
                scalar_offset=rows[c],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        idx_tiles.append(idx_tile)

    data_tiles = []
    for c in range(u):
        data = nl.ndarray((_TILE_M, m * hidden), source.dtype, nl.sbuf)
        nisa.dma_copy(
            dst=data[0:_TILE_M, 0 : m * hidden],
            src=source.ap(
                pattern=[[hidden, _TILE_M * m], [1, hidden]],
                offset=0,
                vector_offset=idx_tiles[c],
                indirect_dim=0,
            ),
        )
        data_tiles.append(data)

    for c in range(u):
        # Partition p holds the m contiguous output rows that start at row + p * m.
        nisa.dma_copy(
            dst=result.ap(
                pattern=[[m * hidden, _TILE_M], [1, m * hidden]],
                offset=0,
                scalar_offset=rows[c],
                indirect_dim=0,
            ),
            src=data_tiles[c][0:_TILE_M, 0 : m * hidden],
            dge_mode=nisa.dge_mode.hwdge,
        )


@nki.jit()
def gather_rows_kernel(source, index, ctrl):
    """Gather ``n`` source rows selected by a runtime-length index.

    Args:
        source (tensor): ``[t_static, hidden]`` rows to gather from, in HBM.
        index (tensor): Int32 ``[128 * m, w]`` at trace time and ``[n, w]`` at run time.
            ``w == 2`` is the ``[lo, hi]`` view of an int64 index.
        ctrl (tensor): Int32 ``[programs, 4]``: the trip count, first row, rows per trip and
            last-trip shift of each program window.

    Returns:
        tensor: ``[128 * m, hidden]`` at trace time. The runtime binds the ``[n, hidden]`` output.
    """
    _t_static, hidden = source.shape
    n_static, idx_w = index.shape
    m = n_static // _TILE_M
    chunk_rows = _TILE_M * m

    result = nl.ndarray((n_static, hidden), source.dtype, nl.shared_hbm)

    prog_id = nl.program_id(axis=0)
    ctrl_sbuf = nl.ndarray((1, 4), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ctrl_sbuf, src=ctrl[prog_id : prog_id + 1, 0:4])
    trips = nisa.scalar_load(ctrl_sbuf.ap([[4, 1], [1, 1]], 0))
    first_row = nisa.scalar_load(ctrl_sbuf.ap([[4, 1], [1, 1]], 1))
    trip_rows = nisa.scalar_load(ctrl_sbuf.ap([[4, 1], [1, 1]], 2))
    last_shift = nisa.scalar_load(ctrl_sbuf.ap([[4, 1], [1, 1]], 3))
    # The second chunk ends at the trip end, so the chunks overlap in a window under two chunks.
    second = trip_rows - chunk_rows

    def body(i):
        # (i + 1) // trips is 1 only in the last trip, which moves back to end at the window end.
        base = first_row + i * trip_rows - ((i + 1) // trips) * last_shift
        rows = [base, base + second]
        _gather_chunks(_ROW_GATHER_CHUNKS, m, rows, source, index, idx_w, result, hidden)

    nl.fori_loop(0, trips, body)
    return result

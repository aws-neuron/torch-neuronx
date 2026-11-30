"""clamp / compare-with-scalar on one lane of a flat stream of pairs: out[i] = op(x[2i + lane]).

The input is the contiguous block that holds the view, ``[2n, 1]``. Each tile burst-loads
``[128, 2w]`` contiguous elements, the engine reads every second element on chip, and the
``[128, w]`` result is burst-stored.

The NEFF is traced at ``n = 128 * width``, so ``width`` is baked and ``n`` is a runtime value. One
loop trip moves ``UNROLL`` tiles, because each trip pays a fixed loop cost. A second loop moves the
remaining whole tiles one by one, and one last tile is aligned back to ``n - 128 * width``. The
scalars are runtime values too, so one NEFF serves every length above the tier and every scalar.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .kernel_utils import _DTYPE_BYTES, _TILE_BYTES, _TILE_M

UNROLL = 8

_ALU = {
    "lt": nl.less,
    "gt": nl.greater,
    "le": nl.less_equal,
    "ge": nl.greater_equal,
    "max": nl.maximum,
    "min": nl.minimum,
}


def _apply(dst, src, op0, op1, thr):
    if not op1:
        nisa.tensor_scalar(dst=dst, data=src, op0=_ALU[op0], operand0=thr[0])
    else:
        nisa.tensor_scalar(
            dst=dst, data=src, op0=_ALU[op0], operand0=thr[0], op1=_ALU[op1], operand1=thr[1]
        )


def _lane_tiles(pairs, result, width, segs, in_offs, out_offs, lane, op0, op1, thr):
    """Move one tile for each (input offset, output offset) pair: all loads, then all stores."""
    loaded = []
    for in_off in in_offs:
        tiles = []
        for start, w in segs:
            pk = nl.ndarray((_TILE_M, 2 * w), pairs.dtype, nl.sbuf)
            nisa.dma_copy(
                dst=pk,
                src=pairs.ap(
                    pattern=[[2 * width, _TILE_M], [1, 2 * w]],
                    offset=2 * start,
                    scalar_offset=in_off,
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
            tiles.append(pk)
        loaded.append(tiles)
    for out_off, tiles in zip(out_offs, loaded, strict=True):
        for (start, w), pk in zip(segs, tiles, strict=True):
            res = nl.ndarray((_TILE_M, w), result.dtype, nl.sbuf)
            _apply(res, pk[0:_TILE_M, lane : 2 * w : 2], op0, op1, thr)
            nisa.dma_copy(
                dst=result.ap(
                    pattern=[[width, _TILE_M], [1, w]],
                    offset=start,
                    scalar_offset=out_off,
                    indirect_dim=0,
                ),
                src=res,
                dge_mode=nisa.dge_mode.hwdge,
            )


@nki.jit
def lane_elementwise_kernel(pairs, scalars, meta, lane, op0, op1, out_bool):
    """Return ``op1(op0(x, scalar0), scalar1)`` of lane ``lane`` of each element pair.

    Args:
        pairs (nl.ndarray): Flat ``[2n, 1]`` element pairs, traced at ``n = 128 * width``.
        scalars (nl.ndarray): ``[128, 2]`` fp32 replication of the two runtime scalars.
        meta (nl.ndarray): Int32 ``[4, 1]``: the trips of ``UNROLL`` tiles, the remaining whole
            tiles, the output offset ``n - 128 * width`` of the last tile, and its input offset.
        lane (int): Element of each pair to read, 0 or 1.
        op0 (str): First ALU op name, a key of ``_ALU``.
        op1 (str): Second ALU op name, or ``""`` for none.
        out_bool (bool): Write a bool mask instead of the input dtype.

    Returns:
        nl.ndarray: Flat ``[n, 1]`` result.
    """
    n_static = pairs.shape[0] // 2
    width = n_static // _TILE_M
    result = nl.ndarray(
        (n_static, 1), dtype=nl.bool_ if out_bool else pairs.dtype, buffer=nl.shared_hbm
    )

    # Each program takes one part of every tile, so all programs run the same trip count.
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    assert width % num_progs == 0, f"width {width} must divide by {num_progs} programs"
    span = width // num_progs
    base = prog_id * span
    seg = max(1, _TILE_BYTES // (2 * _DTYPE_BYTES.get(pairs.dtype, 2)))
    segs = [(base + s, min(seg, span - s)) for s in range(0, span, seg)]

    # tensor_scalar takes a per-partition operand, so each scalar is a [128, 1] column.
    sc = nl.ndarray((_TILE_M, 2), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sc, src=scalars)
    thr = []
    for k in range(2):
        col = nl.ndarray((_TILE_M, 1), nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=col, src=sc[0:_TILE_M, k : k + 1])
        thr.append(col)

    regs = []
    for k in range(2):
        count = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=count, src=meta[k])
        reg = nisa.register_alloc()
        nisa.register_load(reg, count)
        regs.append(reg)
    tail_out = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tail_out, src=meta[2])
    tail_in = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tail_in, src=meta[3])

    tile_out = _TILE_M * width
    out_offs, in_offs = [], []
    for _slot in range(UNROLL):
        out_offs.append(nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf))
        in_offs.append(nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf))
    nisa.memset(out_offs[0], 0.0)
    nisa.memset(in_offs[0], 0.0)

    def body_unrolled(_i):
        for slot in range(1, UNROLL):
            nisa.tensor_scalar(out_offs[slot], out_offs[0], nl.add, slot * tile_out)
            nisa.tensor_scalar(in_offs[slot], in_offs[0], nl.add, 2 * slot * tile_out)
        _lane_tiles(pairs, result, width, segs, in_offs, out_offs, lane, op0, op1, thr)
        nisa.tensor_scalar(out_offs[0], out_offs[0], nl.add, UNROLL * tile_out)
        nisa.tensor_scalar(in_offs[0], in_offs[0], nl.add, 2 * UNROLL * tile_out)

    def body_single(_i):
        _lane_tiles(pairs, result, width, segs, in_offs[:1], out_offs[:1], lane, op0, op1, thr)
        nisa.tensor_scalar(out_offs[0], out_offs[0], nl.add, tile_out)
        nisa.tensor_scalar(in_offs[0], in_offs[0], nl.add, 2 * tile_out)

    nl.fori_loop(0, regs[0], body_unrolled)
    nl.fori_loop(0, regs[1], body_single)

    _lane_tiles(pairs, result, width, segs, [tail_in], [tail_out], lane, op0, op1, thr)
    return result

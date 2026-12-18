"""Fused AdamW kernel for parameters of any element count.

A fixed set of NEFFs serves every parameter list: one for each dtype, size tier
(see ``trace_numel``) and slot count. Each LNC program updates one contiguous half
of a parameter, in place, so the programs never touch the same element. For an odd
element count the halves differ by one element. A one-element parameter has its own
NEFF: both programs update the element, with a core barrier between loads and stores.

* Loop tier (half > ``_STATIC_TILES`` [128, width] tiles): full tiles in unrolled
  fori_loops, then one tail tile that ends at the end of the half. The kernel loads
  and updates the tail before the loops and stores it after. The loops drain the
  engines, so the tail reads the original values.
* Static tiers (half of 3 to ``_STATIC_TILES`` tiles): the same tiles with no loop, so
  the DMAs of one tile overlap the compute of others. Each tile count has its own NEFF.
* Other tiers: ``h`` is the power of two with h < half <= 2h. Two static tiles of
  ``h`` elements cover the half: one at its start and one at its end. Both sit in
  one SBUF tile, so every update instruction waits for both loads. There is no
  loop and no runtime DMA count.

An element in an overlap gets the same value from both tiles. The runtime ``ctrl``
rows hold the trip counts and offsets (see ``fused_adamw_ctrl``).
"""

import linecache

import nki.isa as nisa
import nki.language as nl

_TILE_P = 128
# Loop-tier tile offsets go past 2**24, where fp32 math rounds odd int32 values. The GpSimd
# Engine copies an int32 tile and adds an integer scalar to it in 32-bit integer math.
_INT = nisa.engine.gpsimd
# Free-dim elements per partition of one tile, per dtype name. 8 KiB per operand. fp16
# operands are fp32 in SBUF (see ``_tiles``), so fp16 tiles have the fp32 width.
_WIDTH = {"float32": 2048, "bfloat16": 4096, "float16": 2048}
# Full tiles per update call. A bf16 tile set with its 16 KiB fp32 scratch is 48 KiB per
# partition, so three sets and the tail tile would fill SBUF. A wide loop trip updates two
# groups; the second group reuses the SBUF of the first.
_UNROLL = {"float32": 3, "bfloat16": 2, "float16": 3}
_NAMES = {nl.float32: "float32", nl.bfloat16: "bfloat16", nl.float16: "float16"}
# fp16 keeps the intermediates in fp32: its range is too small for g^2 and the reciprocal.
# bf16 does too: a bf16 (1 - beta1) * grad loses up to 2**-9 of itself, which is a large
# part of exp_avg when beta1 * exp_avg cancels it.
_FP32_SCRATCH = ("float16", "bfloat16")
_MAX_PROGRAMS = 2

# ctrl layout (int32, [K, CTRL_LEN]). Offsets count elements of the flat tensor.
_WIDE_TRIPS, _MID_TRIPS, _ONE_TRIPS = range(3)
_BASE = 3  # + program id: start of the program's half
_TAIL = _BASE + _MAX_PROGRAMS  # + program id: start of the tail tile
CTRL_LEN = _TAIL + _MAX_PROGRAMS

# hyper layout (fp32, [1, HYPER_LEN]).
_LR, _BETA1, _BETA2, _ONE_MINUS_BETA1, _ONE_MINUS_BETA2, _EPS, _DECAY = range(7)
HYPER_LEN = 7

# A half of more than two and up to this many tiles has a NEFF for its tile count, with no loop.
_STATIC_TILES = 8

# Rows of the bias-correction table (steps 1 to BIAS_ROWS). Later steps read the last row.
BIAS_ROWS = 1 << 16


def _tile_elems(dtype):
    """Elements in one [128, width] tile of the tile tier for a dtype name."""
    return _TILE_P * _WIDTH[dtype]


def _tier(half, dtype):
    """Per-program tier: the power of two h with h < half <= 2h, a static tier, or the loop tier.

    Up to two tiles, the half is two static tiles of h elements. The strict lower bound
    makes a power-of-two half two adjacent tiles, not one tile twice. Up to ``_STATIC_TILES``
    tiles, the static tier of n tiles ((n - 1) * tile < half <= n * tile) is
    (n - 1) * tile + 1. Above that, the loop tier is 2 * tile. A traced size must not exceed
    the smallest half it serves.
    """
    tile = _tile_elems(dtype)
    if half > _STATIC_TILES * tile:
        return 2 * tile
    if half > 2 * tile:
        return (half - 1) // tile * tile + 1
    return 1 << max(0, (half - 1).bit_length() - 1)


def _halves(numel, num_programs):
    """Per-program element counts. They differ by at most one element."""
    return [(numel + num_programs - 1 - p) // num_programs for p in range(num_programs)]


def trace_numel(numel, dtype, num_programs):
    """Return the traced element count of the NEFF that serves ``numel`` elements.

    The runtime rejects a tensor below the traced size, and the compiler checks
    static patterns against it. So there is one NEFF for each size tier. The tier comes
    from the larger half. A one-element tensor has its own NEFF (traced size 1), in which
    both programs update the same element.

    A static tier of n tiles is (n - 1) * tile + 1 elements per program, but a smaller half
    can be (n - 1) * tile. So a static tier traces ``num_programs - 1`` elements fewer, and the
    kernel rounds the per-program size up (see ``_traced_tier``).
    """
    if numel < num_programs:
        return numel
    tier = _tier(max(_halves(numel, num_programs)), dtype)
    if tier > 2 * _tile_elems(dtype):
        return num_programs * tier - (num_programs - 1)
    return num_programs * tier


def _traced_tier(traced, num_programs):
    """Per-program tier of a traced size of ``num_programs`` or more elements."""
    return -(-traced // num_programs)


def fused_adamw_ctrl(numel, dtype, num_programs, padding=False):
    """Return the ``ctrl`` row that makes the kernel update ``numel`` elements.

    A ``padding`` row for a scratch buffer of one tier skips the tile loop: the tail
    covers the buffer.
    """
    ctrl = [0] * CTRL_LEN
    if numel < num_programs:
        return ctrl  # each program updates element 0
    halves = _halves(numel, num_programs)
    tier = _tier(max(halves), dtype)
    tile = tier
    if tier == 2 * _tile_elems(dtype):
        tile = tier // 2
        if not padding:
            # The tail covers the last tile, so the loop covers [0, half - tile) or more.
            # Both programs need the same trip count, from the larger half. It never passes
            # the smaller half: (max - 1) // tile * tile <= max - 1 <= min.
            u = _UNROLL[dtype]
            ctrl[_WIDE_TRIPS], rest = divmod((max(halves) - 1) // tile, 2 * u)
            ctrl[_MID_TRIPS], ctrl[_ONE_TRIPS] = divmod(rest, u)
    elif tier > 2 * _tile_elems(dtype):
        tile = _tile_elems(dtype)
    base = 0
    for p in range(num_programs):
        ctrl[_BASE + p] = base
        ctrl[_TAIL + p] = base + halves[p] - tile
        base += halves[p]
    return ctrl


def padding_numel(traced, dtype, num_programs):
    """Return the element count of a padding buffer for the tier of ``traced``.

    It is the smallest count of that tier. A half of exactly the traced size maps to the tier
    below (see ``trace_numel``), so each half gets one more element. The loop tier starts above
    the static tiers.
    """
    if traced < num_programs:
        return traced
    half = _traced_tier(traced, num_programs)
    if half == 2 * _tile_elems(dtype):
        half = _STATIC_TILES * _tile_elems(dtype)
    return num_programs * (half + 1)


def _layout(tier):
    """(rows, cols) of one tier tile: rows on partitions, contiguous cols per row."""
    return (_TILE_P, tier // _TILE_P) if tier >= _TILE_P else (tier, 1)


def _adamw_update_fp32(tile_sets, cs):
    """Update fp32 SBUF tiles in place in the op order of the default lowering.

    The order is that of nkilib ``_adam_tile_compute``, so exp_avg and exp_avg_sq are
    bit-identical to the default lowering. The first moment is its lerp form for beta1 > 0.5
    (the adapter declines a smaller beta1). The sqrt runs on ScalarE. On NeuronCore-v4 the
    reciprocal also runs on ScalarE, so only the parameter changes, by a few fp32 ulp: the GpSimd
    sqrt and the Vector Engine reciprocal of the default lowering take much more time there. On
    NeuronCore-v3 the default lowering also uses the ScalarE sqrt, and the reciprocal runs on the
    Vector Engine, so the results are bit-identical. There the ScalarE reciprocal, 15 to 25 ulp
    off, changes the training results too much. The ScalarE square gives the same bits as the
    Vector multiply g * g and takes that work off the Vector Engine.
    """
    for k in range(len(tile_sets)):
        p, g, m, v, t = tile_sets[k]
        nisa.tensor_tensor(dst=t, data1=g, data2=m, op=nl.subtract)
        nisa.scalar_tensor_tensor(
            dst=m, data=t, op0=nl.multiply, operand0=cs[k][2], op1=nl.add, operand1=m
        )
        nisa.tensor_scalar(
            dst=t, data=v, op0=nl.multiply, operand0=cs[k][1], engine=nisa.scalar_engine
        )
        nisa.activation(dst=g, op=nl.square, data=g)
        nisa.scalar_tensor_tensor(
            dst=v, data=g, op0=nl.multiply, operand0=cs[k][3], op1=nl.add, operand1=t
        )
    for k in range(len(tile_sets)):
        v, t = tile_sets[k][3], tile_sets[k][4]
        nisa.activation(dst=t, op=nl.sqrt, data=v)
    for k in range(len(tile_sets)):
        t = tile_sets[k][4]
        nisa.tensor_scalar(
            dst=t,
            data=t,
            op0=nl.multiply,
            operand0=cs[k][7],
            op1=nl.add,
            operand1=cs[k][4],
            engine=nisa.scalar_engine,
        )
        if nisa.get_nc_version() >= nisa.nc_version.gen4:
            nisa.activation(dst=t, op=nl.reciprocal, data=t)
        else:
            nisa.reciprocal(dst=t, data=t)
    for k in range(len(tile_sets)):
        p, g, m, v, t = tile_sets[k]
        nisa.tensor_tensor(dst=g, data1=m, data2=t, op=nl.multiply)
        nisa.tensor_scalar(
            dst=g, data=g, op0=nl.multiply, operand0=cs[k][6], engine=nisa.scalar_engine
        )
        nisa.scalar_tensor_tensor(
            dst=p, data=p, op0=nl.multiply, operand0=cs[k][5], op1=nl.subtract, operand1=g
        )


def _adamw_update(tile_sets, c, order_activations=False):
    """Update SBUF tiles in place.

    Each tile set is (param, grad, exp_avg, exp_avg_sq, scratch). ``c`` is one list of
    [rows, 1] coefficient columns, or one such list per tile set. Each instruction runs
    over all sets before the next one: a change of ScalarE activation function reloads
    its table, so sqrt and reciprocal each load once for the whole batch. fp32 tiles (fp32
    and fp16 operands) use ``_adamw_update_fp32``. bf16 state keeps its intermediates in the
    fp32 scratch.
    """
    cs = c if isinstance(c[0], list | tuple) else [c] * len(tile_sets)
    # Coefficient indices: beta1, beta2, omb1, omb2, eps, decay, step_size, inv_bc2_sqrt.
    if tile_sets[0][3].dtype == tile_sets[0][4].dtype:
        _adamw_update_fp32(tile_sets, cs)
        return
    for k in range(len(tile_sets)):
        p, g, m, v, t = tile_sets[k]
        nisa.tensor_scalar(
            dst=t, data=g, op0=nl.multiply, operand0=cs[k][2], engine=nisa.scalar_engine
        )
        nisa.scalar_tensor_tensor(
            dst=m, data=m, op0=nl.multiply, operand0=cs[k][0], op1=nl.add, operand1=t
        )
        nisa.scalar_tensor_tensor(
            dst=t, data=g, op0=nl.multiply, operand0=cs[k][3], op1=nl.multiply, operand1=g
        )
        # The new exp_avg_sq stays in the fp32 scratch for the sqrt and is rounded once to the
        # storage dtype. A rounding before the sqrt loses small values.
        nisa.scalar_tensor_tensor(
            dst=t, data=v, op0=nl.multiply, operand0=cs[k][1], op1=nl.add, operand1=t
        )
        nisa.tensor_copy(dst=v, src=t)
    sqrts = []
    for k in range(len(tile_sets)):
        t = tile_sets[k][4]
        sqrts.append(nisa.activation(dst=t, op=nl.sqrt, data=t))
    # The scheduler can interleave the two functions, and each change of function reloads the
    # ScalarE table. With ``order_activations``, every reciprocal comes after the last sqrt.
    # The loop tiers leave the order to the scheduler, which overlaps ScalarE with the next tiles.
    for k in range(len(tile_sets)):
        t = tile_sets[k][4]
        # 1 / (sqrt(v) * inv_bc2_sqrt + eps)
        rec = nisa.activation(dst=t, op=nl.reciprocal, data=t, scale=cs[k][7], bias=cs[k][4])
        if order_activations:
            rec.depends_on(sqrts[-1], kind=nisa.dependency.schedule)
    for k in range(len(tile_sets)):
        p, g, m, v, t = tile_sets[k]
        nisa.scalar_tensor_tensor(
            dst=t, data=m, op0=nl.multiply, operand0=cs[k][6], op1=nl.multiply, operand1=t
        )
        nisa.scalar_tensor_tensor(
            dst=p, data=p, op0=nl.multiply, operand0=cs[k][5], op1=nl.subtract, operand1=t
        )


def _load(tiles, srcs, rows, width, offset, col=0, sb_width=None, engine=nisa.engine.unknown):
    """DMA ``rows`` rows of ``width`` elements per operand into partitions [0, rows).

    ``offset`` is a runtime element offset (an NkiScalar, or a 1x1 SBUF tensor that each
    DMA reads again). The rows land at column ``col`` of tiles that are ``sb_width`` wide.
    """
    sb_width = sb_width or width
    for i in range(len(srcs)):
        nisa.dma_copy(
            dst=tiles[i].ap(pattern=[[sb_width, rows], [1, width]], offset=col),
            src=srcs[i].ap(
                pattern=[[width, rows], [1, width]], scalar_offset=offset, indirect_dim=0
            ),
            dge_mode=nisa.dge_mode.hwdge,
            engine=engine,
        )


def _store(dsts, tiles, rows, width, offset, col=0, sb_width=None, engine=nisa.engine.unknown):
    """Store the param, exp_avg and exp_avg_sq tiles. See ``_load``."""
    sb_width = sb_width or width
    instrs = []
    for i in range(len(dsts)):
        instr = nisa.dma_copy(
            dst=dsts[i].ap(
                pattern=[[width, rows], [1, width]], scalar_offset=offset, indirect_dim=0
            ),
            src=tiles[(0, 2, 3)[i]].ap(pattern=[[sb_width, rows], [1, width]], offset=col),
            dge_mode=nisa.dge_mode.hwdge,
            engine=engine,
        )
        instrs.append(instr)
    return instrs


def _tiles(srcs, width):
    """One [128, width] SBUF tile per operand and one scratch tile."""
    tiles = []
    # fp16 operands are fp32 in SBUF; the DMA converts on load and store. In fp16 the new
    # exp_avg is subnormal for |grad| below about 6e-4, and the update must not read it rounded.
    operand = nl.float32 if _NAMES[srcs[0].dtype] == "float16" else None
    for i in range(len(srcs)):
        tiles.append(nl.ndarray((_TILE_P, width), operand or srcs[i].dtype, buffer=nl.sbuf))
    scratch = nl.float32 if _NAMES[srcs[0].dtype] in _FP32_SCRATCH else srcs[0].dtype
    tiles.append(nl.ndarray((_TILE_P, width), scratch, buffer=nl.sbuf))
    return tiles


def _trip(srcs, dsts, cursors, width, c):
    """Update one full tile per cursor. All loads go before all stores."""
    slots = []
    for k in range(len(cursors)):
        tiles = _tiles(srcs, width)
        _load(tiles, srcs, _TILE_P, width, cursors[k])
        slots.append(tiles)
    _adamw_update(slots, c)
    for k in range(len(cursors)):
        _store(dsts, slots[k], _TILE_P, width, cursors[k])


def _broadcast_rows(dst, src, width):
    """Copy a [1, width] HBM row to every partition of ``dst``.

    In the default DGE mode the compiler runs such a copy on software DGE (GpSimd), which
    keeps the DMA rings busy ahead of the first data loads. Hardware DGE on Act does not; in
    the small tiers Act triggers no data DMA before the stores.
    """
    nisa.dma_copy(
        dst=dst,
        src=src.ap(pattern=[[0, _TILE_P], [1, width]]),
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.scalar,
    )


def _hyper_columns(hyper):
    """Return the [128, 1] column of each hyperparameter, from one [128, HYPER_LEN] tile."""
    hyper_sb = nl.ndarray((_TILE_P, HYPER_LEN), nl.float32, buffer=nl.sbuf)
    _broadcast_rows(hyper_sb, hyper, HYPER_LEN)
    hp = []
    for i in range(HYPER_LEN):
        hp.append(hyper_sb[:, i : i + 1])
    return hp


def _row_to_all(col, k, ones):
    """Return a [128, k] tile whose every partition holds the [k, 1] column ``col``.

    The Vector Engine transposes the column to a row on partition 0. A matmul with a [1, 128]
    row of ones then copies that row to every partition: each output is 1.0 * x, exact in fp32.
    """
    row = nl.ndarray((1, k), nl.float32, buffer=nl.sbuf)
    nisa.nc_transpose(dst=row, data=col, engine=nisa.engine.vector)
    acc = nl.ndarray((_TILE_P, k), nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=acc, stationary=ones, moving=row)
    out = nl.ndarray((_TILE_P, k), nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=acc)
    return out


def _bias_corrections(hp, steps, table):
    """Return [128, K] step-size and 1 / sqrt(1 - beta2^step) tiles, one column per slot.

    ``table`` is an fp32 ``[BIAS_ROWS, 2]`` table. Row t - 1 holds 1 / (1 - beta1^t) and
    1 / sqrt(1 - beta2^t), the values of the default lowering. One indirect DMA gathers the K rows
    into partitions 0..K-1. Each slot's step is a separate fp32 [1, 1] tensor.
    """
    k = len(steps)
    step_c = nl.ndarray((k, 1), nl.float32, buffer=nl.sbuf)
    for i in range(k):
        nisa.dma_copy(
            dst=step_c[i : i + 1, 0:1],
            src=steps[i],
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.scalar,
        )
    # Row = step - 1. A step past the table reads its last row.
    nisa.tensor_scalar(
        dst=step_c,
        data=step_c,
        op0=nl.minimum,
        operand0=float(BIAS_ROWS),
        op1=nl.maximum,
        operand1=1.0,
    )
    idx = nl.ndarray((k, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=idx, data=step_c, op0=nl.add, operand0=-1.0)
    rows = nl.ndarray((k, 2), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=rows,
        src=table.ap(pattern=[[2, k], [1, 2]], offset=0, vector_offset=idx, indirect_dim=0),
    )
    ones = nl.ndarray((1, _TILE_P), nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    bc1 = _row_to_all(rows[:, 0:1], k, ones)
    inv_bc2_sqrt = _row_to_all(rows[:, 1:2], k, ones)
    lr = hp[_LR].broadcast(1, k)
    step_size = nl.ndarray((_TILE_P, k), nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=step_size, data1=lr, data2=bc1, op=nl.multiply)
    return step_size, inv_bc2_sqrt


def _coefficients(hp, bias, slot, rows):
    cols = (
        hp[_BETA1],
        hp[_BETA2],
        hp[_ONE_MINUS_BETA1],
        hp[_ONE_MINUS_BETA2],
        hp[_EPS],
        hp[_DECAY],
        bias[0][:, slot : slot + 1],
        bias[1][:, slot : slot + 1],
    )
    out = []
    for col in cols:
        out.append(col[0:rows, :])
    return out


def _ctrl_row(ctrl_sb, slot):
    # A compute engine reads SBUF from partition 0, so give the slot its own ctrl row there.
    row = nl.ndarray((1, CTRL_LEN), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=ctrl_sb[slot : slot + 1, :])
    return row


def _outputs(param):
    outs = []
    for _ in range(3):
        outs.append(nl.ndarray(param.shape, dtype=param.dtype, buffer=nl.shared_hbm))
    return outs


def _tile_tier_slot(srcs, hp, bias, ctrl_sb, slot):
    """Emit the update of one parameter of the tile tier. Return its three outputs."""
    name = _NAMES[srcs[0].dtype]
    tile = _tile_elems(name)
    width = tile // _TILE_P
    unroll = _UNROLL[name]
    prog = nl.program_id(axis=0)
    outs = _outputs(srcs[0])
    c = _coefficients(hp, bias, slot, _TILE_P)
    row = _ctrl_row(ctrl_sb, slot)
    base = row[0:1, _BASE + prog : _BASE + prog + 1]
    tail_off = nisa.scalar_load(row[0:1, _TAIL + prog : _TAIL + prog + 1])

    tail = _tiles(srcs, width)
    _load(tail, srcs, _TILE_P, width, tail_off)
    _adamw_update([tail], c)

    cursor = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cursor, src=base, engine=_INT)

    def body(n):
        """Update ``n`` full tiles, in groups of ``unroll``."""
        # Each loop has its own tile offsets: an offset that another loop rewrites can reach
        # a DMA of the earlier loop that is still in flight.
        cursors = [cursor]
        for _ in range(1, n):
            cursors.append(nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf))

        def run(_i):
            for k in range(1, n):
                nisa.tensor_scalar(
                    dst=cursors[k], data=cursor, op0=nl.add, operand0=k * tile, engine=_INT
                )
            for k in range(0, n, unroll):
                _trip(srcs, outs, cursors[k : k + unroll], width, c)
            nisa.tensor_scalar(dst=cursor, data=cursor, op0=nl.add, operand0=n * tile, engine=_INT)

        return run

    for idx, n in ((_WIDE_TRIPS, 2 * unroll), (_MID_TRIPS, unroll), (_ONE_TRIPS, 1)):
        nl.fori_loop(0, nisa.scalar_load(row[0:1, idx : idx + 1]), body(n))
    _store(outs, tail, _TILE_P, width, tail_off)
    return outs


def _static_tier_slot(srcs, hp, bias, ctrl_sb, slot, n):
    """Emit the update of one parameter of the static tier of ``n`` tiles. Return its outputs.

    Tiles 0 to n - 3 start at multiples of the tile size and do not overlap. The last full tile
    and the tail tile can overlap, so they share one SBUF tile, and every update instruction
    waits for both loads. There is no loop, so the DMAs of one tile overlap the compute of others.
    """
    name = _NAMES[srcs[0].dtype]
    tile = _tile_elems(name)
    width = tile // _TILE_P
    prog = nl.program_id(axis=0)
    outs = _outputs(srcs[0])
    c = _coefficients(hp, bias, slot, _TILE_P)
    row = _ctrl_row(ctrl_sb, slot)
    base = row[0:1, _BASE + prog : _BASE + prog + 1]
    tail_off = nisa.scalar_load(row[0:1, _TAIL + prog : _TAIL + prog + 1])
    cursors = []
    for i in range(n - 1):
        cursors.append(nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf))
        nisa.tensor_scalar(dst=cursors[i], data=base, op0=nl.add, operand0=i * tile)

    last = _tiles(srcs, 2 * width)
    _load(last, srcs, _TILE_P, width, cursors[-1], 0, 2 * width)
    _load(last, srcs, _TILE_P, width, tail_off, width, 2 * width)
    _adamw_update([last], c)
    for i in range(0, n - 2, _UNROLL[name]):
        _trip(srcs, outs, cursors[i : min(i + _UNROLL[name], n - 2)], width, c)
    _store(outs, last, _TILE_P, width, cursors[-1], 0, 2 * width)
    _store(outs, last, _TILE_P, width, tail_off, width, 2 * width)
    return outs


# Per-partition SBUF bytes for the tile sets that a group of small slots keeps live.
_GROUP_SBUF_BYTES = 96 * 1024


def _small_tier_slots(slots, hp, bias, ctrl_sb, tier, single=False):
    """Emit the updates of parameters of one small tier. Return the outputs in slot order.

    Slots go in groups: all loads, then each instruction over the group, then all stores.
    With ``single``, each parameter has one element and both programs update it. A core
    barrier makes both programs finish their loads before either program stores. Both
    store the same value.
    """
    rows, cols = _layout(tier)
    prog = nl.program_id(axis=0)
    name = _NAMES[slots[0][1].dtype]
    elem = 4 if name in ("float32", *_FP32_SCRATCH) else 2
    group = max(1, _GROUP_SBUF_BYTES // (5 * 2 * cols * elem))
    outs = []
    for g0 in range(0, len(slots), group):
        work = []
        for k in range(g0, min(g0 + group, len(slots))):
            srcs = slots[k][1:]
            row = _ctrl_row(ctrl_sb, k)
            base = nisa.scalar_load(row[0:1, _BASE + prog : _BASE + prog + 1])
            tail_off = nisa.scalar_load(row[0:1, _TAIL + prog : _TAIL + prog + 1])
            tiles = _tiles(srcs, 2 * cols)
            # A DMA with a runtime offset costs its trigger engine about 1.3 us (offset register
            # load, then descriptor write) whatever its size, so the pieces use both HWDGE queues.
            _load(tiles, srcs, rows, cols, base, 0, 2 * cols, nisa.engine.sync)
            _load(tiles, srcs, rows, cols, tail_off, cols, 2 * cols, nisa.engine.scalar)
            work.append((k, srcs, tiles, base, tail_off))
        sets = []
        for item in work:
            views = []
            for t in item[2]:
                views.append(t[0:rows, :])
            sets.append(views)
        cs = []
        for item in work:
            cs.append(_coefficients(hp, bias, item[0], rows))
        _adamw_update(sets, cs, order_activations=True)
        barrier = None
        if single:
            # The barrier waits for each final parameter value, so for every load. Every
            # store waits for the barrier. Runtime dependencies stop the scheduler from
            # moving them across it. scalar_tensor_tensor gives no instruction handle, so a
            # copy of the parameter is the handle to wait for.
            last = []
            for views in sets:
                last.append(
                    nisa.tensor_scalar(dst=views[0], data=views[0], op0=nl.multiply, operand0=1.0)
                )
            # The barrier needs a 2-D shared-HBM tensor; it only orders the two programs.
            sync = nl.ndarray((1, 1), nl.float32, buffer=nl.shared_hbm)
            barrier = nisa.core_barrier(data=sync, cores=(0, 1), engine=nisa.engine.scalar)
            barrier.depends_on(*last, kind=nisa.dependency.runtime)
        for _k, srcs, tiles, base, tail_off in work:
            o = _outputs(srcs[0])
            stores = _store(o, tiles, rows, cols, base, 0, 2 * cols, nisa.engine.sync)
            stores += _store(o, tiles, rows, cols, tail_off, cols, 2 * cols, nisa.engine.scalar)
            if barrier is not None:
                for st in stores:
                    st.depends_on(barrier, kind=nisa.dependency.runtime)
            outs.extend(o)
    return outs


def fused_adamw_slots(hyper, bias_table, ctrl, slots):
    """Apply one AdamW step to each parameter in ``slots``. Return the outputs in slot order.

    Args:
        hyper (tensor): fp32 ``[1, HYPER_LEN]`` hyperparameters.
        bias_table (tensor): fp32 ``[BIAS_ROWS, 2]`` bias corrections (see
            ``_bias_corrections``).
        ctrl (tensor): int32 ``[len(slots), CTRL_LEN]``, one ``fused_adamw_ctrl`` row per slot.
        slots (list): (step, param, grad, exp_avg, exp_avg_sq) per parameter, all of one tier.
            The step is an fp32 ``[1, 1]`` count, already incremented. The other tensors
            are flat.

    Returns:
        list: Parameter, first moment and second moment of each slot. Give the inputs as the
            output buffers to update them in place.
    """
    hp = _hyper_columns(hyper)
    ctrl_sb = nl.ndarray((len(slots), CTRL_LEN), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ctrl_sb, src=ctrl)
    steps = []
    for k in range(len(slots)):
        steps.append(slots[k][0])
    bias = _bias_corrections(hp, steps, bias_table)
    param = slots[0][1]
    num_progs = nl.num_programs(axes=0)
    if param.shape[0] < num_progs:
        return _small_tier_slots(slots, hp, bias, ctrl_sb, 1, single=True)
    tier = _traced_tier(param.shape[0], num_progs)
    tile = _tile_elems(_NAMES[param.dtype])
    if tier == 2 * tile:
        outs = []
        for k in range(len(slots)):
            outs.extend(_tile_tier_slot(slots[k][1:], hp, bias, ctrl_sb, k))
        return outs
    if tier > 2 * tile:
        n = (tier - 1) // tile + 1
        outs = []
        for k in range(len(slots)):
            outs.extend(_static_tier_slot(slots[k][1:], hp, bias, ctrl_sb, k, n))
        return outs
    return _small_tier_slots(slots, hp, bias, ctrl_sb, tier)


_KERNEL_CACHE: dict[int, object] = {}


def fused_adamw_kernel(num_slots):
    """Return the cached NKI kernel that updates ``num_slots`` parameters.

    ``nki.jit`` rejects ``*args``, so the signature is generated for each slot count
    (see ``cat_rows_fused_kernel``).
    """
    kern = _KERNEL_CACHE.get(num_slots)
    if kern is None:
        name = f"fused_adamw_kernel_k{num_slots}"
        args = []
        groups = []
        for k in range(num_slots):
            names = [f"s{k}", f"p{k}", f"g{k}", f"m{k}", f"v{k}"]
            args.extend(names)
            groups.append("(" + ", ".join(names) + ")")
        src = "\n".join(
            [
                "import nki",
                "",
                "@nki.jit()",
                f"def {name}(hyper, bias_table, ctrl, {', '.join(args)}):",
                f"    outs = fused_adamw_slots(hyper, bias_table, ctrl, [{', '.join(groups)}])",
                "    return tuple(outs)",
                "",
            ]
        )
        filename = f"<{__name__}.{name}>"
        linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
        exec(compile(src, filename, "exec"), globals())
        kern = globals()[name]
        _KERNEL_CACHE[num_slots] = kern
    return kern

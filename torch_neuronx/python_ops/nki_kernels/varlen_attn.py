"""Flat-schedule varlen attention NKI kernels (packed sequences).

  varlen_attn_flat_fwd  q, k, v -> out (T + 128, Hq * d), lse (T + 128, Hq); or, head major,
                        out (Hq, T, d), lse (Hq, T)
  varlen_attn_flat_bwd  q, dout, k, v, lse -> dq (Hq, d, T), dk and dv (Hkv, d, T), bf16

Rows past T are scratch. The rows that a step does not finish go there, so every DMA stays in
bounds. Head major, the scratch-row buffers are internal and a final pass writes the outputs.

The caller builds the tables on device from ``cu_seqlens`` (see ``varlen_attn_plan.py``), so
the kernel body does not grow with the number of sequences and a new packing does not recompile.
Forward tiles sit at their natural offsets on zero-padded inputs. Groups of 4 full query tiles of a
long sequence stay resident while their key blocks stream; the other query tiles run as independent
lanes, one (query tile, key block) step per lane and iteration. The logical cores split the query
heads, and each core loads only the key and value heads that its query heads use.

A backward step is one (128- or 256-row query window, 512-row key block) of one sequence, key
block outer. Each key block keeps its fp32 dK and dV in its own slot of an internal buffer, and a
final pass writes the bf16 gradients. Every output gets a store before the dynamic loops, so a
compiled graph keeps it live from the kernel call.
"""
# ruff: noqa: N803, N806, E741
# nl.fori_loop traces its body immediately, so closing over the enclosing loop
# variable is safe here.
# ruff: noqa: B007, B023

import nki
import nki.isa as nisa
import nki.language as nl

TILE = 128
KV_SLOTS = 4
GQ = 4
GB = GQ * TILE
BIG = 1.0e30
G_Q0, G_A, G_KE, G_LR, G_KS, G_LQ = 0, 1, 2, 3, 4, 5
WG = 6
F_Q, F_KV, F_ST, F_RST, F_DG, F_LR = 0, 1, 2, 3, 4, 5
WF = 6
Q_PAD = 2048
KV_PAD = 2048
PSUM_BANK = 2048
SBUF_RESERVE = 8 * 1024


def _isz(dt):
    if dt == nl.float32 or dt == nl.int32:
        return 4
    if dt == nl.uint8 or dt == nl.int8:
        return 1
    return 2


class _Ring:
    def __init__(self, bufs):
        self.bufs = bufs
        self.i = 0

    def next(self):
        b = self.bufs[self.i % len(self.bufs)]
        self.i = self.i + 1
        return b


class _View:
    """A block of a wider tile: ap() keeps the caller's free pattern, with the tile's row stride
    and an offset."""

    def __init__(self, t, pstride, off):
        self.t, self.pstride, self.off = t, pstride, off

    def ap(self, pat, off=0):
        return self.t.ap([[self.pstride, pat[0][1]]] + pat[1:], self.off + off)


class _SB:
    """SBUF tensor factory that tracks the planned bytes per partition."""

    def __init__(self):
        self.p = 0

    def t(self, shape, dt):
        n = 1
        for x in shape[1:]:
            n = n * x
        self.p = self.p + -(-(n * _isz(dt)) // 64) * 64
        return nl.ndarray(shape, dt, buffer=nl.sbuf)

    def ring(self, shape, dt, depth):
        return _Ring([self.t(shape, dt) for _ in range(depth)])


def _scale_scores(s_sb, rowmax, scale):
    """Scale range-selected scores and their row max in place, as the unmasked reduce does."""
    nisa.tensor_scalar(s_sb, s_sb, nl.multiply, scale)
    nisa.tensor_scalar(rowmax, rowmax, nl.multiply, scale)


def _ps(shape, dt):
    return nl.ndarray(shape, dt, buffer=nl.psum)


@nki.jit()
def varlen_attn_flat_fwd(
    q_in,
    k_in,
    v_in,
    gtab_s,
    gtab_p,
    ftab,
    gtab_l,
    gtab_m,
    n,
    scale,
    causal,
    lanes,
    with_lse=True,
    hcc=8,
    hb=4,
    tp="pe",
    la=1,
    ld_eng="sync",
    ring=4,
    ps_s=3,
    ps_t=2,
    ps_o=2,
    sec=2,
    tp_l="pe",
    ps_w=2,
    wide=True,
    gql=8,
    sep=0,
    q2=True,
    pair=True,
    head_major=False,
    window=0,
    prescale=True,
):
    """Run the packed varlen attention forward over the group and lane tables.

    Args:
        q_in: Queries ``(T, Hq, d)``.
        k_in: Keys ``(T, Hkv, d)``.
        v_in: Values ``(T, Hkv, d)``.
        gtab_s, gtab_p: 512-row groups ``(groups, 6)`` int32, with and without sections.
        ftab: Lane steps ``(iterations, lanes * 6)`` int32.
        gtab_l, gtab_m: 2048-row and 1024-row groups of long causal sequences.
        n: ``(1, 5)`` int32 loop bounds.
        prescale: Scale the scores before the row max. False scales them in the exp, the release
            2.34 schedule (``TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0``).

    Returns:
        out ``(T + 128, Hq * d)`` bf16 and lse ``(T + 128, Hq)`` fp32, rows past ``T`` are scratch;
        with ``head_major``, out ``(Hq, T, d)`` bf16 and lse ``(Hq, T)`` fp32.
    """
    s_pre, m_pre, p_pre = (scale, -1.0, 1.0) if prescale else (1.0, -scale, scale)
    T, Hq, d = q_in.shape
    Hkv = k_in.shape[1]
    Tq = T + Q_PAD
    Tk = T + KV_PAD
    G = Hq // Hkv
    lnc = nl.num_programs(0)
    pid = nl.program_id(0)
    Hc = Hq // lnc
    h0 = pid * Hc
    kv0 = h0 // G
    Hkc = max(1, Hc // G)
    SW = KV_SLOTS * TILE
    KD = Hkv * d
    HD = Hq * d
    f32, bf = nl.float32, v_in.dtype
    kind = nl.hbm if head_major else nl.shared_hbm
    out = nl.ndarray((T + TILE, HD), bf, kind)
    lse_t = nl.ndarray((T + TILE, Hq), f32, kind)
    sb = _SB()

    # Pre-pass: this core's heads in the kernel layouts, in HBM scratch; rows past T are zero.
    qT = nl.ndarray((Hq, d, Tq), bf, nl.hbm)
    kT = nl.ndarray((Hkv, d, Tk), bf, nl.hbm)
    v = nl.ndarray((Tk, KD), bf, nl.hbm)
    DQ = {"dge_mode": nisa.dge_mode.none}

    XB = max(4 * KV_SLOTS * TILE, max(Hc, Hkc) * d)
    pre_x = sb.ring((TILE, XB), bf, 2)
    pre_c = sb.ring((TILE, KV_SLOTS * TILE), bf, 3)
    pre_t = _Ring([_ps((TILE, KV_SLOTS * TILE), bf) for _ in range(2)])
    ncp = [0]
    nt = -(-T // TILE)
    rs = [min(t * TILE, max(T - TILE, 0)) for t in range(nt)]
    P = min(TILE, T)

    def pre_transpose(src, SD, dst, Tdst, hfirst, nh):
        # One PSUM tile holds TG row tiles of a head, so each head is written as one run.
        W = nh * d
        TG = 4 if W <= 512 else (2 if W <= 1024 else 1)
        for g0 in range(0, nt, TG):
            tiles = list(range(g0, min(nt, g0 + TG)))
            TGg = len(tiles)
            x = pre_x.next()
            for j, t in enumerate(tiles):
                nisa.dma_copy(
                    dst=x.ap([[XB, P], [1, W]], j * W),
                    src=src.ap([[SD, P], [1, W]], rs[t] * SD + hfirst * d),
                    **DQ,
                )
            HP = KV_SLOTS // TG
            for u0 in range(0, nh, HP):
                nu = min(HP, nh - u0)
                tp_ = pre_t.next()
                for u in range(nu):
                    for j in range(len(tiles)):
                        nisa.nc_transpose(
                            tp_.ap([[KV_SLOTS * TILE, d], [1, P]], (u * TGg + j) * TILE),
                            x.ap([[XB, P], [1, d]], j * W + (u0 + u) * d),
                        )
                c = pre_c.next()
                ncol = nu * TGg * TILE
                if ncp[0] % 2:
                    nisa.tensor_copy(
                        c.ap([[KV_SLOTS * TILE, d], [1, ncol]]),
                        tp_.ap([[KV_SLOTS * TILE, d], [1, ncol]]),
                        engine=nisa.engine.vector,
                    )
                else:
                    nisa.activation(
                        c.ap([[KV_SLOTS * TILE, d], [1, ncol]]),
                        nl.copy,
                        tp_.ap([[KV_SLOTS * TILE, d], [1, ncol]]),
                    )
                ncp[0] = ncp[0] + 1
                # The overlapped last tile is written on its own.
                nc_ = len(tiles)
                while nc_ > 1 and rs[tiles[nc_ - 1]] != rs[tiles[0]] + (nc_ - 1) * TILE:
                    nc_ = nc_ - 1
                runs = [(0, nc_)] + [(j, 1) for j in range(nc_, len(tiles))]
                for j0, nj in runs:
                    L = (nj - 1) * TILE + P
                    nisa.dma_copy(
                        dst=dst.ap(
                            [[Tdst, d], [d * Tdst, nu], [1, L]],
                            (hfirst + u0) * d * Tdst + rs[tiles[j0]],
                        ),
                        src=c.ap([[KV_SLOTS * TILE, d], [TGg * TILE, nu], [1, L]], j0 * TILE),
                        **DQ,
                    )

    pre_transpose(k_in, KD, kT, Tk, kv0, Hkc)
    VR = -(-T // 4)
    for r0 in range(0, T, VR):
        nr = min(VR, T - r0)
        nisa.dma_copy(
            dst=v.ap([[KD, nr], [1, Hkc * d]], r0 * KD + kv0 * d),
            src=v_in.ap([[KD, nr], [1, Hkc * d]], r0 * KD + kv0 * d),
            **DQ,
        )
    pre_transpose(q_in, HD, qT, Tq, h0, Hc)
    # Windows past T read the tails, so they must hold finite values.
    ZW = max(KV_SLOTS * TILE, Hkc * d)
    zt = sb.t((TILE, ZW), bf)
    nisa.memset(zt, 0.0)
    for h in range(Hc):
        for c0 in range(0, Q_PAD, KV_SLOTS * TILE):
            nisa.dma_copy(
                dst=qT.ap([[Tq, d], [1, KV_SLOTS * TILE]], (h0 + h) * d * Tq + T + c0),
                src=zt.ap([[ZW, d], [1, KV_SLOTS * TILE]], 0),
                **DQ,
            )
    for h in range(Hkc):
        for c0 in range(0, KV_PAD, KV_SLOTS * TILE):
            nisa.dma_copy(
                dst=kT.ap([[Tk, d], [1, KV_SLOTS * TILE]], (kv0 + h) * d * Tk + T + c0),
                src=zt.ap([[ZW, d], [1, KV_SLOTS * TILE]], 0),
                **DQ,
            )
    for r0 in range(0, KV_PAD, TILE):
        nisa.dma_copy(
            dst=v.ap([[KD, TILE], [1, Hkc * d]], (T + r0) * KD + kv0 * d),
            src=zt.ap([[ZW, TILE], [1, Hkc * d]], 0),
            **DQ,
        )
    z_o = sb.t((TILE, d), bf)
    nisa.memset(z_o, 0.0)
    nisa.dma_copy(out.ap([[HD, TILE], [1, d]], T * HD + h0 * d), z_o)
    z_l = sb.t((TILE, Hc), f32)
    nisa.memset(z_l, 0.0)
    nisa.dma_copy(lse_t.ap([[Hq, TILE], [1, Hc]], T * Hq + h0), z_l)

    if ld_eng == "gpsimd":
        LD = {"dge_mode": nisa.dge_mode.swdge}
    elif ld_eng == "scalar":
        LD = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}
    else:
        LD = {"dge_mode": nisa.dge_mode.hwdge}
    LD2 = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}

    ppos = sb.t((TILE, 1), nl.int32)
    nisa.iota(ppos, [[0, 1]], 0, channel_multiplier=1)
    pposf = sb.t((TILE, 1), f32)
    nisa.tensor_copy(pposf, ppos)
    zero_b = sb.t((TILE, 1), f32)
    nisa.memset(zero_b, 0.0)
    dbound = sb.t((TILE, GQ), f32)
    for g in range(GQ):
        nisa.tensor_scalar(dbound.ap([[GQ, TILE], [1, 1]], g), pposf, nl.add, float(g * TILE))
    n_sb = sb.t((1, 5), nl.int32)
    nisa.dma_copy(dst=n_sb, src=n)
    n_gs = nisa.scalar_load(n_sb.ap([[5, 1], [1, 1]], 0))
    n_gp = nisa.scalar_load(n_sb.ap([[5, 1], [1, 1]], 1))
    n_it = nisa.scalar_load(n_sb.ap([[5, 1], [1, 1]], 2))
    n_gl = nisa.scalar_load(n_sb.ap([[5, 1], [1, 1]], 3))
    n_gm = nisa.scalar_load(n_sb.ap([[5, 1], [1, 1]], 4))

    nbmax = min(hb, Hc)
    assert Hc % nbmax == 0 and min(hcc, Hc) % nbmax == 0, (Hc, hcc, hb)
    rings = {}

    def make_rings(k=1):
        """Fresh rings for one loop body (scores/PV in PSUM, scores/P/P^T/vectors in SBUF)."""
        r = {
            "s": _Ring(
                [
                    _ps((TILE, SW), f32)
                    for _ in range(ps_s if (tp == "pe" or tp_l == "pe") else ps_s + 2)
                ]
            ),
            "o": _Ring([_ps((TILE, d), f32) for _ in range(ps_o)]),
            # stage A of the next la items runs before stage B reads these scores
            "ssb": sb.ring((TILE, SW), f32, (la + 1) * nbmax * k + ring),
            "p": sb.ring((TILE, SW), bf, ring),
            "pt": sb.ring((TILE, SW), bf, ring),
            "vec": sb.ring((TILE, nbmax), f32, (4 + 2 * k) * (la + 2)),
        }
        if tp == "pe" or tp_l == "pe":
            r["t"] = _Ring([_ps((TILE, SW), bf) for _ in range(ps_t)])
        rings["cur"] = r

    def new_state(nb):
        return (sb.t((TILE, nb), f32), sb.t((TILE, nb), f32), sb.t((TILE, nb * d), f32))

    def reset_state(stt_):
        sm, sl, sO = stt_
        nisa.memset(sm, BIG, engine=nisa.gpsimd_engine)
        nisa.memset(sl, 0.0, engine=nisa.gpsimd_engine)
        nisa.memset(sO, 0.0, engine=nisa.gpsimd_engine)

    def vec(nb):
        return rings["cur"]["vec"].next()

    def stage_a(stt_, nb, q_ap, k_ap, width, mask, rst_add):
        sm, sl, sO = stt_
        rowmax = vec(nb)
        s_sbs = []
        for j in range(nb):
            s_ps = rings["cur"]["s"].next()
            nisa.nc_matmul(
                s_ps.ap([[SW, TILE], [1, width]]), q_ap(j), k_ap(j, width), accumulate=False
            )
            s_sb = rings["cur"]["ssb"].next()
            if mask is None:
                nisa.tensor_scalar_reduce(
                    s_sb.ap([[SW, TILE], [1, width]]),
                    s_ps.ap([[SW, TILE], [1, width]]),
                    nl.multiply,
                    s_pre,
                    nl.maximum,
                    reduce_res=rowmax.ap([[nbmax, TILE], [1, 1]], j),
                )
            else:
                nisa.range_select(
                    s_sb.ap([[SW, TILE], [1, width]]),
                    s_ps.ap([[SW, TILE], [1, width]]),
                    nl.greater_equal,
                    nl.less_equal,
                    mask[0],
                    mask[1],
                    reduce_res=rowmax.ap([[nbmax, TILE], [1, 1]], j),
                    reduce_op=nl.maximum,
                    range_start=0,
                )
                if prescale:
                    _scale_scores(
                        s_sb.ap([[SW, TILE], [1, width]]),
                        rowmax.ap([[nbmax, TILE], [1, 1]], j),
                        scale,
                    )
            s_sbs.append(s_sb)
        if rst_add is not None:
            m_old = vec(nb)
            nisa.tensor_scalar(m_old, sm, nl.add, rst_add)
        else:
            m_old = sm
        m_new = vec(nb)
        nisa.scalar_tensor_tensor(m_new, rowmax, nl.multiply, m_pre, nl.minimum, m_old)
        corr = vec(nb)
        nisa.tensor_tensor(corr, m_new, m_old, nl.subtract)
        nisa.activation(corr, nl.exp, corr)
        nisa.tensor_copy(sm, m_new)
        return s_sbs, m_new, corr

    def stage_b(stt_, nb, v_ap, width, a_res, flip, tpm=None):
        tpm = tpm or tp
        s_sbs, m_new, corr = a_res
        sm, sl, sO = stt_
        nu = width // TILE
        rowsum = vec(nb)
        for j in range(nb):
            p = rings["cur"]["p"].next()
            nisa.activation(
                p.ap([[SW, TILE], [1, width]]),
                nl.exp,
                s_sbs[j].ap([[SW, TILE], [1, width]]),
                bias=m_new.ap([[nbmax, TILE], [1, 1]], j),
                scale=p_pre,
                reduce_op=nl.add,
                reduce_res=rowsum.ap([[nbmax, TILE], [1, 1]], j),
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
            )
            pt = rings["cur"]["pt"].next()
            if tpm == "dma":
                nisa.dma_transpose(
                    dst=pt.ap([[SW, TILE], [1, 1], [TILE, nu], [1, TILE]]),
                    src=p.ap([[SW, TILE], [1, 1], [TILE, nu], [1, TILE]]),
                )
            else:
                pt_ps = rings["cur"]["t"].next()
                for u in range(nu):
                    nisa.nc_transpose(
                        pt_ps.ap([[SW, TILE], [1, TILE]], u * TILE),
                        p.ap([[SW, TILE], [1, TILE]], u * TILE),
                    )
                if (j + flip) % 2:
                    nisa.tensor_copy(
                        pt.ap([[SW, TILE], [1, width]]),
                        pt_ps.ap([[SW, TILE], [1, width]]),
                        engine=nisa.engine.vector,
                    )
                else:
                    nisa.activation(
                        pt.ap([[SW, TILE], [1, width]]), nl.copy, pt_ps.ap([[SW, TILE], [1, width]])
                    )
            o_ps = rings["cur"]["o"].next()
            for u in range(nu):
                nisa.nc_matmul(
                    o_ps, pt.ap([[SW, TILE], [1, TILE]], u * TILE), v_ap(j, u), accumulate=(u > 0)
                )
            o_h = sO.ap([[nb * d, TILE], [1, d]], j * d)
            nisa.scalar_tensor_tensor(
                o_h, o_h, nl.multiply, corr.ap([[nbmax, TILE], [1, 1]], j), nl.add, o_ps
            )
        nisa.tensor_tensor(sl, sl, corr, nl.multiply)
        nisa.tensor_tensor(sl, sl, rowsum, nl.add)

    def stage_a_sec(stt_, nb, q_ap, k_ap):
        """stage_a over `sec` unmasked 512-column blocks: k_ap(j, b) is block b's moving operand."""
        sm, sl, sO = stt_
        s_sbs = []
        rowmax = None
        for b in range(sec):
            rm = vec(nb)
            row = []
            for j in range(nb):
                s_ps = rings["cur"]["s"].next()
                nisa.nc_matmul(s_ps, q_ap(j), k_ap(j, b), accumulate=False)
                s_sb = rings["cur"]["ssb"].next()
                nisa.tensor_scalar_reduce(
                    s_sb,
                    s_ps,
                    nl.multiply,
                    s_pre,
                    nl.maximum,
                    reduce_res=rm.ap([[nbmax, TILE], [1, 1]], j),
                )
                row.append(s_sb)
            s_sbs.append(row)
            if rowmax is None:
                rowmax = rm
            else:
                nisa.tensor_tensor(rowmax, rowmax, rm, nl.maximum)
        m_new = vec(nb)
        nisa.scalar_tensor_tensor(m_new, rowmax, nl.multiply, m_pre, nl.minimum, sm)
        corr = vec(nb)
        nisa.tensor_tensor(corr, m_new, sm, nl.subtract)
        nisa.activation(corr, nl.exp, corr)
        nisa.tensor_copy(sm, m_new)
        return s_sbs, m_new, corr

    def stage_b_sec(stt_, nb, v_ap, a_res, flip):
        """exp and P^T of each block, PV of all ``sec`` blocks into one PSUM tile, one rescale."""
        s_sbs, m_new, corr = a_res
        sm, sl, sO = stt_
        sums = []
        for b in range(sec):
            sums.append(vec(nb))
        for j in range(nb):
            o_ps = rings["cur"]["o"].next()
            for b in range(sec):
                p = rings["cur"]["p"].next()
                nisa.activation(
                    p,
                    nl.exp,
                    s_sbs[b][j],
                    bias=m_new.ap([[nbmax, TILE], [1, 1]], j),
                    scale=p_pre,
                    reduce_op=nl.add,
                    reduce_res=sums[b].ap([[nbmax, TILE], [1, 1]], j),
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
                pt = rings["cur"]["pt"].next()
                if tp == "dma":
                    nisa.dma_transpose(
                        dst=pt.ap([[SW, TILE], [1, 1], [TILE, KV_SLOTS], [1, TILE]]),
                        src=p.ap([[SW, TILE], [1, 1], [TILE, KV_SLOTS], [1, TILE]]),
                    )
                else:
                    pt_ps = rings["cur"]["t"].next()
                    for u in range(KV_SLOTS):
                        nisa.nc_transpose(
                            pt_ps.ap([[SW, TILE], [1, TILE]], u * TILE),
                            p.ap([[SW, TILE], [1, TILE]], u * TILE),
                        )
                    if (j + b + flip) % 2:
                        nisa.tensor_copy(pt, pt_ps, engine=nisa.engine.vector)
                    else:
                        nisa.activation(pt, nl.copy, pt_ps)
                for u in range(KV_SLOTS):
                    nisa.nc_matmul(
                        o_ps,
                        pt.ap([[SW, TILE], [1, TILE]], u * TILE),
                        v_ap(j, b, u),
                        accumulate=(b > 0 or u > 0),
                    )
            o_h = sO.ap([[nb * d, TILE], [1, d]], j * d)
            nisa.scalar_tensor_tensor(
                o_h, o_h, nl.multiply, corr.ap([[nbmax, TILE], [1, 1]], j), nl.add, o_ps
            )
        for b in range(1, sec):
            nisa.tensor_tensor(sums[0], sums[0], sums[b], nl.add)
        nisa.tensor_tensor(sl, sl, corr, nl.multiply)
        nisa.tensor_tensor(sl, sl, sums[0], nl.add)

    def pipeline(items):
        res = [None] * len(items)
        k = min(la, len(items))
        for t in range(len(items) + k):
            if t < len(items):
                res[t] = items[t][0]()
            if t >= k:
                items[t - k][1](res[t - k])
                if items[t - k][2] is not None:
                    items[t - k][2]()

    def finalize(sts, batches, NS, per_slot, nslot, o_bf, lse):
        for g in range(nslot):
            for bi, hs in enumerate(batches):
                sm, sl, sO = sts[g][bi]
                nb = len(hs)
                c0 = g * per_slot + hs[0]
                rl = vec(nb)
                nisa.reciprocal(rl, sl)
                nisa.tensor_tensor(
                    o_bf.ap([[NS * d, TILE], [d, nb], [1, d]], c0 * d),
                    sO.ap([[nb * d, TILE], [d, nb], [1, d]]),
                    rl.ap([[nbmax, TILE], [1, nb], [0, d]]),
                    nl.multiply,
                )
                if with_lse:
                    lt = lse.ap([[NS, TILE], [1, nb]], c0)
                    nisa.activation(lt, nl.log, sl)
                    nisa.tensor_tensor(lt, lt, sm, nl.subtract)

    def load_kv_block(k_sb, v_sb, kvc, nkv, r):
        nisa.dma_copy(
            k_sb.ap([[nkv * SW, d], [SW, nkv], [1, SW]]),
            kT.ap([[Tk, d], [d * Tk, nkv], [1, SW]], kvc * d * Tk, scalar_offset=r, indirect_dim=2),
            **LD,
        )
        nisa.dma_copy(
            v_sb.ap([[KV_SLOTS * nkv * d, TILE], [nkv * d, KV_SLOTS], [1, nkv * d]]),
            v.ap(
                [[KD, TILE], [TILE * KD, KV_SLOTS], [1, nkv * d]],
                kvc * d,
                scalar_offset=r,
                indirect_dim=0,
            ),
            **LD,
        )

    # ---------------- long path: resident groups ----------------
    gcc = min(hcc, Hc)
    nch = Hc // gcc
    Hkcc = max(1, gcc // G)
    NSG = GQ * gcc
    gbatches = [list(range(b, min(b + hb, gcc))) for b in range(0, gcc, hb)]
    # A window of at least 2048 keys runs the groups too: each group adds 1 or 2 edge key blocks
    # (table columns WG.. as block start, lower-bound base) before its interior blocks.
    NE = (1 if window % GB in (0, 1) else 2) if window >= 4 * GB else 0
    if NE:
        assert gtab_s.shape[1] == WG + 4 and gtab_p.shape[1] == WG + 4
    if T >= GB:
        gst = [[new_state(len(hs)) for hs in gbatches] for _ in range(GQ)]
        g_meta = sb.t((1, WG + 4 if NE else WG), nl.int32)
        g_bnd = sb.t((TILE, WG + 4 if NE else WG), nl.int32)
        if NE:
            g_ub = sb.t((TILE, 1), f32)
            nisa.memset(g_ub, BIG)
            g_basef = sb.t((TILE, NE), f32)
            g_lb = [[sb.t((TILE, 1), f32) for _ in range(GQ)] for _ in range(NE)]
        g_lrf = sb.t((TILE, 1), f32)
        g_lqf = sb.t((TILE, 1), f32)
        g_db = sb.t((TILE, GQ), f32)
        g_q0f = sb.t((TILE, 1), f32)
        g_x = [sb.t((TILE, 1), f32) for _ in range(GQ)]
        g_y = [sb.t((TILE, 1), f32) for _ in range(GQ)]
        g_idx = [sb.t((TILE, 1), nl.int32) for _ in range(GQ)]
        g_q = sb.t((d, gcc * GB), qT.dtype)
        g_k = [sb.t((d, Hkcc * SW), kT.dtype) for _ in range(2)]
        g_v = [sb.t((TILE, KV_SLOTS * Hkcc * d), bf) for _ in range(2)]
        if Tk >= sec * SW:
            g_ks = sb.t((d, Hkcc * sec * SW), kT.dtype)
            g_vs = sb.t((TILE, sec * KV_SLOTS * Hkcc * d), bf)
        g_obf = sb.t((TILE, NSG * d), bf)
        g_lse = sb.t((TILE, NSG), f32)

    def g_kvh(c, h):
        return (h0 + c * gcc + h) // G - (h0 + c * gcc) // G

    def group_block(c, k_sb, v_sb, width_of, mask_of):
        items = []
        for g in range(GQ):
            for bi, hs in enumerate(gbatches):
                nb = len(hs)

                def a_fn(g=g, bi=bi, hs=hs, nb=nb):
                    return stage_a(
                        gst[g][bi],
                        nb,
                        lambda j: g_q.ap([[gcc * GB, d], [1, TILE]], hs[j] * GB + g * TILE),
                        lambda j, w: k_sb.ap([[Hkcc * SW, d], [1, w]], g_kvh(c, hs[j]) * SW),
                        width_of(g),
                        mask_of(g),
                        None,
                    )

                def b_fn(res, g=g, bi=bi, hs=hs, nb=nb):
                    stage_b(
                        gst[g][bi],
                        nb,
                        lambda j, u: v_sb.ap(
                            [[KV_SLOTS * Hkcc * d, TILE], [1, d]],
                            u * Hkcc * d + g_kvh(c, hs[j]) * d,
                        ),
                        width_of(g),
                        res,
                        bi,
                    )

                items.append((a_fn, b_fn, None))
        pipeline(items)

    def load_kv_sec(kvc, nkv, r):
        nisa.dma_copy(
            g_ks.ap([[nkv * sec * SW, d], [sec * SW, nkv], [1, sec * SW]]),
            kT.ap(
                [[Tk, d], [d * Tk, nkv], [1, sec * SW]],
                kvc * d * Tk,
                scalar_offset=r,
                indirect_dim=2,
            ),
            **LD,
        )
        nisa.dma_copy(
            g_vs.ap([[sec * KV_SLOTS * nkv * d, TILE], [nkv * d, sec * KV_SLOTS], [1, nkv * d]]),
            v.ap(
                [[KD, TILE], [TILE * KD, sec * KV_SLOTS], [1, nkv * d]],
                kvc * d,
                scalar_offset=r,
                indirect_dim=0,
            ),
            **LD,
        )

    def group_block_sec(c):
        items = []
        for g in range(GQ):
            for bi, hs in enumerate(gbatches):
                nb = len(hs)

                def a_fn(g=g, bi=bi, hs=hs, nb=nb):
                    return stage_a_sec(
                        gst[g][bi],
                        nb,
                        lambda j: g_q.ap([[gcc * GB, d], [1, TILE]], hs[j] * GB + g * TILE),
                        lambda j, b: g_ks.ap(
                            [[Hkcc * sec * SW, d], [1, SW]], g_kvh(c, hs[j]) * sec * SW + b * SW
                        ),
                    )

                def b_fn(res, g=g, bi=bi, hs=hs, nb=nb):
                    stage_b_sec(
                        gst[g][bi],
                        nb,
                        lambda j, b, u: g_vs.ap(
                            [[sec * KV_SLOTS * Hkcc * d, TILE], [1, d]],
                            (b * KV_SLOTS + u) * Hkcc * d + g_kvh(c, hs[j]) * d,
                        ),
                        res,
                        bi,
                    )

                items.append((a_fn, b_fn, None))
        pipeline(items)

    def group_body(gi, gtab, use_sec):
        W_ = gtab.shape[1]
        nisa.dma_copy(
            dst=g_meta.ap([[W_, 1], [1, W_]]),
            src=gtab.ap([[W_, 1], [1, W_]], 0, scalar_offset=gi, indirect_dim=0),
        )
        q0 = nisa.scalar_load(g_meta.ap([[W_, 1], [1, 1]], G_Q0))
        a = nisa.scalar_load(g_meta.ap([[W_, 1], [1, 1]], G_A))
        ke = nisa.scalar_load(g_meta.ap([[W_, 1], [1, 1]], G_KE))
        ksec = nisa.scalar_load(g_meta.ap([[W_, 1], [1, 1]], G_KS))
        kbe = [nisa.scalar_load(g_meta.ap([[W_, 1], [1, 1]], WG + 2 * e)) for e in range(NE)]
        nisa.dma_copy(
            dst=g_bnd.ap([[W_, TILE], [1, W_]]),
            src=gtab.ap([[0, TILE], [1, W_]], 0, scalar_offset=gi, indirect_dim=0),
        )
        nisa.tensor_copy(g_lqf, g_bnd.ap([[W_, TILE], [1, 1]], G_LQ))
        nisa.tensor_copy(g_q0f, g_bnd.ap([[W_, TILE], [1, 1]], G_Q0))
        for e in range(NE):
            nisa.tensor_copy(
                g_basef.ap([[NE, TILE], [1, 1]], e), g_bnd.ap([[W_, TILE], [1, 1]], WG + 2 * e + 1)
            )
            for g in range(GQ):
                nisa.tensor_scalar(
                    g_lb[e][g],
                    pposf,
                    nl.add,
                    g_basef.ap([[NE, TILE], [1, 1]], e),
                    op1=nl.add,
                    operand1=float(g * TILE),
                )
        if not causal:
            nisa.tensor_copy(g_lrf, g_bnd.ap([[WG, TILE], [1, 1]], G_LR))
        else:
            for g in range(GQ):
                nisa.tensor_tensor(
                    g_db.ap([[GQ, TILE], [1, 1]], g),
                    dbound.ap([[GQ, TILE], [1, 1]], g),
                    g_lqf,
                    nl.minimum,
                )
        # Row index per q slot (fp32 is exact below 2^24): rows past the sequence end go
        # to the scratch tail T + p.
        for g in range(GQ):
            x, y = g_x[g], g_y[g]
            nisa.tensor_scalar(x, pposf, nl.add, float(g * TILE), op1=nl.less_equal, operand1=g_lqf)
            nisa.tensor_scalar(y, g_q0f, nl.add, float(g * TILE - T))
            nisa.tensor_tensor(x, x, y, nl.multiply)
            nisa.scalar_tensor_tensor(x, pposf, nl.add, float(T), nl.add, x)
            nisa.tensor_copy(g_idx[g], x)
        for c in range(nch):
            hq0 = h0 + c * gcc
            kvc = hq0 // G
            for g in range(GQ):
                for stt_ in gst[g]:
                    reset_state(stt_)
            nisa.dma_copy(
                g_q.ap([[gcc * GB, d], [GB, gcc], [1, GB]]),
                qT.ap(
                    [[Tq, d], [d * Tq, gcc], [1, GB]],
                    hq0 * d * Tq,
                    scalar_offset=q0,
                    indirect_dim=2,
                ),
                **LD,
            )

            def inner(r):
                make_rings()
                load_kv_block(g_k[0], g_v[0], kvc, Hkcc, r)
                group_block(c, g_k[0], g_v[0], lambda g: SW, lambda g: None)

            for e in range(NE):
                make_rings()
                load_kv_block(g_k[0], g_v[0], kvc, Hkcc, kbe[e])
                group_block(c, g_k[0], g_v[0], lambda g: SW, lambda g, e=e: (g_lb[e][g], g_ub))

            def inner_sec(r):
                make_rings(sec)
                load_kv_sec(kvc, Hkcc, r)
                group_block_sec(c)

            if use_sec and sec > 1 and Tk >= sec * SW:
                nl.fori_loop(a, ksec, inner_sec, step=GB * sec)
                nl.fori_loop(ksec, ke, inner, step=GB)
            else:
                nl.fori_loop(a, ke, inner, step=GB)
            make_rings()
            if causal:
                load_kv_block(g_k[1], g_v[1], kvc, Hkcc, q0)
                group_block(
                    c,
                    g_k[1],
                    g_v[1],
                    lambda g: (g + 1) * TILE,
                    lambda g: (zero_b, g_db.ap([[GQ, TILE], [1, 1]], g)),
                )
            else:
                load_kv_block(g_k[1], g_v[1], kvc, Hkcc, ke)
                group_block(c, g_k[1], g_v[1], lambda g: SW, lambda g: (zero_b, g_lrf))
            finalize(gst, gbatches, NSG, gcc, GQ, g_obf, g_lse)
            for g in range(GQ):
                nisa.dma_copy(
                    out.ap(
                        [[HD, TILE], [1, gcc * d]], hq0 * d, vector_offset=g_idx[g], indirect_dim=0
                    ),
                    g_obf.ap([[NSG * d, TILE], [1, gcc * d]], g * gcc * d),
                )
                if with_lse:
                    nisa.dma_copy(
                        lse_t.ap(
                            [[Hq, TILE], [1, gcc]], hq0, vector_offset=g_idx[g], indirect_dim=0
                        ),
                        g_lse.ap([[NSG, TILE], [1, gcc]], g * gcc),
                    )

    # ---------------- causal long path: 8-tile groups ----------------
    lb = min(4, gcc, nbmax)
    while gcc % lb:
        lb = lb - 1
    wbatches = [list(range(b, b + lb)) for b in range(0, gcc, lb)]
    wide_l = wide and G % lb == 0 and lb > 1
    GQA = gql
    GBA = GQA * TILE
    NBDA = GQA // KV_SLOTS
    SECA = GBA // SW
    NSA = GQA * gcc
    assert gql in (8, 16) and GBA <= Q_PAD
    use_l = causal and T >= 1024

    def make_rings_l(k, pairs=False):
        r = {
            "s": _Ring([_ps((TILE, SW), f32) for _ in range(ps_s)]),
            "ssb": sb.ring((TILE, SW), f32, (la + 1) * lb * k + ring),
            "p": sb.ring((TILE, SW), bf, ring),
            "vec": sb.ring((TILE, lb), f32, (4 + 2 * k) * (la + 2)),
        }
        if wide_l:
            r["ptw"] = sb.ring((TILE, lb * SW), bf, 2 * k + 1)
            r["c"] = _Ring([_ps((TILE, KV_SLOTS * TILE), f32) for _ in range(ps_w)])
            r["ow"] = _Ring([_ps((TILE, KV_SLOTS * TILE), f32) for _ in range(ps_w)])
        else:
            r["pt"] = sb.ring((TILE, SW), bf, ring)
            r["o"] = _Ring([_ps((TILE, d), f32) for _ in range(ps_o)])
        if pairs:
            r["s"] = _Ring([_ps((TILE, 2 * SW), f32) for _ in range(2)])
            r["ssb"] = sb.ring((TILE, 2 * SW), f32, (la + 1) * lb * (k // 2) + ring // 2)
            r["pair"] = True
        rings["cur"] = r

    def new_state_l(nb):
        if wide_l:
            return (sb.t((TILE, nb), f32), sb.t((TILE, nb), f32), sb.t((d, nb * TILE), f32))
        return new_state(nb)

    def stage_a_l(stt_, nb, q_ap, k_ap, widths, masks):
        sm, sl, sO = stt_
        s_sbs = []
        rowmax = None
        if rings["cur"].get("pair") and len(widths) % 2 == 0 and all(m is None for m in masks):
            for bp in range(len(widths) // 2):
                rm = vec(nb)
                row0, row1 = [], []
                for j in range(nb):
                    s_ps = rings["cur"]["s"].next()
                    for h2 in range(2):
                        nisa.nc_matmul(
                            s_ps.ap([[2 * SW, TILE], [1, SW]], h2 * SW),
                            q_ap(j),
                            k_ap(j, 2 * bp + h2, SW),
                            accumulate=False,
                        )
                    s_sb = rings["cur"]["ssb"].next()
                    nisa.tensor_scalar_reduce(
                        s_sb.ap([[2 * SW, TILE], [1, 2 * SW]]),
                        s_ps.ap([[2 * SW, TILE], [1, 2 * SW]]),
                        nl.multiply,
                        s_pre,
                        nl.maximum,
                        reduce_res=rm.ap([[lb, TILE], [1, 1]], j),
                    )
                    row0.append(_View(s_sb, 2 * SW, 0))
                    row1.append(_View(s_sb, 2 * SW, SW))
                s_sbs.append(row0)
                s_sbs.append(row1)
                if rowmax is None:
                    rowmax = rm
                else:
                    nisa.tensor_tensor(rowmax, rowmax, rm, nl.maximum)
            widths = []
        for b, w in enumerate(widths):
            rm = vec(nb)
            row = []
            for j in range(nb):
                s_ps = rings["cur"]["s"].next()
                nisa.nc_matmul(
                    s_ps.ap([[SW, TILE], [1, w]]), q_ap(j), k_ap(j, b, w), accumulate=False
                )
                s_sb = rings["cur"]["ssb"].next()
                if masks[b] is None:
                    nisa.tensor_scalar_reduce(
                        s_sb.ap([[SW, TILE], [1, w]]),
                        s_ps.ap([[SW, TILE], [1, w]]),
                        nl.multiply,
                        s_pre,
                        nl.maximum,
                        reduce_res=rm.ap([[lb, TILE], [1, 1]], j),
                    )
                else:
                    nisa.range_select(
                        s_sb.ap([[SW, TILE], [1, w]]),
                        s_ps.ap([[SW, TILE], [1, w]]),
                        nl.greater_equal,
                        nl.less_equal,
                        masks[b][0],
                        masks[b][1],
                        reduce_res=rm.ap([[lb, TILE], [1, 1]], j),
                        reduce_op=nl.maximum,
                        range_start=0,
                    )
                    if prescale:
                        _scale_scores(
                            s_sb.ap([[SW, TILE], [1, w]]), rm.ap([[lb, TILE], [1, 1]], j), scale
                        )
                row.append(s_sb)
            s_sbs.append(row)
            if rowmax is None:
                rowmax = rm
            else:
                nisa.tensor_tensor(rowmax, rowmax, rm, nl.maximum)
        m_new = vec(nb)
        nisa.scalar_tensor_tensor(m_new, rowmax, nl.multiply, m_pre, nl.minimum, sm)
        corr = vec(nb)
        nisa.tensor_tensor(corr, m_new, sm, nl.subtract)
        nisa.activation(corr, nl.exp, corr)
        nisa.tensor_copy(sm, m_new)
        return s_sbs, m_new, corr

    def stage_b_l(stt_, nb, v_ap, widths, a_res, fresh=False):
        s_sbs, m_new, corr = a_res
        sm, sl, sO = stt_
        nbk = len(widths)
        sums = vec(nb)
        pts = [rings["cur"]["ptw"].next() for _ in range(nbk)] if wide_l else None
        for j in range(nb):
            if not wide_l:
                o_ps = rings["cur"]["o"].next()
            for b, w in enumerate(widths):
                nu = w // TILE
                p = rings["cur"]["p"].next()
                nisa.activation(
                    p.ap([[SW, TILE], [1, w]]),
                    nl.exp,
                    s_sbs[b][j].ap([[SW, TILE], [1, w]]),
                    bias=m_new.ap([[lb, TILE], [1, 1]], j),
                    scale=p_pre,
                    reduce_op=nl.add,
                    reduce_res=sums.ap([[lb, TILE], [1, 1]], j) if b == nbk - 1 else None,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce if b == 0 else nisa.reduce_cmd.reduce,
                )
                if wide_l:
                    nisa.dma_transpose(
                        dst=pts[b].ap([[lb * SW, TILE], [1, 1], [TILE, nu], [1, TILE]], j * SW),
                        src=p.ap([[SW, TILE], [1, 1], [TILE, nu], [1, TILE]]),
                    )
                else:
                    pt = rings["cur"]["pt"].next()
                    nisa.dma_transpose(
                        dst=pt.ap([[SW, TILE], [1, 1], [TILE, nu], [1, TILE]]),
                        src=p.ap([[SW, TILE], [1, 1], [TILE, nu], [1, TILE]]),
                    )
                    for u in range(nu):
                        nisa.nc_matmul(
                            o_ps,
                            pt.ap([[SW, TILE], [1, TILE]], u * TILE),
                            v_ap(j, b, u),
                            accumulate=(b > 0 or u > 0),
                        )
            if not wide_l:
                o_h = sO.ap([[nb * d, TILE], [1, d]], j * d)
                if fresh:
                    nisa.tensor_copy(o_h, o_ps)
                else:
                    nisa.scalar_tensor_tensor(
                        o_h, o_h, nl.multiply, corr.ap([[lb, TILE], [1, 1]], j), nl.add, o_ps
                    )
        if wide_l:
            if not fresh:
                cb = rings["cur"]["c"].next()
                for j in range(nb):
                    nisa.nc_transpose(
                        cb.ap([[KV_SLOTS * TILE, d], [1, TILE]], j * TILE),
                        corr.ap([[lb, TILE], [0, d]], j),
                    )
            ow = rings["cur"]["ow"].next()
            first = True
            for b, w in enumerate(widths):
                for u in range(w // TILE):
                    nisa.nc_matmul(
                        ow.ap([[KV_SLOTS * TILE, d], [1, nb * TILE]]),
                        v_ap(0, b, u),
                        pts[b].ap([[lb * SW, TILE], [SW, nb], [1, TILE]], u * TILE),
                        accumulate=not first,
                    )
                    first = False
            oT = sO.ap([[nb * TILE, d], [1, nb * TILE]])
            if fresh:
                nisa.tensor_copy(oT, ow.ap([[KV_SLOTS * TILE, d], [1, nb * TILE]]))
            else:
                nisa.tensor_tensor(
                    oT, oT, cb.ap([[KV_SLOTS * TILE, d], [1, nb * TILE]]), nl.multiply
                )
                nisa.tensor_tensor(oT, oT, ow.ap([[KV_SLOTS * TILE, d], [1, nb * TILE]]), nl.add)
        if fresh:
            nisa.tensor_copy(sl, sums)
        else:
            nisa.tensor_tensor(sl, sl, corr, nl.multiply)
            nisa.tensor_tensor(sl, sl, sums, nl.add)

    def finalize_l(sts, o_bf, lse, GQL):
        for g in range(GQL):
            for bi, hs in enumerate(wbatches):
                sm, sl, sO = sts[g][bi]
                nb = len(hs)
                c0 = g * gcc + hs[0]
                rl = vec(nb)
                nisa.reciprocal(rl, sl)
                if not wide_l:
                    nisa.tensor_tensor(
                        o_bf.ap([[NSA * d, TILE], [d, nb], [1, d]], c0 * d),
                        sO.ap([[nb * d, TILE], [d, nb], [1, d]]),
                        rl.ap([[lb, TILE], [1, nb], [0, d]]),
                        nl.multiply,
                    )
                for j in range(nb if wide_l else 0):
                    t_ps = rings["cur"]["c"].next()
                    nisa.nc_transpose(
                        t_ps.ap([[KV_SLOTS * TILE, TILE], [1, d]]),
                        sO.ap([[nb * TILE, d], [1, TILE]], j * TILE),
                    )
                    nisa.tensor_scalar(
                        o_bf.ap([[NSA * d, TILE], [1, d]], (c0 + j) * d),
                        t_ps.ap([[KV_SLOTS * TILE, TILE], [1, d]]),
                        nl.multiply,
                        rl.ap([[lb, TILE], [1, 1]], j),
                    )
                if with_lse:
                    lt = lse.ap([[NSA, TILE], [1, nb]], c0)
                    nisa.activation(lt, nl.log, sl)
                    nisa.tensor_tensor(lt, lt, sm, nl.subtract)

    def alloc_l():
        return {
            "bst": [[new_state_l(len(hs)) for hs in wbatches] for _ in range(GQA)],
            "q": sb.t((d, gcc * GBA), qT.dtype),
            "ks": sb.t((d, Hkcc * GBA), kT.dtype),
            "vs": sb.t((TILE, SECA * KV_SLOTS * Hkcc * d), bf),
            "kd": sb.t((d, Hkcc * GBA), kT.dtype),
            "vd": sb.t((TILE, SECA * KV_SLOTS * Hkcc * d), bf),
            "obf": sb.t((TILE, NSA * d), bf),
            "lse": sb.t((TILE, NSA), f32),
        }

    if use_l:
        b_dbs = sb.t((TILE, GQA), f32)
        for g in range(GQA):
            nisa.tensor_scalar(b_dbs.ap([[GQA, TILE], [1, 1]], g), pposf, nl.add, float(g * TILE))
        BUF = [alloc_l()]
        if sep:
            other = alloc_l()
            mix = dict(BUF[0])
            if sep & 1:
                mix["bst"] = other["bst"]
            if sep & 2:
                for key in ("q", "ks", "vs", "kd", "vd"):
                    mix[key] = other[key]
            if sep & 4:
                for key in ("obf", "lse"):
                    mix[key] = other[key]
            BUF.append(mix)
        else:
            BUF.append(BUF[0])

    def big_items(c, q_ap, passes, bst, first=False):
        """passes: list of (tiles, k_ap, v_ap, widths_of(g), masks_of(g))."""
        items = []
        for tiles, k_ap, v_ap, widths_of, masks_of in passes:
            for g in tiles:
                for bi, hs in enumerate(wbatches):
                    nb = len(hs)

                    def a_fn(
                        g=g, bi=bi, hs=hs, nb=nb, k_ap=k_ap, widths_of=widths_of, masks_of=masks_of
                    ):
                        return stage_a_l(
                            bst[g][bi],
                            nb,
                            lambda j: q_ap(g, hs[j]),
                            lambda j, b, w: k_ap(hs[j], b, w),
                            widths_of(g),
                            masks_of(g),
                        )

                    def b_fn(res, g=g, bi=bi, hs=hs, nb=nb, v_ap=v_ap, widths_of=widths_of):
                        stage_b_l(
                            bst[g][bi],
                            nb,
                            lambda j, b, u: v_ap(hs[j], b, u),
                            widths_of(g),
                            res,
                            first,
                        )

                    items.append((a_fn, b_fn, None))
        pipeline(items)

    def big_body(gi, gtab_l, GQL, B):
        one = nch == 1 and len(wbatches) == 1
        bst, b_q, b_ks, b_vs, b_kd, b_vd, b_obf, b_lse = (
            B[k] for k in ("bst", "q", "ks", "vs", "kd", "vd", "obf", "lse")
        )
        GBL = GQL * TILE
        NBD = GQL // KV_SLOTS
        SECL = GBL // SW
        b_meta = sb.t((1, WG), nl.int32)
        b_bnd = sb.t((TILE, WG), nl.int32)
        b_lqf = sb.t((TILE, 1), f32)
        b_q0f = sb.t((TILE, 1), f32)
        b_db = sb.t((TILE, GQA), f32)
        b_dbb = sb.t((TILE, GQA * NBDA), f32)
        b_x = [sb.t((TILE, 1), f32) for _ in range(GQL)]
        b_y = [sb.t((TILE, 1), f32) for _ in range(GQL)]
        b_idx = [sb.t((TILE, 1), nl.int32) for _ in range(GQL)]
        nisa.dma_copy(
            dst=b_meta, src=gtab_l.ap([[WG, 1], [1, WG]], 0, scalar_offset=gi, indirect_dim=0)
        )
        q0 = nisa.scalar_load(b_meta.ap([[WG, 1], [1, 1]], G_Q0))
        a = nisa.scalar_load(b_meta.ap([[WG, 1], [1, 1]], G_A))
        ke = nisa.scalar_load(b_meta.ap([[WG, 1], [1, 1]], G_KE))
        nisa.dma_copy(
            dst=b_bnd, src=gtab_l.ap([[0, TILE], [1, WG]], 0, scalar_offset=gi, indirect_dim=0)
        )
        nisa.tensor_copy(b_lqf, b_bnd.ap([[WG, TILE], [1, 1]], G_LQ))
        nisa.tensor_copy(b_q0f, b_bnd.ap([[WG, TILE], [1, 1]], G_Q0))
        for g in range(GQL):
            nisa.tensor_tensor(
                b_db.ap([[GQA, TILE], [1, 1]], g),
                b_dbs.ap([[GQA, TILE], [1, 1]], g),
                b_lqf,
                nl.minimum,
            )
            for b in range(g // KV_SLOTS + 1):
                nisa.tensor_scalar(
                    b_dbb.ap([[GQA * NBDA, TILE], [1, 1]], g * NBDA + b),
                    b_db.ap([[GQA, TILE], [1, 1]], g),
                    nl.add,
                    -float(b * SW),
                    op1=nl.maximum,
                    operand1=0.0,
                )
        for g in range(GQL):
            x, y = b_x[g], b_y[g]
            nisa.tensor_scalar(x, pposf, nl.add, float(g * TILE), op1=nl.less_equal, operand1=b_lqf)
            nisa.tensor_scalar(y, b_q0f, nl.add, float(g * TILE - T))
            nisa.tensor_tensor(x, x, y, nl.multiply)
            nisa.scalar_tensor_tensor(x, pposf, nl.add, float(T), nl.add, x)
            nisa.tensor_copy(b_idx[g], x)
        for c in range(nch):
            hq0 = h0 + c * gcc
            kvc = hq0 // G
            for g in range(GQL):
                for stt_ in bst[g]:
                    reset_state(stt_)
            for g in range(GQL):
                nisa.dma_copy(
                    b_q.ap([[gcc * GBA, d], [GBA, gcc], [1, TILE]], g * TILE),
                    qT.ap(
                        [[Tq, d], [d * Tq, gcc], [1, TILE]],
                        hq0 * d * Tq + g * TILE,
                        scalar_offset=q0,
                        indirect_dim=2,
                    ),
                    **(LD2 if (q2 and one and g % 2) else LD),
                )

            def q_ap(g, h):
                return b_q.ap([[gcc * GBA, d], [1, TILE]], h * GBA + g * TILE)

            def run_diag(fresh, c=c, kvc=kvc, q_ap=q_ap):
                make_rings_l(NBD)
                nisa.dma_copy(
                    b_kd.ap([[Hkcc * GBA, d], [GBA, Hkcc], [1, GBL]]),
                    kT.ap(
                        [[Tk, d], [d * Tk, Hkcc], [1, GBL]],
                        kvc * d * Tk,
                        scalar_offset=q0,
                        indirect_dim=2,
                    ),
                    **LD,
                )
                nisa.dma_copy(
                    b_vd.ap(
                        [
                            [SECA * KV_SLOTS * Hkcc * d, TILE],
                            [Hkcc * d, SECL * KV_SLOTS],
                            [1, Hkcc * d],
                        ]
                    ),
                    v.ap(
                        [[KD, TILE], [TILE * KD, SECL * KV_SLOTS], [1, Hkcc * d]],
                        kvc * d,
                        scalar_offset=q0,
                        indirect_dim=0,
                    ),
                    **LD,
                )
                big_items(
                    c,
                    q_ap,
                    bst=bst,
                    first=fresh,
                    passes=[
                        (
                            range(GQL),
                            lambda h, b, w: b_kd.ap(
                                [[Hkcc * GBA, d], [1, w]], g_kvh(c, h) * GBA + b * SW
                            ),
                            lambda h, b, u: b_vd.ap(
                                [[SECA * KV_SLOTS * Hkcc * d, TILE], [1, d]],
                                (b * KV_SLOTS + u) * Hkcc * d + g_kvh(c, h) * d,
                            ),
                            lambda g: [SW] * (g // KV_SLOTS) + [(g % KV_SLOTS + 1) * TILE],
                            lambda g: [
                                (zero_b, b_dbb.ap([[GQA * NBDA, TILE], [1, 1]], g * NBDA + b))
                                for b in range(g // KV_SLOTS + 1)
                            ],
                        )
                    ],
                )

            if one:
                run_diag(True)

            def inner(r, c=c, kvc=kvc):
                make_rings_l(SECL, pairs=pair and nch == 1 and SECL % 2 == 0)
                nisa.dma_copy(
                    b_ks.ap([[Hkcc * GBA, d], [GBA, Hkcc], [1, GBL]]),
                    kT.ap(
                        [[Tk, d], [d * Tk, Hkcc], [1, GBL]],
                        kvc * d * Tk,
                        scalar_offset=r,
                        indirect_dim=2,
                    ),
                    **LD,
                )
                nisa.dma_copy(
                    b_vs.ap(
                        [
                            [SECA * KV_SLOTS * Hkcc * d, TILE],
                            [Hkcc * d, SECL * KV_SLOTS],
                            [1, Hkcc * d],
                        ]
                    ),
                    v.ap(
                        [[KD, TILE], [TILE * KD, SECL * KV_SLOTS], [1, Hkcc * d]],
                        kvc * d,
                        scalar_offset=r,
                        indirect_dim=0,
                    ),
                    **LD,
                )
                big_items(
                    c,
                    q_ap,
                    bst=bst,
                    passes=[
                        (
                            range(GQL),
                            lambda h, b, w: b_ks.ap(
                                [[Hkcc * GBA, d], [1, w]], g_kvh(c, h) * GBA + b * SW
                            ),
                            lambda h, b, u: b_vs.ap(
                                [[SECA * KV_SLOTS * Hkcc * d, TILE], [1, d]],
                                (b * KV_SLOTS + u) * Hkcc * d + g_kvh(c, h) * d,
                            ),
                            lambda g: [SW] * SECL,
                            lambda g: [None] * SECL,
                        )
                    ],
                )

            if one:
                diag_rings = rings["cur"]
                nl.fori_loop(a, ke, inner, step=GBL)
                rings["cur"] = diag_rings
            else:
                nl.fori_loop(a, ke, inner, step=GBL)
                run_diag(False)
            finalize_l(bst, b_obf, b_lse, GQL)
            for g in range(GQL):
                nisa.dma_copy(
                    out.ap(
                        [[HD, TILE], [1, gcc * d]], hq0 * d, vector_offset=b_idx[g], indirect_dim=0
                    ),
                    b_obf.ap([[NSA * d, TILE], [1, gcc * d]], g * gcc * d),
                )
                if with_lse:
                    nisa.dma_copy(
                        lse_t.ap(
                            [[Hq, TILE], [1, gcc]], hq0, vector_offset=b_idx[g], indirect_dim=0
                        ),
                        b_lse.ap([[NSA, TILE], [1, gcc]], g * gcc),
                    )

    if use_l and GQA == 16 and T >= 2048:
        nl.fori_loop(0, n_gl, lambda gi: big_body(gi, gtab_l, 16, BUF[0]))
    if use_l:
        nl.fori_loop(0, n_gm, lambda gi: big_body(gi, gtab_m, 8, BUF[1]))

    if T >= GB:
        nl.fori_loop(0, n_gs, lambda gi: group_body(gi, gtab_s, True))
        nl.fori_loop(0, n_gp, lambda gi: group_body(gi, gtab_p, False))

    # ---------------- lane path ----------------
    lbatches = [list(range(b, min(b + hb, Hc))) for b in range(0, Hc, hb)]
    lst = [[new_state(len(hs)) for hs in lbatches] for _ in range(lanes)]
    for s in range(lanes):
        for stt_ in lst[s]:
            reset_state(stt_)
    LW = lanes * WF
    l_meta = sb.t((1, LW), nl.int32)
    l_bnd = sb.t((TILE, LW), nl.int32)
    l_bndf = sb.t((TILE, LW), f32)
    l_q = [sb.t((d, Hc * TILE), qT.dtype) for _ in range(lanes)]
    l_k = [sb.t((d, Hkc * SW), kT.dtype) for _ in range(lanes)]
    l_v = [sb.t((TILE, KV_SLOTS * Hkc * d), bf) for _ in range(lanes)]
    l_b1 = [sb.t((TILE, 1), f32) for _ in range(lanes)]
    l_b0 = [sb.t((TILE, 1), f32) for _ in range(lanes)] if window else None
    l_rsb = [sb.t((TILE, 1), f32) for _ in range(lanes)]
    l_x = [sb.t((TILE, 1), nl.int32) for _ in range(lanes)]
    l_y = [sb.t((TILE, 1), nl.int32) for _ in range(lanes)]
    l_idx = [sb.t((TILE, 1), nl.int32) for _ in range(lanes)]

    def l_kvh(h):
        return (h0 + h) // G - kv0

    def lane_body(it):
        make_rings()
        nisa.dma_copy(
            dst=l_meta, src=ftab.ap([[LW, 1], [1, LW]], 0, scalar_offset=it, indirect_dim=0)
        )
        nisa.dma_copy(
            dst=l_bnd, src=ftab.ap([[0, TILE], [1, LW]], 0, scalar_offset=it, indirect_dim=0)
        )
        nisa.tensor_copy(l_bndf, l_bnd)
        for s in range(lanes):
            o = s * WF
            q_row = nisa.scalar_load(l_meta.ap([[LW, 1], [1, 1]], o + F_Q))
            kv_row = nisa.scalar_load(l_meta.ap([[LW, 1], [1, 1]], o + F_KV))
            nisa.dma_copy(
                l_q[s].ap([[Hc * TILE, d], [TILE, Hc], [1, TILE]]),
                qT.ap(
                    [[Tq, d], [d * Tq, Hc], [1, TILE]],
                    h0 * d * Tq,
                    scalar_offset=q_row,
                    indirect_dim=2,
                ),
                **LD,
            )
            load_kv_block(l_k[s], l_v[s], kv0, Hkc, kv_row)
            nisa.tensor_scalar(
                l_b1[s],
                pposf,
                nl.add,
                l_bndf.ap([[LW, TILE], [1, 1]], o + F_DG),
                op1=nl.minimum,
                operand1=l_bndf.ap([[LW, TILE], [1, 1]], o + F_LR),
            )
            nisa.tensor_scalar(
                l_rsb[s], l_bndf.ap([[LW, TILE], [1, 1]], o + F_RST), nl.multiply, BIG
            )
            if window:
                # Window lower bound: row + diagonal - (window - 1), and never before the block.
                nisa.tensor_scalar(
                    l_b0[s],
                    pposf,
                    nl.add,
                    l_bndf.ap([[LW, TILE], [1, 1]], o + F_DG),
                    op1=nl.add,
                    operand1=float(1 - window),
                )
                nisa.tensor_scalar(l_b0[s], l_b0[s], nl.maximum, 0.0)

        def store(s):
            o = s * WF
            o_bf = fin["obf"].next()
            lse = fin["lse"].next()
            finalize([lst[s]], lbatches, Hc, Hc, 1, o_bf, lse)
            x, y, idx = l_x[s], l_y[s], l_idx[s]
            nisa.tensor_tensor(x, ppos, l_bnd.ap([[LW, TILE], [1, 1]], o + F_ST), nl.less)
            nisa.tensor_scalar(y, l_bnd.ap([[LW, TILE], [1, 1]], o + F_Q), nl.subtract, T)
            nisa.tensor_tensor(x, x, y, nl.multiply)
            # Rows this step does not finish go to the scratch tail row T + p.
            nisa.scalar_tensor_tensor(idx, ppos, nl.add, T, nl.add, x)
            nisa.dma_copy(
                out.ap([[HD, TILE], [1, Hc * d]], h0 * d, vector_offset=idx, indirect_dim=0), o_bf
            )
            if with_lse:
                nisa.dma_copy(
                    lse_t.ap([[Hq, TILE], [1, Hc]], h0, vector_offset=idx, indirect_dim=0), lse
                )

        fin = {"obf": sb.ring((TILE, Hc * d), bf, 2), "lse": sb.ring((TILE, Hc), f32, 2)}
        items = []
        for s in range(lanes):
            for bi, hs in enumerate(lbatches):
                nb = len(hs)

                def a_fn(s=s, bi=bi, hs=hs, nb=nb):
                    return stage_a(
                        lst[s][bi],
                        nb,
                        lambda j: l_q[s].ap([[Hc * TILE, d], [1, TILE]], hs[j] * TILE),
                        lambda j, w: l_k[s].ap([[Hkc * SW, d], [1, w]], l_kvh(hs[j]) * SW),
                        SW,
                        (l_b0[s] if window else zero_b, l_b1[s]),
                        l_rsb[s],
                    )

                def b_fn(res, s=s, bi=bi, hs=hs, nb=nb):
                    stage_b(
                        lst[s][bi],
                        nb,
                        lambda j, u: l_v[s].ap(
                            [[KV_SLOTS * Hkc * d, TILE], [1, d]], u * Hkc * d + l_kvh(hs[j]) * d
                        ),
                        SW,
                        res,
                        bi + s,
                    )

                after = (lambda s=s: store(s)) if bi == len(lbatches) - 1 else None
                items.append((a_fn, b_fn, after))
        pipeline(items)

    nl.fori_loop(0, n_it, lane_body)
    if not head_major:
        return out, lse_t
    # Final layouts of this core's heads: out (Hq, T, d) and lse (Hq, T).
    out_f = nl.ndarray((Hq, T, d), bf, nl.shared_hbm)
    lse_f = nl.ndarray((Hq, T), f32, nl.shared_hbm)
    for h in range(Hc):
        nisa.dma_copy(
            dst=out_f.ap([[d, T], [1, d]], (h0 + h) * T * d),
            src=out.ap([[HD, T], [1, d]], (h0 + h) * d),
            **DQ,
        )
    fx = sb.ring((TILE, 4 * Hc), f32, 2)
    fc = sb.ring((TILE, 4 * TILE), f32, 2)
    ft = _Ring([_ps((TILE, 4 * TILE), f32) for _ in range(2)])
    for g0 in range(0, nt, 4):
        tiles = list(range(g0, min(nt, g0 + 4)))
        x = fx.next()
        for j, t in enumerate(tiles):
            nisa.dma_copy(
                dst=x.ap([[4 * Hc, P], [1, Hc]], j * Hc),
                src=lse_t.ap([[Hq, P], [1, Hc]], rs[t] * Hq + h0),
                **DQ,
            )
        tp_ = ft.next()
        for j in range(len(tiles)):
            nisa.nc_transpose(
                tp_.ap([[4 * TILE, Hc], [1, P]], j * TILE), x.ap([[4 * Hc, P], [1, Hc]], j * Hc)
            )
        c = fc.next()
        w = len(tiles) * TILE
        nisa.tensor_copy(
            c.ap([[4 * TILE, Hc], [1, w]]),
            tp_.ap([[4 * TILE, Hc], [1, w]]),
            engine=nisa.engine.vector,
        )
        nc_ = len(tiles)
        while nc_ > 1 and rs[tiles[nc_ - 1]] != rs[tiles[0]] + (nc_ - 1) * TILE:
            nc_ = nc_ - 1
        for j0, nj in [(0, nc_)] + [(j, 1) for j in range(nc_, len(tiles))]:
            L = (nj - 1) * TILE + P
            nisa.dma_copy(
                dst=lse_f.ap([[T, Hc], [1, L]], h0 * T + rs[tiles[j0]]),
                src=c.ap([[4 * TILE, Hc], [1, L]], j0 * TILE),
                **DQ,
            )
    return out_f, lse_f


# Backward step table row: q_row, qlo, qhi, kv_row, lo, hi, dg, keep, st, dK|dV store column
BF_Q, BF_QLO, BF_QHI, BF_KV, BF_LO, BF_HI, BF_DG, BF_KEEP, BF_ST, BF_FIRST = range(10)
BW = 10
KB = KV_SLOTS * TILE
# Per-row table fields: dQ write row, dQ add row, row valid, dK|dV row of each key slot
B_RF = 8
BR_W, BR_A, BR_OK, BR_KV = 0, 1, 2, 3
# Finalize block row: window, valid columns [lo, hi), slot, has mask-free steps, has edge steps
B4_WF = 8
B4_W, B4_LO, B4_HI, B4_SLOT, B4_FULL, B4_EDGE = range(6)


# Steps per iteration of the middle loop tier of the 256-row step tables.
BWD_P_MID = 4


def bwd_n_blocks(T, B):
    """Static bound on 512-key blocks: only sequences of more than 128 tokens (at most T // 129)."""
    return T // KB + min(B, T // (TILE + 1))


@nki.jit()
def varlen_attn_flat_bwd(
    q2,
    do2,
    k2,
    v2,
    o2,
    lse,
    tab_w,
    tab_w1,
    tab_f,
    tab_f1,
    tab_p,
    tab_1,
    rows_p,
    rows_1,
    tab_s,
    tab_s1,
    rows_s,
    rows_s1,
    n,
    fin_wp,
    fin_w1,
    fin_part,
    fin_tiny,
    tile_start,
    scale,
    p_items,
    p_wide,
    p_short,
    kv_split,
    n_seq,
    window=0,
    lse_grad=False,
    dq_rows=False,
):
    """Run the packed varlen attention backward over its step tables.

    Args:
        q2, do2, o2: Queries, output gradients and outputs ``(T, Hq * d)``.
        k2, v2: Keys and values ``(T, Hkv * d)``.
        lse: fp32 ``(Hq, T)``; with ``lse_grad``, ``(2 * Hq, T)`` whose second half is the gradient
            of the loss with respect to the natural-log logsumexp.
        tab_*, n, fin_*, tile_start: tables of ``build_schedule_backward``.
        kv_split: Each core owns ``Hkv / lnc`` key heads. Else ``Hkv == 1`` and each core gives
            partial dK and dV sums.
        window: Causal sliding window of the forward (``0``: none). The tables keep only the
            steps that the window touches; the masks drop the keys before it.
        dq_rows: Return dq in natural ``(T, Hq * d)`` rows.

    Returns:
        bf16 dq ``(Hq, d, T)`` (``(T, Hq * d)`` with ``dq_rows``), dk and dv ``(Hkv, d, T)`` with
        the scale applied; fp32 per-core ``(lnc, d, T)`` partials for dk and dv when
        ``Hkv == 1``.
    """
    Hq = lse.shape[0] // 2 if lse_grad else lse.shape[0]
    T = q2.shape[0]
    d = q2.shape[1] // Hq
    Hkv = k2.shape[1] // d
    lnc = nl.num_programs(0)
    pid = nl.program_id(0)
    Hc = Hq // lnc
    h0 = pid * Hc
    if kv_split:
        Hkvc = Hkv // lnc
        kv0 = pid * Hkvc
    else:
        Hkvc = 1
        kv0 = 0
    G = Hc // Hkvc
    HQD = Hq * d
    HKD = Hkv * d
    RW = 2 * Hkvc * d  # one core's dK|dV row
    # Rows not stored by a step go to scratch rows past T, so every DMA stays in bounds.
    NS = n_seq
    # The kernel's own layouts, built by the pre-pass below from the natural inputs: [q | dO]
    # transposed (this core's heads), [k | v] transposed (one copy per core), and [-lse | rowsum(dO
    # * O)] rows.
    qdT = nl.ndarray((2 * Hq, d, T), q2.dtype, nl.hbm)
    kvT = nl.ndarray((lnc * 2 * Hkvc, d, T), k2.dtype, nl.hbm)
    nld = nl.ndarray((T, 2 * Hq), nl.float32, nl.hbm)
    p_wide = tab_w.shape[1] // BW
    p_short = tab_s.shape[1] // BW
    dq32 = nl.ndarray((T + TILE, HQD), nl.float32, nl.hbm)
    # Internal fp32 dK^T|dV^T: one 512-column slot per KV block (NB = T // 512 + n_seq blocks at
    # most), then a scratch slot; a second buffer for the mask-free steps. The final pass merges
    # each block's valid columns into the outputs.
    NB = bwd_n_blocks(T, NS)
    TC = (NB + 1) * KB
    dkv32 = nl.ndarray((lnc * 2 * Hkvc * d, TC), nl.float32, nl.hbm)
    dkvf = nl.ndarray((lnc * 2 * Hkvc * d, TC), nl.float32, nl.hbm)
    TCF = TC
    # Sequences of at most 128 tokens: dK|dV in natural token rows (valid rows scattered, the rest
    # to scratch rows T..T+127), merged into the outputs by the last final pass.
    dkvt = nl.ndarray((T + TILE, lnc * RW), nl.float32, nl.hbm)
    # Outputs: the packed (H, d, T) layout, bf16, softmax scale applied (fp32 per-core partials if
    # Hkv == 1).
    kv_dt = k2.dtype if kv_split else nl.float32
    kv_h = Hkv if kv_split else lnc
    dq_out = nl.ndarray((T, HQD) if dq_rows else (Hq, d, T), k2.dtype, nl.shared_hbm)
    dk_out = nl.ndarray((kv_h, d, T), kv_dt, nl.shared_hbm)
    dv_out = nl.ndarray((kv_h, d, T), kv_dt, nl.shared_hbm)
    kvh0 = kv0 if kv_split else pid

    ci = nl.ndarray((TILE, KB), nl.int32, nl.sbuf)
    nisa.iota(ci, [[1, KB]], 0, channel_multiplier=0)
    cpos = nl.ndarray((TILE, KB), nl.float32, nl.sbuf)
    nisa.tensor_copy(cpos, ci)
    nisa.iota(ci, [[1, KB]], 0, channel_multiplier=-1)
    cmp = nl.ndarray((TILE, KB), nl.float32, nl.sbuf)
    nisa.tensor_copy(cmp, ci)
    ppos = nl.ndarray((TILE, 1), nl.int32, nl.sbuf)
    nisa.iota(ppos, [[0, 1]], 0, channel_multiplier=1)
    pposf = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
    nisa.tensor_copy(pposf, ppos)
    diff = nl.ndarray((TILE, TILE), nl.int32, nl.sbuf)
    nisa.iota(diff, [[1, TILE]], 0, channel_multiplier=-1)
    ident = nl.ndarray((TILE, TILE), k2.dtype, nl.sbuf)
    nisa.tensor_scalar(ident, diff, nl.equal, 0)

    # dK^T | dV^T of the KV window: d partitions x [dK heads | dV heads] x 512 keys.
    acc = nl.ndarray((d, 2 * Hkvc * KB), nl.float32, nl.sbuf)
    nisa.memset(acc, 0.0)

    # dQ starts at zero; every step adds its rows (scratch rows past T for the rest).
    zero = nl.ndarray((TILE, Hc * d), nl.float32, nl.sbuf)
    nisa.memset(zero, 0.0)
    for r0 in range(0, T, TILE):
        nr = min(TILE, T - r0)
        nisa.dma_copy(
            dq32.ap([[HQD, nr], [1, Hc * d]], r0 * HQD + h0 * d),
            zero.ap([[Hc * d, nr], [1, Hc * d]]),
        )

    # Static stores before the dynamic loops: buffers written only inside fori_loops are otherwise
    # not kept live from the call start by the graph's memory plan (several calls in one graph then
    # overlap).
    zkv = nl.ndarray((d, 2 * Hkvc * TILE), nl.float32, nl.sbuf)
    nisa.memset(zkv, 0.0)
    for buf in (dkv32, dkvf):
        nisa.dma_copy(
            buf.ap([[TC, d], [d * TC, 2 * Hkvc], [1, TILE]], pid * 2 * Hkvc * d * TC + NB * KB),
            zkv.ap([[2 * Hkvc * TILE, d], [TILE, 2 * Hkvc], [1, TILE]]),
        )
    zt = nl.ndarray((TILE, RW), nl.float32, nl.sbuf)
    nisa.memset(zt, 0.0)
    nisa.dma_copy(dkvt.ap([[lnc * RW, TILE], [1, RW]], T * lnc * RW + pid * RW), zt)
    zo = nl.ndarray((d, max(Hc, Hkvc) * TILE), kv_dt, nl.sbuf)
    nisa.memset(zo, 0.0)
    zq = nl.ndarray((d, Hc * TILE), k2.dtype, nl.sbuf)
    nisa.memset(zq, 0.0)
    nz = min(TILE, T)
    if dq_rows:
        zr = nl.ndarray((TILE, Hc * d), k2.dtype, nl.sbuf)
        nisa.memset(zr, 0.0)
        nisa.dma_copy(
            dq_out.ap([[HQD, nz], [1, Hc * d]], h0 * d), zr.ap([[Hc * d, nz], [1, Hc * d]])
        )
    else:
        nisa.dma_copy(
            dq_out.ap([[T, d], [d * T, Hc], [1, nz]], h0 * d * T),
            zq.ap([[Hc * TILE, d], [TILE, Hc], [1, nz]]),
        )
    for out_t in (dk_out, dv_out):
        nisa.dma_copy(
            out_t.ap([[T, d], [d * T, Hkvc], [1, nz]], kvh0 * d * T),
            zo.ap([[max(Hc, Hkvc) * TILE, d], [TILE, Hkvc], [1, nz]]),
        )

    # Pre-pass (static, per 128-token tile): transposes on the PE, rowsum(dO * O) on DVE, -lse rows.
    for t in range(-(-T // TILE)):
        r0 = min(t * TILE, T - TILE)
        qo = nl.ndarray((TILE, 3 * Hc * d), q2.dtype, nl.sbuf)  # [q | dO | O] of this core's heads
        for j, src in enumerate((q2, do2, o2)):
            nisa.dma_copy(
                qo.ap([[3 * Hc * d, TILE], [1, Hc * d]], j * Hc * d),
                src.ap([[HQD, TILE], [1, Hc * d]], r0 * HQD + h0 * d),
            )
        kvn = nl.ndarray((TILE, 2 * Hkvc * d), k2.dtype, nl.sbuf)
        for j, src in enumerate((k2, v2)):
            nisa.dma_copy(
                kvn.ap([[2 * Hkvc * d, TILE], [1, Hkvc * d]], j * Hkvc * d),
                src.ap([[HKD, TILE], [1, Hkvc * d]], r0 * HKD + kv0 * d),
            )
        qT = nl.ndarray((d, 2 * Hc * TILE), q2.dtype, nl.sbuf)
        # Up to 4 transposes share one PSUM tile and one copy out.
        for u0 in range(0, 2 * Hc, 4):
            nu = min(4, 2 * Hc - u0)
            tp = nl.ndarray((d, 4 * TILE), q2.dtype, nl.psum)
            for u in range(nu):
                nisa.nc_transpose(
                    tp.ap([[4 * TILE, d], [1, TILE]], u * TILE),
                    qo.ap([[3 * Hc * d, TILE], [1, d]], (u0 + u) * d),
                )
            nisa.tensor_copy(
                qT.ap([[2 * Hc * TILE, d], [1, nu * TILE]], u0 * TILE),
                tp.ap([[4 * TILE, d], [1, nu * TILE]]),
                engine=nisa.engine.vector if (u0 // 4) % 2 else nisa.engine.scalar,
            )
        nisa.dma_copy(
            qdT.ap([[T, d], [Hq * d * T, 2], [d * T, Hc], [1, TILE]], h0 * d * T + r0),
            qT.ap([[2 * Hc * TILE, d], [Hc * TILE, 2], [TILE, Hc], [1, TILE]]),
        )
        kT = nl.ndarray((d, 2 * Hkvc * TILE), k2.dtype, nl.sbuf)
        for u0 in range(0, 2 * Hkvc, 4):
            nu = min(4, 2 * Hkvc - u0)
            tp = nl.ndarray((d, 4 * TILE), k2.dtype, nl.psum)
            for u in range(nu):
                nisa.nc_transpose(
                    tp.ap([[4 * TILE, d], [1, TILE]], u * TILE),
                    kvn.ap([[2 * Hkvc * d, TILE], [1, d]], (u0 + u) * d),
                )
            nisa.tensor_copy(
                kT.ap([[2 * Hkvc * TILE, d], [1, nu * TILE]], u0 * TILE),
                tp.ap([[4 * TILE, d], [1, nu * TILE]]),
                engine=nisa.engine.scalar if (u0 // 4) % 2 else nisa.engine.vector,
            )
        nisa.dma_copy(
            kvT.ap([[T, d], [d * T, 2 * Hkvc], [1, TILE]], pid * 2 * Hkvc * d * T + r0),
            kT.ap([[2 * Hkvc * TILE, d], [TILE, 2 * Hkvc], [1, TILE]]),
        )
        prod = nl.ndarray((TILE, Hc * d), nl.float32, nl.sbuf)
        nisa.tensor_tensor(
            prod,
            qo.ap([[3 * Hc * d, TILE], [1, Hc * d]], Hc * d),
            qo.ap([[3 * Hc * d, TILE], [1, Hc * d]], 2 * Hc * d),
            nl.multiply,
        )
        ldt = nl.ndarray((TILE, 2 * Hc), nl.float32, nl.sbuf)
        nisa.tensor_reduce(
            ldt.ap([[2 * Hc, TILE], [1, Hc]], Hc),
            nl.add,
            prod.ap([[Hc * d, TILE], [d, Hc], [1, d]]),
            axis=2,
        )
        lt = nl.ndarray((TILE, Hc), nl.float32, nl.sbuf)
        nisa.dma_copy(lt, lse.ap([[1, TILE], [T, Hc]], h0 * T + r0))
        nisa.tensor_scalar(ldt.ap([[2 * Hc, TILE], [1, Hc]], 0), lt, nl.multiply, -1.0)
        if lse_grad:
            # d lse adds P * d lse to dS: the same as rowsum(dO * O) - d lse.
            dl = nl.ndarray((TILE, Hc), nl.float32, nl.sbuf)
            nisa.dma_copy(dl, lse.ap([[1, TILE], [T, Hc]], (Hq + h0) * T + r0))
            nisa.tensor_tensor(
                ldt.ap([[2 * Hc, TILE], [1, Hc]], Hc),
                ldt.ap([[2 * Hc, TILE], [1, Hc]], Hc),
                dl,
                nl.subtract,
            )
        nisa.dma_copy(
            nld.ap([[2 * Hq, TILE], [Hq, 2], [1, Hc]], r0 * 2 * Hq + h0),
            ldt.ap([[2 * Hc, TILE], [Hc, 2], [1, Hc]]),
        )

    NN = n.shape[1]
    n_sb = nl.ndarray((1, NN), nl.int32, nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n)
    n_regs = [nisa.register_alloc() for _ in range(NN)]
    for r in range(NN):
        nisa.register_load(n_regs[r], n_sb.ap([[NN, 1], [1, 1]], r))

    def load(tab, rw, rows, p, i, ns=KV_SLOTS):
        kw = ns * TILE
        rt = nl.ndarray((TILE, B_RF), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=rt,
            src=rows.ap(
                [[B_RF, TILE], [1, B_RF]], p * TILE * B_RF, scalar_offset=i, indirect_dim=0
            ),
        )
        bnd = nl.ndarray((TILE, BW), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=bnd, src=tab.ap([[0, TILE], [1, BW]], p * BW, scalar_offset=i, indirect_dim=0)
        )
        q_row = nisa.register_alloc()
        nisa.register_load(q_row, bnd.ap([[BW, 1], [1, 1]], BF_Q))
        kv_row = nisa.register_alloc()
        nisa.register_load(kv_row, bnd.ap([[BW, 1], [1, 1]], BF_KV))
        dst_reg = nisa.register_alloc()
        nisa.register_load(dst_reg, bnd.ap([[BW, 1], [1, 1]], BF_FIRST))
        # q|dO and k|v transposed in one DMA each; q|dO natural rows in one DMA.
        qdT_sb = nl.ndarray((d, 2 * Hc * TILE), qdT.dtype, nl.sbuf)
        nisa.dma_copy(
            qdT_sb.ap([[2 * Hc * TILE, d], [Hc * TILE, 2], [TILE, Hc], [1, TILE]]),
            qdT.ap(
                [[T, d], [Hq * d * T, 2], [d * T, Hc], [1, TILE]],
                h0 * d * T,
                scalar_offset=q_row,
                indirect_dim=2,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        qd_sb = nl.ndarray((TILE, 2 * Hc * d), q2.dtype, nl.sbuf)
        for j, src in enumerate((q2, do2)):
            nisa.dma_copy(
                qd_sb.ap([[2 * Hc * d, TILE], [1, Hc * d]], j * Hc * d),
                src.ap([[HQD, TILE], [1, Hc * d]], h0 * d, scalar_offset=q_row, indirect_dim=0),
                dge_mode=nisa.dge_mode.hwdge,
            )
        ld_sb = nl.ndarray((TILE, 2 * Hc), nl.float32, nl.sbuf)
        nisa.dma_copy(
            ld_sb.ap([[2 * Hc, TILE], [Hc, 2], [1, Hc]]),
            nld.ap([[2 * Hq, TILE], [Hq, 2], [1, Hc]], h0, scalar_offset=q_row, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
        )
        kvT_sb = nl.ndarray((d, 2 * Hkvc * kw), kvT.dtype, nl.sbuf)
        nisa.dma_copy(
            kvT_sb.ap([[2 * Hkvc * kw, d], [Hkvc * kw, 2], [kw, Hkvc], [1, kw]]),
            kvT.ap(
                [[T, d], [Hkvc * d * T, 2], [d * T, Hkvc], [1, kw]],
                pid * 2 * Hkvc * d * T,
                scalar_offset=kv_row,
                indirect_dim=2,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        k_sb = nl.ndarray((TILE, ns * Hkvc * d), k2.dtype, nl.sbuf)
        nisa.dma_copy(
            k_sb.ap([[ns * Hkvc * d, TILE], [Hkvc * d, ns], [1, Hkvc * d]]),
            k2.ap(
                [[HKD, TILE], [TILE * HKD, ns], [1, Hkvc * d]],
                kv0 * d,
                scalar_offset=kv_row,
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        return bnd, rt, qdT_sb, qd_sb, ld_sb, kvT_sb, k_sb, dst_reg

    def col(t, f):
        return t.ap([[BW, TILE], [1, 1]], f)

    def compute(bnd, rt, qdT_sb, qd_sb, ld_sb, kvT_sb, k_sb, dst_reg, ns=KV_SLOTS):
        kw = ns * TILE
        short = ns < KV_SLOTS
        bf = nl.ndarray((TILE, BW), nl.float32, nl.sbuf)
        nisa.tensor_copy(bf, bnd)
        # bias = 0 where lo <= c < hi and c - p <= dg, else -BIG. One mask for all heads.
        ok = nl.ndarray((TILE, kw), nl.float32, nl.sbuf)
        nisa.tensor_scalar(ok, cpos.ap([[KB, TILE], [1, kw]]), nl.greater_equal, col(bf, BF_LO))
        nisa.scalar_tensor_tensor(
            ok, cpos.ap([[KB, TILE], [1, kw]]), nl.less, col(bf, BF_HI), nl.multiply, ok
        )
        nisa.scalar_tensor_tensor(
            ok, cmp.ap([[KB, TILE], [1, kw]]), nl.less_equal, col(bf, BF_DG), nl.multiply, ok
        )
        if window:
            # Window: c - p >= dg - (window - 1).
            dgw = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
            nisa.tensor_scalar(dgw, col(bf, BF_DG), nl.add, float(1 - window))
            nisa.scalar_tensor_tensor(
                ok, cmp.ap([[KB, TILE], [1, kw]]), nl.greater_equal, dgw, nl.multiply, ok
            )
        bias = nl.ndarray((TILE, kw), k2.dtype, nl.sbuf)
        nisa.tensor_scalar(bias, ok, nl.subtract, 1.0, op1=nl.multiply, operand1=BIG)
        # Row bias: -lse on rows qlo <= p < qhi, -BIG elsewhere.
        rok = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
        nisa.tensor_scalar(
            rok,
            rt.ap([[B_RF, TILE], [1, 1]], BR_OK),
            nl.subtract,
            1.0,
            op1=nl.multiply,
            operand1=BIG,
        )
        rb = nl.ndarray((TILE, Hc), nl.float32, nl.sbuf)
        nisa.tensor_scalar(rb, ld_sb.ap([[2 * Hc, TILE], [1, Hc]], 0), nl.add, rok)

        dq_sb = nl.ndarray((TILE, Hc * d), nl.float32, nl.sbuf)
        # Same software pipeline as compute_w, one unit per head.
        units = [(g, g * G + i) for g in range(Hkvc) for i in range(G)]
        st = {}

        def stage_a(t):
            g, h = units[t]
            s_ps = nl.ndarray((TILE, kw), nl.float32, nl.psum)
            nisa.nc_matmul(
                s_ps,
                qdT_sb.ap([[2 * Hc * TILE, d], [1, TILE]], h * TILE),
                kvT_sb.ap([[2 * Hkvc * kw, d], [1, kw]], g * kw),
                accumulate=False,
            )
            nisa.nc_matmul(s_ps, ident, bias, accumulate=True)
            dp_ps = nl.ndarray((TILE, kw), nl.float32, nl.psum)
            nisa.nc_matmul(
                dp_ps,
                qdT_sb.ap([[2 * Hc * TILE, d], [1, TILE]], (Hc + h) * TILE),
                kvT_sb.ap([[2 * Hkvc * kw, d], [1, kw]], (Hkvc + g) * kw),
                accumulate=False,
            )
            p_sb = nl.ndarray((TILE, kw), k2.dtype, nl.sbuf)
            nisa.activation(p_sb, nl.exp, s_ps, bias=rb.ap([[Hc, TILE], [1, 1]], h), scale=scale)
            ds_sb = nl.ndarray((TILE, kw), k2.dtype, nl.sbuf)
            nisa.scalar_tensor_tensor(
                ds_sb,
                dp_ps,
                nl.subtract,
                ld_sb.ap([[2 * Hc, TILE], [1, 1]], Hc + h),
                nl.multiply,
                p_sb,
            )
            st[t] = [p_sb, ds_sb, None]

        def stage_b(t):
            ds_sb = st[t][1]
            dsT_ps = nl.ndarray((TILE, kw), k2.dtype, nl.psum)
            for u in range(ns):
                nisa.nc_transpose(
                    dsT_ps.ap([[kw, TILE], [1, TILE]], u * TILE),
                    ds_sb.ap([[kw, TILE], [1, TILE]], u * TILE),
                )
            dsT = nl.ndarray((TILE, kw), k2.dtype, nl.sbuf)
            nisa.activation(dsT, nl.copy, dsT_ps)
            st[t][2] = dsT

        def stage_c(t):
            g, h = units[t]
            dsT = st[t][2]
            dq_ps = nl.ndarray((TILE, d), nl.float32, nl.psum)
            for u in range(ns):
                nisa.nc_matmul(
                    dq_ps,
                    dsT.ap([[kw, TILE], [1, TILE]], u * TILE),
                    k_sb.ap([[ns * Hkvc * d, TILE], [1, d]], u * Hkvc * d + g * d),
                    accumulate=(u > 0),
                )
            nisa.activation(dq_sb.ap([[Hc * d, TILE], [1, d]], h * d), nl.copy, dq_ps)

        n_u = len(units)
        for t in range(n_u + 2):
            if t < n_u:
                stage_a(t)
            if 0 <= t - 1 < n_u:
                stage_b(t - 1)
            if 0 <= t - 2 < n_u:
                stage_c(t - 2)
        if short:
            # Natural layout (keys on partitions): dV = P^T dO, dK = dS^T Q, summed over the group's
            # heads.
            rowt = nl.ndarray((TILE, RW), nl.float32, nl.sbuf)
            for g in range(Hkvc):
                mine = [t for t in range(n_u) if units[t][0] == g]
                for which in (0, 1):
                    ps = nl.ndarray((TILE, d), nl.float32, nl.psum)
                    for j, t in enumerate(mine):
                        h = units[t][1]
                        nisa.nc_matmul(
                            ps,
                            st[t][1 - which],
                            qd_sb.ap([[2 * Hc * d, TILE], [1, d]], (which * Hc + h) * d),
                            accumulate=(j > 0),
                        )
                    nisa.activation(
                        rowt.ap([[RW, TILE], [1, d]], (which * Hkvc + g) * d), nl.copy, ps
                    )
        for g in range(Hkvc if not short else 0):
            mine = [t for t in range(n_u) if units[t][0] == g]
            dv_ps = nl.ndarray((d, kw), nl.float32, nl.psum)
            dk_ps = nl.ndarray((d, kw), nl.float32, nl.psum)
            for j, t in enumerate(mine):
                nisa.nc_matmul(
                    dv_ps,
                    qd_sb.ap([[2 * Hc * d, TILE], [1, d]], (Hc + units[t][1]) * d),
                    st[t][0],
                    accumulate=(j > 0),
                )
            for j, t in enumerate(mine):
                nisa.nc_matmul(
                    dk_ps,
                    qd_sb.ap([[2 * Hc * d, TILE], [1, d]], units[t][1] * d),
                    st[t][1],
                    accumulate=(j > 0),
                )
            for which, ps in ((0, dk_ps), (1, dv_ps)):
                a_v = acc.ap([[2 * Hkvc * KB, d], [1, KB]], (which * Hkvc + g) * KB)
                nisa.scalar_tensor_tensor(
                    a_v, a_v, nl.multiply, bf.ap([[BW, d], [1, 1]], BF_KEEP), nl.add, ps
                )

        # dQ rows qlo <= p < qhi: added to the zero-initialized buffer.
        idx_a = rt.ap([[B_RF, TILE], [1, 1]], BR_A)
        dst = dq32.ap([[HQD, TILE], [1, Hc * d]], h0 * d, vector_offset=idx_a, indirect_dim=0)
        nisa.dma_compute(dst, [dst, dq_sb], nl.add)

        if short:
            # Valid key rows = valid query rows of the window: the same per-row index as dQ.
            nisa.dma_copy(
                dkvt.ap([[lnc * RW, TILE], [1, RW]], pid * RW, vector_offset=idx_a, indirect_dim=0),
                rowt,
            )
            return
        # dK|dV of the whole window in one hardware-DGE store at the table's row (scratch before the
        # block's last step).
        nisa.dma_copy(
            dkv32.ap(
                [[TC, d], [d * TC, 2 * Hkvc], [1, kw]],
                pid * 2 * Hkvc * d * TC,
                scalar_offset=dst_reg,
                indirect_dim=1,
            ),
            acc.ap([[2 * Hkvc * KB, d], [KB, 2 * Hkvc], [1, KB]]),
            dge_mode=nisa.dge_mode.hwdge,
        )

    # 256-row query windows (sequences of at least 256 tokens): two query tiles share the step's K/V
    # loads and its dK/dV accumulation.
    QW = 2 * TILE

    def alloc_w():
        return {
            "bnd": nl.ndarray((TILE, BW), nl.int32, nl.sbuf),
            "qdT_sb": nl.ndarray((d, 2 * Hc * QW), qdT.dtype, nl.sbuf),
            "qd_sb": nl.ndarray((TILE, 2 * 2 * Hc * d), q2.dtype, nl.sbuf),
            "ld_sb": nl.ndarray((TILE, 2 * 2 * Hc), nl.float32, nl.sbuf),
            "kvT_sb": nl.ndarray((d, 2 * Hkvc * KB), kvT.dtype, nl.sbuf),
            "k_sb": nl.ndarray((TILE, KV_SLOTS * Hkvc * d), k2.dtype, nl.sbuf),
        }

    def load_w(tab, rw, p, i, buf=None):
        b = buf or alloc_w()
        rt = None
        bnd = b["bnd"]
        nisa.dma_copy(
            dst=bnd, src=tab.ap([[0, TILE], [1, BW]], p * BW, scalar_offset=i, indirect_dim=0)
        )
        q_row = nisa.register_alloc()
        nisa.register_load(q_row, bnd.ap([[BW, 1], [1, 1]], BF_Q))
        kv_row = nisa.register_alloc()
        nisa.register_load(kv_row, bnd.ap([[BW, 1], [1, 1]], BF_KV))
        dst_reg = nisa.register_alloc()
        nisa.register_load(dst_reg, bnd.ap([[BW, 1], [1, 1]], BF_FIRST))
        qdT_sb = b["qdT_sb"]
        nisa.dma_copy(
            qdT_sb.ap([[2 * Hc * QW, d], [Hc * QW, 2], [QW, Hc], [1, QW]]),
            qdT.ap(
                [[T, d], [Hq * d * T, 2], [d * T, Hc], [1, QW]],
                h0 * d * T,
                scalar_offset=q_row,
                indirect_dim=2,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        qd_sb = b["qd_sb"]
        for j, src in enumerate((q2, do2)):
            nisa.dma_copy(
                qd_sb.ap([[4 * Hc * d, TILE], [2 * Hc * d, 2], [1, Hc * d]], j * Hc * d),
                src.ap(
                    [[HQD, TILE], [TILE * HQD, 2], [1, Hc * d]],
                    h0 * d,
                    scalar_offset=q_row,
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
        ld_sb = b["ld_sb"]
        nisa.dma_copy(
            ld_sb.ap([[4 * Hc, TILE], [2 * Hc, 2], [Hc, 2], [1, Hc]]),
            nld.ap(
                [[2 * Hq, TILE], [TILE * 2 * Hq, 2], [Hq, 2], [1, Hc]],
                h0,
                scalar_offset=q_row,
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        kvT_sb = b["kvT_sb"]
        nisa.dma_copy(
            kvT_sb.ap([[2 * Hkvc * KB, d], [Hkvc * KB, 2], [KB, Hkvc], [1, KB]]),
            kvT.ap(
                [[T, d], [Hkvc * d * T, 2], [d * T, Hkvc], [1, KB]],
                pid * 2 * Hkvc * d * T,
                scalar_offset=kv_row,
                indirect_dim=2,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        k_sb = b["k_sb"]
        nisa.dma_copy(
            k_sb.ap([[KV_SLOTS * Hkvc * d, TILE], [Hkvc * d, KV_SLOTS], [1, Hkvc * d]]),
            k2.ap(
                [[HKD, TILE], [TILE * HKD, KV_SLOTS], [1, Hkvc * d]],
                kv0 * d,
                scalar_offset=kv_row,
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        return bnd, rt, qdT_sb, qd_sb, ld_sb, kvT_sb, k_sb, dst_reg

    def from_buf(b):
        dst_reg = nisa.register_alloc()
        nisa.register_load(dst_reg, b["bnd"].ap([[BW, 1], [1, 1]], BF_FIRST))
        return b["bnd"], None, b["qdT_sb"], b["qd_sb"], b["ld_sb"], b["kvT_sb"], b["k_sb"], dst_reg

    def compute_w(bnd, rt, qdT_sb, qd_sb, ld_sb, kvT_sb, k_sb, dst_reg, full=False):
        bf = nl.ndarray((TILE, BW), nl.float32, nl.sbuf)
        nisa.tensor_copy(bf, bnd)
        biases, rbs = [], []
        for h2 in range(0 if full else 2):
            dg2 = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
            nisa.tensor_scalar(dg2, col(bf, BF_DG), nl.add, float(TILE * h2))
            ok = nl.ndarray((TILE, KB), nl.float32, nl.sbuf)
            nisa.tensor_scalar(ok, cpos, nl.greater_equal, col(bf, BF_LO))
            nisa.scalar_tensor_tensor(ok, cpos, nl.less, col(bf, BF_HI), nl.multiply, ok)
            nisa.scalar_tensor_tensor(ok, cmp, nl.less_equal, dg2, nl.multiply, ok)
            if window:
                dgw = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
                nisa.tensor_scalar(dgw, dg2, nl.add, float(1 - window))
                nisa.scalar_tensor_tensor(ok, cmp, nl.greater_equal, dgw, nl.multiply, ok)
            bias = nl.ndarray((TILE, KB), k2.dtype, nl.sbuf)
            nisa.tensor_scalar(bias, ok, nl.subtract, 1.0, op1=nl.multiply, operand1=BIG)
            # Row bias: 0 on the valid rows qlo <= p < qhi of this half, -BIG elsewhere.
            pr = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
            nisa.tensor_scalar(pr, pposf, nl.add, float(TILE * h2))
            rok = nl.ndarray((TILE, 1), nl.float32, nl.sbuf)
            nisa.tensor_scalar(rok, pr, nl.greater_equal, col(bf, BF_QLO))
            nisa.scalar_tensor_tensor(rok, pr, nl.less, col(bf, BF_QHI), nl.multiply, rok)
            nisa.tensor_scalar(rok, rok, nl.subtract, 1.0, op1=nl.multiply, operand1=BIG)
            rb = nl.ndarray((TILE, Hc), nl.float32, nl.sbuf)
            nisa.tensor_scalar(rb, ld_sb.ap([[4 * Hc, TILE], [1, Hc]], h2 * 2 * Hc), nl.add, rok)
            biases.append(bias)
            rbs.append(rb)

        dq_sb = nl.ndarray((TILE, 2 * Hc * d), nl.float32, nl.sbuf)
        # dQ of every unit of the step in one PSUM tile (at most 4 KiB per partition). Unit slots of
        # DS columns so that no unit's d columns cross a 2 KiB PSUM bank (d = 96, 80, 72: 128).
        DS = d if KB % d == 0 else TILE
        dq_one = 2 * Hc * DS <= 1024
        dq_all = nl.ndarray((TILE, 2 * Hc * DS), nl.float32, nl.psum) if dq_one else None
        # Software pipeline over (head, half) units: the PE runs unit t's scores while unit t-1's dS
        # is transposed and unit t-2's dQ is formed, so it is not waiting on the exp / dS of the
        # same unit.
        units = [(g, g * G + i, h2) for g in range(Hkvc) for i in range(G) for h2 in range(2)]
        st = {}

        def stage_a(t):
            g, h, h2 = units[t]
            s_ps = nl.ndarray((TILE, KB), nl.float32, nl.psum)
            nisa.nc_matmul(
                s_ps,
                qdT_sb.ap([[2 * Hc * QW, d], [1, TILE]], h * QW + h2 * TILE),
                kvT_sb.ap([[2 * Hkvc * KB, d], [1, KB]], g * KB),
                accumulate=False,
            )
            if not full:
                nisa.nc_matmul(s_ps, ident, biases[h2], accumulate=True)
            dp_ps = nl.ndarray((TILE, KB), nl.float32, nl.psum)
            nisa.nc_matmul(
                dp_ps,
                qdT_sb.ap([[2 * Hc * QW, d], [1, TILE]], (Hc + h) * QW + h2 * TILE),
                kvT_sb.ap([[2 * Hkvc * KB, d], [1, KB]], (Hkvc + g) * KB),
                accumulate=False,
            )
            p_sb = nl.ndarray((TILE, KB), k2.dtype, nl.sbuf)
            nisa.activation(
                p_sb,
                nl.exp,
                s_ps,
                bias=ld_sb.ap([[4 * Hc, TILE], [1, 1]], h2 * 2 * Hc + h)
                if full
                else rbs[h2].ap([[Hc, TILE], [1, 1]], h),
                scale=scale,
            )
            ds_sb = nl.ndarray((TILE, KB), k2.dtype, nl.sbuf)
            nisa.scalar_tensor_tensor(
                ds_sb,
                dp_ps,
                nl.subtract,
                ld_sb.ap([[4 * Hc, TILE], [1, 1]], h2 * 2 * Hc + Hc + h),
                nl.multiply,
                p_sb,
            )
            st[t] = [p_sb, ds_sb, None]

        def stage_b(t):
            ds_sb = st[t][1]
            dsT_ps = nl.ndarray((TILE, KB), k2.dtype, nl.psum)
            for u in range(KV_SLOTS):
                nisa.nc_transpose(
                    dsT_ps.ap([[KB, TILE], [1, TILE]], u * TILE),
                    ds_sb.ap([[KB, TILE], [1, TILE]], u * TILE),
                )
            dsT = nl.ndarray((TILE, KB), k2.dtype, nl.sbuf)
            # ACT runs the exp of every unit: every other unit's PSUM copy goes to DVE.
            if t % 2:
                nisa.tensor_copy(dsT, dsT_ps, engine=nisa.engine.vector)
            else:
                nisa.activation(dsT, nl.copy, dsT_ps)
            st[t][2] = dsT

        def stage_c(t):
            g, h, h2 = units[t]
            dsT = st[t][2]
            o = h2 * Hc * d + h * d
            dq_ps = (
                dq_all.ap([[2 * Hc * DS, TILE], [1, d]], (h2 * Hc + h) * DS)
                if dq_one
                else nl.ndarray((TILE, d), nl.float32, nl.psum)
            )
            for u in range(KV_SLOTS):
                nisa.nc_matmul(
                    dq_ps,
                    dsT.ap([[KB, TILE], [1, TILE]], u * TILE),
                    k_sb.ap([[KV_SLOTS * Hkvc * d, TILE], [1, d]], u * Hkvc * d + g * d),
                    accumulate=(u > 0),
                )
            if not dq_one:
                nisa.activation(dq_sb.ap([[2 * Hc * d, TILE], [1, d]], o), nl.copy, dq_ps)

        n_u = len(units)
        for t in range(n_u + 2):
            if t < n_u:
                stage_a(t)
            if 0 <= t - 1 < n_u:
                stage_b(t - 1)
            if 0 <= t - 2 < n_u:
                stage_c(t - 2)
        for g in range(Hkvc):
            mine = [t for t in range(n_u) if units[t][0] == g]
            dv_ps = nl.ndarray((d, KB), nl.float32, nl.psum)
            dk_ps = nl.ndarray((d, KB), nl.float32, nl.psum)
            for j, t in enumerate(mine):
                _, h, h2 = units[t]
                nisa.nc_matmul(
                    dv_ps,
                    qd_sb.ap([[4 * Hc * d, TILE], [1, d]], h2 * 2 * Hc * d + (Hc + h) * d),
                    st[t][0],
                    accumulate=(j > 0),
                )
            for j, t in enumerate(mine):
                _, h, h2 = units[t]
                nisa.nc_matmul(
                    dk_ps,
                    qd_sb.ap([[4 * Hc * d, TILE], [1, d]], h2 * 2 * Hc * d + h * d),
                    st[t][1],
                    accumulate=(j > 0),
                )
            for which, ps in ((0, dk_ps), (1, dv_ps)):
                a_v = acc.ap([[2 * Hkvc * KB, d], [1, KB]], (which * Hkvc + g) * KB)
                nisa.scalar_tensor_tensor(
                    a_v, a_v, nl.multiply, bf.ap([[BW, d], [1, 1]], BF_KEEP), nl.add, ps
                )
        # dQ += this step's rows: the window's 256 rows are contiguous and rows outside the valid
        # range add exact zeros (their P and dS are 0), so one hardware-DGE load, an add and one
        # hardware-DGE store do it.
        q_reg = nisa.register_alloc()
        nisa.register_load(q_reg, bnd.ap([[BW, 1], [1, 1]], BF_Q))
        win = dq32.ap(
            [[HQD, TILE], [TILE * HQD, 2], [1, Hc * d]], h0 * d, scalar_offset=q_reg, indirect_dim=0
        )
        cur = nl.ndarray((TILE, 2 * Hc * d), nl.float32, nl.sbuf)
        cur3 = cur.ap([[2 * Hc * d, TILE], [Hc * d, 2], [1, Hc * d]])
        nisa.dma_copy(cur3, win, dge_mode=nisa.dge_mode.hwdge)
        for h2 in range(2):
            seg = cur.ap([[2 * Hc * d, TILE], [d, Hc], [1, d]], h2 * Hc * d)
            if dq_one:
                part = dq_all.ap([[2 * Hc * DS, TILE], [DS, Hc], [1, d]], h2 * Hc * DS)
            else:
                part = dq_sb.ap([[2 * Hc * d, TILE], [d, Hc], [1, d]], h2 * Hc * d)
            if h2 or not dq_one:
                nisa.tensor_tensor(
                    seg, part, seg, nl.add, engine=nisa.engine.vector if h2 else nisa.engine.gpsimd
                )
            else:
                # ACT moves this half out of PSUM, GpSimd adds it.
                tmp = dq_sb.ap([[2 * Hc * d, TILE], [d, Hc], [1, d]], 0)
                nisa.activation(tmp, nl.copy, part)
                nisa.tensor_tensor(seg, tmp, seg, nl.add, engine=nisa.engine.gpsimd)
        nisa.dma_copy(win, cur3, dge_mode=nisa.dge_mode.hwdge)
        out_t, tc = (dkvf, TCF) if full else (dkv32, TC)
        nisa.dma_copy(
            out_t.ap(
                [[tc, d], [d * tc, 2 * Hkvc], [1, KB]],
                pid * 2 * Hkvc * d * tc,
                scalar_offset=dst_reg,
                indirect_dim=1,
            ),
            acc.ap([[2 * Hkvc * KB, d], [KB, 2 * Hkvc], [1, KB]]),
            dge_mode=nisa.dge_mode.hwdge,
        )

    # 256-row loops: P steps per iteration in three tiers (P_big, BWD_P_MID, 1); i is the first
    # step's row in the one-step tables. Each step's loads are issued one step ahead of its compute,
    # so only two steps' inputs are live in SBUF whatever P is. The next iteration's first step is
    # loaded into `pre` (SBUF that lives across iterations) right after this iteration's first step
    # is computed, so no iteration starts by waiting for its own loads. The step tables have p_wide
    # spare rows past their last step for the last iteration's look-ahead.
    pre = alloc_w()
    zi = nl.ndarray((1, 1), nl.int32, nl.sbuf)
    nisa.memset(zi, 0)
    zreg = nisa.register_alloc()
    nisa.register_load(zreg, zi)

    def tier(tab1, P, full):
        def body(i):
            cur = from_buf(pre)
            for p in range(P):
                nxt = load_w(tab1, BW, p + 1, i) if p + 1 < P else None
                compute_w(*cur, full=full)
                if p == 0:
                    load_w(tab1, BW, P, i, buf=pre)
                cur = nxt

        return body

    for k0, tab1, full in ((0, tab_w1, False), (3, tab_f1, True)):
        # Each iteration prefetches the row after its last step, which is also the next tier's first
        # row, so only the table's first tier needs a load before its loop.
        load_w(tab1, BW, 0, zreg, buf=pre)
        for lo, hi, P in (
            (0, n_regs[k0], p_wide),
            (n_regs[k0], n_regs[k0 + 1], BWD_P_MID),
            (n_regs[k0 + 1], n_regs[k0 + 2], 1),
        ):
            nl.fori_loop(lo, hi, tier(tab1, P, full), step=P)

    def body_main(i):
        items = [load(tab_p, p_items * BW, rows_p, p, i) for p in range(p_items)]
        for item in items:
            compute(*item)

    nl.fori_loop(0, n_regs[6], body_main)
    nl.fori_loop(n_regs[7], n_regs[8], lambda i: compute(*load(tab_1, BW, rows_1, 0, i)))

    # Sequences of at most 128 tokens: one step each, 128-key window.
    def body_short(i):
        items = [load(tab_s, p_short * BW, rows_s, p, i, ns=1) for p in range(p_short)]
        for item in items:
            compute(*item, ns=1)

    nl.fori_loop(0, n_regs[9], body_short)
    nl.fori_loop(
        n_regs[10], n_regs[11], lambda i: compute(*load(tab_s1, BW, rows_s1, 0, i, ns=1), ns=1)
    )

    # Final pass 1: dQ (natural fp32 rows) -> scale, cast, PE transpose -> (H, d, T) columns, PF
    # tiles of 128 tokens per loop iteration (the last tile moved back to end at T).
    WT = min(TILE, T)
    PF = tile_start.shape[1]
    n_g = tile_start.shape[0]

    # Every SBUF tile that a DMA reads or writes gets its own region per item of the loop iteration,
    # so no buffer is reused while a DMA on it may still be in flight.
    def fin_dq(i):
        ts_sb = nl.ndarray((1, PF), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=ts_sb, src=tile_start.ap([[PF, 1], [1, PF]], 0, scalar_offset=i, indirect_dim=0)
        )
        regs = [nisa.register_alloc() for _ in range(PF)]
        for f in range(PF):
            nisa.register_load(regs[f], ts_sb.ap([[PF, 1], [1, 1]], f))
        q_all = nl.ndarray((TILE, PF * Hc * d), nl.float32, nl.sbuf)
        t_all = nl.ndarray((d, PF * Hc * TILE), k2.dtype, nl.sbuf)
        for f in range(PF):
            nisa.dma_copy(
                q_all.ap([[PF * Hc * d, TILE], [1, Hc * d]], f * Hc * d),
                dq32.ap([[HQD, TILE], [1, Hc * d]], h0 * d, scalar_offset=regs[f], indirect_dim=0),
                dge_mode=nisa.dge_mode.hwdge,
            )
        for f in range(PF):
            cast = nl.ndarray((TILE, Hc * d), k2.dtype, nl.sbuf)
            nisa.activation(
                cast, nl.copy, q_all.ap([[PF * Hc * d, TILE], [1, Hc * d]], f * Hc * d), scale=scale
            )
            if dq_rows:
                nisa.dma_copy(
                    dq_out.ap(
                        [[HQD, TILE], [1, Hc * d]], h0 * d, scalar_offset=regs[f], indirect_dim=0
                    ),
                    cast,
                    dge_mode=nisa.dge_mode.hwdge,
                )
                continue
            for h in range(Hc):
                tp = nl.ndarray((d, TILE), k2.dtype, nl.psum)
                nisa.nc_transpose(tp, cast.ap([[Hc * d, TILE], [1, d]], h * d))
                nisa.tensor_copy(
                    t_all.ap([[PF * Hc * TILE, d], [1, TILE]], (f * Hc + h) * TILE),
                    tp,
                    engine=nisa.engine.vector,
                )
        for f in range(0 if dq_rows else PF):
            nisa.dma_copy(
                dq_out.ap(
                    [[T, d], [d * T, Hc], [1, WT]],
                    h0 * d * T,
                    scalar_offset=regs[f],
                    indirect_dim=2,
                ),
                t_all.ap([[PF * Hc * TILE, d], [TILE, Hc], [1, WT]], f * Hc * TILE),
                dge_mode=nisa.dge_mode.hwdge,
            )

    n_tq = -(-T // TILE)
    if n_tq <= 256:
        # Static pass (no loop barriers): loads of later tiles overlap the casts, transposes and
        # stores.
        for t in range(n_tq):
            r0 = min(t * TILE, T - WT)
            q_t = nl.ndarray((TILE, Hc * d), nl.float32, nl.sbuf)
            nisa.dma_copy(q_t, dq32.ap([[HQD, TILE], [1, Hc * d]], r0 * HQD + h0 * d))
            cast = nl.ndarray((TILE, Hc * d), k2.dtype, nl.sbuf)
            nisa.activation(cast, nl.copy, q_t, scale=scale)
            if dq_rows:
                nisa.dma_copy(
                    dq_out.ap([[HQD, WT], [1, Hc * d]], r0 * HQD + h0 * d),
                    cast.ap([[Hc * d, WT], [1, Hc * d]]),
                )
                continue
            t_t = nl.ndarray((d, Hc * TILE), k2.dtype, nl.sbuf)
            for h in range(Hc):
                tp = nl.ndarray((d, TILE), k2.dtype, nl.psum)
                nisa.nc_transpose(tp, cast.ap([[Hc * d, TILE], [1, d]], h * d))
                nisa.tensor_copy(
                    t_t.ap([[Hc * TILE, d], [1, TILE]], h * TILE),
                    tp,
                    engine=nisa.engine.vector if h % 2 else nisa.engine.scalar,
                )
            nisa.dma_copy(
                dq_out.ap([[T, d], [d * T, Hc], [1, WT]], h0 * d * T + r0),
                t_t.ap([[Hc * TILE, d], [TILE, Hc], [1, WT]]),
            )
    else:
        nl.fori_loop(0, n_g, fin_dq)

    # Final pass 2: per KV block, edge + mask-free slots -> scale, cast -> the output window [w, w +
    # kw). Blocks whose valid columns are the whole window store it (PB per iteration); the others
    # merge their valid columns [lo, hi) into the window (load, select, store), one block per
    # iteration.
    def load_brow(fbt, rw, p, i):
        brow = nl.ndarray((1, B4_WF), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=brow, src=fbt.ap([[rw, 1], [1, B4_WF]], p * B4_WF, scalar_offset=i, indirect_dim=0)
        )
        bb = nl.ndarray((TILE, B4_WF), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=bb, src=fbt.ap([[0, TILE], [1, B4_WF]], p * B4_WF, scalar_offset=i, indirect_dim=0)
        )
        w_reg = nisa.register_alloc()
        nisa.register_load(w_reg, brow.ap([[B4_WF, 1], [1, 1]], B4_W))
        s_reg = nisa.register_alloc()
        nisa.register_load(s_reg, brow.ap([[B4_WF, 1], [1, 1]], B4_SLOT))
        return bb, w_reg, s_reg

    def fin_kv(items, kw, merge):
        n_i = len(items)
        NW = 2 * kw
        R = Hkvc * NW  # one item's region: [head][dK | dV][kw]
        e_all = nl.ndarray((d, n_i * R), nl.float32, nl.sbuf)
        f_all = None if merge else nl.ndarray((d, n_i * R), nl.float32, nl.sbuf)
        k_all = nl.ndarray((d, n_i * R), kv_dt, nl.sbuf)
        w_all = nl.ndarray((d, n_i * R), kv_dt, nl.sbuf) if merge else None
        for p, (bb, w_reg, s_reg) in enumerate(items):
            for g in range(Hkvc):
                # Merged (partial) blocks never have mask-free steps: only the edge slot.
                for src_t, dst_t in ((dkv32, e_all),) if merge else ((dkv32, e_all), (dkvf, f_all)):
                    nisa.dma_copy(
                        dst_t.ap([[n_i * R, d], [kw, 2], [1, kw]], p * R + g * NW),
                        src_t.ap(
                            [[TC, d], [Hkvc * d * TC, 2], [1, kw]],
                            (pid * 2 * Hkvc * d + g * d) * TC,
                            scalar_offset=s_reg,
                            indirect_dim=1,
                        ),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
            if merge:
                for g in range(Hkvc):
                    for t_i, out_t in ((0, dk_out), (1, dv_out)):
                        nisa.dma_copy(
                            w_all.ap([[n_i * R, d], [1, kw]], p * R + g * NW + t_i * kw),
                            out_t.ap(
                                [[T, d], [1, kw]],
                                (kvh0 + g) * d * T,
                                scalar_offset=w_reg,
                                indirect_dim=2,
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
        for p, (bb, w_reg, s_reg) in enumerate(items):
            pe = nl.ndarray((TILE, 1), nl.uint8, nl.sbuf)
            nisa.tensor_scalar(pe, bb.ap([[B4_WF, TILE], [1, 1]], B4_EDGE), nl.not_equal, 0)
            pf = nl.ndarray((TILE, 1), nl.uint8, nl.sbuf)
            nisa.tensor_scalar(pf, bb.ap([[B4_WF, TILE], [1, 1]], B4_FULL), nl.not_equal, 0)
            if merge:
                bbf = nl.ndarray((TILE, B4_WF), nl.float32, nl.sbuf)
                nisa.tensor_copy(bbf, bb)
                cm = nl.ndarray((TILE, kw), nl.float32, nl.sbuf)
                nisa.tensor_scalar(
                    cm,
                    cpos.ap([[KB, TILE], [1, kw]]),
                    nl.greater_equal,
                    bbf.ap([[B4_WF, TILE], [1, 1]], B4_LO),
                )
                nisa.scalar_tensor_tensor(
                    cm,
                    cpos.ap([[KB, TILE], [1, kw]]),
                    nl.less,
                    bbf.ap([[B4_WF, TILE], [1, 1]], B4_HI),
                    nl.multiply,
                    cm,
                )
                cmu = nl.ndarray((TILE, kw), nl.uint8, nl.sbuf)
                nisa.tensor_scalar(cmu, cm, nl.not_equal, 0.0)
            for g in range(Hkvc):
                o = p * R + g * NW
                vals = nl.ndarray((d, NW), nl.float32, nl.sbuf)
                nisa.memset(vals, 0.0)
                nisa.tensor_copy_predicated(
                    vals, e_all.ap([[n_i * R, d], [1, NW]], o), pe.ap([[1, d], [0, NW]], 0)
                )
                if not merge:
                    tmp = nl.ndarray((d, NW), nl.float32, nl.sbuf)
                    nisa.memset(tmp, 0.0)
                    nisa.tensor_copy_predicated(
                        tmp, f_all.ap([[n_i * R, d], [1, NW]], o), pf.ap([[1, d], [0, NW]], 0)
                    )
                    nisa.tensor_tensor(vals, vals, tmp, nl.add)
                nisa.activation(
                    k_all.ap([[n_i * R, d], [1, kw]], o),
                    nl.copy,
                    vals.ap([[NW, d], [1, kw]], 0),
                    scale=scale,
                )
                nisa.activation(
                    k_all.ap([[n_i * R, d], [1, kw]], o + kw),
                    nl.copy,
                    vals.ap([[NW, d], [1, kw]], kw),
                )
                if merge:
                    nisa.tensor_copy_predicated(
                        w_all.ap([[n_i * R, d], [1, NW]], o),
                        k_all.ap([[n_i * R, d], [1, NW]], o),
                        cmu.ap([[kw, d], [0, 2], [1, kw]], 0),
                    )
        src = w_all if merge else k_all
        for p, (bb, w_reg, s_reg) in enumerate(items):
            for g in range(Hkvc):
                for t_i, out_t in ((0, dk_out), (1, dv_out)):
                    nisa.dma_copy(
                        out_t.ap(
                            [[T, d], [1, kw]],
                            (kvh0 + g) * d * T,
                            scalar_offset=w_reg,
                            indirect_dim=2,
                        ),
                        src.ap([[n_i * R, d], [1, kw]], p * R + g * NW + t_i * kw),
                        dge_mode=nisa.dge_mode.hwdge,
                    )

    PB = fin_wp.shape[1] // B4_WF

    def fin_whole(i):
        fin_kv([load_brow(fin_wp, PB * B4_WF, p, i) for p in range(PB)], KB, False)

    nl.fori_loop(0, n_regs[12], fin_whole)
    nl.fori_loop(
        n_regs[13], n_regs[14], lambda i: fin_kv([load_brow(fin_w1, B4_WF, 0, i)], KB, False)
    )

    # Merges: 4 blocks per iteration, each loaded, merged and stored before the next (windows can
    # overlap).
    def fin_part4(i):
        for p in range(4):
            fin_kv([load_brow(fin_part, B4_WF, p, i)], KB, True)

    nl.fori_loop(0, n_regs[15], fin_part4, step=4)
    nl.fori_loop(
        n_regs[15], n_regs[16], lambda i: fin_kv([load_brow(fin_part, B4_WF, 0, i)], KB, True)
    )

    # Final pass 3: tokens of sequences of at most 128 tokens, per 128-token window holding one:
    # natural fp32 rows -> scale, cast, transpose (matmul with the identity) -> merge the flagged
    # columns into the outputs.
    TW = B4_WF + TILE
    ident_k = nl.ndarray((TILE, TILE), kv_dt, nl.sbuf)
    nisa.tensor_copy(ident_k, ident)

    def fin_tiny_body(i, q=0):
        trow = nl.ndarray((1, TW), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=trow, src=fin_tiny.ap([[TW, 1], [1, TW]], q * TW, scalar_offset=i, indirect_dim=0)
        )
        s_reg = nisa.register_alloc()
        nisa.register_load(s_reg, trow.ap([[TW, 1], [1, 1]], B4_W))
        fl = nl.ndarray((d, TILE), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=fl,
            src=fin_tiny.ap([[0, d], [1, TILE]], q * TW + B4_WF, scalar_offset=i, indirect_dim=0),
        )
        fm = nl.ndarray((d, TILE), nl.uint8, nl.sbuf)
        nisa.tensor_scalar(fm, fl, nl.not_equal, 0)
        rows = nl.ndarray((TILE, RW), nl.float32, nl.sbuf)
        nisa.dma_copy(
            rows,
            dkvt.ap([[lnc * RW, TILE], [1, RW]], pid * RW, scalar_offset=s_reg, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
        )
        # Rows of other tokens are never written (any bits): zero them, the transpose is a matmul.
        pfl = nl.ndarray((TILE, 1), nl.int32, nl.sbuf)
        nisa.dma_copy(
            dst=pfl,
            src=fin_tiny.ap([[1, TILE], [1, 1]], q * TW + B4_WF, scalar_offset=i, indirect_dim=0),
        )
        pm = nl.ndarray((TILE, 1), nl.uint8, nl.sbuf)
        nisa.tensor_scalar(pm, pfl, nl.not_equal, 0)
        rz = nl.ndarray((TILE, RW), nl.float32, nl.sbuf)
        nisa.memset(rz, 0.0)
        nisa.tensor_copy_predicated(rz, rows, pm.ap([[1, TILE], [0, RW]], 0))
        cast = nl.ndarray((TILE, RW), kv_dt, nl.sbuf)
        nisa.activation(
            cast.ap([[RW, TILE], [1, Hkvc * d]], 0),
            nl.copy,
            rz.ap([[RW, TILE], [1, Hkvc * d]], 0),
            scale=scale,
        )
        nisa.activation(
            cast.ap([[RW, TILE], [1, Hkvc * d]], Hkvc * d),
            nl.copy,
            rz.ap([[RW, TILE], [1, Hkvc * d]], Hkvc * d),
        )
        win = nl.ndarray((d, 2 * Hkvc * TILE), kv_dt, nl.sbuf)
        for t_i, out_t in ((0, dk_out), (1, dv_out)):
            for g in range(Hkvc):
                nisa.dma_copy(
                    win.ap([[2 * Hkvc * TILE, d], [1, TILE]], (t_i * Hkvc + g) * TILE),
                    out_t.ap(
                        [[T, d], [1, TILE]], (kvh0 + g) * d * T, scalar_offset=s_reg, indirect_dim=2
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
        for t_i in (0, 1):
            for g in range(Hkvc):
                tp = nl.ndarray((d, TILE), nl.float32, nl.psum)
                nisa.nc_matmul(tp, cast.ap([[RW, TILE], [1, d]], (t_i * Hkvc + g) * d), ident_k)
                tv = nl.ndarray((d, TILE), kv_dt, nl.sbuf)
                nisa.tensor_copy(tv, tp, engine=nisa.engine.vector)
                nisa.tensor_copy_predicated(
                    win.ap([[2 * Hkvc * TILE, d], [1, TILE]], (t_i * Hkvc + g) * TILE), tv, fm
                )
        for t_i, out_t in ((0, dk_out), (1, dv_out)):
            for g in range(Hkvc):
                nisa.dma_copy(
                    out_t.ap(
                        [[T, d], [1, TILE]], (kvh0 + g) * d * T, scalar_offset=s_reg, indirect_dim=2
                    ),
                    win.ap([[2 * Hkvc * TILE, d], [1, TILE]], (t_i * Hkvc + g) * TILE),
                    dge_mode=nisa.dge_mode.hwdge,
                )

    def fin_tiny4(i):
        for q in range(4):
            fin_tiny_body(i, q)

    nl.fori_loop(0, n_regs[17], fin_tiny4, step=4)
    nl.fori_loop(n_regs[17], n_regs[18], fin_tiny_body)
    return dq_out, dk_out, dv_out

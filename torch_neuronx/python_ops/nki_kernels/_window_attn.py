"""Small-window causal attention NKI kernels: one key block per 128-query tile.

  window_attn_fwd  q, k^T, v, ids (, sinks) -> out (B, Hq, T, d), lse (B, T, Hq)
  window_attn_bwd  q, dO, k, k^T, v^T, lse, D, ids -> dq (B, Hq, T, d), dk^T and dv^T
                   (Hkv, d, B * T)

With ``sinks`` (one logit per query head), each softmax also has a sink term ``exp(sinks[h])`` in
its denominator, as in GPT-OSS. The backward then needs no sink input: it takes the output and lse
of the forward with sinks.

A query ``p`` sees the keys ``kv`` with ``p - window < kv <= p`` and ``ids[kv] == ids[p]``. ``ids``
is the sequence (or document) of each of the ``B * T`` tokens, so one call runs any packing. A
window of at most ``MAX_WINDOW`` keys spans at most ``MAX_BLOCKS`` 128-key tiles per 128-query tile:
the forward reads them as one block and needs no running softmax. The backward runs key tiles in
blocks of ``blocks(window)`` and keeps the dQ of the next block's query tiles in SBUF.

q, dO, out and dq keep the ``(B, H, T, d)`` layout of flex_attention (or ``(B, T, H, d)`` with
``bthd``), so a call has no copy of the large tensors. lse and D are fp32 ``(B, T, Hq)``. Keys and
values come transposed and packed (one key head is small).
"""
# ruff: noqa: N803, N806, E741
# nl.fori_loop traces its body immediately, so closing over the enclosing loop
# variable is safe here.
# ruff: noqa: B023

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.nn.functional as F  # noqa: N812

TILE = 128
NEG = -3.0e38
MAX_BLOCKS = 3
MAX_WINDOW = (MAX_BLOCKS - 1) * TILE + 1


def blocks(window):
    """128-key tiles that the window of one 128-query tile spans."""
    return 1 + -(-(window - 1) // TILE)


class _Ring:
    def __init__(self, shape, dt, buf, depth):
        self.bufs = [nl.ndarray(shape, dt, buffer=buf) for _ in range(depth)]
        self.i = 0

    def next(self):
        b = self.bufs[self.i % len(self.bufs)]
        self.i = self.i + 1
        return b


def _at(t, pat, off, reg, dim):
    """Access pattern of ``t`` at ``off``, plus ``reg`` elements of dimension ``dim`` (if given)."""
    if reg is None:
        return t.ap(pat, off)
    return t.ap(pat, off, scalar_offset=reg, indirect_dim=dim)


def _run(n, cap):
    """The largest run length up to ``cap`` that divides ``n``."""
    return next(u for u in range(min(cap, n), 0, -1) if n % u == 0)


def _rows(t, bthd, Hq, T, d, Hc, h0, b, off, reg):
    """(128 rows, Hc heads, d) of a (B, Hq, T, d) or (B, T, Hq, d) tensor: rows off (+ reg)."""
    if bthd:
        return _at(t, [[Hq * d, TILE], [d, Hc], [1, d]], (b * T + off) * Hq * d + h0 * d, reg, 1)
    return _at(t, [[d, TILE], [T * d, Hc], [1, d]], (b * Hq + h0) * T * d + off * d, reg, 2)


def _band(lo, hi, width):
    """fp32 (128, width): 1 where lo <= column - row <= hi, else 0."""
    ci = nl.ndarray((TILE, width), nl.int32, buffer=nl.sbuf)
    nisa.iota(ci, [[1, width]], 0, channel_multiplier=-1)
    cf = nl.ndarray((TILE, width), nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(cf, ci)
    band = nl.ndarray((TILE, width), nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(band, cf, nl.greater_equal, float(lo))
    up = nl.ndarray((TILE, width), nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(up, cf, nl.less_equal, float(hi))
    nisa.tensor_tensor(band, band, up, nl.multiply)
    return band


def _transpose_heads(dst, dst_w, dst_off, src, src_w, src_off, nh, d, ring, k):
    """Write the (d, 128) transpose of head h of src (at src_off + h * d) to dst_off + h * 128."""
    for u0 in range(0, nh, 4):
        nu = min(4, nh - u0)
        tp = ring.next()
        for u in range(nu):
            nisa.nc_transpose(
                tp.ap([[4 * TILE, d], [1, TILE]], u * TILE),
                src.ap([[src_w, TILE], [1, d]], src_off + (u0 + u) * d),
            )
        nisa.tensor_copy(
            dst.ap([[dst_w, d], [1, nu * TILE]], dst_off + u0 * TILE),
            tp.ap([[4 * TILE, d], [1, nu * TILE]]),
            engine=nisa.engine.vector if (k + u0 // 4) % 2 else nisa.engine.scalar,
        )


@nki.jit()
def window_attn_fwd(q, kT, v, ids, scale, window, tiles=128, sinks=None, bthd=False):
    """Run the forward over all 128-query tiles.

    Args:
        q: Queries ``(B, Hq, T, d)``, ``T`` a multiple of 128.
        kT: Keys transposed ``(Hkv, d, R + B * T)``, ``R = (blocks(window) - 1) * 128`` zero
            columns first.
        v: Values ``(R + B * T, Hkv * d)``, ``R`` zero rows first.
        ids: fp32 ``(1, R + B * T)`` sequence of each key, ``-1`` on the ``R`` pad keys.
        sinks: fp32 ``(1, Hq)`` sink logits, or None.
        bthd: q and out are ``(B, T, Hq, d)``.

    Returns:
        out ``(B, Hq, T, d)`` bf16 and natural-log lse ``(B, T, Hq)`` fp32 (with the sink term).
    """
    if bthd:
        B, T, Hq, d = q.shape
    else:
        B, Hq, T, d = q.shape
    Hkv, _, NP = kT.shape
    KD = Hkv * d
    NK = blocks(window)
    R = (NK - 1) * TILE
    KW = NK * TILE
    G = Hq // Hkv
    lnc = nl.num_programs(0)
    pid = nl.program_id(0)
    Hc = Hq // lnc
    h0 = pid * Hc
    kv0 = h0 // G
    Hkc = Hc // G
    CW = Hc * d
    assert Hc % G == 0 and CW <= 512 and NK <= MAX_BLOCKS and T % TILE == 0
    f32, bf = nl.float32, q.dtype
    out = nl.ndarray(q.shape, bf, buffer=nl.shared_hbm)
    lse = nl.ndarray((B, T, Hq), f32, buffer=nl.shared_hbm)

    def q_rows(t, b, off, reg):
        return _rows(t, bthd, Hq, T, d, Hc, h0, b, off, reg)

    def head_rows(t, b, off, reg):
        """(128 rows, Hc heads) of a (B, T, Hq) tensor."""
        return _at(t, [[Hq, TILE], [1, Hc]], (b * T + off) * Hq + h0, reg, 1)

    # Key column c of a tile is key q0 - R + c: row p keeps R - (window - 1) <= c - p <= R.
    band = _band(R - (window - 1), R, KW)
    # Static stores keep the outputs live from the call start in a compiled graph.
    z = nl.ndarray((TILE, CW), bf, buffer=nl.sbuf)
    nisa.memset(z, 0.0)
    nisa.dma_copy(q_rows(out, 0, 0, None), z.ap([[CW, TILE], [d, Hc], [1, d]]))
    zl = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
    nisa.memset(zl, 0.0)
    nisa.dma_copy(head_rows(lse, 0, 0, None), zl)
    snk = None
    if sinks is not None:
        snk = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=snk, src=sinks.ap([[0, TILE], [1, Hc]], h0))

    tp_r = _Ring((TILE, 4 * TILE), bf, nl.psum, 2)
    s_r = _Ring((TILE, KW), f32, nl.psum, 2)
    pt_r = _Ring((TILE, KW), bf, nl.psum, 2)
    o_r = _Ring((TILE, CW), f32, nl.psum, 2)
    ssb_r = _Ring((TILE, KW), f32, nl.sbuf, 3)
    p_r = _Ring((TILE, KW), bf, nl.sbuf, 3)
    ptsb_r = _Ring((TILE, KW), bf, nl.sbuf, 3)

    def tile(b, t0, o):
        # Keys of the tile: token rows n0 - R .. n0 + 127, n0 = b * T + t0 + o (padded: n0 ..).
        n0 = b * T + o
        q_sb = nl.ndarray((TILE, CW), bf, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb.ap([[CW, TILE], [d, Hc], [1, d]]), src=q_rows(q, b, o, t0))
        k_sb = nl.ndarray((d, Hkc * KW), bf, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=k_sb.ap([[Hkc * KW, d], [KW, Hkc], [1, KW]]),
            src=_at(kT, [[NP, d], [d * NP, Hkc], [1, KW]], kv0 * d * NP + n0, t0, 2),
        )
        v_sb = nl.ndarray((TILE, NK * Hkc * d), bf, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=v_sb.ap([[NK * Hkc * d, TILE], [Hkc * d, NK], [1, Hkc * d]]),
            src=_at(v, [[KD, TILE], [TILE * KD, NK], [1, Hkc * d]], kv0 * d + n0 * KD, t0, 0),
        )
        idq = nl.ndarray((TILE, 1), f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idq, src=_at(ids, [[1, TILE], [1, 1]], R + n0, t0, 1))
        idk = nl.ndarray((TILE, KW), f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idk, src=_at(ids, [[0, TILE], [1, KW]], n0, t0, 1))
        eq = nl.ndarray((TILE, KW), f32, buffer=nl.sbuf)
        nisa.tensor_scalar(eq, idk, nl.equal, idq)
        pred = nl.ndarray((TILE, KW), nl.uint8, buffer=nl.sbuf)
        nisa.tensor_tensor(pred, eq, band, nl.multiply)

        qT = nl.ndarray((d, Hc * TILE), bf, buffer=nl.sbuf)
        _transpose_heads(qT, Hc * TILE, 0, q_sb, CW, 0, Hc, d, tp_r, 0)

        mx = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        nm = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        sm = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        o_ps = o_r.next()
        for h in range(Hc):
            g = (h0 + h) // G - kv0
            col = lambda t: t.ap([[Hc, TILE], [1, 1]], h)  # noqa: E731
            s_ps = s_r.next()
            nisa.nc_matmul(
                s_ps,
                qT.ap([[Hc * TILE, d], [1, TILE]], h * TILE),
                k_sb.ap([[Hkc * KW, d], [1, KW]], g * KW),
                accumulate=False,
            )
            s_sb = ssb_r.next()
            nisa.select_reduce(
                s_sb,
                pred,
                s_ps,
                NEG,
                reduce_res=col(mx),
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
                reduce_op=nl.maximum,
            )
            if snk is None:
                nisa.tensor_scalar(col(nm), col(mx), nl.multiply, -scale)
            else:
                # The sink joins the row max, so exp(sink - max) <= 1.
                nisa.scalar_tensor_tensor(
                    col(nm), col(mx), nl.multiply, scale, nl.maximum, col(snk)
                )
                nisa.tensor_scalar(col(nm), col(nm), nl.multiply, -1.0)
            p = p_r.next()
            nisa.activation(
                p,
                nl.exp,
                s_sb,
                bias=col(nm),
                scale=scale,
                reduce_op=nl.add,
                reduce_res=col(sm),
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
            )
            pt_ps = pt_r.next()
            for u in range(NK):
                nisa.nc_transpose(
                    pt_ps.ap([[KW, TILE], [1, TILE]], u * TILE),
                    p.ap([[KW, TILE], [1, TILE]], u * TILE),
                )
            pt = ptsb_r.next()
            if h % 2:
                nisa.tensor_copy(pt, pt_ps, engine=nisa.engine.vector)
            else:
                nisa.activation(pt, nl.copy, pt_ps)
            for u in range(NK):
                nisa.nc_matmul(
                    o_ps.ap([[CW, TILE], [1, d]], h * d),
                    pt.ap([[KW, TILE], [1, TILE]], u * TILE),
                    v_sb.ap([[NK * Hkc * d, TILE], [1, d]], (u * Hkc + g) * d),
                    accumulate=(u > 0),
                )
        if snk is not None:
            es = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
            nisa.tensor_tensor(es, snk, nm, nl.add)
            nisa.activation(es, nl.exp, es)
            nisa.tensor_tensor(sm, sm, es, nl.add)
        rs = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        nisa.reciprocal(rs, sm)
        o_sb = nl.ndarray((TILE, CW), bf, buffer=nl.sbuf)
        nisa.tensor_tensor(
            o_sb.ap([[CW, TILE], [d, Hc], [1, d]]),
            o_ps.ap([[CW, TILE], [d, Hc], [1, d]]),
            rs.ap([[Hc, TILE], [1, Hc], [0, d]]),
            nl.multiply,
        )
        l_sb = nl.ndarray((TILE, Hc), f32, buffer=nl.sbuf)
        nisa.activation(l_sb, nl.log, sm)
        nisa.tensor_tensor(l_sb, l_sb, nm, nl.subtract)
        nisa.dma_copy(q_rows(out, b, o, t0), o_sb.ap([[CW, TILE], [d, Hc], [1, d]]))
        nisa.dma_copy(head_rows(lse, b, o, t0), l_sb)

    # Static runs of U tiles of every batch row per loop iteration let the engines overlap the
    # tiles. One loop: tensors live across two loops must be in HBM.
    U = _run(T // TILE, max(1, tiles // B))

    def body(t0):
        for b in range(B):
            for u in range(U):
                tile(b, t0, u * TILE)

    nl.fori_loop(0, T, body, step=U * TILE)
    return out, lse


@nki.jit()
def window_attn_bwd(q, do, k, kT, vT, lse, dd, ids, scale, window, tiles=64, bthd=False):
    """Run the backward over blocks of ``blocks(window)`` key tiles, per batch row.

    Args:
        q, do: Queries and output gradients ``(B, Hq, T, d)``, ``T`` a multiple of
            ``blocks(window) * 128``.
        k: Keys ``(B * T, Hkv * d)``.
        kT, vT: Keys and values transposed ``(Hkv, d, B * T)``.
        lse: Natural-log logsumexp ``(B, T, Hq)`` fp32.
        dd: ``rowsum(dO * O)`` minus the lse gradient, ``(B, T, Hq)`` fp32.
        ids: fp32 ``(1, B * T)`` sequence of each token.
        bthd: q, do and dq are ``(B, T, Hq, d)``.

    Returns:
        dq ``(B, Hq, T, d)``, dk^T and dv^T ``(Hkv, d, B * T)``, bf16, softmax scale applied.
    """
    if bthd:
        B, T, Hq, d = q.shape
    else:
        B, Hq, T, d = q.shape
    Hkv, _, N = kT.shape
    KD = Hkv * d
    NQ = blocks(window)
    BS = NQ * TILE
    NM = 2 * NQ - 1
    G = Hq // Hkv
    lnc = nl.num_programs(0)
    pid = nl.program_id(0)
    Hc = Hq // lnc
    h0 = pid * Hc
    kv0 = h0 // G
    Hkc = Hc // G
    CW = Hc * d
    assert Hc == G and CW <= 512 and NQ <= MAX_BLOCKS and T % BS == 0 and N == B * T
    f32, bf = nl.float32, q.dtype
    dq_out = nl.ndarray(q.shape, bf, buffer=nl.shared_hbm)
    dk_out = nl.ndarray((Hkv, d, N), bf, buffer=nl.shared_hbm)
    dv_out = nl.ndarray((Hkv, d, N), bf, buffer=nl.shared_hbm)

    # Query tile s + dl of key tile s: row p keeps dl * 128 - (window - 1) <= c - p <= dl * 128.
    bands = [_band(dl * TILE - (window - 1), dl * TILE, TILE) for dl in range(NQ)]
    z = nl.ndarray((TILE, CW), bf, buffer=nl.sbuf)
    nisa.memset(z, 0.0)
    nisa.dma_copy(
        _rows(dq_out, bthd, Hq, T, d, Hc, h0, 0, 0, None), z.ap([[CW, TILE], [d, Hc], [1, d]])
    )
    zk = nl.ndarray((d, Hkc * TILE), bf, buffer=nl.sbuf)
    nisa.memset(zk, 0.0)
    for o_t in (dk_out, dv_out):
        nisa.dma_copy(o_t.ap([[N, d], [d * N, Hkc], [1, TILE]], kv0 * d * N), zk)
    # dQ carry of the next block's query tiles: SBUF inside the loop. A copy in HBM hands it to
    # the last block of each row after the loop (tensors live across a loop boundary are in HBM).
    carry = [[nl.ndarray((TILE, CW), f32, buffer=nl.sbuf) for _ in range(NQ - 1)] for _ in range(B)]
    carry_hbm = nl.ndarray((max(1, B * (NQ - 1)) * TILE, CW), f32, buffer=nl.hbm)
    zc = nl.ndarray((TILE, CW), f32, buffer=nl.sbuf)
    nisa.memset(zc, 0.0)
    for c in carry:
        for x in c:
            nisa.memset(x, 0.0)

    def new_rings():
        """Ring buffers of one loop (or of the code after it).

        PSUM: 8 banks of 2 KiB per partition, one tile per bank. Every PSUM tile spans all 128
        partitions: a tile on fewer partitions may be placed at a partition offset. The writes of
        one accumulation do not interleave with other writes to the same bank.
        """
        return {
            "tp": _Ring((TILE, 4 * TILE), bf, nl.psum, 1),
            "sdp": _Ring((TILE, 2 * TILE), f32, nl.psum, 2),
            "dst": _Ring((TILE, TILE), bf, nl.psum, 1),
            "dq": _Ring((TILE, CW), f32, nl.psum, 2),
            "dk": _Ring((TILE, Hkc * TILE), f32, nl.psum, 1),
            "dv": _Ring((TILE, Hkc * TILE), f32, nl.psum, 1),
            "ssb": _Ring((TILE, TILE), f32, nl.sbuf, 3),
            "p": _Ring((TILE, TILE), bf, nl.sbuf, Hc + 2),
            "ds": _Ring((TILE, TILE), bf, nl.sbuf, Hc + 2),
            "dsT": _Ring((TILE, TILE), bf, nl.sbuf, 4),
            "pred": _Ring((TILE, TILE), nl.uint8, nl.sbuf, 2),
            "eq": _Ring((TILE, TILE), f32, nl.sbuf, 2),
            "dq_sb": _Ring((TILE, CW), bf, nl.sbuf, 2),
            "dkv": _Ring((d, 2 * Hkc * TILE), bf, nl.sbuf, 2),
        }

    def block(b, k0, o, last, rg, cin, prev=None):
        """Key tiles k0 + o .. + BS of batch row b; the last block of a row has NQ query tiles."""
        n0 = b * T + o
        nm_ = NQ if last else NM
        kT_sb = nl.ndarray((d, Hkc * BS), bf, buffer=nl.sbuf)
        vT_sb = nl.ndarray((d, Hkc * BS), bf, buffer=nl.sbuf)
        for dst, src in ((kT_sb, kT), (vT_sb, vT)):
            nisa.dma_copy(
                dst=dst.ap([[Hkc * BS, d], [BS, Hkc], [1, BS]]),
                src=_at(src, [[N, d], [d * N, Hkc], [1, BS]], kv0 * d * N + n0, k0, 2),
            )
        k_sb = nl.ndarray((TILE, NQ * Hkc * d), bf, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=k_sb.ap([[NQ * Hkc * d, TILE], [Hkc * d, NQ], [1, Hkc * d]]),
            src=_at(k, [[KD, TILE], [TILE * KD, NQ], [1, Hkc * d]], kv0 * d + n0 * KD, k0, 0),
        )
        idk = nl.ndarray((TILE, BS), f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idk, src=_at(ids, [[0, TILE], [1, BS]], n0, k0, 1))
        idq = nl.ndarray((TILE, NM), f32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=idq.ap([[NM, TILE], [1, nm_]]), src=_at(ids, [[1, TILE], [TILE, nm_]], n0, k0, 1)
        )
        # Per query tile m: [q | dO] rows (128 x 2 x Hc x d), [-lse | -D] (128 x 2 x Hc), q^T and
        # dO^T (d x Hc x 128). A static run hands its last NQ - 1 query tiles to the next block.
        qdm, ldm, qdT = {}, {}, {}
        for m in range(nm_):
            if prev is not None and m in prev:
                qdm[m], ldm[m], qdT[0, m], qdT[1, m] = prev[m]
                continue
            qdm[m] = nl.ndarray((TILE, 2 * CW), bf, buffer=nl.sbuf)
            for j, src in enumerate((q, do)):
                nisa.dma_copy(
                    dst=qdm[m].ap([[2 * CW, TILE], [d, Hc], [1, d]], j * CW),
                    src=_rows(src, bthd, Hq, T, d, Hc, h0, b, o + m * TILE, k0),
                )
            ldm[m] = nl.ndarray((TILE, 2 * Hc), f32, buffer=nl.sbuf)
            for j, src in enumerate((lse, dd)):
                nisa.dma_copy(
                    dst=ldm[m].ap([[2 * Hc, TILE], [1, Hc]], j * Hc),
                    src=_at(src, [[Hq, TILE], [1, Hc]], (b * T + o + m * TILE) * Hq + h0, k0, 1),
                )
            nisa.tensor_scalar(ldm[m], ldm[m], nl.multiply, -1.0)
            for j in range(2):
                qdT[j, m] = nl.ndarray((d, Hc * TILE), bf, buffer=nl.sbuf)
                _transpose_heads(
                    qdT[j, m], Hc * TILE, 0, qdm[m], 2 * CW, j * CW, Hc, d, rg["tp"], 2 * m + j
                )

        def qdt(j, m, h):
            return qdT[j, m].ap([[Hc * TILE, d], [1, TILE]], h * TILE)

        def qdn(j, m, h):
            return qdm[m].ap([[2 * CW, TILE], [1, d]], j * CW + h * d)

        def ldc(j, m, h):
            return ldm[m].ap([[2 * Hc, TILE], [1, 1]], j * Hc + h)

        # dQ of the block's query tiles in fp32; the first NQ - 1 start from the carry.
        acc = [nl.ndarray((TILE, CW), f32, buffer=nl.sbuf) for _ in range(nm_)]
        for m in range(nm_):
            if m < NQ - 1:
                nisa.tensor_copy(acc[m], cin[m], engine=nisa.gpsimd_engine)
            else:
                nisa.memset(acc[m], 0.0, engine=nisa.gpsimd_engine)
        by_kv = [h for g in range(Hkc) for h in range(Hc) if (h0 + h) // G - kv0 == g]
        for s in range(NQ):
            dk_ps = rg["dk"].next()
            dv_ps = rg["dv"].next()
            n_kv = [0] * Hkc
            for dl in range(NQ):
                m = s + dl
                if m >= nm_:
                    continue
                eq = rg["eq"].next()
                nisa.tensor_scalar(
                    eq,
                    idk.ap([[BS, TILE], [1, TILE]], s * TILE),
                    nl.equal,
                    idq.ap([[NM, TILE], [1, 1]], m),
                )
                pred = rg["pred"].next()
                nisa.tensor_tensor(pred, eq, bands[dl], nl.multiply)
                ps, dss = {}, {}
                for h in range(Hc):
                    g = (h0 + h) // G - kv0
                    kcol = g * BS + s * TILE
                    sdp = rg["sdp"].next()
                    s_ps = sdp.ap([[2 * TILE, TILE], [1, TILE]], 0)
                    dp_ps = sdp.ap([[2 * TILE, TILE], [1, TILE]], TILE)
                    nisa.nc_matmul(
                        s_ps,
                        qdt(0, m, h),
                        kT_sb.ap([[Hkc * BS, d], [1, TILE]], kcol),
                        accumulate=False,
                    )
                    nisa.nc_matmul(
                        dp_ps,
                        qdt(1, m, h),
                        vT_sb.ap([[Hkc * BS, d], [1, TILE]], kcol),
                        accumulate=False,
                    )
                    s_sb = rg["ssb"].next()
                    nisa.select_reduce(s_sb, pred, s_ps, NEG)
                    p = rg["p"].next()
                    nisa.activation(p, nl.exp, s_sb, bias=ldc(0, m, h), scale=scale)
                    ds = rg["ds"].next()
                    # dS = P * (dP - D); ld holds -D.
                    nisa.scalar_tensor_tensor(ds, dp_ps, nl.add, ldc(1, m, h), nl.multiply, p)
                    ps[h], dss[h] = p, ds
                # dK^T and dV^T: one bank each; a key head's sum over (query tile, head) in a row.
                for w, (o_ps, mov) in enumerate(((dk_ps, dss), (dv_ps, ps))):
                    cnt = list(n_kv)
                    for h in by_kv:
                        g = (h0 + h) // G - kv0
                        nisa.nc_matmul(
                            o_ps.ap([[Hkc * TILE, d], [1, TILE]], g * TILE),
                            qdn(w, m, h),
                            mov[h],
                            accumulate=cnt[g] > 0,
                        )
                        cnt[g] += 1
                n_kv = cnt
                # dQ: each head's (128, d) product written once, then added in SBUF.
                dq_ps = rg["dq"].next()
                for h in range(Hc):
                    g = (h0 + h) // G - kv0
                    dsT_ps = rg["dst"].next()
                    nisa.nc_transpose(dsT_ps, dss[h])
                    dsT = rg["dsT"].next()
                    if h % 2:
                        nisa.tensor_copy(dsT, dsT_ps, engine=nisa.engine.vector)
                    else:
                        nisa.activation(dsT, nl.copy, dsT_ps)
                    nisa.nc_matmul(
                        dq_ps.ap([[CW, TILE], [1, d]], h * d),
                        dsT,
                        k_sb.ap([[NQ * Hkc * d, TILE], [1, d]], (s * Hkc + g) * d),
                        accumulate=False,
                    )
                nisa.tensor_tensor(acc[m], acc[m], dq_ps, nl.add)
            dkv = rg["dkv"].next()
            nisa.activation(
                dkv.ap([[2 * Hkc * TILE, d], [1, Hkc * TILE]]),
                nl.copy,
                dk_ps.ap([[Hkc * TILE, d], [1, Hkc * TILE]]),
                scale=scale,
            )
            nisa.tensor_copy(
                dkv.ap([[2 * Hkc * TILE, d], [1, Hkc * TILE]], Hkc * TILE),
                dv_ps.ap([[Hkc * TILE, d], [1, Hkc * TILE]]),
                engine=nisa.engine.vector,
            )
            for w, o_t in enumerate((dk_out, dv_out)):
                nisa.dma_copy(
                    _at(o_t, [[N, d], [d * N, Hkc], [1, TILE]], kv0 * d * N + n0 + s * TILE, k0, 2),
                    dkv.ap([[2 * Hkc * TILE, d], [TILE, Hkc], [1, TILE]], w * Hkc * TILE),
                )
        for m in range(NQ):
            dq_sb = rg["dq_sb"].next()
            nisa.activation(dq_sb, nl.copy, acc[m], scale=scale)
            nisa.dma_copy(
                _rows(dq_out, bthd, Hq, T, d, Hc, h0, b, o + m * TILE, k0),
                dq_sb.ap([[CW, TILE], [d, Hc], [1, d]]),
            )
        for m in range(NQ, nm_):
            nisa.tensor_copy(carry[b][m - NQ], acc[m], engine=nisa.gpsimd_engine)
            if looped:
                r = b * (NQ - 1) + m - NQ
                nisa.dma_copy(carry_hbm.ap([[CW, TILE], [1, CW]], r * TILE * CW), acc[m])
        return {m - NQ: (qdm[m], ldm[m], qdT[0, m], qdT[1, m]) for m in range(NQ, nm_)}

    # Up to ``tiles`` blocks run as static code. More run in one loop over the blocks of every
    # batch row (each row keeps its own dQ carry), then the last block of each row.
    n_steady = T // BS - 1
    looped = B * (n_steady + 1) > tiles
    if not looped:
        rg = new_rings()
        for b in range(B):
            tail = None
            for j in range(n_steady):
                tail = block(b, None, j * BS, False, rg, carry[b], tail)
            block(b, None, n_steady * BS, True, rg, carry[b], tail)
        return dq_out, dk_out, dv_out
    for r in range(B * (NQ - 1)):
        nisa.dma_copy(carry_hbm.ap([[CW, TILE], [1, CW]], r * TILE * CW), zc)
    if n_steady:
        U = _run(n_steady, max(1, tiles // (4 * B)))
        rg = new_rings()

        def body(k0):
            for b in range(B):
                for u in range(U):
                    block(b, k0, u * BS, False, rg, carry[b])

        nl.fori_loop(0, n_steady * BS, body, step=U * BS)
    rg = new_rings()
    for b in range(B):
        cin = [nl.ndarray((TILE, CW), f32, buffer=nl.sbuf) for _ in range(NQ - 1)]
        for c, x in enumerate(cin):
            r = b * (NQ - 1) + c
            nisa.dma_copy(x, carry_hbm.ap([[CW, TILE], [1, CW]], r * TILE * CW))
        block(b, None, n_steady * BS, True, rg, cin)
    return dq_out, dk_out, dv_out


def _layout(heads, heads_kv, lnc):
    """(fold, rep) that give each core one key head, or None.

    ``fold`` groups of ``lnc`` key heads move into the batch; each key head is repeated ``rep``
    times when there are fewer key heads than cores.
    """
    if heads % heads_kv:
        return None
    if heads_kv >= lnc:
        return (heads_kv // lnc, 1) if heads_kv % lnc == 0 else None
    return (1, lnc // heads_kv) if lnc % heads_kv == 0 else None


def supported(heads, heads_kv, d, seqlen, window, lnc, any_heads=False):
    """Whether the kernels run rows of ``seqlen`` tokens with this window and these heads.

    With ``any_heads``, the key heads may also fold into the batch or repeat (see ``_layout``).
    """
    if not (0 < window <= MAX_WINDOW) or heads % lnc or heads % heads_kv:
        return False
    if seqlen % TILE:
        return False
    if any_heads:
        layout = _layout(heads, heads_kv, lnc)
        if layout is None:
            return False
        fold, rep = layout
        heads, heads_kv = heads // fold, heads_kv // fold * rep
    per_core = heads // lnc
    # One key head per core: the backward sums dK and dV of a key head in one PSUM bank.
    return per_core == heads // heads_kv and per_core * d <= 512 and d in (32, 64, 128)


def _fold_layout(q, k, ids, poison):
    """``(fold, rep)`` of ``_layout`` for this call, with the ids and poison of the folded rows."""
    from torch_neuronx.utils import get_logical_neuron_cores

    b, hq, t, _ = q.shape
    hkv = k.shape[1]
    fold, rep = _layout(hq, hkv, int(get_logical_neuron_cores()))
    if fold > 1:
        f = torch.arange(fold, dtype=torch.float32, device=ids.device).view(1, fold, 1)
        ids = (ids.float().view(b, 1, t) * fold + f).reshape(-1)
        big = ids.amax() >= float(1 << 24)
        poison = torch.where(big, float("nan"), 0.0) + (0.0 if poison is None else poison)
    return fold, rep, ids, poison


def _padded_len(t, window):
    span = blocks(window) * TILE
    return -(-t // span) * span


def _pad_tokens(x, dim, n):
    pad = [0, 0] * (x.dim() - 1 - dim) + [0, n]
    return F.pad(x, pad)


def _pad_ids(ids, b, t, n):
    """ids ``(B * T,)`` -> ``(B * (T + n),)``: each row's pad tokens get their own negative id."""
    row = torch.arange(b, dtype=torch.float32, device=ids.device).view(b, 1)
    return torch.cat([ids.float().view(b, t), (-2.0 - row).expand(b, n)], 1).reshape(-1)


def _heads_in(x, fold, rep):
    b, h, t, d = x.shape
    if fold > 1:
        return x.reshape(b * fold, h // fold, t, d)
    return x.repeat_interleave(rep, 1) if rep > 1 else x


def _keys_out(x, b, hkv, fold, rep):
    _, h, t, d = x.shape
    if fold > 1:
        return x.reshape(b, hkv, t, d)
    return x.reshape(b, hkv, rep, t, d).sum(2) if rep > 1 else x


@functools.cache
def _wrapped():
    from torch_neuronx import wrap_nki

    return wrap_nki(window_attn_fwd), wrap_nki(window_attn_bwd)


def _grid():
    from torch_neuronx.utils import get_logical_neuron_cores

    return (int(get_logical_neuron_cores()),)


def _keys(x, poison=None, pad=0):
    """(B, H, T, d) -> (H, d, pad + B * T) and rows (pad + B * T, H * d), ``pad`` zeros first."""
    b, h, t, d = x.shape
    rows = x.transpose(1, 2).reshape(b * t, h, d)
    if poison is not None:
        rows = rows + poison.to(rows.dtype)
    if pad:
        rows = F.pad(rows, (0, 0, 0, 0, pad, 0))
    return rows.permute(1, 2, 0).contiguous(), rows.reshape(-1, h * d).contiguous()


def forward(q, k, v, ids, scale, window, poison=None, tiles=None, sinks=None, bthd=False):
    """Small-window causal attention: q (B, Hq, T, d), k and v (B, Hkv, T, d), ids (B * T,).

    A NaN ``poison`` (0-dim) makes every output NaN at the cost of a key-sized add. ``tiles`` caps
    the query tiles of one loop iteration (tests use it). ``sinks`` ``(Hq,)`` adds a sink term to
    each softmax. With ``bthd``, q and the output are ``(B, T, Hq, d)`` and the lse ``(B, T, Hq)``.

    Returns:
        The output ``(B, Hq, T, d)`` and the natural-log logsumexp ``(B, Hq, T)`` fp32.
    """
    td = 1 if bthd else 2
    b, t = q.shape[0], q.shape[td]
    n = _padded_len(t, window) - t
    if n:
        # The kernels run rows of whole key blocks; pad tokens come after every query of the row.
        out, lse = forward(
            _pad_tokens(q, td, n),
            _pad_tokens(k, 2, n),
            _pad_tokens(v, 2, n),
            _pad_ids(ids, b, t, n),
            scale,
            window,
            poison=poison,
            tiles=tiles,
            sinks=sinks,
            bthd=bthd,
        )
        return out.narrow(td, 0, t), lse.narrow(1 if bthd else 2, 0, t)
    if not bthd and sinks is None and k.shape[1] != _grid()[0]:
        b, hq, t, d = q.shape
        fold, rep, ids, poison = _fold_layout(q, k, ids, poison)
        q, k, v = _heads_in(q, fold, 1), _heads_in(k, fold, rep), _heads_in(v, fold, rep)
        out, lse = forward(q, k, v, ids, scale, window, poison=poison, tiles=tiles)
        return out.reshape(b, hq, t, d), lse.reshape(b, hq, t)
    pad = (blocks(window) - 1) * TILE
    kT, _ = _keys(k, poison, pad)
    _, vr = _keys(v, None, pad)
    idp = F.pad(ids.float(), (pad, 0), value=-1.0).reshape(1, -1)
    out, lse = _wrapped()[0][_grid()](
        q.contiguous(),
        kT,
        vr,
        idp.contiguous(),
        scale=float(scale),
        window=int(window),
        **({} if tiles is None else {"tiles": tiles}),
        **({} if sinks is None else {"sinks": sinks.float().reshape(1, -1).contiguous()}),
        **({"bthd": True} if bthd else {}),
    )
    return (out, lse) if bthd else (out, lse.transpose(1, 2))


def backward(
    grad_out,
    q,
    k,
    v,
    out,
    lse,
    ids,
    scale,
    window,
    grad_lse=None,
    poison=None,
    tiles=None,
    dd=None,
    bthd=False,
):
    """Gradients of ``forward``: dq ``(B, Hq, T, d)``, dk and dv ``(B, Hkv, T, d)``.

    ``lse`` is the forward's ``(B, Hq, T)`` logsumexp; ``grad_lse`` its gradient, or None. ``tiles``
    caps the key blocks that run as static code (tests use a small cap to run the loop). ``dd`` is
    ``rowsum(grad_out * out)`` ``(B, Hq, T)`` fp32 when the caller has it. With ``bthd``, grad_out,
    q, out and dq are ``(B, T, Hq, d)`` and lse, grad_lse and dd ``(B, T, Hq)``.
    """
    td = 1 if bthd else 2
    b, t = q.shape[0], q.shape[td]
    if dd is None:
        dd = (grad_out.float() * out.float()).sum(-1)
    if grad_lse is not None:
        dd = dd - grad_lse.float()
    n = _padded_len(t, window) - t
    if n:
        # Pad query rows have a zero gradient, so they add nothing to dK and dV.
        lse_pad = [0, 0, 0, n] if bthd else [0, n]
        dq, dk, dv = backward(
            _pad_tokens(grad_out, td, n),
            _pad_tokens(q, td, n),
            _pad_tokens(k, 2, n),
            _pad_tokens(v, 2, n),
            None,
            F.pad(lse.float(), lse_pad),
            _pad_ids(ids, b, t, n),
            scale,
            window,
            poison=poison,
            tiles=tiles,
            dd=F.pad(dd, lse_pad),
            bthd=bthd,
        )
        return dq.narrow(td, 0, t), dk.narrow(2, 0, t), dv.narrow(2, 0, t)
    if not bthd and k.shape[1] != _grid()[0]:
        b, hq, t, d = q.shape
        hkv = k.shape[1]
        fold, rep, ids, poison = _fold_layout(q, k, ids, poison)
        go, qf = (_heads_in(x, fold, 1) for x in (grad_out, q))
        lf, ddf = (x.reshape(b * fold, hq // fold, t) for x in (lse, dd))
        kf, vf = _heads_in(k, fold, rep), _heads_in(v, fold, rep)
        dq, dk, dv = backward(
            go, qf, kf, vf, None, lf, ids, scale, window, poison=poison, tiles=tiles, dd=ddf
        )
        dq = dq.reshape(b, hq, t, d)
        return dq, _keys_out(dk, b, hkv, fold, rep), _keys_out(dv, b, hkv, fold, rep)
    if bthd:
        b, t, _, d = q.shape
    else:
        b, _, t, d = q.shape
    hkv = k.shape[1]
    if not bthd:
        lse, dd = lse.float().transpose(1, 2), dd.transpose(1, 2)
    kT, kr = _keys(k, poison)
    vT, _ = _keys(v, poison)
    dq, dkT, dvT = _wrapped()[1][_grid()](
        q.contiguous(),
        grad_out.contiguous(),
        kr,
        kT,
        vT,
        lse.float().contiguous(),
        dd.contiguous(),
        ids.float().reshape(1, -1).contiguous(),
        scale=float(scale),
        window=int(window),
        **({} if tiles is None else {"tiles": tiles}),
        **({"bthd": True} if bthd else {}),
    )
    dk, dv = (x.reshape(hkv, d, b, t).permute(2, 0, 3, 1) for x in (dkT, dvT))
    return dq, dk, dv

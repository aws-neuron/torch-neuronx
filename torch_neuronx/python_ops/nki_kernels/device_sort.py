"""Bitonic sort in SBUF, on one NeuronCore or split over the two LNC2 cores.

Input layout: [128, M] fp32, element i = p * M + f at (p, f), M a power of two >= 128. The LNC2
kernels take [2, 128, M]. Core c sorts half c, and core 1 sorts in descending order, so the halves
form one bitonic sequence. A cross-core stage (sendrecv) and the in-half stages finish the sort.

The kernels sort (k, v) pairs in lexicographic order and return the sorted ``v``. ``k``
is any fp32 value except NaN. ``v`` holds integers below 2**24, unique among equal keys. A pair
(a, b) swaps when k_a > k_b, or when k_a == k_b and v_a > v_b. With d = v_b - v_a and the swap
flag sw, the payloads become v_a + sw * d and v_b - sw * d, which is exact.

A descending block of a merge level negates its keys and payloads, so every stage sorts ascending.
A stage with stride s >= M runs on the TensorE-transposed layout, where the pair is on the free
axis. The transpose and the VectorE fp32 copy, compare, min and max are bit exact.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from neuronxcc.private_nkl.utils.kernel_helpers import get_program_sharding_info

_P = 128
_V = nisa.engine.vector


class _Bufs:
    def __init__(self, p, m):
        f32 = nl.float32
        self.p, self.m = p, m
        self.k = [nl.ndarray((p, m), dtype=f32, buffer=nl.sbuf, name=f"k{i}") for i in range(2)]
        self.kt = [nl.ndarray((p, m), dtype=f32, buffer=nl.sbuf, name=f"kt{i}") for i in range(2)]
        self.v = [nl.ndarray((p, m), dtype=f32, buffer=nl.sbuf, name=f"v{i}") for i in range(2)]
        self.vt = [nl.ndarray((p, m), dtype=f32, buffer=nl.sbuf, name=f"vt{i}") for i in range(2)]
        self.tmp = [
            nl.ndarray((p, m // 2), dtype=f32, buffer=nl.sbuf, name=f"t{i}") for i in range(5)
        ]
        self.f_idx = nl.ndarray((p, m), dtype=nl.int32, buffer=nl.sbuf, name="f_idx")
        nisa.iota(self.f_idx, pattern=[[1, m]], offset=0, channel_multiplier=0)
        self.p_idx = nl.ndarray((p, 1), dtype=nl.int32, buffer=nl.sbuf, name="p_idx")
        nisa.iota(self.p_idx, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        self.bits = nl.ndarray((p, m), dtype=nl.int32, buffer=nl.sbuf, name="bits")
        self.sgn = nl.ndarray((p, m), dtype=f32, buffer=nl.sbuf, name="sgn")
        self.pbits = nl.ndarray((p, 1), dtype=nl.int32, buffer=nl.sbuf, name="pbits")
        self.psgn = nl.ndarray((p, 1), dtype=f32, buffer=nl.sbuf, name="psgn")


def _exchange(ka, kb, oka, okb, va, vb, ova, ovb, tmp):
    """Write the ascending compare-exchange of (ka, kb) and of the payloads (va, vb) to the outputs.

    An output can be None: the cross-core stage keeps one side only."""
    gt, eq, d, td, sd = tmp
    nisa.tensor_tensor(dst=gt, data1=ka, data2=kb, op=nl.greater, engine=_V)
    nisa.tensor_tensor(dst=eq, data1=ka, data2=kb, op=nl.equal, engine=_V)
    nisa.tensor_tensor(dst=d, data1=vb, data2=va, op=nl.subtract, engine=_V)
    # td = d when the keys are equal and v_a > v_b, else 0
    nisa.scalar_tensor_tensor(
        dst=td, data=d, op0=nl.minimum, operand0=0.0, op1=nl.multiply, operand1=eq
    )
    nisa.tensor_tensor(dst=sd, data1=gt, data2=d, op=nl.multiply, engine=_V)
    nisa.tensor_tensor(dst=sd, data1=sd, data2=td, op=nl.add, engine=_V)
    if ova is not None:
        nisa.tensor_tensor(dst=ova, data1=va, data2=sd, op=nl.add, engine=_V)
    if ovb is not None:
        nisa.tensor_tensor(dst=ovb, data1=vb, data2=sd, op=nl.subtract, engine=_V)
    if oka is not None:
        nisa.tensor_tensor(dst=oka, data1=ka, data2=kb, op=nl.minimum, engine=_V)
    if okb is not None:
        nisa.tensor_tensor(dst=okb, data1=ka, data2=kb, op=nl.maximum, engine=_V)


def _stage(bufs, k_src, k_dst, v_src, v_dst, s):
    sh = (bufs.p, bufs.m // (2 * s), 2, s)
    k_in, k_out = k_src.reshape(sh), k_dst.reshape(sh)
    args = (k_in[:, :, 0, :], k_in[:, :, 1, :], k_out[:, :, 0, :], k_out[:, :, 1, :])
    v_in, v_out = v_src.reshape(sh), v_dst.reshape(sh)
    tmp = [t.reshape((bufs.p, bufs.m // (2 * s), s)) for t in bufs.tmp]
    _exchange(*args, v_in[:, :, 0, :], v_in[:, :, 1, :], v_out[:, :, 0, :], v_out[:, :, 1, :], tmp)


def _transpose(src, dst, m):
    for t in range(m // _P):
        ps = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps, data=src[:, t * _P : (t + 1) * _P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=dst[:, t * _P : (t + 1) * _P], src=ps, engine=_V)


def _merge(bufs, cur, s):
    """Run ascending stages with strides s, s/2, ..., 1 on buffer ``cur``. Return the new index."""
    m = bufs.m
    v, vt = bufs.v, bufs.vt
    if s >= m:
        _transpose(bufs.k[cur], bufs.kt[0], m)
        _transpose(v[cur], vt[0], m)
        bc = 0
        while s >= m:
            _stage(bufs, bufs.kt[bc], bufs.kt[1 - bc], vt[bc], vt[1 - bc], s // m)
            bc = 1 - bc
            s //= 2
        _transpose(bufs.kt[bc], bufs.k[cur], m)
        _transpose(vt[bc], v[cur], m)
    while s >= 1:
        _stage(bufs, bufs.k[cur], bufs.k[1 - cur], v[cur], v[1 - cur], s)
        cur = 1 - cur
        s //= 2
    return cur


def _negate(bufs, cur, sign=None):
    """Multiply keys and payloads by ``sign``: tile sgn [p, m], tile psgn [p, 1], or -1."""
    for a in (bufs.k[cur], bufs.v[cur]):
        if sign is bufs.sgn:
            nisa.tensor_tensor(dst=a, data1=a, data2=sign, op=nl.multiply, engine=_V)
        else:
            nisa.tensor_scalar(
                dst=a, data=a, op0=nl.multiply, operand0=-1.0 if sign is None else sign
            )


def _sort(bufs):
    """Bitonic sort of the 128 * m elements in buffer 0. Returns the result buffer index."""
    log_m = bufs.m.bit_length() - 1
    levels = log_m + 7
    cur = 0
    for j in range(1, levels + 1):
        sign = None
        if j < log_m:
            nisa.tensor_scalar(
                dst=bufs.bits,
                data=bufs.f_idx,
                op0=nl.right_shift,
                operand0=j,
                op1=nl.bitwise_and,
                operand1=1,
            )
            nisa.tensor_scalar(
                dst=bufs.sgn,
                data=bufs.bits,
                op0=nl.multiply,
                operand0=-2.0,
                op1=nl.add,
                operand1=1.0,
            )
            sign = bufs.sgn
        elif j < levels:
            nisa.tensor_scalar(
                dst=bufs.pbits,
                data=bufs.p_idx,
                op0=nl.right_shift,
                operand0=j - log_m,
                op1=nl.bitwise_and,
                operand1=1,
            )
            nisa.tensor_scalar(
                dst=bufs.psgn,
                data=bufs.pbits,
                op0=nl.multiply,
                operand0=-2.0,
                op1=nl.add,
                operand1=1.0,
            )
            sign = bufs.psgn
        if sign is not None:
            _negate(bufs, cur, sign)
        cur = _merge(bufs, cur, 1 << (j - 1))
        if sign is not None:
            _negate(bufs, cur, sign)
    return cur


def _one_core(k, v):
    p, m = k.shape
    out = nl.ndarray((p, m), dtype=nl.float32, buffer=nl.shared_hbm)
    _, _, shard_id = get_program_sharding_info()
    if shard_id == 0:
        bufs = _Bufs(p, m)
        nisa.dma_copy(dst=bufs.k[0], src=k)
        nisa.dma_copy(dst=bufs.v[0], src=v)
        cur = _sort(bufs)
        nisa.dma_copy(dst=out, src=bufs.v[cur])
    return out


def _two_core(k, v):
    _, p, m = k.shape
    out = nl.ndarray((2, p, m), dtype=nl.float32, buffer=nl.shared_hbm)
    _, _, shard_id = get_program_sharding_info()
    bufs = _Bufs(p, m)
    nisa.dma_copy(dst=bufs.k[0], src=k[shard_id])
    nisa.dma_copy(dst=bufs.v[0], src=v[shard_id])
    if shard_id == 1:
        _negate(bufs, 0)
    cur = _sort(bufs)
    if shard_id == 1:
        _negate(bufs, cur)
    ok = nl.ndarray((p, m), dtype=nl.float32, buffer=nl.sbuf, name="ok")
    nisa.sendrecv(
        src=bufs.k[cur], dst=ok, send_to_rank=1 - shard_id, recv_from_rank=1 - shard_id, pipe_id=0
    )
    ov = nl.ndarray((p, m), dtype=nl.float32, buffer=nl.sbuf, name="ov")
    nisa.sendrecv(
        src=bufs.v[cur], dst=ov, send_to_rank=1 - shard_id, recv_from_rank=1 - shard_id, pipe_id=1
    )
    # Element f of core 0 pairs with element f of core 1. Core 0 keeps the low side.
    nxt = 1 - cur
    for h in range(2):
        sl = slice(h * (m // 2), (h + 1) * (m // 2))
        own_k, oth_k = bufs.k[cur][:, sl], ok[:, sl]
        ka, kb = (own_k, oth_k) if shard_id == 0 else (oth_k, own_k)
        dk = bufs.k[nxt][:, sl]
        okab = (dk, None) if shard_id == 0 else (None, dk)
        own_v, oth_v = bufs.v[cur][:, sl], ov[:, sl]
        va, vb = (own_v, oth_v) if shard_id == 0 else (oth_v, own_v)
        dv = bufs.v[nxt][:, sl]
        ovab = (dv, None) if shard_id == 0 else (None, dv)
        _exchange(ka, kb, *okab, va, vb, *ovab, bufs.tmp)
    cur = _merge(bufs, nxt, (p * m) // 2)
    nisa.dma_copy(dst=out[shard_id], src=bufs.v[cur])
    return out


@nki.jit
def bitonic_pairs_kernel(k, v):
    """Payloads of the (k, v) pairs in lexicographic order, [128, M], one core."""
    return _one_core(k, v)


@nki.jit
def bitonic_pairs_lnc2_kernel(k, v):
    """Payloads of the (k, v) pairs in lexicographic order, [2, 128, M], one half per LNC2 core."""
    return _two_core(k, v)

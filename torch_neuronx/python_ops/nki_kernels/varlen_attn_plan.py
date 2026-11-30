"""Plan and step table of the varlen attention kernel in ``varlen_attn.py``.

``attention`` and ``attention_backward`` are the entry points of the varlen attention op:
``plan`` picks the kernel or the nkilib path for each call. The FlexAttention route calls
``supported``, ``forward`` and ``backward`` directly. The plans read only shapes, dtypes and
``max_q``, so they need no device read. A traced call (torch.compile) runs on the kernel only
when the trace holds ``max_q`` as a constant, so no guard reads it.
"""

import collections
import functools
import math
import os

import torch
import torch.nn.functional as F  # noqa: N812

from torch_neuronx.python_ops.shared.context import ExecutionContext
from torch_neuronx.utils import get_logical_neuron_cores

TILE = 128
KV_SLOTS = 4
DG_OFF = 1 << 20
# Forward tables: groups of _GQ full query tiles (_GB rows), lane steps of one (tile, key block).
_GQ = 4
_GB = _GQ * TILE
_BIGI = 1 << 24
_WF = 6
_SEC = 4
_GLONG = 2048
_GQL = 16
_M8 = True
_SEP = 6
_DTYPES = (torch.bfloat16,)
_MAX_HEAD_DIM = 128
_MAX_HEADS_PER_CORE = 32
_MAX_BWD_HEADS_PER_CORE = 16
_MAX_BWD_KV_HEADS_PER_CORE = 8
# SBUF bytes per partition for the loads and the resident state of one loop iteration.
_SBUF_BUDGET_BWD = 150 * 1024
_MAX_BUILD_CELLS = 1 << 25
_FWD_OOB_TOTAL = 131072
_MIN_SEQ_BUCKET = 8
# A kernel runs when max_q * k <= T (max_q * T bounds sum(L_i^2)), with k the crossover of the
# whole eager op against the nkilib path on the worst mix (k sequences of T / k), layouts included.
# Forward rows: (causal, T from, T to, q heads per core, head dims, k).
# None matches any value. A call that no row matches runs on the nkilib kernels.
_FWD_RULES = (
    (True, 4096, 32768, (4, 8), (128,), 1),
    (True, 8192, None, (4, 8), (64, 128), 2),
    (True, 4096, 8192, (8,), None, 6),
    (True, 4096, 8192, (4, 16), None, 16),
    (False, 16384, None, None, None, 4),
    (False, 768, 3073, (8,), (72, 80), 1),
    (False, 3073, 16384, (8,), (72, 80), 2),
)
_BWD_K = 3
# Backward rows, as the forward rows with one more field before k: True for MHA only, False for
# GQA only, None for both. A call that no row matches uses _BWD_K.
_BWD_RULES = (
    (True, 8192, None, (2, 4, 8), (128,), False, 1),
    (True, 4096, None, (4, 8), (128,), None, 2),
)
_KB = 512
_BWD_W = 10
_TABLE_CACHE_SIZE = 4
_TABLE_CACHE: collections.OrderedDict = collections.OrderedDict()
# The backward tables of a long call are large, so fewer of them stay cached.
_BWD_TABLE_CACHE_SIZE = 2
_BWD_TABLE_CACHE: collections.OrderedDict = collections.OrderedDict()
# A kernel call warms the nkilib path only if a sequence of at most _PREWARM_MAX_Q tokens can send
# a later call of its shape class there (max_q > T / k).
_PREWARM_MAX_Q = 4096
_PREWARM_MAX_Q_RELEASE = 8192
_WARMED: set = set()
FAST_PATH_ENV = "TORCH_NEURONX_FLEX_VARLEN_FAST_PATH"


def fast_paths() -> bool:
    """False when ``TORCH_NEURONX_FLEX_VARLEN_FAST_PATH`` is false.

    flex_attention and varlen_attn then take the kernels and routes of release 2.34. Only the
    num_splits=1 and causal sliding-window support stays.
    """
    value = os.environ.get(FAST_PATH_ENV)
    return value is None or value.lower() in ("1", "true", "yes")


def _same_tensor(a, b) -> bool:
    """Return True if ``a`` and ``b`` view the same memory with the same layout.

    Autograd can give a saved tensor back as a new object, so an identity test is not enough.
    """
    if a is b:
        return True
    same = a.untyped_storage()._cdata == b.untyped_storage()._cdata
    return same and (a.dtype, a.shape, a.stride(), a.storage_offset()) == (
        b.dtype,
        b.shape,
        b.stride(),
        b.storage_offset(),
    )


def _inputs_ok(query, key, cum_seq_q, cum_seq_k) -> bool:
    total, _, d = query.shape
    if query.dtype not in _DTYPES or key.shape[0] != total or d > _MAX_HEAD_DIM or total == 0:
        return False
    return cum_seq_q.dtype in (torch.int32, torch.int64) and _same_tensor(cum_seq_q, cum_seq_k)


def lanes(heads: int, lnc: int) -> int:
    """Return the forward lanes per iteration for ``heads`` query heads."""
    per_core = heads // lnc
    return 16 if per_core <= 4 else (8 if per_core <= 8 else (4 if per_core <= 16 else 2))


def _head_chunks(heads: int, heads_kv: int, lnc: int) -> tuple[int, int]:
    """Return the query heads per core that the forward handles at once, and per batch."""
    hcc = min(8, heads // lnc, 4 * (heads // heads_kv))
    return hcc, hcc


_N_EDGE = 2


_WIN_GROUPS = 2048


def window_groups(window):
    """Whether a window runs the full 512-row groups (with edge blocks) instead of the lanes.

    Below 2048 keys the lanes are faster: a group then has only 1 or 2 key blocks.
    """
    return window >= _WIN_GROUPS


def forward_table_sizes(total, batch, causal, n_lanes, glong=_GLONG, gql=_GQL, window=0):
    """Return the group rows, the entry slots, the step slots, the lane iterations and the long and
    1024-row group rows."""
    gbl = gql * TILE
    # groups: <= ceil(ntile / 4) per sequence with ln >= 512, <= 2 total / 512 in total
    n_groups = 2 * (total // _GB) + 1
    # 8-tile groups: <= ceil(ln / 1024) per sequence with ln >= glong
    n_l = total // gbl + total // glong + 1
    n_l = (total // 2048 + 1, 2 * (total // glong) + 1) if gql == 16 else (1, n_l)
    # lane entries: tiles of sequences with ln < 512 (one step each) + <= 4 leftover tiles of
    # each sequence with
    # 512 <= ln < glong (<= glong / 512 steps each)
    n_ent = min(total // TILE + batch, total)
    n_steps = n_ent + 4 * (total // _GB) * (glong // _GB)
    if window:
        # Every tile is a lane entry; it steps over the key blocks that its rows' windows touch.
        n_steps = n_ent * (min(window, total) // _GB + 2)
    n_iter = -(-n_steps // n_lanes) + glong // _GB + 1
    return n_groups, n_ent, n_steps, n_iter, n_l


def steps_per_iter_backward(heads: int, heads_kv: int, d: int, lnc: int) -> int:
    """Return the backward steps per loop iteration that fit SBUF, or 0 if one step does not fit."""
    per_core = heads // lnc
    kv = heads_kv // lnc if kv_split(heads, heads_kv, lnc) else 1
    step = 2 * (2 * per_core * TILE + 2 * per_core * d + 2 * kv * _KB + KV_SLOTS * kv * d)
    step += 8 * per_core + 4 * _BWD_W
    resident = 4 * KV_SLOTS * 2 * kv * d + 4 * per_core * d + 2 * 2 * _KB * (per_core // kv)
    p = 4 if kv <= 2 else 2
    while p and p * step + resident > _SBUF_BUDGET_BWD:
        p //= 2
    return p


def seq_bucket(batch: int) -> int:
    """Return the sequence count of the step tables for ``batch`` sequences.

    The tables hold at least one more sequence than the call, so the rows after ``cu[-1]`` form a
    sequence. A new sequence count inside one bucket reuses the compiled graphs.
    """
    bucket = _MIN_SEQ_BUCKET
    while bucket < batch + 1:
        bucket *= 2
    return bucket


_CU_TEMPLATES: dict = {}


def _bucket_cu(cu, total):
    """Pad ``cu`` to ``seq_bucket`` sequences with two runtime copies.

    A runtime copy runs no graph, so a new sequence count compiles nothing, and a call launches
    no graph for the pad. The template that holds the pad value is built once per shape.
    """
    from torch_neuronx import _C

    batch = cu.shape[0] - 1
    shape = (seq_bucket(batch) + 1,)
    key = (cu.device, cu.dtype, shape, total)
    if key not in _CU_TEMPLATES:
        _CU_TEMPLATES[key] = cu.new_full(shape, total)
    padded = cu.new_empty(shape)
    _C._nrt_copy_neuron_to_neuron_tensor(_CU_TEMPLATES[key], padded)
    _C._nrt_copy_neuron_to_neuron_tensor(cu.contiguous(), padded[: batch + 1])
    return padded


def _pad_cu(cu, total, traced):
    """Return ``cu`` padded to ``seq_bucket`` sequences, the length the table build takes."""
    if not traced:
        return _bucket_cu(cu, total)
    batch = cu.shape[0] - 1
    return F.pad(cu.to(torch.int32), (0, seq_bucket(batch) - batch), value=total)


def supported(query, key, value, cum_seq_q, cum_seq_k, causal, window=0, eager=False) -> bool:
    """Return True if the kernel can run the call, with a causal window of ``window`` keys.

    ``eager``: the call runs the eager forward kernel (not the traced head-major form).
    """
    total, heads, d = query.shape
    heads_kv = key.shape[1]
    if not _inputs_ok(query, key, cum_seq_q, cum_seq_k):
        return False
    # The forward kernel reads out of bounds at this size, eager and traced (open bug).
    if total >= _FWD_OOB_TOTAL:
        return False
    lnc = int(get_logical_neuron_cores())
    if lnc not in (1, 2) or heads % lnc or heads // lnc > _MAX_HEADS_PER_CORE:
        return False
    per_core, groups = heads // lnc, heads // heads_kv
    hcc, hb = _head_chunks(heads, heads_kv, lnc)
    if per_core % groups and groups % per_core:
        return False
    if per_core % hcc or (hcc % groups and groups % hcc) or hcc % hb:
        return False
    validated_mha = (per_core == 8 and d in (72, 80, 128)) or (per_core == 16 and d == 64)
    if groups == 1 and per_core >= 8 and not validated_mha:
        return False
    n_lanes = lanes(heads, lnc)
    _, n_ent, n_steps, _, _ = forward_table_sizes(
        total, seq_bucket(cum_seq_q.shape[0] - 1), causal, n_lanes, window=window
    )
    return n_steps * n_ent <= _MAX_BUILD_CELLS


def forward_k(causal: bool, total: int, heads_per_core: int, d: int) -> int | None:
    """Return the forward max_q rule k for a call, or None if no measured row matches."""
    for rule_causal, lo, hi, heads, dims, k in _FWD_RULES:
        if causal != rule_causal or total < lo or (hi is not None and total >= hi):
            continue
        if (heads is None or heads_per_core in heads) and (dims is None or d in dims):
            return k
    return None


def backward_k(causal: bool, total: int, heads_per_core: int, d: int, mha: bool = False) -> int:
    """Return the backward max_q rule k for a call."""
    for rule_causal, lo, hi, heads, dims, rule_mha, k in _BWD_RULES:
        if causal != rule_causal or total < lo or (hi is not None and total >= hi):
            continue
        if rule_mha is not None and rule_mha != mha:
            continue
        if (heads is None or heads_per_core in heads) and (dims is None or d in dims):
            return k
    return _BWD_K


def _plan_key(query, key, cum_seq_q, cum_seq_k, max_q, causal, traced):
    same = _same_tensor(cum_seq_q, cum_seq_k)
    cu = (cum_seq_q.shape[0], cum_seq_q.dtype, same)
    max_q = _static_max_q(max_q) if traced else int(max_q)
    return (tuple(query.shape), query.dtype, tuple(key.shape), cu, max_q, bool(causal), traced)


def _static_max_q(max_q):
    """``max_q`` of a traced call if the trace holds it as a constant, else None."""
    if not fast_paths():
        return None
    return max_q if isinstance(max_q, int) and not isinstance(max_q, bool) else None


def _meta_args(q_shape, dtype, k_shape, cu):
    q = torch.empty(q_shape, dtype=dtype, device="meta")
    k = torch.empty(k_shape, dtype=dtype, device="meta")
    cu_q = torch.empty(cu[0], dtype=cu[1], device="meta")
    cu_k = cu_q if cu[2] else torch.empty(cu[0], dtype=cu[1], device="meta")
    return q, k, cu_q, cu_k


def plan(query, key, value, cum_seq_q, cum_seq_k, max_q, causal, traced=False) -> str | None:
    """Return ``"flat"`` if the call runs on the kernel in ``varlen_attn.py``, else None.

    A traced call picks the kernel only when the trace holds ``max_q`` as a constant, so the
    choice adds no guard. Other traced calls run on the nkilib kernels.
    """
    if traced and _static_max_q(max_q) is None:
        return None
    args = _plan_key(query, key, cum_seq_q, cum_seq_k, max_q, causal, traced)
    return _plan_cached(*args, int(get_logical_neuron_cores()))


@functools.lru_cache(maxsize=256)
def _plan_cached(q_shape, dtype, k_shape, cu, max_q, causal, traced, lnc):
    return _plan(*_meta_args(q_shape, dtype, k_shape, cu), max_q, causal, lnc)


def _plan(query, key, cum_seq_q, cum_seq_k, max_q, causal, lnc):
    if not supported(query, key, key, cum_seq_q, cum_seq_k, causal, eager=True):
        return None
    total, heads, d = query.shape
    k = forward_k(causal, total, heads // lnc, d)
    return "flat" if k is not None and max_q * k <= total else None


def kv_split(heads: int, heads_kv: int, lnc: int) -> bool | None:
    """Return how the backward splits the key heads over the cores.

    True: each core owns ``heads_kv / lnc`` key heads. False: ``heads_kv == 1``, and each core
    gives partial dK and dV sums. None: no split works.
    """
    if heads % lnc:
        return None
    if heads_kv % lnc == 0:
        return True
    return False if heads_kv == 1 else None


def _kv_per_core_backward(heads_kv: int, lnc: int) -> int:
    return heads_kv // lnc if heads_kv % lnc == 0 else 1


def supported_backward(query, key, cum_seq_q, cum_seq_k, causal) -> bool:
    """Return True if the backward kernel can run the call."""
    total, heads, d = query.shape
    heads_kv = key.shape[1]
    if not _inputs_ok(query, key, cum_seq_q, cum_seq_k):
        return False
    lnc = int(get_logical_neuron_cores())
    if lnc not in (1, 2) or kv_split(heads, heads_kv, lnc) is None:
        return False
    if _kv_per_core_backward(heads_kv, lnc) > _MAX_BWD_KV_HEADS_PER_CORE:
        return False
    if heads // lnc > _MAX_BWD_HEADS_PER_CORE or not steps_per_iter_backward(
        heads, heads_kv, d, lnc
    ):
        return False
    rows, batch = max(total, _KB), seq_bucket(cum_seq_q.shape[0] - 1)
    return max_steps_backward(rows, batch) * (rows // _KB + batch) <= _MAX_BUILD_CELLS


def plan_backward(
    grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, causal, traced=False
):
    """Return ``"flat"`` if the backward runs on the kernel in ``varlen_attn.py``, as ``plan``."""
    if traced and _static_max_q(max_q) is None:
        return None
    args = _plan_key(query, key, cum_seq_q, cum_seq_k, max_q, causal, traced)
    return _plan_backward_cached(*args, int(get_logical_neuron_cores()))


@functools.lru_cache(maxsize=256)
def _plan_backward_cached(q_shape, dtype, k_shape, cu, max_q, causal, traced, lnc):
    return _plan_bwd(*_meta_args(q_shape, dtype, k_shape, cu), max_q, causal, lnc)


def _plan_bwd(query, key, cum_seq_q, cum_seq_k, max_q, causal, lnc):
    if not supported_backward(query, key, cum_seq_q, cum_seq_k, causal):
        return None
    total, heads, d = query.shape
    mha = key.shape[1] == heads
    return "flat" if max_q * backward_k(causal, total, heads // lnc, d, mha) <= total else None


def _supported_eager(kind, query, key, cum_seq_q, cum_seq_k, causal) -> bool:
    """Return ``supported`` or ``supported_backward`` of an eager call, cached per shape class."""
    args = _plan_key(query, key, cum_seq_q, cum_seq_k, 0, causal, False)
    return _supported_cached(kind, *args[:4], args[5], int(get_logical_neuron_cores()))


@functools.lru_cache(maxsize=256)
def _supported_cached(kind, q_shape, dtype, k_shape, cu, causal, lnc):
    q, k, cu_q, cu_k = _meta_args(q_shape, dtype, k_shape, cu)
    if kind == "fwd":
        return supported(q, k, k, cu_q, cu_k, causal, eager=True)
    return supported_backward(q, k, cu_q, cu_k, causal)


def clear_caches():
    """Drop the cached plans and step tables (tests patch the plan limits)."""
    _plan_cached.cache_clear()
    _supported_cached.cache_clear()
    _plan_backward_cached.cache_clear()
    _TABLE_CACHE.clear()
    _BWD_TABLE_CACHE.clear()
    _CU_TEMPLATES.clear()
    _WARMED.clear()


def _cu_key(cu):
    try:
        version = cu._version
    except RuntimeError:
        return None
    layout = (cu.device, cu.dtype, tuple(cu.shape), cu.stride(), cu.storage_offset())
    return (*layout, cu.untyped_storage().data_ptr(), version)


def _tables(kind, cu, total, build):
    """Return ``build(padded cu)``, built once while ``cu`` keeps its memory and version.

    The layers of a step pass the same ``cu_seqlens`` tensor, so they share one table build. An
    in-place write to ``cu`` bumps its version and builds new tables. The cache entry holds ``cu``,
    so no other tensor can take its memory while the entry lives.
    """
    key = _cu_key(cu)
    if key is None:
        return build(_bucket_cu(cu, total))
    key = (kind, total, seq_bucket(cu.shape[0] - 1), key)
    bwd = kind[0] == "bwd"
    cache, size = (
        (_BWD_TABLE_CACHE, _BWD_TABLE_CACHE_SIZE) if bwd else (_TABLE_CACHE, _TABLE_CACHE_SIZE)
    )
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
        return hit[1]
    tables = build(_bucket_cu(cu, total))
    cache[key] = (cu, tables)
    if len(cache) > size:
        cache.popitem(last=False)
    return tables


def _run(kernel, *args):
    return kernel(*args, context=ExecutionContext(original_inputs=args, original_kwargs={}))


def _slots(counts, slots):
    """Map slot s to (group, index in group, total). Group g owns counts[g] consecutive slots."""
    g = counts.shape[0]
    ids = torch.arange(g, dtype=counts.dtype, device=counts.device)
    ends = torch.where(ids[None, :] <= ids[:, None], counts[None, :], 0).sum(1).to(counts.dtype)
    slot = torch.arange(slots, dtype=counts.dtype, device=counts.device)
    group = (ends[None, :] <= slot[:, None]).sum(1).to(counts.dtype).clamp(max=g - 1)
    return group, slot - (ends - counts)[group], ends[-1:]


def _cum_excl(x):
    """Exclusive prefix sum by comparison, exact for any integer dtype on any device."""
    ids = torch.arange(x.shape[0], device=x.device)
    return torch.where(ids[None, :] < ids[:, None], x[None, :], 0).sum(1).to(x.dtype)


def build_forward_tables(
    cu, total, causal, n_lanes, sizes=None, sec=_SEC, glong=_GLONG, gql=_GQL, m8=_M8, window=0
):
    """Build the forward tables from ``cu`` on its device. ``cu[-1]`` can be below ``total``.

    Causal sequences of at least ``glong`` rows run their 2048-row groups (``gql`` = 16), then
    their 1024-row groups (``m8``), then 512-row groups; other sequences of at least 512 rows run
    their full 512-row groups in the section or plain table and their other tiles in the lanes.

    Returns:
        ``gtab_s``, ``gtab_p``, ``ftab``, ``gtab_l``, ``gtab_m`` and ``n (1, 5)`` = (section groups,
        plain groups, lane iterations, 2048-row groups, 1024-row groups), all int32.
    """
    assert glong >= 2048 and sec <= 4
    cu = cu.to(torch.int32)
    dev = cu.device
    batch = cu.shape[0] - 1
    n_groups, n_ent, n_steps_max, n_iter, n_l = sizes or forward_table_sizes(
        total, batch, causal, n_lanes, glong, gql, window
    )
    i32 = torch.int32
    starts, lens = cu[:-1], cu[1:] - cu[:-1]
    nfull = lens // TILE
    ntile = (lens + TILE - 1) // TILE
    # ln >= glong: every tile in groups (partial last group); 512 <= ln < glong: full groups +
    # leftover tiles in n_lanes
    long_ = lens >= glong
    mid = (lens >= _GB) & ~long_
    win_g = window_groups(window)
    if window:
        # A long window runs the full 512-row groups of each sequence at least as long as the
        # window, and the other tiles in the lanes. A shorter window runs every tile in the lanes.
        mid = (lens >= max(window, _GB)) if win_g else torch.zeros_like(long_)
        long_ = torch.zeros_like(long_)
    bigd = long_ & causal
    long_ = long_ & ~bigd
    ngrp = torch.where(
        long_, (ntile + _GQ - 1) // _GQ, torch.where(mid, nfull // _GQ, torch.zeros_like(nfull))
    )
    gt = torch.where(
        long_ | bigd, ntile, torch.where(mid, (nfull // _GQ) * _GQ, torch.zeros_like(ntile))
    )

    # Group tables: interior blocks of group i are i (causal) or nfb (non-causal, same for the
    # whole sequence).
    zl = torch.zeros_like(lens)
    n16 = torch.where(bigd, lens // 2048, zl) if gql == 16 else zl
    n8 = torch.where(bigd, (lens - 2048 * n16) // 1024, zl) if (m8 or gql != 16) else zl
    done = 2048 * n16 + 1024 * n8
    n4 = torch.where(bigd, (lens - done + _GB - 1) // _GB, zl)
    if causal:
        cnt_p = torch.minimum(ngrp, torch.full_like(ngrp, sec))
        cnt_s = torch.where(bigd, n4, ngrp - cnt_p)
        first_s = torch.where(bigd, done // _GB, torch.full_like(ngrp, sec))
    else:
        nfb_seq = (lens + _GB - 1) // _GB - 1
        big_ = nfb_seq >= sec
        cnt_s = torch.where(big_, ngrp, torch.zeros_like(ngrp))
        cnt_p = ngrp - cnt_s
        first_s = torch.zeros_like(ngrp)

    def gtable(cnt, first):
        e, i, n_g = _slots(cnt, n_groups)
        i = i + first[e]
        live = torch.arange(n_groups, device=dev) < n_g
        a, ln = starts[e], lens[e]
        q0 = a + i * _GB
        if causal:
            ke = q0
            lr = torch.full_like(q0, _GB - 1)
        else:
            nfb = (ln + _GB - 1) // _GB - 1
            ke = a + nfb * _GB
            lr = ln - 1 - nfb * _GB
        z = torch.zeros_like(q0)
        lq = ln - 1 - i * _GB
        edges = []
        if win_g:
            # Interior blocks start at the first block inside every row's window; the 1 or 2
            # blocks before it are edge blocks with a per-row lower bound lo + row - kb.
            lo = q0 - (window - 1)
            kfull = a + (torch.clamp(lo + _GB - 1 - a, min=0) + _GB - 1) // _GB * _GB
            kfull = torch.minimum(kfull, q0)
            kst = torch.minimum(a + torch.clamp(lo - a, min=0) // _GB * _GB, kfull)
            ne = (kfull - kst) // _GB
            for slot in range(_N_EDGE):
                kb = torch.minimum(kst + slot * _GB, q0)
                edges += [kb, torch.where(ne > slot, lo - kb, torch.full_like(kb, _BIGI))]
            a = kfull
        ks = a + ((ke - a) // (_GB * sec)) * (_GB * sec)
        cols = [q0, a, ke, lr, ks, lq, *edges]
        t = torch.stack([torch.where(live, c, z) for c in cols], 1).to(i32)
        return t, n_g

    gtab_s, n_gs = gtable(cnt_s, first_s)

    # Long groups (causal, ln >= glong): group of R rows at q0 has interior [a, q0) in
    # sections of R keys
    # (q0 - a is a multiple of R) and an R-key diagonal at q0.
    def ltable(cnt, nrow, rows, base):
        e, i, n_g = _slots(cnt, nrow)
        live = torch.arange(nrow, device=dev) < n_g
        a, ln = starts[e], lens[e]
        q0 = a + base[e] + i * rows
        z = torch.zeros_like(q0)
        lq = ln - 1 - base[e] - i * rows
        return torch.stack(
            [
                torch.where(live, q0, z),
                torch.where(live, a, z),
                torch.where(live, q0, z),
                z,
                z,
                torch.where(live, lq, z),
            ],
            1,
        ).to(i32), n_g

    gtab_l, n_gl = ltable(n16, n_l[0], 2048, zl)
    gtab_m, n_gm = ltable(n8, n_l[1], 1024, 2048 * n16)
    gtab_p, n_gp = gtable(cnt_p, torch.zeros_like(ngrp))

    # Flat entries: tiles gt..ntile-1 of every sequence.
    e, t, n_e = _slots(ntile - gt, n_ent)
    t = t + gt[e]
    live_e = torch.arange(n_ent, device=dev) < n_e
    a, ln = starts[e], lens[e]
    nst = (t // _GQ + 1) if causal else (ln + _GB - 1) // _GB
    # First key block of the tile: the block of its first row's window start.
    j0 = torch.clamp((t * TILE - (window - 1)) // _GB, min=0) if window else torch.zeros_like(t)
    nst = nst - j0
    nst = torch.where(live_e & (ln > 0), nst, torch.zeros_like(nst))
    cs = _cum_excl(nst)
    total = (cs[-1:] + nst[-1:]).clamp(min=1)
    lane_e = torch.minimum(cs * n_lanes // total, torch.full_like(cs, n_lanes - 1))
    # Step k of entry e is global step cs[e] + k; lane s owns global steps [lo_s, hi_s).
    lane_ids = torch.arange(n_lanes, device=dev, dtype=cs.dtype)
    big = torch.full_like(cs, 1 << 30)
    in_lane = (lane_e[None, :] == lane_ids[:, None]) & (nst[None, :] > 0)
    lo_s = torch.where(in_lane, cs[None, :], big[None, :]).amin(1)
    hi_s = torch.where(in_lane, (cs + nst)[None, :], torch.zeros_like(cs)[None, :]).amax(1)
    it = torch.arange(n_iter, device=dev, dtype=cs.dtype)
    gs = lo_s[None, :] + it[:, None]  # (n_iter, n_lanes)
    real = gs < hi_s[None, :]
    gsf = gs.reshape(-1)
    ent = ((cs + nst)[None, :] <= gsf[:, None]).sum(1).to(cs.dtype).clamp(max=n_ent - 1)
    jr = gsf - cs[ent]
    j = jr + j0[ent]
    a, ln, tt = a[ent], ln[ent], t[ent]
    realf = real.reshape(-1)
    q_row = torch.where(realf, a + tt * TILE, 0)
    kv_row = torch.where(realf, a + j * _GB, 0)
    last = jr == nst[ent] - 1
    st_hi = torch.where(realf & last, torch.clamp(ln - tt * TILE, max=TILE), 0)
    rst = (jr == 0).to(cs.dtype)
    dgc = (tt * TILE - j * _GB) if causal else torch.full_like(j, _BIGI)
    lrr = torch.where(realf, ln - 1 - j * _GB, -1)
    ftab = (
        torch.stack([q_row, kv_row, st_hi, rst, dgc, lrr], 1).to(i32).reshape(n_iter, n_lanes * _WF)
    )
    n_it = (hi_s - lo_s).clamp(min=0).amax().reshape(1)
    n = torch.cat([n_gs, n_gp, n_it, n_gl, n_gm]).to(i32).reshape(1, 5)
    return gtab_s, gtab_p, ftab, gtab_l, gtab_m, n


_QW2 = 2 * TILE
_B_RF = 8
_P_SHORT = 4
_BWD_P_MID = 4
# Backward step row fields, per-row table fields and finalize block fields.
_BF_Q, _BF_QLO, _BF_QHI, _BF_KV, _BF_LO, _BF_HI, _BF_DG, _BF_KEEP, _BF_ST, _BF_FIRST = range(10)
_B4_WF = 8
_, _B4_LO, _B4_HI, *_ = range(6)


def _b4_max_steps(total, batch):
    """Static table size for any packing of total tokens into at most batch sequences (causal or
    not).
    """
    return math.ceil((total / _KB + 1) * (total / TILE + 1)) + batch


def _b4__slots(counts, slots):
    """Slot s -> (group, index in group, total). Group g owns counts[g] consecutive slots."""
    g = counts.shape[0]
    ids = torch.arange(g, dtype=counts.dtype, device=counts.device)
    ends = torch.where(ids[None, :] <= ids[:, None], counts[None, :], 0).sum(1).to(counts.dtype)
    slot = torch.arange(slots, dtype=counts.dtype, device=counts.device)
    group = (ends[None, :] <= slot[:, None]).sum(1).to(counts.dtype).clamp(max=g - 1)
    return group, slot - (ends - counts)[group], ends[-1:]


def _b4_build_schedule(cu, total, causal, p_items, s_max=None, lmin=0):
    """cu: int32 (batch+1,), cu[-1] <= total, total >= _KB. Returns tab_p (rows, p_items*_BWD_W),
    tab_1 (rows*p_items, _BWD_W) (same rows) and n (1, 3) int32 = (main rows, first remainder
    step, steps).
    """
    cu = cu.to(torch.int32)
    dev = cu.device
    batch = cu.shape[0] - 1
    s_max = s_max or _b4_max_steps(total, batch)
    s_max = -(-s_max // p_items) * p_items
    starts, lens = cu[:-1], cu[1:] - cu[:-1]
    lens = torch.where(lens > lmin, lens, torch.zeros_like(lens))
    nq = torch.where(lens >= TILE, (lens + TILE - 1) // TILE, (lens > 0).to(lens.dtype))
    nb = (lens + _KB - 1) // _KB
    # Level 1: KV blocks.
    e, j, n_blk = _b4__slots(nb, total // _KB + batch)
    live = torch.arange(e.shape[0], device=dev) < n_blk
    a, ln, n = starts[e], lens[e], nq[e]
    t0 = 4 * j if causal else torch.zeros_like(j)
    cnt = torch.where(live, n - t0, torch.zeros_like(n))
    s = a + _KB * j
    w = torch.where(ln >= _KB, torch.minimum(s, a + ln - _KB), torch.clamp(a, max=total - _KB))
    lo = s - w
    hi = torch.minimum(s + _KB, a + ln) - w
    # Level 2: query tiles of each block.
    g, k, n_steps = _b4__slots(cnt, s_max)
    a, ln, w, lo, hi, j, t0, cnt = a[g], ln[g], w[g], lo[g], hi[g], j[g], t0[g], cnt[g]
    t = t0 + k
    short = ln < TILE
    qs = torch.minimum(t * TILE, ln - TILE)
    wq = torch.clamp(a, max=total - TILE)
    q_row = torch.where(short, wq, a + qs)
    qlo = torch.where(short, a - wq, t * TILE - qs)
    qhi = torch.where(short, a - wq + ln, torch.full_like(qlo, TILE))
    dg = (q_row - w) if causal else torch.full_like(w, DG_OFF)
    keep = (k > 0).to(k.dtype)
    st = (k == cnt - 1).to(k.dtype)
    first = (j == 0).to(k.dtype)
    cols = [q_row, qlo, qhi, w, lo, hi, dg, keep, st, first]
    tab = torch.stack([c.to(torch.int32) for c in cols], 1)
    main = n_steps // p_items
    nn = torch.cat([main, main * p_items, n_steps]).to(torch.int32).reshape(1, 3)
    return tab.reshape(s_max // p_items, p_items * _BWD_W), tab, nn


def _b4_max_steps2(total, batch):
    return math.ceil((total / _KB + 1) * (total / _QW2 + 1)) + batch


def _b4_build_schedule_short(cu, total, causal, p_items, p_short, s_max=None):
    """Main table for sequences longer than 128 tokens, plus a table with one 128x128 step per
    sequence of 1..128 tokens (window w = min(a, total - 128); fields as in build_schedule with
    st = first = 1, keep = 0). n (1, 6) = (main rows, main first remainder, main steps, short
    rows, short first remainder, short steps).
    """
    tab_p, tab_1, nn = _b4_build_schedule(cu, total, causal, p_items, s_max, lmin=TILE)
    cu = cu.to(torch.int32)
    batch = cu.shape[0] - 1
    starts, lens = cu[:-1], cu[1:] - cu[:-1]
    sel = (lens > 0) & (lens <= TILE)
    e, _, n_s = _b4__slots(sel.to(lens.dtype), -(-batch // p_short) * p_short)
    live = torch.arange(e.shape[0], device=cu.device) < n_s
    a = starts[e]
    ln = torch.where(live, lens[e], torch.zeros_like(a))
    w = torch.clamp(a, max=total - TILE)
    lo = torch.where(live, a - w, torch.zeros_like(a))
    hi = lo + ln
    dg = torch.zeros_like(w) if causal else torch.full_like(w, DG_OFF)
    one = torch.ones_like(w)
    cols = [w, lo, hi, w, lo, hi, dg, torch.zeros_like(w), one, one]
    tab = torch.stack([c.to(torch.int32) for c in cols], 1)
    ms = n_s // p_short
    n = torch.cat([nn.reshape(-1), ms, ms * p_short, n_s]).to(torch.int32).reshape(1, 6)
    return tab_p, tab_1, tab.reshape(-1, p_short * _BWD_W), tab, n


def _b4__seq_table(
    cu, total, causal, qw, lmin, lmax, s_max, with_dst=False, slot_base=None, window=0
):
    """Steps of the sequences with lmin < ln <= lmax (lmax None: no limit), qw-row query windows."""
    lens = cu[1:] - cu[:-1]
    keep = (lens > lmin) if lmax is None else ((lens > lmin) & (lens <= lmax))
    # Zero-length the other sequences; the same starts keep every window in place.
    lens_k = torch.where(keep, lens, torch.zeros_like(lens))
    starts = cu[:-1]
    return _b4__kind_table_s(starts, lens_k, total, causal, qw, s_max, with_dst, slot_base, window)


def _b4__kind_table_s(
    starts, lens_k, total, causal, qw, s_max, with_dst=False, slot_base=None, window=0
):
    dev = starts.device
    batch = starts.shape[0]
    nq = torch.where(lens_k >= qw, (lens_k + qw - 1) // qw, (lens_k > 0).to(lens_k.dtype))
    nb = (lens_k + _KB - 1) // _KB
    e, j, n_blk = _b4__slots(nb, total // _KB + batch)
    live = torch.arange(e.shape[0], device=dev) < n_blk
    a, ln, n = starts[e], lens_k[e], nq[e]
    # Non-causal: a data-dependent zero; a constant here does not compile in the eager table graph.
    t0 = (_KB // qw) * j if causal else torch.minimum(j, starts[:1] * 0)
    t_end = n
    if window:
        # Query windows past the last query that sees a key of the block hold no step.
        t_end = torch.minimum(n, (_KB * j + _KB - 1 + window - 1) // qw + 1)
    cnt = torch.where(live, torch.clamp(t_end - t0, min=0), torch.zeros_like(n))
    s = a + _KB * j
    w = torch.where(ln >= _KB, torch.minimum(s, a + ln - _KB), torch.clamp(a, max=total - _KB))
    lo = s - w
    hi = torch.minimum(s + _KB, a + ln) - w
    g, k, n_steps = _b4__slots(cnt, s_max)
    a, ln, w, lo, hi, j, cnt = a[g], ln[g], w[g], lo[g], hi[g], j[g], cnt[g]
    t = t0[g] + k
    short = ln < qw
    qs = torch.minimum(t * qw, ln - qw)
    wq = torch.clamp(a, max=total - qw)
    q_row = torch.where(short, wq, a + qs)
    qlo = torch.where(short, a - wq, t * qw - qs)
    qhi = torch.where(short, a - wq + ln, torch.full_like(qlo, qw))
    # Non-causal: data-dependent too, for the same reason.
    dg = (q_row - w) if causal else (q_row - w) + DG_OFF
    keep = (k > 0).to(k.dtype)
    st = (k == cnt - 1).to(k.dtype)
    first = (j == 0).to(k.dtype)
    if slot_base is not None:
        # The step's block slot column (every block has its own 512-column slot).
        first = ((slot_base[e[g]] + j) * _KB).to(torch.int32)
    elif with_dst:
        # dK|dV store row of the step: the window's own rows for a full block, else the
        # sequence's slot past
        # total + 512 (finish gathers it), and the scratch rows [total, total + 512)
        # before the block's last step.
        full = (lo == 0) & (hi == _KB)
        first = torch.where(
            st > 0, torch.where(full, w, total + _KB + _KB * e[g]), torch.full_like(w, total)
        )
    cols = [q_row, qlo, qhi, w, lo, hi, dg, keep, st, first]
    return torch.stack([c.to(torch.int32) for c in cols], 1), n_steps


def _b4_build_rows_rmw(tab, total, p_items, halves=1):
    """Per-row table for kernels that zero dQ first and only add: field 1 = row (or scratch) for
    every valid row, field 2 = valid. Layout as build_rows / build_rows_w.
    """
    p = torch.arange(TILE, dtype=torch.int32, device=tab.device)[None, None, :]
    h2 = torch.arange(halves, dtype=torch.int32, device=tab.device)[None, :, None]
    c = lambda f: tab[:, f : f + 1, None]  # noqa: E731
    pr = p + TILE * h2
    ok = (pr >= c(_BF_QLO)) & (pr < c(_BF_QHI))
    shape = (tab.shape[0], halves, TILE)
    scratch = (total + p).expand(shape)
    z = torch.zeros(shape, dtype=torch.int32, device=tab.device)
    cols = [scratch, torch.where(ok, c(_BF_Q) + pr, scratch), ok.to(torch.int32).expand(shape)] + [
        z
    ] * (_B_RF - 3)
    rows = torch.stack(cols, 3).to(torch.int32)
    n = rows.shape[0]
    return rows.reshape(n // p_items, p_items * halves * TILE * _B_RF), rows.reshape(
        n, halves * TILE * _B_RF
    )


def _b4_n_blocks(total, batch):
    """Static bound on 512-key blocks: sequences of over 128 tokens only (at most total // 129)."""
    return total // _KB + min(batch, total // (TILE + 1))


def _b4__block_ids(cu):
    lens = cu[1:] - cu[:-1]
    nb = torch.where(lens > TILE, (lens + _KB - 1) // _KB, torch.zeros_like(lens))
    ids = torch.arange(nb.shape[0], dtype=nb.dtype, device=cu.device)
    base = torch.where(ids[None, :] < ids[:, None], nb[None, :], 0).sum(1).to(nb.dtype)
    return nb, base


def _b4__dst(tab, n_steps, scratch):
    """Store column: the block's slot at its last step in this table, scratch otherwise."""
    st = tab[:, _BF_ST] > 0
    col = torch.where(st, tab[:, _BF_FIRST], torch.full_like(tab[:, _BF_FIRST], scratch))
    return torch.cat([tab[:, :_BF_FIRST], col[:, None]], 1)


def _b4_wide_tables(cu, total, causal, s_max, slot_base, window=0):
    """Return the 256-row step tables built directly, with no compaction scatter.

    The edge table holds the steps that need a mask; the full table the mask-free ones (a whole
    block, all 256 rows valid, every key at or before every query). Each is in block order
    (sequence, block j, window t ascending), as split_full orders them; rows past the counts are
    zeros. Returns (edge (s_max, _BWD_W), n_edge (1,), full (s_max, _BWD_W), n_full (1,)), with
    F_FIRST the block's slot column.
    """
    dev = cu.device
    starts, lens = cu[:-1], cu[1:] - cu[:-1]
    batch = starts.shape[0]
    l_all = torch.where(lens >= _QW2, lens, torch.zeros_like(lens))
    nb = (l_all + _KB - 1) // _KB
    e, j, n_blk = _b4__slots(nb, total // _KB + batch)
    live_b = torch.arange(e.shape[0], device=dev) < n_blk
    a, ln = starts[e], l_all[e]
    n = (ln + _QW2 - 1) // _QW2  # windows of the sequence
    nfw = ln // _QW2  # windows that end inside the sequence (not moved back)
    t0 = 2 * j if causal else torch.minimum(j, starts[:1] * 0)
    blk_full = (_KB * j + _KB) <= ln
    tf0 = torch.minimum(2 * j + 2, n) if causal else torch.minimum(j, starts[:1] * 0)
    n_full = torch.where(live_b & blk_full, torch.clamp(nfw - tf0, min=0), torch.zeros_like(j))
    moved = (ln % _QW2) != 0
    # Edge windows: partial blocks: all of [t0, n). Full blocks: [t0, tf0) and the moved-back last
    # window.
    n_lead = torch.where(
        blk_full, torch.clamp(torch.minimum(tf0, n) - t0, min=0), torch.clamp(n - t0, min=0)
    )
    last_edge = (blk_full & moved & ((n - 1) >= t0) & ((n - 1) >= tf0)).to(j.dtype)
    tr0 = n - 1  # first trailing edge window
    if window:
        # Mask-free steps are past the diagonal and inside the window. The edge steps are the
        # diagonal windows, then the windows that the window mask cuts, up to the last that sees
        # a key of the block.
        t_end = torch.minimum(n, (_KB * j + _KB - 1 + window - 1) // _QW2 + 1)
        f1 = torch.minimum((_KB * j + window - _QW2) // _QW2 + 1, nfw)
        n_full = torch.where(live_b & blk_full, torch.clamp(f1 - tf0, min=0), torch.zeros_like(j))
        n_lead = torch.clamp(torch.minimum(tf0, t_end) - t0, min=0)
        tr0 = torch.maximum(tf0 + n_full, t0 + n_lead)
        last_edge = torch.clamp(t_end - tr0, min=0)
    n_edge = torch.where(live_b, n_lead + last_edge, torch.zeros_like(j))
    s0 = a + _KB * j
    w = torch.where(ln >= _KB, torch.minimum(s0, a + ln - _KB), torch.clamp(a, max=total - _KB))
    lo = s0 - w
    hi = torch.minimum(s0 + _KB, a + ln) - w
    slot = ((slot_base[e] + j) * _KB).to(torch.int32)
    out = []
    for cnt, full in ((n_edge, False), (n_full, True)):
        g, k, n_steps = _b4__slots(cnt, s_max)
        live = torch.arange(s_max, device=dev) < n_steps
        t = tf0[g] + k if full else torch.where(k < n_lead[g], t0[g] + k, tr0[g] + k - n_lead[g])
        ag, lg, wg = a[g], ln[g], w[g]
        qs = torch.minimum(t * _QW2, lg - _QW2)
        q_row = ag + qs
        qlo = t * _QW2 - qs
        qhi = torch.full_like(qlo, _QW2)
        dg = (q_row - wg) if causal else (q_row - wg) + DG_OFF
        keep = (k > 0).to(k.dtype)
        st = (k == cnt[g] - 1).to(k.dtype)
        cols = [q_row, qlo, qhi, wg, lo[g], hi[g], dg, keep, st, slot[g]]
        tab = torch.stack(
            [
                torch.where(live, c.to(torch.int32), torch.zeros_like(c.to(torch.int32)))
                for c in cols
            ],
            1,
        )
        out += [tab, n_steps.reshape(1).to(torch.int32)]
    return out[0], out[1], out[2], out[3]


def _b4_build_schedule4(cu, total, causal, p_items, p_wide, p_short, p_mid=None, window=0):
    """Returns the four step tables (wide edge, wide mask-free, narrow, short; each as (p-wide,
    1-wide)), n (1, 12), the two finalize block tables (512-key blocks, 128-key blocks; each
    (rows, _B4_WF)) with their counts appended to n... see the kernel for the order. Scratch slot
    = n_blocks * _KB with n_blocks = total // _KB + batch.
    """
    cu = cu.to(torch.int32)
    batch = cu.shape[0] - 1
    n_blocks = _b4_n_blocks(total, batch)
    scratch = n_blocks * _KB
    nb, base = _b4__block_ids(cu)
    # One spare p_wide row group past the last step: the kernel loads one step ahead.
    s_w = (-(-_b4_max_steps2(total, batch) // p_wide) + 1) * p_wide
    s_n = -(-(2 * (total // TILE) + batch) // p_items) * p_items
    tn, nn_ = _b4__seq_table(cu, total, causal, TILE, TILE, _QW2 - 1, s_n, False, base, window)
    _, _, _, ts, n_s = _b4_build_schedule_short(cu, total, causal, 1, p_short, s_max=1)
    starts, lens = cu[:-1], cu[1:] - cu[:-1]
    te, n_e, tf, n_f = _b4_wide_tables(cu, total, causal, s_w, base, window)
    te, tf, tn = (_b4__dst(t, None, scratch) for t in (te, tf, tn))
    out = []
    for cnt, pp, pm in (
        (n_e, p_wide, p_mid),
        (n_f, p_wide, p_mid),
        (nn_, p_items, None),
        (n_s[0, 5:6], p_short, None),
    ):
        c = cnt.reshape(1)
        m = (c // pp) * pp
        # (P-step tier end, p_mid-step tier end, count) or (P-step rows, first remainder step,
        # count).
        out += [m, m + ((c - m) // pm) * pm, c] if pm else [c // pp, m, c]
    tabs = (
        te.reshape(-1, p_wide * _BWD_W),
        te,
        tf.reshape(-1, p_wide * _BWD_W),
        tf,
        tn.reshape(-1, p_items * _BWD_W),
        tn,
        ts.reshape(-1, p_short * _BWD_W),
        ts,
    )
    # Finalize block tables.
    fb = []
    for small in (False,):
        cnt = torch.where(lens > TILE, nb, torch.zeros_like(nb))
        g, j, n_b = _b4__slots(cnt, n_blocks)
        a, ln = starts[g], lens[g]
        if small:
            w = torch.clamp(a, max=total - TILE)
            lo = a - w
            hi = lo + ln
            full = torch.zeros_like(w)
            edge = torch.ones_like(w)
        else:
            s0 = a + _KB * j
            w = torch.where(
                ln >= _KB, torch.minimum(s0, a + ln - _KB), torch.clamp(a, max=total - _KB)
            )
            lo = s0 - w
            hi = torch.minimum(s0 + _KB, a + ln) - w
            blk_full = (_KB * j + _KB) <= ln
            ng = (ln + _QW2 - 1) // _QW2
            last_full = torch.where(ln % _QW2 == 0, ng - 1, ng - 2)
            gmin = (2 * j + 2) if causal else torch.zeros_like(j)
            if window:
                last_full = torch.minimum(last_full, (_KB * j + window - _QW2) // _QW2)
            full = ((ln >= _QW2) & blk_full & (last_full >= gmin)).to(w.dtype)
            # Non-causal full blocks of sequences with ln % 256 == 0 have mask-free steps only.
            edge = (~((ln >= _QW2) & blk_full & (ln % _QW2 == 0) & (not causal))).to(w.dtype)
        slot = (base[g] + j) * _KB
        z = torch.zeros_like(w)
        fb.append(torch.stack([c.to(torch.int32) for c in (w, lo, hi, slot, full, edge, z, z)], 1))
        out.append(n_b.reshape(1))
    tiny, n_tiny = _b4_tiny_tiles(cu, total)
    out.append(n_tiny)
    # The 14 counts stay separate tensors; _b4_fin_tables concatenates them once, since slicing a
    # concatenated n inside the device graph is not exact.
    return tabs, [c.reshape(1).to(torch.int32) for c in out], fb[0], tiny


def _b4_cumsum1d(x):
    """Prefix sum of a long 1-D fp32 tensor in two levels (rows of 128, then the row totals).

    For the per-token flags: one ``total``-long cumsum is the most expensive op of the device table
    graph.
    """
    n = x.shape[0]
    if n <= TILE:
        return torch.cumsum(x, 0)
    m = -(-n // TILE)
    xp = F.pad(x, (0, m * TILE - n)).reshape(m, TILE)
    inner = torch.cumsum(xp, 1)
    tot = inner[:, -1]
    carry = torch.cumsum(tot, 0) - tot
    return (inner + carry[:, None]).reshape(-1)[:n]


def _b4_tiny_tiles(cu, total):
    """Final-pass tiles for the tokens of sequences of 1..128 tokens.

    Rows ``(tiles, _B4_WF + 128)`` = [window start, 7 zeros, is-tiny flag of each token of the
    128-token window], compacted to the windows that hold a flagged token, and their count. Window
    m starts at ``min(128 m, total - 128)``.
    """
    dev = cu.device
    lens = cu[1:] - cu[:-1]
    # float32 counts stay exact.
    tiny = ((lens > 0) & (lens <= TILE)).to(torch.float32)
    d = torch.zeros(total + 1, dtype=torch.float32, device=dev)
    d = d.index_add(0, cu[:-1].to(torch.int64), tiny).index_add(0, cu[1:].to(torch.int64), -tiny)
    flag = (_b4_cumsum1d(d[:total]) > 0.5).to(torch.int32)
    nt = -(-total // TILE)
    st = torch.clamp(torch.arange(nt, dtype=torch.int32, device=dev) * TILE, max=total - TILE)
    # Static slices only (no gather): full windows, then the moved-back last one.
    win = flag[: (total // TILE) * TILE].reshape(-1, TILE)
    if total % TILE:
        win = torch.cat([win, flag[total - TILE :][None, :]], 0)
    z = torch.zeros(nt, _B4_WF - 1, dtype=torch.int32, device=dev)
    rows = torch.cat([st[:, None], z, win], 1)
    tab, cnt = _b4_compact(
        rows, win.sum(1) > 0, torch.full((1,), nt, dtype=torch.int32, device=dev)
    )
    return tab, cnt.reshape(1).to(torch.int32)


def _b4_compact(tab, keep_rows, n_live):
    """Rows of tab with keep_rows (among the first n_live), in order, at the top; returns (table,
    count).
    """
    rows = tab.shape[0]
    idx = torch.arange(rows, dtype=torch.int32, device=tab.device)
    sel = (keep_rows & (idx < n_live)).to(torch.int32)
    # Slot r gathers the r-th kept row, and the count is the last prefix count.
    src, _, count = _b4__slots(sel, rows)
    out = tab[src.to(torch.int64)]
    out = torch.where((idx < count)[:, None], out, torch.zeros_like(out))
    return out, count.to(torch.int32).reshape(1)


def _b4_fin_tables(fb_big, fin_tiny, n, p_fin):
    """Final-pass tables: big blocks whose valid columns are the whole window (plain store, p_fin
    per loop iteration), the other big blocks and the small blocks (merge, one per iteration). n
    gains 3 counts.
    """
    nbig = n[12][0]
    whole = (fb_big[:, _B4_LO] == 0) & (fb_big[:, _B4_HI] == _KB)
    fw, n_w = _b4_compact(fb_big, whole, nbig)
    fp, n_p = _b4_compact(fb_big, ~whole, nbig)
    rows = fw.shape[0]
    rows_p = -(-rows // p_fin) * p_fin
    fw = torch.cat([fw, torch.zeros(rows_p - rows, _B4_WF, dtype=fw.dtype, device=fw.device)])
    m = n_w // p_fin
    n_t = n[13]
    # (n_w // p_fin, first single whole block, n_w, merge 4-tier end, merges, tiny-window 4-tier
    # end, tiny windows)
    n2 = torch.cat(n[:12] + [m, m * p_fin, n_w, (n_p // 4) * 4, n_p, (n_t // 4) * 4, n_t])
    n2 = n2.to(torch.int32).reshape(1, 19)
    return fw.reshape(rows_p // p_fin, p_fin * _B4_WF), fw, fp, fin_tiny, n2


def max_steps_backward(total: int, batch: int) -> int:
    """Return the backward rows of 256-row query windows for any packing of ``total`` tokens."""
    return _b4_max_steps2(total, batch)


def _p_wide(heads: int, lnc: int) -> int:
    return 32 if heads // lnc <= 4 else 2


def build_schedule_backward(cu, total, causal, p_items, p_wide=2):
    """Build the backward step tables from ``cu`` on its device (``cu[-1] <= total``).

    Returns:
        The wide edge, wide mask-free, narrow and short step tables, each with ``p`` steps per row
        and with one step per row, then ``n (1, 14)`` int32. ``n[0, 0:3]`` and ``n[0, 3:6]`` =
        (``p``-step tier end, 4-step tier end, steps) of the two wide tables; ``n[0, 6:9]`` and
        ``n[0, 9:12]`` = (main rows, first remainder step, steps) of the narrow and short tables.
    """
    tabs, n, _, _ = _b4_build_schedule4(cu, total, causal, p_items, p_wide, _P_SHORT, _BWD_P_MID)
    return (*tabs, torch.cat(n).reshape(1, 14))


def _forward_layouts(query, key, value):
    """Return q, k and v as the kernel reads them: contiguous ``(T, H, d)``."""
    return query.contiguous(), key.contiguous(), value.contiguous()


def _forward_tables(cu, total, causal, n_lanes, window=0):
    return build_forward_tables(cu.to(torch.int32), total, causal, n_lanes, window=window)


@functools.cache
def _forward_tables_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(_forward_tables, "varlen_attn::forward_tables", static_argnums=(1, 2, 3))


def traced_forward_tables(cu, total, heads, causal, window=0):
    """The traced forward's step tables for ``cu``: ``forward(..., tables=...)`` takes them.

    They depend only on ``cu`` and the shape, so the calls of a graph that share a mask share them.
    """
    n_lanes = lanes(heads, int(get_logical_neuron_cores()))
    return _forward_tables(_pad_cu(cu, total, True), total, bool(causal), n_lanes, window)


def forward(
    query, key, value, cu, causal, scale, traced=False, window=0, tables=None, prescale=None
):
    """Run the forward of a call that ``plan`` takes.

    ``traced`` gives the form for a decomposition: one traced graph holds the table build and
    the NKI kernel. Eager runs the table build as one NEFF and the kernel as its own NEFF; the
    kernel reads q, k and v as they are.

    ``prescale``: the kernel's ``prescale``, by default ``fast_paths()``.

    Returns:
        The output ``(T, Hq, d)`` and the fp32 logsumexp ``(Hq, T)``.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_ops as ops

    if prescale is None:
        prescale = fast_paths()

    total, heads, d = query.shape
    lnc = int(get_logical_neuron_cores())
    n_lanes = lanes(heads, lnc)
    hcc, hb = _head_chunks(heads, key.shape[1], lnc)
    if scale is None:
        scale = d**-0.5
    causal = bool(causal)
    meta = (float(scale), causal, n_lanes, hcc, hb, _SEC, _GQL, _SEP)
    assert not window or (traced and causal), "a window runs only in the traced causal form"
    if traced:
        if tables is None:
            tables = traced_forward_tables(cu, total, heads, causal, window)
        inputs = (*_forward_layouts(query, key, value), *tables)
        out, lse = ops.varlen_attn_flat_fwd_nki(
            *inputs, *meta, head_major=True, window=window, prescale=prescale
        )
        return out.permute(1, 0, 2), lse
    else:

        def build(padded):
            return _run(_forward_tables_kernel(), padded, total, causal, n_lanes)

        tables = _tables(("fwd", causal, n_lanes), cu, total, build)
        layouts = _forward_layouts(query, key, value)
        out, lse = ops.varlen_attn_flat_fwd_op(*layouts, *tables, *meta, prescale=prescale)
    return out[:total].view(total, heads, d), lse[:total].t()


def _backward_layouts(grad_out, query, key, value, out, lse):
    """Return the backward kernel inputs: natural ``(T, H * d)`` rows and fp32 lse ``(Hq, T)``.

    Pad rows hold no sequence.
    """
    total = query.shape[0]
    rows = max(total, _KB)

    def pad(x):
        x = x if rows == total else F.pad(x, (0, 0, 0, 0, 0, rows - total))
        return x.reshape(rows, -1).contiguous()

    lse = lse.float() if rows == total else F.pad(lse.float(), (0, rows - total))
    return (*(pad(x) for x in (query, grad_out, key, value, out)), lse.contiguous())


def _backward_tables(cu, total, causal, heads, heads_kv, lnc, p_items, window=0):
    """Return the one-step backward step, per-row and finalize tables and the dQ tile starts.

    ``_backward_table_views`` adds the multi-step views the kernel also takes.
    """
    rows = max(total, _KB)
    cu = cu.to(torch.int32)
    p_wide = _p_wide(heads, lnc)
    tabs, n, fb_big, tiny = _b4_build_schedule4(
        cu, rows, causal, p_items, p_wide, _P_SHORT, _BWD_P_MID, window
    )
    _, tw1, _, tf1, _, tn1, _, ts1 = tabs
    _, fin_w1, fin_part, fin_tiny, n = _b4_fin_tables(fb_big, tiny, n, _p_fin(heads, heads_kv, lnc))
    width = min(TILE, rows)
    n_tiles = -(-rows // TILE)
    p_dq = 8 if heads // lnc <= 4 else 4
    n_groups = -(-n_tiles // p_dq)
    tiles = torch.clamp(torch.arange(n_groups * p_dq, device=cu.device), max=n_tiles - 1)
    tile_start = torch.clamp(tiles * TILE, max=rows - width).to(torch.int32).reshape(n_groups, p_dq)
    rows_1 = _b4_build_rows_rmw(tn1, rows, p_items)[1]
    rows_s1 = _b4_build_rows_rmw(ts1, rows, _P_SHORT)[1]
    return tw1, tf1, tn1, rows_1, ts1, rows_s1, n, fin_w1, fin_part, fin_tiny, tile_start


def _p_fin(heads, heads_kv, lnc):
    per_core_kv = _kv_per_core_backward(heads_kv, lnc)
    return 8 if (heads // lnc <= 4 and per_core_kv <= 2) else (4 if per_core_kv <= 2 else 1)


def _backward_table_views(tables, heads, heads_kv, lnc, p_items):
    """Return the kernel's table arguments: each one-step table and its multi-step view."""
    tw1, tf1, tn1, rows_1, ts1, rows_s1, n, fin_w1, fin_part, fin_tiny, tile_start = tables
    p_wide = _p_wide(heads, lnc)

    def grouped(t, p):
        return t.reshape(t.shape[0] // p, p * t.shape[1])

    return (
        grouped(tw1, p_wide),
        tw1,
        grouped(tf1, p_wide),
        tf1,
        grouped(tn1, p_items),
        tn1,
        grouped(rows_1, p_items),
        rows_1,
        grouped(ts1, _P_SHORT),
        ts1,
        grouped(rows_s1, _P_SHORT),
        rows_s1,
        n,
        grouped(fin_w1, _p_fin(heads, heads_kv, lnc)),
        fin_w1,
        fin_part,
        fin_tiny,
        tile_start,
    )


def _backward_kv_grads(dk, dv, total, dtype, split):
    """Return dk and dv ``(T, Hkv, d)`` from the kernel's ``(Hkv, d, Tk)`` outputs.

    Without split key heads the kernel gives each core's fp32 dK and dV, and they are added here.
    """
    if not split:
        dk = dk.sum(0, keepdim=True).to(dtype)
        dv = dv.sum(0, keepdim=True).to(dtype)
    return tuple(x[:, :, :total].permute(2, 0, 1) for x in (dk, dv))


def _backward_grads(dq, dk, dv, total, dtype, split):
    """Return dq, dk and dv ``(T, H, d)`` from the kernel's ``(H, d, Tk)`` outputs."""
    if not fast_paths():
        return _backward_grads_release(dq, dk, dv, total, dtype, split)
    return (dq[:, :, :total].permute(2, 0, 1), *_backward_kv_grads(dk, dv, total, dtype, split))


def _backward_grads_release(dq, dk, dv, total, dtype, split):
    """``_backward_grads`` as in release 2.34, for ``TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0``."""
    if not split:
        dk = dk.sum(0, keepdim=True).to(dtype)
        dv = dv.sum(0, keepdim=True).to(dtype)
    return tuple(x[:, :, :total].permute(2, 0, 1) for x in (dq, dk, dv))


def _eager_backward_layouts(grad_out, query, key, value, out, lse):
    """The backward kernel inputs, without the layout NEFF when q, dO, k, v and out need no pad
    or copy, else None. Only the small lse may still be copied."""
    total = query.shape[0]
    xs = (query, grad_out, key, value, out)
    if total < _KB or not all(x.is_contiguous() for x in xs):
        return None
    return (*(x.view(total, -1) for x in xs), lse.float().contiguous())


@functools.cache
def _backward_layouts_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(_backward_layouts, "varlen_attn::backward_layouts")


@functools.cache
def _backward_tables_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(
        _backward_tables,
        "varlen_attn::backward_tables",
        static_argnums=(1, 2, 3, 4, 5, 6),
    )


@functools.cache
def _backward_kv_grads_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(
        _backward_kv_grads, "varlen_attn::backward_kv_grads", static_argnums=(2, 3, 4)
    )


@functools.cache
def _backward_grads_release_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(
        _backward_grads_release, "varlen_attn::backward_grads", static_argnums=(3, 4, 5)
    )


def traced_backward_tables(cu, total, heads, heads_kv, d, causal, window=0):
    """The traced backward's step tables for ``cu``: ``backward(..., tables=...)`` takes them."""
    lnc = int(get_logical_neuron_cores())
    shapes = (heads, heads_kv, lnc, steps_per_iter_backward(heads, heads_kv, d, lnc))
    tables = _backward_tables(_pad_cu(cu, total, True), total, bool(causal), *shapes, window)
    return _backward_table_views(tables, *shapes)


def backward(
    grad_out,
    query,
    key,
    value,
    out,
    lse,
    cum_seq_q,
    cum_seq_k,
    causal,
    scale,
    traced=False,
    window=0,
    grad_lse=None,
    tables=None,
):
    """Run the backward of a call that ``plan_backward`` takes.

    ``grad_lse`` is the gradient with respect to the natural-log ``lse`` ``(Hq, T)``, or None.

    Returns:
        ``dq (T, Hq, d)``, ``dk`` and ``dv (T, Hkv, d)`` in the dtype of ``query``.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_ops as ops

    total, heads, d = query.shape
    heads_kv = key.shape[1]
    lnc = int(get_logical_neuron_cores())
    split = bool(kv_split(heads, heads_kv, lnc))
    if scale is None:
        scale = d**-0.5
    p = steps_per_iter_backward(heads, heads_kv, d, lnc)
    causal = bool(causal)
    shapes = (heads, heads_kv, lnc, p)
    statics = (float(scale), p, _p_wide(heads, lnc), _P_SHORT, split)
    statics = (*statics, seq_bucket(cum_seq_q.shape[0] - 1))
    assert not window or (traced and causal), "a window runs only in the traced causal form"
    assert grad_lse is None or traced, "an lse gradient runs only in the traced form"
    if grad_lse is not None:
        lse = torch.cat([lse.float(), grad_lse.float()], 0)
    layout_args = (grad_out, query, key, value, out, lse)
    if traced:
        if tables is None:
            tables = traced_backward_tables(cum_seq_q, total, heads, heads_kv, d, causal, window)
        grads = ops.varlen_attn_flat_bwd_nki(
            *_backward_layouts(*layout_args),
            *tables,
            *statics,
            window=window,
            lse_grad=grad_lse is not None,
        )
        return _backward_grads(*grads, total, query.dtype, split)

    def build(padded):
        return _run(_backward_tables_kernel(), padded, total, causal, *shapes)

    tables = _backward_table_views(
        _tables(("bwd", causal, *shapes), cum_seq_q, total, build), *shapes
    )
    if not fast_paths():
        layouts = _run(_backward_layouts_kernel(), *layout_args)
        grads = ops.varlen_attn_flat_bwd_op(*layouts, *tables, *statics)
        return _run(_backward_grads_release_kernel(), *grads, total, query.dtype, split)
    layouts = _eager_backward_layouts(*layout_args)
    if layouts is None:
        layouts = _run(_backward_layouts_kernel(), *layout_args)
    # The eager kernel writes dq in the rows of the query, so only dk and dv need a layout NEFF.
    dq, dk, dv = ops.varlen_attn_flat_bwd_op(*layouts, *tables, *statics, dq_rows=True)
    dk, dv = _run(_backward_kv_grads_kernel(), dk, dv, total, query.dtype, split)
    return dq[:total].view(total, heads, d), dk, dv


def _prewarm(kind, query, key, cu, causal, run):
    """Run the other path once per shape class at its first eager call.

    The ranks of a step pick their path per call from their own max_q, so a rank that meets the
    other path for the first time would load its graphs inside a synced step.
    """
    shape = (kind, tuple(query.shape), tuple(key.shape), query.dtype, bool(causal))
    warm = (*shape, seq_bucket(cu.shape[0] - 1))
    if warm in _WARMED:
        return
    _WARMED.add(warm)
    run()


def _finish_forward(query, out, lse):
    """Apply the op's output layouts, so the warm call also builds their copy graphs."""
    from torch_neuronx.python_ops.cast_policy import ensure_contiguous_on_device
    from torch_neuronx.python_ops.tensor_layout_utils import match_layout

    return match_layout(out, query), ensure_contiguous_on_device(lse)


def _finish_backward(grads, query, key, value):
    from torch_neuronx.python_ops.tensor_layout_utils import match_layout

    return tuple(match_layout(g, ref) for g, ref in zip(grads, (query, key, value), strict=True))


def _fallback_reachable(query, rule_k):
    """Return True if a later eager call of this shape class, now on the kernel, can fall back."""
    total, heads, d = query.shape
    k = rule_k(heads // int(get_logical_neuron_cores()), d)
    if k is None or k <= 1:
        return False
    return total <= k * (_PREWARM_MAX_Q if fast_paths() else _PREWARM_MAX_Q_RELEASE)


def attention(query, key, value, cum_seq_q, cum_seq_k, max_q, causal, scale, packed, traced=False):
    """Return the output and logsumexp of a packed call on the kernel or on ``packed``.

    ``packed`` gets the caller's ``cu_seqlens``. In eager, the first call of a shape class can also
    run the other path once.
    """
    args = (query, key, value, cum_seq_q, cum_seq_k, max_q, causal)
    total = query.shape[0]
    if plan(*args, traced=traced):
        rule_k = functools.partial(forward_k, bool(causal), total)
        if not traced and _fallback_reachable(query, rule_k):

            def warm():
                _finish_forward(
                    query, *packed(query, key, value, cum_seq_q, cum_seq_k, causal, scale)
                )

            _prewarm("fwd", query, key, cum_seq_q, causal, warm)
        return forward(query, key, value, cum_seq_q, causal, scale, traced=traced)
    if traced or not _supported_eager("fwd", query, key, cum_seq_q, cum_seq_k, causal):
        return packed(query, key, value, cum_seq_q, cum_seq_k, causal, scale)

    def warm_flat():
        _finish_forward(query, *forward(query, key, value, cum_seq_q, causal, scale))

    _prewarm("fwd", query, key, cum_seq_q, causal, warm_flat)
    return packed(query, key, value, cum_seq_q, cum_seq_k, causal, scale)


def attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    lse,
    cum_seq_q,
    cum_seq_k,
    max_q,
    causal,
    scale,
    packed,
    traced=False,
):
    """Return the gradients of ``attention`` on the kernel or on ``packed``, as ``attention``."""
    args = (grad_out, query, key, value, out, lse, cum_seq_q, cum_seq_k)
    total = query.shape[0]

    def run_packed():
        return packed(*args, causal, scale)

    if plan_backward(*args, max_q, causal, traced=traced):
        mha = key.shape[1] == query.shape[1]
        rule_k = functools.partial(backward_k, bool(causal), total, mha=mha)
        if not traced and _fallback_reachable(query, rule_k):

            def warm():
                _finish_backward(run_packed(), query, key, value)

            _prewarm("bwd", query, key, cum_seq_q, causal, warm)
        return backward(*args, causal, scale, traced=traced)
    if traced or not _supported_eager("bwd", query, key, cum_seq_q, cum_seq_k, causal):
        return run_packed()

    def warm_flat():
        _finish_backward(backward(*args, causal, scale), query, key, value)

    _prewarm("bwd", query, key, cum_seq_q, causal, warm_flat)
    return run_packed()

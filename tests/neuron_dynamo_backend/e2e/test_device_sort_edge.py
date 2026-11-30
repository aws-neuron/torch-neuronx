"""Sorting-network edge cases for the device sort, argsort and topk (python_ops/device_sort.py).

Each test compiles one function with ``torch.compile(backend="neuron", fullgraph=True)`` and
runs it on many input patterns of the same shape and dtype (one compile, many inputs). Indices
must equal CPU ``torch.sort(stable=True)`` (also for ``stable=False``) and values must match
bitwise. The ``calls`` spy proves the device kernel ran.
"""

import math

import pytest
import torch

from torch_neuronx.python_ops import device_sort

from . import test_device_sort_e2e as base
from .test_device_sort_e2e import (
    DEV,
    _assert_breaks,
    _bits,
    _compile,
    _gen,
    _keys,
    _mixed_f32,
    _ref,
)

calls = base.calls
_reset_dynamo = base._reset_dynamo

DT = {
    "f32": torch.float32,
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "i32": torch.int32,
    "i16": torch.int16,
    "i8": torch.int8,
    "u8": torch.uint8,
    "bool": torch.bool,
}
FLOATS = ("f32", "bf16", "f16")


def _two_cores_expected(n):
    return device_sort._lnc() == 2 and device_sort.padded_numel(n) >= 2 * device_sort.MIN_NUMEL


def _fit(v, kind):
    """Monotone map of int64 values into the dtype (ties may appear, order never flips)."""
    dt = DT[kind]
    if kind == "bool":
        lo, hi = 0, 1
    elif kind in FLOATS:
        lo, hi = -(1 << 23), (1 << 23) - 1
    else:
        info = torch.iinfo(dt)
        lo, hi = info.min, info.max
    vmin, vmax = int(v.min()), int(v.max())
    span, room = vmax - vmin, hi - lo
    if span > room:
        v = (v - vmin) * (room + 1) // (span + 1) + lo
    else:
        v = v - vmin + lo + (room - span) // 2
    if kind == "bool":
        return v.bool()
    return v.to(dt)


def _structured(n):
    i = torch.arange(n, dtype=torch.int64)
    h = n // 2
    zeros, ones = torch.zeros(n, dtype=torch.int64), torch.ones(n, dtype=torch.int64)
    out = {
        "sorted": i,
        "reverse": i.flip(0),
        "sorted_runs37": i // 37,
        "reverse_runs37": (i // 37).flip(0),
        "organ_pipe": torch.cat([torch.arange(h), torch.arange(n - h).flip(0)]),
        "valley": torch.cat([torch.arange(h).flip(0), torch.arange(n - h)]),
        "sawtooth17": i % 17,
        "sawtooth1000": i % 1000,
        "alt01": i % 2,
        "hi_at_start": zeros.clone(),
        "hi_at_end": zeros.clone(),
        "lo_at_start": ones.clone(),
        "lo_at_end": ones.clone(),
        "ones_then_zeros": (i < h).long(),
    }
    out["hi_at_start"][0] = 1
    out["hi_at_end"][-1] = 1
    out["lo_at_start"][0] = 0
    out["lo_at_end"][-1] = 0
    return out


def _all_equal(kind, n):
    dt = DT[kind]
    if kind in FLOATS:
        vals = {
            "zeros": 0.0,
            "ones": 1.0,
            "negzero": -0.0,
            "nan": math.nan,
            "inf": math.inf,
            "neginf": -math.inf,
        }
    elif kind == "bool":
        vals = {"false": False, "true": True}
    else:
        info = torch.iinfo(dt)
        vals = {"zeros": 0, "ones": 1, "min": info.min, "max": info.max}
        if info.min < 0:
            vals["minus1"] = -1
    return {f"all_{k}": torch.full((n,), v, dtype=dt) for k, v in vals.items()}


def _float_specials(kind, n, seed=0):
    """+-0 mixes (CPU: equal, so index order) and NaN / inf mixes."""
    dt = DT[kind]
    g = _gen(100 + seed)
    i = torch.arange(n)
    pz, nz = torch.zeros(n, dtype=dt), torch.full((n,), -0.0, dtype=dt)
    rnd = torch.rand(n, generator=g) < 0.5
    cyc = torch.tensor([math.inf, math.nan, -math.inf, 0.0, -0.0], dtype=dt)
    return {
        "pm0_random": torch.where(rnd, nz, pz),
        "pm0_alt": torch.where(i % 2 == 0, nz, pz),
        "neg0_then_pos0": torch.where(i < n // 2, nz, pz),
        "pos0_then_neg0": torch.where(i < n // 2, pz, nz),
        "nan_alt_one": torch.where(
            i % 2 == 0, torch.full((n,), math.nan, dtype=dt), torch.ones(n, dtype=dt)
        ),
        "nan_at_start": torch.cat(
            [torch.full((1,), math.nan, dtype=dt), torch.ones(n - 1, dtype=dt)]
        ),
        "nan_at_end": torch.cat(
            [torch.ones(n - 1, dtype=dt), torch.full((1,), math.nan, dtype=dt)]
        ),
        "inf_nan_cycle": cyc[i % 5],
        "inf_neginf_alt": torch.where(
            i % 2 == 0, torch.full((n,), math.inf, dtype=dt), torch.full((n,), -math.inf, dtype=dt)
        ),
    }


def _patterns(kind, n, seeds=()):
    pats = {}
    for name, x in _all_equal(kind, n).items():
        pats[("all_equal", name)] = x
    if kind in FLOATS:
        for name, x in _float_specials(kind, n).items():
            grp = "pm0_mix" if name.startswith(("pm0", "neg0", "pos0")) else "nan_inf_mix"
            pats[(grp, name)] = x
    for name, v in _structured(n).items():
        pats[("structured", name)] = _fit(v, kind)
    for s in seeds:
        pats[("random_ties", f"seed{s}")] = (
            _keys(kind, n, seed=s) if kind != "f32" else _mixed_f32(n, seed=s)
        )
    return pats


OPS = {
    "argsort_stable": lambda d: (lambda t: (None, torch.argsort(t, stable=True, descending=d))),
    "argsort_unstable": lambda d: (lambda t: (None, torch.argsort(t, descending=d))),
    "sort_stable": lambda d: (lambda t: torch.sort(t, stable=True, descending=d)),
    "sort_unstable": lambda d: (lambda t: torch.sort(t, descending=d)),
}


def _run_patterns(calls, kind, n, descending, op, pats):
    fn = _compile(OPS[op](descending))
    bad = []
    for (_, name), x in pats.items():
        vals, idx = fn(x.to(DEV))
        rv, ri = _ref(x, descending)
        idx = idx.cpu()
        nd = int((idx != ri).sum())
        okv = True if vals is None else bool(torch.equal(_bits(vals.cpu()), _bits(rv)))
        ok = nd == 0 and okv
        first = int((idx != ri).nonzero()[0]) if nd else -1
        if not ok:
            bad.append(f"{name}: {nd} idx differ (first at {first}), values_ok={okv}")
    assert "_sort_pairs" in calls and calls.count("argsort_1d") == 1, calls
    assert calls.two_cores and all(
        c == _two_cores_expected(n) for c in calls.two_cores
    ), calls.two_cores
    assert not bad, f"{kind} n={n} desc={descending} {op}: " + "; ".join(bad)


# n 16384 runs the one-core kernel unpadded; n 20000 runs LNC2 with padding.
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("n", [16384, 20000])
@pytest.mark.parametrize("kind", ["f32", "bf16", "i32", "i16", "i8", "bool"])
def test_patterns(calls, kind, n, descending, op):
    _run_patterns(calls, kind, n, descending, op, _patterns(kind, n))


SIZES_F32 = [16384, 16385, 32768, 98304, 100003, 1 << 17, 1 << 18, 1 << 19]
SIZES_OTHER = [
    ("bf16", 16385),
    ("bf16", 1 << 19),
    ("i16", (1 << 17) + 1),
    ("i16", 1 << 18),
    ("i32", 98304),
    ("i32", 1 << 17),
    ("i8", 1 << 19),
    ("bool", 1 << 19),
]


# Every gate edge size, also with the random tie-heavy keys at seeds 0-4.
@pytest.mark.parametrize("op", ["argsort_stable", "sort_unstable"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("kind, n", [("f32", n) for n in SIZES_F32] + SIZES_OTHER)
def test_gate_sizes(calls, kind, n, descending, op):
    _run_patterns(calls, kind, n, descending, op, _patterns(kind, n, seeds=range(5)))


@pytest.mark.parametrize(
    "kind, n", [("f32", (1 << 19) + 1), ("bf16", (1 << 19) + 1), ("i32", (1 << 19) + 1)]
)
def test_outside_gate_breaks(calls, kind, n):
    x = _fit(torch.arange(n).flip(0), kind)
    _assert_breaks(lambda t: torch.argsort(t, stable=True), x, _ref(x, False)[1])
    assert calls == []


def _logit_patterns(t, e, k, seeds):
    pats = {}
    for s in seeds:
        pats[f"random_seed{s}"] = torch.randn(t, e, generator=_gen(11 + s)) + torch.linspace(
            0, 2, e
        )
    perm = torch.randperm(e, generator=_gen(99))[:k]
    same = torch.zeros(t, e)
    same[:, perm] = torch.arange(k, 0, -1, dtype=torch.float32) * 10
    pats["same_expert_set"] = same
    first = torch.zeros(t, e)
    first[:, :k] = torch.arange(k, 0, -1, dtype=torch.float32) * 10  # ids per row already ascending
    pats["first_K_experts"] = first
    last = torch.zeros(t, e)
    last[:, e - k :] = torch.arange(1, k + 1, dtype=torch.float32) * 10  # ids per row descending
    pats["last_K_experts"] = last
    pats["all_zero_logits"] = torch.zeros(t, e)
    rot = torch.zeros(t, e)
    cols = (torch.arange(t)[:, None] + torch.arange(k)[None, :]) % e
    rot.scatter_(1, cols, (k - torch.arange(k, dtype=torch.float32)).repeat(t, 1))
    pats["rotating_expert_sets"] = rot
    return pats


MOE = [
    (m, e, k, t)
    for m, e, k in [("qwen3", 128, 8), ("dsv3", 64, 6), ("gptoss", 32, 4)]
    for t in (16384, 32768, 65536)
] + [("e129", 129, 8, 16384)]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("model, e, k, t", MOE)
def test_moe_routing(calls, model, e, k, t, descending):
    """The argsort of int64 topk indices sorts their low words on the int32 device sort."""
    n = t * k
    if n > device_sort.max_numel():
        pytest.skip(f"n={n} is past max_numel()={device_sort.max_numel()}")

    def fn(lg):
        ids = torch.topk(lg, k, dim=-1)[1]
        return ids, torch.argsort(ids.view(-1), stable=True, descending=descending)

    cfn = _compile(fn)
    bad = []
    for name, lg in _logit_patterns(t, e, k, range(5)).items():
        ids, out = cfn(lg.to(DEV))
        ids = ids.cpu().view(-1)
        ri = _ref(ids, descending)[1]
        out = out.cpu()
        nd = int((out != ri).sum())
        first = int((out != ri).nonzero()[0]) if nd else -1
        if nd:
            bad.append(f"{name}: {nd} idx differ (first at {first})")
    one_pass = device_sort.padded_numel(n) <= device_sort.MAX_INT_SPLIT_PAD
    assert calls.count("_sort_pairs") == (1 if one_pass else 2), calls
    assert ("argsort_1d" in calls) == one_pass, calls
    assert not bad, f"{model} t={t} desc={descending}: " + "; ".join(bad)


def _id_patterns(n, e):
    i = torch.arange(n, dtype=torch.int64)
    g = _gen(77)
    pats = {
        "sorted": i * e // n,
        "reverse": (i * e // n).flip(0),
        "all_zero": torch.zeros(n, dtype=torch.int64),
        "all_max": torch.full((n,), e - 1, dtype=torch.int64),
        "alt_0_max": torch.where(i % 2 == 0, 0, e - 1),
        "sawtooth": i % e,
        "max_at_start": torch.cat([torch.full((1,), e - 1), torch.zeros(n - 1, dtype=torch.int64)]),
        "zero_at_end": torch.cat([torch.full((n - 1,), e - 1), torch.zeros(1, dtype=torch.int64)]),
        "random": torch.randint(0, e, (n,), generator=g),
    }
    return pats


INT64_IDS = [
    (131072, 128),
    (131072, 129),
    (1 << 18, 128),
    (98304, 64),
    (65536, 32),
    (1 << 19, 128),
    (100003, 64),
    (100003, 1 << 20),
    (100003, 1 << 31),
]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("n, e", INT64_IDS)
def test_int64_id_patterns(calls, n, e, descending):
    """argsort of int64 ids in [0, e) (sorted, reverse, constant, ...) in one graph."""
    if n > device_sort.max_numel():
        pytest.skip(f"n={n} is past max_numel()={device_sort.max_numel()}")
    fn = _compile(lambda x: torch.argsort(x, stable=True, descending=descending))
    bad = []
    for name, ids in _id_patterns(n, e).items():
        out = fn(ids.to(DEV)).cpu()
        ri = _ref(ids, descending)[1]
        nd = int((out != ri).sum())
        first = int((out != ri).nonzero()[0]) if nd else -1
        if nd:
            bad.append(f"{name}: {nd} idx differ (first at {first})")
    one_pass = device_sort.padded_numel(n) <= device_sort.MAX_INT_SPLIT_PAD
    assert calls.count("_sort_pairs") == (1 if one_pass else 2), calls
    assert not bad, f"n={n} e={e} desc={descending}: " + "; ".join(bad)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("kind", ["i32", "i64"])
@pytest.mark.parametrize("n", [(1 << 17) + 1, 1 << 18, 1 << 19])
def test_one_long_integer_row(calls, kind, n, descending):
    """One integer row past 2**17 sorts in two radix passes, up to max_numel()."""
    if n > device_sort.max_numel():
        pytest.skip(f"n={n} is past max_numel()={device_sort.max_numel()}")
    x = _keys("i32", n, seed=n % 7)
    if kind == "i64":
        x = x.to(torch.int64)
    fn = _compile(lambda t: torch.sort(t, stable=True, descending=descending))
    vals, idx = fn(x.to(DEV))
    rv, ri = _ref(x, descending)
    assert torch.equal(idx.cpu(), ri)
    assert torch.equal(vals.cpu(), rv)
    assert calls.count("_sort_pairs") == 2 and "argsort_1d" not in calls, calls

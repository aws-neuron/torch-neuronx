"""E2E tests for the device sort under ``torch.compile(backend="neuron")``.

Each test compiles with ``fullgraph=True`` and compares bitwise with CPU ``torch.sort``.
A spy on the device-sort functions proves which path ran.
"""

import math

import pytest
import torch
from torch._dynamo.utils import counters

from torch_neuronx.python_ops import device_sort

DEV = "neuron"
LIMIT = device_sort.MIN_NUMEL


class _Calls(list):
    """Names of the device-sort functions that ran; ``two_cores`` holds each core-split result."""


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    counters.clear()
    yield
    torch._dynamo.reset()


@pytest.fixture
def calls(monkeypatch):
    out = _Calls()
    out.two_cores = []
    for name in ("argsort_1d", "_sort_pairs"):
        orig = getattr(device_sort, name)

        def wrapped(*args, _orig=orig, _name=name, **kwargs):
            out.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(device_sort, name, wrapped)
    orig_two = device_sort._two_cores

    def two_cores(n_pad):
        out.two_cores.append(orig_two(n_pad))
        return out.two_cores[-1]

    monkeypatch.setattr(device_sort, "_two_cores", two_cores)
    return out


def _compile(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _mixed_f32(n, seed=0):
    """Rounded normals (many ties) with 1/64 of the slots set to special values."""
    g = _gen(seed)
    x = (torch.randn(n, generator=g) * 4).round(decimals=1)
    sp = torch.tensor(
        [0.0, -0.0, math.inf, -math.inf, math.nan, 1e-45, -1e-45, 1e-39, 3.4e38, -3.4e38]
    )
    pos = torch.randint(0, n, (n // 64,), generator=g)
    x[pos] = sp[torch.randint(0, sp.numel(), (pos.numel(),), generator=g)]
    return x


def _keys(kind, n, seed=0):
    g = _gen(seed)
    if kind == "f32":
        return _mixed_f32(n, seed)
    if kind == "bf16":
        return torch.randn(n, generator=g).to(torch.bfloat16)
    if kind == "f16":
        return (torch.randn(n, generator=g) * 100).to(torch.float16)
    if kind == "i32":
        info = torch.iinfo(torch.int32)
        pool = torch.randint(info.min, info.max, (n // 3,), generator=g, dtype=torch.int64)
        pool[:4] = torch.tensor([info.min, info.max, 0, -1])
        return pool[torch.randint(0, pool.numel(), (n,), generator=g)].to(torch.int32)
    if kind == "i16":
        return torch.randint(-(2**15), 2**15, (n,), generator=g, dtype=torch.int16)
    if kind == "i8":
        return torch.randint(-128, 128, (n,), generator=g, dtype=torch.int8)
    if kind == "u8":
        return torch.randint(0, 256, (n,), generator=g, dtype=torch.uint8)
    if kind == "bool":
        return torch.rand(n, generator=g) > 0.5
    raise KeyError(kind)


def _bits(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _ref(x, descending):
    return torch.sort(x, stable=True, descending=descending)


def _assert_breaks(fn, x, ref):
    with pytest.raises(torch._dynamo.exc.Unsupported, match="Neuron"):
        _compile(fn)(x.to(DEV))
    torch._dynamo.reset()
    counters.clear()
    out = torch.compile(fn, backend="neuron", fullgraph=False, dynamic=False)(x.to(DEV))
    assert sum(counters["graph_break"].values()) >= 1
    assert torch.equal(out.cpu(), ref)


class TestDeviceSortValues:
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("kind", ["f32", "bf16", "f16", "i32", "i16", "i8", "u8", "bool"])
    def test_argsort_dtypes(self, calls, kind, descending):
        x = _keys(kind, 131072)
        fn = _compile(lambda t: torch.argsort(t, stable=True, descending=descending))
        assert torch.equal(fn(x.to(DEV)).cpu(), _ref(x, descending)[1])
        assert calls.count("argsort_1d") == 1 and "_sort_pairs" in calls

    @pytest.mark.parametrize("descending", [False, True])
    def test_sort_values_and_indices(self, calls, descending):
        x = _mixed_f32(98304, seed=1)
        fn = _compile(lambda t: torch.sort(t, descending=descending, stable=True))
        vals, idx = fn(x.to(DEV))
        rv, ri = _ref(x, descending)
        assert torch.equal(idx.cpu(), ri)
        assert torch.equal(_bits(vals.cpu()), _bits(rv))
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("op", ["sort", "topk"])
    def test_backward(self, calls, op):
        x = torch.randn(65536, generator=_gen(19))
        w = torch.randn(65536 if op == "sort" else 4096, generator=_gen(20))

        def fn(t, w):
            vals = torch.sort(t, stable=True)[0] if op == "sort" else torch.topk(t, 4096)[0]
            return (vals * w).sum()

        def ref(t, w):
            # CPU topk breaks ties in another order; the device order is the stable one.
            return (torch.sort(t, descending=op == "topk", stable=True)[0][: w.numel()] * w).sum()

        xd = x.to(DEV).requires_grad_()
        _compile(fn)(xd, w.to(DEV)).backward()
        xc = x.clone().requires_grad_()
        ref(xc, w).backward()
        assert torch.equal(xd.grad.cpu(), xc.grad)
        assert "_sort_pairs" in calls

    def test_unstable_sort_gives_the_stable_order(self, calls):
        x = _keys("i32", 65536, seed=2)
        out = _compile(lambda t: torch.sort(t)[1])(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert "_sort_pairs" in calls

    def test_method_forms(self, calls):
        x = _keys("bf16", 40000, seed=3)
        fn = _compile(lambda t: (t.argsort(descending=True, stable=True), t.sort()[0]))
        idx, vals = fn(x.to(DEV))
        assert torch.equal(idx.cpu(), _ref(x, True)[1])
        assert torch.equal(_bits(vals.cpu()), _bits(_ref(x, False)[0]))
        assert calls.count("_sort_pairs") == 2

    def test_non_contiguous_row(self, calls):
        x = torch.randn(2, 40000, generator=_gen(17))
        out = _compile(lambda t: torch.argsort(t[1, ::2], stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x[1, ::2], False)[1])
        assert "_sort_pairs" in calls


class TestDeviceSortGates:
    @pytest.mark.parametrize("n, two_cores", [(LIMIT, False), (LIMIT + 1, True), (1 << 18, True)])
    def test_numel_gate_and_core_split(self, calls, n, two_cores):
        """n = 16384 is the first device size. Past it, the row pads to 32768 and splits over the
        two LNC2 cores."""
        if device_sort._lnc() != 2:
            two_cores = False
        x = torch.randn(n, generator=_gen(4))
        out = _compile(lambda t: torch.argsort(t, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert calls.count("_sort_pairs") == 1
        assert calls.two_cores == [two_cores]

    @pytest.mark.parametrize(
        "n, device",
        [
            (device_sort.MIN_SORT_NUMEL - 1, False),
            (device_sort.MIN_SORT_NUMEL, True),
            (LIMIT - 1, True),
        ],
    )
    def test_short_sort_gate(self, calls, n, device):
        """A sort of 1024 or more elements uses the device sort, a shorter one the compiler TopK."""
        x = torch.randn(n, generator=_gen(5))
        vals, idx = _compile(lambda t: torch.sort(t, stable=True))(x.to(DEV))
        rv, ri = _ref(x, False)
        assert torch.equal(vals.cpu(), rv)
        assert torch.equal(x[idx.cpu()], rv)
        if device:
            assert torch.equal(idx.cpu(), ri)
            assert calls.two_cores == [False]
        assert ("_sort_pairs" in calls) == device

    def test_max_numel_is_served(self, calls):
        x = torch.randn(device_sort.max_numel(), generator=_gen(6))
        out = _compile(lambda t: torch.argsort(t, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert "_sort_pairs" in calls

    def test_above_max_numel_breaks(self, calls):
        x = torch.randn(device_sort.max_numel() + 1, generator=_gen(7))
        _assert_breaks(lambda t: torch.argsort(t, stable=True), x, _ref(x, False)[1])
        assert calls == []

    def test_int32_split_gate(self, calls):
        """32-bit keys sort in one pass up to n_pad = 2**17, and in two radix passes past it.

        16-bit keys sort in one pass at any length.
        """
        x = _keys("i32", 1 << 17, seed=8)
        out = _compile(lambda t: torch.argsort(t, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert calls.count("_sort_pairs") == 1 and "argsort_1d" in calls
        calls.clear()
        torch._dynamo.reset()
        x = _keys("i32", (1 << 17) + 1, seed=8)
        out = _compile(lambda t: torch.argsort(t, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert calls.count("_sort_pairs") == 2 and "argsort_1d" not in calls
        calls.clear()
        torch._dynamo.reset()
        x = _keys("i32", device_sort.max_numel() + 1, seed=8)
        _assert_breaks(lambda t: torch.argsort(t, stable=True), x, _ref(x, False)[1])
        assert calls == []
        torch._dynamo.reset()
        x = _keys("i16", (1 << 17) + 1, seed=8)
        out = _compile(lambda t: torch.argsort(t, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), _ref(x, False)[1])
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("n, passes", [(40000, 1), ((1 << 17) + 1, 2)])
    def test_int64_keys_sort_on_the_low_word(self, calls, n, passes, descending):
        """int64 keys sort on their low 32 bits. Keys in the int32 range sort exactly."""
        x = _keys("i32", n, seed=15).to(torch.int64)
        fn = _compile(lambda t: torch.sort(t, stable=True, descending=descending))
        vals, idx = fn(x.to(DEV))
        rv, ri = _ref(x, descending)
        assert torch.equal(idx.cpu(), ri) and torch.equal(vals.cpu(), rv)
        assert calls.count("_sort_pairs") == passes
        wide = torch.randint(-(1 << 62), 1 << 62, (n,), generator=_gen(15))
        wide[:4] = torch.tensor([2**63 - 1, -(2**63), 2**32 + 7, -(2**32) + 7])
        low = wide.to(torch.int32)
        vals, idx = fn(wide.to(DEV))
        rv, ri = _ref(low, descending)
        assert torch.equal(idx.cpu(), ri)
        assert torch.equal(vals.cpu(), rv.to(torch.int64))

    def test_row_gate(self, calls):
        x = torch.randn(1, 20000, generator=_gen(9))
        out = _compile(lambda t: torch.argsort(t, dim=-1, stable=True))(x.to(DEV))
        assert torch.equal(out.cpu(), torch.argsort(x, dim=-1, stable=True))
        torch._dynamo.reset()
        y = torch.randn(20000, 1, generator=_gen(9))
        out = _compile(lambda t: torch.argsort(t, dim=0, stable=True))(y.to(DEV))
        assert torch.equal(out.cpu(), torch.argsort(y, dim=0, stable=True))
        assert calls.count("_sort_pairs") == 2
        calls.clear()
        torch._dynamo.reset()
        z = torch.randn(2, 20000, generator=_gen(9))
        ref = torch.argsort(z, dim=-1, stable=True)
        _assert_breaks(lambda t: torch.argsort(t, dim=-1, stable=True), z, ref)
        assert calls == []

    def test_kill_switch(self, calls, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_DEVICE_SORT", "0")
        x = torch.randn(20000, generator=_gen(14))
        _assert_breaks(lambda t: torch.argsort(t, stable=True), x, _ref(x, False)[1])
        assert calls == []


class TestDeviceTopk:
    """``compiler_topk_fits`` decides between the compiler TopK and the device sort."""

    @pytest.mark.parametrize(
        "n, k, largest, device",
        [
            (65536, 4096, True, True),  # compiler bound, k >= MIN_TOPK_K: device
            (65536, 4097, True, True),  # past the compiler bound
            (32768, 8193, False, True),  # past the compiler bound, smallest
            (65536, 16384, True, True),
            (LIMIT, 64, True, True),  # MIN_TOPK_K at the shortest served row
            (LIMIT, 63, True, False),  # below MIN_TOPK_K: compiler TopK
            (LIMIT - 1, 64, True, False),  # row below MIN_NUMEL: compiler TopK
            (151936, 1024, True, True),  # compiler bound with 9496-element chunks
            (151936, 1032, True, True),  # past it
            (151936, 8, True, False),  # fits, below MIN_TOPK_K: compiler TopK
            (16411, 8, True, True),  # prime n: the compiler TopK cannot compile it
            (131071, 8, True, True),
            (LIMIT, 0, True, False),
        ],
    )
    def test_topk_routing(self, calls, n, k, largest, device):
        x = torch.randn(n, generator=_gen(10))
        vals, idx = _compile(lambda t: torch.topk(t, k, largest=largest))(x.to(DEV))
        rv, ri = _ref(x, largest)
        assert torch.equal(_bits(vals.cpu()), _bits(rv[:k]))
        if device:
            assert torch.equal(idx.cpu(), ri[:k])
        else:
            assert torch.equal(x[idx.cpu()], rv[:k])
        assert ("_sort_pairs" in calls) == device

    @pytest.mark.parametrize("op", ["median", "kthvalue"])
    def test_topk_based_decompositions(self, calls, op):
        x = torch.randn(65536, generator=_gen(21))
        fns = {
            "median": lambda t: (torch.median(t),),
            "kthvalue": lambda t: torch.kthvalue(t, 1000),
        }
        out = _compile(fns[op])(x.to(DEV))
        for got, want in zip(out, fns[op](x), strict=True):
            assert torch.equal(got.cpu(), want)
        assert "_sort_pairs" in calls

    def test_int64_topk_past_the_bound(self, calls):
        """An int64 topk past the compiler bound sorts the low words on the device."""
        x = torch.randint(-(1 << 31), 1 << 31, (65536,), generator=_gen(18))
        vals, idx = _compile(lambda t: torch.topk(t, 4097))(x.to(DEV))
        rv, ri = _ref(x, True)
        assert torch.equal(idx.cpu(), ri[:4097]) and torch.equal(vals.cpu(), rv[:4097])
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("op", ["sort", "topk", "median"])
    def test_one_int64_element(self, calls, op):
        """A dimension of one element needs no sort and stays in the graph."""
        x = torch.tensor([[2**20 + 1], [-(2**21) - 3], [7], [-8]])
        fns = {
            "sort": lambda t: torch.sort(t, dim=-1),
            "topk": lambda t: torch.topk(t, 1, dim=-1),
            "median": lambda t: torch.median(t, dim=-1),
        }
        out = _compile(fns[op])(x.to(DEV))
        for got, want in zip(out, fns[op](x), strict=True):
            assert torch.equal(got.cpu(), want)

    @pytest.mark.parametrize("value", [-8, 2**20 + 1])
    def test_int64_scalar_median(self, calls, value):
        x = torch.tensor(value)
        out = _compile(torch.median)(x.to(DEV))
        assert torch.equal(out.cpu(), x)

    def test_one_int64_row_past_max_numel_breaks(self, calls):
        x = torch.randint(0, 1 << 40, (device_sort.max_numel() + 1,), generator=_gen(18))
        _assert_breaks(lambda t: torch.argsort(t, stable=True), x, _ref(x, False)[1])
        assert calls == []

    def test_topk_past_max_numel_breaks(self, calls):
        """An integer topk past max_numel() has no exact device path, so the call breaks."""
        x = torch.randint(0, 1 << 40, (2, device_sort.max_numel()), generator=_gen(18))
        with pytest.raises(torch._dynamo.exc.Unsupported, match="Neuron"):
            _compile(lambda t: torch.topk(t, 5)[1])(x.to(DEV))
        assert calls == []


def _route(logits, k, descending=False):
    ids = torch.topk(logits, k, dim=-1)[1]
    return torch.argsort(ids.view(-1), stable=True, descending=descending)


class TestMoeRouting:
    """The MoE dispatch argsort of int64 topk indices sorts their low words in the graph."""

    @pytest.mark.parametrize(
        "t, e, k, passes",
        [
            (16384, 128, 8, 1),  # n = 2**17: the last one-pass size
            (16384, 129, 8, 1),
            (32768, 128, 8, 2),  # n = 2**18: two radix passes
            (16384, 64, 6, 1),
            (16384, 32, 4, 1),
        ],
    )
    @pytest.mark.parametrize("descending", [False, True])
    def test_argsort_of_topk_ids(self, calls, t, e, k, passes, descending):
        logits = torch.randn(t, e, generator=_gen(11)) + torch.linspace(0, 2, e)
        counters.clear()
        out = _compile(lambda lg: _route(lg, k, descending))(logits.to(DEV))
        ids = torch.topk(logits.to(DEV), k, dim=-1)[1].cpu().view(-1)
        assert torch.equal(out.cpu(), _ref(ids, descending)[1])
        assert sum(counters["graph_break"].values()) == 0
        assert calls.count("_sort_pairs") == passes

    def test_sort_of_topk_ids(self, calls):
        logits = torch.randn(16384, 64, generator=_gen(16))

        def fn(lg):
            return torch.sort(torch.topk(lg, 6, dim=-1)[1].view(-1), stable=True)

        vals, idx = _compile(fn)(logits.to(DEV))
        ids = torch.topk(logits.to(DEV), 6, dim=-1)[1].cpu().view(-1)
        rv, ri = _ref(ids, False)
        assert torch.equal(idx.cpu(), ri) and torch.equal(vals.cpu(), rv)
        assert "_sort_pairs" in calls

    def test_written_topk_ids(self, calls):
        """Indices written in place before the argsort sort as they are."""
        logits = torch.randn(4096, 64, generator=_gen(16))

        def fn(lg):
            ids = torch.topk(lg, 8, dim=-1)[1]
            ids[ids == 0] = 64
            return torch.argsort(ids.view(-1), stable=True)

        out = _compile(fn)(logits.to(DEV))
        ids = torch.topk(logits.to(DEV), 8, dim=-1)[1].cpu()
        ids[ids == 0] = 64
        assert torch.equal(out.cpu(), _ref(ids.view(-1), False)[1])
        assert "_sort_pairs" in calls

    def test_short_rows_take_the_device_sort(self, calls):
        """Integer keys never take the compiler TopK, so a short MoE row sorts on the device."""
        logits = torch.randn(128, 64, generator=_gen(12))
        out = _compile(lambda lg: _route(lg, 6))(logits.to(DEV))
        ids = torch.topk(logits.to(DEV), 6, dim=-1)[1].cpu().view(-1)
        assert torch.equal(out.cpu(), _ref(ids, False)[1])
        assert calls.count("_sort_pairs") == 1

"""int8/uint8/int16 in eager: device casts and dtype-aware random_.

The dispatcher widens these dtypes to int32 for every lowering. The widening and
the narrowing back run as convert kernels on the device (not through the CPU),
and random_ takes its default range from the caller's dtype.
"""

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import get_cache_size

NARROW = [torch.int8, torch.uint8, torch.int16]


# A CPU bounce compiles nothing, so a cast that adds no cache entry did not run
# on the device. Each case uses its own shape so no other test caches its kernel.
_ON_DEVICE_CASTS = [
    (src, dst)
    for src in (torch.int32, torch.int8, torch.uint8, torch.int16)
    for dst in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.float32)
    if src != dst and (src in NARROW or dst in NARROW)
]


@pytest.mark.parametrize(("src", "dst"), _ON_DEVICE_CASTS, ids=str)
def test_narrow_int_cast_compiles_a_device_kernel(src, dst):
    shape = (3, 100 + _ON_DEVICE_CASTS.index((src, dst)))
    x = torch.zeros(shape, dtype=src).to("neuron")
    before = get_cache_size()
    x.to(dst).cpu()
    assert get_cache_size() > before


def test_float_to_narrow_cast_still_bounces_through_cpu():
    """The control: a float source keeps the CPU bounce and compiles nothing."""
    x = torch.zeros(3, 97).to("neuron")
    before = get_cache_size()
    x.to(torch.int8).cpu()
    assert get_cache_size() == before


@pytest.mark.parametrize("dtype", NARROW)
def test_arith_matches_cpu(dtype):
    info = torch.iinfo(dtype)
    x = torch.randint(info.min, info.max + 1, (64, 33), dtype=dtype)
    edge = torch.tensor([info.max, info.min, 0, 1], dtype=dtype)
    got = (x.to("neuron") + 1).cpu()
    got_edge = (edge.to("neuron") * 3 + 1).cpu()
    assert got.dtype == dtype
    assert torch.equal(got, x + 1)
    # Overflow wraps as on CPU (int8 127 + 1 == -128).
    assert torch.equal(got_edge, edge * 3 + 1)


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize(
    "other", [torch.int32, torch.bool, torch.float32, torch.bfloat16, torch.float16]
)
def test_widening_casts_match_cpu(dtype, other):
    info = torch.iinfo(dtype)
    x = torch.randint(info.min, info.max + 1, (257,), dtype=dtype)
    got = x.to("neuron").to(other).cpu()
    assert torch.equal(got, x.to(other))


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize("src", [torch.int32, torch.bool, torch.int8, torch.uint8, torch.int16])
def test_narrowing_casts_wrap_like_cpu(dtype, src):
    if src == torch.bool:
        x = torch.tensor([True, False, True])
    elif src == torch.int32:
        x = torch.tensor([300, -300, 2**31 - 1, -(2**31), 128, 255, 256, 0], dtype=torch.int32)
    else:
        info = torch.iinfo(src)
        x = torch.tensor([info.min, info.max, -1 if info.min < 0 else 1, 0], dtype=src)
    got = x.to("neuron").to(dtype).cpu()
    assert torch.equal(got, x.to(dtype))


_VIEWS = [
    pytest.param(lambda t: t.t(), id="transpose"),
    pytest.param(lambda t: t[:1].expand(4, 7), id="expand"),
    pytest.param(lambda t: t[:, ::2], id="every_other"),
]


@pytest.mark.parametrize("dtype", NARROW)
@pytest.mark.parametrize("src", [torch.int32, *NARROW])
@pytest.mark.parametrize("view", _VIEWS)
def test_narrowing_strided_source_matches_cpu(dtype, src, view):
    info = torch.iinfo(src)
    x = torch.randint(info.min, info.max, (5, 7), dtype=src)
    got = view(x.to("neuron")).to(dtype).cpu()
    assert torch.equal(got, view(x).to(dtype))


@pytest.mark.parametrize("src", NARROW)
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("view", _VIEWS)
def test_widening_strided_narrow_source_matches_cpu(src, dtype, view):
    info = torch.iinfo(src)
    x = torch.randint(info.min, info.max, (5, 7), dtype=src)
    got = view(x.to("neuron")).to(dtype).cpu()
    assert torch.equal(got, view(x).to(dtype))


@pytest.mark.parametrize("dtype", NARROW)
def test_float_to_narrow_matches_cpu_out_of_range(dtype):
    mn, mx = torch.finfo(torch.float).min, torch.finfo(torch.float).max
    x = torch.tensor([mn, -300.0, -2.5, -0.5, 0.0, 1.7, 300.0, mx])
    assert torch.equal(x.to("neuron").to(dtype).cpu(), x.to(dtype))


@pytest.mark.parametrize("dtype", NARROW)
def test_random_default_range_uses_real_dtype(dtype):
    """Bare random_() draws from [0, iinfo(dtype).max], not the int32 range."""
    hi = torch.iinfo(dtype).max
    t = torch.empty(200_000, dtype=dtype, device="neuron").random_().cpu()
    assert t.dtype == dtype
    assert int(t.min()) >= 0 and int(t.max()) <= hi
    if hi < 2**8:
        # 200k draws over 256 values hit both ends.
        assert int(t.min()) == 0 and int(t.max()) == hi
    else:
        # int16: 32768 values may miss an end, but the int32 range would overflow hi.
        assert int(t.min()) < hi * 0.01 and int(t.max()) > hi * 0.99


def test_random_float64_default_range_unchanged():
    """float64 computes as float32, so bare random_() stays exact in [0, 2**24]."""
    t = torch.empty(100_000, dtype=torch.float64, device="neuron").random_().cpu()
    assert t.dtype == torch.float64
    assert float(t.min()) >= 0 and float(t.max()) <= 2**24
    assert torch.equal(t, t.round())


@pytest.mark.parametrize("dtype", NARROW)
def test_random_from_to_stays_in_range(dtype):
    lo = -5 if torch.iinfo(dtype).min < 0 else 0
    t = torch.empty(50_000, dtype=dtype, device="neuron").random_(lo, 7).cpu()
    assert int(t.min()) == lo
    assert int(t.max()) == 6

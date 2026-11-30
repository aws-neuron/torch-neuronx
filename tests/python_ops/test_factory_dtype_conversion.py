"""Check that factory ops on the neuron device accept the fnuz float8, uint16 and uint64 dtypes."""

import pytest
import torch

DTYPES = [torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.uint16, torch.uint64]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
class TestFactoryDtypeConversion:
    def test_zeros(self, dtype):
        out = torch.zeros(4, 3, device="neuron", dtype=dtype)
        assert out.dtype == dtype
        assert out.device.type == "neuron"
        torch.testing.assert_close(out.cpu(), torch.zeros(4, 3, dtype=dtype), atol=0, rtol=0)

    def test_ones(self, dtype):
        out = torch.ones(4, 3, device="neuron", dtype=dtype)
        assert out.dtype == dtype
        torch.testing.assert_close(out.cpu(), torch.ones(4, 3, dtype=dtype), atol=0, rtol=0)

    def test_full(self, dtype):
        out = torch.full((4, 3), 2, device="neuron", dtype=dtype)
        assert out.dtype == dtype
        torch.testing.assert_close(out.cpu(), torch.full((4, 3), 2, dtype=dtype), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES[:2], ids=lambda d: str(d).split(".")[-1])
def test_full_fnuz_keeps_fraction(dtype):
    """A fraction must survive. The cast policy for float8 must not truncate it to an integer."""
    out = torch.full((4, 3), -1.5, device="neuron", dtype=dtype)
    torch.testing.assert_close(out.cpu(), torch.full((4, 3), -1.5, dtype=dtype), atol=0, rtol=0)


def test_full_uint16_above_int16_range():
    out = torch.full((4,), 65535, device="neuron", dtype=torch.uint16)
    assert torch.equal(out.cpu(), torch.full((4,), 65535, dtype=torch.uint16))


@pytest.mark.parametrize(
    "dtype, match",
    [(torch.uint32, "Unsupported ScalarType"), (torch.uint64, "does not fit int32")],
    ids=["uint32", "uint64"],
)
def test_full_wide_unsigned_still_raises(dtype, match):
    """A 32 or 64-bit unsigned value does not fit the int32 cast target. Creation must fail."""
    with pytest.raises(RuntimeError, match=match):
        torch.full((4,), 2**32 - 1, device="neuron", dtype=dtype)


def test_empty_uint64():
    out = torch.empty(4, 3, device="neuron", dtype=torch.uint64)
    assert out.dtype == torch.uint64
    assert out.shape == (4, 3)


def test_full_uint64_int32_max():
    out = torch.full((4,), 2**31 - 1, device="neuron", dtype=torch.uint64)
    assert torch.equal(out.cpu(), torch.full((4,), 2**31 - 1, dtype=torch.uint64))


@pytest.mark.parametrize("value", [2**31, 2**40 + 3], ids=["2**31", "2**40+3"])
def test_full_uint64_outside_int32_raises(value):
    """uint64 runs as int32, so a value outside int32 must raise instead of wrapping."""
    with pytest.raises(RuntimeError, match="does not fit int32"):
        torch.full((4,), value, device="neuron", dtype=torch.uint64)

"""E2E tests for abs, gcd, and lcm on narrow integers under torch.compile.

stablehlo.abs rejects unsigned integers, so abs, gcd, and lcm on uint8 failed to
compile. Narrow gcd and lcm must also match the CPU kernel bit for bit, including
the wrap of abs(min) and of an lcm overflow, and promote mixed operand dtypes.
"""

import pytest
import torch

OPS = pytest.mark.parametrize("op", [torch.gcd, torch.lcm], ids=["gcd", "lcm"])


def _check(fn, *args):
    # assert_close also checks that the dtypes are the same.
    expected = fn(*args)
    compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    got = compiled(*[a.to("neuron") for a in args])
    torch.testing.assert_close(got.cpu(), expected)


def _all_pairs(dtype):
    info = torch.iinfo(dtype)
    v = torch.arange(info.min, info.max + 1).to(dtype)
    return v.repeat(len(v)), v.repeat_interleave(len(v))


def _random_with_edges(dtype, n, generator, limit=32768):
    info = torch.iinfo(dtype)
    low, high = max(info.min, -limit), min(info.max, limit - 1)
    edges = torch.tensor([low, low + 1, -1, 0, 1, 2, high]).clamp(min=info.min)
    return torch.cat([torch.randint(low, high + 1, (n,), generator=generator), edges]).to(dtype)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16])
def test_abs(dtype):
    # Every 8-bit value, and the int16 edges. abs(min) wraps to min, as on the CPU.
    info = torch.iinfo(dtype)
    edges = torch.tensor([info.min, info.min + 1, -1, 0, 1, info.max])
    values = torch.cat([torch.arange(max(info.min, -128), min(info.max, 255) + 1), edges])
    _check(torch.abs, values.to(dtype))


def test_abs_bool_raises():
    # abs rejects bool on the CPU. The unsigned path must not accept bool.
    x = torch.tensor([True, False])
    with pytest.raises(RuntimeError):
        torch.abs(x)
    with pytest.raises(RuntimeError):
        torch.compile(torch.abs, backend="neuron", fullgraph=True)(x.to("neuron"))


@OPS
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8])
def test_8bit_all_pairs(op, dtype):
    _check(op, *_all_pairs(dtype))


@OPS
def test_int16(op):
    edges = torch.tensor([-32768, -32767, -1, 0, 1, 2, 17711, 28657, 32767], dtype=torch.int16)
    g = torch.Generator().manual_seed(0)
    rand = torch.randint(-32768, 32768, (2, 4096), generator=g).to(torch.int16)
    a = torch.cat([rand[0], edges.repeat(len(edges))])
    b = torch.cat([rand[1], edges.repeat_interleave(len(edges))])
    _check(op, a, b)


@OPS
@pytest.mark.parametrize(
    "dtype_a,dtype_b",
    [
        (torch.int8, torch.int16),
        (torch.int16, torch.int8),
        (torch.uint8, torch.int8),
        (torch.int8, torch.uint8),
        (torch.uint8, torch.int16),
        (torch.int8, torch.int32),
        (torch.int16, torch.int64),
    ],
)
def test_mixed_dtypes(op, dtype_a, dtype_b):
    # The result has the promoted dtype, as on the CPU.
    g = torch.Generator().manual_seed(0)
    a = _random_with_edges(dtype_a, 4096, g)
    b = _random_with_edges(dtype_b, 4096, g)
    n = min(len(a), len(b))
    _check(op, a[:n], b[:n])


@OPS
def test_mixed_dtypes_review_inputs(op):
    _check(
        op,
        torch.tensor([6, 100, 12, 5, -7], dtype=torch.int8),
        torch.tensor([9, 1000, 18, 300, 7000], dtype=torch.int16),
    )
    _check(op, torch.tensor([200, 12], dtype=torch.uint8), torch.tensor([-6, 18], dtype=torch.int8))

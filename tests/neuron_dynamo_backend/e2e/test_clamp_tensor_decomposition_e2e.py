"""E2E tests for clamp, clamp_min, and clamp_max with tensor bounds under torch.compile.

The torch-mlir clamp.Tensor lowering fails when a bound broadcasts self to a larger
shape, or when an integer self has a float bound. A NaN in self or in a bound must
give NaN, as on the CPU.
"""

import pytest
import torch

DTYPES = pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int32]
)


def _check(fn, *args):
    expected = fn(*args)
    compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    got = compiled(*[a.to("neuron") for a in args])
    torch.testing.assert_close(got.cpu(), expected, equal_nan=True)


def _rand(shape, dtype, generator):
    return (torch.randn(shape, generator=generator) * 5).to(dtype)


@DTYPES
def test_same_shape(dtype):
    g = torch.Generator().manual_seed(0)
    x, lo, hi = _rand((4, 3), dtype, g), _rand((4, 3), dtype, g), _rand((4, 3), dtype, g)
    _check(torch.clamp_min, x, lo)
    _check(torch.clamp_max, x, hi)
    _check(torch.clamp, x, lo, lo + 2)


@DTYPES
def test_one_bound(dtype):
    g = torch.Generator().manual_seed(0)
    x, b = _rand((4, 3), dtype, g), _rand((3,), dtype, g)
    _check(lambda a, t: torch.clamp(a, None, t), x, b)
    _check(lambda a, t: torch.clamp(a, t, None), x, b)


@DTYPES
def test_bound_broadcasts_self(dtype):
    g = torch.Generator().manual_seed(0)
    x = _rand((4, 3), dtype, g)
    _check(torch.clamp_min, x[0], x)
    _check(torch.clamp_max, x[0], x)
    _check(torch.clamp, x[0], x, x + 1)


@DTYPES
def test_bound_broadcasts_to_self(dtype):
    g = torch.Generator().manual_seed(0)
    x = _rand((4, 3), dtype, g)
    _check(torch.clamp_min, x, x[0])
    _check(torch.clamp_max, x, x[0, 0])
    _check(torch.clamp, x, x[0], x[1])


@DTYPES
def test_min_above_max(dtype):
    g = torch.Generator().manual_seed(0)
    x = _rand((4, 3), dtype, g)
    lo = torch.full((3,), 4).to(dtype)
    _check(torch.clamp, x, lo, lo - 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan(dtype):
    nan = float("nan")
    x = torch.tensor([nan, 1.0, 1.0, 5.0, 1.0], dtype=dtype)
    lo = torch.tensor([0.0, nan, 0.0, 3.0, 4.0], dtype=dtype)
    hi = torch.tensor([2.0, 2.0, nan, 2.0, 2.0], dtype=dtype)
    _check(torch.clamp, x, lo, hi)
    _check(torch.clamp_min, x, lo)
    _check(torch.clamp_max, x, hi)


def test_integer_self_float_bound():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-5, 5, (4, 3), dtype=torch.int32, generator=g)
    bound = torch.randn(3, generator=g)
    bound[0] = float("nan")
    _check(torch.clamp_min, x, bound)
    _check(torch.clamp_max, x, bound)

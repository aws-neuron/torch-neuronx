"""E2E tests for any and all on integer inputs under torch.compile.

torch-mlir reduces a uint8 any or all bitwise, so the result was the reduced value,
not 0 or 1. Other integer dtypes return bool and do not have this problem. torch-mlir
also rejects dim 0 and -1 on a rank-0 input.
"""

import pytest
import torch

REDUCE = pytest.mark.parametrize("reduce", [torch.any, torch.all], ids=["any", "all"])


def _check(fn, x):
    expected = fn(x)
    compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    got = compiled(x.to("neuron"))
    torch.testing.assert_close(got.cpu(), expected)


def _input(dtype):
    info = torch.iinfo(dtype)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(info.min, info.max + 1, (4, 5), dtype=dtype, generator=g)
    x[0] = 0
    x[1] = torch.where(x[1] == 0, 1, x[1])
    return x


@REDUCE
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32])
def test_integer(reduce, dtype):
    x = _input(dtype)
    _check(reduce, x)
    _check(lambda t: reduce(t, 1), x)
    _check(lambda t: reduce(t, 0, keepdim=True), x)
    _check(lambda t: reduce(t, dim=(0, 1)), x)


@REDUCE
@pytest.mark.parametrize("value", [0, 1, 200])
def test_uint8_rank0(reduce, value):
    _check(reduce, torch.tensor(value, dtype=torch.uint8))


@REDUCE
@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.uint8, torch.int32, torch.float32, torch.bfloat16]
)
@pytest.mark.parametrize("dim,keepdim", [(0, True), (0, False), (-1, False)])
def test_rank0_with_dim(reduce, dtype, dim, keepdim):
    for value in (0, 3):
        _check(lambda t: reduce(t, dim, keepdim=keepdim), torch.tensor(value).to(dtype))

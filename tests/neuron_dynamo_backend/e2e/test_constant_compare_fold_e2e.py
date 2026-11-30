"""E2E tests for folding a compare of a constant tensor with a scalar."""

import pytest
import torch

COMPARES = [
    pytest.param(lambda b, s: b < s, id="lt"),
    pytest.param(lambda b, s: b <= s, id="le"),
    pytest.param(lambda b, s: b > s, id="gt"),
    pytest.param(lambda b, s: b >= s, id="ge"),
    pytest.param(lambda b, s: b == s, id="eq"),
    pytest.param(lambda b, s: b != s, id="ne"),
]


def _check(value, dtype, scalar, cmp):
    def fn(x):
        b = torch.full((), value, dtype=dtype, device=x.device)
        return torch.where(cmp(b, scalar), x + 1, x - 1)

    x = torch.linspace(-2, 2, 9)
    with torch.no_grad():
        result = torch.compile(fn, backend="neuron", fullgraph=True)(x.to("neuron")).cpu()
    torch.testing.assert_close(result, fn(x))


@pytest.mark.parametrize("value", [-0.7, -0.3, 0.0, 0.4, 3.0, -2.0])
@pytest.mark.parametrize("cmp", COMPARES)
def test_constant_float_vs_int_scalar(value, cmp):
    _check(value, torch.float32, 0, cmp)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cmp", COMPARES)
def test_constant_float_vs_float_scalar_in_tensor_dtype(dtype, cmp):
    _check(0.1, dtype, 0.1, cmp)


@pytest.mark.parametrize(
    "dtype,value,scalar",
    [
        pytest.param(torch.float16, 1.0, 1 + 2**-11 + 2**-40, id="float16"),
        pytest.param(torch.bfloat16, 1.0, 1 + 2**-8 + 2**-40, id="bfloat16"),
        pytest.param(torch.bfloat16, 2.0**30, 2**30 + 2**22 + 1, id="bfloat16-int"),
    ],
)
@pytest.mark.parametrize("cmp", COMPARES)
def test_constant_narrow_float_scalar_rounds_through_float32(dtype, value, scalar, cmp):
    _check(value, dtype, scalar, cmp)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("scalar", [1, 0, 2, -1])
@pytest.mark.parametrize("cmp", COMPARES)
def test_constant_bool_vs_int_scalar(value, scalar, cmp):
    _check(value, torch.bool, scalar, cmp)


@pytest.mark.parametrize(
    "dtype,value,scalar",
    [
        pytest.param(torch.int8, 50, 300, id="int8-300"),
        pytest.param(torch.int8, 127, 128, id="int8-128"),
        pytest.param(torch.uint8, 255, -1, id="uint8-neg1"),
        pytest.param(torch.uint8, 5, 259, id="uint8-259"),
        pytest.param(torch.int16, -1, 65535, id="int16-65535"),
        pytest.param(torch.int32, 0, 2**32, id="int32-2pow32"),
    ],
)
@pytest.mark.parametrize("cmp", COMPARES)
def test_constant_int_vs_out_of_range_int_scalar(dtype, value, scalar, cmp):
    _check(value, dtype, scalar, cmp)

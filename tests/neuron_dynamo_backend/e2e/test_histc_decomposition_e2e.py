"""E2E tests for the histc decomposition under torch.compile."""

import pytest
import torch

from torch_neuronx.neuron_dynamo_backend.decompositions import neuron_decompositions

aten = torch.ops.aten


def _compile_and_run(fn, *args):
    with torch.no_grad():
        return torch.compile(fn, backend="neuron", fullgraph=True)(
            *(a.to("neuron") for a in args)
        ).cpu()


def test_routing():
    op = aten.histc.default
    assert op in neuron_decompositions
    assert torch._C.DispatchKey.Autograd not in op.py_kernels
    assert torch._C.DispatchKey.CompositeImplicitAutograd not in op.py_kernels


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("lo, hi", [(-10, 10), (-10, 0)])
@pytest.mark.parametrize("shape", [(2000,), (5, 400), (16, 32), (2, 10, 100), (8, 16, 32)])
def test_histc_matches_cpu(dtype, lo, hi, shape):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(shape, generator=g) * 18 - 9).to(dtype)

    def fn(t):
        return torch.histc(t, bins=100, min=lo, max=hi)

    result, expected = _compile_and_run(fn, x), fn(x)
    assert result.shape == expected.shape
    assert torch.equal(result, expected)


@pytest.mark.parametrize("dtype, bins", [(torch.bfloat16, 257), (torch.float16, 2049)])
def test_histc_bins_rounded_to_input_dtype(dtype, bins):
    x = (torch.rand(2000, generator=torch.Generator().manual_seed(0)) * 18 - 9).to(dtype)

    def fn(t):
        return torch.histc(t, bins=bins, min=-10, max=0)

    assert torch.equal(_compile_and_run(fn, x), fn(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_histc_non_finite_data_explicit_range_matches_cpu(dtype):
    """NaN and +-inf data with a finite explicit range are not counted, as on CPU."""
    x = torch.rand(4, 50, generator=torch.Generator().manual_seed(0)) * 6 - 3
    x.view(-1)[:6] = torch.tensor([float("nan"), float("inf"), float("-inf"), 2.0, -2.0, 0.0])
    x[1, ::7] = float("nan")
    x[2, ::5] = float("inf")
    x[3, ::6] = float("-inf")
    x = x.to(dtype)

    def fn(t):
        return torch.histc(t, bins=10, min=-2, max=2)

    expected = fn(x)
    assert expected.sum() == (x.abs() <= 2).sum()
    assert torch.equal(_compile_and_run(fn, x), expected)


def test_histc_float16_scaled_offset_past_max_keeps_true_bin():
    x = torch.arange(-995, 1000, 20).to(torch.float16)

    def fn(t):
        return torch.histc(t, bins=100, min=-1000, max=1000)

    # CPU computes the product in float16, overflows to inf, and counts these values in bin 0.
    assert torch.equal(_compile_and_run(fn, x), torch.ones(100, dtype=torch.float16))


@pytest.mark.parametrize(
    "lo, hi, message",
    [
        (float("-inf"), 0.0, r"torch.histc: range of \[-inf, 0\] is not finite"),
        (0.0, float("inf"), r"torch.histc: range of \[0, inf\] is not finite"),
    ],
)
def test_histc_non_finite_explicit_range_raises(lo, hi, message):
    x = torch.tensor([0.0, 1.0, 3.0])
    with pytest.raises(RuntimeError, match=message):
        _compile_and_run(lambda t: torch.histc(t, bins=4, min=lo, max=hi), x)


@pytest.mark.parametrize("values", [[[0.0, 1.0], [3.0, 3.0]], [2.5] * 5, [[-4.0, 7.5, 0.25]]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_histc_data_range_matches_cpu(values, dtype):
    x = torch.tensor(values, dtype=dtype)

    def fn(t):
        return torch.histc(t, bins=4)

    assert torch.equal(_compile_and_run(fn, x), fn(x))


def test_histc_nan_explicit_range_raises():
    # PyTorch's histc meta kernel rejects a NaN bound before the decomposition runs.
    x = torch.tensor([0.0, 1.0, 3.0])
    with pytest.raises(RuntimeError, match="max must be larger than min"):
        _compile_and_run(lambda t: torch.histc(t, bins=4, min=float("nan"), max=1.0), x)

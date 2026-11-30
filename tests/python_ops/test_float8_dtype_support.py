import pytest
import torch

from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops

FP8_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]

_VALUES = [0.375, 1.75, -2.5, 3.0, 0.0, -0.125, 448.0, 2.0**-9]


def _pair(dtype):
    a = torch.tensor(_VALUES).to(dtype)
    b = torch.tensor(list(reversed(_VALUES))).to(dtype)
    return a, b


_MASK = [True, False] * (len(_VALUES) // 2)

OPS = {
    "aten::cat": lambda a, b: torch.cat([a, b]),
    "aten::stack": lambda a, b: torch.stack([a, b]),
    "aten::index_select": lambda a, b: a.index_select(0, torch.tensor([6, 1, 2], device=a.device)),
    "aten::where": lambda a, b: torch.where(torch.tensor(_MASK, device=a.device), a, b),
    "aten::fill_": lambda a, b: a.clone().fill_(1.75),
    "aten::abs": lambda a, b: a.abs(),
    "aten::mul": lambda a, b: a * b,
    "aten::repeat": lambda a, b: a.repeat(2),
    "aten::roll": lambda a, b: a.roll(1),
    "aten::full": lambda a, b: torch.full((4,), -2.5, dtype=a.dtype, device=a.device),
}


@pytest.mark.parametrize("dtype", FP8_DTYPES)
@pytest.mark.parametrize("op_name", list(OPS))
def test_fp8_op_matches_cpu(op_name, dtype):
    fn = OPS[op_name]
    a, b = _pair(dtype)
    expected = fn(a, b)

    a_n, b_n = a.to("neuron"), b.to("neuron")
    with track_neuron_ops():
        out = fn(a_n, b_n)
        torch.neuron.synchronize()
        assert_op_runs_on_neuron(op_name)

    out = out.cpu()
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", FP8_DTYPES)
def test_fp8_nan_preserved(dtype):
    a = torch.tensor([float("nan"), 1.75]).to(dtype)
    out = torch.cat([a.to("neuron"), a.to("neuron")]).cpu()
    torch.testing.assert_close(
        out.float(), torch.cat([a, a]).float(), equal_nan=True, rtol=0, atol=0
    )


def _finite_fp8(dtype):
    values = torch.arange(256, dtype=torch.uint8).view(dtype)
    return values[torch.isfinite(values.float())]


def _assert_rounds_once(got, exact_f64, dtype):
    # Round the exact float64 result once. A bf16 intermediate rounds twice and differs.
    in_range = exact_f64.abs() <= torch.finfo(dtype).max
    expected = exact_f64.float().to(dtype)
    assert torch.equal(got.cpu().view(torch.uint8)[in_range], expected.view(torch.uint8)[in_range])


@pytest.mark.parametrize("dtype", FP8_DTYPES)
def test_fp8_add_rounds_once(dtype):
    values = _finite_fp8(dtype)
    a, b = values.repeat_interleave(len(values)), values.repeat(len(values))
    _assert_rounds_once(a.to("neuron") + b.to("neuron"), a.double() + b.double(), dtype)


@pytest.mark.parametrize("dtype", FP8_DTYPES)
def test_fp8_sum_rounds_once(dtype):
    values = _finite_fp8(dtype)
    generator = torch.Generator().manual_seed(0)
    rows = values[torch.randint(0, len(values), (20000, 8), generator=generator)]
    _assert_rounds_once(rows.to("neuron").sum(1), rows.double().sum(1), dtype)

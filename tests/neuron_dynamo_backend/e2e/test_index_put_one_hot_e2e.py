"""E2E tests for the one-hot matmul rewrite of index_put (fx/passes/index_put_one_hot.py).

Each test compiles with the neuron backend and ``fullgraph=True``, checks whether the rewrite
ran, and compares with CPU eager: bitwise for integer values, and against an fp64 reference
for random bf16 values. A NaN or an Inf must change only its target cells, except in a sum
into a fresh zero target, where it can turn its whole column NaN.
"""

import math
import os

import pytest
import torch
from torch._dynamo.utils import counters

import torch_neuronx

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


def _index_put(x, idx, v):
    return x.index_put((idx,), v, accumulate=True)


def _bias_gather(bias, idx, h):
    return h + bias[idx]


def _ints(*shape, seed=0, dtype=torch.float32):
    """Integer values. In bf16 they are -1, 0 and 1, so that every partial sum is exact."""
    hi = 1 if dtype == torch.bfloat16 else 8
    return torch.randint(-hi, hi + 1, shape, generator=torch.Generator().manual_seed(seed)).to(
        dtype
    )


def _rows(n, e, seed=1):
    return torch.randint(0, e, (n,), generator=torch.Generator().manual_seed(seed))


def _compiled(fn, *args):
    torch._dynamo.reset()
    counters["neuron"].clear()
    out = torch.compile(fn, backend="neuron", fullgraph=True)(*(a.to("neuron") for a in args))
    return out.cpu(), counters["neuron"].get("index_put_one_hot", 0)


def _bias_grad(fn, bias, idx, h, grad, device):
    b = bias.detach().clone().to(device).requires_grad_()
    fn(b, idx.to(device), h.to(device)).backward(grad.to(device))
    return b.grad.cpu()


class TestIndexPutOneHotE2E:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "e,n,fires",
        [
            (1024, 4096, True),
            (1025, 4100, False),
            (64, 256, True),
            (64, 255, False),
            (512, 1 << 17, True),
            (512, (1 << 17) + 1, False),
        ],
        ids=["e-at-max", "e-above", "n-at-min", "n-below", "one-hot-at-max", "one-hot-above"],
    )
    def test_thresholds(self, dtype, e, n, fires):
        x, v = _ints(e, 32, dtype=dtype), _ints(n, 32, seed=2, dtype=dtype)
        idx = _rows(n, e)
        got, hits = _compiled(_index_put, x, idx, v)
        assert torch.equal(got, _index_put(x, idx, v))
        assert hits == int(fires)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_bias_gradient(self, dtype):
        e, n, d = 33, 8192, 256
        bias, h = _ints(e, d, dtype=dtype), _ints(n, d, seed=3, dtype=dtype)
        idx, grad = _rows(n, e), _ints(n, d, seed=4, dtype=dtype)
        torch._dynamo.reset()
        counters["neuron"].clear()
        compiled = torch.compile(_bias_gather, backend="neuron", fullgraph=True)
        got = _bias_grad(compiled, bias, idx, h, grad, "neuron")
        assert counters["neuron"]["index_put_one_hot"] == 1
        assert torch.equal(got, _bias_grad(_bias_gather, bias, idx, h, grad, "cpu"))

    def test_bias_gradient_accuracy(self):
        """The GPT-OSS expert-bias shape, random bf16 values: no less accurate than eager."""
        e, n, d = 33, 1 << 16, 2880
        g = torch.Generator().manual_seed(5)
        bias = torch.randn(e, d, generator=g).bfloat16()
        h = torch.randn(n, d, generator=g).bfloat16()
        idx = torch.sort(torch.randint(0, e, (n,), generator=g)).values
        grad = torch.randn(n, d, generator=g).bfloat16()
        ref = torch.zeros(e, d, dtype=torch.float64).index_add(0, idx, grad.double())
        torch._dynamo.reset()
        counters["neuron"].clear()
        compiled = torch.compile(_bias_gather, backend="neuron", fullgraph=True)
        got = _bias_grad(compiled, bias, idx, h, grad, "neuron").double()
        eager = _bias_grad(_bias_gather, bias, idx, h, grad, "neuron").double()
        assert counters["neuron"]["index_put_one_hot"] == 1
        err, eager_err = (got - ref).abs().max(), (eager - ref).abs().max()
        assert err <= eager_err, (err, eager_err)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_non_finite_values(self, dtype):
        """A NaN or an Inf changes only the target cells that it is added to."""
        x, v = _ints(8, 6, dtype=dtype), _ints(64, 6, seed=7, dtype=dtype)
        idx = torch.arange(64) % 8
        v[0, 0] = math.inf
        v[1, 1] = -math.inf
        v[2, 2] = math.nan
        v[3, 3], v[11, 3] = math.inf, -math.inf
        v[4, 4], v[12, 4] = math.inf, math.inf
        x[5, 5] = -math.inf
        got, hits = _compiled(_index_put, x, idx, v)
        assert hits == 1
        torch.testing.assert_close(got, _index_put(x, idx, v), rtol=0, atol=0, equal_nan=True)

    @pytest.mark.parametrize("lo,hi", [(-33, 0), (-33, 33)], ids=["negative", "mixed"])
    @pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
    def test_negative_indices(self, lo, hi, idx_dtype):
        x, v = _ints(33, 32), _ints(256, 32, seed=8)
        idx = torch.randint(lo, hi, (256,), generator=torch.Generator().manual_seed(9))
        got, hits = _compiled(_index_put, x, idx.to(idx_dtype), v)
        assert hits == 1
        assert torch.equal(got, _index_put(x, idx, v))

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    def test_out_of_range_indices_fault(self):
        """The in-graph bound check faults on an index outside [-E, E), as PyTorch raises."""
        x, v, idx = _ints(33, 32), _ints(256, 32, seed=10), _rows(256, 33)
        idx[0] = 33
        with pytest.raises(RuntimeError):
            _compiled(_index_put, x, idx, v)

    def test_out_of_range_unchecked_adds_nothing(self, monkeypatch):
        """With the bound check disabled, an index outside [-E, E) adds nothing."""
        monkeypatch.setenv("TORCH_NEURONX_SKIP_OP_PRECONDITIONS", "1")
        x, v = _ints(33, 32), _ints(256, 32, seed=10)
        idx = _rows(256, 33)
        # Device compute uses the low 32 bits of an int64 index. Stay in the int32 range.
        idx[:4] = torch.tensor([33, -34, (1 << 31) - 1, -(1 << 31)])
        got, hits = _compiled(_index_put, x, idx, v)
        assert hits == 1
        assert torch.equal(got, _index_put(x, idx[4:], v[4:]))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_row_scatter_add(self, dtype):
        """A few-target row scatter_add, as in an MoE combine, also takes the one-hot sum."""

        def fn(x, idx, v):
            return x.scatter_add(0, idx.view(-1, 1).expand(-1, v.shape[1]), v)

        x, v, idx = _ints(33, 64, dtype=dtype), _ints(512, 64, seed=11, dtype=dtype), _rows(512, 33)
        got, hits = _compiled(fn, x, idx, v)
        assert hits == 1
        assert torch.equal(got, fn(x, idx, v))

    def test_zero_target_matches_bf16_matmul(self):
        """The GPT-OSS bias-gradient shape into zeros: bitwise equal to the bf16 one-hot matmul."""
        e, n, d = 33, 1 << 16, 2880
        g = torch.Generator().manual_seed(14)
        idx = torch.randint(0, e, (n,), generator=g)
        v = torch.randn(n, d, generator=g).bfloat16()

        def put(idx, v):
            return torch.zeros(e, d, dtype=v.dtype, device=v.device).index_put((idx,), v, True)

        def mm(idx, v):
            rows = torch.arange(e, dtype=torch.int32, device=idx.device).unsqueeze(1)
            return torch.mm((rows == idx.to(torch.int32).unsqueeze(0)).to(v.dtype), v)

        got, hits = _compiled(put, idx, v)
        ref, _ = _compiled(mm, idx, v)
        assert hits == 1
        assert torch.equal(got, ref)

    def test_zero_target_non_finite_values(self):
        """Into zeros, a NaN or an Inf can turn its column NaN. The other columns are exact."""
        v, idx = _ints(64, 6, seed=15), torch.arange(64) % 8
        v[0, 0], v[1, 1], v[2, 2], v[3, 3], v[11, 3] = (
            math.inf,
            -math.inf,
            math.nan,
            math.inf,
            -math.inf,
        )

        def put(idx, v):
            return torch.zeros(8, 6, device=v.device).index_put((idx,), v, accumulate=True)

        got, hits = _compiled(put, idx, v)
        assert hits == 1
        bad, exact = got[:, :4], put(idx, v)[:, :4]
        assert bad.isnan().any(0).all() and (bad.isnan() | (bad == exact)).all()
        assert torch.equal(got[:, 4:], put(idx, v)[:, 4:])

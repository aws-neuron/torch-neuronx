"""Unit tests for the one-hot matmul rewrite of index_put (fx/passes/index_put_one_hot.py).

The tests run on the CPU. Each one compiles with aot_autograd, runs the pass on the
forward and backward graphs, and compares the result with eager. Integer values keep the
sums exact in any order, so those comparisons are bitwise.
"""

from __future__ import annotations

import math

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters

from torch_neuronx.neuron_dynamo_backend.fx.passes import index_put_one_hot as ipoh


def _compile(fn):
    codes = {}

    def keep(name):
        def compiler(gm, _):
            ipoh.IndexPutOneHotMatmul()(gm)
            codes[name] = gm.code
            return make_boxed_func(gm.forward)

        return compiler

    torch._dynamo.reset()
    counters["neuron"].clear()
    backend = aot_autograd(fw_compiler=keep("fw"), bw_compiler=keep("bw"))
    return torch.compile(fn, backend=backend, fullgraph=True), codes


def _ints(*shape, seed=0, dtype=torch.float32):
    return torch.randint(-8, 9, shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _rows(n, e, seed=1):
    return torch.randint(0, e, (n,), generator=torch.Generator().manual_seed(seed))


def _index_put(x, idx, v):
    return x.index_put((idx,), v, accumulate=True)


def _bias_gather(bias, idx, h):
    """The expert-bias pattern: its backward sums N rows of grad into E bias rows."""
    return h + bias[idx]


class TestIndexPutOneHot:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
    def test_forward_index_put(self, dtype, idx_dtype):
        x, v = _ints(33, 16, dtype=dtype), _ints(256, 16, seed=2, dtype=dtype)
        idx = _rows(256, 33).to(idx_dtype)
        compiled, codes = _compile(_index_put)
        assert torch.equal(compiled(x, idx, v), _index_put(x, idx, v))
        assert counters["neuron"]["index_put_one_hot"] == 1
        assert "index_put" not in codes["fw"]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_bias_gradient(self, dtype):
        bias = _ints(33, 64, dtype=dtype).requires_grad_()
        h = _ints(512, 64, seed=3, dtype=dtype).requires_grad_()
        idx = _rows(512, 33)
        grad = _ints(512, 64, seed=4, dtype=dtype)
        compiled, codes = _compile(_bias_gather)
        compiled(bias, idx, h).backward(grad)
        got = bias.grad.clone()
        bias.grad = None
        _bias_gather(bias, idx, h).backward(grad)
        assert torch.equal(got, bias.grad)
        assert counters["neuron"]["index_put_one_hot"] == 1
        assert "mm" in codes["bw"]

    @pytest.mark.parametrize(
        "e,n,fires",
        [
            (1024, 4096, True),
            (1025, 4100, False),
            (64, 256, True),
            (64, 255, False),
            (1024, 1 << 16, True),
            (1024, (1 << 16) + 1, False),
            (1, 4, True),
        ],
        ids=["e-at-max", "e-above", "n-at-min", "n-below", "one-hot-at-max", "one-hot-above", "e1"],
    )
    def test_thresholds(self, e, n, fires):
        x, v = _ints(e, 4), _ints(n, 4, seed=5)
        idx = _rows(n, e)
        compiled, _ = _compile(_index_put)
        assert torch.equal(compiled(x, idx, v), _index_put(x, idx, v))
        assert counters["neuron"].get("index_put_one_hot", 0) == int(fires)

    @pytest.mark.parametrize(
        "fn",
        [
            pytest.param(
                lambda x, i, v: x.index_put((torch.arange(33),), v[:33]), id="no-accumulate"
            ),
            pytest.param(
                lambda x, i, v: x.long().index_put((i,), v.long(), accumulate=True).float(),
                id="integer",
            ),
            pytest.param(
                lambda x, i, v: x.view(33, 2, 8)
                .index_put((i,), v.view(256, 2, 8), True)
                .view(33, 16),
                id="3d",
            ),
            pytest.param(
                lambda x, i, v: x.index_put((i, i % 16), v[:, 0], accumulate=True), id="two-indices"
            ),
        ],
    )
    def test_declines(self, fn):
        x, v, idx = _ints(33, 16), _ints(256, 16, seed=6), _rows(256, 33)
        compiled, _ = _compile(fn)
        assert torch.equal(compiled(x, idx, v), fn(x, idx, v))
        assert counters["neuron"].get("index_put_one_hot", 0) == 0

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
        compiled, _ = _compile(_index_put)
        got = compiled(x, idx, v)
        assert counters["neuron"]["index_put_one_hot"] == 1
        torch.testing.assert_close(got, _index_put(x, idx, v), rtol=0, atol=0, equal_nan=True)

    @pytest.mark.parametrize("lo,hi", [(-33, 0), (-33, 33)], ids=["negative", "mixed"])
    @pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
    def test_negative_indices(self, lo, hi, idx_dtype):
        x, v = _ints(33, 16), _ints(256, 16, seed=8)
        idx = torch.randint(lo, hi, (256,), generator=torch.Generator().manual_seed(9))
        idx = idx.to(idx_dtype)
        compiled, _ = _compile(_index_put)
        assert torch.equal(compiled(x, idx, v), _index_put(x, idx, v))
        assert counters["neuron"]["index_put_one_hot"] == 1

    def test_out_of_range_indices_add_nothing(self):
        """PyTorch raises on an index outside [-E, E). On the CPU it adds nothing."""
        x, v = _ints(33, 16), _ints(256, 16, seed=10)
        idx = _rows(256, 33)
        idx[:4] = torch.tensor([33, -34, 1 << 40, -(1 << 40)])
        with pytest.raises(IndexError):
            _index_put(x, idx, v)
        compiled, _ = _compile(_index_put)
        got = compiled(x, idx, v)
        assert counters["neuron"]["index_put_one_hot"] == 1
        assert torch.equal(got, _index_put(x, idx[4:], v[4:]))

    def test_row_scatter_add(self):
        """RewriteRowScatterAdd emits the one-hot sum for a 2-D few-target row scatter_add."""
        from torch_neuronx.neuron_dynamo_backend.fx.passes.rewrite_row_scatter_add import (
            RewriteRowScatterAdd,
        )

        def fn(x, idx, v):
            return x.scatter_add(0, idx.view(-1, 1).expand(-1, v.shape[1]), v)

        codes = {}

        def compiler(gm, _):
            RewriteRowScatterAdd()(gm)
            codes["fw"] = gm.code
            return make_boxed_func(gm.forward)

        torch._dynamo.reset()
        counters["neuron"].clear()
        compiled = torch.compile(fn, backend=aot_autograd(fw_compiler=compiler), fullgraph=True)
        x, v, idx = _ints(33, 16), _ints(256, 16, seed=11), _rows(256, 33)
        assert torch.equal(compiled(x, idx, v), fn(x, idx, v))
        assert counters["neuron"]["index_put_one_hot"] == 1
        assert "scatter" not in codes["fw"] and "index_put" not in codes["fw"]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_zero_target_matches_matmul(self, dtype):
        """Into zeros, the sum is the matmul in the input dtype: bitwise equal to onehot^T @ v."""
        g = torch.Generator().manual_seed(12)
        idx, v = _rows(512, 33), torch.randn(512, 64, generator=g).to(dtype)

        def fn(idx, v):
            return torch.zeros(33, 64, dtype=v.dtype).index_put((idx,), v, accumulate=True)

        compiled, codes = _compile(fn)
        hot = (torch.arange(33).unsqueeze(1) == idx.unsqueeze(0)).to(dtype)
        assert torch.equal(compiled(idx, v), torch.mm(hot, v))
        assert counters["neuron"]["index_put_one_hot"] == 1

    def test_zero_target_non_finite_values(self):
        """Into zeros, a NaN or an Inf can turn its column NaN. The other columns are exact."""
        v, idx = _ints(64, 6, seed=13), torch.arange(64) % 8
        v[0, 0], v[1, 1], v[2, 2], v[3, 3], v[11, 3] = (
            math.inf,
            -math.inf,
            math.nan,
            math.inf,
            -math.inf,
        )

        def fn(idx, v):
            return torch.zeros(8, 6).index_put((idx,), v, accumulate=True)

        compiled, _ = _compile(fn)
        got, ref = compiled(idx, v), fn(idx, v)
        bad, exact = got[:, :4], ref[:, :4]
        assert bad.isnan().any(0).all() and (bad.isnan() | (bad == exact)).all()
        assert torch.equal(got[:, 4:], ref[:, 4:])

    def test_negative_zero(self):
        x = torch.zeros(4, 2)
        v = -torch.zeros(16, 2)
        idx = torch.arange(16) % 4
        compiled, _ = _compile(_index_put)
        assert torch.equal(compiled(x, idx, v), _index_put(x, idx, v))

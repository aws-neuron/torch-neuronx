"""Unit tests for the MoE combine rewrite (fx/passes/moe_combine.py).

The tests run on the CPU, where the custom ops decompose to an accumulating index_put. They
check where the pass fires, where it must not fire, and that the rewritten graphs give
bitwise the same values and gradients as eager.
"""

from __future__ import annotations

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters

from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table
from torch_neuronx.neuron_dynamo_backend.fx.passes import moe_combine as mc

TABLE = {k: get_compile_decomposition_table()[k] for k in (mc.SEGMENT_REDUCE_ROWS, mc.MOE_GATHER)}


@pytest.fixture(autouse=True)
def _dynamic_nki(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1")


def _compile(fn):
    codes = {}

    def keep(name):
        def compiler(gm, _):
            codes[name] = gm.code
            return make_boxed_func(gm.forward)

        return compiler

    aot = aot_autograd(fw_compiler=keep("fw"), bw_compiler=keep("bw"), decompositions=TABLE)

    def backend(gm, example_inputs):
        mc.MoeCombineRewrite()(gm)
        return aot(gm, example_inputs)

    torch._dynamo.reset()
    counters["neuron"].clear()
    return torch.compile(fn, backend=backend, fullgraph=True), codes


def _fwd_bwd(fn, inputs, grad_out):
    xs = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in inputs]
    out = fn(*xs)
    out.backward(grad_out)
    return out.detach(), [x.grad for x in xs if x.is_floating_point()]


def _assert_bitwise(fn, inputs, grad_out):
    compiled, codes = _compile(fn)
    ref_out, ref_grads = _fwd_bwd(fn, inputs, grad_out)
    out, grads = _fwd_bwd(compiled, inputs, grad_out)
    assert torch.equal(out, ref_out)
    for g, r in zip(grads, ref_grads, strict=True):
        assert (g is None) == (r is None)
        assert g is None or torch.equal(g, r)
    return codes


def _ints(*shape, seed=0, dtype=torch.float32):
    """Integer values keep duplicate-row sums exact in any order."""
    return torch.randint(-8, 9, shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _ids(t, k, e=8, seed=1):
    return torch.randint(0, e, (t, k), generator=torch.Generator().manual_seed(seed))


def _dsa_op():
    """Return the TorchTitan op. Register a copy of it when TorchTitan is absent."""
    op = getattr(torch.ops.torchtitan, "deterministic_scatter_add", None)
    if op is not None:
        return op

    @torch.library.custom_op("torchtitan::deterministic_scatter_add", mutates_args=())
    def dsa(out: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        return out.scatter_add(dim=0, index=index, src=src)

    @dsa.register_fake
    def _(out, index, src):
        return torch.empty_like(out)

    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        return grad_output, None, torch.gather(grad_output, dim=0, index=index)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])

    dsa.register_autograd(backward, setup_context=setup_context)
    return torch.ops.torchtitan.deterministic_scatter_add


# Register before any compile: torch.library cannot run inside a Dynamo trace.
_dsa_op()


# A stand-in for torchtitan::score_and_scatter_add, so the test does not depend on TorchTitan.
# The pass matches the op by name.
_TT_LIB = torch.library.Library("torchtitan_test", "FRAGMENT")
_TT_LIB.define(
    "score_and_scatter_add(Tensor out, Tensor routed, Tensor scores, Tensor token_indices)"
    " -> Tensor"
)


def _score_and_scatter_add(out, routed, scores, token_indices):
    scored = (routed * scores.reshape(-1, 1).to(torch.float32)).to(routed.dtype)
    index = token_indices.reshape(-1, 1).expand(-1, out.shape[-1])
    return out.scatter_add(0, index, scored)


_TT_LIB.impl("score_and_scatter_add", _score_and_scatter_add, "CompositeImplicitAutograd")


def _dsa(out, rows, src):
    return _dsa_op()(out, rows.reshape(-1, 1).expand(-1, src.shape[1]), src)


def _moe(gather, combine, top_k):
    """An MoE layer body: sort the routed rows by expert, gather, scale, combine."""

    def fn(x, ids):
        order = torch.argsort(ids.view(-1), stable=True)
        tok = order // top_k
        routed = gather(x, tok) * 2
        return combine(torch.zeros_like(x), tok, routed)

    return fn


_GATHERS = {
    "getitem": lambda x, tok: x[tok],
    "index_select": lambda x, tok: x.index_select(0, tok),
}
_COMBINES = {
    "dsa": _dsa,
    "scatter_add": lambda o, tok, y: o.scatter_add(0, tok.reshape(-1, 1).expand(-1, y.shape[1]), y),
    "torch.scatter_add": lambda o, tok, y: torch.scatter_add(
        o, 0, tok.unsqueeze(1).expand(-1, y.shape[1]), y
    ),
}


def _two(x):
    return torch.cat([x, x]) * 1


class TestMoeCombineRewrite:
    @pytest.mark.parametrize("gather", sorted(_GATHERS))
    @pytest.mark.parametrize("combine", sorted(_COMBINES))
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("t,k", [(16, 2), (12, 8), (5, 3)])
    def test_moe_layer(self, gather, combine, dtype, t, k):
        fn = _moe(_GATHERS[gather], _COMBINES[combine], k)
        codes = _assert_bitwise(fn, [_ints(t, 32, dtype=dtype), _ids(t, k)], _ints(t, 32, seed=2))
        assert counters["neuron"]["moe_gather"] == 1
        assert counters["neuron"]["segment_reduce_rows"] == 1
        assert "scatter_add" not in codes["fw"]
        assert "index_put" in codes["fw"] and "index_put" in codes["bw"]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("t,k", [(16, 2), (12, 8)])
    def test_score_and_scatter_add(self, dtype, t, k):
        def fn(x, ids, scores):
            order = torch.argsort(ids.view(-1), stable=True)
            tok = order // k
            routed = x[tok] * 2
            out = torch.zeros_like(x)
            return torch.ops.torchtitan_test.score_and_scatter_add(out, routed, scores[order], tok)

        scores = _ints(t * k, seed=3, dtype=dtype)
        inputs = [_ints(t, 32, dtype=dtype), _ids(t, k), scores]
        codes = _assert_bitwise(fn, inputs, _ints(t, 32, seed=2))
        assert counters["neuron"]["segment_reduce_rows"] == 1
        assert counters["neuron"]["moe_gather"] == 1
        assert "scatter_add" not in codes["fw"]

    def test_sort_indices(self):
        def fn(x, ids):
            tok = torch.sort(ids.view(-1), stable=True)[1] // 4
            return _dsa(torch.zeros_like(x), tok, x[tok])

        _assert_bitwise(fn, [_ints(8, 16), _ids(8, 4)], _ints(8, 16, seed=3))
        assert counters["neuron"]["moe_gather"] == 1
        assert counters["neuron"]["segment_reduce_rows"] == 1

    def test_activation_checkpoint_body(self):
        body = _moe(_GATHERS["getitem"], _COMBINES["dsa"], 2)

        def fn(x, ids):
            return torch.utils.checkpoint.checkpoint(body, x, ids, use_reentrant=False)

        _assert_bitwise(fn, [_ints(16, 32), _ids(16, 2)], _ints(16, 32, seed=4))
        assert counters["neuron"]["moe_gather"] == 1
        assert counters["neuron"]["segment_reduce_rows"] == 1

    def test_in_place_ops_kept(self):
        """The rewrite removes no other node: an in-place update with an unused result stays."""
        body = _moe(_GATHERS["getitem"], _COMBINES["dsa"], 2)

        def fn(x, ids, buf):
            buf.mul_(3)
            return body(x, ids)

        x, ids = _ints(16, 32), _ids(16, 2)
        compiled, _ = _compile(fn)
        buf, ref_buf = torch.ones(4), torch.ones(4)
        out = compiled(x, ids, buf)
        assert torch.equal(out, fn(x, ids, ref_buf))
        assert torch.equal(buf, ref_buf) and torch.equal(buf, torch.full((4,), 3.0))
        assert counters["neuron"]["segment_reduce_rows"] == 1

    @pytest.mark.parametrize(
        "fn",
        [
            pytest.param(lambda x, ids: x[ids.view(-1) // 2], id="index-not-from-sort"),
            pytest.param(
                lambda x, ids: x[torch.argsort(ids.view(-1)).to(torch.int32) // 2],
                id="cast-order",
            ),
            pytest.param(lambda x, ids: x[torch.argsort(ids.view(-1)) // 4], id="k-mismatch"),
            pytest.param(lambda x, ids: _two(x)[torch.argsort(ids.view(-1))], id="permutation"),
        ],
    )
    def test_gather_declines(self, fn):
        _assert_bitwise(
            fn, [_ints(16, 8), _ids(16, 2)], _ints(*fn(_ints(16, 8), _ids(16, 2)).shape)
        )
        assert counters["neuron"]["moe_gather"] == 0

    @pytest.mark.parametrize(
        "fn",
        [
            pytest.param(
                lambda x, ids: _dsa(torch.ones_like(x), torch.argsort(ids.view(-1)) // 2, _two(x)),
                id="non-zero-out",
            ),
            pytest.param(
                lambda x, ids: _dsa(torch.zeros_like(x), ids.view(-1) // 2, _two(x)),
                id="index-not-from-sort",
            ),
            pytest.param(
                lambda x, ids: _dsa_op()(
                    torch.zeros(16, 32),
                    (torch.argsort(ids.view(-1)) // 2).reshape(1, -1).expand(32, -1),
                    _two(x),
                ),
                id="column-broadcast",
            ),
        ],
    )
    def test_combine_declines(self, fn):
        x, ids = _ints(16, 32), _ids(16, 2)
        _assert_bitwise(fn, [x, ids], _ints(*fn(x, ids).shape, seed=5))
        assert counters["neuron"]["segment_reduce_rows"] == 0

    def test_zeros_with_other_users(self):
        def fn(x, ids):
            tok = torch.argsort(ids.view(-1)) // 2
            out = torch.zeros_like(x)
            return _dsa(out, tok, x[tok] * 1) + out.sum()

        _assert_bitwise(fn, [_ints(16, 32), _ids(16, 2)], _ints(16, 32, seed=6))
        assert counters["neuron"]["segment_reduce_rows"] == 0
        assert counters["neuron"]["moe_gather"] == 1

    def test_off_without_dynamic_kernels(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "0")
        fn = _moe(_GATHERS["getitem"], _COMBINES["dsa"], 2)
        _assert_bitwise(fn, [_ints(16, 32), _ids(16, 2)], _ints(16, 32, seed=7))
        assert counters["neuron"]["moe_gather"] == 0
        assert counters["neuron"]["segment_reduce_rows"] == 0


class TestMoeCombineOps:
    def test_opcheck(self):
        g = torch.Generator().manual_seed(0)
        order = torch.randperm(24, generator=g)
        torch.library.opcheck(
            mc.segment_reduce_rows, (torch.randn(24, 8, requires_grad=True), order, 6)
        )
        torch.library.opcheck(mc.moe_gather, (torch.randn(6, 8, requires_grad=True), order, 4))

    def test_gather_backward_is_combine(self):
        order = torch.randperm(24, generator=torch.Generator().manual_seed(1))
        x = _ints(6, 8).requires_grad_()
        grad = _ints(24, 8, seed=2)
        mc.moe_gather(x, order, 4).backward(grad)
        ref = torch.zeros(6, 8).index_add(0, order // 4, grad)
        assert torch.equal(x.grad, ref)

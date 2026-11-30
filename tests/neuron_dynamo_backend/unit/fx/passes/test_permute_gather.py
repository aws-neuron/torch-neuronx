"""Unit tests for the permutation gather rewrite (fx/passes/permute_gather.py).

The tests run on the CPU. They check where the rule fires, where it must not fire, and
that the rewritten graphs give bitwise the same values and gradients as eager.
"""

from __future__ import annotations

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.utils import counters

from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table
from torch_neuronx.neuron_dynamo_backend.fx.passes import permute_gather as pg

TABLE = {pg.PERMUTE_GATHER: get_compile_decomposition_table()[pg.PERMUTE_GATHER]}


def _compile(fn):
    """Compile fn with the pass and its table entry. Return it and the graph codes."""
    codes = {}

    def keep(name):
        def compiler(gm, _):
            codes[name] = gm.code
            return make_boxed_func(gm.forward)

        return compiler

    aot = aot_autograd(fw_compiler=keep("fw"), bw_compiler=keep("bw"), decompositions=TABLE)

    def backend(gm, example_inputs):
        pg.PermutationGatherRewrite()(gm)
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
        assert torch.equal(g, r)
    return codes


def _keys(n, high=16):
    return torch.randint(0, high, (n,), generator=torch.Generator().manual_seed(1))


class TestPermutationGather:
    @pytest.mark.parametrize(
        "form",
        [
            pytest.param(lambda s, k: s[torch.argsort(k, stable=True)], id="argsort-getitem"),
            pytest.param(lambda s, k: s.index_select(0, k.argsort(stable=True)), id="index_select"),
            pytest.param(lambda s, k: s[torch.sort(k, stable=True)[1]], id="sort-indices"),
        ],
    )
    @pytest.mark.parametrize("shape", [(256,), (256, 16)], ids=["1d", "2d"])
    def test_rewrite_fires_and_is_bitwise(self, form, shape):
        src = torch.randn(shape)
        codes = _assert_bitwise(form, [src, _keys(256)], torch.randn(shape))
        assert counters["neuron"]["permute_gather"] == 1
        assert "accumulate = True" not in codes["bw"]
        assert "index_put" in codes["bw"]

    @pytest.mark.parametrize(
        "form",
        [
            pytest.param(lambda s, k: s[torch.argsort(k, stable=True) // 4], id="order-floordiv"),
            pytest.param(lambda s, k: s[torch.argsort(k, stable=True)[:128]], id="order-slice"),
            pytest.param(
                lambda s, k: s[torch.argsort(k, stable=True).to(torch.int32)], id="int32-order"
            ),
            pytest.param(lambda s, k: s[k], id="index-not-from-sort"),
        ],
    )
    def test_non_permutation_keeps_accumulating_backward(self, form):
        src = torch.randn(256)
        out_len = form(src, _keys(256)).shape[0]
        # Integer-valued gradients make the duplicate sums exact, so any summation order is bitwise.
        grad_out = torch.randint(-4, 5, (out_len,)).float()
        _assert_bitwise(form, [src, _keys(256, high=64)], grad_out)
        assert counters["neuron"]["permute_gather"] == 0

    def test_integer_source_is_not_rewritten(self):
        compiled, _ = _compile(lambda s, k: s[torch.argsort(k)])
        k = _keys(64)
        assert torch.equal(compiled(k.clone(), k), k[torch.argsort(k)])
        assert counters["neuron"]["permute_gather"] == 0

    @pytest.mark.parametrize(
        "mutate",
        [
            pytest.param(lambda o: o.add_(0), id="add_"),
            pytest.param(lambda o: o.__setitem__(0, o[0]), id="setitem"),
            pytest.param(lambda o: o.copy_(o.clone()), id="copy_"),
            pytest.param(lambda o: o.index_put_((o[:1].clone(),), o[:1].clone()), id="index_put_"),
            pytest.param(lambda o: o.view(-1).mul_(1), id="view-mul_"),
            pytest.param(lambda o: o[:4].zero_(), id="slice-zero_"),
        ],
    )
    def test_inplace_user_of_order_keeps_graph(self, mutate):
        def fn(s, k):
            order = torch.argsort(k, stable=True)
            out = s[order]
            mutate(order)
            return out * order[0]

        compiled, _ = _compile(fn)
        src, k = torch.randn(256, 4), _keys(256)
        assert torch.equal(compiled(src, k), fn(src, k))
        assert counters["neuron"]["permute_gather"] == 0

    def test_inplace_user_of_sort_input_still_rewrites(self):
        def fn(s, k):
            k = k.clone()
            out = s[torch.argsort(k, stable=True)]
            k.add_(1)
            return out, k

        compiled, _ = _compile(fn)
        src, k = torch.randn(256, 4), _keys(256)
        for got, ref in zip(compiled(src, k), fn(src, k), strict=True):
            assert torch.equal(got, ref)
        assert counters["neuron"]["permute_gather"] == 1

    @pytest.mark.parametrize(
        "mutate",
        [
            pytest.param(lambda o: torch.add(o, 0, out=o), id="out"),
            pytest.param(lambda o: o.add_(0), id="add_"),
            pytest.param(lambda o: o.contiguous().add_(0), id="contiguous-add_"),
        ],
    )
    def test_inplace_user_detection(self, mutate):
        def fn(k):
            order = torch.argsort(k)
            mutate(order)
            return order

        gm = torch.fx.symbolic_trace(fn)
        order = next(n for n in gm.graph.nodes if n.target is torch.argsort)
        assert pg._has_inplace_user(order)

    def test_readers_of_order_are_not_inplace_users(self):
        def fn(k):
            order = torch.argsort(k)
            return torch.argsort(order), order + 1, order.view(-1)[0]

        gm = torch.fx.symbolic_trace(fn)
        order = next(n for n in gm.graph.nodes if n.target is torch.argsort)
        assert not pg._has_inplace_user(order)

    def test_rewrite_inside_checkpoint_region(self):
        def fn(s, k):
            def body(s):
                return s[torch.argsort(k, stable=True)].sin()

            return torch.utils.checkpoint.checkpoint(body, s, use_reentrant=False)

        _assert_bitwise(fn, [torch.randn(256, 8), _keys(256)], torch.randn(256, 8))
        assert counters["neuron"]["permute_gather"] == 1


def test_wiring():
    from torch_neuronx.neuron_dynamo_backend.fx.pipelines import preprocessing_pipeline

    assert TABLE[pg.PERMUTE_GATHER] is pg.permute_gather_decomp
    assert preprocessing_pipeline.PermutationGatherRewrite is pg.PermutationGatherRewrite

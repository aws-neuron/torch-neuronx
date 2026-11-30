"""E2E tests for the permutation gather rewrite (fx/passes/permute_gather.py) on a Neuron device.

Each test compiles with the neuron backend, checks the rewrite counter (it must run, or must
not run), and compares the forward value and the gradients bitwise with CPU eager.
"""

import pytest
import torch
from torch._dynamo.utils import counters

import torch_neuronx

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


def _fwd_bwd(fn, inputs, grad_out, device):
    xs = [x.detach().clone().to(device).requires_grad_(x.is_floating_point()) for x in inputs]
    out = fn(*xs)
    out.backward(grad_out.to(device))
    return out.detach().cpu(), [x.grad.cpu() for x in xs if x.is_floating_point()]


def _check(fn, inputs, grad_out):
    """Compare compiled Neuron with CPU eager bitwise. Return the counters of the compiled run."""
    ref_out, ref_grads = _fwd_bwd(fn, inputs, grad_out, "cpu")
    torch._dynamo.reset()
    counters["neuron"].clear()
    out, grads = _fwd_bwd(
        torch.compile(fn, backend="neuron", fullgraph=True), inputs, grad_out, "neuron"
    )
    assert torch.equal(out, ref_out), (out - ref_out).abs().max()
    for g, r in zip(grads, ref_grads, strict=True):
        assert torch.equal(g, r), (g - r).abs().max()
    return dict(counters["neuron"])


def _keys(n, high=16, seed=1):
    return torch.randint(0, high, (n,), generator=torch.Generator().manual_seed(seed))


class TestPermutationGatherE2E:
    @pytest.mark.parametrize(
        "form",
        [
            pytest.param(lambda s, k: s[torch.argsort(k, stable=True)], id="argsort-getitem"),
            pytest.param(lambda s, k: s.index_select(0, k.argsort(stable=True)), id="index_select"),
            pytest.param(lambda s, k: s[torch.sort(k, stable=True)[1]], id="sort-indices"),
        ],
    )
    @pytest.mark.parametrize(
        "shape,dtype",
        [((256,), torch.float32), ((256, 16), torch.bfloat16)],
        ids=["1d-f32", "2d-bf16"],
    )
    def test_permutation_gather(self, form, shape, dtype):
        src = torch.randn(shape).to(dtype)
        c = _check(form, [src, _keys(256)], torch.randn(shape).to(dtype))
        assert c.get("permute_gather") == 1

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
        keys = _keys(256, high=64)
        # Integer-valued gradients make duplicate sums exact in any order.
        grad_out = torch.randint(-4, 5, (form(src, keys).shape[0],)).float()
        c = _check(form, [src, keys], grad_out)
        assert c.get("permute_gather", 0) == 0

    def test_router_score_sort(self):
        """The MoE dispatch shape: the top-k scores sorted by expert id."""
        b, seq, e, k = 2, 32, 16, 4

        def fn(scores):
            top, ids = torch.topk(scores, k, dim=-1)
            order = torch.argsort(ids.view(-1), stable=True)
            return top.view(-1)[order]

        scores = torch.softmax(torch.randn(b, seq, e), dim=-1)
        c = _check(fn, [scores], torch.randn(b * seq * k))
        assert c.get("permute_gather") == 1

"""E2E tests for the MoE combine rewrite (fx/passes/moe_combine.py) on a Neuron device.

Each test compiles an MoE layer body with the neuron backend and ``fullgraph=True``, checks that
the combine took the gather-reduce kernel, and compares the value and the gradients with CPU
eager: bitwise for integer values, else against an fp32 reference, where the result must be
no less accurate than eager on the device.
"""

import pytest
import torch
from torch._dynamo.utils import counters

import torch_neuronx
from torch_neuronx.neuron_dynamo_backend.graph_break_ops import SORT_SIZE_LIMIT
from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.combine_gather_reduce_kernel import (
    row_layout,
    unroll_for,
)
from torch_neuronx.utils import get_logical_neuron_cores

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


@pytest.fixture(autouse=True)
def _dynamic_nki(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1")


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


def _moe(top_k, combine="scatter_add", checkpoint=False):
    """An MoE layer body: route by the top-k experts, gather, scale, combine."""

    def body(x, scores):
        ids = torch.topk(scores, top_k, dim=-1)[1]
        order = torch.argsort(ids.view(-1), stable=True)
        tok = order // top_k
        routed = x[tok] * 2
        index = tok.reshape(-1, 1).expand(-1, x.shape[1])
        if combine == "dsa":
            return _dsa_op()(torch.zeros_like(x), index, routed)
        return torch.zeros_like(x).scatter_add(0, index, routed)

    if not checkpoint:
        return body
    return lambda x, s: torch.utils.checkpoint.checkpoint(body, x, s, use_reentrant=False)


def _fwd_bwd(fn, x, scores, grad, device):
    x = x.detach().clone().to(device).requires_grad_()
    out = fn(x, scores.to(device))
    out.backward(grad.to(device))
    return out.detach().cpu(), x.grad.cpu()


def _compiled(fn, x, scores, grad):
    torch._dynamo.reset()
    counters["neuron"].clear()
    got = _fwd_bwd(torch.compile(fn, backend="neuron", fullgraph=True), x, scores, grad, "neuron")
    return got, dict(counters["neuron"])


def _assert_equal(got, ref):
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a, b), (a.float() - b.float()).abs().max()


def _inputs(t, d, e, dtype, integer, seed=0):
    g = torch.Generator().manual_seed(seed)
    if integer:
        # Integer values keep the row sums exact in any order.
        x = torch.randint(-8, 9, (t, d), generator=g).to(dtype)
        grad = torch.randint(-8, 9, (t, d), generator=g).to(dtype)
    else:
        x = torch.randn(t, d, generator=g).to(dtype)
        grad = torch.randn(t, d, generator=g).to(dtype)
    return x, torch.randn(t, e, generator=g), grad


class TestMoeCombineE2E:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("combine", ["scatter_add", "dsa"])
    def test_matches_cpu(self, dtype, combine):
        fn = _moe(4, combine)
        x, scores, grad = _inputs(256, 64, 16, dtype, integer=True)
        got, c = _compiled(fn, x, scores, grad)
        _assert_equal(got, _fwd_bwd(fn, x, scores, grad, "cpu"))
        assert c.get("moe_gather") == 1 and c.get("segment_reduce_rows") == 1
        assert (
            c.get("segment_reduce_rows_nki", 0) >= 2
            and c.get("segment_reduce_rows_index_put", 0) == 0
        )

    @pytest.mark.parametrize(
        "t,k,d",
        [
            (256, 2, 64),
            (200, 2, 64),
            (512, 8, 64),
            (768, 4, 64),
            (1024, 4, 2880),
            (1536, 2, 64),
            (4096, 2, 128),
        ],
        ids=["t256", "t200-pad", "t512", "t768", "t1024-d2880", "t1536", "t4096"],
    )
    def test_row_layouts(self, t, k, d):
        programs = int(get_logical_neuron_cores())
        rows = 128 * programs * unroll_for(-(-t // programs))
        tiles = -(-t // rows)
        assert row_layout(t, programs) == (tiles * rows, tiles)
        fn = _moe(k)
        x, scores, grad = _inputs(t, d, 32, torch.bfloat16, integer=False, seed=t)
        got, c = _compiled(fn, x, scores, grad)
        assert c.get("segment_reduce_rows_nki", 0) >= 2
        eager = _fwd_bwd(fn, x, scores, grad, "neuron")
        ref = _fwd_bwd(fn, x.float(), scores, grad.float(), "cpu")
        for a, e, r in zip(got, eager, ref, strict=True):
            torch.testing.assert_close(a.float(), r, rtol=1.6e-2, atol=1e-2)
            assert (a.float() - r).abs().max() <= (e.float() - r).abs().max()

    def test_above_sort_limit(self):
        """N above the compiler sort limit keeps the argsort, so the pass fires."""
        t, k = 8192, 4
        assert t * k > SORT_SIZE_LIMIT
        fn = _moe(k)
        x, scores, grad = _inputs(t, 64, 16, torch.bfloat16, integer=True, seed=5)
        got, c = _compiled(fn, x, scores, grad)
        _assert_equal(got, _fwd_bwd(fn, x, scores, grad, "cpu"))
        assert c.get("moe_gather") == 1 and c.get("segment_reduce_rows") == 1
        assert c.get("segment_reduce_rows_nki", 0) >= 2

    def test_two_layers_two_calls(self):
        """Combines of the same shape in one graph keep separate outputs on every call."""
        layer = _moe(4, "dsa")

        def fn(x, scores):
            return layer(layer(x, scores) + x, scores.flip(-1))

        x, scores, grad = _inputs(512, 64, 16, torch.bfloat16, integer=True, seed=6)
        ref = _fwd_bwd(fn, x, scores, grad, "cpu")
        torch._dynamo.reset()
        counters["neuron"].clear()
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        for _ in range(2):
            _assert_equal(_fwd_bwd(compiled, x, scores, grad, "neuron"), ref)
        assert counters["neuron"].get("segment_reduce_rows") == 2

    def test_activation_checkpoint(self):
        """The backward holds the recomputed combine and the gather backward."""
        fn = _moe(4, "dsa", checkpoint=True)
        x, scores, grad = _inputs(512, 64, 16, torch.bfloat16, integer=True, seed=3)
        got, c = _compiled(fn, x, scores, grad)
        _assert_equal(got, _fwd_bwd(_moe(4, "dsa"), x, scores, grad, "cpu"))
        assert c.get("segment_reduce_rows") == 1 and c.get("segment_reduce_rows_nki", 0) >= 2

    def test_non_finite_values(self):
        fn = _moe(2)
        x, scores, grad = _inputs(256, 64, 8, torch.float32, integer=True, seed=4)
        x[0, 0] = float("inf")
        x[1, 1] = float("-inf")
        x[2, 2] = float("nan")
        grad[3, 3] = float("inf")
        got, c = _compiled(fn, x, scores, grad)
        ref = _fwd_bwd(fn, x, scores, grad, "cpu")
        for a, b in zip(got, ref, strict=True):
            assert torch.equal(a.isnan(), b.isnan())
            assert torch.equal(a.nan_to_num(0.0), b.nan_to_num(0.0))
        assert c.get("segment_reduce_rows_nki", 0) >= 2

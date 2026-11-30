"""E2E tests for the ``torchtitan::deterministic_scatter_add`` decomposition on a Neuron device.

Each test compiles with the neuron backend and ``fullgraph=True``, checks which form the
decomposition took, and compares the value and the gradients bitwise with CPU eager.
"""

import pytest
import torch
from torch._dynamo.utils import counters

import torch_neuronx
from tests.neuron_dynamo_backend.unit.test_decompositions import _deterministic_scatter_add_op

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


def _fwd_bwd(fn, out, rows, src, grad, device):
    out = out.detach().clone().to(device).requires_grad_()
    src = src.detach().clone().to(device).requires_grad_()
    y = fn(out, rows.to(device), src)
    y.backward(grad.to(device))
    return y.detach().cpu(), out.grad.cpu(), src.grad.cpu()


def _check(fn, out, rows, src, grad):
    ref = _fwd_bwd(fn, out, rows, src, grad, "cpu")
    torch._dynamo.reset()
    counters["neuron"].clear()
    got = _fwd_bwd(
        torch.compile(fn, backend="neuron", fullgraph=True), out, rows, src, grad, "neuron"
    )
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    return dict(counters["neuron"])


class TestDeterministicScatterAddE2E:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "t,k,d", [(64, 2, 128), (256, 8, 64), (100, 4, 96)], ids=["t64k2", "t256k8", "t100k4"]
    )
    def test_moe_combine_shape(self, dtype, t, k, d):
        """The MoE combine: N = T * K routed rows summed into T token rows."""
        op = _deterministic_scatter_add_op()
        g = torch.Generator().manual_seed(t + k)
        rows = torch.randperm(t * k, generator=g) // k
        # Integer values keep duplicate-row sums exact in any order.
        src = torch.randint(-8, 9, (t * k, d), generator=g).to(dtype)
        grad = torch.randint(-8, 9, (t, d), generator=g).to(dtype)

        def fn(o, r, s):
            return op(o, r.reshape(-1, 1).expand(-1, s.shape[1]), s)

        c = _check(fn, torch.zeros(t, d, dtype=dtype), rows, src, grad)
        assert c.get("deterministic_scatter_add_index_put") == 1

    def test_general_index(self):
        op = _deterministic_scatter_add_op()
        g = torch.Generator().manual_seed(3)
        index = torch.randint(0, 16, (40, 32), generator=g)
        src = torch.randint(-8, 9, (40, 32), generator=g).float()
        out = torch.randint(-8, 9, (16, 32), generator=g).float()
        grad = torch.randint(-8, 9, (16, 32), generator=g).float()

        def fn(o, i, s):
            return op(o, i, s)

        c = _check(fn, out, index, src, grad)
        assert c.get("deterministic_scatter_add_scatter_add") == 1

    def test_non_finite_values(self):
        op = _deterministic_scatter_add_op()
        rows = torch.arange(64) // 2
        src = torch.randint(-8, 9, (64, 32)).float()
        src[0, 0] = float("inf")
        src[5, 1] = float("-inf")
        src[9, 2] = float("nan")
        src[12, 3] = float("inf")
        src[13, 3] = float("-inf")
        src[14, 4] = float("inf")
        src[15, 4] = float("inf")

        def fn(o, r, s):
            return op(o, r.reshape(-1, 1).expand(-1, s.shape[1]), s)

        c = _check(fn, torch.zeros(32, 32), rows, src, torch.randint(-8, 9, (32, 32)).float())
        assert c.get("deterministic_scatter_add_index_put") == 1

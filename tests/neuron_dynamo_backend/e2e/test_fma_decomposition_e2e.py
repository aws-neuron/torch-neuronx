"""E2E tests for the prims::fma torch.compile decomposition.

Dynamo emits prims.fma for add_ with a 0-D tensor alpha, and for addcmul_ and addcdiv_ with a
value. Without a table entry, StableHLO legalization fails. Assert the table routing. Assert that
the compiled graphs match CPU, and match Neuron eager exactly in float32.
"""

import pytest
import torch

from torch_neuronx.neuron_dynamo_backend.decompositions import (
    _prims_fma_decomp,
    get_compile_decomposition_table,
)


class TestFmaDecompositionE2E:
    def test_routing(self):
        import torch._inductor.inductor_prims

        table = get_compile_decomposition_table()
        assert torch.ops.prims.fma.default in table
        assert table[torch.ops.prims.fma.default] is _prims_fma_decomp

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.bfloat16, 1e-2)])
    def test_tensor_alpha_add_matches_cpu(self, dtype, tol):
        """Compile the idiom that emits prims.fma: in-place add with a 0-D tensor alpha.
        Optimizers pass the learning rate this way to avoid recompilation."""
        torch.manual_seed(0)
        p0 = torch.randn(32, 64, dtype=dtype)
        x = torch.randn(32, 64, dtype=dtype)
        alpha = torch.tensor(0.37, dtype=torch.float32)

        def fn(p, t, a):
            p.add_(t, alpha=-a)
            return p

        with torch.no_grad():
            cpu_out = fn(p0.clone(), x, alpha)
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            neuron_out = compiled(p0.clone().to("neuron"), x.to("neuron"), alpha)

        torch.testing.assert_close(neuron_out.cpu(), cpu_out, rtol=tol, atol=tol)

    @staticmethod
    def _assert_matches_neuron_eager(fn, *args, eager_fn=None):
        """Compare with Neuron eager at rtol=0 and atol=0.

        Neuron eager rounds the product before the add, as the decomposition does. CPU ATen
        uses a fused multiply-add, so a CPU reference differs in the last bit on many elements.
        Use eager_fn when the eager op uses a different op order than the compiled graph.
        """
        with torch.no_grad():
            eager_out = (eager_fn or fn)(args[0].clone(), *args[1:])
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            compiled_out = compiled(args[0].clone(), *args[1:])

        torch.testing.assert_close(compiled_out.cpu(), eager_out.cpu(), rtol=0, atol=0)

    def test_tensor_alpha_add_matches_neuron_eager_exactly(self):
        torch.manual_seed(0)
        x = torch.randn(64, 64).to("neuron")
        other = torch.randn(64, 64).to("neuron")
        alpha = torch.tensor(2.3, device="neuron")

        def fn(x, other, alpha):
            return x.add_(other, alpha=alpha)

        self._assert_matches_neuron_eager(fn, x, other, alpha)

    def test_addcmul_value_1_matches_neuron_eager_exactly(self):
        """Dynamo emits prims.fma(t * t, 1, x) for this call."""
        torch.manual_seed(0)
        x = torch.randn(64, 64).to("neuron")
        t = torch.randn(64, 64).to("neuron")

        def fn(x, t):
            return x.addcmul_(t, t, value=1)

        self._assert_matches_neuron_eager(fn, x, t)

    def test_addcmul_tensor_value_matches_neuron_eager_exactly(self):
        """Dynamo emits prims.fma(t1 * t2, value, x) for a 0-D tensor value.

        Neuron eager addcmul_ multiplies t1 by value first. Thus use the op order of the graph.
        """
        torch.manual_seed(0)
        x = torch.randn(64, 64).to("neuron")
        t1 = torch.randn(64, 64).to("neuron")
        t2 = torch.randn(64, 64).to("neuron")
        value = torch.tensor(-0.37, device="neuron")

        def fn(x, t1, t2, value):
            return x.addcmul_(t1, t2, value=value)

        def eager_fn(x, t1, t2, value):
            return x.add_(t1 * t2 * value)

        self._assert_matches_neuron_eager(fn, x, t1, t2, value, eager_fn=eager_fn)

    @pytest.mark.parametrize("tensor_value", [False, True], ids=["float", "tensor"])
    def test_addcdiv_value_matches_neuron_eager_exactly(self, tensor_value):
        """Dynamo emits prims.fma(t1 / t2, value, x) for a float or a 0-D tensor value.

        Neuron eager addcdiv_ uses a different op order. Thus use the op order of the graph.
        """
        torch.manual_seed(0)
        x = torch.randn(64, 64).to("neuron")
        t1 = torch.randn(64, 64).to("neuron")
        t2 = (torch.rand(64, 64) + 0.5).to("neuron")
        value = torch.tensor(-0.37, device="neuron") if tensor_value else -0.37

        def fn(x, t1, t2, value):
            return x.addcdiv_(t1, t2, value=value)

        def eager_fn(x, t1, t2, value):
            return x.add_(t1 / t2 * value)

        self._assert_matches_neuron_eager(fn, x, t1, t2, value, eager_fn=eager_fn)

    def test_backward_matches_neuron_eager_exactly(self):
        """Compile addcmul_ with a 0-D tensor value in a graph that needs grad.

        The forward graph has prims.fma. The backward graph comes from the addcmul_ derivative
        and has no prims.fma. The loss squares the fma result, so each grad uses it. Also
        compare with CPU addcmul_, at a tolerance for the different rounding.
        """
        torch.manual_seed(0)
        inputs = [torch.randn(64, 64) for _ in range(3)]

        def fn(x, t1, t2, value):
            y = x * 2
            y.addcmul_(t1, t2, value=value)
            return (y * y).sum()

        def eager_fn(x, t1, t2, value):
            y = x * 2 + t1 * t2 * value
            return (y * y).sum()

        def grads(f, device):
            leaves = [t.to(device).detach().requires_grad_() for t in inputs]
            f(*leaves, torch.tensor(-0.37, device=device)).backward()
            return [t.grad.cpu() for t in leaves]

        cpu_grads = grads(fn, "cpu")
        eager_grads = grads(eager_fn, "neuron")
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        compiled_grads = grads(compiled, "neuron")

        for grad, eager_grad, cpu_grad in zip(compiled_grads, eager_grads, cpu_grads, strict=True):
            torch.testing.assert_close(grad, eager_grad, rtol=0, atol=0)
            torch.testing.assert_close(grad, cpu_grad, rtol=1e-5, atol=1e-5)

    def test_direct_fma_matches_cpu(self):
        """Compile a direct prims.fma call. Other torch decompositions can also emit it."""
        torch.manual_seed(0)
        a = torch.randn(16, 16)
        b = torch.randn(16, 16)
        c = torch.randn(16, 16)

        def fn(x, y, z):
            return torch.ops.prims.fma.default(x, y, z)

        with torch.no_grad():
            cpu_out = fn(a, b, c)
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            neuron_out = compiled(a.to("neuron"), b.to("neuron"), c.to("neuron"))

        torch.testing.assert_close(neuron_out.cpu(), cpu_out, rtol=1e-6, atol=1e-6)

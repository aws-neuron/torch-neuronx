"""E2E tests for avg_pool3d with divisor_override under torch.compile.

The torch-mlir avg_pool3d lowering ignores divisor_override.
"""

import contextlib

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

GEOMETRY = pytest.mark.parametrize(
    "kernel,stride,padding,ceil_mode",
    [
        (2, None, 0, False),
        (3, 1, 1, False),
        (3, 2, 1, True),
        ((2, 3, 2), (1, 2, 2), (1, 1, 0), False),
        ((2, 3, 2), (1, 2, 2), (1, 1, 0), True),
    ],
)


@pytest.fixture(autouse=True)
def _flush_async_errors():
    yield
    # An xfail compile error reports asynchronously. Flush it so it does not fail the next test.
    with contextlib.suppress(RuntimeError):
        torch.neuron.synchronize()


def _pool(kernel, stride, padding, ceil_mode, divisor=5):
    def fn(x):
        return F.avg_pool3d(x, kernel, stride, padding, ceil_mode, divisor_override=divisor)

    return fn


def _reference(fn, x):
    # The CPU has no 16-bit avg_pool3d kernel. Compute in float32 and round once.
    return fn(x.float()).to(x.dtype) if x.dtype in (torch.float16, torch.bfloat16) else fn(x)


def _compiled(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)


@GEOMETRY
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(2, 3, 5, 6, 7), (3, 5, 6, 7)], ids=["batched", "unbatched"])
def test_forward(request, shape, dtype, kernel, stride, padding, ceil_mode):
    if len(shape) == 4 and dtype != torch.float32 and kernel == (2, 3, 2) and not ceil_mode:
        # F.avg_pool3d(x.float(), ...) on this 16-bit 4-D input fails the same way on main.
        reason = "neuronx-cc NCC_IBCG901 for a float32 convert before this reduce_window"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=False))
    fn = _pool(kernel, stride, padding, ceil_mode)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, dtype=dtype, generator=g)
    got = _compiled(fn)(x.to("neuron"))
    torch.testing.assert_close(got.cpu(), _reference(fn, x))


@GEOMETRY
def test_forward_int64(kernel, stride, padding, ceil_mode):
    # The CPU truncates the integer quotient.
    fn = _pool(kernel, stride, padding, ceil_mode, divisor=3)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-50, 50, (2, 3, 5, 6, 7), generator=g)
    got = _compiled(fn)(x.to("neuron"))
    torch.testing.assert_close(got.cpu(), fn(x))


# The backward pass in ceil mode is covered by test_avg_pool3d_backward_decomposition_e2e.py.
@pytest.mark.parametrize(
    "kernel,stride,padding,ceil_mode",
    [(2, None, 0, False), (3, 1, 1, False), ((2, 3, 2), (1, 2, 2), (1, 1, 0), False)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward(dtype, kernel, stride, padding, ceil_mode):
    fn = _pool(kernel, stride, padding, ceil_mode)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(2, 3, 5, 6, 7, dtype=dtype, generator=g)

    def grad(f, x0):
        x = x0.clone().requires_grad_()
        out = f(x)
        weight = torch.linspace(0.5, 1.5, out.numel(), device=x.device).view(out.shape)
        (out.float() * weight).sum().backward()
        return x.grad.cpu()

    want = grad(fn, x0.float()).to(dtype)
    torch.testing.assert_close(grad(_compiled(fn), x0.to("neuron")), want)

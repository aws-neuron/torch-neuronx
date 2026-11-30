"""Tests for the nki_kernels::linear_scan op."""

import sys
import types

import pytest
import torch

from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops
from torch_neuronx.python_ops.nki_kernels.linear_scan import (
    TILE_ELEMENTS,
    linear_scan,
    patch_mambapy_pscan,
    pscan,
)

# The ops that the Neuron op tracking records for an eager NKI kernel call and for a graph
# from torch.compile.
NKI_CALL_OP = "neuron::nki_call"
COMPILED_GRAPH_OP = "model_default"

DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def _reference(a, x, reverse):
    """float64 recurrence on CPU."""
    a, x = a.double().cpu(), x.double().cpu()
    y = torch.zeros_like(x)
    state = torch.zeros_like(x[..., 0, :])
    steps = range(x.shape[-2] - 1, -1, -1) if reverse else range(x.shape[-2])
    for t in steps:
        state = a[..., t, :] * state + x[..., t, :]
        y[..., t, :] = state
    return y


def _inputs(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.exp(-torch.rand(shape, generator=g)).to(dtype)
    x = torch.randn(shape, generator=g).to(dtype)
    return a, x


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4, 16, 2),  # one row block, one time tile
        (1, 130, 1030, 16),  # two row blocks, a partial last time tile
        (2, 3, 8, 4),
    ],
)
def test_forward_matches_reference(shape, reverse, dtype):
    a, x = _inputs(shape, dtype)
    with track_neuron_ops():
        y = linear_scan(a.to("neuron"), x.to("neuron"), reverse=reverse)
        assert_op_runs_on_neuron(NKI_CALL_OP)
    torch.testing.assert_close(y.cpu(), _reference(a, x, reverse).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reverse", [False, True])
def test_backward_matches_reference(reverse, dtype):
    a, x = _inputs((1, 8, 64, 4), dtype)
    grad = torch.randn(a.shape, generator=torch.Generator().manual_seed(1)).to(dtype)

    # The reference is the CPU kernel in the same dtype. test_cpu_kernel_and_autograd checks it
    # against float64. grad_a multiplies two values rounded to dtype, so in float16 it can be
    # more than 1 ulp from a float64 reference.
    a_ref = a.clone().requires_grad_()
    x_ref = x.clone().requires_grad_()
    y_ref = linear_scan(a_ref, x_ref, reverse=reverse)
    ga_ref, gx_ref = torch.autograd.grad(y_ref, (a_ref, x_ref), grad)

    a_n = a.to("neuron").requires_grad_()
    x_n = x.to("neuron").requires_grad_()
    with track_neuron_ops():
        y = linear_scan(a_n, x_n, reverse=reverse)
        ga, gx = torch.autograd.grad(y, (a_n, x_n), grad.to("neuron"))
        assert_op_runs_on_neuron(NKI_CALL_OP)
    torch.testing.assert_close(ga.cpu(), ga_ref)
    torch.testing.assert_close(gx.cpu(), gx_ref)


def _check_compiled_grads(fn, a, x):
    """Run fn under torch.compile on Neuron, and compare the grads with the float64 reference."""
    a_n = a.to("neuron").requires_grad_()
    x_n = x.to("neuron").requires_grad_()
    torch._dynamo.reset()
    with track_neuron_ops():
        torch.compile(fn, backend="neuron", fullgraph=True)(a_n, x_n).backward()
        assert_op_runs_on_neuron(COMPILED_GRAPH_OP)

    a_ref = a.double().requires_grad_()
    x_ref = x.double().requires_grad_()
    _reference(a_ref, x_ref, False).square().sum().backward()
    torch.testing.assert_close(a_n.grad.cpu(), a_ref.grad.to(a.dtype))
    torch.testing.assert_close(x_n.grad.cpu(), x_ref.grad.to(x.dtype))


def test_compile_forward_backward():
    a, x = _inputs((1, 8, 64, 4), torch.float32)
    _check_compiled_grads(lambda a, x: linear_scan(a, x).square().sum(), a, x)


@pytest.mark.parametrize("reverse", [False, True])
def test_cpu_kernel_and_autograd(reverse):
    a, x = _inputs((2, 3, 7, 4), torch.float64)
    a.requires_grad_()
    x.requires_grad_()
    torch.testing.assert_close(linear_scan(a, x, reverse=reverse), _reference(a, x, reverse))
    assert torch.autograd.gradcheck(lambda a, x: linear_scan(a, x, reverse=reverse), (a, x))
    assert torch.autograd.gradgradcheck(lambda a, x: linear_scan(a, x, reverse=reverse), (a, x))


def test_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="one shape and dtype"):
        linear_scan(torch.ones(2, 3), torch.ones(2, 4))


def test_rejects_too_large_state_dim():
    with pytest.raises(ValueError, match="at most"):
        linear_scan(torch.ones(1, 2, TILE_ELEMENTS + 1), torch.ones(1, 2, TILE_ELEMENTS + 1))


@pytest.fixture
def stub_mambapy(monkeypatch):
    """A stand-in for the mambapy.pscan module, so that the patch tests run without mambapy.

    Its pscan is the float64 reference in the mambapy layout [B, T, D, N], and it counts its calls.
    """
    pkg = types.ModuleType("mambapy")
    mod = types.ModuleType("mambapy.pscan")
    mod.calls = 0

    def stub_pscan(A, X):  # noqa: N803
        mod.calls += 1
        return _reference(A.transpose(1, 2), X.transpose(1, 2), False).transpose(1, 2)

    mod.pscan = stub_pscan
    pkg.pscan = mod
    monkeypatch.setitem(sys.modules, "mambapy", pkg)
    monkeypatch.setitem(sys.modules, "mambapy.pscan", mod)
    return mod


@pytest.fixture
def patched_pscan(stub_mambapy):
    """The stub mambapy.pscan with patch_mambapy_pscan applied."""
    patch_mambapy_pscan()
    return stub_mambapy


def test_pscan_matches_mambapy():
    pscan_mod = pytest.importorskip("mambapy.pscan")
    a, x = _inputs((2, 16, 3, 4), torch.float64)  # [B, T, D, N]
    torch.testing.assert_close(pscan(a, x), pscan_mod.pscan(a, x))


def test_patch_keeps_other_devices_and_is_idempotent(patched_pscan):
    patched = patched_pscan.pscan
    patch_mambapy_pscan()
    assert patched_pscan.pscan is patched
    a, x = _inputs((1, 8, 2, 4), torch.float64)
    torch.testing.assert_close(patched_pscan.pscan(a, x), pscan(a, x))
    assert patched_pscan.calls == 1


def test_patched_mambapy_pscan_compiles_with_the_neuron_backend(patched_pscan):
    a, x = _inputs((1, 8, 64, 4), torch.float32)  # [B, D, T, N]

    def fn(a, x):
        return patched_pscan.pscan(a.transpose(1, 2), x.transpose(1, 2)).square().sum()

    _check_compiled_grads(fn, a, x)
    assert patched_pscan.calls == 0

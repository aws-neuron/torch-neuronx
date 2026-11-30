"""Check SAC storage, dispatch mode isolation and gradients across kernel caches."""

import pytest
import torch
import torch.fx.traceback as fx_traceback
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

import torch_neuronx
from torch_neuronx.python_ops.compilation import hlo_cache
from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


@pytest.fixture(autouse=True)
def _isolate_trace_state(monkeypatch):
    saved_meta = dict(fx_traceback.current_meta)
    monkeypatch.setattr(hlo_cache, "get", lambda key: None)
    monkeypatch.setattr(hlo_cache, "cache_enabled", lambda **kwargs: False)
    try:
        yield
    finally:
        fx_traceback.current_meta = saved_meta


def _sac_policy(ctx, func, *args, **kwargs):
    if func is torch.ops.aten.mm.default:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def test_hlo_generation_leaves_sac_state_unchanged():
    kernel = TorchMlirKernel(torch.mm, "aten::mm")
    x = torch.ones(8, 8, device="neuron")
    forward, _ = create_selective_checkpoint_contexts(_sac_policy)
    saved_meta = dict(fx_traceback.current_meta)

    with forward:
        result = kernel._generate_hlo((x, x), {})

    assert result.hlo_bytes
    assert not forward.storage
    assert not forward.func_counter
    assert fx_traceback.current_meta == saved_meta


@pytest.mark.parametrize("warm_cache", [False, True], ids=["cold", "warm"])
def test_sac_kernel_cache_preserves_outputs_and_gradients(monkeypatch, warm_cache):
    kernel = TorchMlirKernel(torch.mm, "aten::mm")
    generate_hlo = kernel._generate_hlo
    compilations = []

    def count_compilation(*args, **kwargs):
        compilations.append(1)
        return generate_hlo(*args, **kwargs)

    monkeypatch.setattr(kernel, "_generate_hlo", count_compilation)

    def compute(a, b):
        # Equal shapes and different values expose incorrect SAC cache entries.
        return (a @ b).sin() + (a @ (b * 2)).cos()

    def block(a, b):
        kernel._infer_output_dtypes_impl(a, b)
        kernel._get_or_compile_hlo((a, b), {})
        return compute(a, b)

    x_cpu = torch.linspace(-0.4, 0.6, 64).reshape(8, 8).requires_grad_()
    w_cpu = torch.linspace(-0.3, 0.2, 64).reshape(8, 8).requires_grad_()
    expected = compute(x_cpu, w_cpu)
    expected.sum().backward()
    x = x_cpu.detach().to("neuron").requires_grad_()
    w = w_cpu.detach().to("neuron").requires_grad_()

    if warm_cache:
        kernel._infer_output_dtypes_impl(x, w)
        kernel._get_or_compile_hlo((x, w), {})
    assert len(compilations) == int(warm_cache)

    actual = checkpoint(
        block,
        x,
        w,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    actual.sum().backward()

    assert len(compilations) == 1
    assert x.grad is not None
    assert w.grad is not None
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w.grad.cpu(), w_cpu.grad, rtol=1e-4, atol=1e-5)


class _RecordingMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen.append(func)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("warm_cache", [False, True], ids=["cold", "warm"])
def test_contiguous_shows_a_dispatch_mode_one_op(monkeypatch, warm_cache):
    # The C++ contiguous path must not leak its internal ops to a dispatch mode.
    # The C++ dispatch cache cannot be cleared, so each case uses a shape that no
    # other test in this file uses. The compile count proves the cache state.
    compile_hlo = TorchMlirKernel._get_or_compile_hlo
    compilations = []

    def count_compilation(self, *args, **kwargs):
        if self.op_name == "aten::contiguous":
            compilations.append(1)
        return compile_hlo(self, *args, **kwargs)

    monkeypatch.setattr(TorchMlirKernel, "_get_or_compile_hlo", count_compilation)
    rows = 31 if warm_cache else 23
    x = torch.randn(2, 3, rows, 64, device="neuron").transpose(1, 2)
    if warm_cache:
        x.contiguous()
    compilations.clear()

    with _RecordingMode() as mode:
        out = x.contiguous()

    assert bool(compilations) != warm_cache
    assert mode.seen == [torch.ops.aten.contiguous.default]
    assert out.is_contiguous()
    torch.testing.assert_close(out.cpu(), x.cpu().contiguous())


def test_contiguous_hides_from_a_disabled_dispatch_mode():
    x = torch.randn(2, 3, 29, 64, device="neuron").transpose(1, 2)

    with _RecordingMode() as mode, torch._C._DisableTorchDispatch():
        out = x.contiguous()

    assert mode.seen == []
    torch.testing.assert_close(out.cpu(), x.cpu().contiguous())


@pytest.mark.parametrize("requires_grad", [False, True], ids=["no_grad", "grad"])
def test_cross_entropy_shows_a_dispatch_mode_one_op(requires_grad):
    logits = torch.randn(8, 32, device="neuron", requires_grad=requires_grad)
    target = torch.randint(0, 32, (8,), device="neuron")

    with _RecordingMode() as mode:
        loss = torch.nn.functional.cross_entropy(logits, target)

    assert mode.seen == [torch.ops.aten.cross_entropy_loss.default]
    expected = torch.nn.functional.cross_entropy(logits.detach().cpu(), target.cpu())
    torch.testing.assert_close(loss.cpu(), expected, rtol=1e-4, atol=1e-5)


def test_sac_saves_contiguous_output():
    def policy(ctx, func, *args, **kwargs):
        if func is torch.ops.aten.contiguous.default:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def block(a):
        return a.transpose(1, 2).contiguous().sin()

    x_cpu = torch.randn(2, 3, 29, 64, requires_grad=True)
    block(x_cpu).sum().backward()
    x = x_cpu.detach().to("neuron").requires_grad_()

    actual = checkpoint(
        block,
        x,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(policy),
    )
    actual.sum().backward()

    torch.testing.assert_close(actual.cpu(), block(x_cpu).detach(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-5)


def test_sac_recomputes_contiguous_after_a_forward_cpu_fallback(monkeypatch):
    # The forward contiguous lowering fails and falls back to CPU. The recompute
    # runs on device. SAC must see the same op list on both paths.
    torch_neuronx.clear_op_tracking()
    compile_hlo = TorchMlirKernel._get_or_compile_hlo
    failures = []

    def fail_once(self, *args, **kwargs):
        if self.op_name == "aten::contiguous" and not failures:
            failures.append(1)
            raise RuntimeError("simulated cold-cache compile failure")
        return compile_hlo(self, *args, **kwargs)

    monkeypatch.setattr(TorchMlirKernel, "_get_or_compile_hlo", fail_once)

    def block(a, b, t):
        y = a.transpose(1, 2).contiguous()
        logits = (y.reshape(-1, y.shape[-1]) @ b).sin()
        return torch.nn.functional.cross_entropy(logits, t)

    x_cpu = torch.randn(2, 3, 37, 64, requires_grad=True)
    w_cpu = torch.randn(64, 16, requires_grad=True)
    t_cpu = torch.randint(0, 16, (2 * 37 * 3,))
    expected = block(x_cpu, w_cpu, t_cpu)
    expected.backward()
    x = x_cpu.detach().to("neuron").requires_grad_()
    w = w_cpu.detach().to("neuron").requires_grad_()

    actual = checkpoint(
        block,
        x,
        w,
        t_cpu.to("neuron"),
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy),
    )
    actual.backward()

    assert failures, "the forward did not take the CPU fallback"
    assert "aten::contiguous" in torch_neuronx.get_fallback_ops()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w.grad.cpu(), w_cpu.grad, rtol=1e-4, atol=1e-4)

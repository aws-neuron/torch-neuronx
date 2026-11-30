"""Run every lowering-contract sample in eager and in compile, and compare with CPU.

This is the shared test of the contract in op_contract.py. It follows the OpInfo
cross-backend pattern (``test_torchinductor_opinfo.py``): one sample set, two
execution paths, one CPU reference. A new contract entry needs samples in
``op_contract_samples.py``. In eager, a ``FALLBACK`` sample must still run its
``eager_cpu_ops`` on CPU; otherwise eager lowers the op natively and the route is stale.
"""

import pytest
import torch

import torch_neuronx
from tests.neuron_dynamo_backend.op_contract_samples import (
    ACCURACY_RTOL,
    ACCURACY_SAMPLES,
    DECOMPOSITION_SAMPLES,
    ERROR_SAMPLES,
    GRAPH_RULE_SAMPLES,
    SAMPLES,
    compile_error_types,
)
from torch_neuronx.neuron_dynamo_backend import op_contract

CASES = [(name, i, s) for name, samples in SAMPLES.items() for i, s in enumerate(samples)]
CASES += [
    (name, i, s)
    for table in (GRAPH_RULE_SAMPLES, DECOMPOSITION_SAMPLES)
    for name, samples in table.items()
    for i, s in enumerate(samples)
]
EAGER_CPU_OPS = {c.name: c.eager_cpu_ops for c in op_contract.fallback_contracts()}


def _flat(out):
    return list(out) if isinstance(out, tuple | list) else [out]


def _assert_matches_cpu(got, ref):
    for g, r in zip(_flat(got), _flat(ref), strict=True):
        g = g.cpu()
        assert g.shape == r.shape and g.dtype == r.dtype
        if r.is_floating_point() or r.is_complex():
            torch.testing.assert_close(g, r, rtol=1e-5, atol=1e-5, equal_nan=True)
            if r.is_floating_point():  # the sign of a zero, which assert_close ignores
                zero = r == 0
                assert torch.equal(g[zero].signbit(), r[zero].signbit())
        else:
            assert torch.equal(g, r)


@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("name,index,sample", CASES, ids=[f"{n}-{i}" for n, i, _ in CASES])
def test_contract_sample_matches_cpu(name, index, sample, mode):
    fn, args = sample
    ref = fn(*args)
    torch._dynamo.reset()
    run = torch.compile(fn, backend="neuron", dynamic=False) if mode == "compile" else fn
    inputs = [a.to("neuron") for a in args]
    torch_neuronx.clear_op_tracking()
    _assert_matches_cpu(run(*inputs), ref)
    if mode == "eager" and name in EAGER_CPU_OPS:
        on_cpu = {str(op).split(".")[0] for op in torch_neuronx.get_fallback_ops()}
        native = sorted(set(EAGER_CPU_OPS[name]) - on_cpu)
        assert not native, f"eager now lowers {native} natively; drop the {name} route"


def _run(fn, mode):
    torch._dynamo.reset()
    return torch.compile(fn, backend="neuron", dynamic=False) if mode == "compile" else fn


ACCURACY_CASES = [
    (name, i, s) for name, samples in ACCURACY_SAMPLES.items() for i, s in enumerate(samples)
]


@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize(
    "name,index,sample", ACCURACY_CASES, ids=[f"{n}-{i}" for n, i, _ in ACCURACY_CASES]
)
def test_accuracy_sample_matches_float64(name, index, sample, mode):
    """Within ACCURACY_RTOL of the float64 result, a tighter bound than the parity test."""
    fn, args = sample
    exact = fn(*[a.double() for a in args])
    got = _run(fn, mode)(*[a.to("neuron") for a in args]).cpu()
    assert got.dtype == fn(*args).dtype
    torch.testing.assert_close(got.double(), exact, rtol=ACCURACY_RTOL, atol=0)


def _chain(exc):
    while exc is not None:
        yield exc
        exc = exc.__cause__ or exc.__context__


# (name, index, mode): calls where a path does not raise the ATen error.
_ERROR_XFAIL = {
    ("mean", 1, "eager"): "eager torch_mean returns an integer rank-0 input for a dim",
}
ERROR_CASES = [
    pytest.param(
        s,
        mode,
        id=f"{name}-{i}-{mode}",
        marks=pytest.mark.xfail(strict=True, reason=_ERROR_XFAIL[name, i, mode])
        if (name, i, mode) in _ERROR_XFAIL
        else (),
    )
    for name, samples in ERROR_SAMPLES.items()
    for i, s in enumerate(samples)
    for mode in ("eager", "compile")
]


@pytest.mark.parametrize("sample,mode", ERROR_CASES)
def test_error_sample_raises_like_cpu(sample, mode):
    """The ATen error type, with the start of its message. Dynamo reports an error of a
    fake-tensor run as ``TorchRuntimeError`` that names the original error."""
    fn, args = sample
    with pytest.raises(Exception) as cpu:
        fn(*args)
    start = str(cpu.value)[:30]
    kinds = (type(cpu.value),)
    if mode == "compile":
        kinds = compile_error_types(fn, args, cpu.value)
    with pytest.raises(Exception) as got:
        out = _run(fn, mode)(*[a.to("neuron") for a in args])
        _flat(out)[0].cpu()
    assert any(
        start in str(e) and any(type(e) is k or f"{k.__name__}(" in str(e) for k in kinds)
        for e in _chain(got.value)
    ), str(got.value)[:500]


_nan_x = torch.tensor([float("nan"), 1.0, -1.0, 0.0, -0.0, 2.0]).reshape(6, 1)
_nan_bound = torch.tensor([0.0, float("nan"), 0.0, -0.0, 0.0, float("inf")])


@pytest.mark.xfail(
    strict=True,
    reason="the device maximum and minimum drop NaN operands; compile does not broadcast a "
    "tensor bound",
)
@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("op", [torch.clamp_min, torch.clamp_max], ids=lambda f: f.__name__)
def test_clamp_with_nan_matches_cpu(op, mode):
    ref = op(_nan_x, _nan_bound)
    _assert_matches_cpu(_run(op, mode)(_nan_x.to("neuron"), _nan_bound.to("neuron")), ref)

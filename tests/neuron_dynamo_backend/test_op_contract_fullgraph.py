"""``fullgraph=True`` policy of the per-op contract (op_contract.FullGraph), on a device.

No graph break is legal under ``fullgraph=True``. A ``FALLBACK`` route then either
raises ``Unsupported`` (``RAISE``: the in-graph lowering is wrong for the covered
calls) or keeps the in-graph lowering and warns (``WARN``: the gap depends on runtime
values). A ``WARN`` route must keep the in-graph result on the benign domain, so the
test checks the values. It must warn on every compile, not once per process.
"""

import warnings

import pytest
import torch

import torch_neuronx
from tests.neuron_dynamo_backend.op_contract_samples import DECOMPOSITION_SAMPLES, SAMPLES
from torch_neuronx.neuron_dynamo_backend import op_contract

_RAISE = [
    (c.name, i, s)
    for c in op_contract.fallback_contracts()
    if c.fullgraph is op_contract.FullGraph.RAISE
    for i, s in enumerate(SAMPLES[c.name])
]


# The WARN warning points at the user call site, so each op is called from a function
# in this file, not passed as a bare builtin.
def _lgamma(x):
    return torch.lgamma(x)


def _erfc(x):
    return torch.erfc(x)


def _digamma(x):
    return torch.digamma(x)


# Benign-domain inputs, with tolerance.
_WARN = [
    ("lgamma", _lgamma, (torch.linspace(0.2, 8.0, 32),), 1e-4),
    ("erfc", _erfc, (torch.linspace(-2.0, 2.0, 32),), 1e-4),
    ("digamma", _digamma, (torch.linspace(0.2, 8.0, 32).bfloat16(),), 1e-2),
    ("digamma", _digamma, (torch.linspace(0.2, 8.0, 32),), 1e-4),
]


def _unsupported(e: BaseException) -> BaseException | None:
    while e is not None:
        if isinstance(e, torch._dynamo.exc.Unsupported):
            return e
        e = e.__cause__ or e.__context__
    return None


@pytest.mark.parametrize("name,index,sample", _RAISE, ids=[f"{n}-{i}" for n, i, _ in _RAISE])
def test_fullgraph_raise_route_raises(name, index, sample):
    fn, args = sample
    torch._dynamo.reset()
    run = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=True)
    with pytest.raises(Exception) as info:
        run(*[a.to("neuron") for a in args])
    error = _unsupported(info.value)
    assert error is not None, repr(info.value)
    text = str(error)
    assert "fullgraph=True allows no graph break" in text, text
    assert "Use fullgraph=False" in text, text


@pytest.mark.parametrize(
    "name,fn,args,tol", _WARN, ids=[f"{w[0]}-{w[2][0].dtype}".replace("torch.", "") for w in _WARN]
)
def test_fullgraph_warn_route_warns_per_compile_and_keeps_values(name, fn, args, tol):
    ref = fn(*args)
    for _ in range(2):  # a fresh compile warns again
        torch._dynamo.reset()
        run = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            got = run(*[a.to("neuron") for a in args]).cpu()
        ours = [w for w in caught if "fullgraph=True keeps" in str(w.message)]
        assert ours, name
        # The warning points at the user call site, not at graph_break_ops.py.
        assert all(w.filename == __file__ for w in ours), [w.filename for w in ours]
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("index", range(len(DECOMPOSITION_SAMPLES["nan_to_num"])))
def test_fullgraph_integer_nan_to_num_is_exact_in_graph(index):
    # int8 to int32, uint8 and bool: a copy in the graph; the route does not apply and
    # no op runs on CPU.
    fn, args = DECOMPOSITION_SAMPLES["nan_to_num"][index]
    torch._dynamo.reset()
    run = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=True)
    torch_neuronx.clear_op_tracking()
    got = run(*[a.to("neuron") for a in args]).cpu()
    assert not torch_neuronx.get_fallback_ops()
    assert torch.equal(got, fn(*args))

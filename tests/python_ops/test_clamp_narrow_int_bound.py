"""A clamp of an int8, uint8 or int16 input gives ATen's values for an integer bound.

ATen converts each operand to the result dtype before it compares, so ``clamp_min(uint8 x, -1)``
is 255 everywhere. The C++ dispatcher widens a narrow integer input to int32 and passes a Python
bound as a 0-d int32 tensor before it lowers the op. These checks run the registered
implementations with those arguments, on CPU tensors, so they need no Neuron device.
"""

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import force_cold_hlo_cache
from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel
from torch_neuronx.python_ops.torch_mlir.operation_registry import logical_args
from torch_neuronx.python_ops.torch_mlir.registry import get_torch_mlir_function

_NARROW = (torch.int8, torch.uint8, torch.int16)

_X = {
    torch.uint8: torch.tensor([0, 3, 1, 0, 200, 255], dtype=torch.uint8),
    torch.int8: torch.tensor([0, 3, -1, -100, 100, 127], dtype=torch.int8),
    torch.int16: torch.tensor([0, 3, -5, -30000, 30000, 7], dtype=torch.int16),
}

# (name, bounds) in the schema's positional order after self. A tensor bound is a CPU 0-d
# tensor unless it has a shape.
_CASES = [
    ("clamp_max", (-1,)),
    ("clamp_min", (-1,)),
    ("clamp", (-1, 2)),
    ("clamp", (None, -1)),
    ("clamp", (-1, None)),
    ("clamp_min", (-255,)),
    ("clamp_max", (255,)),
    ("clamp_min", (2,)),
    ("clamp_max", (True,)),
    ("clamp_max.Tensor", (torch.tensor(-1),)),
    ("clamp_max.Tensor", (torch.tensor(300),)),
    ("clamp_min.Tensor", (torch.tensor(200),)),
    ("clamp_min.Tensor", (torch.tensor(40000),)),
    ("clamp.Tensor", (torch.tensor(-1), torch.tensor(2))),
    ("clamp.Tensor", (torch.tensor(-1, dtype=torch.int8), torch.tensor(2, dtype=torch.int8))),
    ("clamp.Tensor", (torch.tensor([-1, 0, 1, 2, 3, 4], dtype=torch.int8), None)),
    ("clamp.Tensor", (torch.tensor(True), None)),
    ("clamp_min", (2.5,)),
]


def _ids():
    return [f"{name}{bounds}".replace(" ", "") for name, bounds in _CASES]


def _op(name):
    base, _, overload = name.partition(".")
    return getattr(getattr(torch.ops.aten, base), overload or "default")


def _dispatcher_arg(value):
    """Return ``value`` as the C++ dispatcher hands it to the lowering."""
    if isinstance(value, torch.Tensor) and value.dtype in _NARROW:
        return value.to(torch.int32)
    if isinstance(value, int) and not isinstance(value, bool):
        return torch.tensor(value, dtype=torch.int32)
    if isinstance(value, bool):
        return torch.tensor(value)
    if isinstance(value, float):
        return torch.tensor(value, dtype=torch.float32)
    return value


def _aten(name, x, bounds):
    return _op(name)(x.clone(), *bounds)


def _neuron_lowering(name, x, bounds):
    """Run the registered implementation as the lowering traces it."""
    record = get_torch_mlir_function(f"aten::{name}")
    caller = (x, *bounds)
    with logical_args(caller):
        return record["torch_fn"](*[_dispatcher_arg(a) for a in caller])


@pytest.mark.parametrize("dtype", _NARROW, ids=str)
@pytest.mark.parametrize(("name", "bounds"), _CASES, ids=_ids())
def test_clamp_with_the_dispatcher_args_matches_aten(name, bounds, dtype):
    x = _X[dtype]
    try:
        expected = _aten(name, x, bounds)
    except RuntimeError:
        pytest.skip("ATen rejects the call; the dispatcher validation covers it")
    result = _neuron_lowering(name, x, bounds)
    # The dispatcher casts the result to the dtype that the caller's arguments infer.
    assert result.to(expected.dtype).tolist() == expected.tolist()


@pytest.mark.parametrize(("name", "bounds"), _CASES, ids=_ids())
def test_clamp_on_the_caller_args_matches_aten(name, bounds):
    # The dtype inference runs the implementation on the caller's arguments.
    x = _X[torch.uint8]
    try:
        expected = _aten(name, x, bounds)
    except RuntimeError:
        pytest.skip("ATen rejects the call")
    record = get_torch_mlir_function(f"aten::{name}")
    result = record["torch_fn"](x, *bounds)
    assert result.dtype == expected.dtype
    assert result.tolist() == expected.tolist()
    meta = record["torch_fn"](
        x.to("meta"), *[b.to("meta") if isinstance(b, torch.Tensor) else b for b in bounds]
    )
    assert meta.dtype == expected.dtype


@pytest.mark.parametrize(
    ("name", "bound"), [("clamp_max", 300), ("clamp_min", -300), ("clamp_max", 256)]
)
def test_out_of_range_python_bound_is_not_converted(name, bound):
    # c10 converts a Python bound to uint8 only when |bound| <= 255 and raises otherwise. The
    # dispatcher does not check the bound value, so the comparison keeps the bound as it is.
    x = _X[torch.uint8]
    with pytest.raises(RuntimeError):
        _aten(name, x, (bound,))
    expected = _op(name)(x.to(torch.int32), bound).to(torch.uint8).tolist()
    assert _neuron_lowering(name, x, (bound,)).to(torch.uint8).tolist() == expected
    record = get_torch_mlir_function(f"aten::{name}")
    assert record["torch_fn"](x, bound).tolist() == expected


def test_clamp_out_with_the_dispatcher_args_matches_aten():
    x = _X[torch.uint8]
    expected = torch.clamp(x, -1, 2, out=torch.empty_like(x))
    record = get_torch_mlir_function("aten::clamp.out")
    with logical_args((x, -1, 2)):
        result = record["torch_fn"](x.to(torch.int32), *map(_dispatcher_arg, (-1, 2)))
    assert result.to(torch.uint8).tolist() == expected.tolist()


@pytest.mark.parametrize(
    ("name", "bounds"),
    [("clamp_min", (-1,)), ("clamp_max", (-1,)), ("clamp", (-1, 2))],
)
def test_lowered_clamp_graph_matches_aten(monkeypatch, name, bounds):
    """The graph that TorchMlirKernel.lower traces gives ATen's values on the widened inputs."""
    force_cold_hlo_cache(monkeypatch)
    graphs = []
    generate = TorchMlirKernel._generate_fx_graph

    def record(self, *args, **kwargs):
        graphs.append(generate(self, *args, **kwargs))
        return graphs[-1]

    monkeypatch.setattr(TorchMlirKernel, "_generate_fx_graph", record)
    x = _X[torch.uint8]
    expected = _op(name)(x.clone(), *bounds)
    kernel = TorchMlirKernel(
        torch_fn=get_torch_mlir_function(f"aten::{name}")["torch_fn"],
        op_name=f"aten::{name}",
        output_params=None,
        static_argnums=None,
        static_argnames=None,
    )
    widened = [x.to(torch.int32), *map(_dispatcher_arg, bounds)]
    result = kernel.lower(*widened, original_args=(x, *bounds), original_kwargs={})
    assert result.inferred_output_dtypes == [torch.uint8]
    assert len(graphs) == 1
    (output,) = graphs[0](*widened)
    assert output.to(torch.uint8).tolist() == expected.tolist()

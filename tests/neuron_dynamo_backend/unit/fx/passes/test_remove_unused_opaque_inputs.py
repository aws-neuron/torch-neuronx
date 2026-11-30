"""Unit tests for the RemoveUnusedOpaqueInputs FX pass."""

from unittest.mock import MagicMock

import torch
import torch.fx as fx
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental._backward_state import BackwardState

from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import (
    MutationKind,
    apply_input_mutations,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPassState
from torch_neuronx.neuron_dynamo_backend.fx.passes.remove_unused_opaque_inputs import (
    RemoveUnusedOpaqueInputs,
)


def _make_state():
    return NeuronFXPassState(job=MagicMock(), model_name="test", dumping_enabled=False)


def _make_fso():
    obj = MagicMock()
    fso = FakeScriptObject.__new__(FakeScriptObject)
    object.__setattr__(fso, "wrapped_obj", obj)
    object.__setattr__(fso, "script_class_name", "SomeClass")
    object.__setattr__(fso, "real_obj", obj)
    return fso


def _build_graph(vals, used):
    """Build a graph with one placeholder for each value. Sum the used placeholders."""
    graph = fx.Graph()
    placeholders = []
    for i, val in enumerate(vals):
        p = graph.placeholder(f"arg_{i}")
        p.meta["val"] = val
        placeholders.append(p)
    result = placeholders[used[0]]
    for i in used[1:]:
        result = graph.call_function(torch.ops.aten.add.Tensor, (result, placeholders[i]))
    graph.output((result,))
    return fx.GraphModule(torch.nn.Module(), graph)


class TestRemoveUnusedOpaqueInputs:
    def test_unused_backward_state_and_script_object_removed(self):
        vals = [torch.randn(2), BackwardState(), torch.randn(2), _make_fso()]
        gm = _build_graph(vals, used=[0, 2])
        state = _make_state()

        result = RemoveUnusedOpaqueInputs(state).call(gm)

        assert result.modified
        placeholders = [n for n in result.graph_module.graph.nodes if n.op == "placeholder"]
        assert [p.name for p in placeholders] == ["arg_0", "arg_2"]
        (mutation,) = state.pass_mutations[0].input_mutations
        assert mutation.kind == MutationKind.REMOVE
        assert mutation.indices == [1, 3]

    def test_runtime_inputs_match_graph_after_pass(self):
        vals = [torch.randn(2), BackwardState(), torch.randn(2)]
        gm = _build_graph(vals, used=[0, 2])
        state = _make_state()
        result = RemoveUnusedOpaqueInputs(state).call(gm)

        a, b = torch.randn(2), torch.randn(2)
        inputs = apply_input_mutations([a, BackwardState(), b], state.pass_mutations, "cpu")
        (out,) = result.graph_module(*inputs)
        torch.testing.assert_close(out, a + b)

    def test_used_opaque_input_kept(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.randn(2)
        obj = graph.placeholder("obj")
        obj.meta["val"] = _make_fso()
        graph.output((x, obj))
        gm = fx.GraphModule(torch.nn.Module(), graph)
        state = _make_state()

        result = RemoveUnusedOpaqueInputs(state).call(gm)

        assert not result.modified
        assert state.pass_mutations == []

    def test_unused_tensor_input_kept(self):
        gm = _build_graph([torch.randn(2), torch.randn(2)], used=[0])
        state = _make_state()

        result = RemoveUnusedOpaqueInputs(state).call(gm)

        assert not result.modified
        assert state.pass_mutations == []

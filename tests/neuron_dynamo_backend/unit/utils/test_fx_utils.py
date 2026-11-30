"""Unit tests for `torch_neuronx.neuron_dynamo_backend.utils.fx_utils`."""

import torch
import torch.fx as fx
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._python_dispatch import _get_current_dispatch_mode

from torch_neuronx.neuron_dynamo_backend.utils.fx_utils import (
    _add_metadata_to_node,
    replace_device_with_cpu,
)


class TestReplaceDeviceWithCpu:
    """Tests for `replace_device_with_cpu`."""

    def test_call_function_kwarg_rewritten(self):
        """A `call_function` node with `device=<non-cpu>` kwarg gets rewritten to cpu."""
        graph = fx.Graph()
        b = graph.placeholder("b")
        new_ones = graph.call_function(
            torch.ops.aten.new_ones.default,
            args=(b, []),
            kwargs={
                "dtype": torch.bool,
                "device": torch.device("neuron"),
                "pin_memory": False,
            },
        )
        graph.output(new_ones)
        gm = fx.GraphModule(torch.nn.Module(), graph)

        new_gm = replace_device_with_cpu(gm)

        rewritten = next(n for n in new_gm.graph.nodes if n.op == "call_function")
        assert rewritten.kwargs["device"] == torch.device("cpu")

    def test_call_method_kwarg_rewritten(self):
        """A `call_method` node with `device=<non-cpu>` kwarg gets rewritten to cpu."""

        class M(torch.nn.Module):
            def forward(self, b):
                return b.new_ones(size=(), dtype=torch.bool, device=torch.device("neuron"))

        gm = fx.symbolic_trace(M())
        # Sanity: ensure the tracer produced a call_method node (not constant-folded).
        assert any(n.op == "call_method" for n in gm.graph.nodes)

        new_gm = replace_device_with_cpu(gm)

        rewritten = next(n for n in new_gm.graph.nodes if n.op == "call_method")
        assert rewritten.kwargs["device"] == torch.device("cpu")

    def test_original_gm_not_mutated(self):
        """`replace_device_with_cpu` must not mutate the input graph module."""
        graph = fx.Graph()
        b = graph.placeholder("b")
        new_ones = graph.call_function(
            torch.ops.aten.new_ones.default,
            args=(b, []),
            kwargs={"dtype": torch.bool, "device": torch.device("neuron"), "pin_memory": False},
        )
        graph.output(new_ones)
        gm = fx.GraphModule(torch.nn.Module(), graph)

        replace_device_with_cpu(gm)

        original_node = next(n for n in gm.graph.nodes if n.op == "call_function")
        assert original_node.kwargs["device"] == torch.device("neuron")

    def test_string_device_kwarg_rewritten(self):
        """Bare string device kwargs (e.g. `device="neuron"`) must also be
        rewritten to `torch.device("cpu")`.
        """
        graph = fx.Graph()
        b = graph.placeholder("b")
        new_ones = graph.call_function(
            torch.ops.aten.new_ones.default,
            args=(b, []),
            kwargs={"dtype": torch.bool, "device": "neuron", "pin_memory": False},
        )
        graph.output(new_ones)
        gm = fx.GraphModule(torch.nn.Module(), graph)

        new_gm = replace_device_with_cpu(gm)

        rewritten = next(n for n in new_gm.graph.nodes if n.op == "call_function")
        assert rewritten.kwargs["device"] == torch.device("cpu")


def _val_layout(val):
    return (tuple(val.shape), tuple(val.stride()), val.dtype, val.device)


class TestAddMetadataToNode:
    """Tests for `_add_metadata_to_node`."""

    @staticmethod
    def _node(graph, name):
        return graph.placeholder(name)

    def test_default_creates_new_mode_per_call(self):
        """Without `fake_mode`, each call creates its own FakeTensorMode."""
        graph = fx.Graph()
        a = _add_metadata_to_node(self._node(graph, "a"), shape=(2, 3), dtype=torch.float32)
        b = _add_metadata_to_node(self._node(graph, "b"), shape=(4,), dtype=torch.int64)

        assert isinstance(a.meta["val"], FakeTensor)
        assert _val_layout(a.meta["val"]) == ((2, 3), (3, 1), torch.float32, torch.device("cpu"))
        assert _val_layout(b.meta["val"]) == ((4,), (1,), torch.int64, torch.device("cpu"))
        assert a.meta["val"].fake_mode is not b.meta["val"].fake_mode

    def test_given_mode_is_used_and_no_mode_is_created(self, monkeypatch):
        """With `fake_mode`, the value belongs to that mode and no other mode is created."""
        fake_mode = FakeTensorMode()
        created = []
        orig_init = FakeTensorMode.__init__

        def counting_init(self, *args, **kwargs):
            created.append(self)
            orig_init(self, *args, **kwargs)

        monkeypatch.setattr(FakeTensorMode, "__init__", counting_init)
        graph = fx.Graph()
        nodes = [
            _add_metadata_to_node(
                self._node(graph, f"n{i}"), shape=(i + 1, 2), dtype=torch.bool, fake_mode=fake_mode
            )
            for i in range(3)
        ]

        assert created == []
        assert all(n.meta["val"].fake_mode is fake_mode for n in nodes)

    def test_given_mode_gives_same_layout_as_default(self):
        """A given mode gives the same shape, stride, dtype and device as the default path."""
        graph = fx.Graph()
        fake_mode = FakeTensorMode()
        for shape, dtype in [((), torch.int32), ((5, 4), torch.float32), ((3, 1, 2), torch.bool)]:
            default = _add_metadata_to_node(self._node(graph, "d"), shape=shape, dtype=dtype)
            shared = _add_metadata_to_node(
                self._node(graph, "s"), shape=shape, dtype=dtype, fake_mode=fake_mode
            )
            assert _val_layout(shared.meta["val"]) == _val_layout(default.meta["val"])

    def test_given_mode_is_not_left_active(self):
        """The helper exits the given mode, so later code does not run under it."""
        fake_mode = FakeTensorMode()
        _add_metadata_to_node(
            fx.Graph().placeholder("x"), shape=(2,), dtype=torch.float32, fake_mode=fake_mode
        )

        assert _get_current_dispatch_mode() is None
        assert not isinstance(torch.empty(2), FakeTensor)

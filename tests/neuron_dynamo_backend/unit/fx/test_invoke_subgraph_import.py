"""Unit tests for the invoke_subgraph HOP (torch.compiler.nested_compile_region) import."""

import operator
import re

import pytest
import torch
import torch.nn as nn
from torch._dynamo.backends.common import aot_autograd
from torch._higher_order_ops.invoke_subgraph import invoke_subgraph
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch_mlir.fx import OutputType, stateless_fx_import

from tests.neuron_dynamo_backend.compile_only_utils import COMPILE_ONLY_TARGET
from torch_neuronx.compiler import CompileOptions, compile_only, fx_to_stablehlo
from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table
from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import (
    ATEN_HIERARCHY_ENV_VAR,
    INLINE_INVOKE_SUBGRAPH_ENV_VAR,
    NeuronFxImporter,
    inline_invoke_subgraph,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.inline_invoke_subgraph import (
    InlineInvokeSubgraph,
)

N_BLOCKS = 3


def _block_forward(self, x):
    return torch.relu(self.linear(x)) * self.scale


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        # A buffer has no gradient, so the backward subgraph returns None for it.
        self.register_buffer("scale", torch.ones(8))

    forward = torch.compiler.nested_compile_region(_block_forward)


# The same block without the region, with the same class name for the hierarchy.
NoRegionBlock = type("Block", (Block,), {"forward": _block_forward})


def _reshape_block_forward(self, x):
    # x.shape[0] is a SymInt body input with dynamic shapes.
    return (torch.relu(self.linear(x)) * self.scale).reshape(x.shape[0], -1)


ReshapeBlock = type(
    "Block", (Block,), {"forward": torch.compiler.nested_compile_region(_reshape_block_forward)}
)


class Model(nn.Module):
    def __init__(self, block=Block):
        super().__init__()
        self.blocks = nn.ModuleList([block() for _ in range(N_BLOCKS)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        # Not x.sum(): see SumModel.
        return (x * x).sum()


class SumModel(Model):
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        # The expanded gradient of sum() gives the last block a different backward
        # tangent layout. AOTAutograd then makes a second variant of the region.
        return x.sum()


def _inner_forward(self, x):
    return torch.sigmoid(self.linear(x))


def _nested_block_forward(self, x):
    return torch.relu(self.inner(x))


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    forward = torch.compiler.nested_compile_region(_inner_forward)


class NestedBlock(nn.Module):
    def __init__(self, inner=Inner):
        super().__init__()
        self.inner = inner()

    forward = torch.compiler.nested_compile_region(_nested_block_forward)


# The same blocks without the regions, with the same class names for the hierarchy.
NoRegionInner = type("Inner", (Inner,), {"forward": _inner_forward})


class NoRegionNestedBlock(NestedBlock):
    def __init__(self):
        super().__init__(NoRegionInner)

    forward = _nested_block_forward


NoRegionNestedBlock.__name__ = "NestedBlock"


class NestedModel(Model):
    def __init__(self, block=NestedBlock):
        super().__init__()
        self.blocks = nn.ModuleList([block() for _ in range(N_BLOCKS)])


def _invoke_subgraph_nodes(gm):
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.higher_order.invoke_subgraph
    ]


def _count_invoke_subgraph(gm):
    return len(_invoke_subgraph_nodes(gm))


def _count_distinct_subgraphs(gm):
    return len({id(getattr(gm, n.args[0].target)) for n in _invoke_subgraph_nodes(gm)})


def _import_raw_module(gm):
    return stateless_fx_import(gm, output_type=OutputType.RAW, fx_importer=NeuronFxImporter())


def _import_raw(gm):
    return str(_import_raw_module(gm))


def _hierarchy(loc):
    """Returns the hierarchy name of a location from NeuronContextCache, or None."""
    if loc.is_a_name():
        return loc.name_str
    if loc.is_a_fused():
        return next(filter(None, map(_hierarchy, loc.locations)), None)
    return None


def _hierarchies(gm, op_name="torch.aten."):
    """Returns the hierarchy names of the ops in the RAW import of gm whose name starts
    with op_name, in order."""
    module = _import_raw_module(gm)
    names = []

    def visit(op):
        if op.name.startswith(op_name):
            names.append(_hierarchy(op.location))
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)

    visit(module.operation)
    return names


def _blocks(names):
    return [int(re.match(r"Block\[(\d+)\]", n).group(1)) if n else None for n in names]


def _scalar_operand_graph(scalar):
    """A graph(a, s) with N_BLOCKS call sites of body(x, s) -> (x * s,). The scalar s is
    an int or a float graph input."""
    with FakeTensorMode():
        val = torch.empty(4)

    def placeholders(graph):
        x, s = graph.placeholder("x"), graph.placeholder("s")
        x.meta["val"], s.meta["val"] = val, scalar
        return x, s

    body_graph = torch.fx.Graph()
    x, s = placeholders(body_graph)
    mul = body_graph.call_function(torch.ops.aten.mul.Tensor, (x, s))
    mul.meta["val"] = val
    body_graph.output((mul,))
    root = nn.Module()
    root.body = torch.fx.GraphModule(nn.Module(), body_graph)

    graph = torch.fx.Graph()
    x, s = placeholders(graph)
    attr = graph.get_attr("body")
    for _ in range(N_BLOCKS):
        call = graph.call_function(invoke_subgraph, (attr, "body", x, s))
        call.meta["val"] = (val,)
        x = graph.call_function(operator.getitem, (call, 0))
        x.meta["val"] = val
    graph.output((x,))
    return torch.fx.GraphModule(root, graph)


def _capture_aot_graphs(model, dynamic=False):
    graphs = {}

    def fw_compiler(gm, example_inputs):
        graphs["fw"] = gm
        return gm.forward

    def bw_compiler(gm, example_inputs):
        graphs["bw"] = gm
        return gm.forward

    torch._dynamo.reset()
    backend = aot_autograd(
        fw_compiler=fw_compiler,
        bw_compiler=bw_compiler,
        decompositions=get_compile_decomposition_table(),
    )
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=dynamic)
    compiled(torch.randn(4, 8, requires_grad=True)).backward()
    return graphs


@pytest.fixture(scope="module")
def aot_graphs():
    graphs = _capture_aot_graphs(Model())
    for gm in graphs.values():
        assert _count_invoke_subgraph(gm) == N_BLOCKS
        assert _count_distinct_subgraphs(gm) == 1
    return graphs


@pytest.fixture(autouse=True)
def _default_mode(monkeypatch):
    monkeypatch.delenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, raising=False)


@pytest.fixture
def inline(monkeypatch):
    monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")


class TestInvokeSubgraphImport:
    def test_default_is_outline(self):
        assert not inline_invoke_subgraph()

    def test_importer_outlines_with_inline_env(self, aot_graphs, inline):
        # InlineInvokeSubgraph inlines the call sites before the import. A call site that
        # it does not see (run_fx_passes=False, or in the subgraph of another HOP) stays a
        # func.call.
        text = _import_raw(aot_graphs["fw"])
        assert text.count("call @invoke_subgraph_") == N_BLOCKS
        assert text.count("torch.aten.relu") == 1

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    def test_stablehlo_inlines_calls(self, phase, inline):
        # The FX passes inline the call sites in place, so do not use the shared graphs.
        gm = _capture_aot_graphs(Model())[phase]
        opts = CompileOptions(target=COMPILE_ONLY_TARGET)
        with compile_only(opts):
            artifact = fx_to_stablehlo(gm, None, opts)
        text = str(artifact._mlir_module)
        assert "invoke_subgraph_" not in text
        assert text.count("func.func") == 1

    def test_forward_imports_one_func_and_calls(self, aot_graphs):
        text = _import_raw(aot_graphs["fw"])
        assert text.count("func.func private @invoke_subgraph_") == 1
        assert text.count("call @invoke_subgraph_") == N_BLOCKS
        assert text.count("torch.aten.relu") == 1

    def test_backward_none_output_is_not_a_callee_result(self, aot_graphs):
        bw = aot_graphs["bw"]
        subgraph = next(m for m in bw.children() if isinstance(m, torch.fx.GraphModule))
        outputs = next(n for n in subgraph.graph.nodes if n.op == "output").args[0]
        assert None in outputs

        text = _import_raw(bw)
        assert text.count("func.func private @invoke_subgraph_") == 1
        assert text.count("call @invoke_subgraph_") == N_BLOCKS
        callee = text[text.index("func.func private @invoke_subgraph_") :]
        assert "!torch.none" not in callee[: callee.index("{")]

    def test_one_func_for_each_distinct_subgraph(self):
        fw = _capture_aot_graphs(SumModel())["fw"]
        distinct = _count_distinct_subgraphs(fw)
        assert distinct > 1
        text = _import_raw(fw)
        assert text.count("func.func private @invoke_subgraph_") == distinct
        assert text.count("call @invoke_subgraph_") == N_BLOCKS

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    def test_stablehlo_keeps_outlined_calls(self, aot_graphs, phase):
        opts = CompileOptions(target=COMPILE_ONLY_TARGET)
        with compile_only(opts):
            artifact = fx_to_stablehlo(aot_graphs[phase], None, opts)
        text = str(artifact._mlir_module)
        assert text.count("func.func private @invoke_subgraph_") == 1
        assert text.count("call @invoke_subgraph_") == N_BLOCKS
        # parse_module_io reads the first function, so main must come first.
        assert text.index("func.func @") < text.index("func.func private @invoke_subgraph_")
        assert artifact.io_spec.inputs and artifact.io_spec.outputs

    @pytest.mark.parametrize("scalar", [3, 1.5], ids=["int", "float"])
    def test_stablehlo_scalar_operand(self, scalar):
        # The scalar is a 0-d tensor in the callee signature and at each func.call. Before,
        # only the signature was converted ("unresolved materialization").
        opts = CompileOptions(target=COMPILE_ONLY_TARGET)
        with compile_only(opts):
            artifact = fx_to_stablehlo(_scalar_operand_graph(scalar), None, opts)
        text = str(artifact._mlir_module)
        (args,) = re.findall(r"func\.func private @invoke_subgraph_\w+\(([^)]*)\)", text)
        types = re.findall(r"%\w+: ([^,]+)", args)
        assert types[0] == "tensor<4xf32>" and re.fullmatch(r"tensor<[if]\d+>", types[1])
        calls = re.findall(r"call @invoke_subgraph_\w+\([^)]*\) : \(([^)]*)\)", text)
        assert calls == [", ".join(types)] * N_BLOCKS

    # The compiler (KaenaCompilerHilo PropagateCallSiteHierarchy) moves the inlined callee
    # ops from the hierarchy of the first call site, at which the body was traced, to the
    # hierarchy of each func.call. Forward: relu. Backward: the where of its gradient, and
    # the call sites are in reverse block order.
    @pytest.mark.parametrize(
        "phase, op_name, blocks",
        [
            ("fw", "torch.aten.relu", list(range(N_BLOCKS))),
            ("bw", "torch.aten.where.self", list(reversed(range(N_BLOCKS)))),
        ],
        ids=["fw", "bw"],
    )
    def test_outline_keeps_first_call_site_hierarchy(self, aot_graphs, phase, op_name, blocks):
        assert _hierarchies(aot_graphs[phase], op_name) == ["Block[0][0]"]
        # The callee ops have the absolute hierarchy of the first call site.
        names = set(_hierarchies(aot_graphs[phase]))
        assert "Block[0][0]/Linear[linear][0]" in names
        assert all(n.startswith("Block[0][0]") for n in names if n)
        calls = _hierarchies(aot_graphs[phase], "func.call")
        assert calls == [f"Block[{i}][0]" for i in blocks]

    def test_aten_hierarchy_call_site_has_no_aten_leaf(self, aot_graphs, monkeypatch):
        # With TORCH_NEURONX_ATEN_HIERARCHY=1, a func.call with an invoke_subgraph leaf
        # would put an invoke_subgraph segment in the hierarchy of each inlined callee op.
        monkeypatch.setenv(ATEN_HIERARCHY_ENV_VAR, "1")
        assert _hierarchies(aot_graphs["fw"], "torch.aten.relu") == [
            "Block[0][0]/aten.relu.default[relu]"
        ]
        calls = _hierarchies(aot_graphs["fw"], "func.call")
        assert calls == [f"Block[{i}][0]" for i in range(N_BLOCKS)]


def _inlined_hierarchies(gm, op_name="torch.aten."):
    """Returns ``_hierarchies`` of gm after InlineInvokeSubgraph, on a copy of gm."""
    graph = torch.fx.Graph()
    graph.output(graph.graph_copy(gm.graph, {}))
    copied = torch.fx.GraphModule(gm, graph)
    return _hierarchies(InlineInvokeSubgraph()(copied).graph_module, op_name)


@pytest.mark.usefixtures("inline")
class TestInvokeSubgraphHierarchy:
    """All call sites share one body traced at blocks.0. With
    TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1, an op that InlineInvokeSubgraph inlines must
    get the module hierarchy of its own call site."""

    # Forward: relu. Backward: the where of its gradient, in reverse block order.
    @pytest.mark.parametrize(
        "phase, op_name, blocks",
        [
            ("fw", "torch.aten.relu", list(range(N_BLOCKS))),
            ("bw", "torch.aten.where.self", list(reversed(range(N_BLOCKS)))),
        ],
    )
    def test_each_call_site_hierarchy(self, aot_graphs, phase, op_name, blocks):
        names = _inlined_hierarchies(aot_graphs[phase], op_name)
        assert _blocks(names) == blocks
        # The module stack below the call site stays.
        names = set(_inlined_hierarchies(aot_graphs[phase]))
        assert {f"Block[{i}][0]/Linear[linear][0]" for i in blocks} <= names

    def test_nested_region(self):
        # AOTAutograd flattens a region inside a region into one body.
        graphs = _capture_aot_graphs(NestedModel())
        torch.manual_seed(0)
        no_region = _capture_aot_graphs(NestedModel(NoRegionNestedBlock))
        for phase in ["fw", "bw"]:
            assert _count_invoke_subgraph(graphs[phase]) == N_BLOCKS
            assert _count_invoke_subgraph(no_region[phase]) == 0
            names = _inlined_hierarchies(graphs[phase])
            for i in range(N_BLOCKS):
                assert f"NestedBlock[{i}][0]/Inner[inner][0]/Linear[linear][0]" in names
            assert sorted(map(str, names)) == sorted(
                map(str, _inlined_hierarchies(no_region[phase]))
            )

    def test_nested_invoke_subgraph(self):
        # AOTAutograd flattens a region inside a region, so build a nested
        # invoke_subgraph by hand: blocks.0 and blocks.1 call one body, and the body
        # calls an inner body at blocks.0.inner.
        inner = make_fx(lambda x: (torch.sigmoid(x),))(torch.randn(4))
        body = make_fx(lambda x: (torch.relu(invoke_subgraph(inner, "inner", x)[0]),))(
            torch.randn(4)
        )
        gm = make_fx(lambda x: invoke_subgraph(body, "body", invoke_subgraph(body, "b", x)[0])[0])(
            torch.randn(4)
        )
        for node in gm.graph.find_nodes(op="get_attr"):
            setattr(gm, node.target, body)

        def set_stack(nodes, *entries):
            for node in nodes:
                node.meta["nn_module_stack"] = {path: (path, cls) for path, cls in entries}

        for i, node in enumerate(_invoke_subgraph_nodes(gm)):
            set_stack([node], (f"blocks.{i}", Block))
        set_stack(body.graph.nodes, ("blocks.0", Block))
        set_stack(_invoke_subgraph_nodes(body), ("blocks.0", Block), ("blocks.0.inner", Inner))
        (inner,) = body.children()
        set_stack(inner.graph.nodes, ("blocks.0", Block), ("blocks.0.inner", Inner))

        assert _inlined_hierarchies(gm, "torch.aten.relu") == ["Block[0][0]", "Block[1][0]"]
        assert _inlined_hierarchies(gm, "torch.aten.sigmoid") == [
            "Block[0][0]/Inner[inner][0]",
            "Block[1][0]/Inner[inner][0]",
        ]

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    def test_matches_no_region(self, aot_graphs, phase):
        torch.manual_seed(0)
        no_region = _capture_aot_graphs(Model(NoRegionBlock))[phase]
        assert _count_invoke_subgraph(no_region) == 0
        assert sorted(map(str, _inlined_hierarchies(aot_graphs[phase]))) == sorted(
            map(str, _inlined_hierarchies(no_region))
        )

    def test_body_without_module_stack(self):
        fw = _capture_aot_graphs(Model())["fw"]
        for sub in fw.children():
            for n in sub.graph.nodes:
                n.meta.pop("nn_module_stack", None)
        # As without the region, a node without a module stack has no hierarchy.
        assert _inlined_hierarchies(fw, "torch.aten.relu") == [None] * N_BLOCKS


def _raw_symint_args(gm):
    """Replace each SymInt placeholder in a list argument of a body node with its SymInt
    value, as a pass that builds a shape from node.meta["val"] does. Returns the count."""
    count = 0
    for body in gm.children():
        for node in body.graph.nodes:
            if node.op != "call_function":
                continue
            args = []
            for arg in node.args:
                if isinstance(arg, list | tuple) and any(_is_symint_placeholder(a) for a in arg):
                    arg = [a.meta["val"] if _is_symint_placeholder(a) else a for a in arg]
                    count += 1
                args.append(arg)
            node.args = tuple(args)
    return count


def _is_symint_placeholder(node):
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "placeholder"
        and isinstance(node.meta.get("val"), torch.SymInt)
    )


class TestDynamicShapes:
    """A body with a symbolic batch size: the body gets the SymInt as an input."""

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    def test_import(self, phase):
        gm = _capture_aot_graphs(Model(ReshapeBlock), dynamic=True)[phase]
        assert _count_invoke_subgraph(gm) == N_BLOCKS
        assert _import_raw(gm).count("call @invoke_subgraph_") == N_BLOCKS

    def test_raw_symint_in_body(self):
        # The callee resolves a raw SymInt argument to its function argument, as
        # import_nodes does for a graph input.
        gm = _capture_aot_graphs(Model(ReshapeBlock), dynamic=True)["fw"]
        assert _raw_symint_args(gm) > 0
        assert _import_raw(gm).count("call @invoke_subgraph_") == N_BLOCKS

    @pytest.mark.usefixtures("inline")
    def test_inline_raw_symint_in_body(self):
        # InlineInvokeSubgraph maps the body placeholders to the call-site operands, so a
        # raw SymInt resolves to the graph input.
        gm = _capture_aot_graphs(Model(ReshapeBlock), dynamic=True)["fw"]
        assert _raw_symint_args(gm) > 0
        gm = InlineInvokeSubgraph()(gm).graph_module
        assert _count_invoke_subgraph(gm) == 0
        assert "invoke_subgraph_" not in _import_raw(gm)


def test_without_fx_passes_stays_outlined(inline):
    # InlineInvokeSubgraph is an FX pass. Without the FX passes, the importer keeps each
    # call site as a func.call, also with TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1.
    gm = _capture_aot_graphs(Model())["fw"]
    opts = CompileOptions(target=COMPILE_ONLY_TARGET, run_fx_passes=False)
    with compile_only(opts):
        artifact = fx_to_stablehlo(gm, None, opts)
    assert str(artifact._mlir_module).count("call @invoke_subgraph_") == N_BLOCKS

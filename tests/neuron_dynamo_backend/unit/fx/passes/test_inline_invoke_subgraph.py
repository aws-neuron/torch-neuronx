"""The post-AOT FX passes must rewrite the ops in a torch.compiler.nested_compile_region body.

Each test puts an op that a pass rewrites in the region. With
TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1, the StableHLO must be the same as without the
region.
"""

import copy
import operator
import re
from collections import Counter
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from torch._dynamo.backends.common import aot_autograd
from torch._higher_order_ops.invoke_subgraph import invoke_subgraph
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.infra.pass_base import PassResult

from tests.neuron_dynamo_backend.compile_only_utils import COMPILE_ONLY_TARGET
from tests.neuron_dynamo_backend.unit.fx.test_invoke_subgraph_import import (
    N_BLOCKS as N_IMPORT_BLOCKS,
)
from tests.neuron_dynamo_backend.unit.fx.test_invoke_subgraph_import import (
    Model,
    NestedModel,
    NoRegionBlock,
    NoRegionNestedBlock,
    _capture_aot_graphs,
    _hierarchies,
)
from torch_neuronx.compiler import CompileOptions, compile_only, fx_to_stablehlo
from torch_neuronx.neuron_dynamo_backend.backend import _has_collectives_in_graph, _StableHLOError
from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table
from torch_neuronx.neuron_dynamo_backend.fx import fx_importer
from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import (
    INLINE_INVOKE_SUBGRAPH_ENV_VAR,
    _rebase_module_stack,
    inline_invoke_subgraph,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.collective_legalization import (
    CollectiveLegalization,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.inline_invoke_subgraph import (
    InlineInvokeSubgraph,
    _is_functionalized_invoke_subgraph,
    check_no_functionalized_invoke_subgraph,
    run_on_invoke_subgraph_bodies,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.legalize_bool_scalars import _ARITHMETIC_OPS
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass
from torch_neuronx.neuron_dynamo_backend.fx.passes.replace_device_mesh_placeholders import (
    ReplaceDeviceMeshPlaceholders,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.sdpa_causal_mask import (
    _SDPA_TARGETS,
    SdpaCausalMaskRewrite,
)

N_BLOCKS = 2
D = 8


def _make_model(forward, region):
    """Returns a model of N_BLOCKS blocks. If region is True, each block forward is a
    nested_compile_region."""
    fwd = torch.compiler.nested_compile_region(forward) if region else forward
    # The same class name with and without the region, for the hierarchy.
    block = type("Block", (nn.Module,), {"forward": fwd})

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.blocks = nn.ModuleList([block() for _ in range(N_BLOCKS)])
            for b in self.blocks:
                b.linear = nn.Linear(D, D)

        def forward(self, x, *args):
            for b in self.blocks:
                x = b(x, *args)
            return x

    return Model()


def _capture(model, *args, backward=True):
    graphs = {}

    def compiler(name):
        def compile_fn(gm, example_inputs):
            graphs[name] = gm
            # Return empty outputs. Some ops of the graph run only on a Neuron device.
            vals = [
                n.meta["val"] if n is not None else None for n in gm.graph.output_node().args[0]
            ]
            return lambda *args: [
                v if v is None else torch.empty_strided(v.shape, v.stride(), dtype=v.dtype)
                for v in vals
            ]

        return compile_fn

    torch._dynamo.reset()
    backend = aot_autograd(
        fw_compiler=compiler("fw"),
        bw_compiler=compiler("bw"),
        decompositions=get_compile_decomposition_table(),
    )
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    if backward:
        compiled(*args).sum().backward()
    else:
        with torch.no_grad():
            compiled(*args)
    return graphs


def _invoke_subgraph_count(gm):
    return len(
        gm.graph.find_nodes(op="call_function", target=torch.ops.higher_order.invoke_subgraph)
    )


def _lower(gm):
    opts = CompileOptions(target=COMPILE_ONLY_TARGET)
    with compile_only(opts):
        return fx_to_stablehlo(gm, None, opts)


def _op_counts(artifact):
    text = str(artifact._mlir_module)
    return Counter(re.findall(r"stablehlo\.[a-z_]+|AwsNeuron\w+", text))


def _nodes(gm, targets):
    """Returns the nodes of gm and of its subgraphs that call one of targets."""
    modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    return [n for m in modules for n in m.graph.nodes if n.target in targets]


def _check_matches_no_region(forward, *args, backward=True, compare=True):
    """Lowers the model with and without the region. Returns the post-pass region graphs and
    the region artifacts. The outline form has one body for all call sites, so compare the
    StableHLO only for the inline form."""
    region = _capture(_make_model(forward, region=True), *args, backward=backward)
    no_region = _capture(_make_model(forward, region=False), *args, backward=backward)
    assert region.keys() == no_region.keys()
    artifacts = {}
    for phase in region:
        assert _invoke_subgraph_count(region[phase]) == N_BLOCKS
        assert _invoke_subgraph_count(no_region[phase]) == 0
        artifacts[phase] = _lower(region[phase])
        if compare and inline_invoke_subgraph():
            assert _op_counts(artifacts[phase]) == _op_counts(_lower(no_region[phase])), phase
    return {phase: a._lowering.gm for phase, a in artifacts.items()}, artifacts


def _f64_forward(self, x):
    return (self.linear(x).double() * 1.5 + 0.25).float()


def _bool_scalar_forward(self, x):
    return torch.add(self.linear(x), True)


def _index_forward(self, x, idx):
    return self.linear(x)[idx]


def _dropout_forward(self, x):
    return torch.nn.functional.dropout(self.linear(x), 0.5, training=True)


def _collectives_forward(self, x):
    group = dist.group.WORLD
    y = funcol.all_reduce(self.linear(x), "sum", group)
    y = funcol.all_gather_tensor(y, 0, group)
    return funcol.reduce_scatter_tensor(y, "sum", 0, group)


@pytest.fixture
def world_group():
    """A gloo process group with one rank."""
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.fixture(autouse=True)
def _default_mode(monkeypatch):
    monkeypatch.delenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, raising=False)


@pytest.fixture
def inline(monkeypatch):
    monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")


@pytest.fixture(params=["inline", "outline"])
def mode(request, monkeypatch):
    if request.param == "inline":
        monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")
    return request.param


class TestPassesInRegion:
    # test_f64 and test_dropout also pass without InlineInvokeSubgraph: the f64
    # conversion is an MLIR pass on all functions, and the NKI dropout kernel is imported
    # in the body. They guard against regressions.
    def test_f64(self, mode):
        _, artifacts = _check_matches_no_region(_f64_forward, torch.randn(4, D, requires_grad=True))
        for artifact in artifacts.values():
            assert "f64" not in str(artifact._mlir_module)

    def test_bool_scalar(self, mode):
        graphs, _ = _check_matches_no_region(
            _bool_scalar_forward, torch.randn(4, D, requires_grad=True)
        )
        for node in _nodes(graphs["fw"], _ARITHMETIC_OPS):
            assert not any(isinstance(a, bool) for a in node.args), node.format_node()

    def test_negative_index(self, mode):
        # LegalizeIndexIndices maps a negative index to idx + dim size. With the region,
        # each call site saves its own copy of idx for the backward, so the StableHLO
        # has more ops than without the region.
        graphs, _ = _check_matches_no_region(
            _index_forward,
            torch.randn(4, D, requires_grad=True),
            torch.tensor([-1, 0, 1, -2]),
            compare=False,
        )
        for gm in graphs.values():
            index_ops = _nodes(gm, [torch.ops.aten.index.Tensor, torch.ops.aten.index_put.default])
            assert len(index_ops) == (1 if mode == "outline" else N_BLOCKS)
            for node in index_ops:
                assert node.args[1][0].target is torch.ops.aten.where.self, node.format_node()

    def test_dropout(self, mode):
        _, artifacts = _check_matches_no_region(
            _dropout_forward, torch.randn(4, D, requires_grad=True)
        )
        # The NKI random number kernel.
        n_calls = 1 if mode == "outline" else N_BLOCKS
        assert _op_counts(artifacts["fw"])["stablehlo.custom_call"] == n_calls

    def test_collectives(self, mode, world_group):
        graphs, artifacts = _check_matches_no_region(
            _collectives_forward, torch.randn(4, D), backward=False
        )
        assert artifacts["fw"].has_collectives
        targets = [
            torch.ops._c10d_functional.all_reduce.default,
            torch.ops._c10d_functional.all_gather_into_tensor.default,
            torch.ops._c10d_functional.reduce_scatter_tensor.default,
        ]
        groups = [n.args[-1] for n in _nodes(graphs["fw"], targets)]
        assert groups == ["[[0]]"] * 3 * (1 if mode == "outline" else N_BLOCKS)

    def test_flex_attention(self, mode):
        from torch.nn.attention.flex_attention import flex_attention

        def forward(self, x):
            q = self.linear(x).view(1, 1, 4, D)
            return flex_attention(q, q, q, score_mod=lambda s, b, h, qi, ki: s + 0.1).view(4, D)

        with patch("torch.nn.attention.flex_attention._validate_device", lambda *a, **k: None):
            graphs, _ = _check_matches_no_region(forward, torch.randn(4, D, requires_grad=True))
        flex = [
            torch.ops.higher_order.flex_attention,
            torch.ops.higher_order.flex_attention_backward,
        ]
        for gm in graphs.values():
            assert not _nodes(gm, flex)


@pytest.mark.usefixtures("inline")
class TestInlineInvokeSubgraph:
    # The pass changes the graphs, so capture them for each test.
    @pytest.fixture
    def graphs(self):
        graphs = _capture(
            _make_model(_dropout_forward, region=True), torch.randn(4, D, requires_grad=True)
        )
        for gm in graphs.values():
            assert _invoke_subgraph_count(gm) == N_BLOCKS
        return graphs

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    def test_inlines_each_call_site(self, graphs, phase):
        gm = graphs[phase]
        body = next(m for m in gm.children() if isinstance(m, torch.fx.GraphModule))
        body_code = body.code
        gm = InlineInvokeSubgraph()(gm).graph_module
        assert _invoke_subgraph_count(gm) == 0
        assert not any(isinstance(m, torch.fx.GraphModule) for m in gm.children())
        # Other compiled graphs can share the body, so it must stay the same.
        assert body.code == body_code
        # Each call site has the module stack of its own block.
        paths = {
            next(iter(n.meta[key].values()))[0]
            for n in gm.graph.nodes
            for key in ["nn_module_stack", "fwd_nn_module_stack"]
            if n.meta.get(key)
        }
        assert paths == {f"L['self'].blocks.{i}" for i in range(N_BLOCKS)}

    @pytest.mark.parametrize("phase", ["fw", "bw"])
    @pytest.mark.parametrize("nested", [False, True], ids=["region", "nested_region"])
    def test_hierarchy_matches_no_region(self, phase, nested):
        torch.manual_seed(0)
        no_region = _capture_aot_graphs(
            NestedModel(NoRegionNestedBlock) if nested else Model(NoRegionBlock)
        )[phase]
        gm = _capture_aot_graphs(NestedModel() if nested else Model())[phase]
        assert _invoke_subgraph_count(gm) == N_IMPORT_BLOCKS
        gm = InlineInvokeSubgraph()(gm).graph_module
        assert _invoke_subgraph_count(gm) == 0
        names = _hierarchies(gm)
        if nested:
            for i in range(N_IMPORT_BLOCKS):
                assert f"NestedBlock[{i}][0]/Inner[inner][0]/Linear[linear][0]" in names
        assert sorted(map(str, names)) == sorted(map(str, _hierarchies(no_region)))

    def test_none_output(self):
        # The backward body returns None for the gradient of the buffer.
        bw = _capture_aot_graphs(Model())["bw"]
        body = next(m for m in bw.children() if isinstance(m, torch.fx.GraphModule))
        assert None in body.graph.output_node().args[0]
        outputs = bw.graph.output_node().args[0]
        gm = InlineInvokeSubgraph()(bw).graph_module
        assert _invoke_subgraph_count(gm) == 0
        new_outputs = gm.graph.output_node().args[0]
        assert [v is None for v in new_outputs] == [v is None for v in outputs]

    def test_none_output_getitem(self):
        # A getitem of a None body output is replaced with None.
        body = make_fx(lambda x: (x * 2, None))(torch.randn(4))
        gm = make_fx(lambda x: tuple(invoke_subgraph(body, "body", x)))(torch.randn(4))
        (node,) = gm.graph.find_nodes(op="call_function", target=invoke_subgraph)
        assert sorted(u.args[1] for u in node.users) == [0, 1]
        gm = InlineInvokeSubgraph()(gm).graph_module
        mul, none = gm.graph.output_node().args[0]
        assert mul.target is torch.ops.aten.mul.Tensor and none is None


def test_outline_does_not_inline():
    gm = _capture(_make_model(_f64_forward, region=True), torch.randn(4, D, requires_grad=True))[
        "fw"
    ]
    # The pass can forward the call-site results that are body inputs or None.
    InlineInvokeSubgraph()(gm)
    assert _invoke_subgraph_count(gm) == N_BLOCKS


def test_outline_does_not_change_shared_body():
    x = torch.randn(4, D, requires_grad=True)
    gm = _capture(_make_model(_index_forward, region=True), x, torch.tensor([-1, 0, 1, -2]))["fw"]
    body = next(m for m in gm.children() if isinstance(m, torch.fx.GraphModule))
    body_code = body.code
    new_gm = _lower(gm)._lowering.gm
    new_body = next(m for m in new_gm.children() if isinstance(m, torch.fx.GraphModule))
    assert body.code == body_code
    assert new_body is not body and "where" in new_body.code


def test_has_collectives_in_body(world_group):
    # The outline form keeps the collectives in the body.
    gm = _capture(
        _make_model(_collectives_forward, region=True), torch.randn(4, D), backward=False
    )["fw"]
    assert _has_collectives_in_graph(gm)


def test_has_collectives_in_cond_branch(world_group):
    # A collective in a cond branch makes the NEFF a collectives model, also without a
    # region.
    group_name = dist.group.WORLD.group_name

    def true_fn(x):
        return torch.ops._c10d_functional.wait_tensor(
            torch.ops._c10d_functional.all_reduce(x, "sum", group_name)
        )

    gm = make_fx(lambda p, x: torch.cond(p, true_fn, lambda x: x.clone(), (x,)))(
        torch.tensor(True), torch.randn(4)
    )
    assert not any("all_reduce" in str(n.target) for n in gm.graph.nodes)
    assert _has_collectives_in_graph(gm)


class _CountingPass(NeuronFXPass):
    """Records the graph modules that it runs on."""

    def __init__(self):
        super().__init__()
        self.graphs = []

    def call(self, gm):
        self.graphs.append(gm)
        return PassResult(gm, modified=False)


def _subgraphs(gm):
    return [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule) and m is not gm]


def _call_sites(body, name, n):
    """A graph that calls ``body`` ``n`` times in sequence. All call sites use the
    attribute ``name``, as in an AOTAutograd graph."""

    def fn(x):
        for _ in range(n):
            x = invoke_subgraph(body, name, x)[0]
        return (x,)

    gm = make_fx(fn)(torch.randn(4))
    for node in gm.graph.find_nodes(op="get_attr"):
        delattr(gm, node.target)
        node.target = name
    setattr(gm, name, body)
    gm.recompile()
    return gm


def _two_bodies_sharing_inner():
    """A graph that calls body a, then body b. Both call one inner body."""
    inner = make_fx(lambda x: (x * 2,))(torch.randn(4))
    body_a = _call_sites(inner, "inner", 1)
    body_b = _call_sites(inner, "inner", 1)

    def fn(x):
        x = invoke_subgraph(body_a, "a", x)[0]
        return (invoke_subgraph(body_b, "b", x)[0],)

    gm = make_fx(fn)(torch.randn(4))
    for node, (name, body) in zip(
        gm.graph.find_nodes(op="get_attr"), [("a", body_a), ("b", body_b)], strict=True
    ):
        delattr(gm, node.target)
        node.target = name
        setattr(gm, name, body)
    gm.recompile()
    return gm


@pytest.mark.parametrize("graph", ["fw", "bw", "nested", "shared_nested"])
def test_run_on_bodies_once_per_body(graph):
    # The passes must run one time on one copy of each distinct body, also of a nested
    # body that more than one body calls. All call sites of a body must use that copy.
    if graph == "nested":
        # 3 call sites of a body that has 2 call sites of an inner body. AOTAutograd
        # flattens a region in a region, so use make_fx.
        inner = make_fx(lambda x: (x * 2,))(torch.randn(4))
        gm = _call_sites(_call_sites(inner, "inner", 2), "body", 3)
    elif graph == "shared_nested":
        gm = _two_bodies_sharing_inner()
    else:
        gm = _capture_aot_graphs(Model())[graph]
    bodies = _subgraphs(gm)
    assert len(bodies) == {"nested": 2, "shared_nested": 3}.get(graph, 1)
    counting = _CountingPass()
    run_on_invoke_subgraph_bodies(gm, [counting])
    assert len(counting.graphs) == len(bodies)
    copies = _subgraphs(gm)
    assert {id(m) for m in copies} == {id(m) for m in counting.graphs}
    assert not {id(m) for m in copies} & {id(m) for m in bodies}
    x = torch.randn(4)
    if graph == "nested":
        torch.testing.assert_close(gm(x)[0], x * 64)
    elif graph == "shared_nested":
        torch.testing.assert_close(gm(x)[0], x * 4)
        # One func.func for the inner body.
        text = str(_lower(_two_bodies_sharing_inner())._mlir_module)
        assert text.count("func.func private @invoke_subgraph_") == 3


def test_outline_keeps_pass_through_aliases(monkeypatch):
    # The forward body returns the weights that the backward saves. The outline graph
    # must return the weight inputs, so that they alias as in the inline mode.
    def alias(artifact):
        attrs = artifact._mlir_module.operation.attributes
        return str(attrs["mhlo.input_output_alias"]) if "mhlo.input_output_alias" in attrs else None

    outline = _lower(_capture_aot_graphs(Model())["fw"])
    monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")
    inline = _lower(_capture_aot_graphs(Model())["fw"])
    assert "call @invoke_subgraph_" in str(outline._mlir_module)
    assert alias(outline) is not None
    assert alias(outline) == alias(inline)


def _tp_collectives_forward(self, x):
    group = _TP_GROUP_NAME[0]
    y = funcol.all_reduce(self.linear(x), "sum", group)
    y = funcol.all_gather_tensor(y, 0, group)
    return funcol.reduce_scatter_tensor(y, "sum", 0, group)


_TP_GROUP_NAME = [None]
_TP_COLLECTIVES = [
    torch.ops._c10d_functional.all_reduce.default,
    torch.ops._c10d_functional.all_gather_into_tensor.default,
    torch.ops._c10d_functional.reduce_scatter_tensor.default,
]


@pytest.fixture
def tp_group():
    """A fake world of 4 ranks with a (2, 2) mesh. The tp group is smaller than the
    world: its replica groups are [[0, 1], [2, 3]]."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    _TP_GROUP_NAME[0] = mesh["tp"].get_group().group_name
    yield "[[0, 1], [2, 3]]"
    _TP_GROUP_NAME[0] = None
    dist.destroy_process_group()


def test_run_on_bodies_keeps_tp_group(tp_group):
    # The body has N_BLOCKS call sites. If CollectiveLegalization ran again on the
    # legalized body at the next call site, the replica groups would not be a group name,
    # and the pass would fall back to the world group (NCC_EVRF064 at 8B TP4 x FSDP8).
    gm = _capture(
        _make_model(_tp_collectives_forward, region=True), torch.randn(4, D), backward=False
    )["fw"]
    assert _invoke_subgraph_count(gm) == N_BLOCKS
    run_on_invoke_subgraph_bodies(gm, [CollectiveLegalization()])
    (body,) = _subgraphs(gm)
    groups = [n.args[-1] for n in _nodes(body, _TP_COLLECTIVES)]
    assert groups == [tp_group] * 3


def test_collectives_on_tp_group(mode, tp_group):
    # The replica groups of a group that is not the world group, in the FX graph and in the
    # StableHLO. The outline form has one body for the N_BLOCKS call sites.
    graphs, artifacts = _check_matches_no_region(
        _tp_collectives_forward, torch.randn(4, D), backward=False
    )
    n_bodies = 1 if mode == "outline" else N_BLOCKS
    groups = [n.args[-1] for n in _nodes(graphs["fw"], _TP_COLLECTIVES)]
    assert groups == [tp_group] * 3 * n_bodies
    text = str(artifacts["fw"]._mlir_module)
    assert ("call @invoke_subgraph" in text) == (mode == "outline")
    assert re.findall(r"replica_groups = dense<([^>]*)>", text) == [tp_group] * 3 * n_bodies


@pytest.fixture
def device_mesh(world_group):
    """The fake value of a DeviceMesh graph input, as Dynamo traces it for DTensor."""
    from torch._library.fake_class_registry import FakeScriptObject
    from torch.distributed.device_mesh import DeviceMesh

    return FakeScriptObject(None, "DeviceMesh", DeviceMesh("cpu", [0]))


def _mesh_call_sites(body, mesh, n=N_BLOCKS, return_mesh=False):
    """A graph(a, mesh) that calls ``body(x, mesh)`` ``n`` times in sequence, as for the
    blocks of a model with DTensor parameters. All call sites of a body use one attribute.

    ``body`` can be a dict of bodies by name: then each block calls each body. Call site
    ``i`` has the module stack of block ``i``. If ``return_mesh``, each body returns the
    mesh as its second output, and the graph returns the mesh result of the last call."""
    with FakeTensorMode():
        val = torch.empty(4)
    bodies = body if isinstance(body, dict) else {"body": body}
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = val
    m = graph.placeholder("mesh")
    m.meta["val"] = mesh
    attrs = {name: graph.get_attr(name) for name in bodies}
    outputs = []
    for i in range(n):
        for name, attr in attrs.items():
            call = graph.call_function(invoke_subgraph, (attr, name, x, m))
            call.meta["val"] = (val, mesh) if return_mesh else (val,)
            call.meta["nn_module_stack"] = _block_stack(i)
            x = graph.call_function(operator.getitem, (call, 0))
            x.meta["val"] = val
            if return_mesh:
                outputs = [graph.call_function(operator.getitem, (call, 1))]
                outputs[0].meta["val"] = mesh
    graph.output((x, *outputs))
    root = nn.Module()
    for name, b in bodies.items():
        setattr(root, name, b)
    return torch.fx.GraphModule(root, graph)


def _block_stack(i):
    return {f"L__self___blocks_{i}": (f"L['self'].blocks.{i}", nn.Module)}


def _relu_body(mesh, use_mesh=False):
    """body(x, mesh) -> (relu(x),). The body of a region with DTensor parameters gets the
    DeviceMesh as an input that it does not use."""
    with FakeTensorMode():
        val = torch.empty(4)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = val
    m = graph.placeholder("mesh")
    m.meta["val"] = mesh
    relu = graph.call_function(torch.ops.aten.relu.default, (x,))
    relu.meta["val"] = val
    graph.output((relu, m) if use_mesh else (relu,))
    return torch.fx.GraphModule(nn.Module(), graph)


def _mesh_op_body(mesh):
    """body(x, mesh) -> (neg(clone(x, memory_format=mesh)),), traced at block 0. The
    clone stands for an op that takes the DeviceMesh. In the top-level graph,
    ReplaceDeviceMeshPlaceholders replaces the mesh with None, so the clone lowers."""
    with FakeTensorMode():
        val = torch.empty(4)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = val
    m = graph.placeholder("mesh")
    m.meta["val"] = mesh
    clone = graph.call_function(torch.ops.aten.clone.default, (x,), {"memory_format": m})
    neg = graph.call_function(torch.ops.aten.neg.default, (clone,))
    for node in (clone, neg):
        node.meta["val"] = val
        node.meta["nn_module_stack"] = _block_stack(0)
    graph.output((neg,))
    return torch.fx.GraphModule(nn.Module(), graph)


def _mesh_graph(mesh, nested):
    """N_BLOCKS call sites of a body that takes a DeviceMesh. If ``nested``, the body
    passes the mesh to 2 call sites of an inner body."""
    body = _relu_body(mesh)
    if nested:
        body = _mesh_call_sites(body, mesh, n=2)
    return _mesh_call_sites(body, mesh)


def _opaque_placeholders(gm):
    """The placeholders of gm and of its subgraphs whose value is an opaque object."""
    from torch._library.fake_class_registry import FakeScriptObject

    modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    return [
        p
        for m in modules
        for p in m.graph.find_nodes(op="placeholder")
        if isinstance(p.meta.get("val"), FakeScriptObject)
    ]


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_run_on_bodies_drops_unused_device_mesh(device_mesh, nested):
    # ReplaceDeviceMeshPlaceholders replaces the DeviceMesh input of the graph with None.
    # The body copy must drop its DeviceMesh input and each call site its operand: the
    # importer cannot type the DeviceMesh, and the graph would fall back to eager.
    gm = _mesh_graph(device_mesh, nested)
    original = {m: list(m.graph.nodes) for m in _subgraphs(gm)}
    ReplaceDeviceMeshPlaceholders()(gm)
    run_on_invoke_subgraph_bodies(gm, [])
    assert not _opaque_placeholders(gm)
    modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    sites = [n for m in modules for n in m.graph.nodes if n.target is invoke_subgraph]
    assert len(sites) == (N_BLOCKS + 2 if nested else N_BLOCKS)
    assert all(len(n.args) == 3 for n in sites)
    # The original bodies are not changed: other compiled graphs can share them.
    assert all(list(m.graph.nodes) == nodes for m, nodes in original.items())
    x = torch.randn(4)
    torch.testing.assert_close(gm(x)[0], torch.relu(x))


def test_lower_unused_device_mesh(device_mesh):
    artifact = _lower(_mesh_graph(device_mesh, nested=False))
    text = str(artifact._mlir_module)
    assert text.count("call @invoke_subgraph_") == N_BLOCKS
    assert "!torch" not in text


def _used_mesh_graph(mesh, nested):
    """N_BLOCKS blocks that each call a body that uses the DeviceMesh in an op, then a
    body that does not use it. If ``nested``, the first body passes the mesh to 2 call
    sites of an inner body that uses it."""
    used = _mesh_op_body(mesh)
    if nested:
        used = _mesh_call_sites(used, mesh, n=2)
    return _mesh_call_sites({"used": used, "unused": _relu_body(mesh)}, mesh)


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_used_device_mesh_inlines_region(device_mesh, nested, monkeypatch):
    # The importer cannot type a DeviceMesh body input that an op uses. The call sites of
    # that body are inlined, as with TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1, and the other
    # body stays outlined. Before, the graph fell back to eager.
    from torch_neuronx.neuron_dynamo_backend.fx.passes import inline_invoke_subgraph as mod

    monkeypatch.setattr(mod, "_logged_opaque_inline", False, raising=False)
    with patch.object(mod.logger, "warning") as warning:
        gm = InlineInvokeSubgraph()(_used_mesh_graph(device_mesh, nested)).graph_module
        InlineInvokeSubgraph()(_used_mesh_graph(device_mesh, nested))
    warning.assert_called_once()
    assert "uses an opaque input" in warning.call_args.args[0]
    sites = gm.graph.find_nodes(op="call_function", target=invoke_subgraph)
    assert [n.args[1] for n in sites] == ["unused"] * N_BLOCKS
    # Each inlined op has the module stack of its own call site.
    negs = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.neg.default)
    assert len(negs) == N_BLOCKS * (2 if nested else 1)
    paths = [next(iter(n.meta["nn_module_stack"].values()))[0] for n in negs]
    assert sorted(set(paths)) == [f"L['self'].blocks.{i}" for i in range(N_BLOCKS)]

    text = str(_lower(_used_mesh_graph(device_mesh, nested))._mlir_module)
    assert text.count("call @invoke_subgraph_") == N_BLOCKS
    assert text.count("func.func private") == 1
    assert text.count("stablehlo.negate") == len(negs)
    assert "!torch" not in text


def test_used_device_mesh_matches_inline(device_mesh, monkeypatch):
    # Only the body that uses the DeviceMesh: the StableHLO is the same as in inline mode.
    outline = _lower(_mesh_call_sites(_mesh_op_body(device_mesh), device_mesh))
    monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")
    inline = _lower(_mesh_call_sites(_mesh_op_body(device_mesh), device_mesh))
    assert "call @invoke_subgraph_" not in str(outline._mlir_module)
    assert _op_counts(outline) == _op_counts(inline)


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_returned_device_mesh_stays_outlined(device_mesh, nested):
    # A body that only returns its DeviceMesh input stays outlined. The call site forwards
    # its mesh operand to the uses of that result, and the body copy drops the mesh. If
    # ``nested``, the inner body returns the mesh to the outer body, which returns it.
    body = _relu_body(device_mesh, use_mesh=True)
    if nested:
        body = _mesh_call_sites(body, device_mesh, n=2, return_mesh=True)

    def graph():
        return _mesh_call_sites(body, device_mesh, return_mesh=True)

    gm = InlineInvokeSubgraph()(graph()).graph_module
    ReplaceDeviceMeshPlaceholders()(gm)
    run_on_invoke_subgraph_bodies(gm, [])
    assert not _opaque_placeholders(gm)
    modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
    sites = [n for m in modules for n in m.graph.nodes if n.target is invoke_subgraph]
    assert len(sites) == (N_BLOCKS + 2 if nested else N_BLOCKS)
    assert all(len(n.args) == 3 and len(n.meta["val"]) == 1 for n in sites)
    assert all(len(m.graph.output_node().args[0]) == 1 for m in _subgraphs(gm))
    # The graph returned the mesh. ReplaceDeviceMeshPlaceholders restores it at run time.
    assert len(gm.graph.output_node().args[0]) == 1
    x = torch.randn(4)
    torch.testing.assert_close(gm(x)[0], torch.relu(x))

    text = str(_lower(graph())._mlir_module)
    assert text.count("call @invoke_subgraph_") == N_BLOCKS + (2 if nested else 0)
    assert "!torch" not in text


@pytest.mark.parametrize(
    "mask_in_body",
    [
        True,
        pytest.param(
            False,
            marks=pytest.mark.xfail(
                strict=True, reason="The body gets the mask as an input, so the pass cannot fold it"
            ),
        ),
    ],
    ids=["mask_in_body", "mask_operand"],
)
def test_sdpa_causal_mask_in_body(mask_in_body):
    # SdpaCausalMaskRewrite runs on the Dynamo graph, before AOTAutograd.
    def forward(self, q, mask):
        if mask_in_body:
            mask = torch.ones(D, D, dtype=torch.bool).tril()
        return torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)

    model = _make_model(forward, region=True)
    sdpa = []

    def backend(gm, example_inputs):
        gm = SdpaCausalMaskRewrite()(gm).graph_module
        modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
        sdpa.extend(n for m in modules for n in m.graph.nodes if n.target in _SDPA_TARGETS)
        return gm.forward

    torch._dynamo.reset()
    mask = torch.ones(D, D, dtype=torch.bool).tril()
    torch.compile(model, backend=backend, fullgraph=True)(torch.randn(1, 1, D, 4), mask)
    assert len(sdpa) == 1
    assert sdpa[0].kwargs.get("is_causal") and sdpa[0].kwargs.get("attn_mask") is None


def test_sdpa_causal_mask_not_in_cond_branch():
    # Only the region bodies are rewritten, so a model without a region is unchanged.
    def branch(q):
        mask = torch.ones(D, D, dtype=torch.bool).tril()
        return torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)

    class Model(nn.Module):
        def forward(self, p, q):
            return torch.cond(p.sum() > 0, branch, lambda q: q.clone(), (q,))

    sdpa = []

    def backend(gm, example_inputs):
        gm = SdpaCausalMaskRewrite()(gm).graph_module
        modules = [m for m in gm.modules() if isinstance(m, torch.fx.GraphModule)]
        sdpa.extend(n for m in modules for n in m.graph.nodes if n.target in _SDPA_TARGETS)
        return gm.forward

    torch._dynamo.reset()
    torch.compile(Model(), backend=backend, fullgraph=True)(torch.ones(1), torch.randn(1, 1, D, 4))
    assert len(sdpa) == 1
    assert not sdpa[0].kwargs.get("is_causal") and sdpa[0].kwargs.get("attn_mask") is not None


def _region(forward, region):
    return torch.compiler.nested_compile_region(forward) if region else forward


class _Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(D, D)


def _call_site_model(kind, region):
    """Returns a model whose region call sites differ, with or without the region. The
    class names are the same with and without the region, for the hierarchy."""

    def linear_relu(self, x):
        return self.linear(x).relu()

    def linear_twice(self, x):
        return self.linear(self.linear(x).relu())

    def linear_act(self, x, act):
        return act(self.linear(x))

    forward = {"submodule_twice": linear_twice, "shared_submodule": linear_act}.get(
        kind, linear_relu
    )
    block = type("Block", (_Linear,), {"forward": _region(forward, region)})

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = block()

        def forward(self, x):
            return self.inner(x)

    # A free function region, called from modules of two classes.
    shared = _region(lambda linear, x: linear(x).relu(), region)

    def caller(self, x):
        return shared(self.linear, x)

    class Act(nn.Module):
        def forward(self, x):
            return x.sigmoid() * x

    a, b = (type(name, (_Linear,), {"forward": caller}) for name in "AB")
    calls = {
        "classes": (lambda m, x: m.b(m.a(x)), {"a": a, "b": b}),
        "depths": (lambda m, x: m.w(m.b0(x)), {"b0": block, "w": Wrap}),
        "depths_deep_first": (lambda m, x: m.b0(m.w(x)), {"b0": block, "w": Wrap}),
        "submodule_twice": (lambda m, x: m.b1(m.b0(x)), {"b0": block, "b1": block}),
        "module_twice": (lambda m, x: m.c(m.b(m.b(x))), {"b": block, "c": block}),
        "shared_submodule": (
            lambda m, x: m.b1(m.b0(x, m.act), m.act),
            {"b0": block, "b1": block, "act": Act},
        ),
    }
    call, children = calls[kind]

    class CallSiteModel(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            for name, cls in children.items():
                setattr(self, name, cls())

        def forward(self, x):
            return call(self, x)

    return CallSiteModel()


_COUNT_GAP = pytest.mark.xfail(
    strict=True,
    reason="Only the call-site prefix is moved. The call count of a module that more than "
    "one call site calls stays as at the trace site (Dynamo does not count the calls in a "
    "reused body)",
)


@pytest.mark.parametrize("phase", ["fw", "bw"])
@pytest.mark.parametrize(
    "kind, n_sites",
    [
        ("classes", 2),
        ("depths", 2),
        ("depths_deep_first", 2),
        ("submodule_twice", 2),
        pytest.param("module_twice", 3, marks=_COUNT_GAP),
        pytest.param("shared_submodule", 2, marks=_COUNT_GAP),
    ],
)
def test_call_site_hierarchy_matches_no_region(kind, n_sites, phase, inline):
    x = torch.randn(4, D, requires_grad=True)
    gm = _capture(_call_site_model(kind, region=True), x)[phase]
    no_region = _capture(_call_site_model(kind, region=False), x)[phase]
    assert _invoke_subgraph_count(gm) == n_sites
    assert _invoke_subgraph_count(no_region) == 0
    gm = InlineInvokeSubgraph()(gm).graph_module
    assert _invoke_subgraph_count(gm) == 0
    assert sorted(map(str, _hierarchies(gm))) == sorted(map(str, _hierarchies(no_region)))


class TestRebaseModuleStack:
    """``_rebase_module_stack`` moves a body node stack to a call site."""

    class A(nn.Module):
        pass

    class B(nn.Module):
        pass

    def test_trace_site_keys(self):
        # Traced at a.lin; the call site is b, of another class and depth.
        stack = {"a": ("a", self.A), "a.l": ("a.l", nn.Linear)}
        site = [("w", ("w", self.B)), ("w.b", ("w.b", self.A))]
        new = _rebase_module_stack(stack, site, {("a",), ("w", "w.b")})
        assert new == dict([*site, ("a.l", ("a.l", nn.Linear))])

    def test_class_fallback(self):
        # The trace site is not a call site, for example AOTAutograd inlined it.
        stack = {"a": ("a", self.A), "a.l": ("a.l", nn.Linear)}
        site = [("b", ("b", self.A))]
        new = _rebase_module_stack(stack, site, {("b",)})
        assert new == dict([*site, ("a.l", ("a.l", nn.Linear))])

    def test_warns_if_no_match(self):
        fx_importer._warn_no_rebase.cache_clear()
        stack = {"a": ("a", self.A), "a.l": ("a.l", nn.Linear)}
        site = [("b", ("b", self.B))]
        with patch.object(fx_importer.logger, "warning") as warning:
            assert _rebase_module_stack(stack, site, {("b",)}) is stack
            assert _rebase_module_stack(stack, site, {("b",)}) is stack
        # One time for each call site.
        warning.assert_called_once()
        assert "Cannot move the module stack" in warning.call_args.args[0]

    def test_outside_body_and_empty_stack(self):
        stack = {"a": ("a", self.A)}
        assert _rebase_module_stack(stack, None, {("a",)}) is stack
        assert _rebase_module_stack(None, [("b", ("b", self.A))]) is None


def test_get_attr_operand_of_nested_call_site(inline):
    # A get_attr of the body that is an operand, not the body, of a nested call site.
    inner = make_fx(lambda x, c: (x * c,))(torch.randn(4), torch.randn(4))
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    out = graph.call_function(
        invoke_subgraph, (graph.get_attr("inner"), "inner", x, graph.get_attr("c"))
    )
    graph.output((graph.call_function(operator.getitem, (out, 0)),))
    root = nn.Module()
    root.inner, root.c = inner, torch.full((4,), 3.0)
    body = torch.fx.GraphModule(root, graph)
    outer = make_fx(lambda x: (invoke_subgraph(body, "body", x)[0],))(torch.randn(4))
    for node in outer.graph.find_nodes(op="get_attr"):
        setattr(outer, node.target, body)
    gm = InlineInvokeSubgraph()(outer).graph_module
    assert _invoke_subgraph_count(gm) == 0
    x = torch.randn(4)
    torch.testing.assert_close(gm(x)[0], x * 3)


def test_unexpected_user_raises(inline):
    body = make_fx(lambda x: (x * 2,))(torch.randn(4))
    gm = make_fx(lambda x: (invoke_subgraph(body, "body", x)[0],))(torch.randn(4))
    (node,) = gm.graph.find_nodes(op="call_function", target=invoke_subgraph)
    with gm.graph.inserting_after(node):
        gm.graph.call_function(torch.ops.aten.alias.default, (node,))
    nodes = list(gm.graph.nodes)
    with pytest.raises(RuntimeError, match="unexpected user"):
        InlineInvokeSubgraph()(gm)
    # The pass checks the users first, so the graph is unchanged.
    assert list(gm.graph.nodes) == nodes


# Inference with an input mutation in the region: AOTAutograd keeps the mutation
# (keep_inference_input_mutations, as the Neuron backend), so the call site is
# auto_functionalized_v2(invoke_subgraph, ...).
def _mutate_buf(self, x, buf):
    buf.add_(1)
    return self.linear(x) + buf


def _mutate_x(self, x, buf):
    return self.linear(x.mul_(2)) + buf


def _mutate_both(self, x, buf):
    buf.add_(1)
    x.mul_(3)
    return self.linear(x) + buf


def _mutate_operand(self, x, buf):
    buf.add_(1)
    return self.linear(x) + buf.sum()


_MUTATIONS = {
    "buf": (_mutate_buf, lambda buf: buf),
    "x": (_mutate_x, lambda buf: buf),
    "both": (_mutate_both, lambda buf: buf),
    "slice": (_mutate_operand, lambda buf: buf[2:6]),
    "strided": (_mutate_operand, lambda buf: buf[::2]),
}


def _capture_mutation(kind, region=True):
    forward, view = _MUTATIONS[kind]

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            block = type("Block", (nn.Module,), {"forward": _region(forward, region)})
            self.blocks = nn.ModuleList([block() for _ in range(N_BLOCKS)])
            for b in self.blocks:
                b.linear = nn.Linear(D, D)

        def forward(self, x, buf):
            for b in self.blocks:
                x = b(x, view(buf))
            return x

    graphs = {}

    def compiler(gm, example_inputs):
        graphs["fw"] = gm
        return gm.forward

    torch._dynamo.reset()
    backend = aot_autograd(
        fw_compiler=compiler,
        keep_inference_input_mutations=True,
        decompositions=get_compile_decomposition_table(),
    )
    with torch.no_grad():
        torch.compile(Model(), backend=backend, fullgraph=True)(torch.randn(4, D), torch.zeros(D))
    return graphs["fw"]


def _functionalized_count(gm):
    return sum(_is_functionalized_invoke_subgraph(n) for n in gm.graph.nodes)


@pytest.mark.parametrize("kind", list(_MUTATIONS))
def test_inline_input_mutation_matches_eager(kind, mode):
    gm = _capture_mutation(kind)
    assert _functionalized_count(gm) == N_BLOCKS
    inputs = [torch.randn(n.meta["val"].shape) for n in gm.graph.find_nodes(op="placeholder")]
    ref_inputs = [t.clone() for t in inputs]
    with torch.no_grad():
        ref = gm(*ref_inputs)
        new = InlineInvokeSubgraph()(copy.deepcopy(gm)).graph_module
        out = new(*inputs)
    # Inlined also in the outline mode: a func.func cannot mutate its operands.
    assert _functionalized_count(new) == 0 and _invoke_subgraph_count(new) == 0
    torch.testing.assert_close(out, ref)
    # The graph mutates its inputs (copy_ epilogue) as before.
    torch.testing.assert_close(inputs, ref_inputs)


def _mutated_inputs(gm):
    """The indices of the inputs that the copy_ epilogue of gm mutates."""
    placeholders = gm.graph.find_nodes(op="placeholder")
    copies = gm.graph.find_nodes(op="call_function", target=torch.ops.aten.copy_.default)
    return sorted(placeholders.index(n.args[0]) for n in copies)


@pytest.mark.parametrize("kind", ["buf", "slice"])
def test_lower_input_mutation(kind, mode):
    for region in [True, False]:
        gm = _capture_mutation(kind, region)
        mutated = _mutated_inputs(gm)
        artifact = _lower(gm)
        assert "invoke_subgraph" not in str(artifact._mlir_module)
        # The mutated input aliases an output, as without the region.
        assert len(mutated) == 1
        assert sorted(a.input_index for a in artifact.io_spec.aliases) == mutated


def test_input_mutation_without_fx_passes_raises():
    gm = _capture_mutation("buf")
    with pytest.raises(NotImplementedError, match="mutates an input"):
        check_no_functionalized_invoke_subgraph(gm)
    # The error follows the eager fallback setting like the other lowering failures.
    opts = CompileOptions(target=COMPILE_ONLY_TARGET, run_fx_passes=False)
    with compile_only(opts), pytest.raises(_StableHLOError, match="mutates an input") as err:
        fx_to_stablehlo(gm, None, opts)
    assert isinstance(err.value.original, NotImplementedError)

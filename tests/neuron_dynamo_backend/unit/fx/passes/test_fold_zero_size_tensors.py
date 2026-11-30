"""Unit tests for the FoldZeroSizeTensors FX pass."""

import math

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from torch_neuronx.neuron_dynamo_backend.fx.passes.fold_zero_size_tensors import (
    FoldZeroSizeTensors,
)

aten = torch.ops.aten


def _trace(fn, *inputs):
    return make_fx(fn, tracing_mode="fake")(*inputs)


def _targets(gm):
    return [n.target for n in gm.graph.nodes if n.op == "call_function"]


def _check_matches_eager(fn, *inputs):
    gm = _trace(fn, *inputs)
    result = FoldZeroSizeTensors().call(gm)
    expected = fn(*inputs)
    actual = gm(*inputs)
    for e, a in zip(
        expected if isinstance(expected, tuple) else (expected,),
        actual if isinstance(actual, tuple) else (actual,),
        strict=True,
    ):
        assert a.shape == e.shape and a.dtype == e.dtype
        torch.testing.assert_close(a, e, equal_nan=True)
    return gm, result


def test_empty_output_becomes_empty_strided():
    gm, result = _check_matches_eager(
        lambda x: torch.nn.functional.pad(x, [1, 2], "reflect"), torch.randn(0, 3, 3)
    )
    assert result.modified
    assert _targets(gm) == [aten.empty_strided.default]


@pytest.mark.parametrize(
    ("fn", "fill"),
    [
        (lambda x: x.sum(0), 0.0),
        (lambda x: x.prod(0), 1.0),
        (lambda x: x.mean(0), math.nan),
        (lambda x: x.any(0), False),
    ],
)
def test_reduction_of_empty_input_becomes_full(fn, fill):
    gm, result = _check_matches_eager(fn, torch.randn(0, 5))
    assert result.modified
    assert _targets(gm) == [aten.full.default]
    full = next(n for n in gm.graph.nodes if n.target is aten.full.default)
    assert full.args[1] == fill or (math.isnan(fill) and math.isnan(full.args[1]))


def test_tuple_output_of_empty_input():
    gm, result = _check_matches_eager(
        lambda x: torch.std_mean(x, 0, unbiased=True), torch.randn(0, 5)
    )
    assert result.modified
    assert set(_targets(gm)) == {aten.full.default}


def test_matmul_with_empty_inner_dim_becomes_zeros():
    gm, result = _check_matches_eager(lambda a, b: a @ b, torch.randn(5, 0), torch.randn(0, 3))
    assert result.modified
    assert _targets(gm) == [aten.full.default]


def test_mixed_inputs_keep_the_node():
    gm, result = _check_matches_eager(
        lambda a, b: torch.cat([a, b]), torch.randn(0, 3), torch.randn(2, 3)
    )
    assert not result.modified
    assert aten.cat.default in _targets(gm)


def test_op_that_raises_on_empty_input_keeps_the_node():
    # amax over an empty dimension raises, already in the fake trace. Swap it into a
    # traced sum node to reach the CPU evaluation. The pass must keep the node.
    gm = _trace(lambda x: aten.sum.dim_IntList(x, [1]), torch.randn(5, 0))
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    node.target = aten.amax.default
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified
    assert _targets(gm) == [aten.amax.default]


def test_non_empty_graph_is_unchanged():
    gm = _trace(lambda x: torch.nn.functional.elu(x).sum(), torch.randn(4, 3))
    before = _targets(gm)
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified
    assert _targets(gm) == before


def test_random_op_is_kept():
    gm = _trace(lambda x: torch.rand_like(x), torch.randn(0, 3))
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified


def test_large_output_of_empty_input_is_kept():
    n = 1 << 11
    gm = _trace(lambda a, b: a @ b, torch.randn(n, 0), torch.randn(0, n))
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified


def _fake(*shape, dtype=torch.float32):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        return torch.empty(*shape, dtype=dtype)


def _all_reduce(graph, x):
    node = graph.call_function(torch.ops._c10d_functional.all_reduce.default, (x, "sum", "0"))
    node.meta["val"] = x.meta["val"]
    return node


def test_collective_with_empty_output_is_kept():
    # Every rank must run the collective, also when its tensor is empty.
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _fake(0, 4)
    graph.output(_all_reduce(graph, x))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified
    assert torch.ops._c10d_functional.all_reduce.default in _targets(gm)


def test_dead_collective_is_kept_when_another_node_folds():
    gm = _trace(lambda x: x.sum(0), torch.randn(0, 5))
    graph = gm.graph
    x = next(n for n in graph.nodes if n.op == "placeholder")
    out = next(n for n in graph.nodes if n.op == "output")
    with graph.inserting_before(out):
        _all_reduce(graph, x)
    result = FoldZeroSizeTensors().call(gm)
    assert result.modified
    assert torch.ops._c10d_functional.all_reduce.default in _targets(gm)


def test_non_contiguous_output_is_kept():
    # full gives a contiguous tensor, so it cannot replace an output with other strides.
    gm = _trace(lambda x: x.sum(0), torch.randn(0, 5, 3))
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    node.meta["val"] = _fake(3, 5).t()
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified


def test_input_without_metadata_is_not_evaluated():
    gm = _trace(lambda a, b: a @ b, torch.randn(5, 0), torch.randn(0, 3))
    b = [n for n in gm.graph.nodes if n.op == "placeholder"][1]
    del b.meta["val"]
    result = FoldZeroSizeTensors().call(gm)
    assert not result.modified


def test_failed_evaluation_still_folds_empty_outputs():
    gm = _trace(lambda x: torch.std_mean(x, 0, unbiased=True), torch.randn(0, 5))
    node = next(n for n in gm.graph.nodes if n.target is aten.std_mean.correction)
    # Make the CPU evaluation raise, and make the second output empty.
    node.target = aten.amax.default
    node.meta["val"] = (node.meta["val"][0], _fake(0))
    second = next(u for u in node.users if u.args[1] == 1)
    second.meta["val"] = node.meta["val"][1]
    result = FoldZeroSizeTensors().call(gm)
    assert result.modified
    assert aten.amax.default in _targets(gm)
    assert aten.empty_strided.default in _targets(gm)


def test_replacement_keeps_node_metadata():
    gm = _trace(lambda x: x.sum(0), torch.randn(0, 5))
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    node.meta["stack_trace"] = "model.py, line 1"
    FoldZeroSizeTensors().call(gm)
    full = next(n for n in gm.graph.nodes if n.target is aten.full.default)
    assert full.meta["stack_trace"] == "model.py, line 1"

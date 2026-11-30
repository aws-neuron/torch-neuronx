"""Sum an accumulating index_put with few target rows as a one-hot matmul.

``index_put(x[E, D], [idx[N]], v[N, D], accumulate=True)`` lowers to an in-graph scatter.
neuronx-cc runs the scatter as a serial loop, and the scatter adds in the dtype of ``x``.
When many source rows go to few target rows, as in the GPT-OSS expert-bias gradient
(``N`` routed rows into ``E + 1`` bias rows), the pass replaces the node with the
``Form.ROWS`` sum of ``torch_neuronx.python_ops.one_hot_reduce``. That module sets the
shape limits, the precision and the result for negative indices and non-finite values.
"""

from __future__ import annotations

import logging

import torch
from torch._dynamo.utils import counters
from torch.fx import Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass
from torch_neuronx.python_ops import one_hot_reduce

logger = logging.getLogger(__name__)
aten = torch.ops.aten


def _val(n):
    return n.meta.get("val") if isinstance(n, Node) else None


def rows_form(x: Node, index: Node, src: Node) -> bool:
    """Whether ``x.index_add(0, index, src)`` has the ``Form.ROWS`` one-hot sum."""
    vals = [_val(n) for n in (x, index, src)]
    if not all(isinstance(t, torch.Tensor) for t in vals):
        return False
    return one_hot_reduce.plan(vals[0], 0, vals[1], vals[2]) is one_hot_reduce.Form.ROWS


_ZERO_FILLS = {aten.zeros.default, aten.zeros_like.default, aten.new_zeros.default}
_FILLS = {aten.full.default: 1, aten.full_like.default: 1, aten.new_full.default: 2}


def is_zero(n) -> bool:
    """Whether node ``n`` is a fresh +0.0 tensor (zeros, or a full of 0)."""
    if not isinstance(n, Node) or n.op != "call_function":
        return False
    if n.target in _ZERO_FILLS:
        return True
    pos = _FILLS.get(n.target)
    value = n.args[pos] if pos is not None and len(n.args) > pos else None
    return isinstance(value, int | float) and value == 0 and str(value) != "-0.0"


def emit_rows_sum(
    graph: torch.fx.Graph, anchor: Node, x: Node, index: Node, src: Node, *, wrap: bool
) -> Node:
    """Insert the ``Form.ROWS`` sum of ``x``, ``index`` and ``src`` before ``anchor``.

    The inputs of a graph can carry another fake mode or device than its outputs. So the
    helper is traced on inputs that are remade in the fake mode of ``anchor``, on its device.
    The trace uses the AOT decompositions, so that it emits only ops that torch-mlir lowers.
    """
    from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table

    out = _val(anchor)
    x_zero = is_zero(x)
    with out.fake_mode:
        fakes = [
            torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=out.device)
            for v in (_val(x), _val(index), _val(src))
        ]
        sub = make_fx(
            lambda a, i, s: one_hot_reduce.apply(
                one_hot_reduce.Form.ROWS, a, i, s, wrap=wrap, x_zero=x_zero
            ),
            decomposition_table=get_compile_decomposition_table(),
        )(*fakes)
    placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
    env = dict(zip(placeholders, (x, index, src), strict=True))
    result = None
    with graph.inserting_before(anchor):
        for n in sub.graph.nodes:
            if n.op == "call_function":
                env[n] = graph.node_copy(n, lambda a: env[a])
            elif n.op == "output":
                result = env[n.args[0]]
            elif n.op != "placeholder":
                raise RuntimeError(f"emit_rows_sum: {n.op} node {n.name} is not supported.")
    return result


def _eligible(node: Node) -> bool:
    if node.op != "call_function" or node.target is not aten.index_put.default:
        return False
    accumulate = node.args[3] if len(node.args) > 3 else node.kwargs.get("accumulate", False)
    if accumulate is not True or len(node.args) < 3:
        return False
    x, indices, v = node.args[:3]
    if not isinstance(indices, list | tuple) or len(indices) != 1:
        return False
    out, xv = _val(node), _val(x)
    if not isinstance(out, torch.Tensor) or not isinstance(xv, torch.Tensor):
        return False
    return xv.shape == out.shape and xv.dtype == out.dtype and rows_form(x, indices[0], v)


class IndexPutOneHotMatmul(NeuronFXPass):
    """Rewrite a few-target accumulating ``index_put`` as a one-hot matmul.

    Args:
        state (NeuronFXPassState, optional): Shared FX-pass state used for artifact dumping.
            Defaults to ``None``.
    """

    runs_on_region_bodies = True

    def call(self, gm: torch.fx.GraphModule) -> PassResult:
        """Rewrite the eligible ``index_put`` nodes of ``gm``.

        Args:
            gm (torch.fx.GraphModule): Post-AOT graph module to update in place.

        Returns:
            PassResult: Graph module and whether a node changed.
        """
        graph = gm.graph
        modified = False
        for node in [n for n in graph.nodes if _eligible(n)]:
            x, (idx,), v = node.args[:3]
            new = emit_rows_sum(graph, node, x, idx, v, wrap=True)
            node.replace_all_uses_with(new)
            graph.erase_node(node)
            counters["neuron"]["index_put_one_hot"] += 1
            logger.debug(f"IndexPutOneHotMatmul: {node.name} shape={tuple(_val(new).shape)}")
            modified = True
        if modified:
            graph.lint()
            gm.recompile()
        return PassResult(gm, modified=modified)

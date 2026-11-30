"""
Fold the FX nodes whose values do not depend on tensor data, because of a zero-size tensor.

Two cases need no device computation:

* An output with zero elements carries no data. Replace it with ``empty_strided`` of the
  same metadata. torch-mlir and neuronx-cc fail on some zero-size operands, for example
  the reflect pad of a ``(0, 3, 3)`` tensor.
* An op whose tensor inputs all have zero elements can still have an output that is not
  empty, for example ``sum`` or ``std_mean`` over a ``(0, 5)`` tensor. That value depends
  only on the shapes, so the pass evaluates the op on CPU and replaces the output with
  ``full``. The CPU result is the PyTorch reference, so the pass needs no table of
  identity values.

The pass needs static shapes. It changes only functional ATen ops: it skips views, mutating
ops, random ops, and ops of other namespaces, for example collectives. A collective must run
on every rank, also when the tensor of one rank is empty.
"""

import logging
import operator

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.passes.infra.pass_base import PassResult
from torch.utils._pytree import tree_flatten, tree_map

from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass

logger = logging.getLogger(__name__)

aten = torch.ops.aten

_NOT_EVALUATED = object()
_EVALUATION_FAILED = object()

# The CPU evaluation materializes all outputs on the host. Keep nodes with a larger output.
_MAX_EVALUATED_NUMEL = 1 << 20


def _is_static_tensor(v) -> bool:
    return isinstance(v, torch.Tensor) and all(isinstance(d, int) for d in v.shape)


def _is_foldable_op(node: torch.fx.Node) -> bool:
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return False
    if node.target.namespace != "aten":
        return False
    schema = node.target._schema
    if schema.is_mutable or any(r.alias_info is not None for r in schema.returns):
        return False
    return torch.Tag.nondeterministic_seeded not in node.target.tags


def _can_evaluate_on_cpu(node: torch.fx.Node) -> bool:
    """Return True if every tensor input is empty and every output is small enough."""
    inputs = [a for a in tree_flatten((node.args, node.kwargs))[0] if isinstance(a, torch.fx.Node)]
    vals = [a.meta.get("val") for a in inputs]
    # An input without metadata can be a tensor that is not empty.
    if any(v is None for v in vals):
        return False
    tensors = [v for v in vals if isinstance(v, torch.Tensor)]
    if not tensors or not all(_is_static_tensor(v) and v.numel() == 0 for v in tensors):
        return False
    outputs = [v for v in tree_flatten(node.meta.get("val"))[0] if isinstance(v, torch.Tensor)]
    return all(_is_static_tensor(v) and v.numel() <= _MAX_EVALUATED_NUMEL for v in outputs)


def _uniform_value(t):
    """Return the one value of ``t`` as a Python scalar, or ``None`` if the values differ."""
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    flat = t.reshape(-1)
    first = flat[0]
    same = (flat == first) | (torch.isnan(flat) & torch.isnan(first))
    return first.item() if bool(same.all()) else None


def _evaluate_on_cpu(node: torch.fx.Node):
    """Run ``node`` on CPU with empty tensors of the input metadata.

    Returns:
        The uniform value of each output as a Python scalar (``None`` where the values
        differ), in the structure of the op result.
    """

    def to_cpu(a):
        if isinstance(a, torch.fx.Node):
            v = a.meta.get("val")
            return torch.empty(v.shape, dtype=v.dtype) if isinstance(v, torch.Tensor) else v
        if isinstance(a, torch.device):
            return torch.device("cpu")
        return a

    # The backend runs the passes in a fake mode. The evaluation needs real tensors.
    with unset_fake_temporarily():
        result = node.target(*tree_map(to_cpu, node.args), **tree_map(to_cpu, node.kwargs))
        if isinstance(result, tuple | list):
            return [_uniform_value(r) for r in result]
        return _uniform_value(result)


class FoldZeroSizeTensors(NeuronFXPass):
    """Replace zero-size computations with ``empty_strided`` and ``full`` nodes.

    Args:
        state (NeuronFXPassState, optional): Shared FX-pass state used for artifact dumping.
            Defaults to ``None``.
    """

    runs_on_region_bodies = True

    def call(self, gm: torch.fx.GraphModule) -> PassResult:
        """Fold the zero-size computations of an FX graph.

        Args:
            gm (torch.fx.GraphModule): FX graph module to update.

        Returns:
            PassResult: Graph module and whether any node changed.
        """
        graph = gm.graph
        replaced: list[torch.fx.Node] = []

        for node in list(graph.nodes):
            if not _is_foldable_op(node):
                continue
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor):
                outputs = [(node, val)]
            elif isinstance(val, tuple | list) and all(
                u.target is operator.getitem for u in node.users
            ):
                outputs = [(u, val[u.args[1]]) for u in node.users]
            else:
                continue

            cpu_result = _NOT_EVALUATED
            for out_node, out_val in outputs:
                if not _is_static_tensor(out_val):
                    continue
                if out_val.numel() == 0:
                    target = aten.empty_strided.default
                    args = (list(out_val.shape), list(out_val.stride()))
                else:
                    # full always gives a contiguous tensor.
                    if not out_val.is_contiguous() or not _can_evaluate_on_cpu(node):
                        continue
                    if cpu_result is _NOT_EVALUATED:
                        try:
                            cpu_result = _evaluate_on_cpu(node)
                        except Exception as e:
                            # The op raises on an empty input, for example amax. Keep its
                            # non-empty outputs, so that the backend reports the error.
                            logger.debug(f"Node {node.name}: CPU evaluation failed: {e}")
                            cpu_result = _EVALUATION_FAILED
                    if cpu_result is _EVALUATION_FAILED:
                        continue
                    value = cpu_result if out_node is node else cpu_result[out_node.args[1]]
                    if value is None:
                        continue
                    target = aten.full.default
                    args = (list(out_val.shape), value)

                with graph.inserting_before(out_node):
                    new = graph.call_function(
                        target, args, {"dtype": out_val.dtype, "device": out_val.device}
                    )
                new.meta = dict(out_node.meta)
                new.meta["val"] = out_val
                out_node.replace_all_uses_with(new)
                replaced.append(out_node)
                logger.debug(f"Node {out_node.name}: folded zero-size computation to {target}")

        if replaced:
            _erase_dead_nodes(graph, replaced)
            graph.lint()
            gm.recompile()

        return PassResult(gm, modified=bool(replaced))


def _erase_dead_nodes(graph: torch.fx.Graph, roots: list[torch.fx.Node]) -> None:
    """Erase the replaced nodes and their inputs that become unused.

    Only nodes that the pass can fold are erased. A dead collective, for example, stays,
    because removing it on one rank changes the behavior of the other ranks.
    """
    root_set = set(roots)
    erased: set[torch.fx.Node] = set()
    worklist = list(roots)
    while worklist:
        node = worklist.pop()
        if node in erased or node.users or node.op == "placeholder":
            continue
        if node not in root_set and not (_is_foldable_op(node) or node.target is operator.getitem):
            continue
        inputs = list(node.all_input_nodes)
        graph.erase_node(node)
        erased.add(node)
        worklist.extend(inputs)

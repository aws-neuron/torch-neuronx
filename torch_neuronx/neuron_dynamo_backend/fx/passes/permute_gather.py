"""Keep the MoE token-dispatch gradient off a serial in-graph scatter-add.

neuronx-cc lowers an accumulating in-graph scatter (``index_put(accumulate=True)``)
to a serial GpSimd loop. ``src[order]`` / ``src.index_select(0, order)``, where
``order`` is the index output of an argsort or sort of a 1-D tensor and
``order.numel() == src.shape[0]``, is a permutation gather whose autograd backward is
``index_put(zeros, [order], grad, accumulate=True)``. ``PermutationGatherRewrite``
routes it to ``neuron_fx::permute_gather``, whose backward is
``index_put(..., accumulate=False)``. Every slot is written exactly once, so the
result is bitwise the same. The pass runs pre-AOT, on the Dynamo graph, because that
is where the argsort that proves the permutation is visible.
"""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass


@torch.library.custom_op("neuron_fx::permute_gather", mutates_args=())
def permute_gather(src: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    return src.index_select(0, order)


@permute_gather.register_fake
def _(src, order):
    return src.new_empty((order.shape[0], *src.shape[1:]))


def _setup_context(ctx, inputs, output):
    src, order = inputs
    ctx.n = src.shape[0]
    ctx.save_for_backward(order)


def _backward(ctx, grad):
    (order,) = ctx.saved_tensors
    out = grad.new_zeros((ctx.n, *grad.shape[1:]))
    return out.index_put((order,), grad, accumulate=False), None


permute_gather.register_autograd(_backward, setup_context=_setup_context)
PERMUTE_GATHER = torch.ops.neuron_fx.permute_gather.default


def permute_gather_decomp(src, order):
    return src.index_select(0, order)


def _example(n):
    return n.meta.get("example_value", n.meta.get("val")) if isinstance(n, fx.Node) else None


_IDENTITY_METHODS = {"to_local", "wait", "clone", "detach", "contiguous"}


def _is_1d_sort_index(n) -> bool:
    """True when ``n`` is the index output of an argsort or sort of a 1-D tensor."""
    while isinstance(n, fx.Node) and n.op == "call_method" and n.target in _IDENTITY_METHODS:
        n = n.args[0]
    if not isinstance(n, fx.Node):
        return False
    src = None
    if (n.op == "call_function" and n.target is torch.argsort) or (
        n.op == "call_method" and n.target == "argsort"
    ):
        src = n.args[0] if n.args else n.kwargs.get("input")
    elif n.op == "call_function" and n.target is operator.getitem and n.args[1] == 1:
        s = n.args[0]
        if isinstance(s, fx.Node) and (
            (s.op == "call_function" and s.target is torch.sort)
            or (s.op == "call_method" and s.target == "sort")
        ):
            src = s.args[0] if s.args else s.kwargs.get("input")
    v = _example(src)
    return isinstance(v, torch.Tensor) and v.dim() == 1


def _is_dtensor(v) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(v, DTensor)


_INPLACE_OPERATORS = "add sub mul truediv floordiv mod pow and or xor lshift rshift matmul".split()
_OPERATOR_INPLACE = {getattr(operator, f"i{op}") for op in _INPLACE_OPERATORS} | {operator.setitem}
_DUNDER_INPLACE = {f"__i{op}__" for op in _INPLACE_OPERATORS} | {"__setitem__"}
# These can return their input itself.
_MAY_RETURN_SELF = {"to_local", "wait", "to", "type", "type_as", "long", "int"}


def _aten_schemas(name: str):
    if not name:
        return []
    try:
        packet = getattr(torch.ops.aten, name)
    except Exception:
        return []
    if not isinstance(packet, torch._ops.OpOverloadPacket):
        return []
    return [getattr(packet, o)._schema for o in packet.overloads()]


def _alias_use(user: fx.Node, a: fx.Node):
    """Return "write" if ``user`` can mutate ``a``, "view" if it can alias ``a``, else None."""
    if user.op not in ("call_function", "call_method"):
        return None
    t = user.target
    name = t if isinstance(t, str) else getattr(t, "__name__", "")
    is_self = bool(user.args) and user.args[0] is a
    if t in _OPERATOR_INPLACE or name in _DUNDER_INPLACE:
        return "write" if is_self else None
    out = user.kwargs.get("out")
    if out is a or (isinstance(out, tuple | list) and any(o is a for o in out)):
        return "write"
    if t is operator.getitem or name in _MAY_RETURN_SELF:
        return "view" if is_self else None
    schemas = [t._schema] if isinstance(t, torch._ops.OpOverload) else _aten_schemas(name)
    if not schemas:
        return "write" if is_self and name.endswith("_") and not name.startswith("_") else None
    use = None
    for schema in schemas:
        params = schema.arguments
        slots = [params[i] for i, x in enumerate(user.args) if x is a and i < len(params)]
        slots += [p for p in params if user.kwargs.get(p.name) is a]
        for p in slots:
            if p.alias_info is not None:
                if p.alias_info.is_write:
                    return "write"
                use = "view"
    return use


def _has_inplace_user(order: fx.Node) -> bool:
    """True when an op can mutate ``order`` or a tensor that shares its storage."""
    base = order
    while (
        base.args
        and isinstance(base.args[0], fx.Node)
        and isinstance(_example(base.args[0]), torch.Tensor)
        and _alias_use(base, base.args[0]) == "view"
    ):
        base = base.args[0]
    seen, todo = set(), [base]
    while todo:
        a = todo.pop()
        if a in seen:
            continue
        seen.add(a)
        for user in a.users:
            use = _alias_use(user, a)
            if use == "write":
                return True
            if use == "view":
                todo.append(user)
    return False


def _gather_operands(n: fx.Node):
    if n.op == "call_function" and n.target is operator.getitem and isinstance(n.args[1], fx.Node):
        return n.args[0], n.args[1]
    is_index_select = (n.op == "call_method" and n.target == "index_select") or (
        n.op == "call_function" and n.target is torch.index_select
    )
    if is_index_select and len(n.args) == 3 and n.args[1] == 0:
        return n.args[0], n.args[2]
    return None


def rewrite_permutation_gathers(gm: fx.GraphModule) -> bool:
    """Route the permutation gathers of ``gm`` and its nested graphs to ``permute_gather``."""
    changed = False
    for m in gm.modules():
        if not isinstance(m, fx.GraphModule):
            continue
        hit = False
        for n in list(m.graph.nodes):
            operands = _gather_operands(n)
            if operands is None:
                continue
            src, order = operands
            s, o = _example(src), _example(order)
            if not (isinstance(s, torch.Tensor) and isinstance(o, torch.Tensor)):
                continue
            if _is_dtensor(s) or _is_dtensor(o) or not s.dtype.is_floating_point:
                continue
            if s.dim() < 1 or o.dim() != 1 or not statically_known_true(o.shape[0] == s.shape[0]):
                continue
            # The backward reads the saved ``order``. An in-place change to it gives wrong indices.
            if not _is_1d_sort_index(order) or _has_inplace_user(order):
                continue
            with m.graph.inserting_before(n):
                new = m.graph.call_function(PERMUTE_GATHER, (src, order))
            new.meta.update(n.meta)
            n.replace_all_uses_with(new)
            m.graph.erase_node(n)
            counters["neuron"]["permute_gather"] += 1
            hit = True
        if hit:
            m.recompile()
            changed = True
    return changed


class PermutationGatherRewrite(NeuronFXPass):
    """Route permutation gathers to an op with a non-accumulating backward."""

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        return PassResult(graph_module, rewrite_permutation_gathers(graph_module))

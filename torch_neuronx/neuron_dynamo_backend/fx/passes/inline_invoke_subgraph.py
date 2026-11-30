"""
Inline the invoke_subgraph HOP (torch.compiler.nested_compile_region) before the FX passes.

By default each body is imported one time as a private function, and each call site
is a func.call. Then this pass inlines only the mutation form below, and
``run_on_invoke_subgraph_bodies`` runs the passes that change only single nodes on the
bodies (see post_aot_processing). The importer cannot type an opaque body input, for
example a DeviceMesh. So this pass also inlines the call sites of a body that uses an
opaque input in an op (see ``_opaque_use_call_sites``).

With TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1 the importer imports the body at each call
site. The other post-AOT passes only look at the nodes of the top-level graph, so this
pass inlines each call site first, and the other passes see the ops of the bodies as
without the region.

All call sites share one body, traced at one call site. Each inlined node gets the
module stack of its own call site (see ``_rebase_module_stack``). The pass does not
change the body graph modules, because other compiled graphs can share them.

In inference, a region that mutates an input is an
``auto_functionalized_v2(invoke_subgraph, ...)`` call site. The pass inlines it in
functional form: the body's copy_ to a mutated input becomes the new value of that
input, and the call site returns the new values of the mutated bases after the body
outputs, as ``auto_functionalized_v2`` does. A func.func cannot mutate its operands,
so this form is inlined also by default.
"""

import logging
import operator

import torch
import torch.utils._pytree as pytree
from torch._higher_order_ops.auto_functionalize import (
    AliasViewInfo,
    AsStridedViewInfo,
    NotView,
    SliceViewInfo,
    get_mutable_args_from_schema,
    read_view_information_from_args,
)
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.node import map_aggregate, map_arg
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import (
    _module_stack,
    _rebase_module_stack,
    _stack_keys,
    inline_invoke_subgraph,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass

logger = logging.getLogger(__name__)

_MODULE_STACK_KEYS = ("nn_module_stack", "fwd_nn_module_stack")


def _is_invoke_subgraph(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and node.target is torch.ops.higher_order.invoke_subgraph


def _is_functionalized_invoke_subgraph(node: torch.fx.Node) -> bool:
    """Whether ``node`` is auto_functionalized_v2(invoke_subgraph, ...): a region call
    site that mutates an input, in inference."""
    return (
        node.op == "call_function"
        and node.target is torch.ops.higher_order.auto_functionalized_v2
        and node.args[0] is torch.ops.higher_order.invoke_subgraph
    )


def _is_call_site(node: torch.fx.Node) -> bool:
    return _is_invoke_subgraph(node) or _is_functionalized_invoke_subgraph(node)


def _subgraph_attr(node: torch.fx.Node) -> torch.fx.Node:
    """The get_attr node of the body of call site ``node``."""
    return node.args[0] if _is_invoke_subgraph(node) else node.kwargs["subgraph"]


def _body(gm: torch.fx.GraphModule, node: torch.fx.Node) -> torch.fx.GraphModule:
    return operator.attrgetter(_subgraph_attr(node).target)(gm)


def _uses_as_attr(user: torch.fx.Node, attr: torch.fx.Node) -> bool:
    """Whether call site ``user`` uses get_attr ``attr`` as its body or schema, which the
    pass does not copy."""
    if _is_invoke_subgraph(user):
        return user.args[0] is attr
    if _is_functionalized_invoke_subgraph(user):
        return attr in (user.kwargs.get("subgraph"), user.kwargs.get("_op_schema"))
    return False


def _trace_sites(gm: torch.fx.GraphModule, sites: dict | None = None) -> dict[int, set]:
    """Return the module stack keys of the call sites of each body of ``gm`` and of its
    nested bodies, by id of the body."""
    sites = {} if sites is None else sites
    for node in gm.graph.nodes:
        if not _is_call_site(node):
            continue
        body = _body(gm, node)
        new = id(body) not in sites
        sites.setdefault(id(body), set()).add(_stack_keys(_module_stack(node)))
        if new:
            _trace_sites(body, sites)
    return sites


def _replace_uses(node: torch.fx.Node, value) -> None:
    """Replace the uses of ``node`` with ``value``, a node or None."""
    if isinstance(value, torch.fx.Node):
        node.replace_all_uses_with(value)
        return
    for user in list(node.users):
        user.args = map_arg(user.args, lambda n: value if n is node else n)
        user.kwargs = map_arg(user.kwargs, lambda n: value if n is node else n)


def _check_users(node: torch.fx.Node) -> None:
    for user in node.users:
        if user.target is not operator.getitem:
            raise RuntimeError(
                f"InlineInvokeSubgraph: unexpected user {user.format_node()} of {node.name}. "
                "The results of a nested_compile_region call site must be used by getitem."
            )


class InlineInvokeSubgraph(NeuronFXPass):
    """Inline each invoke_subgraph call site, with the module stack of the call site."""

    runs_on_region_bodies = False

    def call(self, gm: torch.fx.GraphModule) -> PassResult:
        outline = not inline_invoke_subgraph()
        # Outline mode: the call sites of a body that uses an opaque input are inlined.
        opaque = _opaque_use_call_sites(gm) if outline else set()
        forwarded = _forward_trivial_outputs(gm) if outline else False
        nodes = [
            n
            for n in gm.graph.nodes
            if _is_functionalized_invoke_subgraph(n)
            or (_is_invoke_subgraph(n) and (not outline or n in opaque))
        ]
        if not nodes:
            if forwarded:
                gm.graph.lint()
                gm.recompile()
            return PassResult(gm, modified=forwarded)
        for node in nodes:
            _check_users(node)

        attrs = {_subgraph_attr(node) for node in nodes}
        attrs |= {node.kwargs["_op_schema"] for node in nodes if "_op_schema" in node.kwargs}
        # Get_attr targets of the bodies, moved to gm: (id(body), target) -> new target.
        self._attrs: dict[tuple[int, str], str] = {}
        self._trace_sites = _trace_sites(gm)
        for node in nodes:
            call_site = list((_module_stack(node) or {}).items())
            with gm.graph.inserting_before(node):
                outputs = self._inline_call(gm, gm, node, lambda n: n, call_site)
            for user in list(node.users):
                # A body output can be None, for example the gradient of a buffer.
                _replace_uses(user, outputs[user.args[1]])
                gm.graph.erase_node(user)
            gm.graph.erase_node(node)

        for node in attrs:
            if not node.users:
                gm.graph.erase_node(node)
                if isinstance(getattr(gm, node.target, None), torch.nn.Module):
                    gm.delete_submodule(node.target)

        logger.debug(f"Inlined {len(nodes)} invoke_subgraph call site(s)")
        gm.graph.lint()
        gm.recompile()
        return PassResult(gm, modified=True)

    def _inline_call(self, gm, owner, node, value, call_site):
        """Inline call site ``node`` of graph module ``owner`` before the insertion point
        of ``gm.graph``, and return the values of its results. ``value`` maps a node of
        ``owner`` to its value in ``gm``."""
        body = _body(owner, node)
        if _is_invoke_subgraph(node):
            return self._inline(gm, body, map_arg(node.args[2:], value), call_site)
        return self._inline_functionalized(gm, owner, node, body, value, call_site)

    def _inline(self, gm, body, operands, call_site, mutated=None):
        """Copy the nodes of ``body`` before the insertion point of ``gm.graph``, and
        return the values of the body outputs.

        If ``mutated`` is a dict, it maps the index of each mutated operand to its new
        value: the body's copy_ to that operand is not copied.
        """
        placeholders = body.graph.find_nodes(op="placeholder")
        env = dict(zip(placeholders, operands, strict=True))
        indices = {p: i for i, p in enumerate(placeholders)}
        trace_sites = self._trace_sites.get(id(body), ())
        for sub in body.graph.nodes:
            if sub.op == "placeholder":
                continue
            if sub.op == "output":
                return list(map_arg(sub.args[0], env.__getitem__))
            if _is_call_site(sub):
                # A nested call site is first moved to the call site of this body.
                stack = _rebase_module_stack(_module_stack(sub), call_site, trace_sites)
                env[sub] = self._inline_call(
                    gm, body, sub, env.__getitem__, list((stack or {}).items())
                )
                continue
            if sub.op == "call_function" and sub.target is operator.getitem:
                value = env[sub.args[0]]
                if isinstance(value, list):
                    # A result of a nested call site.
                    env[sub] = value[sub.args[1]]
                    continue
            if sub.op == "get_attr" and sub.users and all(_uses_as_attr(u, sub) for u in sub.users):
                # Only nested call sites use it; they are inlined.
                continue
            if mutated is not None and sub.target is torch.ops.aten.copy_.default:
                dst, src = sub.args
                if dst in indices:
                    # The new value of a mutated operand.
                    new = _functional_copy(gm, env[dst], env[src], sub)
                    mutated[indices[dst]] = new
                    env[dst] = env[sub] = new
                    continue

            new = gm.graph.node_copy(sub, env.__getitem__)
            if sub.op == "get_attr":
                new.target = self._move_attr(gm, body, sub.target)
            for key in _MODULE_STACK_KEYS:
                if key in new.meta:
                    new.meta[key] = _rebase_module_stack(new.meta[key], call_site, trace_sites)
            env[sub] = new
        raise RuntimeError(f"InlineInvokeSubgraph: invoke_subgraph body {body} has no output node")

    def _inline_functionalized(self, gm, owner, node, body, value, call_site):
        """Inline ``auto_functionalized_v2(invoke_subgraph, ...)``. Its results are the
        body outputs, then the new values of ``_all_bases``."""
        kwargs = dict(node.kwargs)
        if kwargs.pop("_only_clone_these_bases", None) is not None:
            raise RuntimeError(
                f"InlineInvokeSubgraph: {node.name} has _only_clone_these_bases, which "
                "only Inductor sets"
            )
        schema = kwargs.pop("_op_schema")
        schema = pytree.tree_unflatten([], operator.attrgetter(schema.target)(owner)).schema
        bases = map_arg(kwargs.pop("_all_bases"), value)
        names, types = get_mutable_args_from_schema(schema)
        views = read_view_information_from_args(names, types, kwargs, bases)
        operand_names = [a.name for a in schema.arguments][2:]  # after subgraph, identifier

        operands = []
        for name in operand_names:
            if name not in views:
                operands.append(map_arg(kwargs[name], value))
                continue
            # Mutated operand: a view of the base, before the mutation.
            info = views[name]
            if not isinstance(info, NotView | AliasViewInfo | SliceViewInfo | AsStridedViewInfo):
                raise RuntimeError(
                    f"InlineInvokeSubgraph: unsupported mutated operand {name} of {node.name}"
                )
            base = bases[info.base_index]
            if isinstance(info, SliceViewInfo):
                args = (base, info.dim, info.start, info.end)
                base = _call(gm, torch.ops.aten.slice.Tensor, args, node)
            elif isinstance(info, AsStridedViewInfo):
                args = (base, info.size, info.stride, info.storage_offset)
                base = _call(gm, torch.ops.aten.as_strided.default, args, node)
            operands.append(base)

        mutated = {}
        outputs = self._inline(gm, body, operands, call_site, mutated)
        if set(mutated) != {operand_names.index(name) for name in views}:
            raise RuntimeError(
                f"InlineInvokeSubgraph: the body of {node.name} must copy_ to each mutated "
                "operand once"
            )

        # The new value of each base, after the mutations in the body order.
        new_bases = list(bases)
        for index, new in mutated.items():
            info = views[operand_names[index]]
            base = new_bases[info.base_index]
            if isinstance(info, SliceViewInfo):
                args = (base, new, info.dim, info.start, info.end)
                new = _call(gm, torch.ops.aten.slice_scatter.default, args, node)
            elif isinstance(info, AsStridedViewInfo):
                args = (base, new, info.size, info.stride, info.storage_offset)
                new = _call(gm, torch.ops.aten.as_strided_scatter.default, args, node)
            new_bases[info.base_index] = new
        return outputs + new_bases

    def _move_attr(self, gm, body, target: str) -> str:
        """Register attribute ``target`` of ``body`` on ``gm`` one time, and return its
        name on ``gm``."""
        key = (id(body), target)
        if key not in self._attrs:
            name = target.replace(".", "_")
            i = 0
            while hasattr(gm, name):
                name = f"{target.replace('.', '_')}_{i}"
                i += 1
            value = operator.attrgetter(target)(body)
            if isinstance(value, torch.nn.Module):
                gm.add_submodule(name, value)
            else:
                setattr(gm, name, value)
            self._attrs[key] = name
        return self._attrs[key]


def _forward_trivial_outputs(gm: torch.fx.GraphModule) -> bool:
    """Outline mode: replace each use of a call-site result that is a body input or None
    with that call-site operand or None.

    For example, the forward body returns the weights that the backward saves. Then the
    graph returns the weight inputs, as in the inline mode, and FunctionalizeCopyInplace
    finds them as pass-through outputs (buffer reuse), and RemoveNoneOutputs removes the
    None outputs. The body is not changed.
    """
    modified = False
    for node in [n for n in gm.graph.nodes if _is_invoke_subgraph(n)]:
        body = _body(gm, node)
        placeholders = body.graph.find_nodes(op="placeholder")
        out = body.graph.find_nodes(op="output")[0].args[0]
        if not isinstance(out, list | tuple):
            continue
        index = {p: i for i, p in enumerate(placeholders)}
        operands = node.args[2:]
        for user in list(node.users):
            if user.target is not operator.getitem:
                continue
            value = out[user.args[1]]
            if _is_opaque(value):
                value = _opaque_source(body, value)
            if value is None:
                _replace_uses(user, None)
            elif value in index:
                _replace_uses(user, operands[index[value]])
            else:
                continue
            gm.graph.erase_node(user)
            modified = True
    return modified


def _opaque_source(body: torch.fx.GraphModule, value: torch.fx.Node) -> torch.fx.Node | None:
    """Return the input of ``body`` that opaque ``value`` is, also through the outputs of
    nested call sites. Return None if ``value`` is not an input.

    ReplaceDeviceMeshPlaceholders must see a returned DeviceMesh as a graph input."""
    if value.op == "placeholder":
        return value
    call = value.args[0] if value.target is operator.getitem else None
    if call is None or not _is_invoke_subgraph(call):
        return None
    nested = _body(body, call)
    out = nested.graph.output_node().args[0][value.args[1]]
    source = _opaque_source(nested, out) if _is_opaque(out) else None
    if source is None:
        return None
    operand = call.args[2 + nested.graph.find_nodes(op="placeholder").index(source)]
    return _opaque_source(body, operand) if isinstance(operand, torch.fx.Node) else None


def _call(gm, target, args, origin: torch.fx.Node) -> torch.fx.Node:
    """Add a call to ``target`` to ``gm.graph``, with the fake value and the module stack
    of ``origin``."""
    node = gm.graph.call_function(target, args)
    vals = map_aggregate(args, lambda a: a.meta["val"] if isinstance(a, torch.fx.Node) else a)
    node.meta["val"] = target(*vals)
    for key in _MODULE_STACK_KEYS:
        if key in origin.meta:
            node.meta[key] = origin.meta[key]
    return node


def _functional_copy(gm, dst, src, origin: torch.fx.Node):
    """The value of ``dst`` after ``dst.copy_(src)``."""
    d, s = dst.meta.get("val"), src.meta.get("val") if isinstance(src, torch.fx.Node) else None
    if d is not None and s is not None and d.shape == s.shape and d.dtype == s.dtype:
        return src
    return _call(gm, torch.ops.aten.copy.default, (dst, src), origin)


def check_no_functionalized_invoke_subgraph(gm: torch.fx.GraphModule) -> None:
    """Raise if ``gm`` or one of its subgraphs still has an
    ``auto_functionalized_v2(invoke_subgraph, ...)`` call site, which the importer
    cannot import. The FX passes inline it only in the top-level graph."""
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if _is_functionalized_invoke_subgraph(node):
                raise NotImplementedError(
                    "A torch.compiler.nested_compile_region that mutates an input is "
                    "supported only if the FX passes run (run_fx_passes=True) and the "
                    "region is not in the subgraph of another higher-order op, for "
                    f"example cond. Found {node.name}."
                )


def _is_opaque(node) -> bool:
    return isinstance(node, torch.fx.Node) and isinstance(node.meta.get("val"), FakeScriptObject)


def _opaque_use(body: torch.fx.GraphModule) -> torch.fx.Node | None:
    """Return a node of ``body``, or of one of its nested bodies, that uses an opaque
    object, for example a DeviceMesh, other than as an output or as an operand of a
    nested call site. Return None if there is none.

    The importer cannot type an opaque value. ``run_on_invoke_subgraph_bodies`` drops an
    opaque input of a body copy that the body does not use or only returns, but it
    cannot drop an input that an op uses.
    """
    for node in body.graph.nodes:
        if _is_call_site(node):
            use = _opaque_use(_body(body, node))
            if use is not None:
                return use
        if not _is_opaque(node):
            continue
        for user in node.users:
            if user.op != "output" and not _is_call_site(user):
                return user
    return None


_logged_opaque_inline = False


def _opaque_use_call_sites(gm: torch.fx.GraphModule) -> set[torch.fx.Node]:
    """Outline mode: return the invoke_subgraph call sites of ``gm`` whose body uses an
    opaque input (see ``_opaque_use``). InlineInvokeSubgraph inlines them, as with
    TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1, and the call sites of the other bodies stay
    func.call.
    """
    global _logged_opaque_inline
    uses: dict[int, torch.fx.Node | None] = {}
    sites = set()
    for node in gm.graph.nodes:
        if not _is_invoke_subgraph(node):
            continue
        body = _body(gm, node)
        if id(body) not in uses:
            uses[id(body)] = use = _opaque_use(body)
            if use is not None:
                msg = (
                    f"The torch.compiler.nested_compile_region body {node.args[0].target} "
                    f"uses an opaque input ({use.format_node()}). A func.call cannot pass "
                    "it, so InlineInvokeSubgraph inlines the call sites of this body."
                )
                if _logged_opaque_inline:
                    logger.debug(msg)
                else:
                    logger.warning(f"{msg} The next such bodies are logged at debug level.")
                    _logged_opaque_inline = True
        if uses[id(body)] is not None:
            sites.add(node)
    return sites


def _drop_opaque_pass_through(body: torch.fx.GraphModule) -> tuple[list[int], dict[int, int]]:
    """Erase the outputs of ``body`` that are an opaque input, for example a DeviceMesh,
    and then the opaque inputs that have no users.

    Return the indices of the erased inputs, and the input index of each erased output
    by output index. The caller forwards the call-site operand to the uses of an erased
    output, as ``_forward_trivial_outputs`` does.

    The body of a region with DTensor parameters gets the DeviceMesh as an input that it
    does not use, or only returns. ReplaceDeviceMeshPlaceholders replaces the DeviceMesh
    input of the top-level graph with None, and the importer cannot type an opaque body
    input. A body that uses an opaque input in an op is inlined instead (see
    ``_opaque_use_call_sites``); if one is left, its input is kept, and the importer
    fails, so the graph falls back to eager.
    """
    placeholders = body.graph.find_nodes(op="placeholder")
    index = {p: i for i, p in enumerate(placeholders)}
    output = body.graph.output_node()
    outputs = output.args[0]
    forwarded = {}
    if isinstance(outputs, list | tuple):
        forwarded = {
            i: index[out] for i, out in enumerate(outputs) if out in index and _is_opaque(out)
        }
        if forwarded:
            kept = [out for i, out in enumerate(outputs) if i not in forwarded]
            output.args = (type(outputs)(kept),)
    drop = [i for i, p in enumerate(placeholders) if _is_opaque(p) and not p.users]
    for i in drop:
        body.graph.erase_node(placeholders[i])
    if drop or forwarded:
        body.recompile()
    return drop, forwarded


def _update_call_site(
    gm: torch.fx.GraphModule, node: torch.fx.Node, drop: list[int], forwarded: dict[int, int]
) -> None:
    """Update call site ``node`` for the inputs and outputs that
    ``_drop_opaque_pass_through`` erased from its body: forward the operand to the uses
    of each erased output, renumber the other results, and erase the operands."""
    operands = node.args[2:]
    if forwarded:
        for user in list(node.users):
            if user.target is not operator.getitem:
                continue
            i = user.args[1]
            if i in forwarded:
                _replace_uses(user, operands[forwarded[i]])
                gm.graph.erase_node(user)
            else:
                user.args = (node, i - sum(j < i for j in forwarded))
        val = node.meta.get("val")
        if isinstance(val, list | tuple):
            node.meta["val"] = type(val)(v for i, v in enumerate(val) if i not in forwarded)
    if drop:
        node.args = (*node.args[:2], *(a for i, a in enumerate(operands) if i not in drop))


def run_on_invoke_subgraph_bodies(
    gm: torch.fx.GraphModule,
    passes: list[NeuronFXPass],
    _copies: dict[int, torch.fx.GraphModule] | None = None,
    _dropped: dict[int, tuple[list[int], dict[int, int]]] | None = None,
) -> None:
    """Run ``passes`` on each distinct invoke_subgraph body of ``gm``, and on its nested
    bodies, one time.

    The passes must not change the body inputs or outputs. They change a copy of each
    body, because other compiled graphs can share the bodies. Each copy and each of its
    call sites also drop the opaque inputs that the body does not use or only returns
    (see ``_drop_opaque_pass_through``).

    ``_copies`` and ``_dropped`` go through the recursion, so that a nested body that
    more than one parent body calls gets one copy, and so one func.func.
    """
    # Key by the body module, before any call site is re-registered: all call sites of
    # one body get the same copy, and the passes run on each body one time. (Keying by
    # the module registered at the call site re-ran the passes on the copy at each further
    # call site; CollectiveLegalization is not idempotent.)
    copies = {} if _copies is None else _copies
    dropped = {} if _dropped is None else _dropped
    nodes = [n for n in gm.graph.nodes if _is_invoke_subgraph(n)]
    bodies = {node: _body(gm, node) for node in nodes}
    for node in nodes:
        body = bodies[node]
        if id(body) not in copies:
            graph = torch.fx.Graph()
            graph.output(graph.graph_copy(body.graph, {}))
            new_body = torch.fx.GraphModule(body, graph)
            # First the nested call sites, which can use or return an opaque input of
            # this body.
            run_on_invoke_subgraph_bodies(new_body, passes, copies, dropped)
            dropped[id(body)] = _drop_opaque_pass_through(new_body)
            for fx_pass in passes:
                new_body = fx_pass(new_body).graph_module
            new_body.graph.lint()
            copies[id(body)] = new_body
    for node in nodes:
        _update_call_site(gm, node, *dropped[id(bodies[node])])
        gm.register_module(node.args[0].target, copies[id(bodies[node])])
    if nodes:
        gm.recompile()

"""Pass transposed grouped_mm graph inputs in their stored layout.

The executor makes every non-contiguous graph input contiguous before it runs the NEFF. For a
2Dx3D ``_grouped_mm`` weight such as ``w.mT``, or the transposed token rows ``x.mT`` of a 2Dx2D
weight-gradient call, that is a full copy on every call. When the kernel of the call reads
the input in its stored layout, the graph takes ``x.mT`` (contiguous, no copy) and transposes
it back in the graph, where the kernel reads it in place.
"""

import torch

_GROUPED_MM = (torch._grouped_mm, torch.nn.functional.grouped_mm)


def _operands(node):
    """Return ``(a, b, offs, bias, out_dtype)`` of a grouped_mm call node."""
    args, kw = list(node.args), node.kwargs
    names = (
        ("input", "self", "mat_a"),
        ("mat2", "mat_b"),
        ("offs",),
        ("bias",),
        ("out_dtype",),
    )
    out = []
    for i, keys in enumerate(names):
        if i < len(args):
            out.append(args[i])
        else:
            out.append(next((kw[k] for k in keys if k in kw), None))
    return out


def _value(arg, values):
    if isinstance(arg, torch.fx.Node):
        return values.get(arg, arg.meta.get("example_value"))
    return arg


def _reads_source(user, node, values):
    """Whether ``user`` is a grouped_mm call that reads ``node`` in its stored layout: a 2Dx3D
    weight ``b``, or the transposed token rows ``a`` of a 2Dx2D call."""
    from torch_neuronx.python_ops.grouped_mm import (
        grouped_mm_reads_token_rows,
        grouped_mm_reads_weight_source,
    )

    if user.op != "call_function" or user.target not in _GROUPED_MM:
        return False
    a, b, offs, bias, out_dtype = _operands(user)
    if [a, b, offs, bias].count(node) != 1 or node in (offs, bias):
        return False
    check = grouped_mm_reads_weight_source if b is node else grouped_mm_reads_token_rows
    a, b, offs, bias = (_value(x, values) for x in (a, b, offs, bias))
    return check(a, b, offs, bias, out_dtype)


def _static_context(x):
    """Return the Dynamo symbolic context of ``x`` if every size of ``x`` is static, else
    ``None``."""
    from torch._guards import TracingContext
    from torch.fx.experimental.symbolic_shapes import DimDynamic

    tracing = TracingContext.try_get()
    if tracing is None or x not in tracing.tensor_to_context:
        return None
    context = tracing.tensor_to_context[x]
    sizes = getattr(context, "dynamic_sizes", None)
    strides = getattr(context, "dynamic_strides", None)
    if sizes is None or any(d != DimDynamic.STATIC for d in sizes):
        return None
    fixed = (DimDynamic.STATIC, DimDynamic.INFER_STRIDE)
    if strides is not None and any(d not in fixed for d in strides):
        return None
    return context


def _register_transposed(new, old, context):
    """Give ``new = old.mT`` the context of ``old`` with its last two dims swapped, so AOT
    fakifies it with static sizes."""
    import dataclasses

    from torch._guards import TracingContext

    def swap(value):
        if isinstance(value, list | tuple) and len(value) == old.dim():
            value = list(value)
            value[-2], value[-1] = value[-1], value[-2]
        return value

    names = (
        "dynamic_sizes",
        "dynamic_strides",
        "constraint_sizes",
        "constraint_strides",
        "specialize_on",
    )
    fields = {f.name for f in dataclasses.fields(context)}
    swapped = {n: swap(getattr(context, n)) for n in names if n in fields}
    # The symbol cache is keyed by the source and the dim, so the swapped dims need their own.
    if "shape_env_to_source_to_symbol_cache" in fields:
        swapped["shape_env_to_source_to_symbol_cache"] = {}
    TracingContext.get().tensor_to_context[new] = dataclasses.replace(context, **swapped)


def read_transposed_weights_in_place(gm: torch.fx.GraphModule, example_inputs):
    """Make each transposed grouped_mm input of ``gm`` take its stored layout.

    Updates ``gm`` in place. Returns the new example inputs and the indices of the inputs that
    the caller must pass as ``x.mT``.
    """
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    inputs = list(example_inputs)
    if len(placeholders) != len(inputs):
        return inputs, ()
    values = dict(zip(placeholders, inputs, strict=True))
    picked = []
    for i, node in enumerate(placeholders):
        ex = inputs[i]
        if not isinstance(ex, torch.Tensor) or not node.users or _static_context(ex) is None:
            continue
        if all(_reads_source(user, node, values) for user in node.users):
            picked.append(i)
    if not picked:
        return inputs, ()
    first = next(n for n in gm.graph.nodes if n.op != "placeholder")
    for i in picked:
        node, ex = placeholders[i], inputs[i]
        with gm.graph.inserting_before(first):
            view = gm.graph.call_function(torch.transpose, (node, -2, -1))
        node.replace_all_uses_with(view, delete_user_cb=lambda user, view=view: user is not view)
        for key in ("example_value", "val"):
            if isinstance(node.meta.get(key), torch.Tensor):
                view.meta[key] = node.meta[key]
                node.meta[key] = node.meta[key].mT
        inputs[i] = ex.mT
        _register_transposed(inputs[i], ex, _static_context(ex))
    gm.recompile()
    return inputs, tuple(picked)


def take_stored_layout(fn, picked):
    """Wrap compiled ``fn`` so that each input in ``picked`` goes in as ``x.mT``.

    The wrapper takes the same calling convention as ``fn``: one list of inputs if ``fn``
    is boxed and gets a list, else positional inputs.
    """
    if not picked:
        return fn
    boxed = getattr(fn, "_boxed_call", False)

    def call(*args):
        if boxed and len(args) == 1 and isinstance(args[0], list):
            inputs = args[0]
            for i in picked:
                inputs[i] = inputs[i].mT
            return fn(inputs)
        args = list(args)
        for i in picked:
            args[i] = args[i].mT
        return fn(*args)

    call.__dict__.update(getattr(fn, "__dict__", {}))
    return call

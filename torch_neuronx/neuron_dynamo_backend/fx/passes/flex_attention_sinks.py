"""Run flex_attention with GPT-OSS attention sinks in the kernels.

TorchTitan applies the GPT-OSS sinks after flex_attention, from the returned logsumexp::

    out, aux = flex_attention(q, k, v, block_mask=..., return_aux=AuxRequest(lse=True))
    out = out.transpose(1, 2) * torch.sigmoid(aux.lse.transpose(1, 2) - sinks.view(1, 1, -1))
          .unsqueeze(-1).to(out.dtype)

This is attention with one more softmax term ``exp(sinks[h])`` per query head.
``FlexAttentionSinks`` finds the pattern on the Dynamo graph and replaces it with
``neuron_fx::flex_sinks_fwd``, which computes the sink term in the kernels. Its autograd backward
``neuron_fx::flex_sinks_bwd`` needs no lse gradient, so a causal mask runs the nkilib flash
backward with sinks. The pass must run before AOTAutograd: after it, the sink math is spread over
the forward and backward graphs.

The pass rewrites a call only when the mask has a kernel path with sinks (``sinks_supported``):
a small causal window (with or without document ids) or exactly causal. Any other call keeps the
TorchTitan form and the post-AOT document route.
"""

from __future__ import annotations

import logging
import math
import operator

import torch
import torch.fx as fx
from torch._dynamo.utils import counters
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass
from torch_neuronx.python_ops.nki_kernels import _flex_document_route as _route

logger = logging.getLogger(__name__)

__all__ = ["FLEX_SINKS_BWD", "FLEX_SINKS_FWD", "FlexAttentionSinks", "rewrite_flex_sinks"]


def _attrs(kind, scale, n_counts, block_q, block_kv, window, small):
    return {
        "kind": kind,
        "scale": scale,
        "n_counts": n_counts,
        "block_sizes": (block_q, block_kv),
        "window": window,
        "small": small,
    }


@torch.library.custom_op("neuron_fx::flex_sinks_fwd", mutates_args=())
def flex_sinks_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    mask: list[torch.Tensor],
    kind: str,
    scale: float,
    n_counts: int,
    block_q: int,
    block_kv: int,
    window: int,
    small: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention with sinks: the ``(B, Hq, T, d)`` output and the ``(B, T, Hq)`` fp32 lse."""
    out, lse = _route.forward_sinks(
        q, k, v, sinks, *mask, **_attrs(kind, scale, n_counts, block_q, block_kv, window, small)
    )
    return tuple(_like(x, ref) for x, ref in zip((out, lse), _empty_fwd(q, v, small), strict=True))


def _like(x, ref):
    """``x`` copied into the strides of ``ref``, so the op returns the layouts of its fake."""
    y = torch.empty_strided(ref.shape, ref.stride(), dtype=x.dtype, device=x.device)
    return y.copy_(x)


def _empty_fwd(q, v, small):
    b, h, t, _ = q.shape
    if small:
        out = q.new_empty((b, t, h, v.shape[-1])).transpose(1, 2)
        return out, q.new_empty((b, t, h), dtype=torch.float32)
    lse = q.new_empty((b, h, t), dtype=torch.float32).transpose(1, 2)
    return q.new_empty((b, h, t, v.shape[-1])), lse


@flex_sinks_fwd.register_fake
def _(q, k, v, sinks, mask, kind, scale, n_counts, block_q, block_kv, window, small):
    return _empty_fwd(q, v, small)


@torch.library.custom_op("neuron_fx::flex_sinks_bwd", mutates_args=())
def flex_sinks_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    sinks: torch.Tensor,
    mask: list[torch.Tensor],
    kind: str,
    scale: float,
    n_counts: int,
    block_q: int,
    block_kv: int,
    window: int,
    small: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of ``flex_sinks_fwd``: dq, dk, dv and the sink gradient."""
    grads = _route.backward_sinks(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        sinks,
        *mask,
        **_attrs(kind, scale, n_counts, block_q, block_kv, window, small),
    )
    return tuple(
        _like(g, ref) for g, ref in zip(grads, _empty_bwd(q, k, v, sinks, small), strict=True)
    )


@flex_sinks_bwd.register_fake
def _(
    q,
    k,
    v,
    out,
    lse,
    grad_out,
    sinks,
    mask,
    kind,
    scale,
    n_counts,
    block_q,
    block_kv,
    window,
    small,
):
    return _empty_bwd(q, k, v, sinks, small)


def _empty_bwd(q, k, v, sinks, small):
    # The strides of the kernels' outputs: (B, T, H, d) or (B, H, d, T) dq, (H, d, B, T) or
    # (B, H, d, T) dk and dv.
    b, h, t, d = q.shape
    if small:
        dq = q.new_empty((b, t, h, d)).transpose(1, 2)
        dk, dv = (x.new_empty((x.shape[1], x.shape[3], b, t)).permute(2, 0, 3, 1) for x in (k, v))
    else:
        dq = q.new_empty((b, h, d, t)).transpose(-2, -1)
        dk, dv = (x.new_empty((b, x.shape[1], x.shape[3], t)).transpose(-2, -1) for x in (k, v))
    return dq, dk, dv, torch.empty_like(sinks)


def _setup(ctx, inputs, output):
    q, k, v, sinks, mask, *attrs = inputs
    ctx.attrs = attrs
    ctx.n_mask = len(mask)
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(q, k, v, sinks, *output, *mask)


def _backward(ctx, grad_out, grad_lse):
    q, k, v, sinks, out, lse, *mask = ctx.saved_tensors
    dq, dk, dv, dsinks = flex_sinks_bwd(q, k, v, out, lse, grad_out, sinks, mask, *ctx.attrs)
    return dq, dk, dv, dsinks, [None] * ctx.n_mask, None, None, None, None, None, None, None


flex_sinks_fwd.register_autograd(_backward, setup_context=_setup)
FLEX_SINKS_FWD = torch.ops.neuron_fx.flex_sinks_fwd.default
FLEX_SINKS_BWD = torch.ops.neuron_fx.flex_sinks_bwd.default


def flex_sinks_fwd_decomp(
    q, k, v, sinks, mask, kind, scale, n_counts, block_q, block_kv, window, small
):
    return _route.forward_sinks(
        q, k, v, sinks, *mask, **_attrs(kind, scale, n_counts, block_q, block_kv, window, small)
    )


def flex_sinks_bwd_decomp(
    q,
    k,
    v,
    out,
    lse,
    grad_out,
    sinks,
    mask,
    kind,
    scale,
    n_counts,
    block_q,
    block_kv,
    window,
    small,
):
    return _route.backward_sinks(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        sinks,
        *mask,
        **_attrs(kind, scale, n_counts, block_q, block_kv, window, small),
    )


# Pattern matching on the Dynamo graph (torch functions, Tensor methods, operators) and on aten.
_aten = torch.ops.aten
_OPS = {
    "mul": {operator.mul, torch.mul, _aten.mul.Tensor, _aten.mul.Scalar},
    "sub": {operator.sub, torch.sub, _aten.sub.Tensor},
    "sigmoid": {torch.sigmoid, _aten.sigmoid.default},
    "transpose": {torch.transpose, _aten.transpose.int},
    "unsqueeze": {torch.unsqueeze, _aten.unsqueeze.default},
    "view": {_aten.view.default, _aten.reshape.default, torch.reshape},
    "to": {_aten._to_copy.default, torch.ops.prims.convert_element_type.default},
}
_METHODS = {
    "mul": {"mul", "__mul__"},
    "sub": {"sub", "__sub__"},
    "sigmoid": {"sigmoid"},
    "transpose": {"transpose"},
    "unsqueeze": {"unsqueeze"},
    "view": {"view", "reshape"},
    "to": {"to", "type"},
}


def _is(n, name):
    if not isinstance(n, fx.Node):
        return False
    if n.op == "call_function":
        return n.target in _OPS[name]
    return n.op == "call_method" and n.target in _METHODS[name]


def _val(n):
    if not isinstance(n, fx.Node):
        return None
    return n.meta.get("example_value", n.meta.get("val"))


def _only_user(n):
    return next(iter(n.users)) if isinstance(n, fx.Node) and len(n.users) == 1 else None


def _swaps_1_2(n):
    dims = list(n.args[1:3]) + [n.kwargs.get(k) for k in ("dim0", "dim1") if k in n.kwargs]
    dims = [d for d in dims if d is not None]
    nd = getattr(_val(n.args[0]), "ndim", 4)
    return len(dims) == 2 and {d % nd if isinstance(d, int) else d for d in dims} == {1, 2}


def _view_shape(n):
    shape = list(n.args[1:]) if n.op == "call_method" else [n.args[1]]
    if len(shape) == 1 and isinstance(shape[0], list | tuple):
        shape = list(shape[0])
    return shape


def _to_dtype(n):
    if n.op == "call_method":
        args = [*n.args[1:], *n.kwargs.values()]
        return next((a for a in args if isinstance(a, torch.dtype)), None)
    return n.kwargs.get("dtype", n.args[1] if len(n.args) > 1 else None)


def _match(node):
    """The parts of ``out * sigmoid(lse - sinks)`` after flex_attention ``node``, or None."""
    outs = {}
    for u in node.users:
        if u.op != "call_function" or u.target is not operator.getitem:
            return None
        if u.args[1] in outs or (u.args[1] not in (0, 1) and u.users):
            return None
        outs[u.args[1]] = u
    out, lse2 = outs.get(0), outs.get(1)
    lse = _only_user(lse2)
    if out is None or not _is(lse, "mul") or lse.args[0] is not lse2:
        return None
    if not isinstance(lse.args[1], float) or not math.isclose(lse.args[1], math.log(2.0)):
        return None
    lse_t = _only_user(lse)
    sub = _only_user(lse_t)
    if not (_is(lse_t, "transpose") and _swaps_1_2(lse_t)):
        return None
    if not _is(sub, "sub") or sub.args[0] is not lse_t or len(sub.args) != 2 or sub.kwargs:
        return None
    sv = sub.args[1]
    if not _is(sv, "view") or [int(x) for x in _view_shape(sv)] != [1, 1, -1]:
        return None
    sinks = sv.args[0]
    sig = _only_user(sub)
    unsq = _only_user(sig)
    if not _is(sig, "sigmoid") or not _is(unsq, "unsqueeze"):
        return None
    if list(unsq.args[1:]) + list(unsq.kwargs.values()) not in ([-1], [3]):
        return None
    cast = _only_user(unsq)
    mul = _only_user(cast)
    out_t = _only_user(out)
    if (
        not _is(cast, "to")
        or not _is(mul, "mul")
        or not (_is(out_t, "transpose") and _swaps_1_2(out_t))
    ):
        return None
    if set(mul.args) != {out_t, cast} or mul.kwargs or _only_user(out_t) is not mul:
        return None
    ov, sk = _val(out), _val(sinks)
    if not isinstance(ov, torch.Tensor) or not isinstance(sk, torch.Tensor):
        return None
    if _to_dtype(cast) != ov.dtype or tuple(sk.shape) != (ov.shape[1],):
        return None
    return sinks, mul, (mul, cast, unsq, sig, sub, sv, lse_t, lse, lse2, out_t, out)


def _plan(gm, node, sinks):
    """``(inputs, mask tensors, attrs)`` of a flex_attention node whose mask runs with sinks."""
    a = node.args
    q, k, v, score, block_mask, scale = a[:6]
    score_bufs, mask_bufs = a[7], a[8]
    score_gm = getattr(gm, score.target, None) if getattr(score, "op", None) == "get_attr" else None
    if score_bufs or not _route.is_identity_score(score_gm) or not isinstance(scale, float):
        return None
    vals = [_val(x) for x in (q, k, v, *mask_bufs)]
    if any(not isinstance(x, torch.Tensor) for x in vals):
        return None
    if not all(type(s) is int for x in vals[:3] for s in x.shape):
        return None
    try:
        from torch.distributed.tensor import DTensor

        if any(isinstance(x, DTensor) for x in (*vals, _val(sinks))):
            return None
    except ImportError:
        # Without DTensor support no input can be a DTensor.
        pass
    qv, kv_, vv = vals[:3]
    if qv.dtype != torch.bfloat16 or qv.shape[2] != kv_.shape[2]:
        return None
    mask_gm = getattr(gm, block_mask[-1].target, None)
    counts = tuple(c for c in (block_mask[2], block_mask[4]) if isinstance(c, fx.Node))
    sizes = (block_mask[-3], block_mask[-2])
    if mask_gm is None or not counts or not all(isinstance(x, int) for x in sizes):
        return None
    if not all(qv.shape[2] % x == 0 for x in sizes):
        return None
    # Trace the mask outside Dynamo's fake mode: make_fx makes its own.
    with unset_fake_temporarily():
        meta = [torch.empty(x.shape, dtype=x.dtype, device="meta") for x in vals[3:]]
        shapes = [tuple(x.shape) for x in meta]
        m = _route._trace_match(mask_gm, meta, shapes, qv.shape[0], qv.shape[2], "meta")
    if m is None:
        return None
    path = _route.sinks_supported(
        m, tuple(qv.shape), tuple(kv_.shape), tuple(vv.shape), qv.dtype, scale, sizes
    )
    if path is None:
        return None
    tensors = [*counts, *(mask_bufs[i] for i in m.buffers)]
    attrs = (m.kind, scale, len(counts), sizes[0], sizes[1], m.window, path == "small")
    return (q, k, v), tensors, attrs


def _rewrite(gm, node):
    found = _match(node)
    if found is None:
        return False
    sinks, mul, chain = found
    planned = _plan(gm, node, sinks)
    if planned is None:
        return False
    (q, k, v), tensors, attrs = planned
    ex = None
    fake_mode = getattr(_val(q), "fake_mode", None)
    if fake_mode is not None:
        with fake_mode:
            ex = _empty_fwd(_val(q), _val(v), attrs[-1])
    graph = gm.graph
    with graph.inserting_before(mul):
        new = graph.call_function(FLEX_SINKS_FWD, (q, k, v, sinks, tensors, *attrs))
        out = graph.call_function(operator.getitem, (new, 0))
        res = graph.call_function(torch.transpose, (out, 1, 2))
    if ex is not None:
        new.meta["example_value"] = ex
        out.meta["example_value"] = ex[0]
        res.meta["example_value"] = ex[0].transpose(1, 2)
    for key in ("stack_trace", "nn_module_stack", "source_fn_stack", "custom"):
        if key in mul.meta:
            for n in (new, out, res):
                n.meta[key] = mul.meta[key]
    mul.replace_all_uses_with(res)
    for n in chain:
        if not n.users:
            graph.erase_node(n)
    for u in list(node.users):
        if not u.users:
            graph.erase_node(u)
    if not node.users:
        subgraphs = (node.args[3], node.args[4][-1])
        graph.erase_node(node)
        for n in subgraphs:
            if isinstance(n, fx.Node) and n.op == "get_attr" and not n.users:
                graph.erase_node(n)
    counters["neuron"]["flex_sinks"] += 1
    kind, _, _, _, _, window, small = attrs
    logger.info(
        f"Ran {node.name} with its sinks on the {'small-window' if small else 'flash'} "
        f"attention kernels ({kind} mask, window {window})."
    )
    return True


def rewrite_flex_sinks(gm: fx.GraphModule) -> bool:
    """Rewrite the flex_attention + sinks patterns of ``gm`` and of its nested graphs."""
    changed = False
    for m in gm.modules():
        if not isinstance(m, fx.GraphModule):
            continue
        hit = False
        for n in list(
            m.graph.find_nodes(op="call_function", target=torch.ops.higher_order.flex_attention)
        ):
            try:
                hit |= _rewrite(m, n)
            except Exception as e:
                logger.warning(f"Kept {n.name} and its sinks on the default path: {e}")
                logger.debug("FlexAttentionSinks error", exc_info=True)
        if hit:
            m.graph.lint()
            m.recompile()
            changed = True
    return changed


class FlexAttentionSinks(NeuronFXPass):
    """Run flex_attention and the GPT-OSS sinks that follow it as one attention with sinks."""

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        """Rewrite the flex_attention + sinks patterns of ``graph_module``."""
        return PassResult(graph_module, rewrite_flex_sinks(graph_module))

"""Keep the MoE token combine in the graph as an NKI gather-reduce.

A token-choice MoE layer sorts its ``N = T * K`` routed rows by expert, with
``order = argsort(ids)``, and finds the token of each sorted row as ``order // K``.
Two ops then move rows between the ``T`` tokens and the ``N`` routed rows:

1. The dispatch gather ``x[order // K]`` or ``x.index_select(0, order // K)``. Its
   autograd backward is an accumulating scatter of ``N`` rows into ``T``.
2. The combine ``deterministic_scatter_add(zeros, (order // K) broadcast to [N, D], y)``
   or ``zeros.scatter_add(0, ..., y)``, an accumulating scatter of ``N`` rows into ``T``.
   TorchTitan's ``score_and_scatter_add(zeros, y, scores, order // K)`` is the same combine
   with the router scores applied first.

neuronx-cc lowers an accumulating in-graph scatter to a serial loop. ``order`` is a
permutation, so each token gets exactly ``K`` rows, and the scatter is a gather-reduce:
token ``t`` sums the rows ``inv[t * K:(t + 1) * K]`` with ``inv = argsort(order)``.
``MoeCombineRewrite`` routes both ops to ``neuron_fx::moe_gather`` and
``neuron_fx::segment_reduce_rows`` on the Dynamo graph, where the argsort that proves the
permutation is visible. ``segment_reduce_rows``, which is also the gather backward,
decomposes to ``combine_gather_reduce_kernel``, the kernel of the eager dynamic scatter_add
combine. The kernel sums each token's rows in fp32 in ascending row order.

``TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`` turns the pass off.
"""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass
from torch_neuronx.utils import get_logical_neuron_cores, use_dynamic_nki_kernels

__all__ = [
    "MoeCombineRewrite",
    "moe_gather",
    "moe_gather_decomp",
    "segment_reduce_rows",
    "segment_reduce_rows_decomp",
]

aten = torch.ops.aten


@torch.library.custom_op("neuron_fx::segment_reduce_rows", mutates_args=())
def segment_reduce_rows(src: torch.Tensor, order: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Add ``src[i]`` into row ``order[i] // K`` with ``K = N // num_segments``.

    ``order`` is a permutation of ``range(N)``, so each output row sums ``K`` rows of ``src``.
    """
    top_k = src.shape[0] // num_segments
    out = src.new_zeros((num_segments, *src.shape[1:]))
    return out.index_put_((order // top_k,), src, accumulate=True)


@segment_reduce_rows.register_fake
def _(src, order, num_segments):
    return src.new_empty((num_segments, *src.shape[1:]))


def _reduce_setup(ctx, inputs, output):
    src, order, num_segments = inputs
    ctx.top_k = src.shape[0] // num_segments
    ctx.save_for_backward(order)


def _reduce_backward(ctx, grad):
    (order,) = ctx.saved_tensors
    return grad.index_select(0, order // ctx.top_k), None, None


segment_reduce_rows.register_autograd(_reduce_backward, setup_context=_reduce_setup)


@torch.library.custom_op("neuron_fx::moe_gather", mutates_args=())
def moe_gather(x: torch.Tensor, order: torch.Tensor, top_k: int) -> torch.Tensor:
    """Return ``x[order // top_k]``. ``order`` is a permutation of ``range(N)``."""
    return x.index_select(0, order // top_k)


@moe_gather.register_fake
def _(x, order, top_k):
    return x.new_empty((order.shape[0], *x.shape[1:]))


def _gather_setup(ctx, inputs, output):
    x, order, top_k = inputs
    ctx.num_tokens = x.shape[0]
    ctx.save_for_backward(order)


def _gather_backward(ctx, grad):
    (order,) = ctx.saved_tensors
    return segment_reduce_rows(grad.contiguous(), order, ctx.num_tokens), None, None


moe_gather.register_autograd(_gather_backward, setup_context=_gather_setup)
SEGMENT_REDUCE_ROWS = torch.ops.neuron_fx.segment_reduce_rows.default
MOE_GATHER = torch.ops.neuron_fx.moe_gather.default

_NKI_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def moe_gather_decomp(x, order, top_k):
    return x.index_select(0, order // top_k)


def _static(*tensors) -> bool:
    return all(isinstance(d, int) for t in tensors for d in (*t.shape, *t.stride()))


def segment_reduce_rows_decomp(src, order, num_segments):
    """Lower ``segment_reduce_rows`` to the gather-reduce kernel, else to an index_put."""
    n = src.shape[0]
    top_k = n // num_segments
    nki_ok = (
        src.device.type == "neuron"
        and src.dim() == 2
        and src.dtype in _NKI_DTYPES
        and _static(src, order)
    )
    if not nki_ok:
        counters["neuron"]["segment_reduce_rows_index_put"] += 1
        out = src.new_zeros((num_segments, *src.shape[1:]))
        return aten.index_put.default(out, [order // top_k], src, True)

    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels import (
        combine_gather_reduce_kernel as cgr,
    )

    counters["neuron"]["segment_reduce_rows_nki"] += 1
    programs = int(get_logical_neuron_cores())
    rows = torch.arange(n, device=src.device, dtype=torch.int32)
    inv = torch.zeros(n, device=src.device, dtype=torch.int32).index_put((order,), rows)
    # Ascending source rows per segment give the summation order of the eager kernel.
    inv = torch.sort(inv.view(num_segments, top_k), dim=-1).values
    padded, tiles = cgr.row_layout(num_segments, programs)
    if padded > num_segments:
        inv = torch.cat([inv, inv.new_zeros(padded - num_segments, top_k)])
    num_t_tiles = torch.full((1, 1), tiles, device=src.device, dtype=torch.int32)
    out = wrap_nki(cgr.gather_reduce_kernel)[(programs,)](src.contiguous(), inv, num_t_tiles)
    return out[:num_segments]


def _example(n):
    return n.meta.get("example_value") if isinstance(n, fx.Node) else None


_IDENTITY_METHODS = {"contiguous", "clone", "detach", "to_local", "wait"}


def _through(n, methods):
    while isinstance(n, fx.Node) and n.op == "call_method" and n.target in methods:
        n = n.args[0]
    return n


def _column(n) -> bool:
    """True when ``n`` turns a 1-D ``[N]`` tensor into an ``[N, 1]`` column."""
    is_view = (n.op == "call_method" and n.target in ("view", "reshape")) or (
        n.op == "call_function" and n.target is torch.reshape
    )
    is_unsqueeze = (n.op == "call_method" and n.target == "unsqueeze") or (
        n.op == "call_function" and n.target is torch.unsqueeze
    )
    if not (is_view or (is_unsqueeze and n.args[1:] in ((1,), (-1,)))):
        return False
    src, col = _example(n.args[0]), _example(n)
    return (
        isinstance(src, torch.Tensor)
        and src.dim() == 1
        and col.dim() == 2
        and col.shape[1] == 1
        and statically_known_true(col.shape[0] == src.shape[0])
    )


def _broadcast_rows(n):
    """The ``[N]`` source of an ``[N, D]`` index that repeats one row id along each row, or None."""
    n = _through(n, _IDENTITY_METHODS)
    if not (isinstance(n, fx.Node) and n.op == "call_method" and n.target == "expand"):
        return None
    col = _through(n.args[0], _IDENTITY_METHODS)
    if not isinstance(col, fx.Node) or not _column(col):
        return None
    return col.args[0]


def _is_1d_sort_index(n) -> bool:
    """True when ``n`` is the index output of an argsort or sort of a 1-D tensor."""
    n = _through(n, _IDENTITY_METHODS)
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


def _token_of_row(n):
    """``(order, K)`` when ``n`` is ``order // K`` for a 1-D sort index ``order``, else None."""
    n = _through(n, _IDENTITY_METHODS)
    if not isinstance(n, fx.Node) or len(n.args) != 2:
        return None
    is_floordiv = (
        n.op == "call_function" and n.target in (operator.floordiv, torch.floor_divide)
    ) or (n.op == "call_method" and n.target in ("__floordiv__", "floor_divide"))
    order, top_k = n.args
    if not is_floordiv or not isinstance(top_k, int) or top_k <= 0 or not _is_1d_sort_index(order):
        return None
    return order, top_k


def _is_dtensor(v) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(v, DTensor)


def _plain(*values) -> bool:
    return all(isinstance(v, torch.Tensor) and not _is_dtensor(v) for v in values)


def _is_zeros(n) -> bool:
    if not isinstance(n, fx.Node) or len(n.users) != 1:
        return False
    return (n.op == "call_function" and n.target in (torch.zeros, torch.zeros_like)) or (
        n.op == "call_method" and n.target == "new_zeros"
    )


def _rows_match(order, top_k, num_rows, num_tokens) -> bool:
    o = _example(order)
    return statically_known_true(o.shape[0] == num_rows) and statically_known_true(
        num_rows == num_tokens * top_k
    )


def _gather_args(n):
    """``(x, index)`` of a row gather ``x[index]`` or ``x.index_select(0, index)``, else None."""
    if n.op == "call_function" and n.target is operator.getitem and isinstance(n.args[1], fx.Node):
        return n.args[0], n.args[1]
    is_index_select = (n.op == "call_method" and n.target == "index_select") or (
        n.op == "call_function" and n.target is torch.index_select
    )
    if is_index_select and len(n.args) == 3 and n.args[1] == 0:
        return n.args[0], n.args[2]
    return None


def _scatter_args(n):
    """``(out, index, src)`` of a dim-0 combine scatter, else None."""
    if n.op == "call_function" and "deterministic_scatter_add" in str(n.target):
        return tuple(n.args[:3]) if len(n.args) >= 3 and not n.kwargs else None
    is_scatter_add = (n.op == "call_method" and n.target == "scatter_add") or (
        n.op == "call_function" and n.target is torch.scatter_add
    )
    if is_scatter_add and len(n.args) == 4 and n.args[1] == 0 and not n.kwargs:
        return n.args[0], n.args[2], n.args[3]
    return None


def _rewrite_gather(graph, n) -> bool:
    args = _gather_args(n)
    if args is None:
        return False
    x, index = args
    found = _token_of_row(index)
    xv, iv = _example(x), _example(index)
    if found is None or not _plain(xv, iv) or xv.dim() != 2 or iv.dim() != 1:
        return False
    order, top_k = found
    if any(statically_known_true(d == 0) for d in xv.shape):
        return False
    if not xv.dtype.is_floating_point or not _rows_match(order, top_k, iv.shape[0], xv.shape[0]):
        return False
    with graph.inserting_before(n):
        new = graph.call_function(MOE_GATHER, (x, order, top_k))
    new.meta.update(n.meta)
    n.replace_all_uses_with(new)
    graph.erase_node(n)
    counters["neuron"]["moe_gather"] += 1
    return True


def _rewrite_combine(graph, n) -> bool:
    args = _scatter_args(n)
    if args is None:
        return False
    out, index, src = args
    ov, iv, sv = _example(out), _example(index), _example(src)
    if not _is_zeros(out) or not _plain(ov, iv, sv) or ov.dim() != 2 or sv.dim() != 2:
        return False
    if ov.dtype != sv.dtype or not sv.dtype.is_floating_point or iv.shape != sv.shape:
        return False
    if not statically_known_true(ov.shape[1] == sv.shape[1]):
        return False
    rows = _broadcast_rows(index)
    found = None if rows is None else _token_of_row(rows)
    if found is None:
        return False
    order, top_k = found
    num_tokens = ov.shape[0]
    if not isinstance(num_tokens, int) or num_tokens == 0 or sv.shape[1] == 0:
        return False
    if not _rows_match(order, top_k, sv.shape[0], num_tokens):
        return False
    with graph.inserting_before(n):
        new = graph.call_function(SEGMENT_REDUCE_ROWS, (src, order, num_tokens))
    new.meta.update(n.meta)
    n.replace_all_uses_with(new)
    graph.erase_node(n)
    counters["neuron"]["segment_reduce_rows"] += 1
    return True


def _score_rows(routed: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """The routed rows weighted by their router scores, as ``torchtitan.score_and_scatter_add``."""
    return (routed * scores.reshape(-1, 1).to(torch.float32)).to(routed.dtype)


def _rewrite_score_combine(graph, n) -> bool:
    """``torchtitan.score_and_scatter_add(zeros, routed, scores, order // K)`` to a segment sum."""
    if n.op != "call_function" or "score_and_scatter_add" not in str(n.target):
        return False
    if len(n.args) != 4 or n.kwargs:
        return False
    out, routed, scores, tokens = n.args
    ov, rv, sv = _example(out), _example(routed), _example(scores)
    if not _is_zeros(out) or not _plain(ov, rv, sv) or ov.dim() != 2 or rv.dim() != 2:
        return False
    if ov.dtype != rv.dtype or not rv.dtype.is_floating_point:
        return False
    if not statically_known_true(ov.shape[1] == rv.shape[1]):
        return False
    found = _token_of_row(tokens)
    if found is None:
        return False
    order, top_k = found
    num_tokens = ov.shape[0]
    if not isinstance(num_tokens, int) or num_tokens == 0 or rv.shape[1] == 0:
        return False
    if not _rows_match(order, top_k, rv.shape[0], num_tokens):
        return False
    with graph.inserting_before(n):
        scored = graph.call_function(_score_rows, (routed, scores))
        new = graph.call_function(SEGMENT_REDUCE_ROWS, (scored, order, num_tokens))
    mode = getattr(rv, "fake_mode", None)
    if mode is not None:
        with mode:
            scored.meta["example_value"] = _score_rows(rv, sv)
    new.meta.update(n.meta)
    n.replace_all_uses_with(new)
    graph.erase_node(n)
    counters["neuron"]["segment_reduce_rows"] += 1
    return True


def rewrite_moe_combine(gm: fx.GraphModule) -> bool:
    """Route the MoE dispatch gathers and combines of ``gm`` and its nested graphs."""
    changed = False
    for m in gm.modules():
        if not isinstance(m, fx.GraphModule):
            continue
        hit = False
        for n in list(m.graph.nodes):
            hit |= (
                _rewrite_gather(m.graph, n)
                or _rewrite_combine(m.graph, n)
                or _rewrite_score_combine(m.graph, n)
            )
        if hit:
            m.recompile()
            changed = True
    return changed


class MoeCombineRewrite(NeuronFXPass):
    """Route the MoE dispatch gather and combine to ops that lower to a gather-reduce."""

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        if not use_dynamic_nki_kernels():
            return PassResult(graph_module, False)
        return PassResult(graph_module, rewrite_moe_combine(graph_module))

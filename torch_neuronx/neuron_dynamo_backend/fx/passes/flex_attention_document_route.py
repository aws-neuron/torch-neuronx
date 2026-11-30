"""Run FlexAttention with a document-causal or sliding-window mask on the varlen attention kernels.

A mask that is exactly causal runs on the dense causal scaled_dot_product_attention, or on the
varlen kernels when a row has at least ``CAUSAL_VARLEN_MIN_SEQ`` tokens and they take the shape. A
mask that keeps every key runs on the varlen kernels, one sequence per row, from
``FULL_VARLEN_MIN_SEQ`` tokens per row, and on the scaled_dot_product_attention without a causal
mask below that.

The pass rewrites a flex_attention forward or backward node when the call has no score_mod and
the mask_mod is a causal mask over packed documents, a causal sliding window, or both. It also
rewrites a mask that keeps every key, and a document mask without the causal term. Any other node
is left for FlexAttentionNKILowering and FlexAttentionLegalization.
"""

import dataclasses
import logging
import operator

import torch
import torch.fx as fx
from torch._guards import detect_fake_mode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.decompositions import get_compile_decomposition_table
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass
from torch_neuronx.python_ops.nki_kernels import _flex_document_route as _route

logger = logging.getLogger(__name__)


def _submodule(gm, node):
    return getattr(gm, node.target, None) if getattr(node, "op", None) == "get_attr" else None


def _val(node):
    return node.meta.get("val") if isinstance(node, fx.Node) else None


# (tokens per call, document capacity) pairs that already logged the capacity warning.
_CAPACITY_WARNED = set()


class FlexAttentionDocumentRoute(NeuronFXPass):
    """Rewrite document-causal flex_attention nodes to the varlen attention kernels."""

    runs_on_region_bodies = True

    @property
    def name(self) -> str:
        """Return the pass name."""
        return "flex_attention_document_route"

    def _plan(self, gm, node, backward):
        """Return what ``_rewrite`` needs for a node the kernels can run, else None."""
        a = node.args
        if backward:
            q, k, v, out, lse, grad_out, grad_lse = a[:7]
            score, block_mask, scale, score_bufs, mask_bufs = a[7], a[9], a[10], a[12], a[13]
            if any(
                u.op != "call_function" or u.target != operator.getitem or u.args[1] > 2
                for u in node.users
            ):
                return None
            inputs = (q, k, v, out, lse, grad_out)
            if grad_lse is not None:
                inputs = (*inputs, grad_lse)
        else:
            q, k, v, score, block_mask, scale = a[:6]
            score_bufs, mask_bufs = a[7], a[8]
            if any(
                u.op != "call_function"
                or u.target != operator.getitem
                or (u.args[1] == 2 and u.users)
                for u in node.users
            ):
                return None
            inputs = (q, k, v)
        if score_bufs or not _route.is_identity_score(_submodule(gm, score)):
            return None
        if not isinstance(scale, float):
            return None
        vals = [_val(x) for x in (*inputs, *mask_bufs)]
        if backward and grad_lse is not None and tuple(vals[6].shape) != tuple(vals[4].shape):
            return None
        if any(x is None for x in vals):
            return None
        qv, kv_, vv = vals[:3]
        if not all(isinstance(n, int) for t in (qv, kv_, vv) for n in t.shape):
            return None
        if qv.dtype != torch.bfloat16 or qv.shape[2] != kv_.shape[2]:
            return None
        mask_gm = getattr(gm, block_mask[-1].target, None)
        if mask_gm is None:
            return None
        buf_shapes = [tuple(getattr(_val(b), "shape", ())) for b in mask_bufs]
        m = _route.match(mask_gm, buf_shapes, qv.shape[0], qv.shape[2])
        if m is None:
            return None
        shapes = (tuple(qv.shape), tuple(kv_.shape), tuple(vv.shape))
        grad_lse = len(inputs) == 7
        if m.kind == _route.CAUSAL:
            rows = dataclasses.replace(m, kind=_route.ROWS)
            long_row = qv.shape[2] >= _route.CAUSAL_VARLEN_MIN_SEQ and _route.supported_for(
                rows, *shapes, qv.dtype, scale, backward
            )
            # The causal sdpa backward takes no lse gradient: run the varlen kernels, one row each.
            if grad_lse or long_row:
                m = rows
        counts = tuple(c for c in (block_mask[2], block_mask[4]) if isinstance(c, fx.Node))
        sizes = (block_mask[-3], block_mask[-2])
        t = qv.shape[2]
        if not counts or not all(isinstance(x, int) and (t % x == 0 or x >= t) for x in sizes):
            return None
        if m.kind == _route.FULL:
            m = _route.full_on_varlen(m, *shapes, qv.dtype, scale, backward, grad_lse) or m
        small = scale > 0 and _route.small_window(m, *shapes, qv.dtype, sizes)
        packed = not small and _route.packed_documents(
            m, *shapes, qv.dtype, scale, backward, grad_lse
        )
        if not (small or packed) and not _route.supported_for(
            m, *shapes, qv.dtype, scale, backward, grad_lse
        ):
            return None
        bufs = counts + tuple(mask_bufs[i] for i in m.buffers)
        return m, scale, inputs, bufs, len(counts), sizes, small, packed

    def _inline(self, gm, node, fn, args):
        """Trace ``fn`` on the fake values of ``args`` and copy its graph in front of ``node``."""
        examples = [_val(x) for x in args]
        fake_mode = detect_fake_mode(examples)
        allow = fake_mode.allow_non_fake_inputs
        fake_mode.allow_non_fake_inputs = True
        try:
            # Decompose as the backend does before AOT, so the copied ops are ones it lowers.
            sub = make_fx(
                fn, decomposition_table=get_compile_decomposition_table(), tracing_mode="fake"
            )(*examples)
        finally:
            fake_mode.allow_non_fake_inputs = allow
        self._inlined += 1
        for sub_node in sub.graph.nodes:
            if sub_node.op == "get_attr":
                name = f"_flex_doc_{node.name}_{self._inlined}_{sub_node.target}".replace(".", "_")
                setattr(gm, name, getattr(sub, sub_node.target))
                sub_node.target = name
        phs = [n for n in sub.graph.nodes if n.op == "placeholder"]
        with gm.graph.inserting_before(node):
            return gm.graph.graph_copy(sub.graph, dict(zip(phs, args, strict=True)))

    def _shared(self, gm, node, m, bufs, n_counts, sizes, inputs, backward, tables=True):
        """The mask's cu_seqlens, valid flag and step tables, traced once per graph and mask.

        Every call with the same mask buffers, block counts and window gets the same values, so
        the layers of a graph, their recomputed forwards and their backwards share one build.
        """
        q, k = _val(inputs[0]), _val(inputs[1])
        b, h, t, d = q.shape
        mask_key = (m.kind, m.window, m.causal, n_counts, tuple(sizes), b, t, tuple(bufs))
        meta = self._built.get(mask_key)
        if meta is None:
            kw = {"kind": m.kind, "n_counts": n_counts, "block_sizes": sizes, "b": b, "t": t}
            kw["causal"] = m.causal

            def meta_fn(*x):
                return _route.metadata(*x, window=m.window, **kw)

            meta = tuple(self._inline(gm, node, meta_fn, bufs))
            self._built[mask_key] = meta
        if m.kind in (_route.CAUSAL, _route.FULL) or not tables:
            return meta
        table_key = (mask_key, backward, h, k.shape[1], d)
        tables = self._built.get(table_key)
        if tables is None:
            if backward:

                def table_fn(cu):
                    return _route.backward_tables(
                        cu, b=b, t=t, h=h, h_kv=k.shape[1], d=d, window=m.window, causal=m.causal
                    )
            else:

                def table_fn(cu):
                    return _route.forward_tables(
                        cu, b=b, t=t, h=h, window=m.window, causal=m.causal
                    )

            tables = tuple(self._inline(gm, node, table_fn, (meta[0],)))
            self._built[table_key] = tables
        return (*meta, *tables)

    def _rewrite(self, gm, node, backward):
        planned = self._plan(gm, node, backward)
        if planned is None:
            return False
        m, scale, inputs, bufs, n_counts, sizes, small, packed = planned
        kw = {
            "kind": m.kind,
            "scale": scale,
            "n_counts": n_counts,
            "block_sizes": sizes,
            "window": m.window,
            "small": small,
            "packed": packed,
            "causal": m.causal,
        }
        if small:
            shared = bufs
        else:
            shared = self._shared(gm, node, m, bufs, n_counts, sizes, inputs, backward, not packed)
            kw["precomputed"] = True
        if backward:
            kw["with_grad_lse"] = len(inputs) == 7

            def fn(q, k, v, out, lse, grad_out, *b):
                return _route.backward(q, k, v, out, lse, grad_out, *b, **kw)
        else:

            def fn(q, k, v, *b):
                return _route.forward(q, k, v, *b, **kw)

        results = self._inline(gm, node, fn, (*inputs, *shared))
        for user in list(node.users):
            idx = user.args[1]
            user.replace_all_uses_with(results[min(idx, len(results) - 1)])
            gm.graph.erase_node(user)
        gm.graph.erase_node(node)
        path = "small-window" if small else "packed flash" if packed else "varlen"
        if m.kind == _route.CAUSAL:
            path = "sdpa flash"
        if m.kind == _route.FULL:
            path = "sdpa flash (full mask)"
        mask = m.kind if m.causal else f"non-causal {m.kind}"
        msg = f"Ran {node.name} on the {path} attention kernels ({mask} mask, window {m.window})."
        if small or m.kind in (_route.ROWS, _route.CAUSAL, _route.FULL):
            logger.info(msg)
            return True
        q_shape = _val(inputs[0]).shape
        total = q_shape[0] * q_shape[2]
        n_docs = _route.capacity(total) - 1
        if (total, n_docs) not in _CAPACITY_WARNED:
            _CAPACITY_WARNED.add((total, n_docs))
            logger.warning(
                f"{msg} A call with more than {n_docs} documents in its {total} tokens gives NaN "
                f"outputs and grads (mean document length below {total // max(n_docs, 1)} tokens, "
                f"for example packed chat or SFT samples). Set {_route._ENV_CAPACITY} to a "
                "larger value for such data."
            )
        else:
            logger.info(msg)
        return True

    def _rewrite_block_sums(self, gm, node):
        """Build a document mask's BlockMask from per-block document tensors, not the dense mask."""
        p = _route.block_sum_plan(node)
        if p is None:
            return False

        kw = {"kind": p.match.kind, "b": p.b, "h": p.h, "t": p.t, "block": p.block}

        def fn(buf):
            return (_route.block_sums(buf, window=p.match.window, **kw),)

        (sums,) = self._inline(gm, node, fn, p.buffers)
        node.replace_all_uses_with(sums)
        gm.graph.erase_node(node)
        logger.info(
            f"Built the BlockMask of {node.name} from the {p.match.kind} tensor of its mask."
        )
        return True

    def call(self, gm: fx.GraphModule) -> PassResult:
        """Rewrite the flex_attention nodes that have a document-causal mask."""
        modified = False
        self._built, self._inlined = {}, 0
        try:
            for node in list(gm.graph.nodes):
                if node.op != "call_function":
                    continue
                if node.target == torch.ops.aten.sum.dim_IntList:
                    try:
                        modified |= self._rewrite_block_sums(gm, node)
                    except Exception as e:
                        logger.warning(f"Kept {node.name} on the dense BlockMask build: {e}")
                    continue
                backward = getattr(node.target, "__name__", "") == "flex_attention_backward"
                if not backward and node.target != torch.ops.higher_order.flex_attention:
                    continue
                try:
                    modified |= self._rewrite(gm, node, backward)
                except Exception as e:
                    logger.warning(f"Kept {node.name} on the default flex_attention path: {e}")
        finally:
            self._built = {}
        # A failed rewrite can leave shared metadata nodes with no user: drop them.
        if modified or self._inlined:
            gm.graph.eliminate_dead_code()
            gm.recompile()
        return PassResult(gm, modified=modified or bool(self._inlined))

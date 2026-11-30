"""FlexAttention with a document-causal or sliding-window mask on the varlen kernels.

``match`` reads the mask_mod graph of a flex_attention node and the shapes of its captured tensors.
It accepts causal masks that keep each query inside its own packed document:

- ``doc[b, q] == doc[b, kv]`` (or ``doc[q] == doc[kv]``) with a per-token document id that counts
  up from 0 along each row;
- ``kv >= start[doc_id[q]]``, the batch-1 form of TorchTitan's packed-document mask;
- ``q <= doc_end[b, kv]``, its batch-N form.

The causal term may also be ``q - off[doc[q]] >= kv - off[doc[kv]]`` next to ``doc[q] == doc[kv]``
(attention-gym's document mask), which is ``q >= kv`` inside a document.

Each of them may also have a sliding window, ``q - kv < W`` (or ``q - kv <= W - 1``, ``kv > q - W``,
``kv >= q - (W - 1)``). A causal mask with a window and no document term runs each batch row as one
sequence. A mask that is exactly ``q >= kv`` runs on the dense causal scaled_dot_product_attention.
In a compiled graph, such a call with at least ``CAUSAL_VARLEN_MIN_SEQ`` tokens per row runs on the
varlen kernels when they take the shape, and a mask that keeps every key runs on the
scaled_dot_product_attention without a causal mask.

``forward`` and ``backward`` take the captured tensors, find the documents on the device, and run
the kernels. The document boundaries never reach the host, so a new packing reuses the compiled
graph. When the captured tensors do not describe packed documents (for example a document id that
comes back after another document), when the BlockMask keeps other key blocks than the documents
do, or when a call has more documents than ``capacity`` allows, the output and the gradients are
NaN instead of a wrong attention.
"""

import collections
import dataclasses
import functools
import logging
import math
import operator
import os
import weakref

import torch
import torch.nn.functional as F  # noqa: N812
from torch.utils._python_dispatch import _disable_current_modes, _get_current_dispatch_mode

from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

logger = logging.getLogger(__name__)

_LOG2_E = 1.0 / math.log(2.0)
_A = torch.ops.aten

# Mask kinds.
DOC_IDS = "doc_ids"
DOC_START = "doc_start"
DOC_END = "doc_end"
ROWS = "rows"
CAUSAL = "causal"
FULL = "full"


@dataclasses.dataclass(frozen=True)
class Match:
    kind: str
    buffers: tuple  # positions in mask_mod_other_buffers, in the order ``prepare`` takes them
    batch_indexed: bool  # whether the per-token buffer is (B, T) and indexed with b
    window: int = 0  # keys with q - kv < window; 0 when the mask has no window
    causal: bool = True


# Mask expressions. ``_expr`` reads a mask_mod graph into these nodes, in one canonical form:
# ``le`` and ``lt`` become ``ge`` and ``gt`` with swapped sides, the sides of ``eq`` are sorted,
# the terms of ``And`` are flattened, deduplicated and sorted, and an empty ``And`` is true.


@dataclasses.dataclass(frozen=True)
class Placeholder:
    index: int  # mask_mod argument: 0 b, 1 h, 2 q, 3 kv, then the captured buffers


@dataclasses.dataclass(frozen=True)
class Const:
    value: int


@dataclasses.dataclass(frozen=True)
class Opaque:
    what: str  # a node that no mask form uses


@dataclasses.dataclass(frozen=True)
class Index:
    base: object
    indices: tuple


@dataclasses.dataclass(frozen=True)
class Sub:
    lhs: object
    rhs: object


@dataclasses.dataclass(frozen=True)
class Compare:
    op: str  # "ge", "gt" or "eq"
    lhs: object
    rhs: object


@dataclasses.dataclass(frozen=True)
class And:
    terms: tuple


TRUE = And(())


def _and(terms):
    flat = []
    for e in terms:
        flat.extend(e.terms if isinstance(e, And) else (e,))
    return And(tuple(sorted(dict.fromkeys(flat), key=repr)))


def _eq(lhs, rhs):
    return Compare("eq", *sorted((lhs, rhs), key=repr))


class _Arg:
    B, H, Q, KV = range(4)


_B, _Q, _KV = (Placeholder(i) for i in (_Arg.B, _Arg.Q, _Arg.KV))
_CAUSAL = Compare("ge", _Q, _KV)


def _buf(i):
    return Placeholder(4 + i)


# The op of each comparison target. ``le`` and ``lt`` swap their sides.
_COMPARE_OP = {
    _A.ge.Tensor: "ge",
    _A.le.Tensor: "ge",
    _A.gt.Tensor: "gt",
    _A.lt.Tensor: "gt",
    _A.ge.Scalar: "ge",
    _A.le.Scalar: "ge",
    _A.gt.Scalar: "gt",
    _A.lt.Scalar: "gt",
}


def _expr(node, ph):
    """The mask expression rooted at ``node``, in canonical form."""
    if node.op == "placeholder":
        return Placeholder(ph[node])
    if node.op != "call_function":
        return Opaque(node.op)
    t, a = node.target, node.args
    match t:
        case _A.bitwise_and.Tensor | _A.logical_and.default:
            return _and(_expr(x, ph) for x in a)
        case _A.new_ones.default if node.kwargs.get("dtype") == torch.bool:
            return TRUE
        case _A.index.Tensor:
            return Index(_expr(a[0], ph), tuple(_expr(i, ph) for i in a[1]))
        case _A.ge.Tensor | _A.gt.Tensor:
            return Compare(_COMPARE_OP[t], _expr(a[0], ph), _expr(a[1], ph))
        case _A.le.Tensor | _A.lt.Tensor:
            x, y = _expr(a[0], ph), _expr(a[1], ph)
            return Compare(_COMPARE_OP[t], y, x)
        case _A.eq.Tensor:
            return _eq(_expr(a[0], ph), _expr(a[1], ph))
        case _A.sub.Tensor if len(a) == 2 and not node.kwargs:
            lhs = _expr(a[0], ph)
            return Sub(lhs, Const(int(a[1])) if isinstance(a[1], int) else _expr(a[1], ph))
        case _A.ge.Scalar | _A.gt.Scalar if isinstance(a[1], int):
            return Compare(_COMPARE_OP[t], _expr(a[0], ph), Const(int(a[1])))
        case _A.le.Scalar | _A.lt.Scalar if isinstance(a[1], int):
            return Compare(_COMPARE_OP[t], Const(int(a[1])), _expr(a[0], ph))
    return Opaque(str(t))


def _window(e):
    """The window W of a ``q - kv < W`` term in any of its forms, else None."""
    match e:
        # W > q - kv or kv > q - W, and their ">=" forms
        case (
            Compare("gt" | "ge", Const(w), Sub(Placeholder(_Arg.Q), Placeholder(_Arg.KV)))
            | Compare("gt" | "ge", Placeholder(_Arg.KV), Sub(Placeholder(_Arg.Q), Const(w)))
        ):
            w += e.op == "ge"
            return w if w >= 1 else None
    return None


def match(mask_gm, buffer_shapes, batch, seqlen):
    """Return a ``Match`` for a document-causal mask_mod, else None.

    ``buffer_shapes`` are the shapes of the mask_mod's captured tensors, in placeholder order.
    """
    nodes = list(mask_gm.graph.nodes)
    phs = [n for n in nodes if n.op == "placeholder"]
    out = next(n for n in nodes if n.op == "output").args[0]
    if not isinstance(out, torch.fx.Node) or len(phs) != 4 + len(buffer_shapes):
        return None
    return match_expr(_expr(out, {p: i for i, p in enumerate(phs)}), buffer_shapes, batch, seqlen)


def _always_true(e):
    """Whether ``e`` holds for every index, for example ``q >= 0``."""
    match e:
        case Compare("ge", Placeholder(i), Const(c)) if i < 4 and c <= 0:
            return True
        case Compare("gt", Placeholder(i), Const(c)) if i < 4 and c < 0:
            return True
    return False


def match_expr(e, buffer_shapes, batch, seqlen):
    """``match`` for a mask expression in the canonical form of ``_expr``."""
    if not isinstance(e, And):
        e = And((e,))
    e = _logical_causal(_and(x for x in e.terms if not _always_true(x)))
    if e == TRUE:
        return Match(FULL, (), True, causal=False)
    if _CAUSAL not in e.terms:
        # Without the causal term, only equal document ids keep a query inside its document.
        if len(e.terms) != 1:
            return None
        m = _match_documents(e.terms[0], buffer_shapes, batch, seqlen)
        return dataclasses.replace(m, causal=False) if m and m.kind == DOC_IDS else None
    terms = [x for x in e.terms if x != _CAUSAL]
    windows = [w for w in map(_window, terms) if w is not None]
    terms = [x for x in terms if _window(x) is None]
    if len(windows) > 1 or len(terms) > 1:
        return None
    window = windows[0] if windows else 0
    if not terms:
        return Match(ROWS, (), True, window) if window else Match(CAUSAL, (), True)
    m = _match_documents(terms[0], buffer_shapes, batch, seqlen)
    return dataclasses.replace(m, window=window) if m else None


def _local(e, idx):
    """``(off, doc)`` of ``idx - off[doc[idx]]``, else None."""
    match e:
        case Sub(Placeholder(i), Index(Placeholder(o) as off, (Index(doc, (Placeholder(j),)),))):
            if i == j == idx and o >= 4:
                return off, doc
    return None


def _logical_causal(e):
    """``e`` with ``q - off[doc[q]] >= kv - off[doc[kv]]`` read as ``q >= kv``.

    It needs ``doc[q] == doc[kv]`` in ``e`` too. Inside one document both sides subtract the same
    offset, so the two terms keep the same pairs.
    """
    terms = []
    for x in e.terms:
        local = _local(x.lhs, _Arg.Q) if isinstance(x, Compare) and x.op == "ge" else None
        same_doc = local and _eq(Index(local[1], (_Q,)), Index(local[1], (_KV,))) in e.terms
        terms.append(_CAUSAL if same_doc and local == _local(x.rhs, _Arg.KV) else x)
    return _and(terms)


def _match_documents(other, buffer_shapes, batch, seqlen):
    for i, shape in enumerate(buffer_shapes):
        b = _buf(i)
        row = tuple(shape) == (batch, seqlen)
        flat = tuple(shape) == (seqlen,) and batch == 1
        # doc[b, q] == doc[b, kv] / doc[q] == doc[kv]
        for idx_q, idx_kv, ok in (((_B, _Q), (_B, _KV), row), ((_Q,), (_KV,), flat)):
            want = _eq(Index(b, idx_q), Index(b, idx_kv))
            if ok and other == want:
                return Match(DOC_IDS, (i,), row)
        # q <= doc_end[b, kv]
        if row and other == Compare("ge", Index(b, (_B, _KV)), _Q):
            return Match(DOC_END, (i,), True)
        # kv >= start[doc_id[q]]
        if flat:
            for j, shape_j in enumerate(buffer_shapes):
                if j != i and len(shape_j) == 1:
                    want = Compare("ge", _KV, Index(_buf(j), (Index(b, (_Q,)),)))
                    if other == want:
                        return Match(DOC_START, (i, j), False)
    return None


# BlockMask builds: create_block_mask evaluates the mask_mod on the dense (B, H, Q, KV) grid and
# sums each block. ``block_sum_plan`` reads that graph back to a mask expression.

_VIEWS = (_A.view.default, _A._unsafe_view.default, _A.reshape.default, _A.unsqueeze.default)
_ELEMENTWISE = (
    _A.bitwise_and.Tensor,
    _A.logical_and.default,
    _A.ge.Tensor,
    _A.le.Tensor,
    _A.gt.Tensor,
    _A.lt.Tensor,
    _A.eq.Tensor,
    _A.sub.Tensor,
    _A.ge.Scalar,
    _A.le.Scalar,
    _A.gt.Scalar,
    _A.lt.Scalar,
)


@dataclasses.dataclass(frozen=True)
class _Var:
    index: int  # a grid coordinate of ``_Dense``, before ``_canon`` names it b, h, q or kv


class _Dense:
    """Mask expression and per-dimension grid coordinate of each value of a dense mask graph.

    Each use of an ``arange`` is a new coordinate. Broadcasting joins the coordinates that meet
    on one dimension, so a coordinate ends up as the b, h, q or kv of the output dimension it
    reaches. A dimension of None is constant.
    """

    def __init__(self):
        self.parent = []
        self.size = []
        self.buffers = []

    def find(self, v):
        while self.parent[v] != v:
            v = self.parent[v]
        return v

    def join(self, dims_list, rank):
        out = []
        for k in range(rank):
            vs = [d[k - rank + len(d)] for d in dims_list if k - rank + len(d) >= 0]
            vs = [self.find(v) for v in vs if v is not None]
            for v in vs[1:]:
                self.parent[v] = vs[0]
            out.append(vs[0] if vs else None)
        return tuple(out)

    def visit(self, node):
        val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
        if not isinstance(val, torch.Tensor) or node.op != "call_function":
            raise ValueError(node)
        shape = tuple(val.shape)
        t, a = node.target, node.args
        if t in (_A.arange.start_step, _A.arange.start, _A.arange.default):
            start = 0 if t == _A.arange.default else a[0]
            step = a[2] if len(a) > 2 else 1
            if start != 0 or step != 1 or len(shape) != 1:
                raise ValueError(node)
            self.parent.append(len(self.parent))
            self.size.append(shape[0])
            v = len(self.parent) - 1
            return _Var(v), (v,)
        if t in (_A.full.default, _A.new_ones.default, _A.ones.default):
            if val.dtype != torch.bool or (t == _A.full.default and a[1] is not True):
                raise ValueError(node)
            return TRUE, (None,) * len(shape)
        if t in _VIEWS or t == _A.expand.default or t == _A.constant_pad_nd.default:
            e, dims = self.visit(a[0])
            in_shape = tuple(a[0].meta["val"].shape)
            if t == _A.constant_pad_nd.default:
                if any(a[1]):
                    raise ValueError(node)
                return e, dims
            if t == _A.expand.default:
                lead = len(shape) - len(in_shape)
                out = [None] * lead + [
                    d if n == s else None
                    for d, n, s in zip(dims, in_shape, shape[lead:], strict=True)
                ]
                return e, tuple(out)
            moved = [d for d, n in zip(dims, in_shape, strict=True) if n != 1]
            if [n for n in in_shape if n != 1] != [n for n in shape if n != 1]:
                raise ValueError(node)
            it = iter(moved)
            return e, tuple(next(it) if n != 1 else None for n in shape)
        if t == _A.index.Tensor:
            base, idx = a
            if (
                any(not isinstance(i, torch.fx.Node) for i in idx)
                or len(idx) != base.meta["val"].dim()
            ):
                raise ValueError(node)
            if base not in self.buffers:
                self.buffers.append(base)
            visited = [self.visit(i) for i in idx]
            dims = self.join([d for _, d in visited], len(shape))
            return Index(_buf(self.buffers.index(base)), tuple(e for e, _ in visited)), dims
        if t not in _ELEMENTWISE or node.kwargs:
            raise ValueError(node)
        visited = [self.visit(x) if isinstance(x, torch.fx.Node) else None for x in a]
        dims = self.join([d for v in visited if v for d in (v[1],)], len(shape))
        if any(not v and type(x) is not int for v, x in zip(visited, a, strict=True)):
            raise ValueError(node)
        es = [v[0] if v else Const(x) for v, x in zip(visited, a, strict=True)]
        match t:
            case _A.bitwise_and.Tensor | _A.logical_and.default:
                return _and(es), dims
            case _A.eq.Tensor:
                return _eq(*es), dims
            case _A.sub.Tensor:
                return Sub(*es), dims
            case _A.le.Tensor | _A.lt.Tensor | _A.le.Scalar | _A.lt.Scalar:
                return Compare(_COMPARE_OP[t], es[1], es[0]), dims
        return Compare(_COMPARE_OP[t], *es), dims


def _canon(e, coords):
    """``e`` with each grid coordinate replaced by ``coords``, in the form of ``_expr``."""
    match e:
        case _Var(v):
            return coords[v]
        case Index(base, indices):
            return Index(_canon(base, coords), tuple(_canon(i, coords) for i in indices))
        case And(terms):
            return _and(_canon(x, coords) for x in terms)
        case Compare("eq", lhs, rhs):
            return _eq(_canon(lhs, coords), _canon(rhs, coords))
        case Compare(op, lhs, rhs):
            return Compare(op, _canon(lhs, coords), _canon(rhs, coords))
        case Sub(lhs, rhs):
            return Sub(_canon(lhs, coords), _canon(rhs, coords))
    return e


@dataclasses.dataclass(frozen=True)
class BlockSumPlan:
    match: Match
    buffers: tuple  # the FX nodes of the mask buffers, in ``match.buffers`` order
    b: int
    h: int
    t: int
    block: int


_BLOCK_SUM_USERS = (_A.eq.Scalar, _A.gt.Scalar, _A.lt.Scalar, _A.ne.Scalar)


def block_sum_plan(node):
    """Return a ``BlockSumPlan`` when ``node`` sums a document mask per block, else None.

    ``node`` is the ``sum`` of create_block_mask's ``_convert_mask_to_block_mask``: the dense mask
    viewed as (B, H, Q / QB, QB, KV / KB, KB), permuted to put the two block dimensions last.
    Only a doc_ids (``doc[b, q] == doc[b, kv]``) or doc_end (``q <= end[b, kv]``) mask, with or
    without a window, is planned, with Q == KV and square blocks. Its users must only compare the
    sum with 0 and the block size.
    """
    if node.op != "call_function" or node.target != _A.sum.dim_IntList or node.kwargs:
        return None
    if len(node.args) != 2 or sorted(d % 6 for d in node.args[1]) != [4, 5]:
        return None
    perm = node.args[0]
    if perm.op != "call_function" or perm.target != _A.permute.default:
        return None
    if list(perm.args[1]) != [0, 1, 2, 4, 3, 5]:
        return None
    view = perm.args[0]
    if view.op != "call_function" or view.target not in _VIEWS[:3]:
        return None
    dense = view.args[0]
    b, h, nq, qb, nk, kb = view.meta["val"].shape
    if (
        tuple(dense.meta["val"].shape) != (b, h, nq * qb, nk * kb)
        or dense.meta["val"].dtype != torch.bool
    ):
        return None
    if nq != nk or qb != kb or qb < 2:
        return None
    full = qb * kb
    for u in node.users:
        if u.target not in _BLOCK_SUM_USERS or u.args[1] not in (0, full) or u.kwargs:
            return None
    walk = _Dense()
    try:
        e, dims = walk.visit(dense)
    except (ValueError, KeyError, TypeError, StopIteration):
        return None
    role = {walk.find(v): i for i, v in enumerate(dims) if v is not None}
    coords = {}
    for v in range(len(walk.parent)):
        r = role.get(walk.find(v))
        if r is None:
            if walk.size[v] != 1 or b != 1:
                return None
            r = 0
        coords[v] = Placeholder(r)
    t = nq * qb
    shapes = [tuple(x.meta["val"].shape) for x in walk.buffers]
    m = match_expr(_canon(e, coords), shapes, b, t)
    if m is None or m.kind not in (DOC_IDS, DOC_END) or not m.causal:
        return None
    return BlockSumPlan(m, tuple(walk.buffers[i] for i in m.buffers), b, h, t, qb)


def block_sums(buf, *, kind, b, h, t, block, window=0):
    """Per-block sums of a document mask, for the comparisons of ``_convert_mask_to_block_mask``.

    A block holds 0 for no kept pair, the block size squared when it keeps every pair, else 1.
    Diagonal blocks are never full. Below the diagonal, the closest pair of a block is (first query,
    last key) and the farthest is (last query, first key), so the window keeps some pair only when
    it keeps the closest one, and every pair only when it keeps the farthest one.
    """
    n = t // block
    dev = buf.device
    q = torch.arange(n, device=dev).view(n, 1)
    kv = torch.arange(n, device=dev).view(1, n)
    below = kv < q
    near, inside = below, below
    if window:
        near = below & (q * block - kv * block - (block - 1) < window)
        inside = below & (q * block + (block - 1) - kv * block < window)
    if kind == DOC_END:
        kept, full = _doc_end_blocks(buf.reshape(b, n, block), q, kv, below, inside, block, window)
    else:
        kept, full = _doc_ids_blocks(buf.reshape(b, t), q, kv, near, inside, block)
    sums = torch.where(full, block * block, kept.to(torch.int64))
    return sums.view(b, 1, n, n).expand(b, h, n, n)


def _doc_ids_blocks(ids, q, kv, near, inside, block):
    """Kept and full blocks of ``doc[b, q] == doc[b, kv]``.

    With doc ids that never go down along a row (as TorchTitan's cumsum makes them), a kept pair
    below the diagonal needs the document of the block's last key to be the document of its first
    query, and a full block needs one document from its first key to its last query. Doc ids that
    go down somewhere keep every block that the causal mask and the window keep, as partial blocks:
    flex_attention then masks each pair with the mask_mod.
    """
    blocks = ids.reshape(ids.shape[0], -1, block)
    first, last = blocks[:, :, 0], blocks[:, :, -1]
    sorted_rows = (ids[:, 1:] >= ids[:, :-1]).all()
    kept = (q == kv) | (near & ((last.unsqueeze(1) == first.unsqueeze(2)) | ~sorted_rows))
    full = inside & (first.unsqueeze(1) == last.unsqueeze(2)) & sorted_rows
    return kept, full


def _doc_end_blocks(end, q, kv, below, inside, block, window):
    """Kept and full blocks of ``q <= end[b, kv]``, exact for any ``end``.

    A diagonal block keeps (kv, kv) when ``end[kv] >= kv``. Below the diagonal the first query is
    the easiest one: a block keeps a pair when a key that the window keeps for the first query has
    an end at or after it. A block is full when its smallest end is at or after its last query.
    """
    n = end.shape[1]
    keys = torch.arange(n * block, device=end.device).view(n, block)
    lowest = torch.iinfo(end.dtype).min if not end.dtype.is_floating_point else float("-inf")
    first_q = q * block
    in_window = keys.view(1, n, block) >= (first_q - window + 1).view(n, 1, 1) if window else None
    reach = end.unsqueeze(1)
    if in_window is not None:
        reach = torch.where(in_window, reach, lowest)
    kept = (below & (reach.amax(-1) >= first_q)) | ((q == kv) & (end >= keys).any(-1).unsqueeze(1))
    full = inside & (end.amin(-1).unsqueeze(1) >= first_q + block - 1)
    return kept, full


def _row_starts(key):
    """(B, T) bool: a new document starts at this token (row starts included)."""
    first = torch.ones_like(key[:, :1], dtype=torch.bool)
    return torch.cat([first, key[:, 1:] != key[:, :-1]], dim=1)


def documents(kind, buffers, batch, seqlen):
    """Return (B*T,) document starts and a 0-dim valid flag, both on the device."""
    pos = torch.arange(seqlen, dtype=torch.int32, device=buffers[0].device).expand(batch, seqlen)
    if kind == DOC_IDS:
        ids = buffers[0].reshape(batch, seqlen)
        new = _row_starts(ids)
        # Each row counts its documents 0, 1, 2, ...: then an id is its document's index.
        step = ids[:, 1:] - ids[:, :-1]
        valid = (ids[:, 0] == 0).all() & ((step == 0) | (step == 1)).all()
    elif kind == DOC_START:
        doc_id = buffers[0].reshape(1, seqlen)
        new = _row_starts(doc_id)
        # Document j is the j-th run; _route checks that start[j] is its first token.
        step = doc_id[:, 1:] - doc_id[:, :-1]
        valid = (doc_id[0, 0] == 0) & ((step == 0) | (step == 1)).all()
    else:
        end = buffers[0].reshape(batch, seqlen).to(torch.int32)
        last = torch.cat(
            [end[:, 1:] != end[:, :-1], torch.ones_like(end[:, :1], dtype=torch.bool)], 1
        )
        new = torch.cat([torch.ones_like(last[:, :1]), last[:, :-1]], dim=1)
        # A document's end is its last token, and the end stays fixed inside it.
        valid = torch.where(last, end == pos, end > pos).all()
    return new.reshape(-1), valid


def _cumsum(x):
    """Inclusive int32 cumsum of a 1-D tensor in 128-element rows: a long cumsum compiles slowly."""
    if x.shape[0] % 128:
        return torch.cumsum(x, 0, dtype=torch.int32)
    rows = torch.cumsum(x.view(-1, 128), 1, dtype=torch.int32)
    last = rows[:, -1]
    return (rows + (torch.cumsum(last, 0, dtype=torch.int32) - last)[:, None]).reshape(-1)


def cu_seqlens(new, n_cu, seg=None):
    """cu_seqlens with ``n_cu`` entries from document starts; pad entries hold the token count.

    ``seg`` is the document index of each token, when the caller has it.
    """
    if seg is None:
        seg = _cumsum(new.to(torch.int32)) - 1
    # Document j starts at the first token whose document index is at least j.
    total = seg.shape[0]
    pos = torch.arange(total, dtype=torch.int32, device=seg.device).view(1, -1)
    entry = torch.arange(n_cu, dtype=torch.int32, device=seg.device).view(-1, 1)
    return torch.where(seg.view(1, -1) >= entry, pos, total).amin(1).to(torch.int32)


_ENV_CAPACITY = "TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY"


def capacity(total, rows=False):
    """Return the cu_seqlens entries: at most ``capacity - 1`` documents per call.

    A compiled call with more documents gives NaN. The default allows a mean document length of
    32 tokens up to 512 entries, which covers packed chat and SFT samples, and of 128 tokens above.
    The varlen backward declines a larger table at 65536 tokens, so the larger count stops at 512.
    Document ids must count up from 0 along a row, by 0 or 1 per token. ``rows``: one sequence per
    batch row, which keeps 128 tokens per entry, since every entry adds steps to the kernels.
    """
    if plan.fast_paths() and not rows:
        cap = max(2, min(total // 32, max(total // 128, 512)))
    else:
        cap = max(2, total // 128)
    return int(os.environ.get(_ENV_CAPACITY, 0)) or cap


def _blocks_match(cu, counts, block_sizes, b, t, window, causal=True):
    """Whether the BlockMask keeps the same partial and full key blocks as the documents' mask.

    flex_attention skips the blocks that the BlockMask leaves out and does not mask the full
    blocks, so a BlockMask built from another mask must not run here. A block size of at least
    ``t`` is one block.
    """
    qb, kvb = block_sizes
    first = torch.arange(0, t, qb, device=cu.device)
    last = torch.clamp(first + qb - 1, max=t - 1)
    rows = torch.arange(b, device=cu.device).view(b, 1) * t
    starts = cu.view(1, 1, -1).to(torch.int64)

    def doc_start(p):
        g = (rows + p.view(1, -1)).unsqueeze(-1)
        lo = torch.where(starts <= g, starts, 0).amax(-1) - rows
        # Row p keeps keys from its document start or p - window + 1, whichever is later.
        return torch.maximum(lo, p.view(1, -1) - (window - 1)) if window else lo

    if causal:
        live = last // kvb - doc_start(first) // kvb + 1
        # A key block is full when it is inside [first key of the last row, first row].
        full = torch.clamp((first + 1) // kvb - (doc_start(last) + kvb - 1) // kvb, min=0)
    else:

        def doc_end(p):
            g = (rows + p.view(1, -1)).unsqueeze(-1)
            return torch.where(starts > g, starts, rows.unsqueeze(-1) + t).amin(-1) - rows - 1

        live = doc_end(last) // kvb - doc_start(first) // kvb + 1
        # A key block is full when it is inside [first key of the last row, last key of the first].
        full = torch.clamp((doc_end(first) + 1) // kvb - (doc_start(last) + kvb - 1) // kvb, min=0)
    n_q = first.shape[0]
    have = [c[:, :, :n_q].to(torch.int64) for c in counts]
    if len(have) == 1:
        return (have[0] == live.unsqueeze(1)).all()
    return ((have[0] == (live - full).unsqueeze(1)).all()) & ((have[1] == full.unsqueeze(1)).all())


def _row_blocks_match(counts, block_sizes, t, window, causal):
    """``_blocks_match`` for one sequence per batch row, without the cu_seqlens reads."""
    qb, kvb = block_sizes
    first = torch.arange(0, t, qb, dtype=torch.int64, device=counts[0].device)
    last = torch.clamp(first + qb - 1, max=t - 1)
    lo_first, lo_last = (
        torch.clamp(p - window + 1, min=0) if window else p * 0 for p in (first, last)
    )
    hi_last = last if causal else torch.full_like(last, t - 1)
    hi_first = first if causal else torch.full_like(first, t - 1)
    live = hi_last // kvb - lo_first // kvb + 1
    full = torch.clamp((hi_first + 1) // kvb - (lo_last + kvb - 1) // kvb, min=0)
    have = [c[:, :, : first.shape[0]].to(torch.int64) for c in counts]
    if len(have) == 1:
        return (have[0] == live).all()
    return (have[0] == live - full).all() & (have[1] == full).all()


def _route(kind, buffers, counts, block_sizes, b, t, window, n_cu=None, causal=True):
    n_cu = capacity(b * t, rows=kind == ROWS) if n_cu is None else n_cu
    if kind in (CAUSAL, FULL):
        # One sequence per row; this cu only feeds the BlockMask check.
        n_cu = b + 1
    qb, kvb = block_sizes
    if kind == CAUSAL and not window and qb == kvb and t % qb == 0:
        # Query block i keeps the diagonal block partial and the i blocks before it full.
        n = torch.arange(n_cu, dtype=torch.int32, device=counts[0].device)
        i = torch.arange(t // qb, dtype=torch.int32, device=counts[0].device)
        have = [c[:, :, : t // qb].to(torch.int32) for c in counts]
        if len(have) == 1:
            return torch.clamp(n, max=b) * t, (have[0] == i + 1).all()
        return torch.clamp(n, max=b) * t, (have[0] == 1).all() & (have[1] == i).all()
    if kind in (ROWS, CAUSAL, FULL):
        # Full capacity: the kernels' table build faults on a short cu that the graph computes.
        n = torch.arange(n_cu, dtype=torch.int32, device=counts[0].device)
        cu = torch.clamp(n, max=b) * t
        return cu, _row_blocks_match(counts, block_sizes, t, window, causal and kind != FULL)
    new, valid = documents(kind, buffers, b, t)
    if kind == DOC_START:
        # TorchTitan's offsets are the cu_seqlens, so the graph needs no count. Check them.
        doc_id, offsets = buffers[0].reshape(-1), buffers[1].reshape(-1).to(torch.int32)
        if offsets.shape[0] < n_cu:
            offsets = torch.nn.functional.pad(offsets, (0, n_cu - offsets.shape[0]), value=t)
        cu = offsets[:n_cu].clamp(0, t)
        pos = torch.arange(t, dtype=torch.int32, device=cu.device)
        last = doc_id[-1]
        valid = valid & torch.where(new, offsets[doc_id.to(torch.int64)] == pos, True).all()
        entry = torch.arange(n_cu, dtype=torch.int32, device=cu.device)
        valid = valid & (last < n_cu - 1) & torch.where(entry > last, cu == t, True).all()
    elif kind == DOC_IDS:
        ids = buffers[0].reshape(b, t).to(torch.int32)
        n_docs = ids[:, -1] + 1
        first = torch.cumsum(n_docs, 0, dtype=torch.int32) - n_docs
        cu = cu_seqlens(None, n_cu, (ids + first[:, None]).reshape(-1))
        valid = valid & (n_docs.sum() < n_cu)
    else:
        cu = cu_seqlens(new, n_cu)
        valid = valid & (new.sum() < n_cu)
    return cu, valid & _blocks_match(cu, counts, block_sizes, b, t, window, causal)


_MAX_CAUSAL_HEAD_DIM = 192
# From this many tokens per row, an exactly causal call compiles faster on the varlen kernels.
CAUSAL_VARLEN_MIN_SEQ = 10240
# From this many tokens per row, a full-mask call compiles faster on the varlen kernels.
FULL_VARLEN_MIN_SEQ = 8192
# Below this many tokens per row, a compiled full-mask graph runs faster than the eager runner.
FULL_EAGER_MIN_SEQ = 4096


def causal_supported(q_shape, k_shape, v_shape, dtype, scale, backward=False, causal=True):
    """Whether the causal (or full-mask) scaled_dot_product_attention runs on its NKI kernel."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import (
        _can_use_nki_flash_attention,
        _can_use_nki_flash_attention_backward,
    )

    b, hq, t, d = q_shape
    if not (
        dtype == torch.bfloat16
        and max(d, v_shape[3]) <= _MAX_CAUSAL_HEAD_DIM
        and scale > 0
        and k_shape[0] == b
        and k_shape[2] == t
        and k_shape[3] == d
        and v_shape[2] == t
        and hq % k_shape[1] == 0
    ):
        return False
    q, k, v = (torch.empty(s, dtype=dtype, device="meta") for s in (q_shape, k_shape, v_shape))
    if backward:
        return _can_use_nki_flash_attention_backward(q, k, v, scale=scale, is_causal=causal)
    return _can_use_nki_flash_attention(q, k, v, scale=scale)


def packed_documents(m, q_shape, k_shape, v_shape, dtype, scale, backward=False, grad_lse=False):
    """Whether a document mask runs on the nkilib flash kernels with per-token key bounds.

    The varlen kernels take one head dim of at most 128 for q, k and v. A direction they do not
    take (for example MLA: q / k 192, v 128) runs on attention_cte or attention_bwd with sequence
    packing instead. Those compute every causal tile and mask the keys of other documents, so the
    cost is the cost of causal attention. Each direction checks its own kernels: both families
    take and give flex_attention's lse, so the forward and the backward may run on different ones.
    """
    if not _packs(m) or grad_lse or q_shape[0] * q_shape[2] >= 1 << 24:
        return False
    if supported(q_shape, k_shape, v_shape, dtype, backward=backward):
        return False
    return causal_supported(q_shape, k_shape, v_shape, dtype, scale, backward=backward)


def _packs(m):
    return m.kind in (DOC_IDS, DOC_START, DOC_END) and not m.window and m.causal


def _packed_bounds(cu, b, t):
    """fp32 (B, T) first key of each token's document and the row end, from cu_seqlens."""
    c = cu.to(torch.float32)
    pos = torch.arange(b * t, dtype=torch.float32, device=cu.device).view(-1, 1)
    first = torch.where(c.view(1, -1) <= pos, c.view(1, -1), 0.0).amax(-1)
    row = torch.arange(b, dtype=torch.float32, device=cu.device).view(b, 1) * t
    bound_min = first.view(b, t) - row
    return bound_min, torch.full_like(bound_min, float(t))


def _packed_forward(q, k, v, bound_min, bound_max, scale):
    """Causal attention with per-token key bounds: output and natural-log lse ``(B, Hq, T)``."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import wrapped_flash_fwd
    from torch_neuronx.utils import get_logical_neuron_cores

    b, h, t, e = q.shape
    hkv, dv = k.shape[1], v.shape[-1]
    lo, hi = (x.unsqueeze(1).expand(b, h, t).reshape(b * h, t, 1) for x in (bound_min, bound_max))
    # attention_cte takes bounds only at scale 1: q * scale goes in as bf16 hi + lo parts.
    if plan.fast_paths():
        qs = q.float() * scale
        q_hi = (qs.view(torch.int32) & -65536).view(torch.float32)
        q = torch.cat([q_hi, qs - q_hi], -1).to(q.dtype)
        k = torch.cat([k, k], -1)
    else:
        q = (q.float() * scale).to(q.dtype)
    e = q.shape[-1]
    out, neg_max, sum_recip = wrapped_flash_fwd[(int(get_logical_neuron_cores()),)](
        q.reshape(b * h, t, e),
        k.reshape(b * hkv, t, e),
        v.reshape(b * hkv, t, dv),
        tp_q=True,
        tp_k=True,
        scale=1.0,
        causal_mask=True,
        cache_softmax=True,
        bound_min=lo.contiguous(),
        bound_max=hi.contiguous(),
    )
    lse = -(neg_max + torch.log(sum_recip))
    lse = lse.to(torch.float32).reshape(b, h, *lse.shape[-2:]).transpose(-2, -1).reshape(b, h, t)
    return out.reshape(b, h, t, dv), lse


def _packed_backward(q, k, v, out, lse, grad_out, bound_min, bound_max, scale):
    """Gradients of ``_packed_forward`` from the natural-log lse."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import wrapped_flash_bwd
    from torch_neuronx.utils import get_logical_neuron_cores

    b, h, t, _ = q.shape
    lnc = int(get_logical_neuron_cores())
    grid = (lnc,) if b * k.shape[1] % lnc == 0 else ()
    lse_4d = lse.float().reshape(b, h, t // 128, 128).transpose(-2, -1).contiguous()
    dq, dk, dv = wrapped_flash_bwd[grid](
        q.transpose(-2, -1),
        k.transpose(-2, -1),
        v.transpose(-2, -1),
        out.transpose(-2, -1),
        grad_out.transpose(-2, -1),
        lse_4d,
        bound_min=bound_min.contiguous(),
        bound_max=bound_max.contiguous(),
        use_causal_mask=True,
        mixed_precision=True,
        softmax_scale=scale,
    )
    return dq.transpose(-2, -1), dk.transpose(-2, -1), dv.transpose(-2, -1)


def supported_for(
    m, q_shape, k_shape, v_shape, dtype, scale, backward=False, grad_lse=False, eager=False
):
    """Whether the varlen kernels or the sdpa take this call (meta only).

    The causal and full masks run on scaled_dot_product_attention. A causal backward with an lse
    gradient runs on the varlen kernels, and a full-mask one keeps the default path. ``varlen``
    gives the kernels that ``m`` runs on as one sequence per batch row.
    """
    # The kernels mask scores with a large negative value: a scale <= 0 would unmask them.
    if not scale > 0:
        return False
    if m.kind == FULL:
        return not (backward and grad_lse) and causal_supported(
            q_shape, k_shape, v_shape, dtype, scale, backward=backward, causal=False
        )
    if m.kind == CAUSAL and not (backward and grad_lse):
        return causal_supported(q_shape, k_shape, v_shape, dtype, scale, backward=backward)
    window = _kernel_window(m.window, q_shape[2])
    rows = m.kind == ROWS
    return supported(q_shape, k_shape, v_shape, dtype, backward, window, eager, m.causal, rows)


def full_on_varlen(m, q_shape, k_shape, v_shape, dtype, scale, backward=False, grad_lse=False):
    """The ``ROWS`` match that runs a full-mask call on the varlen kernels, else None (meta only).

    A row of at least ``FULL_VARLEN_MIN_SEQ`` tokens runs on them, and so does a shorter row that
    the sdpa does not take.
    """
    rows = dataclasses.replace(m, kind=ROWS)
    if not supported_for(rows, q_shape, k_shape, v_shape, dtype, scale, backward, grad_lse):
        return None
    sdpa = supported_for(m, q_shape, k_shape, v_shape, dtype, scale, backward, grad_lse)
    return rows if q_shape[2] >= FULL_VARLEN_MIN_SEQ or not sdpa else None


def small_window(m, q_shape, k_shape, v_shape, dtype, block_sizes, any_heads=True):
    """Whether the window of ``m`` runs on the small-window kernels (meta only).

    ``any_heads``: the key heads may fold into the batch or repeat (not with sinks).
    """
    from torch_neuronx.python_ops.nki_kernels import _window_attn
    from torch_neuronx.utils import get_logical_neuron_cores

    b, hq, t, d = q_shape
    if m.kind not in (ROWS, DOC_IDS, DOC_START, DOC_END) or not m.causal or not m.window:
        return False
    if m.window >= t or dtype != torch.bfloat16:
        return False
    if t % _window_attn.TILE:
        return False
    if block_sizes[0] != block_sizes[1] or t % block_sizes[0]:
        return False
    if k_shape[0] != b or k_shape[2] != t or v_shape[2] != t or v_shape[3] != d:
        return False
    lnc = int(get_logical_neuron_cores())
    return _window_attn.supported(hq, k_shape[1], d, t, m.window, lnc, any_heads=any_heads)


def _start_end_ids(kind, buffers, b, t):
    """(B, T) ids that are equal inside a document and grow along a row, and a valid flag.

    A doc_end mask uses the end of each token's document, a doc_start mask its document index.
    """
    _, valid = documents(kind, buffers, b, t)
    if kind == DOC_END:
        return buffers[0].reshape(b, t).to(torch.int32), valid
    # The mask reads offsets[doc_id[q]]: each document's offset must be its first token.
    doc_id, offsets = buffers[0].reshape(-1).to(torch.int32), buffers[1].reshape(-1).to(torch.int32)
    n = offsets.shape[0]
    pos = torch.arange(t, dtype=torch.int32, device=doc_id.device)
    first = torch.cat([torch.ones_like(doc_id[:1], dtype=torch.bool), doc_id[1:] != doc_id[:-1]])
    at = offsets[doc_id.to(torch.int64).clamp(0, n - 1)]
    valid = valid & (doc_id < n).all() & torch.where(first, at == pos, True).all()
    return doc_id.reshape(b, t), valid


def _small_route(kind, buffers, counts, block_sizes, b, t, window):
    """The small-window kernels' fp32 ``(B * T,)`` sequence id of each token and a valid flag.

    Tokens with equal ids may attend, as in the mask. The flag checks that the ids do not decrease
    along a row (then a key block is live when the first id of the query block equals the last id
    of the key block) and that the BlockMask keeps the same partial and full blocks.
    """
    qb = block_sizes[0]
    dev = counts[0].device
    ok = None
    if kind == ROWS:
        ids = torch.zeros(b, t, dtype=torch.int32, device=dev)
    elif kind == DOC_IDS:
        ids = buffers[0].reshape(b, t).to(torch.int32)
    else:
        ids, ok = _start_end_ids(kind, buffers, b, t)
    lo = ids.amin()
    span = ids.amax() - lo + 1
    valid = (ids[:, 1:] >= ids[:, :-1]).all() & (span * b < (1 << 24))
    if ok is not None:
        valid = valid & ok
    row = torch.arange(b, dtype=torch.int32, device=dev).view(b, 1)
    flat = (ids - lo + row * span).reshape(-1).float()
    first, last = ids[:, ::qb], ids[:, qb - 1 :: qb]
    n_q = first.shape[1]
    live = torch.ones_like(first)
    full = torch.zeros_like(first)
    for dl in range(1, -(-(window - 1) // qb) + 1):
        if dl > n_q - 1:
            break
        # Key block i - dl: its last key is (dl - 1) * qb + 1 before the block's first query.
        if (dl - 1) * qb + 1 < window:
            hit = (first[:, dl:] == last[:, :-dl]).to(live.dtype)
            live = live + F.pad(hit, (dl, 0))
        # Full when even the farthest pair, (dl + 1) * qb - 1 apart, is inside the window.
        if (dl + 1) * qb - 1 < window:
            hit = (first[:, :-dl] == last[:, dl:]).to(full.dtype)
            full = full + F.pad(hit, (dl, 0))
    have = [c[:, :, :n_q].to(torch.int32) for c in counts]
    if len(have) == 1:
        ok = (have[0] == live.unsqueeze(1)).all()
    else:
        ok = (have[0] == (live - full).unsqueeze(1)).all() & (have[1] == full.unsqueeze(1)).all()
    return flat, valid & ok


def supported(
    q_shape, k_shape, v_shape, dtype, backward=False, window=0, eager=False, causal=True, rows=False
):
    """Whether the forward (or the backward) kernel takes this flex_attention shape (meta only)."""
    b, hq, t, d = q_shape
    if k_shape[0] != b or k_shape[2] != t or v_shape[3] != d or hq % k_shape[1]:
        return False
    total = b * t
    meta = torch.empty(total, hq, d, dtype=dtype, device="meta")
    meta_k = torch.empty(total, k_shape[1], d, dtype=dtype, device="meta")
    cu = torch.empty(capacity(total, rows), dtype=torch.int32, device="meta")
    if backward:
        return bool(plan.supported_backward(meta, meta_k, cu, cu, causal))
    return bool(plan.supported(meta, meta_k, meta_k, cu, cu, causal, window=window, eager=eager))


def _kernel_window(window, t):
    return 0 if window >= t else window


def _packed(x):
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape(b * t, h, d).contiguous()


def _poison(x, valid):
    return x + torch.where(valid, 0.0, float("nan")).to(x.dtype)


def _sdpa_forward(q, k, v, scale, causal=True):
    """Causal (or full) attention: output and natural-log logsumexp ``(B, Hq, T)``."""
    out, lse = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        q, k, v, None, 0.0, causal, False, scale=scale
    )[:2]
    return out, lse


def _sdpa_backward(q, k, v, out, lse, grad_out, scale, causal=True):
    """Causal (or full) attention gradients from the output and the natural-log logsumexp."""
    t = q.shape[2]
    seed = torch.zeros((), dtype=torch.int32, device=q.device)
    grads = torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward(
        grad_out,
        q,
        k,
        v,
        None,
        [True, True, True, False],
        out,
        lse,
        None,
        None,
        t,
        t,
        0.0,
        causal,
        seed,
        seed,
        scale=scale,
    )
    return grads[:3]


def metadata(*inputs, kind, n_counts, block_sizes, b, t, window=0, causal=True):
    """cu_seqlens and the valid flag of a mask, from its block counts and mask buffers.

    They depend only on the BlockMask, so the calls of a graph that share a mask share them.
    """
    counts, buffers = inputs[:n_counts], inputs[n_counts:]
    return _route(kind, buffers, counts, block_sizes, b, t, window, causal=causal)


def forward_tables(cu, *, b, t, h, window=0, causal=True):
    """The forward step tables for ``cu``, for ``forward`` with ``precomputed``."""
    return plan.traced_forward_tables(cu, b * t, h, causal, _kernel_window(window, t))


def backward_tables(cu, *, b, t, h, h_kv, d, window=0, causal=True):
    """The backward step tables for ``cu``, for ``backward`` with ``precomputed``."""
    return plan.traced_backward_tables(cu, b * t, h, h_kv, d, causal, _kernel_window(window, t))


def _sdpa_forward_sinks(q, k, v, sinks, scale):
    """Causal attention with a sink logit per head: output and natural-log lse ``(B, Hq, T)``."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import wrapped_flash_fwd
    from torch_neuronx.utils import get_logical_neuron_cores

    b, h, t, e = q.shape
    hkv, dv = k.shape[1], v.shape[-1]
    sink = sinks.float().view(1, h).expand(b, h).reshape(b * h, 1).contiguous()
    out, neg_max, sum_recip = wrapped_flash_fwd[(int(get_logical_neuron_cores()),)](
        q.reshape(b * h, t, e),
        k.reshape(b * hkv, t, e),
        v.reshape(b * hkv, t, dv),
        tp_q=True,
        tp_k=True,
        scale=scale,
        causal_mask=True,
        cache_softmax=True,
        sink=sink,
    )
    lse = -(neg_max + torch.log(sum_recip))
    lse = lse.to(torch.float32).reshape(b, h, *lse.shape[-2:]).transpose(-2, -1).reshape(b, h, t)
    return out.reshape(b, h, t, dv), lse


def _sdpa_backward_sinks(q, k, v, out, lse, grad_out, sinks, scale):
    """Gradients of ``_sdpa_forward_sinks``: dq, dk, dv and the ``(Hq,)`` fp32 sink gradient."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import wrapped_flash_bwd
    from torch_neuronx.utils import get_logical_neuron_cores

    b, h, t, _ = q.shape
    lnc = int(get_logical_neuron_cores())
    grid = (lnc,) if b * k.shape[1] % lnc == 0 else ()
    lse_4d = lse.float().reshape(b, h, t // 128, 128).transpose(-2, -1).contiguous()
    dq, dk, dv, dsinks = wrapped_flash_bwd[grid](
        q.transpose(-2, -1),
        k.transpose(-2, -1),
        v.transpose(-2, -1),
        out.transpose(-2, -1),
        grad_out.transpose(-2, -1),
        lse_4d,
        sinks_ref=sinks.float().view(1, h).expand(b, h).contiguous(),
        use_causal_mask=True,
        mixed_precision=True,
        softmax_scale=scale,
    )
    return dq.transpose(-2, -1), dk.transpose(-2, -1), dv.transpose(-2, -1), dsinks.sum(0)


def sinks_supported(m, q_shape, k_shape, v_shape, dtype, scale, block_sizes):
    """Whether ``forward_sinks`` and ``backward_sinks`` run this call on kernels (meta only).

    Returns ``"small"`` (small-window kernels), ``"causal"`` (nkilib flash kernels) or None.
    """
    # The small-window kernels mask scores with a large negative value: they need scale > 0.
    if scale > 0 and small_window(m, q_shape, k_shape, v_shape, dtype, block_sizes, False):
        return "small"
    if m.kind != CAUSAL or q_shape[3] != v_shape[3] or q_shape[2] % 128:
        return None
    shapes = (q_shape, k_shape, v_shape, dtype, scale)
    if not (causal_supported(*shapes) and causal_supported(*shapes, backward=True)):
        return None
    return "causal"


def forward_sinks(
    q, k, v, sinks, *inputs, kind, scale, n_counts, block_sizes, window=0, small=False
):
    """Attention with one sink logit per query head: ``(B, Hq, T, d)`` output, natural-log lse.

    It is ``out * sigmoid(lse - sinks)`` of the attention without sinks, in one kernel. The lse
    ``(B, T, Hq)`` fp32 includes the sink term, as ``backward_sinks`` needs it. The small-window
    kernels read q and write the output in the ``(B, T, Hq, d)`` layout of the model.
    """
    b, _, t, _ = q.shape
    counts, buffers = inputs[:n_counts], inputs[n_counts:]
    if small:
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        ids, valid = _small_route(kind, buffers, counts, block_sizes, b, t, window)
        poison = torch.where(valid, 0.0, float("nan"))
        out, lse = _window_attn.forward(
            q.transpose(1, 2), k, v, ids, scale, window, poison=poison, sinks=sinks, bthd=True
        )
        return out.transpose(1, 2), lse
    _, valid = _route(kind, buffers, counts, block_sizes, b, t, window)
    # The causal kernels cover every row, so NaN keys make every output NaN.
    out, lse = _sdpa_forward_sinks(q, _poison(k, valid), v, sinks, scale)
    return out, lse.transpose(1, 2)


def backward_sinks(
    q,
    k,
    v,
    out,
    lse,
    grad_out,
    sinks,
    *inputs,
    kind,
    scale,
    n_counts,
    block_sizes,
    window=0,
    small=False,
):
    """Gradients of ``forward_sinks`` from its output and lse: dq, dk, dv and the sink gradient."""
    b, h, t, _ = q.shape
    counts, buffers = inputs[:n_counts], inputs[n_counts:]
    if small:
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        ids, valid = _small_route(kind, buffers, counts, block_sizes, b, t, window)
        poison = torch.where(valid, 0.0, float("nan"))
        go, qt, ot = (x.transpose(1, 2) for x in (grad_out, q, out))
        dd = (go.float() * ot.float()).sum(-1)
        dq, dk, dv = _window_attn.backward(
            go, qt, k, v, ot, lse, ids, scale, window, poison=poison, dd=dd, bthd=True
        )
        # The sink's softmax weight is exp(sink - lse).
        dsinks = -(torch.exp(sinks.float().view(1, 1, h) - lse) * dd).sum((0, 1)) + poison
        return dq.transpose(1, 2), dk, dv, dsinks.to(sinks.dtype)
    _, valid = _route(kind, buffers, counts, block_sizes, b, t, window)
    k = _poison(k, valid)
    grads = _sdpa_backward_sinks(q, k, v, out, lse.transpose(1, 2), grad_out, sinks, scale)
    dq, dk, dv, dsinks = grads
    return dq, dk, dv, _poison(dsinks, valid).to(sinks.dtype)


def forward(
    q,
    k,
    v,
    *inputs,
    kind,
    scale,
    n_counts,
    block_sizes,
    window=0,
    precomputed=False,
    small=False,
    packed=False,
    causal=True,
):
    """flex_attention forward: (B, Hq, T, d) output and (B, Hq, T) log2 logsumexp.

    ``inputs`` are the BlockMask's ``n_counts`` block-count tensors, then the mask buffers. With
    ``precomputed``, they are ``metadata``'s cu_seqlens and valid flag, then ``forward_tables``
    (none for the causal mask).
    """
    b, h, t, d = q.shape
    if small:
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        counts, buffers = inputs[:n_counts], inputs[n_counts:]
        ids, valid = _small_route(kind, buffers, counts, block_sizes, b, t, window)
        poison = torch.where(valid, 0.0, float("nan"))
        out, lse = _window_attn.forward(q, k, v, ids, scale, window, poison=poison)
        return out, lse * _LOG2_E
    tables = None
    if precomputed:
        cu, valid, *tables = inputs
        tables = tables or None
    else:
        kw = {"n_counts": n_counts, "block_sizes": block_sizes, "window": window}
        cu, valid = metadata(*inputs, kind=kind, b=b, t=t, causal=causal, **kw)
    if kind in (CAUSAL, FULL):
        out, lse = _sdpa_forward(q, _poison(k, valid), v, scale, causal=kind == CAUSAL)
        return out, lse * _LOG2_E
    if packed:
        out, lse = _packed_forward(q, k, v, *_packed_bounds(cu, b, t), scale)
        return _poison(out, valid), _poison(lse * _LOG2_E, valid)
    out, lse = plan.forward(
        _packed(q),
        _packed(k),
        _packed(v),
        cu,
        causal,
        scale,
        traced=True,
        window=_kernel_window(window, t),
        tables=tables,
        # A sliding window of one sequence per row keeps the release 2.34 forward, which is faster.
        prescale=False if kind == ROWS and window else None,
    )
    out = _poison(out.reshape(b, t, h, d).transpose(1, 2), valid)
    lse = _poison(lse.reshape(h, b, t).permute(1, 0, 2) * _LOG2_E, valid)
    return out, lse


def backward(
    q,
    k,
    v,
    out,
    lse,
    grad_out,
    *inputs,
    kind,
    scale,
    n_counts,
    block_sizes,
    window=0,
    with_grad_lse=False,
    precomputed=False,
    small=False,
    packed=False,
    causal=True,
):
    """flex_attention backward from the forward's output and log2 logsumexp: dq, dk, dv.

    With ``with_grad_lse``, the first of ``inputs`` is the gradient of the log2 logsumexp. With
    ``precomputed``, the rest are ``metadata``'s outputs, then ``backward_tables``.
    """
    b, h, t, d = q.shape
    grad_lse = grad_lse_bht = None
    if with_grad_lse:
        grad_lse_bht = inputs[0].float() * _LOG2_E
        grad_lse = grad_lse_bht.permute(1, 0, 2).reshape(h, b * t)
        inputs = inputs[1:]
    if small:
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        counts, buffers = inputs[:n_counts], inputs[n_counts:]
        ids, valid = _small_route(kind, buffers, counts, block_sizes, b, t, window)
        return _window_attn.backward(
            grad_out,
            q,
            k,
            v,
            out,
            lse / _LOG2_E,
            ids,
            scale,
            window,
            grad_lse=grad_lse_bht,
            poison=torch.where(valid, 0.0, float("nan")),
        )
    tables = None
    if precomputed:
        cu, valid, *tables = inputs
        tables = tables or None
    else:
        kw = {"n_counts": n_counts, "block_sizes": block_sizes, "window": window}
        cu, valid = metadata(*inputs, kind=kind, b=b, t=t, causal=causal, **kw)
    if kind in (CAUSAL, FULL):
        k = _poison(k, valid)
        return _sdpa_backward(q, k, v, out, lse / _LOG2_E, grad_out, scale, causal=kind == CAUSAL)
    if packed:
        bounds = _packed_bounds(cu, b, t)
        grads = _packed_backward(q, k, v, out, lse / _LOG2_E, grad_out, *bounds, scale)
        return tuple(_poison(g, valid) for g in grads)
    lse_nat = (lse / _LOG2_E).permute(1, 0, 2).reshape(h, b * t)
    dq, dk, dv = plan.backward(
        _packed(grad_out),
        _packed(q),
        _packed(k),
        _packed(v),
        _packed(out),
        lse_nat,
        cu,
        cu,
        causal,
        scale,
        traced=True,
        window=_kernel_window(window, t),
        grad_lse=grad_lse,
        tables=tables,
    )

    def unpack(g, like):
        return _poison(g.reshape(b, t, like.shape[1], d).transpose(1, 2), valid)

    return unpack(dq, q), unpack(dk, k), unpack(dv, v)


# Eager flex_attention calls (``torch_neuronx.python_ops.flex_attention_eager``).

_KINDS = (DOC_IDS, DOC_START, DOC_END, CAUSAL, ROWS, FULL)
# Per mask_mod: the Match (or None) of each buffer layout and shape.
_MATCHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_DOCUMENTS: collections.OrderedDict = collections.OrderedDict()
_DOCUMENTS_SIZE = 4


def is_identity_score(score_mod):
    """Whether ``score_mod`` is the default score_mod or a graph that returns its score."""
    from torch.nn.attention.flex_attention import _identity

    if score_mod is _identity:
        return True
    graph = getattr(score_mod, "graph", None)
    if not isinstance(graph, torch.fx.Graph):
        return False
    nodes = list(graph.nodes)
    phs = [n for n in nodes if n.op == "placeholder"]
    out = nodes[-1] if nodes else None
    return bool(phs) and len(nodes) == len(phs) + 1 and out.op == "output" and out.args[0] is phs[0]


def _trace_match(mask_mod, buffers, shapes, batch, seqlen, device):
    """Trace ``mask_mod`` to an aten graph, as flex_attention's compiled path does, and match it."""
    from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex
    from torch.fx.experimental.proxy_tensor import make_fx

    from torch_neuronx.neuron_dynamo_backend.decompositions import (
        get_compile_decomposition_table,
    )

    index = [torch.empty((), dtype=torch.int, device=device) for _ in range(4)]
    try:
        with TransformGetItemToIndex():
            gm = make_fx(
                mask_mod, decomposition_table=get_compile_decomposition_table(), tracing_mode="fake"
            )(*index, *buffers)
    except Exception as e:
        logger.info(f"Eager flex_attention keeps the default path for this mask_mod: {e}")
        return None
    m = match(gm, shapes, batch, seqlen)
    if m is not None:
        n_docs = capacity(batch * seqlen) - 1
        logger.info(
            f"Running eager flex_attention with a {m.kind} mask on Neuron kernels. A call with "
            f"more than {n_docs} documents runs the default path. {_ENV_CAPACITY} sets the limit."
        )
    return m


def _mask_match(mask_mod, buffers, batch, seqlen, device):
    shapes = [tuple(x.shape) if isinstance(x, torch.Tensor) else () for x in buffers]
    key = (
        tuple((s, getattr(x, "dtype", None)) for s, x in zip(shapes, buffers, strict=True)),
        batch,
        seqlen,
    )
    try:
        per_mask = _MATCHES.setdefault(mask_mod, {})
    except TypeError:
        per_mask = {}
    if key not in per_mask:
        per_mask[key] = _trace_match(mask_mod, buffers, shapes, batch, seqlen, device)
    return per_mask[key]


def _eager_plan_release(query, key, value, score_mod, block_mask, scale, mask_bufs, backward):
    """``_eager_plan`` as in release 2.34, for ``TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0``."""
    if not is_identity_score(score_mod) or not isinstance(scale, float):
        return None
    tensors = (query, key, value)
    if any(t.device.type != "neuron" or t.dtype != torch.bfloat16 for t in tensors):
        return None
    b, _, t, _ = query.shape
    # The eager outputs take the layout of the query, so the value head dim must match it.
    if key.shape[0] != b or key.shape[2] != t or value.shape[-1] != query.shape[-1]:
        return None
    sizes = (block_mask[-3], block_mask[-2])
    counts = tuple(c for c in (block_mask[2], block_mask[4]) if isinstance(c, torch.Tensor))
    if not counts or not all(isinstance(x, int) and (t % x == 0 or x >= t) for x in sizes):
        return None
    m = _mask_match(block_mask[-1], mask_bufs, b, t, query.device)
    # The window kernels run only in a traced graph. A full mask runs on the varlen kernels.
    if m is None or m.window:
        return None
    if m.kind == FULL:
        m = dataclasses.replace(m, kind=ROWS)
    shapes = (tuple(query.shape), tuple(key.shape), tuple(value.shape))
    if not supported_for(m, *shapes, query.dtype, scale, backward=backward, eager=True):
        return None
    used = (*counts, *(mask_bufs[i] for i in m.buffers))
    if not all(isinstance(x, torch.Tensor) and x.device == query.device for x in used):
        return None
    return m, counts, sizes, False


def _eager_plan(query, key, value, score_mod, block_mask, scale, mask_bufs, backward):
    """Return (Match, BlockMask counts, block sizes, packed) for a call the kernels run, else None.

    ``packed`` is True for the packed flash kernels.
    """
    if not plan.fast_paths():
        return _eager_plan_release(
            query, key, value, score_mod, block_mask, scale, mask_bufs, backward
        )
    if not is_identity_score(score_mod) or not isinstance(scale, float):
        return None
    tensors = (query, key, value)
    if any(t.device.type != "neuron" or t.dtype != torch.bfloat16 for t in tensors):
        return None
    b, _, t, _ = query.shape
    if key.shape[0] != b or key.shape[2] != t:
        return None
    sizes = (block_mask[-3], block_mask[-2])
    counts = tuple(c for c in (block_mask[2], block_mask[4]) if isinstance(c, torch.Tensor))
    if not counts or not all(isinstance(x, int) and (t % x == 0 or x >= t) for x in sizes):
        return None
    m = _mask_match(block_mask[-1], mask_bufs, b, t, query.device)
    # The window kernels run only in a traced graph.
    if m is None or m.window:
        return None
    shapes = (tuple(query.shape), tuple(key.shape), tuple(value.shape))
    m = _eager_match(m, shapes, query.dtype, scale, backward)
    env = (capacity(b * t), *_route_env())
    packed = _eager_route(m, shapes, query.dtype, scale, backward, *env)
    if packed is None:
        return None
    used = (*counts, *(mask_bufs[i] for i in m.buffers))
    if not all(isinstance(x, torch.Tensor) and x.device == query.device for x in used):
        return None
    return m, counts, sizes, packed


def _route_env():
    """The logical core count and the NKI SDPA setting, which the kernel checks read."""
    from torch_neuronx.utils import get_logical_neuron_cores

    return int(get_logical_neuron_cores()), os.environ.get("TORCH_NEURONX_ENABLE_NKI_SDPA")


def _eager_match(m, shapes, dtype, scale, backward):
    """``m``, or for a full mask the match that the compiled route runs this direction on."""
    if m.kind != FULL:
        return m
    return full_on_varlen(m, *shapes, dtype, scale, backward) or m


@functools.lru_cache(maxsize=256)
def _eager_route(m, shapes, dtype, scale, backward, n_cu, lnc, nki_sdpa):
    """True for the packed flash kernels, False for the varlen kernels or the sdpa, else None.

    ``n_cu``, ``lnc`` and ``nki_sdpa`` are the values that the kernel checks read
    (``capacity``, ``_route_env``), so a new value checks again.
    """
    if packed_documents(m, *shapes, dtype, scale, backward=backward):
        return True
    # The varlen outputs take the layout of the query, so the value head dim must match it.
    if shapes[2][-1] != shapes[0][-1]:
        return None
    return False if supported_for(m, *shapes, dtype, scale, backward=backward, eager=True) else None


def _meta(node):
    val = node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None
    # A SymInt dim cannot go into the route's cache keys, so a dynamic graph keeps the compile.
    if not isinstance(val, torch.Tensor) or not all(type(d) is int for d in val.shape):
        return None
    return torch.empty(val.shape, dtype=val.dtype, device="meta"), val.device


def eager_graph(gm):
    """A runner for a Dynamo graph of one flex_attention call that the eager kernels take, or None.

    ``torch.compile(flex_attention)`` in an eager model makes such a graph per call site. Run as a
    compiled graph, every call builds the documents and step tables of its mask again. The runner
    calls ``eager_forward`` and ``eager_backward``, so the calls that share a mask share one build,
    and the kernels read q, k and v in place. The checks here read only the graph (meta only).
    ``TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0`` compiles every graph.
    """
    if not plan.fast_paths():
        return None
    nodes = list(gm.graph.nodes)
    hops = [n for n in nodes if n.target is torch.ops.higher_order.flex_attention]
    if len(hops) != 1 or hops[0].op != "call_function":
        return None
    node = hops[0]
    # The runner reads only placeholders and attributes, so any other node keeps the compile.
    for n in nodes:
        if n is node or n.op in ("placeholder", "get_attr", "output"):
            continue
        if not (n.op == "call_function" and n.target is operator.getitem and n.args[0] is node):
            return None
    out = nodes[-1]
    # Only the attention output may leave the graph: an lse gradient runs the default backward.
    for x in out.all_input_nodes:
        if x is node or x.target is not operator.getitem or x.args[1] != 0:
            return None
    a = node.args
    if len(a) < 9:
        return None
    q, k, v, score, block_mask, scale, kernel_options, score_bufs, mask_bufs = a[:9]
    if score_bufs or not isinstance(kernel_options, dict) or not isinstance(scale, float):
        return None
    if kernel_options.get("OUTPUT_MAX") or kernel_options.get("BACKEND") == "FLASH":
        return None
    score_gm = getattr(gm, score.target, None) if getattr(score, "op", None) == "get_attr" else None
    mask_node = block_mask[-1]
    is_attr = getattr(mask_node, "op", None) == "get_attr"
    mask_gm = getattr(gm, mask_node.target, None) if is_attr else None
    if mask_gm is None or not is_identity_score(score_gm):
        return None
    metas = [_meta(x) for x in (q, k, v)]
    bufs = [_meta(x) for x in mask_bufs]
    if None in metas or None in bufs:
        return None
    (qm, dev), (km, _), (vm, _) = metas
    if dev.type != "neuron" or any(m.dtype != torch.bfloat16 for m in (qm, km, vm)):
        return None
    b, _, t, _ = qm.shape
    if km.shape[0] != b or km.shape[2] != t:
        return None
    sizes = (block_mask[-3], block_mask[-2])
    counts = [c for c in (block_mask[2], block_mask[4]) if isinstance(c, torch.fx.Node)]
    if not counts or not all(isinstance(x, int) and (t % x == 0 or x >= t) for x in sizes):
        return None
    buffers = [m for m, _ in bufs]
    m = _trace_match(mask_gm, buffers, [tuple(x.shape) for x in buffers], b, t, "meta")
    if m is None or m.window or (m.kind == FULL and t < FULL_EAGER_MIN_SEQ):
        return None
    if any(bufs[i][1] != dev for i in m.buffers):
        return None
    q_shapes = (tuple(qm.shape), tuple(km.shape), tuple(vm.shape))
    env = (capacity(b * t), *_route_env())
    for bwd in (False, True):
        m_dir = _eager_match(m, q_shapes, qm.dtype, scale, bwd)
        if _eager_route(m_dir, q_shapes, qm.dtype, scale, bwd, *env) is None:
            return None
    return _EagerGraph(gm, node, score_gm, scale, kernel_options)


def _no_dispatch_modes():
    """Hide the runner's ops from active dispatch modes, such as selective activation checkpointing.

    The mask's documents and step tables are built on the first call only, so a recomputed forward
    dispatches fewer ops than the first forward. A mode that matches ops by order, as selective
    activation checkpointing does with the outputs it saves, would hand the recomputed ops the
    wrong tensors.
    """
    return _disable_current_modes()


class _EagerGraph:
    """Run a flex_attention graph from ``eager_graph`` on the eager kernels."""

    def __init__(self, gm, node, score_gm, scale, kernel_options):
        self.gm = gm
        self.score_gm = score_gm
        self.scale = scale
        self.kernel_options = kernel_options
        self.placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        self.args = node.args
        self.output = list(gm.graph.nodes)[-1].args[0]

    def _value(self, x, env):
        if isinstance(x, torch.fx.Node):
            return env[x] if x.op == "placeholder" else getattr(self.gm, x.target)
        return tuple(self._value(y, env) for y in x) if isinstance(x, tuple) else x

    def __call__(self, *args):
        # A recursive closure here would hold the inputs in a reference cycle until a GC pass.
        env = dict(zip(self.placeholders, args, strict=True))
        q, k, v, _, block_mask, _, _, _, mask_bufs = (self._value(x, env) for x in self.args[:9])
        call = (self.score_gm, block_mask, self.scale, self.kernel_options, mask_bufs)
        with _no_dispatch_modes():
            _, cu, _ = _eager_documents(
                q, k, v, self.score_gm, block_mask, self.scale, mask_bufs, False
            )
        if cu is None:
            return self.gm.forward(*args)
        out = _EagerFlexAttention.apply(q, k, v, call)
        return torch.fx.node.map_aggregate(
            self.output, lambda x: out if isinstance(x, torch.fx.Node) else x
        )


def _mask_versions(block_mask, mask_bufs):
    """The in-place version counters of the mask tensors that the backward reads again."""
    return tuple(x._version for x in (*block_mask, *mask_bufs) if isinstance(x, torch.Tensor))


class _EagerFlexAttention(torch.autograd.Function):
    """flex_attention through ``eager_forward`` and ``eager_backward``, without traced graphs."""

    @staticmethod
    def forward(ctx, q, k, v, call):
        score_gm, block_mask, scale, kernel_options, mask_bufs = call
        args = (q, k, v, score_gm, block_mask, scale, kernel_options, (), mask_bufs)
        from torch._higher_order_ops.flex_attention import flex_attention

        mode = _get_current_dispatch_mode()
        if mode is not None and type(mode) in flex_attention.python_key_table:
            # The mode sees one flex_attention op, as for an eager call: selective activation
            # checkpointing saves its outputs and the recomputed forward reads them back.
            with torch._C._AutoDispatchBelowAutograd():
                out, lse, _ = flex_attention(*args)
        else:
            with _no_dispatch_modes():
                out, lse, _ = eager_forward(*args)
        ctx.call = call
        ctx.mask_versions = _mask_versions(block_mask, mask_bufs)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        score_gm, block_mask, scale, kernel_options, mask_bufs = ctx.call
        if _mask_versions(block_mask, mask_bufs) != ctx.mask_versions:
            raise RuntimeError(
                "A flex_attention mask tensor changed in place between the forward and the "
                "backward. Change a copy of the mask tensors instead."
            )
        q, k, v, out, lse = ctx.saved_tensors
        grads = eager_backward(
            q,
            k,
            v,
            out,
            lse,
            grad_out,
            None,
            score_gm,
            None,
            block_mask,
            scale,
            kernel_options,
            (),
            mask_bufs,
        )
        if grads is None:
            raise RuntimeError(
                "The eager flex_attention backward declined a call that its forward ran. "
                "Report this bug."
            )
        return (*grads[:3], None)


def _try(fn, *args):
    """``fn(*args)``, or None when it raises, so the call keeps the default path."""
    try:
        return fn(*args)
    except Exception as e:
        logger.warning(f"Eager flex_attention keeps the default path: {e}")
        return None


def _prep(kind, n_counts, q_block, kv_block, batch, seqlen, n_cu, causal, *tensors):
    return _route(
        _KINDS[kind],
        tensors[n_counts:],
        tensors[:n_counts],
        (q_block, kv_block),
        batch,
        seqlen,
        0,
        n_cu,
        causal,
    )


@functools.cache
def _prep_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(
        _prep, "flex_document_route::documents", static_argnums=(0, 1, 2, 3, 4, 5, 6, 7)
    )


def _documents(m, counts, mask_bufs, sizes, batch, seqlen):
    """cu_seqlens for the mask, or None when the mask does not fit the kernels.

    One host read of the valid flag per new mask decides. The result is kept while the mask's
    tensors keep their memory and version, so the layers of a step and their backward share one
    build, one read and one set of step tables. The entry holds the tensors, so no other tensor
    can take their memory.
    """
    tensors = (*counts, *(mask_bufs[i] for i in m.buffers))
    n_cu = capacity(batch * seqlen, rows=m.kind == ROWS)
    keys = tuple(plan._cu_key(x) for x in tensors)
    key = None if None in keys else (m, len(counts), sizes, batch, seqlen, n_cu, keys)
    if key is not None and key in _DOCUMENTS:
        _DOCUMENTS.move_to_end(key)
        return _DOCUMENTS[key][1]
    args = (_KINDS.index(m.kind), len(counts), *sizes, batch, seqlen, n_cu, m.causal, *tensors)
    cu, valid = plan._run(_prep_kernel(), *args)
    if not bool(valid):
        logger.info(
            f"Eager flex_attention runs the default path: the {m.kind} mask has more than "
            f"{n_cu - 1} documents, or its tensors or BlockMask do not match the mask."
        )
        cu = None
    if key is not None:
        _DOCUMENTS[key] = (tensors, cu)
        if len(_DOCUMENTS) > _DOCUMENTS_SIZE:
            _DOCUMENTS.popitem(last=False)
    return cu


def _log2_lse(lse, batch, seqlen):
    return lse.reshape(lse.shape[0], batch, seqlen).permute(1, 0, 2) * _LOG2_E


def _natural_lse(lse, batch, seqlen):
    return (lse / _LOG2_E).permute(1, 0, 2).reshape(lse.shape[1], batch * seqlen)


@functools.cache
def _natural_lse_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    name = "flex_document_route::natural_lse"
    return TorchMlirKernel(_natural_lse, name, static_argnums=(1, 2))


@functools.cache
def _lse_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    return TorchMlirKernel(_log2_lse, "flex_document_route::log2_lse", static_argnums=(1, 2))


def _like(x, ref):
    from torch_neuronx.python_ops.tensor_layout_utils import match_layout

    return match_layout(x, ref)


def _unpacked(x, like):
    b, _, t, _ = like.shape
    return _like(x.reshape(b, t, x.shape[1], x.shape[2]).transpose(1, 2), like)


def _eager_documents(query, key, value, score_mod, block_mask, scale, mask_bufs, backward):
    planned = _try(
        _eager_plan, query, key, value, score_mod, block_mask, scale, mask_bufs, backward
    )
    if planned is None:
        return None, None, None
    m, counts, sizes, packed = planned
    b, _, t, _ = query.shape
    cu = _try(_documents, m, counts, mask_bufs, sizes, b, t)
    return m, cu, packed


@functools.cache
def _bounds_kernel():
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    name = "flex_document_route::packed_bounds"
    return TorchMlirKernel(_packed_bounds, name, static_argnums=(1, 2))


def _eager_bounds(cu, b, t):
    """The packed kernels' key bounds of ``cu``, built once while ``cu`` keeps its memory."""
    return plan._tables(
        ("packed", b, t), cu, b * t, lambda padded: plan._run(_bounds_kernel(), padded, b, t)
    )


def _packed_eager_forward(q, k, v, bound_min, bound_max, scale, token_major):
    out, lse = _packed_forward(q, k, v, bound_min, bound_max, scale)
    # A token-major output is the layout the model reads next, so it needs no copy there.
    return (out.transpose(1, 2).contiguous() if token_major else out), lse * _LOG2_E


def _packed_eager_backward(q, k, v, out, lse, grad_out, bound_min, bound_max, scale, token_major):
    grads = _packed_backward(q, k, v, out, lse / _LOG2_E, grad_out, bound_min, bound_max, scale)
    # A token-major gradient has the layout of its input, so the caller needs no copy.
    pairs = zip(grads, token_major, strict=True)
    return tuple(g.transpose(1, 2).contiguous() if t else g for g, t in pairs)


@functools.cache
def _packed_kernel(backward):
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    if backward:
        fn, name, static = _packed_eager_backward, "packed_backward", (8, 9)
    else:
        fn, name, static = _packed_eager_forward, "packed_forward", (5, 6)
    return TorchMlirKernel(fn, f"flex_document_route::{name}", static_argnums=static)


def eager_forward(
    query, key, value, score_mod, block_mask, scale, kernel_options, score_bufs=(), mask_bufs=()
):
    """flex_attention forward of an eager call: (out, log2 lse, max_scores), or None to decline."""
    if score_bufs or kernel_options.get("OUTPUT_MAX") or kernel_options.get("BACKEND") == "FLASH":
        return None
    m, cu, packed = _eager_documents(
        query, key, value, score_mod, block_mask, scale, mask_bufs, False
    )
    if cu is None:
        return None
    b, h, t, _ = query.shape
    max_scores = query.new_empty((b, h, t), dtype=torch.float32)
    if packed:
        bounds = _eager_bounds(cu, b, t)
        token_major = query.transpose(1, 2).is_contiguous()
        args = (query, key, value, *bounds, scale, token_major)
        out, lse = plan._run(_packed_kernel(False), *args)
        return (out.transpose(1, 2) if token_major else out), lse, max_scores
    if m.kind in (CAUSAL, FULL):
        out, lse = _sdpa_forward(query, key, value, scale, causal=m.kind == CAUSAL)
        return _like(out, query), (lse * _LOG2_E).contiguous(), max_scores
    out, lse = plan.forward(_packed(query), _packed(key), _packed(value), cu, m.causal, scale)
    return _unpacked(out, query), plan._run(_lse_kernel(), lse, b, t), max_scores


def eager_backward(
    query,
    key,
    value,
    out,
    lse,
    grad_out,
    grad_lse,
    fw_graph,
    joint_graph,
    block_mask,
    scale,
    kernel_options,
    score_bufs=(),
    mask_bufs=(),
):
    """flex_attention backward of an eager call: (dq, dk, dv, ()), or None to decline."""
    if score_bufs or grad_lse is not None or grad_out is None:
        return None
    m, cu, packed = _eager_documents(
        query, key, value, fw_graph, block_mask, scale, mask_bufs, True
    )
    if cu is None:
        return None
    inputs = (query, key, value)
    b, h, t, _ = query.shape
    if packed:
        bounds = _eager_bounds(cu, b, t)
        token_major = tuple(x.transpose(1, 2).is_contiguous() for x in inputs)
        args = (query, key, value, out, lse, grad_out, *bounds, scale, token_major)
        grads = plan._run(_packed_kernel(True), *args)
        grads = (g.transpose(1, 2) if tm else g for g, tm in zip(grads, token_major, strict=True))
        return (*(_like(g, x) for g, x in zip(grads, inputs, strict=True)), ())
    if m.kind in (CAUSAL, FULL):
        causal = m.kind == CAUSAL
        grads = _sdpa_backward(
            query, key, value, out, lse / _LOG2_E, grad_out, scale, causal=causal
        )
        return (*(_like(g, x) for g, x in zip(grads, inputs, strict=True)), ())
    if plan.fast_paths():
        lse_nat = plan._run(_natural_lse_kernel(), lse, b, t)
    else:
        lse_nat = (lse / _LOG2_E).permute(1, 0, 2).reshape(h, b * t)
    grads = plan.backward(
        _packed(grad_out),
        _packed(query),
        _packed(key),
        _packed(value),
        _packed(out),
        lse_nat,
        cu,
        cu,
        m.causal,
        scale,
    )
    return (*(_unpacked(g, x) for g, x in zip(grads, inputs, strict=True)), ())

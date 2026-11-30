"""Mask matching of the flex_attention document route, on mask_mod graphs traced on CPU."""

import weakref

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.attention.flex_attention import and_masks, noop_mask

from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

_T = 256


def _trace(mask_mod, *buffers):
    idx = [torch.zeros(1, dtype=torch.int64) for _ in range(4)]

    def fn(b, h, q, kv, *bufs):
        return mask_mod(b, h, q, kv, *bufs)

    return make_fx(fn)(*idx, *buffers)


def _causal(b, h, q, kv, *_):
    return q >= kv


def _doc_ids_2d(b, h, q, kv, ids):
    return (q >= kv) & (ids[b, q] == ids[b, kv])


def _doc_ids_1d(b, h, q, kv, ids):
    return (ids[kv] == ids[q]) & (kv <= q)


def _tt_start(b, h, q, kv, doc_id, offsets):
    return and_masks(lambda *a: a[2] >= a[3], lambda b_, h_, q_, kv_: kv_ >= offsets[doc_id[q_]])(
        b, h, q, kv
    )


def _tt_end(b, h, q, kv, doc_end):
    return and_masks(lambda *a: a[2] >= a[3], lambda b_, h_, q_, kv_: q_ <= doc_end[b_, kv_])(
        b, h, q, kv
    )


def _sliding(b, h, q, kv, *_):
    return (q >= kv) & (q - kv < 64)


def _tt_sliding(b, h, q, kv, *_):
    return and_masks(
        lambda *a: a[2] >= a[3], lambda b_, h_, q_, kv_: (kv_ <= q_) & (q_ - kv_ < 64)
    )(b, h, q, kv)


def _sliding_le(b, h, q, kv, *_):
    return (q >= kv) & (q - kv <= 63)


def _sliding_kv_gt(b, h, q, kv, *_):
    return (q >= kv) & (kv > q - 64)


def _sliding_kv_ge(b, h, q, kv, *_):
    return (q >= kv) & (kv >= q - 63)


def _tt_start_sliding(b, h, q, kv, doc_id, offsets):
    return _tt_start(b, h, q, kv, doc_id, offsets) & _tt_sliding(b, h, q, kv)


def _doc_ids_sliding(b, h, q, kv, ids):
    return _doc_ids_2d(b, h, q, kv, ids) & (q - kv < 64)


def _two_windows(b, h, q, kv, *_):
    return (q >= kv) & (q - kv < 64) & (q - kv < 32)


def _window_not_causal(b, h, q, kv, *_):
    return q - kv < 64


def _min_distance(b, h, q, kv, *_):
    return (q >= kv) & (q - kv >= 64)


def _doc_not_causal(b, h, q, kv, ids):
    return ids[b, q] == ids[b, kv]


def _doc_head_dependent(b, h, q, kv, ids):
    return (q >= kv) & (ids[h, q] == ids[h, kv])


def _agym_doc(b, h, q, kv, doc, off):
    return (doc[q] == doc[kv]) & (q - off[doc[q]] >= kv - off[doc[kv]])


def _agym_logical_only(b, h, q, kv, doc, off):
    return q - off[doc[q]] >= kv - off[doc[kv]]


def _agym_shifted_off(b, h, q, kv, doc, off):
    return (doc[q] == doc[kv]) & (q - (off + q)[doc[q]] >= kv - (off + kv)[doc[kv]])


def _agym_two_offsets(b, h, q, kv, doc, off, off2):
    return (doc[q] == doc[kv]) & (q - off[doc[q]] >= kv - off2[doc[kv]])


def _none(b, h, q, kv, *_):
    return ~b.new_ones((), dtype=torch.bool)


def _agym_other_ids(b, h, q, kv, doc, off, other):
    return (other[q] == other[kv]) & (q - off[doc[q]] >= kv - off[doc[kv]])


def _agym_doc_window(b, h, q, kv, doc, off):
    return _agym_doc(b, h, q, kv, doc, off) & (q - kv < 64)


def _agym_swapped_index(b, h, q, kv, doc, off):
    return (doc[q] == doc[kv]) & (q - off[doc[kv]] >= kv - off[doc[q]])


def _agym_strict(b, h, q, kv, doc, off):
    return (doc[q] == doc[kv]) & (q - off[doc[q]] > kv - off[doc[kv]])


def _q_nonnegative(b, h, q, kv, *_):
    return q >= 0


def _kv_above_minus_one(b, h, q, kv, *_):
    return kv > -1


def _causal_and_nonnegative(b, h, q, kv, *_):
    return (q >= kv) & (kv >= 0)


def _doc_ids_1d_not_causal(b, h, q, kv, ids):
    return ids[kv] == ids[q]


def _doc_not_causal_nonnegative(b, h, q, kv, ids):
    return (ids[b, q] == ids[b, kv]) & (q >= 0)


def _q_positive(b, h, q, kv, *_):
    return q >= 1


def _kv_positive(b, h, q, kv, *_):
    return kv > 0


def _tt_start_not_causal(b, h, q, kv, doc_id, offsets):
    return kv >= offsets[doc_id[q]]


def _tt_end_not_causal(b, h, q, kv, doc_end):
    return q <= doc_end[b, kv]


def _two_docs_not_causal(b, h, q, kv, ids, other):
    return (ids[b, q] == ids[b, kv]) & (other[b, q] == other[b, kv])


def _doc_not_causal_head_indexed(b, h, q, kv, ids):
    return ids[h, q] == ids[h, kv]


def _doc_q_vs_kv_buffers(b, h, q, kv, ids, other):
    return ids[b, q] == other[b, kv]


_IDS2 = torch.zeros(1, _T, dtype=torch.int32)
_IDS1 = torch.zeros(_T, dtype=torch.int32)
_OFF = torch.zeros(384, dtype=torch.int32)


@pytest.mark.parametrize(
    "mask_mod, buffers, batch, kind",
    [
        pytest.param(_doc_ids_2d, (_IDS2,), 1, route.DOC_IDS, id="doc-ids-2d"),
        pytest.param(_doc_ids_1d, (_IDS1,), 1, route.DOC_IDS, id="doc-ids-1d-commuted"),
        pytest.param(_tt_start, (_IDS1, _OFF), 1, route.DOC_START, id="torchtitan-batch1"),
        pytest.param(
            _tt_end,
            (torch.zeros(2, _T, dtype=torch.int32),),
            2,
            route.DOC_END,
            id="torchtitan-batchN",
        ),
        pytest.param(_causal, (), 1, route.CAUSAL, id="causal-only"),
        pytest.param(_causal, (), 2, route.CAUSAL, id="causal-only-batch2"),
        pytest.param(_agym_doc, (_IDS1, _OFF), 1, route.DOC_IDS, id="attention-gym-documents"),
    ],
)
def test_matches_document_masks(mask_mod, buffers, batch, kind):
    m = route.match(_trace(mask_mod, *buffers), [tuple(b.shape) for b in buffers], batch, _T)
    assert m is not None and m.kind == kind and m.window == 0 and m.causal
    if kind == route.DOC_IDS:
        assert m.buffers == (0,)


@pytest.mark.parametrize(
    "mask_mod, buffers, batch, kind",
    [
        pytest.param(_sliding, (), 1, route.ROWS, id="sliding-window"),
        pytest.param(_sliding, (), 2, route.ROWS, id="sliding-window-batch2"),
        pytest.param(_tt_sliding, (), 1, route.ROWS, id="torchtitan-sliding-window"),
        pytest.param(_sliding_le, (), 1, route.ROWS, id="q-kv-le"),
        pytest.param(_sliding_kv_gt, (), 1, route.ROWS, id="kv-gt"),
        pytest.param(_sliding_kv_ge, (), 1, route.ROWS, id="kv-ge"),
        pytest.param(_tt_start_sliding, (_IDS1, _OFF), 1, route.DOC_START, id="torchtitan-doc"),
        pytest.param(_doc_ids_sliding, (_IDS2,), 1, route.DOC_IDS, id="doc-ids"),
        pytest.param(_agym_doc_window, (_IDS1, _OFF), 1, route.DOC_IDS, id="attention-gym"),
    ],
)
def test_matches_window_masks(mask_mod, buffers, batch, kind):
    m = route.match(_trace(mask_mod, *buffers), [tuple(b.shape) for b in buffers], batch, _T)
    assert m is not None and m.kind == kind and m.window == 64


@pytest.mark.parametrize(
    "mask_mod, buffers, batch, kind",
    [
        pytest.param(noop_mask, (), 1, route.FULL, id="noop"),
        pytest.param(noop_mask, (), 2, route.FULL, id="noop-batch2"),
        pytest.param(_q_nonnegative, (), 1, route.FULL, id="q-ge-0"),
        pytest.param(_kv_above_minus_one, (), 2, route.FULL, id="kv-gt-minus-1"),
        pytest.param(_doc_not_causal, (_IDS2,), 1, route.DOC_IDS, id="doc-ids-2d"),
        pytest.param(_doc_ids_1d_not_causal, (_IDS1,), 1, route.DOC_IDS, id="doc-ids-1d"),
        pytest.param(
            _doc_not_causal_nonnegative, (_IDS2,), 1, route.DOC_IDS, id="doc-ids-and-q-ge-0"
        ),
    ],
)
def test_matches_non_causal_masks(mask_mod, buffers, batch, kind):
    m = route.match(_trace(mask_mod, *buffers), [tuple(b.shape) for b in buffers], batch, _T)
    assert m is not None and m.kind == kind and m.window == 0 and not m.causal


def test_always_true_term_keeps_the_causal_match():
    m = route.match(_trace(_causal_and_nonnegative), [], 1, _T)
    assert m == route.Match(route.CAUSAL, (), True)


@pytest.mark.parametrize(
    "mask_mod, buffers, batch",
    [
        pytest.param(_two_windows, (), 1, id="two-windows"),
        pytest.param(_window_not_causal, (), 1, id="window-not-causal"),
        pytest.param(_min_distance, (), 1, id="min-distance"),
        pytest.param(_q_positive, (), 1, id="q-ge-1"),
        pytest.param(_kv_positive, (), 1, id="kv-gt-0"),
        pytest.param(_tt_start_not_causal, (_IDS1, _OFF), 1, id="torchtitan-batch1-not-causal"),
        pytest.param(
            _tt_end_not_causal,
            (torch.zeros(2, _T, dtype=torch.int32),),
            2,
            id="torchtitan-batchN-not-causal",
        ),
        pytest.param(
            _two_docs_not_causal, (_IDS2, _IDS2.clone()), 1, id="two-documents-not-causal"
        ),
        pytest.param(
            _doc_not_causal_head_indexed,
            (torch.zeros(8, _T, dtype=torch.int32),),
            1,
            id="head-indexed-not-causal",
        ),
        pytest.param(_doc_q_vs_kv_buffers, (_IDS2, _IDS2.clone()), 1, id="two-buffers-not-causal"),
        pytest.param(_doc_ids_1d_not_causal, (_IDS1,), 2, id="1d-ids-not-causal-batch-2"),
        pytest.param(_agym_swapped_index, (_IDS1, _OFF), 1, id="logical-causal-swapped"),
        pytest.param(_agym_strict, (_IDS1, _OFF), 1, id="logical-causal-strict"),
        pytest.param(_agym_doc, (_IDS1, _OFF), 2, id="attention-gym-batch-2"),
        pytest.param(
            _doc_head_dependent, (torch.zeros(8, _T, dtype=torch.int32),), 1, id="head-indexed"
        ),
        pytest.param(
            _doc_ids_2d, (torch.zeros(1, _T + 1, dtype=torch.int32),), 1, id="buffer-shape-mismatch"
        ),
        pytest.param(_doc_ids_1d, (_IDS1,), 2, id="1d-ids-with-batch-2"),
        pytest.param(_agym_logical_only, (_IDS1, _OFF), 1, id="logical-causal-without-documents"),
        pytest.param(
            _agym_other_ids, (_IDS1, _OFF, _IDS1.clone()), 1, id="logical-causal-other-ids"
        ),
        pytest.param(_agym_shifted_off, (_IDS1, _OFF), 1, id="logical-causal-computed-offsets"),
        pytest.param(
            _agym_two_offsets, (_IDS1, _OFF, _OFF.clone()), 1, id="logical-causal-two-offsets"
        ),
        pytest.param(_none, (), 1, id="no-key"),
    ],
)
def test_other_masks_do_not_match(mask_mod, buffers, batch):
    gm = _trace(mask_mod, *buffers)
    assert route.match(gm, [tuple(b.shape) for b in buffers], batch, _T) is None


def _prefix(b, h, q, kv, *_):
    return (q >= kv) | (kv < 8)


def test_eager_mask_match_traces_once_per_mask(monkeypatch):
    calls = []
    original = route._trace_match

    def count(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(route, "_trace_match", count)
    monkeypatch.setattr(route, "_MATCHES", weakref.WeakKeyDictionary())
    ids = torch.zeros(2, _T, dtype=torch.int32)
    for _ in range(2):
        m = route._mask_match(_doc_ids_2d, (ids,), 2, _T, ids.device)
        assert m is not None and m.kind == route.DOC_IDS
    assert route._mask_match(_doc_ids_2d, (ids[:1],), 1, _T, ids.device) is not None
    assert route._mask_match(_prefix, (), 1, _T, ids.device) is None
    assert len(calls) == 3


def test_eager_mask_match_skips_int_buffers():
    ids = torch.zeros(1, _T, dtype=torch.int64)

    def mask(b, h, q, kv, n, ids):
        return (q >= kv) & (ids[b, q] == ids[b, kv])

    m = route._mask_match(mask, (_T, ids), 1, _T, ids.device)
    assert m is not None and m.buffers == (1,)


def test_eager_identity_score_check():
    from torch.nn.attention.flex_attention import _identity

    assert route.is_identity_score(_identity)
    assert route.is_identity_score(torch.fx.symbolic_trace(lambda s, b, h, q, kv: s))
    assert not route.is_identity_score(torch.fx.symbolic_trace(lambda s, b, h, q, kv: s * 2))
    assert not route.is_identity_score(lambda s, b, h, q, kv: s)
    assert not route.is_identity_score(None)

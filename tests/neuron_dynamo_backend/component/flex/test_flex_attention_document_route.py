"""flex_attention with a document, sliding-window or full mask on the varlen attention kernels.

The masks below are the forms that packed-document training uses. ``_tt_*`` copy TorchTitan's
``torchtitan/models/common/attention.py`` functions, so the test sees the same mask_mod graphs as
a TorchTitan run.
"""

import contextlib
import logging
from unittest.mock import patch

import pytest
import torch
from torch._C import DispatchKey
from torch._dynamo.utils import counters
from torch._higher_order_ops.flex_attention import flex_attention as flex_attention_op
from torch._higher_order_ops.flex_attention import (
    flex_attention_backward as flex_attention_backward_op,
)
from torch.nn.attention.flex_attention import (
    AuxRequest,
    and_masks,
    create_block_mask,
    flex_attention,
    noop_mask,
)
from torch.utils.checkpoint import checkpoint

import torch_neuronx
from torch_neuronx.neuron_dynamo_backend.fx.passes import (
    flex_attention_document_route as route_pass,
)
from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

pytestmark = [
    pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available"),
    pytest.mark.usefixtures("disable_flex_attention_device_check"),
]

_SKIP_RELEASE_PATHS = pytest.mark.skipif(
    not route.plan.fast_paths(), reason="checks the flex/varlen fast paths"
)

_HQ, _HKV, _D = 8, 2, 128


def _tt_causal(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def _tt_document(positions):
    doc_ids = torch.cumsum((positions == 0).int(), dim=1) - 1

    def document_mask(b, h, q_idx, kv_idx):
        return doc_ids[b, q_idx] == doc_ids[b, kv_idx]

    return document_mask


def _tt_packed_document(positions):
    batch_size, seq_len = positions.shape
    if batch_size == 1:
        starts = positions[0] == 0
        document_id = torch.cumsum(starts.int(), dim=0).to(torch.int32) - 1
        token_idx = torch.arange(seq_len, device=positions.device, dtype=torch.int32)
        offsets = torch.full(
            ((seq_len + 1 + 127) // 128 * 128,), seq_len, device=positions.device, dtype=torch.int32
        )
        offsets.scatter_(
            0,
            torch.where(starts, document_id, torch.full_like(document_id, seq_len)).to(torch.int64),
            torch.where(starts, token_idx, torch.full_like(token_idx, seq_len)),
        )

        def packed_document_mask(b, h, q_idx, kv_idx):
            return kv_idx >= offsets[document_id[q_idx]]

        return packed_document_mask

    starts = positions == 0
    document_id = torch.cumsum(starts.int(), dim=1).to(torch.int32) - 1
    token_idx = torch.arange(seq_len, device=positions.device, dtype=torch.int32).expand_as(
        positions
    )
    next_start = torch.full(
        (batch_size, seq_len), seq_len, device=positions.device, dtype=torch.int32
    )
    next_doc = starts & (document_id > 0)
    next_start.scatter_(
        1,
        torch.where(next_doc, document_id - 1, torch.full_like(document_id, seq_len - 1)).to(
            torch.int64
        ),
        torch.where(next_doc, token_idx, torch.full_like(token_idx, seq_len)),
    )
    doc_end = next_start.gather(1, document_id.to(torch.int64)) - 1

    def packed_document_mask(b, h, q_idx, kv_idx):
        return q_idx <= doc_end[b, kv_idx]

    return packed_document_mask


def _doc_ids_mask(doc_ids):
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    return mask_mod


def _tt_mask(kind, positions):
    if kind == "tt_packed":
        return and_masks(_tt_causal, _tt_packed_document(positions))
    return and_masks(_tt_causal, _tt_document(positions))


def _positions(lens_per_batch):
    return torch.stack([torch.cat([torch.arange(n) for n in lens]) for lens in lens_per_batch])


@contextlib.contextmanager
def routed():
    """Record, per flex_attention node, whether the pass ran it on the varlen kernels."""
    results = []
    original = route_pass.FlexAttentionDocumentRoute._rewrite

    def record(self, gm, node, backward):
        done = original(self, gm, node, backward)
        results.append(("bwd" if backward else "fwd", done))
        return done

    with patch.object(route_pass.FlexAttentionDocumentRoute, "_rewrite", record):
        yield results


def _reference(q, k, v, mask, grad_out):
    """Dense float32 attention with the dense (B, 1, T, T) mask: out, natural-log lse, grads."""
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    rep = q.shape[1] // k.shape[1]
    scores = (qf @ kf.repeat_interleave(rep, 1).transpose(-1, -2)) * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(scores, -1)
    out = torch.softmax(scores, -1) @ vf.repeat_interleave(rep, 1)
    grads = torch.autograd.grad(out, (qf, kf, vf), grad_out.float())
    return out.detach(), lse.detach(), grads


def _dense(mask_mod, batch, seq_len):
    b = torch.arange(batch).view(batch, 1, 1, 1)
    q = torch.arange(seq_len).view(1, 1, seq_len, 1)
    kv = torch.arange(seq_len).view(1, 1, 1, seq_len)
    return mask_mod(b, torch.zeros_like(b), q, kv)


def _inputs(batch, seq_len, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, _HQ, seq_len, _D, generator=gen).bfloat16()
    k = torch.randn(batch, _HKV, seq_len, _D, generator=gen).bfloat16()
    v = torch.randn(batch, _HKV, seq_len, _D, generator=gen).bfloat16()
    return q, k, v, (torch.randn(batch, _HQ, seq_len, _D, generator=gen) * 0.1).bfloat16()


def _block_mask(mask_mod, batch, seq_len):
    return create_block_mask(
        mask_mod, batch, None, seq_len, seq_len, device="neuron", BLOCK_SIZE=128
    )


@torch.compile(backend="neuron", fullgraph=True)
def _attn(q, k, v, block_mask):
    return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)


@torch.compile(backend="neuron", fullgraph=True)
def _attn_lse(q, k, v, block_mask):
    return flex_attention(
        q, k, v, block_mask=block_mask, enable_gqa=True, return_aux=AuxRequest(lse=True)
    )


def _run(mask_cpu, mask_dev, batch, seq_len, check_lse=True, seed=0):
    q, k, v, grad_out = _inputs(batch, seq_len, seed)
    dev = [t.to("neuron").requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out))]
    bm = _block_mask(mask_dev, batch, seq_len)
    with routed() as results:
        out = _attn(*dev[:3], bm)
        grads = torch.autograd.grad(out, dev[:3], dev[3])
        lse = _attn_lse(*dev[:3], bm)[1].lse if check_lse else None
    ref_out, ref_lse, ref_grads = _reference(q, k, v, _dense(mask_cpu, batch, seq_len), grad_out)
    return results, out, lse, grads, ref_out, ref_lse, ref_grads


def _assert_close(out, lse, grads, ref_out, ref_lse, ref_grads):
    torch.testing.assert_close(out.cpu().float(), ref_out, rtol=2e-2, atol=1e-2)
    if lse is not None:
        torch.testing.assert_close(lse.cpu().float(), ref_lse, rtol=1e-3, atol=1e-3)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=2e-2, atol=2e-2)


_LENS_1 = [[300, 1, 200, 523]]
_LENS_2 = [[300, 1, 200, 523], [1024]]


@pytest.mark.parametrize("kind", ["tt_packed", "tt_document"])
@pytest.mark.parametrize("lens", [_LENS_1, _LENS_2], ids=["batch1", "batch2"])
def test_torchtitan_masks_route_and_match_cpu(kind, lens):
    pos = _positions(lens)
    results, *vals = _run(_tt_mask(kind, pos), _tt_mask(kind, pos.to("neuron")), len(lens), 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


def test_doc_ids_mask_routes_and_batch_rows_differ():
    doc = torch.tensor(
        [[0] * 100 + [1] * 600 + [2] * 324, [0] * 1000 + [1] * 24], dtype=torch.int32
    )
    results, *vals = _run(_doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron")), 2, 1024)
    assert all(done for _, done in results) and len(results) >= 2, results
    _assert_close(*vals)


def test_new_packing_does_not_recompile():
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(1, 1024))
    q.requires_grad_()
    seen = []
    for lens in ([[300, 1, 200, 523]], [[64] * 7 + [576]], [[1024]]):
        pos = _positions(lens).to("neuron")
        bm = _block_mask(_tt_mask("tt_packed", pos), 1, 1024)
        torch.autograd.grad(_attn(q, k, v, bm), q, grad_out)
        seen.append(counters["stats"]["unique_graphs"])
    assert seen[1] == seen[0] and seen[2] == seen[0], seen


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("docs", [31, 32], ids=["at-capacity", "above-capacity"])
def test_document_count_capacity(docs):
    # capacity(1024) is 32 cu_seqlens entries: 31 documents fit, 32 give NaN.
    assert route.capacity(1024) == 32
    lens = [[1024 - 16 * (docs - 1)] + [16] * (docs - 1)]
    pos = _positions(lens)
    results, out, lse, grads, ref_out, ref_lse, ref_grads = _run(
        _tt_mask("tt_packed", pos),
        _tt_mask("tt_packed", pos.to("neuron")),
        1,
        1024,
        check_lse=False,
    )
    assert ("fwd", True) in results and ("bwd", True) in results, results
    if docs < 32:
        _assert_close(out, None, grads, ref_out, None, ref_grads)
    else:
        assert out.cpu().isnan().all() and all(g.cpu().isnan().all() for g in grads)


@_SKIP_RELEASE_PATHS
def test_document_capacity_warning_names_the_setting(caplog, monkeypatch):
    monkeypatch.setattr(route_pass, "_CAPACITY_WARNED", set())
    pos = _positions(_LENS_1)
    with caplog.at_level(logging.WARNING, logger=route_pass.logger.name):
        _run(_tt_mask("tt_packed", pos), _tt_mask("tt_packed", pos.to("neuron")), 1, 1024)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1, warned
    assert "more than 31 documents in its 1024 tokens gives NaN" in warned[0], warned
    assert "TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY" in warned[0], warned


@_SKIP_RELEASE_PATHS
def test_documents_shorter_than_32_tokens_give_nan_and_the_warning(caplog, monkeypatch):
    # 64 documents of 16 tokens: more documents than capacity(1024) = 32 allows.
    monkeypatch.setattr(route_pass, "_CAPACITY_WARNED", set())
    pos = _positions([[16] * 64])
    with caplog.at_level(logging.WARNING, logger=route_pass.logger.name):
        results, out, _, grads, *_ = _run(
            _tt_mask("tt_packed", pos),
            _tt_mask("tt_packed", pos.to("neuron")),
            1,
            1024,
            check_lse=False,
        )
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert out.cpu().isnan().all() and all(g.cpu().isnan().all() for g in grads)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("more than 31 documents in its 1024 tokens gives NaN" in w for w in warned), warned


@pytest.mark.parametrize(
    "ids",
    [[0] * 300 + [1] * 300 + [0] * 424, [0] * 300 + [2] * 724, [1] * 1024],
    ids=["come-back", "gap", "not-from-0"],
)
def test_doc_ids_that_do_not_count_up_give_nan(ids):
    doc = torch.tensor([ids], dtype=torch.int32)
    results, out, *_ = _run(
        _doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron")), 1, 1024, check_lse=False
    )
    assert ("fwd", True) in results, results
    assert out.cpu().isnan().all()


def test_block_mask_of_another_mask_gives_nan():
    pos = _positions(_LENS_1)
    bm = _block_mask(_sliding, 1, 1024)
    bm.mask_mod = _tt_mask("tt_packed", pos.to("neuron"))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with routed() as results, torch.no_grad():
        out = _attn(q, k, v, bm)
    assert ("fwd", True) in results, results
    assert out.cpu().isnan().all()


def _sliding(b, h, q_idx, kv_idx):
    return (q_idx >= kv_idx) & (q_idx - kv_idx < 256)


def _tt_sliding_window(window_size):
    def sliding_window_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (q_idx - kv_idx < window_size)

    return sliding_window_mod


def _prefix_lm(b, h, q_idx, kv_idx):
    return (q_idx >= kv_idx) | (kv_idx < 128)


def test_other_masks_keep_the_default_path():
    results, *vals = _run(_prefix_lm, _prefix_lm, 1, 1024)
    assert results and not any(done for _, done in results), results
    _assert_close(*vals)


@pytest.mark.parametrize("window", [128, 300, 1024, 2048])
@pytest.mark.parametrize("batch", [1, 2])
def test_sliding_window_routes(window, batch):
    mask = and_masks(_tt_causal, _tt_sliding_window(window))
    results, *vals = _run(mask, mask, batch, 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


@pytest.mark.parametrize("window", [128, 300])
@pytest.mark.parametrize("lens", [_LENS_1, _LENS_2], ids=["batch1", "batch2"])
def test_document_sliding_window_routes(window, lens):
    pos = _positions(lens)

    def mask(p):
        return and_masks(_tt_causal, _tt_packed_document(p), _tt_sliding_window(window))

    results, *vals = _run(mask(pos), mask(pos.to("neuron")), len(lens), 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


def test_doc_ids_sliding_window_routes():
    doc = torch.tensor([[0] * 100 + [1] * 600 + [2] * 324], dtype=torch.int32)

    def mask(ids):
        return lambda b, h, q_idx, kv_idx: _doc_ids_mask(ids)(b, h, q_idx, kv_idx) & (
            q_idx - kv_idx < 200
        )

    results, *vals = _run(mask(doc), mask(doc.to("neuron")), 1, 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


def test_block_mask_without_the_window_gives_nan():
    pos = _positions(_LENS_1)
    bm = _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024)
    bm.mask_mod = and_masks(
        _tt_causal, _tt_packed_document(pos.to("neuron")), _tt_sliding_window(128)
    )
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with routed() as results, torch.no_grad():
        out = _attn(q, k, v, bm)
    assert ("fwd", True) in results, results
    assert out.cpu().isnan().all()


def test_score_mod_keeps_the_default_path():
    pos = _positions(_LENS_1)
    mask_dev = _tt_mask("tt_packed", pos.to("neuron"))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(
            q, k, v, score_mod=lambda s, b, h, qi, ki: s * 0.5, block_mask=bm, enable_gqa=True
        )

    with routed() as results, torch.no_grad():
        attn(q, k, v, _block_mask(mask_dev, 1, 1024))
    assert results and not any(done for _, done in results), results


def test_unsupported_shape_keeps_the_default_path():
    pos = _positions(_LENS_1)
    q, k, v, _ = (t.float().to("neuron") for t in _inputs(1, 1024))
    with routed() as results, torch.no_grad():
        _attn(q, k, v, _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024))
    assert results and not any(done for _, done in results), results


@pytest.mark.parametrize("window", [0, 300], ids=["doc", "doc-window"])
def test_lse_gradient_routes(window):
    pos = _positions(_LENS_1)

    def mask(p):
        parts = [_tt_causal, _tt_packed_document(p)]
        return and_masks(*parts, _tt_sliding_window(window)) if window else and_masks(*parts)

    q, k, v, _ = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as results:
        out, aux = _attn_lse(*dev, _block_mask(mask(pos.to("neuron")), 1, 1024))
        # A sink-like use of lse, as GPT-OSS: the loss depends on lse.
        grads = torch.autograd.grad(out.float().sum() + aux.lse.sin().sum(), dev)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    dense = _dense(mask(pos), 1, 1024)
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~dense, float("-inf"))
    lse = torch.logsumexp(scores, -1)
    loss = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)).sum() + lse.sin().sum()
    for g, r in zip(grads, torch.autograd.grad(loss, (qf, kf, vf)), strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=3e-2, atol=3e-2)


def test_one_dimensional_doc_ids_route():
    doc = torch.tensor([0] * 100 + [1] * 600 + [2] * 324, dtype=torch.int32)

    def mask(ids):
        return lambda b, h, q_idx, kv_idx: (ids[kv_idx] == ids[q_idx]) & (kv_idx <= q_idx)

    results, *vals = _run(mask(doc), mask(doc.to("neuron")), 1, 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


def test_block_mask_without_full_blocks_routes():
    pos = _positions(_LENS_1)
    mask_dev = _tt_mask("tt_packed", pos.to("neuron"))
    bm = create_block_mask(
        mask_dev, 1, None, 1024, 1024, device="neuron", BLOCK_SIZE=128, separate_full_blocks=False
    )
    q, k, v, _ = _inputs(1, 1024)
    with routed() as results, torch.no_grad():
        out = _attn(*(t.to("neuron") for t in (q, k, v)), bm)
    assert ("fwd", True) in results, results
    ref = _reference(q, k, v, _dense(_tt_mask("tt_packed", pos), 1, 1024), torch.zeros_like(q))[0]
    torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=1e-2)


def test_max_scores_keep_the_default_forward():
    pos = _positions(_LENS_1)
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(
            q, k, v, block_mask=bm, enable_gqa=True, return_aux=AuxRequest(max_scores=True)
        )

    with routed() as results, torch.no_grad():
        attn(q, k, v, _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024))
    assert ("fwd", False) in results, results


def _corrupt_start(positions):
    """TorchTitan's batch-1 mask, with the start of the fourth document one token late."""
    starts = positions[0] == 0
    document_id = torch.cumsum(starts.int(), dim=0).to(torch.int32) - 1
    offsets = torch.full((1152,), 1024, dtype=torch.int32, device=positions.device)
    offsets[:4] = torch.tensor([0, 300, 301, 502], dtype=torch.int32)

    def mask(b, h, q_idx, kv_idx):
        return kv_idx >= offsets[document_id[q_idx]]

    return and_masks(_tt_causal, mask)


def _corrupt_end(positions):
    """TorchTitan's batch-N mask, with the end of the first document one token late."""
    end = torch.full((2, 1024), 1023, dtype=torch.int32, device=positions.device)
    end[0, :300] = 300

    def mask(b, h, q_idx, kv_idx):
        return q_idx <= end[b, kv_idx]

    return and_masks(_tt_causal, mask)


@pytest.mark.parametrize(
    "corrupt, batch", [(_corrupt_start, 1), (_corrupt_end, 2)], ids=["start", "end"]
)
def test_inconsistent_document_tensors_give_nan(corrupt, batch):
    pos = _positions(_LENS_1 * batch)
    q, k, v, _ = (t.to("neuron") for t in _inputs(batch, 1024))
    with routed() as results, torch.no_grad():
        out = _attn(q, k, v, _block_mask(corrupt(pos.to("neuron")), batch, 1024))
    assert ("fwd", True) in results, results
    assert out.cpu().isnan().all()


def test_out_of_range_offsets_give_nan():
    """Offsets past the sequence give NaN without a device fault; the next call is finite."""
    pos = _positions(_LENS_1)
    starts = pos[0] == 0
    document_id = (torch.cumsum(starts.int(), dim=0).to(torch.int32) - 1).to("neuron")
    offsets = torch.full((1152,), 1024, dtype=torch.int32)
    offsets[:4] = torch.tensor([0, 300, 5000, 301], dtype=torch.int32)
    offsets = offsets.to("neuron")

    def bad(b, h, q_idx, kv_idx):
        return kv_idx >= offsets[document_id[q_idx]]

    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out))]
    with routed() as results:
        out = _attn(*dev[:3], _block_mask(and_masks(_tt_causal, bad), 1, 1024))
        grads = torch.autograd.grad(out, dev[:3], dev[3])
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert out.detach().cpu().isnan().all()
    assert all(g.cpu().isnan().all() for g in grads)
    results, *vals = _run(
        _tt_mask("tt_packed", pos), _tt_mask("tt_packed", pos.to("neuron")), 1, 1024
    )
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


def test_unsupported_backward_keeps_the_default_backward(monkeypatch):
    # The limit is read when the graph compiles.
    monkeypatch.setattr(route.plan, "_MAX_BWD_HEADS_PER_CORE", 0)
    torch._dynamo.reset()
    try:
        # A window mask: the packed flash path takes document masks the varlen kernels decline.
        mask = and_masks(_tt_causal, _tt_sliding_window(1000))
        results, *vals = _run(mask, mask, 1, 1024)
        assert ("fwd", True) in results and ("bwd", False) in results, results
        _assert_close(*vals)
    finally:
        torch._dynamo.reset()


def _flex(q, k, v, block_mask):
    return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)


def test_window_table_size_limit_keeps_the_default_forward(monkeypatch):
    """The forward gate counts the window's table cells, from the cu_seqlens of one sequence
    per batch row: below the count, the call keeps the default path."""
    plan = route.plan
    lnc = int(torch_neuronx.utils.get_logical_neuron_cores())
    total, window = 2048, 1024
    batch = plan.seq_bucket(route.capacity(total, rows=True) - 1)
    n_lanes = plan.lanes(_HQ, lnc)
    sizes = plan.forward_table_sizes(total, batch, True, n_lanes, window=window)
    cells = sizes[1] * sizes[2]
    mask = and_masks(_tt_causal, _tt_sliding_window(window))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, total))
    torch._dynamo.reset()
    try:
        for limit, want in ((cells - 1, False), (cells, True)):
            monkeypatch.setattr(plan, "_MAX_BUILD_CELLS", limit)
            torch._dynamo.reset()
            attn = torch.compile(_flex, backend="neuron", fullgraph=True, dynamic=False)
            with routed() as results, torch.no_grad():
                attn(q, k, v, _block_mask(mask, 1, total))
            assert ("fwd", want) in results, (limit, want, results)
    finally:
        torch._dynamo.reset()


def test_sliding_window_forward_keeps_the_release_schedule():
    # The window forward scales the scores in the exp, as release 2.34 does, in both flag states.
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_ops

    total = 2048
    seen = []
    fwd = varlen_attn_ops.varlen_attn_flat_fwd_nki

    def spy(*args, **kwargs):
        seen.append(kwargs.get("prescale"))
        return fwd(*args, **kwargs)

    mask = and_masks(_tt_causal, _tt_sliding_window(1024))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, total))
    torch._dynamo.reset()
    try:
        attn = torch.compile(_flex, backend="neuron", fullgraph=True, dynamic=False)
        spied = patch.object(varlen_attn_ops, "varlen_attn_flat_fwd_nki", spy)
        with spied, routed() as results, torch.no_grad():
            attn(q, k, v, _block_mask(mask, 1, total))
        assert ("fwd", True) in results, results
        assert seen and not any(seen), seen
    finally:
        torch._dynamo.reset()


def test_capacity_setting(monkeypatch):
    # The capacity is read when the graph compiles.
    monkeypatch.setenv("TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY", "4")
    torch._dynamo.reset()
    try:
        for docs, nan in ((3, False), (4, True)):
            pos = _positions([[1024 - 16 * (docs - 1)] + [16] * (docs - 1)])
            q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
            with torch.no_grad():
                out = _attn(q, k, v, _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024))
            assert out.cpu().isnan().all() == nan, docs
    finally:
        torch._dynamo.reset()


def test_backward_kernel_limit_runs_the_packed_backward():
    # 64 query heads: 32 per core run on the varlen forward, but the varlen backward takes 16.
    # The backward then runs on attention_bwd with per-token key bounds.
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(1, 64, 512, 64, generator=gen).bfloat16()
    k = torch.randn(1, 8, 512, 64, generator=gen).bfloat16()
    v = torch.randn(1, 8, 512, 64, generator=gen).bfloat16()
    grad_out = (torch.randn(1, 64, 512, 64, generator=gen) * 0.1).bfloat16()
    pos = _positions([[200, 312]])
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as results:
        out = _attn(*dev, _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 512))
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    ref_out, _, ref_grads = _reference(
        q, k, v, _dense(_tt_mask("tt_packed", pos), 1, 512), grad_out
    )
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_different_query_and_key_lengths_keep_the_default_path():
    doc = torch.zeros(1, 1024, dtype=torch.int32)
    mask_dev = _doc_ids_mask(doc.to("neuron"))
    q = torch.randn(1, _HQ, 512, _D).bfloat16().to("neuron")
    k, v = (torch.randn(1, _HKV, 1024, _D).bfloat16().to("neuron") for _ in range(2))
    bm = create_block_mask(mask_dev, 1, None, 512, 1024, device="neuron", BLOCK_SIZE=128)
    with routed() as results, torch.no_grad():
        _attn(q, k, v, bm)
    assert not any(done for _, done in results), results


def test_documents_with_rows_not_a_multiple_of_128_tokens_route(monkeypatch):
    """B * T = 576 tokens: the document count takes the plain cumsum, not the 128-row one."""
    monkeypatch.setenv("TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY", "8")
    pos = _positions([[100, 92], [192], [50, 1, 141]])
    q, k, v, grad_out = _inputs(3, 192)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = create_block_mask(
        _tt_mask("tt_packed", pos.to("neuron")), 3, None, 192, 192, device="neuron", BLOCK_SIZE=64
    )
    lengths = []
    cumsum = route._cumsum

    def record(x):
        lengths.append(x.shape[0])
        return cumsum(x)

    torch._dynamo.reset()
    try:
        with routed() as results, patch.object(route, "_cumsum", record):
            out = _attn(*dev, bm)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert lengths and all(n % 128 for n in lengths), lengths
    ref_out, _, ref_grads = _reference(
        q, k, v, _dense(_tt_mask("tt_packed", pos), 3, 192), grad_out
    )
    _assert_close(out, None, grads, ref_out, None, ref_grads)


# Eager flex_attention calls (no torch.compile).


def _pytorch_eager(monkeypatch):
    """Run eager flex_attention calls on PyTorch's implementation instead of the Neuron one."""
    for op in (flex_attention_op, flex_attention_backward_op):
        kernels = {k: v for k, v in op.py_kernels.items() if k != DispatchKey.PrivateUse1}
        monkeypatch.setattr(op, "py_kernels", kernels)
        monkeypatch.setattr(op, "non_fallthrough_keys", op.non_fallthrough_keys)
        monkeypatch.setattr(op, "_dispatch_cache", {})


@contextlib.contextmanager
def eager_routed():
    """Record, per eager forward and backward call, whether it ran on the varlen kernels."""
    results = []
    forward, backward = route.eager_forward, route.eager_backward

    def record_forward(*args, **kwargs):
        out = forward(*args, **kwargs)
        results.append(("fwd", out is not None))
        return out

    def record_backward(*args, **kwargs):
        out = backward(*args, **kwargs)
        results.append(("bwd", out is not None))
        return out

    with (
        patch.object(route, "eager_forward", record_forward),
        patch.object(route, "eager_backward", record_backward),
    ):
        yield results


def _eager_run(mask_cpu, mask_dev, batch, seq_len, seed=0, **kwargs):
    q, k, v, grad_out = _inputs(batch, seq_len, seed)
    dev = [t.to("neuron").requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out))]
    bm = _block_mask(mask_dev, batch, seq_len)
    with eager_routed() as results:
        out, aux = flex_attention(
            *dev[:3], block_mask=bm, enable_gqa=True, return_aux=AuxRequest(lse=True), **kwargs
        )
        grads = torch.autograd.grad(out, dev[:3], dev[3])
    if results[:1] == [("fwd", True)]:
        assert out.stride() == dev[0].stride() and aux.lse.is_contiguous()
        assert [g.stride() for g in grads] == [t.stride() for t in dev[:3]]
    ref_out, ref_lse, ref_grads = _reference(q, k, v, _dense(mask_cpu, batch, seq_len), grad_out)
    return results, out, aux.lse, grads, ref_out, ref_lse, ref_grads


def _doc_ids_1d_mask(ids):
    return lambda b, h, q_idx, kv_idx: (ids[kv_idx] == ids[q_idx]) & (kv_idx <= q_idx)


def _eager_masks(kind, lens):
    if kind == "doc_ids_1d":
        doc = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(lens[0])])
        return _doc_ids_1d_mask(doc), _doc_ids_1d_mask(doc.to("neuron"))
    if kind == "doc_ids":
        doc = torch.cat(
            [
                torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(row)])
                for row in lens
            ]
        ).view(len(lens), -1)
        return _doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron"))
    pos = _positions(lens)
    return _tt_mask(kind, pos), _tt_mask(kind, pos.to("neuron"))


@pytest.mark.parametrize("kind", ["tt_packed", "tt_document", "doc_ids"])
@pytest.mark.parametrize("lens", [_LENS_1, _LENS_2], ids=["batch1", "batch2"])
def test_eager_masks_route_and_match_cpu(kind, lens):
    results, *vals = _eager_run(*_eager_masks(kind, lens), len(lens), 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    _assert_close(*vals)


def _rel(x, ref):
    return ((x.cpu().double() - ref).norm() / ref.norm()).item()


@pytest.mark.parametrize("qk_scale", [3.0, 10.0, 30.0])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_document_mask_matches_fp64_at_large_qk_scale(qk_scale, compiled):
    """With q and k scaled up, a document mask's out, lse and grads stay at bf16 error vs fp64."""
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_2)
    q, k, v, grad_out = _inputs(2, 1024)
    q, k = ((t.float() * qk_scale).bfloat16() for t in (q, k))
    dev = [t.to("neuron").requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out))]
    bm = _block_mask(mask_dev, 2, 1024)
    if compiled:
        torch._dynamo.reset()
        out, aux = _attn_lse(*dev[:3], bm)
    else:
        out, aux = flex_attention(
            *dev[:3], block_mask=bm, enable_gqa=True, return_aux=AuxRequest(lse=True)
        )
    grads = torch.autograd.grad(out, dev[:3], dev[3])
    qd, kd, vd, god = (t.double().requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out)))
    rep = _HQ // _HKV
    scores = (qd @ kd.repeat_interleave(rep, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(mask_cpu, 2, 1024), float("-inf"))
    ref_lse = torch.logsumexp(scores, -1)
    ref_out = torch.softmax(scores, -1) @ vd.repeat_interleave(rep, 1)
    ref_grads = torch.autograd.grad(ref_out, (qd, kd, vd), god)
    errs = {"out": _rel(out, ref_out)}
    errs.update(
        {n: _rel(g, r) for n, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True)}
    )
    assert errs["out"] < 3e-3 and max(errs["dq"], errs["dk"], errs["dv"]) < 1.2e-2, errs
    torch.testing.assert_close(aux.lse.cpu().double(), ref_lse, rtol=1e-3, atol=1e-3)


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("qk_scale", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_mla_documents_match_fp64_at_large_qk_scale(qk_scale, compiled):
    """The packed (MLA) path keeps out, lse and grads at bf16 error vs fp64 as the scores grow."""
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_2)
    q, k, v, grad_out = _mla_inputs(2, 1024)
    q, k = ((t.float() * qk_scale).bfloat16() for t in (q, k))
    dev = [t.to("neuron").requires_grad_(i < 3) for i, t in enumerate((q, k, v, grad_out))]
    bm = _block_mask(mask_dev, 2, 1024)
    with routed() as results, eager_routed() as eager_results:
        if compiled:
            torch._dynamo.reset()
            out = _attn(*dev[:3], bm)
        else:
            out = flex_attention(*dev[:3], block_mask=bm)
        grads = torch.autograd.grad(out, dev[:3], dev[3])
    done = results if compiled else eager_results
    assert ("fwd", True) in done and ("bwd", True) in done, done
    qd, kd, vd = (t.double().requires_grad_() for t in (q, k, v))
    scores = (qd @ kd.transpose(-1, -2)) * 192**-0.5
    scores = scores.masked_fill(~_dense(mask_cpu, 2, 1024), float("-inf"))
    ref_out = torch.softmax(scores, -1) @ vd
    ref_grads = torch.autograd.grad(ref_out, (qd, kd, vd), grad_out.double())
    errs = {"out": _rel(out, ref_out)}
    for n, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        errs[n] = _rel(g, r)
    assert errs["out"] < 3e-3 and max(errs["dq"], errs["dk"], errs["dv"]) < 1.2e-2, errs


@contextlib.contextmanager
def _families():
    """Record, per direction, whether the eager route or the pass took the packed kernels."""
    seen = []
    plan_pass, documents = route_pass.FlexAttentionDocumentRoute._plan, route._eager_documents

    def record_pass(self, gm, node, backward):
        planned = plan_pass(self, gm, node, backward)
        seen.append(("bwd" if backward else "fwd", None if planned is None else planned[7]))
        return planned

    def record_eager(*args):
        m, cu, packed = documents(*args)
        seen.append(("bwd" if args[7] else "fwd", None if cu is None else packed))
        return m, cu, packed

    with (
        patch.object(route_pass.FlexAttentionDocumentRoute, "_plan", record_pass),
        patch.object(route, "_eager_documents", record_eager),
    ):
        yield seen


# heads, the varlen forward token limit relative to this call's B * T (None: unchanged), and
# whether the NKI SDPA kernels are on.
_DIRECTION_CASES = {
    # 8 query heads per core at LNC 2 with head dim 64: the varlen forward declines, its backward
    # takes the shape.
    "mha16-d64": ((16, 16, 64), None, True),
    # The packed kernels are off, so the forward keeps the default path.
    "mha16-d64-no-nki-sdpa": ((16, 16, 64), None, False),
    # 32 query heads per core at LNC 2: the varlen forward takes them, its backward takes 16.
    "q64-kv8-d64": ((64, 8, 64), None, True),
    "tokens-below-limit": ((_HQ, _HKV, _D), 128, True),
    "tokens-at-limit": ((_HQ, _HKV, _D), 0, True),
    "tokens-above-limit": ((_HQ, _HKV, _D), -1024, True),
}


def _direction_families(case, lnc):
    """(forward, backward) family. True: packed kernels, False: varlen kernels, None: default."""
    (hq, _, _), limit, nki_sdpa = _DIRECTION_CASES[case]
    if limit is not None:
        return limit <= 0, False
    if hq == 64:
        return False, True
    if lnc == 2:
        return (True if nki_sdpa else None), False
    return False, False


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("case", list(_DIRECTION_CASES))
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_each_direction_takes_its_own_kernel_family(monkeypatch, case, compiled):
    """The forward and the backward each run on the kernels that take their direction, and a call
    whose directions run on different kernel families matches fp64."""
    (hq, hkv, d), limit, nki_sdpa = _DIRECTION_CASES[case]
    b, t = 2, 1024
    lnc = int(torch_neuronx.utils.get_logical_neuron_cores())
    if limit is None and lnc != 2:
        pytest.skip("the head counts are for LNC 2")
    if limit is not None:
        monkeypatch.setattr(route.plan, "_FWD_OOB_TOTAL", b * t + limit)
    if not nki_sdpa:
        monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "0")
    fwd, bwd = _direction_families(case, lnc)
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_2)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(b, hq, t, d, generator=gen).bfloat16()
    k, v = (torch.randn(b, hkv, t, d, generator=gen).bfloat16() for _ in range(2))
    grad_out = (torch.randn(b, hq, t, d, generator=gen) * 0.1).bfloat16()
    dev = [x.to("neuron").requires_grad_() for x in (q, k, v)]
    bm = _block_mask(mask_dev, b, t)
    route._eager_route.cache_clear()
    torch._dynamo.reset()
    try:
        with _families() as seen:
            if compiled:
                out = _attn(*dev, bm)
            else:
                out = flex_attention(*dev, block_mask=bm, enable_gqa=True)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        route._eager_route.cache_clear()
        torch._dynamo.reset()
    assert {p for x, p in seen if x == "fwd"} == {fwd}, seen
    assert {p for x, p in seen if x == "bwd"} == {bwd}, seen
    rep = hq // hkv
    qd, kd, vd = (x.double().requires_grad_() for x in (q, k, v))
    scores = (qd @ kd.repeat_interleave(rep, 1).transpose(-1, -2)) * d**-0.5
    scores = scores.masked_fill(~_dense(mask_cpu, b, t), float("-inf"))
    ref_out = torch.softmax(scores, -1) @ vd.repeat_interleave(rep, 1)
    ref_grads = torch.autograd.grad(ref_out, (qd, kd, vd), grad_out.double())
    errs = {"out": _rel(out, ref_out)}
    for n, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        errs[n] = _rel(g, r)
    # The compiled default path has a larger output error than the kernels.
    out_tol = 3e-3 if fwd is not None else 6e-3
    assert errs["out"] < out_tol and max(errs["dq"], errs["dk"], errs["dv"]) < 1.2e-2, errs


def _direction_routes(m, shapes):
    routes = []
    for bwd in (False, True):
        args = (m, *shapes, torch.bfloat16, _D**-0.5, bwd)
        if route.packed_documents(*args):
            routes.append("packed")
        elif route.supported_for(*args):
            routes.append("varlen")
        else:
            routes.append(None)
    return routes


@pytest.mark.parametrize(
    "tokens, want",
    [
        pytest.param(65536, ["varlen", "varlen"], id="both-varlen"),
        # The varlen backward's table limit: from here the backward runs on attention_bwd.
        pytest.param(98304, ["varlen", "packed"], id="varlen-backward-limit"),
        pytest.param(122880, ["varlen", "packed"], id="between-the-limits"),
        # attention_bwd declines this length, so the backward keeps the default path.
        pytest.param(130944, ["varlen", None], id="packed-backward-declines"),
        pytest.param(131072, ["packed", "packed"], id="varlen-forward-limit"),
        pytest.param(131584, ["packed", "packed"], id="above-varlen-forward-limit"),
    ],
)
def test_large_token_counts_route_each_direction(tokens, want):
    """At the real kernel limits (meta only, LNC 2), each direction takes its own family."""
    if int(torch_neuronx.utils.get_logical_neuron_cores()) != 2:
        pytest.skip("the limits are for LNC 2")
    m = route.Match(kind=route.DOC_START, buffers=(0, 1), batch_indexed=False)
    shapes = ((1, _HQ, tokens, _D), (1, _HKV, tokens, _D), (1, _HKV, tokens, _D))
    assert _direction_routes(m, shapes) == want


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_no_grad_call_keeps_the_varlen_forward(compiled):
    """32 query heads per core at LNC 2: the varlen forward takes them, so a no-grad call runs on
    the varlen kernels and matches fp64."""
    if int(torch_neuronx.utils.get_logical_neuron_cores()) != 2:
        pytest.skip("the shape is for LNC 2")
    b, t, hq, hkv, d = 2, 1024, 64, 8, 64
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_2)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(b, hq, t, d, generator=gen).bfloat16()
    k, v = (torch.randn(b, hkv, t, d, generator=gen).bfloat16() for _ in range(2))
    bm = _block_mask(mask_dev, b, t)
    dev = [x.to("neuron") for x in (q, k, v)]
    route._eager_route.cache_clear()
    torch._dynamo.reset()
    try:
        with _families() as seen, torch.no_grad():
            if compiled:
                out = _attn(*dev, bm)
            else:
                out = flex_attention(*dev, block_mask=bm, enable_gqa=True)
    finally:
        route._eager_route.cache_clear()
        torch._dynamo.reset()
    assert seen and set(seen) == {("fwd", False)}, seen
    qd, kd, vd = (x.double() for x in (q, k, v))
    scores = (qd @ kd.repeat_interleave(hq // hkv, 1).transpose(-1, -2)) * d**-0.5
    scores = scores.masked_fill(~_dense(mask_cpu, b, t), float("-inf"))
    ref_out = torch.softmax(scores, -1) @ vd.repeat_interleave(hq // hkv, 1)
    assert _rel(out, ref_out) < 3e-3


def test_eager_route_reads_the_core_count_and_the_nki_sdpa_setting(monkeypatch):
    """The cached eager route keys on the values that the kernel checks read."""
    m = route.Match(kind=route.DOC_START, buffers=(0, 1), batch_indexed=False)
    shapes = ((2, 4, 1024, 192), (2, 4, 1024, 192), (2, 4, 1024, 128))
    args = (m, shapes, torch.bfloat16, 192**-0.5, False, route.capacity(2048))
    assert route._eager_route(*args, *route._route_env()) is True
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "0")
    assert route._eager_route(*args, *route._route_env()) is None
    monkeypatch.delenv("TORCH_NEURONX_ENABLE_NKI_SDPA")
    from torch_neuronx.neuron_dynamo_backend import decompositions

    # The kernels run at LNC 1 and 2 only.
    for mod in (torch_neuronx.utils, decompositions, route.plan):
        monkeypatch.setattr(mod, "get_logical_neuron_cores", lambda: 3)
    assert route._eager_route(*args, *route._route_env()) is None


@_SKIP_RELEASE_PATHS
def test_eager_packed_forward_keeps_a_token_major_query_layout(monkeypatch):
    """A token-major query, as TorchTitan transposes (B, T, H, d) to (B, H, T, d), gets a
    token-major output from the packed forward (MLA head dims) and token-major gradients from the
    packed backward, with the bytes of the results for head-major inputs."""
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_2)
    q, k, v, grad_out = _mla_inputs(2, 1024)
    bm = _block_mask(mask_dev, 2, 1024)
    calls = []
    run = route.plan._run
    copies = []
    like = route._like

    def count(kernel, *a):
        calls.append(kernel.op_name)
        return run(kernel, *a)

    def count_copies(x, ref):
        copies.append(x.stride() != ref.stride())
        return like(x, ref)

    monkeypatch.setattr(route.plan, "_run", count)
    monkeypatch.setattr(route, "_like", count_copies)

    def attend(token_major):
        def place(t):
            t = t.to("neuron")
            return t.transpose(1, 2).contiguous().transpose(1, 2) if token_major else t

        dev = [place(t).requires_grad_() for t in (q, k, v)]
        with eager_routed() as results:
            out = flex_attention(*dev, block_mask=bm, scale=192**-0.5)
            grads = torch.autograd.grad(out, dev, place(grad_out))
        assert results == [("fwd", True), ("bwd", True)], results
        assert (out.transpose(1, 2) if token_major else out).is_contiguous()
        return out, grads

    out_t, grads_t = attend(True)
    # The packed backward gives each gradient the layout of its input: no copy.
    assert copies == [False] * 3, copies
    out_h, grads_h = attend(False)
    assert "flex_document_route::packed_forward" in calls, calls
    assert torch.equal(out_t.cpu(), out_h.cpu())
    for g_t, g_h in zip(grads_t, grads_h, strict=True):
        assert torch.equal(g_t.cpu(), g_h.cpu())
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 2, 1024), grad_out)
    _assert_close(out_t, None, grads_t, ref_out, None, ref_grads)


def _causal_mask(form):
    if form == "plain":
        return _tt_causal
    return and_masks(_tt_causal, lambda b, h, q_idx, kv_idx: q_idx >= kv_idx)


@pytest.mark.parametrize("form", ["plain", "and_masks"])
@pytest.mark.parametrize("batch", [1, 2])
def test_eager_causal_runs_on_sdpa(form, batch):
    mask = _causal_mask(form)
    results, *vals = _eager_run(mask, mask, batch, 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    _assert_close(*vals)


@pytest.mark.parametrize("form", ["plain", "and_masks"])
@pytest.mark.parametrize("batch", [1, 2])
def test_causal_runs_on_sdpa(form, batch):
    mask = _causal_mask(form)
    results, *vals = _run(mask, mask, batch, 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)


@pytest.mark.parametrize("kind", ["doc_ids", "causal"])
def test_activation_checkpoint_routes(kind):
    if kind == "causal":
        mask_cpu = mask_dev = _tt_causal
    else:
        doc = torch.cumsum((_positions(_LENS_1) == 0).int(), dim=1) - 1
        mask_cpu, mask_dev = _doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron"))
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(mask_dev, 1, 1024)

    def attn(q, k, v):
        return flex_attention(q, k, v, block_mask=bm, enable_gqa=True)

    @torch.compile(backend="neuron", fullgraph=True)
    def checkpointed(q, k, v):
        return torch.utils.checkpoint.checkpoint(attn, q, k, v, use_reentrant=False)

    torch._dynamo.reset()
    try:
        with routed() as results:
            out = checkpointed(*dev)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert ("fwd", False) not in results and ("bwd", False) not in results, results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_layers_with_one_mask_share_one_metadata_and_table_build():
    doc = torch.cumsum((_positions(_LENS_1) == 0).int(), dim=1) - 1
    full = _doc_ids_mask(doc.to("neuron"))

    # A window of more than 257 keys runs on the varlen kernels, which share the metadata.
    def window(b, h, q_idx, kv_idx):
        return full(b, h, q_idx, kv_idx) & (q_idx - kv_idx < 300)

    q, k, v, grad_out = _inputs(1, 1024)
    masks = (_block_mask(full, 1, 1024), _block_mask(window, 1, 1024))
    builds = {"metadata": 0, "forward_tables": 0, "backward_tables": 0}

    def counted(name):
        original = getattr(route, name)

        def call(*args, **kwargs):
            builds[name] += 1
            return original(*args, **kwargs)

        return call

    def layer(x, k, v, bm):
        def attn(x, k, v):
            return flex_attention(x, k, v, block_mask=bm, enable_gqa=True)

        return torch.utils.checkpoint.checkpoint(attn, x, k, v, use_reentrant=False)

    def run(fn):
        dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
        torch._dynamo.reset()
        try:
            out = fn(*dev)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
        finally:
            torch._dynamo.reset()
        return out.cpu(), [g.cpu() for g in grads]

    @torch.compile(backend="neuron", fullgraph=True)
    def four_layers(x, k, v):
        for bm in (*masks, *masks):
            x = layer(x, k, v, bm)
        return x

    with contextlib.ExitStack() as stack:
        for name in builds:
            stack.enter_context(patch.object(route, name, counted(name)))
        results = stack.enter_context(routed())
        shared = run(four_layers)
    assert results and all(done for _, done in results), results
    # Two masks: one build each per graph (forward graph, backward graph), whatever the layer count.
    # The backward graph has forward tables only when it recomputes the forwards.
    graphs_with_forwards = sum(1 for kind, _ in results if kind == "fwd") // 4
    assert builds["metadata"] == 4 and builds["backward_tables"] == 2, builds
    assert builds["forward_tables"] == 2 * graphs_with_forwards, (builds, results)

    compiled_layer = torch.compile(layer, backend="neuron", fullgraph=True)

    def one_graph_per_layer(x, k, v):
        for bm in (*masks, *masks):
            x = compiled_layer(x, k, v, bm)
        return x

    alone = run(one_graph_per_layer)
    assert torch.equal(shared[0], alone[0])
    assert all(torch.equal(a, b) for a, b in zip(shared[1], alone[1], strict=True))


@pytest.mark.parametrize("d, scale", [(256, None), (64, 0.0)], ids=["d256", "zero-scale"])
def test_causal_shapes_sdpa_does_not_take_keep_the_default_path(d, scale):
    q, k, v = (torch.randn(1, 2, 512, d).bfloat16().to("neuron") for _ in range(3))
    bm = _block_mask(_tt_causal, 1, 512)

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(q, k, v, block_mask=bm, scale=scale)

    with routed() as compiled, eager_routed() as eager, torch.no_grad():
        attn(q, k, v, bm)
        flex_attention(q, k, v, block_mask=bm, scale=scale)
    assert compiled and not any(done for _, done in compiled), compiled
    assert eager == [("fwd", False)], eager


@pytest.mark.parametrize("d, routes", [(192, True), (256, False)], ids=["d192", "d256"])
def test_causal_head_dim_gate_matches_cpu(d, routes):
    """q / k / v head dim 192 runs on sdpa, compiled and eager. Above 192 keeps the default path."""
    gen = torch.Generator().manual_seed(5)
    q = torch.randn(1, 4, 512, d, generator=gen).bfloat16()
    k, v = (torch.randn(1, 2, 512, d, generator=gen).bfloat16() for _ in range(2))
    grad_out = (torch.randn(1, 4, 512, d, generator=gen) * 0.1).bfloat16()
    compiled, eager, got = _causal_both_paths(q, k, v, grad_out, _block_mask(_tt_causal, 1, 512))
    assert ("fwd", routes) in compiled and ("bwd", routes) in compiled, compiled
    assert not any(done != routes for _, done in compiled), compiled
    assert eager == [("fwd", routes), ("bwd", routes)], eager
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 1, 512), grad_out)
    for out, *grads in got:
        _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_document_mask_with_zero_scale_keeps_the_default_path():
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v = (torch.randn(1, 2, 1024, 64).bfloat16().to("neuron") for _ in range(3))
    bm = _block_mask(mask_dev, 1, 1024)

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(q, k, v, block_mask=bm, scale=0.0)

    with routed() as compiled, eager_routed() as eager, torch.no_grad():
        attn(q, k, v, bm)
        flex_attention(q, k, v, block_mask=bm, scale=0.0)
    assert compiled and not any(done for _, done in compiled), compiled
    assert eager == [("fwd", False)], eager


def _causal_both_paths(q, k, v, grad_out, bm):
    """Compiled and eager fwd+bwd of a causal call: route records, then out and grads per path."""
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(q, k, v, block_mask=bm, enable_gqa=True)

    got = []
    with routed() as compiled, eager_routed() as eager:
        for fn in (
            attn,
            lambda q, k, v, bm: flex_attention(q, k, v, block_mask=bm, enable_gqa=True),
        ):
            out = fn(*dev, bm)
            got.append([out, *torch.autograd.grad(out, dev, grad_out.to("neuron"))])
    return compiled, eager, got


def test_causal_mha_and_capacity_below_batch_run_on_sdpa(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY", "2")
    gen = torch.Generator().manual_seed(3)
    q, k, v, grad_out = (torch.randn(4, 4, 256, 64, generator=gen).bfloat16() for _ in range(4))
    compiled, eager, got = _causal_both_paths(q, k, v, grad_out, _block_mask(_tt_causal, 4, 256))
    assert ("fwd", True) in compiled and ("bwd", True) in compiled, compiled
    assert eager == [("fwd", True), ("bwd", True)], eager
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 4, 256), grad_out)
    for out, *grads in got:
        _assert_close(out, None, grads, ref_out, None, ref_grads)


@pytest.mark.parametrize("seq_len", [256, 192], ids=["nki-sdpa", "length-not-128-aligned"])
def test_causal_follows_the_nki_sdpa_gate(seq_len):
    q, k, v, grad_out = _inputs(1, seq_len)
    bm = create_block_mask(_tt_causal, 1, None, seq_len, seq_len, device="neuron", BLOCK_SIZE=64)
    compiled, eager, got = _causal_both_paths(q, k, v, grad_out, bm)
    routes = seq_len % 128 == 0
    assert ("fwd", routes) in compiled and ("bwd", routes) in compiled, compiled
    assert eager == [("fwd", routes), ("bwd", routes)], eager
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 1, seq_len), grad_out)
    for out, *grads in got:
        _assert_close(out, None, grads, ref_out, None, ref_grads)


def _agym_document(lens):
    """attention-gym's ``generate_doc_mask_mod(causal_mask, offsets)``: CPU and device mask_mods."""
    offsets = torch.cumsum(torch.tensor([0, *lens]), 0).to(torch.int32)
    doc = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.int32), torch.tensor(lens))

    def mask(off, doc):
        def doc_mask_mod(b, h, q_idx, kv_idx):
            same_doc = doc[q_idx] == doc[kv_idx]
            return same_doc & (q_idx - off[doc[q_idx]] >= kv_idx - off[doc[kv_idx]])

        return doc_mask_mod

    return mask(offsets, doc), mask(offsets.to("neuron"), doc.to("neuron"))


def test_attention_gym_document_mask_routes_and_matches_cpu():
    mask_cpu, mask_dev = _agym_document(_LENS_1[0])
    results, *vals = _run(mask_cpu, mask_dev, 1, 1024)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close(*vals)
    results, *vals = _eager_run(mask_cpu, mask_dev, 1, 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    _assert_close(*vals)


@contextlib.contextmanager
def _sdpa_calls():
    """Record the ``causal`` flag of each sdpa forward and backward the route traces."""
    calls = []
    fwd, bwd = route._sdpa_forward, route._sdpa_backward

    def record(name, fn):
        def inner(*a, causal=True, **k):
            calls.append((name, causal))
            return fn(*a, causal=causal, **k)

        return inner

    with (
        patch.object(route, "_sdpa_forward", record("fwd", fwd)),
        patch.object(route, "_sdpa_backward", record("bwd", bwd)),
    ):
        yield calls


@pytest.mark.parametrize("batch", [1, 2])
def test_full_mask_runs_on_sdpa_and_matches_cpu(monkeypatch, batch):
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 1 << 30)
    torch._dynamo.reset()
    try:
        with _sdpa_calls() as calls:
            results, *vals = _run(noop_mask, noop_mask, batch, 1024)
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert ("fwd", False) in calls and ("bwd", False) in calls, calls
    assert ("fwd", True) not in calls and ("bwd", True) not in calls, calls
    _assert_close(*vals)


_FULL_GATE = [(512, False), (1024, True), (2048, True)]


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len, varlen", _FULL_GATE, ids=["below", "at", "above"])
def test_eager_full_mask_varlen_length_gate(monkeypatch, seq_len, varlen, batch):
    """An eager full-mask call runs where the compiled route runs it: the sdpa below the length."""
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 1024)
    with _varlen_calls() as calls, _sdpa_calls() as sdpa:
        results, *vals = _eager_run(noop_mask, noop_mask, batch, seq_len)
    assert results == [("fwd", True), ("bwd", True)], results
    assert calls == (["fwd", "bwd"] if varlen else []), calls
    assert sdpa == ([] if varlen else [("fwd", False), ("bwd", False)]), sdpa
    _assert_close(*vals)


def test_full_mask_with_another_block_mask_gives_nan():
    bm = _block_mask(_tt_causal, 1, 1024)
    bm.mask_mod = noop_mask
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    try:
        with routed() as results:
            out = _attn(*dev, bm)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert all(x.cpu().isnan().all() for x in (out, *grads))


@contextlib.contextmanager
def _varlen_calls():
    """Count the varlen kernel forward and backward calls the route traces."""
    calls = []
    fwd, bwd = route.plan.forward, route.plan.backward

    def count(name, fn):
        def inner(*a, **k):
            calls.append(name)
            return fn(*a, **k)

        return inner

    with (
        patch.object(route.plan, "forward", count("fwd", fwd)),
        patch.object(route.plan, "backward", count("bwd", bwd)),
    ):
        yield calls


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len, varlen", [(512, False), (1024, True)], ids=["below", "at"])
def test_causal_varlen_length_gate(monkeypatch, seq_len, varlen, batch):
    monkeypatch.setattr(route, "CAUSAL_VARLEN_MIN_SEQ", 1024)
    torch._dynamo.reset()
    try:
        with _varlen_calls() as calls:
            results, *vals = _run(_tt_causal, _tt_causal, batch, seq_len)
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert set(calls) == ({"fwd", "bwd"} if varlen else set()), calls
    _assert_close(*vals)


def test_causal_at_the_varlen_length_stays_on_sdpa_for_shapes_varlen_declines(monkeypatch):
    """Head dim 192: the causal sdpa takes it, the varlen kernels do not."""
    monkeypatch.setattr(route, "CAUSAL_VARLEN_MIN_SEQ", 512)
    gen = torch.Generator().manual_seed(5)
    q = torch.randn(1, 4, 512, 192, generator=gen).bfloat16()
    k, v = (torch.randn(1, 2, 512, 192, generator=gen).bfloat16() for _ in range(2))
    grad_out = (torch.randn(1, 4, 512, 192, generator=gen) * 0.1).bfloat16()
    torch._dynamo.reset()
    try:
        with _varlen_calls() as calls, _sdpa_calls() as sdpa:
            compiled, _, got = _causal_both_paths(
                q, k, v, grad_out, _block_mask(_tt_causal, 1, 512)
            )
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in compiled and ("bwd", True) in compiled, compiled
    assert calls == [] and ("fwd", True) in sdpa and ("bwd", True) in sdpa, (calls, sdpa)
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 1, 512), grad_out)
    for out, *grads in got:
        _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_causal_mask_with_another_block_mask(monkeypatch):
    bm = _block_mask(_prefix_lm, 1, 1024)
    bm.mask_mod = _tt_causal
    q, k, v, grad_out = _inputs(1, 1024)
    compiled, eager, got = _causal_both_paths(q, k, v, grad_out, bm)
    assert ("fwd", True) in compiled, compiled
    assert all(x.cpu().isnan().all() for x in got[0])
    assert eager == [("fwd", False), ("bwd", False)], eager
    _pytorch_eager(monkeypatch)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    out = flex_attention(*dev, block_mask=bm, enable_gqa=True)
    want = [out, *torch.autograd.grad(out, dev, grad_out.to("neuron"))]
    for a, b in zip(got[1], want, strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


def test_eager_causal_lse_gradient_and_max_scores_keep_the_default_path():
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(_tt_causal, 1, 1024)
    with eager_routed() as results:
        out, aux = flex_attention(
            *dev, block_mask=bm, enable_gqa=True, return_aux=AuxRequest(lse=True)
        )
        torch.autograd.grad(out.float().sum() + aux.lse.sum(), dev)
    assert results == [("fwd", True), ("bwd", False)], results
    with eager_routed() as results:
        out, _ = flex_attention(
            *dev, block_mask=bm, enable_gqa=True, return_aux=AuxRequest(max_scores=True)
        )
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", False), ("bwd", True)], results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_causal_lse_gradient_routes():
    """The causal backward with an lse gradient runs on the varlen kernels, one row each."""
    q, k, v, _ = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as results:
        out, aux = _attn_lse(*dev, _block_mask(_tt_causal, 1, 1024))
        grads = torch.autograd.grad(out.float().sum() + aux.lse.sum(), dev)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(_tt_causal, 1, 1024), float("-inf"))
    loss = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)).sum() + torch.logsumexp(
        scores, -1
    ).sum()
    for g, r in zip(grads, torch.autograd.grad(loss, (qf, kf, vf)), strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=3e-2, atol=3e-2)


def test_eager_one_dimensional_doc_ids_route():
    results, *vals = _eager_run(*_eager_masks("doc_ids_1d", _LENS_1), 1, 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    _assert_close(*vals)


def test_eager_inference_mode_routes():
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, _ = _inputs(1, 1024)
    with eager_routed() as results, torch.inference_mode():
        bm = _block_mask(mask_dev, 1, 1024)
        out = flex_attention(*(t.to("neuron") for t in (q, k, v)), block_mask=bm, enable_gqa=True)
    assert results == [("fwd", True)], results
    ref = _reference(q, k, v, _dense(mask_cpu, 1, 1024), torch.zeros_like(q))[0]
    torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=1e-2)


def test_eager_activation_checkpoint_routes():
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(mask_dev, 1, 1024)

    def attn(q, k, v):
        return flex_attention(q, k, v, block_mask=bm, enable_gqa=True)

    with eager_routed() as results:
        out = torch.utils.checkpoint.checkpoint(attn, *dev, use_reentrant=False)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", True), ("fwd", True), ("bwd", True)], results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_eager_aot_eager_backend_routes():
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]

    @torch.compile(backend="aot_eager", fullgraph=True)
    def attn(q, k, v, bm):
        return flex_attention(q, k, v, block_mask=bm, enable_gqa=True)

    with eager_routed() as results:
        out = attn(*dev, _block_mask(mask_dev, 1, 1024))
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", True), ("bwd", True)], results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_eager_layouts_follow_the_inputs():
    pos = _positions(_LENS_1)
    q, k, v, grad_out = _inputs(1, 1024)
    # Rows of (B, T, H, d), as a model's projections give them.
    dev = [t.transpose(1, 2).contiguous().to("neuron").transpose(1, 2) for t in (q, k, v)]
    dev = [t.requires_grad_() for t in dev]
    with eager_routed() as results:
        out = flex_attention(
            *dev,
            block_mask=_block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024),
            enable_gqa=True,
        )
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", True), ("bwd", True)], results
    assert out.stride() == dev[0].stride()
    assert [g.stride() for g in grads] == [t.stride() for t in dev]
    ref_out, _, ref_grads = _reference(
        q, k, v, _dense(_tt_mask("tt_packed", pos), 1, 1024), grad_out
    )
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_eager_calls_share_one_document_build(monkeypatch):
    monkeypatch.setattr(route, "_DOCUMENTS", type(route._DOCUMENTS)())
    builds = []
    run = route.plan._run

    def count(kernel, *args):
        if kernel is route._prep_kernel():
            builds.append(args[:7])
        return run(kernel, *args)

    monkeypatch.setattr(route.plan, "_run", count)
    pos = _positions(_LENS_1).to("neuron")
    bm = _block_mask(_tt_mask("tt_packed", pos), 1, 1024)
    q, k, v, _ = (t.to("neuron").requires_grad_() for t in _inputs(1, 1024))
    with eager_routed() as results:
        for _ in range(2):
            flex_attention(q, k, v, block_mask=bm, enable_gqa=True).sum().backward()
        assert len(builds) == 1, builds
        bm.mask_mod = _tt_mask("tt_packed", pos.clone())
        flex_attention(q, k, v, block_mask=bm, enable_gqa=True).sum().backward()
        assert len(builds) == 2, builds
    assert all(done for _, done in results) and len(results) == 6, results


def test_eager_in_place_mask_change_rebuilds_the_documents():
    # Both packings keep the same key blocks, so one BlockMask fits both.
    doc = torch.tensor([[0] * 300 + [1] * 724], dtype=torch.int32)
    new = torch.tensor([[0] * 290 + [1] * 734], dtype=torch.int32)
    doc_dev = doc.to("neuron")
    bm = _block_mask(_doc_ids_mask(doc_dev), 1, 1024)
    q, k, v, _ = _inputs(1, 1024)
    qd, kd, vd = (t.to("neuron") for t in (q, k, v))
    with eager_routed() as results, torch.no_grad():
        flex_attention(qd, kd, vd, block_mask=bm, enable_gqa=True)
        doc_dev.copy_(new.to("neuron"))
        out = flex_attention(qd, kd, vd, block_mask=bm, enable_gqa=True)
    assert results == [("fwd", True), ("fwd", True)], results
    ref = _reference(q, k, v, _dense(_doc_ids_mask(new), 1, 1024), torch.zeros_like(q))[0]
    torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=1e-2)


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("docs", [31, 32], ids=["at-capacity", "above-capacity"])
def test_eager_document_count_capacity(docs):
    # capacity(1024) is 32 cu_seqlens entries: 31 documents run on the kernels, 32 on the default.
    lens = [[1024 - 16 * (docs - 1)] + [16] * (docs - 1)]
    results, *vals = _eager_run(*_eager_masks("tt_packed", lens), 1, 1024)
    assert results == [("fwd", docs < 32), ("bwd", docs < 32)], results
    _assert_close(*vals)


def test_eager_capacity_setting(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY", "4")
    for docs in (3, 4):
        lens = [[1024 - 16 * (docs - 1)] + [16] * (docs - 1)]
        results, *vals = _eager_run(*_eager_masks("tt_packed", lens), 1, 1024)
        assert results == [("fwd", docs < 4), ("bwd", docs < 4)], (docs, results)
        _assert_close(*vals)


def test_eager_new_mask_reads_the_valid_flag_once(monkeypatch):
    monkeypatch.setattr(route, "_DOCUMENTS", type(route._DOCUMENTS)())
    builds = []
    run = route.plan._run

    def count(kernel, *args):
        if kernel is route._prep_kernel():
            builds.append(args[:7])
        return run(kernel, *args)

    monkeypatch.setattr(route.plan, "_run", count)
    # 40 documents: above capacity(1024), so every call keeps the default path.
    lens = [[1024 - 16 * 39] + [16] * 39]
    _, mask_dev = _eager_masks("tt_packed", lens)
    bm = _block_mask(mask_dev, 1, 1024)
    q, k, v, _ = (t.to("neuron").requires_grad_() for t in _inputs(1, 1024))
    with eager_routed() as results:
        for _ in range(2):
            flex_attention(q, k, v, block_mask=bm, enable_gqa=True).sum().backward()
    assert not any(done for _, done in results) and len(results) == 4, results
    assert len(builds) == 1, builds


@pytest.mark.parametrize(
    "corrupt, batch", [(_corrupt_start, 1), (_corrupt_end, 2)], ids=["start", "end"]
)
def test_eager_inconsistent_document_tensors_keep_the_default_path(monkeypatch, corrupt, batch):
    # A corrupt start can leave a row with no key, where the dense CPU reference is NaN.
    bm = _block_mask(corrupt(_positions(_LENS_1 * batch).to("neuron")), batch, 1024)
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(batch, 1024))
    dev = [t.requires_grad_() for t in (q, k, v)]

    def run():
        out = flex_attention(*dev, block_mask=bm, enable_gqa=True)
        return [out, *torch.autograd.grad(out, dev, grad_out)]

    with eager_routed() as results:
        got = run()
    assert results == [("fwd", False), ("bwd", False)], results
    _pytorch_eager(monkeypatch)
    for a, b in zip(got, run(), strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "ids",
    [[0] * 300 + [1] * 300 + [0] * 424, [0] * 300 + [2] * 724, [1] * 1024],
    ids=["come-back", "gap", "not-from-0"],
)
def test_eager_doc_ids_that_do_not_count_up_keep_the_default_path(ids):
    doc = torch.tensor([ids], dtype=torch.int32)
    results, *vals = _eager_run(_doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron")), 1, 1024)
    assert results == [("fwd", False), ("bwd", False)], results
    _assert_close(*vals)


def test_eager_block_mask_of_another_mask_keeps_the_default_path(monkeypatch):
    pos = _positions(_LENS_1)
    bm = _block_mask(_prefix_lm, 1, 1024)
    bm.mask_mod = _tt_mask("tt_packed", pos.to("neuron"))
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(1, 1024))
    dev = [t.requires_grad_() for t in (q, k, v)]

    def run():
        out = flex_attention(*dev, block_mask=bm, enable_gqa=True)
        return [out, *torch.autograd.grad(out, dev, grad_out)]

    with eager_routed() as results:
        got = run()
    assert results == [("fwd", False), ("bwd", False)], results
    _pytorch_eager(monkeypatch)
    for a, b in zip(got, run(), strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


def test_eager_other_masks_and_score_mod_keep_the_default_path():
    results, *vals = _eager_run(_sliding, _sliding, 1, 1024)
    assert results == [("fwd", False), ("bwd", False)], results
    _assert_close(*vals)
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with eager_routed() as results, torch.no_grad():
        flex_attention(
            q,
            k,
            v,
            score_mod=lambda s, b, h, qi, ki: s * 0.5,
            block_mask=_block_mask(mask_dev, 1, 1024),
            enable_gqa=True,
        )
    assert results == [("fwd", False)], results


def test_eager_mask_with_captured_tensors_keeps_the_default_path(monkeypatch):
    # Without the internal compile, the mask_mod captures its tensors instead of taking them.
    import torch.nn.attention.flex_attention as fa

    monkeypatch.setattr(fa, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", True)
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, _ = _inputs(1, 1024)
    with eager_routed() as results, torch.no_grad():
        out = flex_attention(
            *(t.to("neuron") for t in (q, k, v)),
            block_mask=_block_mask(mask_dev, 1, 1024),
            enable_gqa=True,
        )
    assert results == [("fwd", False)], results
    ref = _reference(q, k, v, _dense(mask_cpu, 1, 1024), torch.zeros_like(q))[0]
    torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=1e-2)


def test_eager_unsupported_shapes_keep_the_default_path():
    pos = _positions(_LENS_1)
    bm = _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024)
    q, k, v, _ = (t.float().to("neuron") for t in _inputs(1, 1024))
    with eager_routed() as results, torch.no_grad():
        flex_attention(q, k, v, block_mask=bm, enable_gqa=True)
    assert results == [("fwd", False)], results
    doc = torch.zeros(1, 1024, dtype=torch.int32).to("neuron")
    q = torch.randn(1, _HQ, 512, _D).bfloat16().to("neuron")
    k, v = (torch.randn(1, _HKV, 1024, _D).bfloat16().to("neuron") for _ in range(2))
    bm = create_block_mask(_doc_ids_mask(doc), 1, None, 512, 1024, device="neuron", BLOCK_SIZE=128)
    with eager_routed() as results, torch.no_grad():
        flex_attention(q, k, v, block_mask=bm, enable_gqa=True)
    assert results == [("fwd", False)], results


def test_eager_max_scores_keep_the_default_forward():
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    bm = _block_mask(_eager_masks("tt_packed", _LENS_1)[1], 1, 1024)
    with eager_routed() as results, torch.no_grad():
        flex_attention(
            q, k, v, block_mask=bm, enable_gqa=True, return_aux=AuxRequest(max_scores=True)
        )
    assert results == [("fwd", False)], results


def test_eager_lse_gradient_keeps_the_default_backward():
    pos = _positions(_LENS_1)
    q, k, v, _ = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024)
    with eager_routed() as results:
        out, aux = flex_attention(
            *dev, block_mask=bm, enable_gqa=True, return_aux=AuxRequest(lse=True)
        )
        grads = torch.autograd.grad(out.float().sum() + aux.lse.sum(), dev)
    assert results == [("fwd", True), ("bwd", False)], results
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(_tt_mask("tt_packed", pos), 1, 1024), float("-inf"))
    loss = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)).sum() + torch.logsumexp(
        scores, -1
    ).sum()
    for g, r in zip(grads, torch.autograd.grad(loss, (qf, kf, vf)), strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=3e-2, atol=3e-2)


@_SKIP_RELEASE_PATHS
def test_eager_backward_kernel_limit_runs_the_packed_backward():
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(1, 64, 512, 64, generator=gen).bfloat16()
    k = torch.randn(1, 8, 512, 64, generator=gen).bfloat16()
    v = torch.randn(1, 8, 512, 64, generator=gen).bfloat16()
    grad_out = (torch.randn(1, 64, 512, 64, generator=gen) * 0.1).bfloat16()
    pos = _positions([[200, 312]])
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with eager_routed() as results:
        out = flex_attention(
            *dev,
            block_mask=_block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 512),
            enable_gqa=True,
        )
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", True), ("bwd", True)], results
    ref_out, _, ref_grads = _reference(
        q, k, v, _dense(_tt_mask("tt_packed", pos), 1, 512), grad_out
    )
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_compiled_calls_do_not_reach_the_eager_route():
    pos = _positions(_LENS_1)
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(1, 1024))
    q.requires_grad_()
    bm = _block_mask(_tt_mask("tt_packed", pos.to("neuron")), 1, 1024)
    with eager_routed() as eager, routed() as compiled:
        torch.autograd.grad(_attn(q, k, v, bm), q, grad_out)
    assert eager == [], eager
    assert ("fwd", True) in compiled and ("bwd", True) in compiled, compiled


@contextlib.contextmanager
def _small_window_calls():
    """Count the forward and backward calls of the small-window kernels."""
    from torch_neuronx.python_ops.nki_kernels import _window_attn

    calls = []
    fwd, bwd = _window_attn.forward, _window_attn.backward

    def count(name, fn):
        def inner(*a, **k):
            calls.append(name)
            return fn(*a, **k)

        return inner

    with (
        patch.object(_window_attn, "forward", count("fwd", fwd)),
        patch.object(_window_attn, "backward", count("bwd", bwd)),
    ):
        yield calls


@pytest.mark.parametrize(
    "window, seq_len, small",
    [
        (1, 1024, True),
        (128, 1024, True),
        (200, 1152, True),
        (257, 1152, True),
        (257, 1024, True),
        (258, 1152, False),
    ],
    ids=["w1", "w128", "w200", "w257", "w257-rows-padded", "w258-varlen"],
)
@pytest.mark.parametrize("batch", [1, 2])
def test_small_window_runs_the_small_kernels(window, seq_len, small, batch):
    """Windows of up to 257 keys run on the small-window kernels. Rows that are not a whole number
    of their key blocks are padded. Other windows run on the varlen kernels."""
    mask = and_masks(_tt_causal, _tt_sliding_window(window))
    with _small_window_calls() as calls:
        results, *vals = _run(mask, mask, batch, seq_len)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert (calls == []) != small, calls
    _assert_close(*vals)


@pytest.mark.parametrize(
    "window, seq_len, small",
    [(128, 1024, True), (200, 1024, True), (257, 1152, True), (258, 1152, False)],
    ids=["w128", "w200-padded", "w257", "w258-varlen"],
)
@pytest.mark.parametrize("batch", [1, 2], ids=["batch1-doc-start", "batch2-doc-end"])
def test_torchtitan_document_window_runs_the_small_kernels(window, seq_len, small, batch):
    """TorchTitan's packed-document mask with a window of up to 257 keys runs on the small-window
    kernels (its doc_start form at batch 1, its doc_end form above). Larger windows run on the
    varlen kernels."""
    lens = [[300, 1, 200, seq_len - 501], [seq_len]][:batch]
    pos = _positions(lens)

    def mask(p):
        return and_masks(_tt_causal, _tt_packed_document(p), _tt_sliding_window(window))

    with _small_window_calls() as calls:
        results, *vals = _run(mask(pos), mask(pos.to("neuron")), batch, seq_len)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert (calls == []) != small, calls
    _assert_close(*vals)


def test_torchtitan_document_window_sinks_lse_gradient_match_cpu():
    """GPT-OSS in TorchTitan: doc_end mask + window 128, sinks applied after the call."""
    lens = [[300, 1, 200, 523], [1024]]
    pos = _positions(lens)

    def mask(p):
        return and_masks(_tt_causal, _tt_packed_document(p), _tt_sliding_window(128))

    q, k, v, grad_out = _inputs(2, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    sinks = torch.randn(_HQ) * 0.5
    with _small_window_calls() as calls:
        out, aux = _attn_lse(*dev, _block_mask(mask(pos.to("neuron")), 2, 1024))
        fin = out * torch.sigmoid(aux.lse - sinks.to("neuron").view(1, -1, 1)).unsqueeze(-1)
        grads = torch.autograd.grad((fin * grad_out.to("neuron")).sum(), dev)
    assert "fwd" in calls and "bwd" in calls, calls
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(mask(pos), 2, 1024), float("-inf"))
    lse = torch.logsumexp(scores, -1)
    ref = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)) * torch.sigmoid(
        lse - sinks.view(1, -1, 1)
    ).unsqueeze(-1)
    ref_grads = torch.autograd.grad((ref * grad_out.float()).sum(), (qf, kf, vf))
    torch.testing.assert_close(fin.detach().cpu().float(), ref.detach(), rtol=2e-2, atol=1e-2)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "hq, hkv, batch",
    [(16, 4, 1), (16, 8, 2), (8, 8, 1), (8, 1, 2), (4, 1, 1)],
    ids=["fold2", "fold4-batch2", "mha-fold4", "rep2-batch2", "rep2-mqa"],
)
def test_small_window_folds_or_repeats_the_key_heads(hq, hkv, batch):
    """Calls with more or fewer key heads than cores fold them into the batch or repeat them,
    so each core has one key head. The window and documents stay per batch row."""
    seq = 1024
    lens = [[300, 1, 200, 523], [1024]][:batch]
    pos = _positions(lens)

    def mask(p):
        return and_masks(_tt_causal, _tt_packed_document(p), _tt_sliding_window(128))

    gen = torch.Generator().manual_seed(1)
    q = torch.randn(batch, hq, seq, _D, generator=gen).bfloat16()
    k = torch.randn(batch, hkv, seq, _D, generator=gen).bfloat16()
    v = torch.randn(batch, hkv, seq, _D, generator=gen).bfloat16()
    grad_out = (torch.randn(batch, hq, seq, _D, generator=gen) * 0.1).bfloat16()
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    from torch_neuronx.python_ops.nki_kernels import _window_attn

    lnc = int(torch_neuronx.utils.get_logical_neuron_cores())
    assert _window_attn._layout(hq, hkv, lnc) != (1, 1)
    with _small_window_calls() as calls, routed() as results:
        out = _attn(*dev, _block_mask(mask(pos.to("neuron")), batch, seq))
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert "fwd" in calls and "bwd" in calls, calls
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask(pos), batch, seq), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_small_window_doc_start_offsets_off_the_document_start_give_nan():
    """A doc_start mask whose offset is not its document's first token is not a document mask."""
    pos = _positions([[300, 1, 200, 523]]).to("neuron")
    starts = pos[0] == 0
    document_id = torch.cumsum(starts.int(), dim=0).to(torch.int32) - 1
    offsets = torch.full((1152,), 1024, dtype=torch.int32, device="neuron")
    offsets[:4] = torch.tensor([0, 301, 301, 501], dtype=torch.int32)

    def packed(b, h, q_idx, kv_idx):
        return kv_idx >= offsets[document_id[q_idx]]

    mask = and_masks(_tt_causal, packed, _tt_sliding_window(128))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with _small_window_calls() as calls, torch.no_grad():
        out = _attn(q, k, v, _block_mask(mask, 1, 1024))
    assert calls == ["fwd"], calls
    assert out.cpu().isnan().all()


def test_small_window_doc_ids_and_lse_gradient_match_cpu():
    """GPT-OSS's form: document ids + window 128, sinks through the lse (an lse gradient)."""
    doc = torch.tensor([[0] * 100 + [1] * 600 + [2] * 324, [0] * 1024], dtype=torch.int32)

    def mask(ids):
        return and_masks(_doc_ids_mask(ids), _tt_sliding_window(128))

    q, k, v, grad_out = _inputs(2, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    sinks = torch.randn(_HQ) * 0.5
    with _small_window_calls() as calls:
        out, aux = _attn_lse(*dev, _block_mask(mask(doc.to("neuron")), 2, 1024))
        fin = out * torch.sigmoid(aux.lse - sinks.to("neuron").view(1, -1, 1)).unsqueeze(-1)
        grads = torch.autograd.grad((fin * grad_out.to("neuron")).sum(), dev)
    assert "fwd" in calls and "bwd" in calls, calls
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(mask(doc), 2, 1024), float("-inf"))
    lse = torch.logsumexp(scores, -1)
    ref = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)) * torch.sigmoid(
        lse - sinks.view(1, -1, 1)
    ).unsqueeze(-1)
    ref_grads = torch.autograd.grad((ref * grad_out.float()).sum(), (qf, kf, vf))
    torch.testing.assert_close(fin.detach().cpu().float(), ref.detach(), rtol=2e-2, atol=1e-2)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=2e-2, atol=2e-2)


def test_small_window_block_mask_of_another_mask_gives_nan():
    bm = _block_mask(_tt_causal, 1, 1024)
    bm.mask_mod = and_masks(_tt_causal, _tt_sliding_window(128))
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with _small_window_calls() as calls, torch.no_grad():
        out = _attn(q, k, v, bm)
    assert calls == ["fwd"], calls
    assert out.cpu().isnan().all()


def test_small_window_decreasing_doc_ids_give_nan():
    doc = torch.tensor([[1] * 512 + [0] * 512], dtype=torch.int32)

    def mask(ids):
        return and_masks(_doc_ids_mask(ids), _tt_sliding_window(128))

    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    with _small_window_calls() as calls, torch.no_grad():
        out = _attn(q, k, v, _block_mask(mask(doc.to("neuron")), 1, 1024))
    assert calls == ["fwd"], calls
    assert out.cpu().isnan().all()


def _mla_inputs(batch, seq_len, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(batch, 4, seq_len, 192, generator=gen).bfloat16() for _ in range(2))
    v = torch.randn(batch, 4, seq_len, 128, generator=gen).bfloat16()
    return q, k, v, (torch.randn(batch, 4, seq_len, 128, generator=gen) * 0.1).bfloat16()


@pytest.mark.parametrize("mask_kind", ["causal", "doc_ids", "tt_document"])
def test_mla_head_dims_route(mask_kind):
    """q / k head dim 192 with v head dim 128 (DeepSeek-V3 MLA): causal runs on the sdpa kernels,
    documents run on the nkilib flash kernels with per-token key bounds."""
    from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

    lens = [[300, 1, 200, 523], [1024]]
    pos = _positions(lens)
    if mask_kind == "causal":
        mask_cpu = mask_dev = _tt_causal
    elif mask_kind == "doc_ids":
        doc = torch.cumsum((pos == 0).int(), dim=1) - 1
        mask_cpu, mask_dev = _doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron"))
    else:
        mask_cpu, mask_dev = _tt_mask("tt_document", pos), _tt_mask("tt_document", pos.to("neuron"))
    q, k, v, grad_out = _mla_inputs(2, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(mask_dev, 2, 1024)
    calls = []
    fwd = route._packed_forward if mask_kind != "causal" else route._sdpa_forward
    name = "_packed_forward" if mask_kind != "causal" else "_sdpa_forward"

    def count(*a, **kw):
        calls.append(name)
        return fwd(*a, **kw)

    with routed() as results, patch.object(route, name, count):
        out = _attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert calls, calls
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 2, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def test_eager_mla_head_dims_keep_the_default_path():
    """Eager outputs take the query layout: a value head dim other than the query's runs the
    default path, not the route."""
    q, k, v, grad_out = _mla_inputs(1, 512)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with eager_routed() as results:
        bm = _block_mask(_tt_causal, 1, 512)
        out = flex_attention(*dev, block_mask=bm, scale=192**-0.5)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) not in results, results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_tt_causal, 1, 512), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def _mla_doc_ids():
    doc = torch.cumsum((_positions(_LENS_2) == 0).int(), dim=1) - 1
    return _doc_ids_mask(doc), _doc_ids_mask(doc.to("neuron"))


def test_mla_documents_with_another_block_mask_give_nan():
    """The packed flash path gives NaN in the output and every gradient."""
    _, mask_dev = _mla_doc_ids()
    bm = _block_mask(_tt_causal, 2, 1024)
    bm.mask_mod = mask_dev
    q, k, v, grad_out = _mla_inputs(2, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    calls = []
    fwd = route._packed_forward

    def count(*a, **kw):
        calls.append("fwd")
        return fwd(*a, **kw)

    with routed() as results, patch.object(route, "_packed_forward", count):
        out = _attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert calls, calls
    assert out.cpu().isnan().all()
    for name, g in zip(("dq", "dk", "dv"), grads, strict=True):
        assert g.cpu().isnan().all(), name


# GPT-OSS attention sinks: the FlexAttentionSinks rewrite. _tt_sinks_attention copies TorchTitan's
# GPT-OSS form (FlexAttention.forward and apply_attention_sink_rescale).
_SB, _ST, _SHQ, _SHKV, _SD, _SW = 2, 1024, 16, 2, 64, 128
_SSCALE = _SD**-0.5


def _sinks_documents(gen):
    doc = torch.zeros(_SB, _ST, dtype=torch.int64)
    for b in range(_SB):
        for c in sorted(torch.randperm(_ST - 1, generator=gen)[:5].add(1).tolist()):
            doc[b, c:] += 1
    return doc


def _sinks_masks(doc):
    ids = doc.to("neuron")

    def causal(b, h, q, kv):
        return q >= kv

    def window(b, h, q, kv):
        return q - kv < _SW

    def same(b, h, q, kv):
        return ids[b, q] == ids[b, kv]

    return {
        "window": and_masks(causal, window),
        "causal": causal,
        "documents_window": and_masks(causal, same, window),
        "documents": and_masks(causal, same),
    }


def _sinks_dense(kind, doc):
    qi, ki = torch.arange(_ST).view(_ST, 1), torch.arange(_ST).view(1, _ST)
    keep = (qi >= ki).expand(_SB, _ST, _ST)
    if "window" in kind:
        keep = keep & (qi - ki < _SW)
    if kind.startswith("documents"):
        keep = keep & (doc.view(_SB, _ST, 1) == doc.view(_SB, 1, _ST))
    return keep


def _sinks_reference(q, k, v, sinks, keep, grad_out):
    b, t, hq, _ = q.shape
    q, k, v, s = (x.float().requires_grad_() for x in (q, k, v, sinks))
    rep = hq // k.shape[2]
    kh, vh = (x.transpose(1, 2).repeat_interleave(rep, 1) for x in (k, v))
    scores = (q.transpose(1, 2) @ kh.transpose(-1, -2)) * _SSCALE
    scores = scores.masked_fill(~keep.unsqueeze(1), float("-inf"))
    full = torch.cat([scores, s.view(1, hq, 1, 1).expand(b, hq, t, 1)], -1)
    out = (torch.softmax(full, -1)[..., :t] @ vh).transpose(1, 2).reshape(b, t, -1)
    grads = torch.autograd.grad(out, (q, k, v, s), grad_out.float())
    return out.detach(), grads, torch.logsumexp(full, -1).detach()


def _sinks_grad_bound(ref_out, lse, sinks, grad_out):
    """Bound of the sink gradient -sum(exp(sink - lse) * rowsum(dO * O)): a cancelling sum.

    3x the error from rounding the exact output to bf16, as for the output, or 1% of sum |terms|.
    """
    b, hq, t = lse.shape
    go = grad_out.float().view(b, t, hq, _SD).transpose(1, 2)
    o = ref_out.view(b, t, hq, _SD).transpose(1, 2)
    p = torch.exp(sinks.float().view(1, hq, 1) - lse)
    exact = -(p * (go * o).sum(-1)).sum((0, 2))
    rounded = -(p * (go * o.bfloat16().float()).sum(-1)).sum((0, 2))
    terms = (p * (go * o).sum(-1).abs()).sum((0, 2))
    return torch.maximum(3 * (rounded - exact).abs(), 1e-2 * terms)


def _tt_sinks_attention(block_mask, ckpt):
    def attention(q, k, v, sinks):
        out, aux = flex_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            block_mask=block_mask,
            scale=_SSCALE,
            enable_gqa=True,
            return_aux=AuxRequest(lse=True),
        )
        out = out.transpose(1, 2)
        lse = aux.lse.transpose(1, 2)
        sinks = sinks.view(*([1] * (lse.ndim - 1)), -1)
        out = out * torch.sigmoid(lse - sinks).unsqueeze(-1).to(out.dtype)
        return out.reshape(q.shape[0], q.shape[1], -1)

    if ckpt:
        return lambda *x: checkpoint(attention, *x, use_reentrant=False)
    return attention


def _sinks_rel(a, b):
    return ((a.float().cpu() - b).norm() / b.norm()).item()


@pytest.mark.parametrize("ckpt", [False, True], ids=["plain", "checkpoint"])
@pytest.mark.parametrize(
    "kind, fused",
    [("window", True), ("causal", True), ("documents_window", True), ("documents", False)],
)
def test_sinks_rewrite_matches_cpu(kind, fused, ckpt, monkeypatch):
    gen = torch.Generator().manual_seed(0)
    q, k, v = (
        torch.randn(_SB, _ST, h, _SD, generator=gen).to(torch.bfloat16)
        for h in (_SHQ, _SHKV, _SHKV)
    )
    sinks = (torch.randn(_SHQ, generator=gen) * 1.5).to(torch.bfloat16)
    grad_out = (torch.randn(_SB, _ST, _SHQ * _SD, generator=gen) * 0.1).to(torch.bfloat16)
    doc = _sinks_documents(gen)
    block_mask = create_block_mask(_sinks_masks(doc)[kind], _SB, None, _ST, _ST, device="neuron")
    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(_tt_sinks_attention(block_mask, ckpt), backend="neuron", fullgraph=True)
    xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
    out = fn(*xs)
    grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
    assert counters["neuron"]["flex_sinks"] == int(fused)
    ref_out, ref_grads, lse = _sinks_reference(q, k, v, sinks, _sinks_dense(kind, doc), grad_out)
    floor = (ref_out.to(torch.bfloat16).float() - ref_out).abs().max().item()
    assert (out.float().cpu() - ref_out).abs().max().item() <= max(3 * floor, 2e-3)
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=False):
        assert _sinks_rel(g, r) < 1e-2, name
    err = (grads[3].float().cpu() - ref_grads[3]).abs()
    assert (err <= _sinks_grad_bound(ref_out, lse, sinks, grad_out)).all(), err


@pytest.mark.parametrize("batch", [1, 2], ids=["batch1-doc-start", "batch2-doc-end"])
def test_sinks_rewrite_torchtitan_documents_window_matches_cpu(batch):
    """TorchTitan's GPT-OSS window layer, packed documents + window 128 + sinks, runs with its
    sinks on the small-window kernels."""
    gen = torch.Generator().manual_seed(3)
    q, k, v = (
        torch.randn(batch, _ST, h, _SD, generator=gen).to(torch.bfloat16)
        for h in (_SHQ, _SHKV, _SHKV)
    )
    sinks = (torch.randn(_SHQ, generator=gen) * 1.5).to(torch.bfloat16)
    grad_out = (torch.randn(batch, _ST, _SHQ * _SD, generator=gen) * 0.1).to(torch.bfloat16)
    doc = _sinks_documents(gen)[:batch]
    starts = torch.ones_like(doc, dtype=torch.bool)
    starts[:, 1:] = doc[:, 1:] != doc[:, :-1]
    idx = torch.arange(_ST).expand_as(doc)
    pos = idx - torch.cummax(torch.where(starts, idx, 0), 1).values
    mask = and_masks(_tt_causal, _tt_packed_document(pos.to("neuron")), _tt_sliding_window(_SW))
    block_mask = create_block_mask(mask, batch, None, _ST, _ST, device="neuron")
    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(_tt_sinks_attention(block_mask, False), backend="neuron", fullgraph=True)
    xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
    with _small_window_calls() as calls:
        out = fn(*xs)
        grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
    assert counters["neuron"]["flex_sinks"] == 1
    assert "fwd" in calls and "bwd" in calls, calls
    qi, ki = torch.arange(_ST).view(_ST, 1), torch.arange(_ST).view(1, _ST)
    keep = (qi >= ki) & (qi - ki < _SW) & (doc.view(batch, _ST, 1) == doc.view(batch, 1, _ST))
    ref_out, ref_grads, lse = _sinks_reference(q, k, v, sinks, keep, grad_out)
    floor = (ref_out.to(torch.bfloat16).float() - ref_out).abs().max().item()
    assert (out.float().cpu() - ref_out).abs().max().item() <= max(3 * floor, 2e-3)
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=False):
        assert _sinks_rel(g, r) < 1e-2, name
    err = (grads[3].float().cpu() - ref_grads[3]).abs()
    assert (err <= _sinks_grad_bound(ref_out, lse, sinks, grad_out)).all(), err


@pytest.mark.parametrize(
    "window, t, fused",
    [(257, 1152, True), (258, 1152, False), (200, 1024, True)],
    ids=["w257", "w258", "w200-padded"],
)
def test_sinks_window_gate_matches_cpu(window, t, fused, monkeypatch):
    """Window 257 runs with its sinks on the small-window kernels, also on rows that are padded to
    whole key blocks. Window 258 keeps the TorchTitan form and runs on the varlen kernels."""
    gen = torch.Generator().manual_seed(6)
    q, k, v = (
        torch.randn(_SB, t, h, _SD, generator=gen).to(torch.bfloat16) for h in (_SHQ, _SHKV, _SHKV)
    )
    sinks = (torch.randn(_SHQ, generator=gen) * 1.5).to(torch.bfloat16)
    grad_out = (torch.randn(_SB, t, _SHQ * _SD, generator=gen) * 0.1).to(torch.bfloat16)
    mask = and_masks(_tt_causal, _tt_sliding_window(window))
    block_mask = create_block_mask(mask, _SB, None, t, t, device="neuron")
    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(_tt_sinks_attention(block_mask, False), backend="neuron", fullgraph=True)
    xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
    with routed() as results, _small_window_calls() as calls:
        out = fn(*xs)
        grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
    assert counters["neuron"]["flex_sinks"] == int(fused)
    if fused:
        assert "fwd" in calls and "bwd" in calls, calls
    else:
        assert not calls, calls
        assert ("fwd", True) in results and ("bwd", True) in results, results
    qi, ki = torch.arange(t).view(t, 1), torch.arange(t).view(1, t)
    keep = ((qi >= ki) & (qi - ki < window)).expand(_SB, t, t)
    ref_out, ref_grads, lse = _sinks_reference(q, k, v, sinks, keep, grad_out)
    floor = (ref_out.to(torch.bfloat16).float() - ref_out).abs().max().item()
    assert (out.float().cpu() - ref_out).abs().max().item() <= max(3 * floor, 2e-3)
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=False):
        assert _sinks_rel(g, r) < 1e-2, name
    err = (grads[3].float().cpu() - ref_grads[3]).abs()
    assert (err <= _sinks_grad_bound(ref_out, lse, sinks, grad_out)).all(), err


def _sinks_inputs(gen, hkv=_SHKV, batch=_SB):
    q, k, v = (
        torch.randn(batch, _ST, h, _SD, generator=gen).to(torch.bfloat16) for h in (_SHQ, hkv, hkv)
    )
    sinks = (torch.randn(_SHQ, generator=gen) * 1.5).to(torch.bfloat16)
    grad_out = (torch.randn(batch, _ST, _SHQ * _SD, generator=gen) * 0.1).to(torch.bfloat16)
    return q, k, v, sinks, grad_out


@pytest.mark.parametrize("kind", ["window", "causal"])
def test_sinks_ops_opcheck(kind):
    """The fake implementations of both sinks ops match the kernels' outputs and strides."""
    from torch_neuronx.neuron_dynamo_backend.fx.passes import flex_attention_sinks as fs

    gen = torch.Generator().manual_seed(7)
    q, k, v, sinks, grad_out = _sinks_inputs(gen)
    masks = _sinks_masks(torch.zeros(_SB, _ST, dtype=torch.int64))
    bm = create_block_mask(masks[kind], _SB, None, _ST, _ST, device="neuron")
    qkv = [x.to("neuron").transpose(1, 2) for x in (q, k, v)]
    sd = sinks.to("neuron")
    small = kind == "window"
    mask_kind, window = (route.ROWS, _SW) if small else (route.CAUSAL, 0)
    attrs = (mask_kind, _SSCALE, 2, 128, 128, window, small)
    mask = [bm.kv_num_blocks, bm.full_kv_num_blocks]
    leaves = [x.detach().requires_grad_() for x in (*qkv, sd)]
    # opcheck's autograd registration check runs only on CPU, CUDA and XPU.
    utils = ("test_schema", "test_faketensor", "test_aot_dispatch_static")
    torch.library.opcheck(fs.FLEX_SINKS_FWD, (*leaves, mask, *attrs), test_utils=utils)
    with torch.no_grad():
        out, lse = fs.FLEX_SINKS_FWD(*qkv, sd, mask, *attrs)
    go = grad_out.view(_SB, _ST, _SHQ, _SD).to("neuron").transpose(1, 2)
    torch.library.opcheck(
        fs.FLEX_SINKS_BWD, (*qkv, out, lse, go, sd, mask, *attrs), test_utils=utils
    )


@pytest.mark.parametrize("kind, other", [("window", "documents"), ("causal", "window")])
def test_sinks_blockmask_of_another_mask_gives_nan(kind, other):
    """A BlockMask whose blocks are those of another mask: the output and every gradient are NaN."""
    from torch.nn.attention.flex_attention import BlockMask

    gen = torch.Generator().manual_seed(1)
    q, k, v, sinks, grad_out = _sinks_inputs(gen)
    doc = _sinks_documents(gen)
    masks = _sinks_masks(doc)
    bm = create_block_mask(masks[other], _SB, None, _ST, _ST, device="neuron")
    wrong = BlockMask.from_kv_blocks(
        bm.kv_num_blocks,
        bm.kv_indices,
        bm.full_kv_num_blocks,
        bm.full_kv_indices,
        BLOCK_SIZE=bm.BLOCK_SIZE,
        mask_mod=masks[kind],
        seq_lengths=bm.seq_lengths,
    )
    torch._dynamo.reset()
    counters.clear()
    fn = torch.compile(_tt_sinks_attention(wrong, False), backend="neuron", fullgraph=True)
    xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
    out = fn(*xs)
    grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
    assert counters["neuron"]["flex_sinks"] == 1
    assert torch.isnan(out.cpu()).all()
    for name, g in zip(("dq", "dk", "dv", "dsinks"), grads, strict=True):
        assert torch.isnan(g.cpu()).all(), name


def test_sinks_causal_one_key_head_matches_cpu():
    """batch * key heads odd: the nkilib flash backward with sinks runs without a grid."""
    gen = torch.Generator().manual_seed(2)
    q, k, v, sinks, grad_out = _sinks_inputs(gen, hkv=1, batch=1)
    block_mask = create_block_mask(
        _sinks_masks(torch.zeros(1, _ST, dtype=torch.int64))["causal"],
        1,
        None,
        _ST,
        _ST,
        device="neuron",
    )
    torch._dynamo.reset()
    counters.clear()

    def attention(q, k, v, s):
        out, aux = flex_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            block_mask=block_mask,
            scale=_SSCALE,
            enable_gqa=True,
            return_aux=AuxRequest(lse=True),
        )
        out = out.transpose(1, 2)
        lse = aux.lse.transpose(1, 2)
        return (out * torch.sigmoid(lse - s.view(1, 1, -1)).unsqueeze(-1).to(out.dtype)).reshape(
            1, _ST, -1
        )

    fn = torch.compile(attention, backend="neuron", fullgraph=True)
    xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
    out = fn(*xs)
    grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
    assert counters["neuron"]["flex_sinks"] == 1
    qf, kf, vf, sf = (x.float().requires_grad_() for x in (q, k, v, sinks))
    scores = (
        qf.transpose(1, 2) @ kf.transpose(1, 2).repeat_interleave(_SHQ, 1).transpose(-1, -2)
    ) * _SSCALE
    scores = scores.masked_fill(~torch.ones(_ST, _ST, dtype=torch.bool).tril(), float("-inf"))
    full = torch.cat([scores, sf.view(1, _SHQ, 1, 1).expand(1, _SHQ, _ST, 1)], -1)
    vr = vf.transpose(1, 2).repeat_interleave(_SHQ, 1)
    ref = (torch.softmax(full, -1)[..., :_ST] @ vr).transpose(1, 2).reshape(1, _ST, -1)
    ref_grads = torch.autograd.grad(ref, (qf, kf, vf, sf), grad_out.float())
    floor = (ref.to(torch.bfloat16).float() - ref).abs().max().item()
    assert (out.float().cpu() - ref.detach()).abs().max().item() <= max(3 * floor, 2e-3)
    for name, g, r in zip(("dq", "dk", "dv", "dsinks"), grads, ref_grads, strict=True):
        assert _sinks_rel(g, r) < 1e-2, name


def _declining_backend(seen):
    """Run FlexAttentionSinks on the Dynamo graph and FlexAttentionDocumentRoute on the AOT graphs,
    record whether each changed the graph, and run the graphs eagerly."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd

    from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_sinks import (
        FlexAttentionSinks,
    )

    def compiler(gm, example_inputs):
        seen.append(("route", route_pass.FlexAttentionDocumentRoute().call(gm).modified))
        return make_boxed_func(gm.forward)

    def backend(gm, example_inputs):
        flex = gm.graph.find_nodes(op="call_function", target=torch.ops.higher_order.flex_attention)
        shape = flex[0].args[0].meta["example_value"].shape
        seen.append(("symbolic", not all(type(s) is int for s in shape)))
        seen.append(("sinks", FlexAttentionSinks().call(gm).modified))
        return aot_autograd(fw_compiler=compiler, bw_compiler=compiler)(gm, example_inputs)

    return backend


@pytest.mark.parametrize("case", ["sinks", "window"])
def test_dynamic_shapes_keep_the_default_path(case, monkeypatch):
    """torch.compile(dynamic=True): both passes decline the symbolic q / k / v shapes, and the
    result still matches the CPU reference."""
    seen = []
    torch._dynamo.reset()
    counters.clear()
    try:
        if case == "sinks":
            q, k, v, sinks, grad_out = _sinks_inputs(torch.Generator().manual_seed(8))
            doc = torch.zeros(_SB, _ST, dtype=torch.int64)
            bm = create_block_mask(
                _sinks_masks(doc)["window"], _SB, None, _ST, _ST, device="neuron"
            )
            fn = torch.compile(
                _tt_sinks_attention(bm, False),
                backend=_declining_backend(seen),
                fullgraph=True,
                dynamic=True,
            )
            xs = [x.to("neuron").requires_grad_() for x in (q, k, v, sinks)]
            out = fn(*xs)
            grads = torch.autograd.grad(out, xs, grad_out.to("neuron"))
        else:
            mask = and_masks(_tt_causal, _tt_sliding_window(128))
            q, k, v, grad_out = _inputs(2, 1024)
            dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]

            def attn(q, k, v, bm):
                return flex_attention(q, k, v, block_mask=bm, enable_gqa=True, scale=_D**-0.5)

            fn = torch.compile(attn, backend=_declining_backend(seen), fullgraph=True, dynamic=True)
            out = fn(*dev, _block_mask(mask, 2, 1024))
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("symbolic", True) in seen, seen
    sinks_seen = [x for x in seen if x[0] == "sinks"]
    assert sinks_seen and all(x == ("sinks", False) for x in sinks_seen), seen
    assert [x for x in seen if x[0] == "route"] == [("route", False)] * 2, seen
    assert counters["neuron"]["flex_sinks"] == 0
    if case == "sinks":
        keep = _sinks_dense("window", doc)
        ref_out, ref_grads, lse = _sinks_reference(q, k, v, sinks, keep, grad_out)
        floor = (ref_out.to(torch.bfloat16).float() - ref_out).abs().max().item()
        assert (out.float().cpu() - ref_out).abs().max().item() <= max(3 * floor, 2e-3)
        for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=False):
            assert _sinks_rel(g, r) < 1e-2, name
        err = (grads[3].float().cpu() - ref_grads[3]).abs()
        assert (err <= _sinks_grad_bound(ref_out, lse, sinks, grad_out)).all(), err
    else:
        ref_out, _, ref_grads = _reference(q, k, v, _dense(mask, 2, 1024), grad_out)
        _assert_close(out, None, grads, ref_out, None, ref_grads)


@pytest.mark.parametrize("n_counts", [1, 2])
@pytest.mark.parametrize("block_sizes", [(128, 128), (128, 256)])
def test_causal_blockmask_check(n_counts, block_sizes):
    """The exactly-causal BlockMask check, with one or two count tensors and equal or unequal block
    sizes (the generic check), accepts the causal counts and refuses others."""
    b, t = 2, 1024
    qb, kvb = block_sizes
    rows = torch.arange(t // qb)
    live = (rows * qb + qb - 1) // kvb + 1
    full = (rows * qb + 1) // kvb
    if n_counts == 1:
        good = (live.view(1, 1, -1).expand(b, 1, -1).int(),)
    else:
        good = tuple(x.view(1, 1, -1).expand(b, 1, -1).int() for x in (live - full, full))
    bad = (good[0] + 1, *good[1:])
    for counts, want in ((good, True), (bad, False)):
        dev = tuple(c.contiguous().to("neuron") for c in counts)
        _, valid = route._route(route.CAUSAL, (), dev, block_sizes, b, t, 0)
        assert bool(valid.cpu()) is want, (counts, want)


def test_small_window_blockmask_check_one_count():
    """The small-window BlockMask check with one count tensor (partial and full blocks together)."""
    b, t = 2, 1024
    bm = _block_mask(_tt_sliding_window(128), b, t)
    two = (bm.kv_num_blocks, bm.full_kv_num_blocks)
    one = (bm.kv_num_blocks + bm.full_kv_num_blocks,)
    for counts, want in ((two, True), (one, True), ((one[0] + 1,), False)):
        _, valid = route._small_route(route.ROWS, (), counts, (128, 128), b, t, 128)
        assert bool(valid.cpu()) is want, want


@torch.compile(backend="neuron", fullgraph=True)
def _attn_lse_loss(q, k, v, block_mask):
    out, aux = flex_attention(
        q, k, v, block_mask=block_mask, enable_gqa=True, return_aux=AuxRequest(lse=True)
    )
    return out, aux.lse


def test_causal_lse_gradient_one_key_head_matches_cpu():
    """One key head and batch 1: the causal lse-gradient backward on the varlen kernels."""
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 4, 1024, 64, generator=gen).bfloat16()
    k, v = (torch.randn(1, 1, 1024, 64, generator=gen).bfloat16() for _ in range(2))
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as results:
        out, lse = _attn_lse_loss(*dev, _block_mask(_tt_causal, 1, 1024))
        grads = torch.autograd.grad(out.float().sum() + lse.sum(), dev)
    assert ("bwd", True) in results, results
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * 64**-0.5
    scores = scores.masked_fill(~_dense(_tt_causal, 1, 1024), float("-inf"))
    loss = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)).sum()
    loss = loss + torch.logsumexp(scores, -1).sum()
    for g, r in zip(grads, torch.autograd.grad(loss, (qf, kf, vf)), strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=3e-2, atol=3e-2)


def test_causal_lse_gradient_with_another_block_mask_gives_nan():
    bm = _block_mask(_prefix_lm, 1, 1024)
    bm.mask_mod = _tt_causal
    q, k, v, _ = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as results:
        out, lse = _attn_lse_loss(*dev, bm)
        grads = torch.autograd.grad(out.float().sum() + lse.sum(), dev)
    assert ("bwd", True) in results, results
    assert out.cpu().isnan().all() and lse.cpu().isnan().all()
    assert all(g.cpu().isnan().all() for g in grads)


def test_mla_documents_one_head_matches_cpu():
    """batch * key heads odd: the packed nkilib flash backward runs without a grid."""
    gen = torch.Generator().manual_seed(4)
    q, k = (torch.randn(1, 1, 1024, 192, generator=gen).bfloat16() for _ in range(2))
    v = torch.randn(1, 1, 1024, 128, generator=gen).bfloat16()
    grad_out = (torch.randn(1, 1, 1024, 128, generator=gen) * 0.1).bfloat16()
    doc = torch.cumsum((_positions([[300, 1, 200, 523]]) == 0).int(), dim=1) - 1
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    bm = _block_mask(_doc_ids_mask(doc.to("neuron")), 1, 1024)
    with routed() as results:
        out = _attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(_doc_ids_mask(doc), 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


def _chunked_reference(q, k, v, grad_out, lens, chunk=512):
    """CPU fp32 document-causal gradients of (1, H, T, d) inputs, chunked per document."""
    q, k, v, go = (t[0].float() for t in (q, k, v, grad_out))
    rep = q.shape[0] // k.shape[0]
    scale = q.shape[-1] ** -0.5
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    s0 = 0
    for n in lens:
        kd = k[:, s0 : s0 + n].repeat_interleave(rep, 0)
        vd = v[:, s0 : s0 + n].repeat_interleave(rep, 0)
        for m0 in range(0, n, chunk):
            m1 = min(n, m0 + chunk)
            rows = slice(s0 + m0, s0 + m1)
            qc, gc = q[:, rows], go[:, rows]
            s = (qc @ kd[:, :m1].transpose(-1, -2)) * scale
            drop = torch.arange(m0, m1)[:, None] < torch.arange(m1)[None, :]
            p = torch.softmax(s.masked_fill(drop, float("-inf")), -1)
            o = p @ vd[:, :m1]
            ds = p * (gc @ vd[:, :m1].transpose(-1, -2) - (gc * o).sum(-1, keepdim=True))
            dq[:, rows] = ds @ kd[:, :m1] * scale
            keys = slice(s0, s0 + m1)
            dk[:, keys] += (ds.transpose(-1, -2) @ qc * scale).unflatten(0, (-1, rep)).sum(1)
            dv[:, keys] += (p.transpose(-1, -2) @ gc).unflatten(0, (-1, rep)).sum(1)
        s0 += n
    return dq, dk, dv


def _chunked_forward(q, k, v, lens, chunk=512):
    """CPU fp32 document-causal output of (H, T, d) inputs, chunked per document."""
    rep = q.shape[0] // k.shape[0]
    out = torch.empty(q.shape[0], q.shape[1], v.shape[-1])
    s0 = 0
    for n in lens:
        kd, vd = (t[:, s0 : s0 + n].repeat_interleave(rep, 0) for t in (k, v))
        for m0 in range(0, n, chunk):
            m1 = min(n, m0 + chunk)
            s = (q[:, s0 + m0 : s0 + m1] @ kd[:, :m1].transpose(-1, -2)) * q.shape[-1] ** -0.5
            drop = torch.arange(m0, m1)[:, None] < torch.arange(m1)[None, :]
            p = torch.softmax(s.masked_fill(drop, float("-inf")), -1)
            out[:, s0 + m0 : s0 + m1] = p @ vd[:, :m1]
        s0 += n
    return out


def _block_errors(g, r, block=512):
    g = g[0].float().cpu()
    return [
        ((g[:, i : i + block] - r[:, i : i + block]).norm() / r[:, i : i + block].norm()).item()
        for i in range(0, r.shape[1], block)
    ]


_TINY = [1 + (i * 37) % 100 for i in range(400)]


@pytest.mark.slow
@pytest.mark.parametrize(
    "lens, d",
    [
        ([16354, 16585, 16420, 16177], 64),
        ([16354, 16585, 16420, 16177], 128),
        ([8161, 8299, 8243, 8065], 64),
        ([*_TINY[:200], 11334, 11334, *_TINY[200:], 11334, 11334], 64),
    ],
    ids=["t65536-d64", "t65536-d128", "t32768-d64", "t65536-tiny-d64"],
)
def test_long_documents_backward_matches_cpu_per_key_block(lens, d):
    # The last document ends in a partial key block, the last row of the merge table.
    total = sum(lens)
    gen = torch.Generator().manual_seed(11)
    q = torch.randn(1, 16, total, d, generator=gen).bfloat16()
    k = torch.randn(1, 4, total, d, generator=gen).bfloat16()
    v = torch.randn(1, 4, total, d, generator=gen).bfloat16()
    grad_out = torch.randn(1, 16, total, d, generator=gen).bfloat16()
    ids = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens)).view(1, total)
    bm = create_block_mask(_doc_ids_mask(ids), 1, None, total, total, device="cpu", BLOCK_SIZE=128)
    bm = bm.to("neuron")
    bm.mask_mod = _doc_ids_mask(ids.to("neuron"))
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    with routed() as results:
        out = _attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    ref = _chunked_reference(q, k, v, grad_out, lens)
    dq = grads[0][0].float().cpu()
    assert ((dq - ref[0]).norm() / ref[0].norm()).item() < 2e-2
    for name, g, r in (("dk", grads[1], ref[1]), ("dv", grads[2], ref[2])):
        errs = _block_errors(g, r)
        worst = max(range(len(errs)), key=errs.__getitem__)
        assert errs[worst] < 2e-2, (name, worst * 512, errs[worst])


@pytest.mark.slow
def test_long_mla_documents_match_cpu_per_key_block():
    # The packed path gets each token's document start from cu_seqlens in the graph.
    from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

    lens = [9000, 6460, 3579, 5797, 4000, 3932]
    total = sum(lens)
    gen = torch.Generator().manual_seed(13)
    q, k = (torch.randn(1, 4, total, 192, generator=gen).bfloat16() for _ in range(2))
    v = torch.randn(1, 4, total, 128, generator=gen).bfloat16()
    grad_out = torch.randn(1, 4, total, 128, generator=gen).bfloat16()
    ids = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens)).view(1, total)
    bm = create_block_mask(_doc_ids_mask(ids), 1, None, total, total, device="cpu", BLOCK_SIZE=128)
    bm = bm.to("neuron")
    bm.mask_mod = _doc_ids_mask(ids.to("neuron"))
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    calls = []
    bounds = route._packed_bounds

    def count(*a, **kw):
        calls.append(1)
        return bounds(*a, **kw)

    torch._dynamo.reset()
    try:
        with routed() as results, patch.object(route, "_packed_bounds", count):
            out = _attn(*dev, bm)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert calls, calls
    ref = _chunked_forward(*(t[0].float() for t in (q, k, v)), lens)
    ref_grads = _chunked_reference(q, k, v, grad_out, lens)
    for name, g, r in (("out", out, ref), *zip(("dq", "dk", "dv"), grads, ref_grads, strict=True)):
        errs = _block_errors(g, r)
        worst = max(range(len(errs)), key=errs.__getitem__)
        assert errs[worst] < 2e-2, (name, worst * 512, errs[worst])


@pytest.mark.slow
@pytest.mark.parametrize(
    "lens",
    [[30708, 30790, 30935, 30447], [38700, 13460, 3579, 9797]],
    ids=["t122880", "t65536-uneven"],
)
def test_long_documents_forward_matches_cpu(lens):
    # The route builds cu_seqlens in the graph, from up to capacity(total) - 1 documents.
    d = 64
    total = sum(lens)
    gen = torch.Generator().manual_seed(12)
    q = torch.randn(1, 16, total, d, generator=gen).bfloat16()
    k = torch.randn(1, 2, total, d, generator=gen).bfloat16()
    v = torch.randn(1, 2, total, d, generator=gen).bfloat16()
    ids = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens)).view(1, total)
    bm = create_block_mask(_doc_ids_mask(ids), 1, None, total, total, device="cpu", BLOCK_SIZE=128)
    bm = bm.to("neuron")
    bm.mask_mod = _doc_ids_mask(ids.to("neuron"))
    torch._dynamo.reset()
    with routed() as results, torch.no_grad():
        out = _attn(*(t.to("neuron") for t in (q, k, v)), bm)[0].float().cpu()
    assert ("fwd", True) in results, results
    ref = _chunked_forward(*(t[0].float() for t in (q, k, v)), lens)
    errs = _block_errors(out[None], ref)
    worst = max(range(len(errs)), key=errs.__getitem__)
    assert errs[worst] < 2e-2, (worst * 512, errs[worst])


@pytest.mark.slow
@pytest.mark.parametrize(
    "lens",
    [
        [[9000, 4000, 3384], [16384], [1, 8191, 8192], [5000, 6000, 5384]],
        [[20000, 12768], [3000, 29768]],
    ],
    ids=["b4-t16384", "b2-t32768"],
)
def test_long_doc_end_mask_forward_matches_cpu(lens):
    # The batched TorchTitan form gives each key's document end, and the route counts the starts.
    batch, seq_len = len(lens), sum(lens[0])
    gen = torch.Generator().manual_seed(14)
    q = torch.randn(batch, 16, seq_len, 64, generator=gen).bfloat16()
    k = torch.randn(batch, 2, seq_len, 64, generator=gen).bfloat16()
    v = torch.randn(batch, 2, seq_len, 64, generator=gen).bfloat16()
    pos = _positions(lens)
    mask_cpu, mask_dev = _tt_mask("tt_packed", pos), _tt_mask("tt_packed", pos.to("neuron"))
    bm = create_block_mask(mask_cpu, batch, None, seq_len, seq_len, device="cpu", BLOCK_SIZE=128)
    bm = bm.to("neuron")
    bm.mask_mod = mask_dev
    torch._dynamo.reset()
    with routed() as results, torch.no_grad():
        out = _attn(*(t.to("neuron") for t in (q, k, v)), bm).float().cpu()
    assert ("fwd", True) in results, results
    for b in range(batch):
        ref = _chunked_forward(q[b].float(), k[b].float(), v[b].float(), lens[b])
        errs = _block_errors(out[b : b + 1], ref)
        worst = max(range(len(errs)), key=errs.__getitem__)
        assert errs[worst] < 2e-2, (b, worst * 512, errs[worst])


@pytest.mark.slow
def test_causal_at_the_varlen_length_matches_cpu_per_key_block():
    seq_len = route.CAUSAL_VARLEN_MIN_SEQ
    gen = torch.Generator().manual_seed(15)
    q = torch.randn(2, 16, seq_len, 128, generator=gen).bfloat16()
    k, v = (torch.randn(2, 4, seq_len, 128, generator=gen).bfloat16() for _ in range(2))
    grad_out = torch.randn(2, 16, seq_len, 128, generator=gen).bfloat16()
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    try:
        with routed() as results, _varlen_calls() as calls:
            out = _attn(*dev, _block_mask(_tt_causal, 2, seq_len))
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert {"fwd", "bwd"} <= set(calls), calls
    for b in range(2):
        row = [t[b : b + 1] for t in (q, k, v, grad_out)]
        ref = _chunked_forward(*(t[0].float() for t in row[:3]), [seq_len])
        ref_grads = _chunked_reference(*row, [seq_len])
        got = (out[b : b + 1], *(g[b : b + 1] for g in grads))
        for name, g, r in zip(("out", "dq", "dk", "dv"), got, (ref, *ref_grads), strict=True):
            errs = _block_errors(g, r)
            worst = max(range(len(errs)), key=errs.__getitem__)
            assert errs[worst] < 2e-2, (b, name, worst * 512, errs[worst])


# Masks without the causal term on the varlen kernels: every pair (noop_mask) as one sequence per
# row, and every pair inside a document.


@pytest.fixture
def full_on_varlen(monkeypatch):
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 0)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len, varlen", [(512, False), (1024, True)], ids=["below", "at"])
def test_full_mask_varlen_length_gate(monkeypatch, seq_len, varlen, batch):
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 1024)
    torch._dynamo.reset()
    try:
        with _varlen_calls() as calls, _sdpa_calls() as sdpa:
            results, *vals = _run(noop_mask, noop_mask, batch, seq_len)
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert set(calls) == ({"fwd", "bwd"} if varlen else set()), calls
    assert bool(sdpa) is not varlen, sdpa
    _assert_close(*vals)


def _not_causal_doc_ids_mask(doc_ids):
    def mask_mod(b, h, q_idx, kv_idx):
        return doc_ids[b, q_idx] == doc_ids[b, kv_idx]

    return mask_mod


def _doc_ids(lens_per_batch):
    rows = [
        torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(lens)])
        for lens in lens_per_batch
    ]
    return torch.stack(rows)


def _kernel_branches(lens):
    """The non-causal step tables that one call over ``lens`` fills, built on the CPU.

    The route builds the same tables on the device from the same cu_seqlens, so a test that
    routes this packing runs every branch in the returned set.
    """
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as vp

    lnc = int(torch_neuronx.utils.get_logical_neuron_cores())
    total = sum(lens)
    cu = vp._pad_cu(torch.tensor([0, *lens]).cumsum(0).to(torch.int32), total, True)
    n = vp.build_forward_tables(cu, total, False, vp.lanes(_HQ, lnc))[-1]
    p = vp.steps_per_iter_backward(_HQ, _HKV, _D, lnc)
    counts = vp._b4_build_schedule4(
        cu, max(total, vp._KB), False, p, vp._p_wide(_HQ, lnc), vp._P_SHORT, vp._BWD_P_MID
    )[1]
    filled = {
        "fwd-section": n[0, 0],
        "fwd-plain": n[0, 1],
        "fwd-lanes": n[0, 2],
        "bwd-wide-edge": counts[2],
        "bwd-wide-full": counts[5],
        "bwd-narrow": counts[8],
        "bwd-short": counts[11],
    }
    return {name for name, c in filled.items() if int(c) > 0}


def _assert_close_per_block(out, lse, grads, ref_out, ref_lse, ref_grads, block=512):
    """Rel L2 of each block of 512 query rows (out, dq) or keys (dk, dv) against CPU fp32."""
    for name, g, r in (
        ("out", out, ref_out),
        *zip(("dq", "dk", "dv"), grads, ref_grads, strict=True),
    ):
        g = g.detach().cpu().float()
        assert torch.isfinite(g).all(), name
        for i in range(0, r.shape[2], block):
            rb = r[:, :, i : i + block]
            err = ((g[:, :, i : i + block] - rb).norm() / rb.norm()).item()
            assert err < 2e-2, (name, i, err)
    if lse is not None:
        torch.testing.assert_close(lse.cpu().float(), ref_lse, rtol=1e-3, atol=1e-3)


@pytest.mark.usefixtures("full_on_varlen")
@pytest.mark.parametrize(
    "seq_len, batch, branches",
    [
        (128, 1, {"fwd-lanes", "bwd-short"}),
        (256, 2, {"fwd-lanes", "bwd-wide-edge"}),
        (384, 1, {"fwd-lanes", "bwd-wide-edge"}),
        (512, 1, {"fwd-plain", "bwd-wide-full"}),
        (1152, 2, {"fwd-plain", "fwd-lanes", "bwd-wide-edge", "bwd-wide-full"}),
        (2048, 1, {"fwd-plain", "bwd-wide-full"}),
        (2560, 1, {"fwd-section", "bwd-wide-full"}),
        (4096, 1, {"fwd-section", "bwd-wide-full"}),
    ],
)
def test_full_mask_on_varlen_matches_cpu_per_block(seq_len, batch, branches):
    assert branches <= _kernel_branches([seq_len] * batch)
    torch._dynamo.reset()
    with _varlen_calls() as calls:
        results, *vals = _run(noop_mask, noop_mask, batch, seq_len)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert "fwd" in calls and "bwd" in calls, calls
    _assert_close_per_block(*vals)


_DOC_LENS = [[1, 127, 128, 200, 256, 300, 512, 1152, 2049, 139]]
_DOC_BRANCHES = {
    "fwd-section",
    "fwd-plain",
    "fwd-lanes",
    "bwd-wide-edge",
    "bwd-wide-full",
    "bwd-narrow",
    "bwd-short",
}


@pytest.mark.parametrize("lens", [_DOC_LENS, _LENS_2], ids=["every-branch", "batch2"])
def test_non_causal_documents_route_and_match_cpu_per_block(lens):
    if lens is _DOC_LENS:
        assert _kernel_branches(lens[0]) == _DOC_BRANCHES
    doc = _doc_ids(lens)
    mask_cpu, mask_dev = _not_causal_doc_ids_mask(doc), _not_causal_doc_ids_mask(doc.to("neuron"))
    results, *vals = _run(mask_cpu, mask_dev, len(lens), sum(lens[0]))
    assert ("fwd", True) in results and ("bwd", True) in results, results
    _assert_close_per_block(*vals)


@torch.compile(backend="neuron", fullgraph=True)
def _attn_no_block_mask(q, k, v):
    return flex_attention(q, k, v, enable_gqa=True, return_aux=AuxRequest(lse=True))


@pytest.mark.parametrize("varlen", [False, True], ids=["sdpa", "varlen"])
def test_full_mask_without_a_block_mask_routes(monkeypatch, varlen):
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 0 if varlen else 1 << 30)
    q, k, v, grad_out = _inputs(2, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    try:
        with routed() as results, _varlen_calls() as calls:
            out, aux = _attn_no_block_mask(*dev)
            grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    # The sdpa backward takes no lse gradient, so the backward runs on the varlen kernels in both.
    assert ("fwd" in calls) is varlen and "bwd" in calls, calls
    ref = _reference(q, k, v, _dense(noop_mask, 2, 1024), grad_out)
    _assert_close_per_block(out, aux.lse, grads, *ref)


@pytest.mark.usefixtures("full_on_varlen")
@pytest.mark.parametrize("kind", ["noop", "doc_ids"])
def test_non_causal_mask_with_a_causal_block_mask_gives_nan(kind):
    doc = _doc_ids(_LENS_1).to("neuron")
    mask = noop_mask if kind == "noop" else _not_causal_doc_ids_mask(doc)
    bm = _block_mask(_tt_causal if kind == "noop" else _doc_ids_mask(doc), 1, 1024)
    bm.mask_mod = mask
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    torch._dynamo.reset()
    with routed() as results, torch.no_grad():
        out = _attn(q, k, v, bm)
    assert ("fwd", True) in results, results
    assert out.cpu().isnan().all()


def test_non_causal_documents_above_capacity_give_nan():
    lens = [[1024 - 16 * 31] + [16] * 31]
    doc = _doc_ids(lens)
    results, out, _, grads, *_ = _run(
        _not_causal_doc_ids_mask(doc),
        _not_causal_doc_ids_mask(doc.to("neuron")),
        1,
        1024,
        check_lse=False,
    )
    assert ("fwd", True) in results and ("bwd", True) in results, results
    assert out.cpu().isnan().all() and all(g.cpu().isnan().all() for g in grads)


@pytest.mark.usefixtures("full_on_varlen")
@pytest.mark.parametrize("kind", ["noop", "doc_ids"])
def test_non_causal_lse_gradient_routes(kind):
    doc = _doc_ids(_LENS_1)
    mask_cpu = noop_mask if kind == "noop" else _not_causal_doc_ids_mask(doc)
    mask_dev = noop_mask if kind == "noop" else _not_causal_doc_ids_mask(doc.to("neuron"))
    q, k, v, _ = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    torch._dynamo.reset()
    with routed() as results:
        out, aux = _attn_lse(*dev, _block_mask(mask_dev, 1, 1024))
        grads = torch.autograd.grad(out.float().sum() + aux.lse.sin().sum(), dev)
    assert ("fwd", True) in results and ("bwd", True) in results, results
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    scores = (qf @ kf.repeat_interleave(4, 1).transpose(-1, -2)) * _D**-0.5
    scores = scores.masked_fill(~_dense(mask_cpu, 1, 1024), float("-inf"))
    lse = torch.logsumexp(scores, -1)
    loss = (torch.softmax(scores, -1) @ vf.repeat_interleave(4, 1)).sum() + lse.sin().sum()
    for g, r in zip(grads, torch.autograd.grad(loss, (qf, kf, vf)), strict=True):
        torch.testing.assert_close(g.cpu().float(), r, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("kind", ["noop", "doc_ids"])
@pytest.mark.parametrize("lens", [_LENS_1, _LENS_2], ids=["batch1", "batch2"])
def test_eager_non_causal_masks_route_and_match_cpu(kind, lens):
    doc = _doc_ids(lens)
    if kind == "noop":
        masks = (noop_mask, noop_mask)
    else:
        masks = (_not_causal_doc_ids_mask(doc), _not_causal_doc_ids_mask(doc.to("neuron")))
    results, *vals = _eager_run(*masks, len(lens), 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    _assert_close_per_block(*vals)


def test_eager_full_mask_without_a_block_mask_routes():
    q, k, v, grad_out = _inputs(1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with eager_routed() as results:
        out, aux = flex_attention(*dev, enable_gqa=True, return_aux=AuxRequest(lse=True))
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert results == [("fwd", True), ("bwd", True)], results
    ref = _reference(q, k, v, _dense(noop_mask, 1, 1024), grad_out)
    _assert_close_per_block(out, aux.lse, grads, *ref)


@pytest.mark.slow
@pytest.mark.parametrize("seq_len", [4096, 8192], ids=["sdpa", "varlen"])
def test_full_mask_default_length_gate(seq_len):
    assert route.FULL_VARLEN_MIN_SEQ == 8192
    torch._dynamo.reset()
    try:
        with _varlen_calls() as calls, _sdpa_calls() as sdpa:
            results, *vals = _run(noop_mask, noop_mask, 1, seq_len)
    finally:
        torch._dynamo.reset()
    assert ("fwd", True) in results and ("bwd", True) in results, results
    varlen = seq_len >= 8192
    assert set(calls) == ({"fwd", "bwd"} if varlen else set()), calls
    assert bool(sdpa) is not varlen, sdpa
    _assert_close_per_block(*vals)


def _doc_ends(lens):
    end = torch.empty(len(lens), sum(lens[0]), dtype=torch.int32)
    for i, row in enumerate(lens):
        s = 0
        for n in row:
            end[i, s : s + n] = s + n - 1
            s += n
    return end


@pytest.mark.parametrize(
    "lens",
    [
        [[9000, 4000, 3384], [16384], [1, 8191, 8192], [5000, 6000, 5384]],
        [[9000, 4000, 3512], [16512], [1, 8191, 8320], [5000, 6000, 5512]],
        [[20000, 12768], [3000, 29768]],
        [[1, 30000, 35535]],
    ],
    ids=["b4-t16384", "b4-t16512", "b2-t32768", "b1-t65536"],
)
def test_compiled_doc_end_metadata_matches_cpu(lens):
    # The document count runs in one compiled graph with the BlockMask check.
    batch, seq_len = len(lens), sum(lens[0])
    end = _doc_ends(lens)
    mask = _tt_mask("tt_packed", _positions(lens))
    bm = create_block_mask(mask, batch, None, seq_len, seq_len, device="cpu", BLOCK_SIZE=128)
    counts = (bm.kv_num_blocks, bm.full_kv_num_blocks)
    kw = {"kind": route.DOC_END, "n_counts": 2, "block_sizes": (128, 128), "b": batch, "t": seq_len}

    def meta(c0, c1, e):
        return route.metadata(c0, c1, e, **kw)

    ref_cu, ref_valid = meta(*counts, end)
    assert ref_valid
    torch._dynamo.reset()
    cu, valid = torch.compile(meta, backend="neuron", fullgraph=True)(
        *(t.to("neuron") for t in (*counts, end))
    )
    torch.testing.assert_close(cu.cpu(), ref_cu, rtol=0, atol=0)
    assert valid.item()


# Compiled graphs of one flex_attention call run on the eager kernels.


def _compiled_eager_run(mask_cpu, mask_dev, batch, seq_len, d_v=_D, d_qk=_D, heads=(_HQ, _HKV)):
    gen = torch.Generator().manual_seed(0)
    hq, hkv = heads
    q = torch.randn(batch, hq, seq_len, d_qk, generator=gen).bfloat16()
    k = torch.randn(batch, hkv, seq_len, d_qk, generator=gen).bfloat16()
    v = torch.randn(batch, hkv, seq_len, d_v, generator=gen).bfloat16()
    grad_out = (torch.randn(batch, hq, seq_len, d_v, generator=gen) * 0.1).bfloat16()
    # Rows of (B, T, H, d), as a model's projections give them.
    dev = [t.transpose(1, 2).contiguous().to("neuron").transpose(1, 2) for t in (q, k, v)]
    dev = [t.requires_grad_() for t in dev]
    bm = _block_mask(mask_dev, batch, seq_len)
    with routed() as compiled, eager_routed() as eager:
        out = _attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, batch, seq_len), grad_out)
    return compiled, eager, dev, out, grads, ref_out, ref_grads


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("kind", ["tt_packed", "tt_document", "doc_ids"])
@pytest.mark.parametrize("lens", [_LENS_1, _LENS_2], ids=["batch1", "batch2"])
def test_compiled_document_call_runs_on_the_eager_kernels(eager_graphs, kind, lens):
    compiled, eager, dev, out, grads, ref_out, ref_grads = _compiled_eager_run(
        *_eager_masks(kind, lens), len(lens), 1024
    )
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    assert out.stride() == dev[0].stride()
    assert [g.stride() for g in grads] == [t.stride() for t in dev]
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len, varlen", _FULL_GATE, ids=["below", "at", "above"])
def test_compiled_full_mask_call_varlen_length_gate(
    eager_graphs, monkeypatch, seq_len, varlen, batch
):
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 1024)
    monkeypatch.setattr(route, "FULL_EAGER_MIN_SEQ", 0)
    with _varlen_calls() as calls, _sdpa_calls() as sdpa:
        compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
            noop_mask, noop_mask, batch, seq_len
        )
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    assert calls == (["fwd", "bwd"] if varlen else []), calls
    assert sdpa == ([] if varlen else [("fwd", False), ("bwd", False)]), sdpa
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
def test_compiled_full_mask_call_keeps_the_sdpa_forward_the_varlen_forward_declines(
    eager_graphs, monkeypatch
):
    # 8 query heads per core at LNC 2 with head dim 64: the varlen forward declines, its backward
    # takes the shape.
    if int(torch_neuronx.utils.get_logical_neuron_cores()) != 2:
        pytest.skip("the shape is for LNC 2")
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 1024)
    monkeypatch.setattr(route, "FULL_EAGER_MIN_SEQ", 0)
    with _varlen_calls() as calls, _sdpa_calls() as sdpa:
        compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
            noop_mask, noop_mask, 2, 1024, d_v=64, d_qk=64, heads=(16, 16)
        )
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    assert sdpa == [("fwd", False)] and calls == ["bwd"], (sdpa, calls)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@pytest.mark.parametrize("seq_len", [1024, 2048], ids=["s1024", "s2048"])
def test_short_compiled_full_mask_call_compiles_on_the_sdpa(eager_graphs, seq_len):
    # Below FULL_EAGER_MIN_SEQ tokens per row, the graph compiles with the sdpa route.
    assert route.FULL_EAGER_MIN_SEQ == 4096
    with _sdpa_calls() as sdpa:
        compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
            noop_mask, noop_mask, 1, seq_len
        )
    assert eager == [], eager
    assert compiled == [("fwd", True), ("bwd", True)], compiled
    assert sdpa == [("fwd", False), ("bwd", False)], sdpa
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
@pytest.mark.slow
@pytest.mark.parametrize("seq_len", [4096, 8192], ids=["sdpa", "varlen"])
def test_compiled_full_mask_call_default_length_gate(eager_graphs, seq_len):
    assert route.FULL_VARLEN_MIN_SEQ == 8192
    with _varlen_calls() as calls, _sdpa_calls() as sdpa:
        compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
            noop_mask, noop_mask, 1, seq_len
        )
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    varlen = seq_len >= 8192
    assert calls == (["fwd", "bwd"] if varlen else []), calls
    assert sdpa == ([] if varlen else [("fwd", False), ("bwd", False)]), sdpa
    _assert_close_per_block(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
def test_compiled_mla_document_call_runs_on_the_eager_packed_kernels(eager_graphs):
    compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
        *_eager_masks("tt_packed", _LENS_2), 2, 1024, d_v=128, d_qk=192, heads=(4, 4)
    )
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
def test_compiled_calls_share_one_document_and_table_build(eager_graphs, monkeypatch):
    monkeypatch.setattr(route, "_DOCUMENTS", type(route._DOCUMENTS)())
    monkeypatch.setattr(route.plan, "_TABLE_CACHE", type(route.plan._TABLE_CACHE)())
    monkeypatch.setattr(route.plan, "_BWD_TABLE_CACHE", type(route.plan._BWD_TABLE_CACHE)())
    builds = []
    run = route.plan._run

    def count(kernel, *args):
        if kernel is route._prep_kernel():
            builds.append("documents")
        if kernel in (route.plan._forward_tables_kernel(), route.plan._backward_tables_kernel()):
            builds.append("tables")
        return run(kernel, *args)

    monkeypatch.setattr(route.plan, "_run", count)
    pos = _positions(_LENS_1).to("neuron")
    bm = _block_mask(_tt_mask("tt_packed", pos), 1, 1024)
    q, k, v, _ = (t.to("neuron").requires_grad_() for t in _inputs(1, 1024))
    with routed() as compiled, eager_routed() as eager:
        for _ in range(3):
            _attn(q, k, v, bm).sum().backward()
    assert compiled == [] and eager == [("fwd", True), ("bwd", True)] * 3, (compiled, eager)
    assert builds == ["documents", "tables", "tables"], builds


@_SKIP_RELEASE_PATHS
def test_compiled_call_over_the_capacity_runs_the_default_path(eager_graphs, monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY", "4")
    lens = [[1024 - 16 * 4] + [16] * 4]
    compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
        *_eager_masks("tt_packed", lens), 1, 1024
    )
    assert compiled == [] and eager == [("fwd", False), ("bwd", False)], (compiled, eager)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_SKIP_RELEASE_PATHS
def test_compiled_eager_call_rejects_a_mask_changed_before_the_backward(eager_graphs):
    pos = _positions(_LENS_1).to("neuron")
    bm = _block_mask(_tt_mask("tt_packed", pos), 1, 1024)
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(1, 1024))
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    with eager_routed() as eager:
        out = _attn(q, k, v, bm)
    assert eager[:1] == [("fwd", True)], eager
    bm.kv_num_blocks.add_(0)
    with pytest.raises(RuntimeError, match="changed in place between the forward and the backward"):
        torch.autograd.grad(out, (q, k, v), grad_out)


def test_eager_graph_declines_symbolic_shapes(eager_graphs):
    pos = _positions(_LENS_1).to("neuron")
    bm = _block_mask(_tt_mask("tt_packed", pos), 1, 1024)
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    runners = []

    def backend(gm, example_inputs):
        runners.append(route.eager_graph(gm))
        return gm.forward

    def attn(q, k, v, block_mask):
        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)

    fn = torch.compile(attn, backend=backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        fn(q, k, v, bm)
    assert runners == [None], runners


def test_compiled_lse_and_window_calls_keep_the_route_pass(eager_graphs):
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    window = and_masks(_tt_causal, _tt_sliding_window(256))
    with routed() as compiled, eager_routed() as eager, torch.no_grad():
        _attn_lse(q, k, v, _block_mask(mask_dev, 1, 1024))
        _attn(q, k, v, _block_mask(window, 1, 1024))
    assert compiled == [("fwd", True), ("fwd", True)] and eager == [], (compiled, eager)


@_SKIP_RELEASE_PATHS
def test_compiled_call_under_selective_checkpointing(eager_graphs, monkeypatch):
    # The first call builds the mask's documents and tables and the recomputed forward does not,
    # so the runner's ops must stay out of the checkpoint's op-ordered cache of saved outputs.
    from functools import partial

    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    monkeypatch.setattr(route, "_DOCUMENTS", type(route._DOCUMENTS)())
    monkeypatch.setattr(route.plan, "_TABLE_CACHE", type(route.plan._TABLE_CACHE)())
    monkeypatch.setattr(route.plan, "_BWD_TABLE_CACHE", type(route.plan._BWD_TABLE_CACHE)())
    q, k, v, grad_out = _inputs(1, 1024)
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    bm = _block_mask(mask_dev, 1, 1024)

    def save_all(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE

    def layer(q, k, v):
        out = _attn(q * 1.0, k * 1.0, v * 1.0, bm)
        return (out * 2.0).sum(dim=-1, keepdim=True) * out

    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as compiled, eager_routed() as eager:
        out = checkpoint(
            layer,
            *dev,
            use_reentrant=False,
            context_fn=partial(create_selective_checkpoint_contexts, save_all),
        )
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert compiled == [] and ("bwd", True) in eager, (compiled, eager)
    ref = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    ref_out = layer(*ref)
    ref_grads = torch.autograd.grad(ref_out, ref, grad_out.to("neuron"))
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), rtol=0, atol=0)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g.cpu(), r.cpu(), rtol=0, atol=0)


def _sac_layer_run(policy, monkeypatch):
    from functools import partial

    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    monkeypatch.setattr(route, "_DOCUMENTS", type(route._DOCUMENTS)())
    monkeypatch.setattr(route.plan, "_TABLE_CACHE", type(route.plan._TABLE_CACHE)())
    monkeypatch.setattr(route.plan, "_BWD_TABLE_CACHE", type(route.plan._BWD_TABLE_CACHE)())
    q, k, v, grad_out = _inputs(1, 1024)
    _, mask_dev = _eager_masks("tt_packed", _LENS_1)
    bm = _block_mask(mask_dev, 1, 1024)

    def layer(q, k, v):
        out = _attn(q * 1.0, k * 1.0, v * 1.0, bm)
        return (out * 2.0).sum(dim=-1, keepdim=True) * out

    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as compiled, eager_routed() as eager:
        out = checkpoint(
            layer,
            *dev,
            use_reentrant=False,
            context_fn=partial(create_selective_checkpoint_contexts, policy),
        )
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    ref = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    ref_out = layer(*ref)
    ref_grads = torch.autograd.grad(ref_out, ref, grad_out.to("neuron"))
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), rtol=0, atol=0)
    for g, r in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(g.cpu(), r.cpu(), rtol=0, atol=0)
    return compiled, eager


@_SKIP_RELEASE_PATHS
@pytest.mark.parametrize("saved", [True, False], ids=["save_attention", "recompute_attention"])
def test_compiled_call_under_selective_checkpointing_follows_the_policy(
    eager_graphs, monkeypatch, saved
):
    # The checkpoint sees the call as one flex_attention op: a policy that saves it runs the
    # forward kernels once, and one that recomputes it runs them again in the backward.
    from torch.utils.checkpoint import CheckpointPolicy

    seen = []

    def policy(ctx, op, *args, **kwargs):
        if op is flex_attention_op:
            seen.append(ctx.is_recompute)
            return CheckpointPolicy.MUST_SAVE if saved else CheckpointPolicy.PREFER_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    compiled, eager = _sac_layer_run(policy, monkeypatch)
    assert compiled == [], compiled
    forwards = [ran for kind, ran in eager if kind == "fwd"]
    assert forwards == ([True] if saved else [True, True]), eager
    assert ("bwd", True) in eager, eager
    assert seen[0] is False, seen


@_SKIP_RELEASE_PATHS
def test_compiled_call_under_another_dispatch_mode_runs_the_eager_kernels(eager_graphs):
    # A mode that the flex_attention operator has no rule for sees the call as no op at all.
    from torch.utils._python_dispatch import TorchDispatchMode

    class Ops(TorchDispatchMode):
        @classmethod
        def ignore_compile_internals(cls):
            # As the checkpoint modes do, so the compiled graph still runs under the mode.
            return True

        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(func)
            return func(*args, **(kwargs or {}))

    q, k, v, grad_out = _inputs(1, 1024)
    _, mask_dev = _eager_masks("tt_packed", _LENS_1)
    bm = _block_mask(mask_dev, 1, 1024)
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with routed() as compiled, eager_routed() as eager:
        ref_out = _attn(*dev, bm)
        with Ops() as mode:
            out = _attn(*dev, bm)
    assert compiled == [] and eager == [("fwd", True), ("fwd", True)], (compiled, eager)
    assert mode.ops == [], mode.ops
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("method", ["contiguous", "transpose"])
def test_compiled_call_with_a_tensor_method_keeps_the_compile(eager_graphs, method):
    """A graph with a tensor method on q is not one flex_attention call: it compiles as before."""
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    q, k, v, grad_out = _inputs(1, 1024)
    bm = _block_mask(mask_dev, 1, 1024)
    if method == "transpose":
        q_in = q.transpose(1, 2).contiguous().to("neuron").requires_grad_()

        def prep(x):
            return x.transpose(1, 2)
    else:
        q_in = q.to("neuron").requires_grad_()

        def prep(x):
            return x.contiguous()

    @torch.compile(backend="neuron", fullgraph=True)
    def attn(q, k, v, block_mask):
        return flex_attention(prep(q), k, v, block_mask=block_mask, enable_gqa=True)

    dev = [q_in, *(t.to("neuron").requires_grad_() for t in (k, v))]
    accepted = []
    graph = route.eager_graph

    def record(gm):
        runner = graph(gm)
        accepted.append(runner is not None)
        return runner

    with patch.object(route, "eager_graph", record), eager_routed() as eager:
        out = attn(*dev, bm)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    assert accepted and not any(accepted) and eager == [], (accepted, eager)
    if method == "transpose":
        grads = (grads[0].transpose(1, 2), *grads[1:])
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


# TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0 gives the routes of release 2.34.

_FAST_PATH_STATES = pytest.mark.parametrize("fast", [True, False], ids=["fast", "release"])


def _set_fast_paths(monkeypatch, fast):
    monkeypatch.setenv(route.plan.FAST_PATH_ENV, "1" if fast else "0")


@_FAST_PATH_STATES
@pytest.mark.parametrize(
    "total, cap_fast, cap_release",
    [(4096, 128, 32), (16384, 512, 128), (65536, 512, 512), (131072, 1024, 1024)],
)
def test_document_capacity_follows_the_fast_path_flag(
    monkeypatch, fast, total, cap_fast, cap_release
):
    monkeypatch.delenv(route._ENV_CAPACITY, raising=False)
    _set_fast_paths(monkeypatch, fast)
    assert route.capacity(total) == (cap_fast if fast else cap_release)
    # One sequence per batch row keeps the release count: every entry adds kernel steps.
    assert route.capacity(total, rows=True) == max(2, total // 128)


@_FAST_PATH_STATES
def test_compiled_document_call_follows_the_fast_path_flag(eager_graphs, monkeypatch, fast):
    _set_fast_paths(monkeypatch, fast)
    compiled, eager, _, out, grads, ref_out, ref_grads = _compiled_eager_run(
        *_eager_masks("tt_packed", _LENS_2), len(_LENS_2), 1024
    )
    if fast:
        assert compiled == [] and eager == [("fwd", True), ("bwd", True)], (compiled, eager)
    else:
        assert compiled == [("fwd", True), ("bwd", True)] and eager == [], (compiled, eager)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_FAST_PATH_STATES
def test_eager_full_mask_follows_the_fast_path_flag(monkeypatch, fast):
    # Below FULL_VARLEN_MIN_SEQ the fast path runs a full mask on the sdpa, release 2.34 on varlen.
    _set_fast_paths(monkeypatch, fast)
    monkeypatch.setattr(route, "FULL_VARLEN_MIN_SEQ", 2048)
    with _varlen_calls() as calls, _sdpa_calls() as sdpa:
        results, *vals = _eager_run(noop_mask, noop_mask, 1, 1024)
    assert results == [("fwd", True), ("bwd", True)], results
    assert calls == ([] if fast else ["fwd", "bwd"]), calls
    assert sdpa == ([("fwd", False), ("bwd", False)] if fast else []), sdpa
    _assert_close(*vals)


@_FAST_PATH_STATES
def test_eager_mla_document_call_follows_the_fast_path_flag(monkeypatch, fast):
    # Release 2.34 runs an eager call whose value head dim differs from q on the default path.
    _set_fast_paths(monkeypatch, fast)
    mask_cpu, mask_dev = _eager_masks("tt_packed", _LENS_1)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, _HQ, 1024, 192, generator=gen).bfloat16()
    k = torch.randn(1, _HKV, 1024, 192, generator=gen).bfloat16()
    v = torch.randn(1, _HKV, 1024, 128, generator=gen).bfloat16()
    grad_out = (torch.randn(1, _HQ, 1024, 128, generator=gen) * 0.1).bfloat16()
    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    with eager_routed() as results:
        out = flex_attention(*dev, block_mask=_block_mask(mask_dev, 1, 1024), enable_gqa=True)
        grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    expected = [("fwd", True), ("bwd", True)] if fast else [("fwd", False)]
    assert results[: len(expected)] == expected, results
    ref_out, _, ref_grads = _reference(q, k, v, _dense(mask_cpu, 1, 1024), grad_out)
    _assert_close(out, None, grads, ref_out, None, ref_grads)


@_FAST_PATH_STATES
def test_packed_forward_q_scale_follows_the_fast_path_flag(monkeypatch, fast):
    # The fast path feeds q * scale as bf16 high and low parts, release 2.34 as one bf16 q.
    from torch_neuronx.neuron_dynamo_backend import decompositions

    _set_fast_paths(monkeypatch, fast)
    widths = []
    original = decompositions.wrapped_flash_fwd

    class _Record:
        def __getitem__(self, grid):
            def run(q, k, *args, **kwargs):
                widths.append((q.shape[-1], k.shape[-1]))
                return original[grid](q, k, *args, **kwargs)

            return run

    monkeypatch.setattr(decompositions, "wrapped_flash_fwd", _Record())
    q, k, v, _ = (t.to("neuron") for t in _inputs(1, 1024))
    bound_min = torch.zeros(1, 1024, device="neuron")
    bound_max = torch.full((1, 1024), 1024.0, device="neuron")
    route._packed_forward(q, k, v, bound_min, bound_max, _D**-0.5)
    assert widths == [(2 * _D, 2 * _D) if fast else (_D, _D)], widths

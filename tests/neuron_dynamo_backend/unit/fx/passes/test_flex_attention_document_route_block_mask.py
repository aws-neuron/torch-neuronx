"""BlockMask builds of document masks from per-block document tensors, compiled and run on CPU."""

import random

import pytest
import torch
from torch._functorch.aot_autograd import aot_module_simplified
from torch.nn.attention.flex_attention import (
    _create_empty_block_mask,
    and_masks,
    create_block_mask,
    flex_attention,
    noop_mask,
)

from torch_neuronx.neuron_dynamo_backend.fx.passes import (
    flex_attention_document_route as route_pass,
)
from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

_FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
)


def _build(mask_mod, batch, seqlen, block=128, heads=None):
    """create_block_mask compiled with the route pass; returns (BlockMask, graph rewritten)."""
    rewritten = []

    def backend(gm, example_inputs):
        def fw(g, _):
            rewritten.append(route_pass.FlexAttentionDocumentRoute().call(g).modified)
            return g

        return aot_module_simplified(gm, example_inputs, fw_compiler=fw)

    torch._dynamo.reset()
    bm = torch.compile(create_block_mask, backend=backend)(
        mask_mod, batch, heads, seqlen, seqlen, device="cpu", BLOCK_SIZE=block
    )
    return bm, any(rewritten)


def _doc_ids(batch, seqlen, mean, seed, dtype=torch.int64):
    rng = random.Random(seed)
    rows = []
    for _ in range(batch):
        lens = []
        while sum(lens) < seqlen:
            lens.append(min(max(1, int(rng.expovariate(1 / mean))), seqlen - sum(lens)))
        positions = torch.cat([torch.arange(n) for n in lens])
        rows.append(torch.cumsum((positions == 0).int(), dim=0) - 1)
    return torch.stack(rows).to(dtype)


def _doc_end(ids):
    """TorchTitan's batch-N packed-document bound: the last token of each token's document."""
    t = ids.shape[1]
    nxt = torch.full_like(ids, t)
    new = torch.ones_like(ids, dtype=torch.bool)
    new[:, 1:] = ids[:, 1:] != ids[:, :-1]
    first = torch.where(new, torch.arange(t).expand_as(ids), t)
    nxt.scatter_reduce_(1, (ids - 1).clamp(min=0), torch.where(new & (ids > 0), first, t), "amin")
    return nxt.gather(1, ids) - 1


def _end_masks(end, window):
    def causal(b, h, q, kv):
        return q >= kv

    def bound(b, h, q, kv):
        return q <= end[b, kv]

    def sliding(b, h, q, kv):
        return (kv <= q) & (q - kv < window)

    return and_masks(causal, bound, sliding) if window else and_masks(causal, bound)


def _masks(ids, window):
    def causal(b, h, q, kv):
        return q >= kv

    def document(b, h, q, kv):
        return ids[b, q] == ids[b, kv]

    def sliding(b, h, q, kv):
        return (kv <= q) & (q - kv < window)

    return and_masks(causal, document, sliding) if window else and_masks(causal, document)


@pytest.mark.parametrize("window", [0, 1, 100, 128, 300, 8192])
@pytest.mark.parametrize("mean", [1, 64, 129, 450, 4096])
@pytest.mark.parametrize("batch, seqlen, block", [(4, 4096, 128), (1, 512, 64), (3, 1024, 128)])
def test_document_block_mask_is_the_dense_one(window, mean, batch, seqlen, block):
    ids = _doc_ids(batch, seqlen, mean, seed=mean + window)
    bm, rewritten = _build(_masks(ids, window), batch, seqlen, block)
    ref = create_block_mask(_masks(ids, window), batch, None, seqlen, seqlen, "cpu", block)
    assert rewritten
    for f in _FIELDS:
        assert torch.equal(getattr(bm, f), getattr(ref, f)), f


@pytest.mark.parametrize("window", [0, 1, 128, 300])
@pytest.mark.parametrize("mean", [1, 129, 450])
@pytest.mark.parametrize("batch, seqlen, block", [(4, 4096, 128), (2, 512, 64)])
def test_doc_end_block_mask_is_the_dense_one(window, mean, batch, seqlen, block):
    end = _doc_end(_doc_ids(batch, seqlen, mean, seed=mean + window)).to(torch.int32)
    bm, rewritten = _build(_end_masks(end, window), batch, seqlen, block)
    ref = create_block_mask(_end_masks(end, window), batch, None, seqlen, seqlen, "cpu", block)
    assert rewritten
    assert all(torch.equal(getattr(bm, f), getattr(ref, f)) for f in _FIELDS)


@pytest.mark.parametrize("window", [0, 128])
def test_doc_end_block_mask_of_any_end_tensor(window):
    end = torch.randint(-5, 1029, (3, 1024), generator=torch.Generator().manual_seed(window))
    bm, rewritten = _build(_end_masks(end, window), 3, 1024)
    ref = create_block_mask(_end_masks(end, window), 3, None, 1024, 1024, "cpu")
    assert rewritten
    assert all(torch.equal(getattr(bm, f), getattr(ref, f)) for f in _FIELDS)


def test_int32_doc_ids_and_heads():
    ids = _doc_ids(2, 1024, 50, seed=1, dtype=torch.int32)
    bm, rewritten = _build(_masks(ids, 128), 2, 1024, heads=2)
    ref = create_block_mask(_masks(ids, 128), 2, 2, 1024, 1024, "cpu")
    assert rewritten
    assert all(torch.equal(getattr(bm, f), getattr(ref, f)) for f in _FIELDS)


@pytest.mark.parametrize("window", [0, 128])
def test_doc_ids_that_go_down_keep_the_attention(window):
    ids = _doc_ids(2, 1024, 60, seed=2).flip(1).contiguous()
    bm, rewritten = _build(_masks(ids, window), 2, 1024)
    ref = create_block_mask(_masks(ids, window), 2, None, 1024, 1024, "cpu")
    assert rewritten
    q, k, v = (torch.randn(2, 2, 1024, 16) for _ in range(3))
    assert torch.equal(
        flex_attention(q, k, v, block_mask=bm), flex_attention(q, k, v, block_mask=ref)
    )


def _causal(b, h, q, kv):
    return q >= kv


def test_other_masks_keep_the_dense_build():
    ids = _doc_ids(2, 512, 60, seed=3)

    def head_indexed(b, h, q, kv):
        return (q >= kv) & (ids[h, q] == ids[h, kv])

    def not_causal(b, h, q, kv):
        return ids[b, q] == ids[b, kv]

    for mask_mod in (_causal, head_indexed, not_causal, noop_mask):
        assert not _build(mask_mod, 2, 512)[1]


def _gym_masks(lens):
    """attention-gym generate_doc_mask_mod(causal_mask, offsets) over one packed row."""
    offsets = torch.tensor([0, *lens]).cumsum(0).to(torch.int32)
    doc = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.int32), torch.tensor(lens))

    def mask_mod(b, h, q, kv):
        return (doc[q] == doc[kv]) & (q - offsets[doc[q]] >= kv - offsets[doc[kv]])

    return mask_mod


def test_attention_gym_block_mask_is_the_dense_one():
    mask_mod = _gym_masks([300, 1, 700, 1047])
    bm, rewritten = _build(mask_mod, 1, 2048)
    ref = create_block_mask(mask_mod, 1, None, 2048, 2048, "cpu")
    assert rewritten
    assert all(torch.equal(getattr(bm, f), getattr(ref, f)) for f in _FIELDS)


def _not_causal_docs(ids):
    def document(b, h, q, kv):
        return ids[b, q] == ids[b, kv]

    return document


def _metadata(bm, kind, buffers, batch, seqlen):
    t = bm.as_tuple()
    counts = tuple(c for c in (t[2], t[4]) if c is not None)
    return route.metadata(
        *counts,
        *buffers,
        kind=kind,
        n_counts=len(counts),
        block_sizes=bm.BLOCK_SIZE,
        b=batch,
        t=seqlen,
        causal=False,
    )


@pytest.mark.parametrize("separate_full_blocks", [True, False], ids=["full", "partial-only"])
@pytest.mark.parametrize("mean", [1, 129, 450, 4096])
@pytest.mark.parametrize("batch, seqlen, block", [(4, 4096, 128), (1, 512, 64), (3, 1024, 256)])
def test_non_causal_documents_match_their_block_mask(
    monkeypatch, separate_full_blocks, mean, batch, seqlen, block
):
    # Room for one document per token, so the check below is only about the blocks.
    monkeypatch.setenv(route._ENV_CAPACITY, str(batch * seqlen + 1))
    ids = _doc_ids(batch, seqlen, mean, seed=mean, dtype=torch.int32)
    kw = {"BLOCK_SIZE": block, "separate_full_blocks": separate_full_blocks}
    bm = create_block_mask(_not_causal_docs(ids), batch, None, seqlen, seqlen, "cpu", **kw)
    cu, valid = _metadata(bm, route.DOC_IDS, (ids,), batch, seqlen)
    assert valid
    starts = (ids[:, 1:] != ids[:, :-1]).nonzero()
    flat = torch.cat([torch.arange(batch) * seqlen, starts[:, 0] * seqlen + starts[:, 1] + 1])
    expect = flat.sort().values
    assert torch.equal(cu[: expect.shape[0]].long(), expect)
    assert (cu[expect.shape[0] :] == batch * seqlen).all()
    # The causal BlockMask of the same documents keeps other blocks, unless every block is the same.
    causal_bm = create_block_mask(_masks(ids, 0), batch, None, seqlen, seqlen, "cpu", **kw)
    same = all(torch.equal(getattr(bm, f), getattr(causal_bm, f)) for f in _FIELDS)
    assert same or not _metadata(causal_bm, route.DOC_IDS, (ids,), batch, seqlen)[1]


@pytest.mark.parametrize("separate_full_blocks", [True, False], ids=["full", "partial-only"])
@pytest.mark.parametrize("batch, seqlen, block", [(1, 512, 128), (2, 1024, 64)])
def test_full_mask_matches_its_block_mask(separate_full_blocks, batch, seqlen, block):
    kw = {"BLOCK_SIZE": block, "separate_full_blocks": separate_full_blocks}
    bm = create_block_mask(noop_mask, batch, None, seqlen, seqlen, "cpu", **kw)
    for kind in (route.FULL, route.ROWS):
        cu, valid = _metadata(bm, kind, (), batch, seqlen)
        assert valid
        assert cu[: batch + 1].tolist() == [i * seqlen for i in range(batch + 1)]
    causal_bm = create_block_mask(_causal, batch, None, seqlen, seqlen, "cpu", **kw)
    assert not _metadata(causal_bm, route.FULL, (), batch, seqlen)[1]
    assert not _metadata(causal_bm, route.ROWS, (), batch, seqlen)[1]


def test_full_mask_matches_the_default_block_mask():
    q = torch.empty(2, 4, 512, 64)
    bm = _create_empty_block_mask(q, q)
    assert bm.BLOCK_SIZE[0] >= 512
    for kind in (route.FULL, route.ROWS):
        cu, valid = _metadata(bm, kind, (), 2, 512)
        assert valid and cu[:3].tolist() == [0, 512, 1024]


@pytest.mark.parametrize("window", [0, 1, 100, 300])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("seqlen, block", [(1024, 128), (512, 64), (384, 128)])
def test_row_block_counts_are_the_documents_ones(window, causal, seqlen, block):
    if window and not causal:
        pytest.skip("a window needs the causal term")

    def mask_mod(b, h, q, kv):
        keep = (q >= kv) if causal else (q >= 0)
        return keep & (q - kv < window) if window else keep

    cu = torch.tensor([0, seqlen, 2 * seqlen], dtype=torch.int32)
    for other in (False, True):
        mm = mask_mod
        if other:

            def mm(b, h, q, kv):
                return ~mask_mod(b, h, q, kv) | (q == kv)

        bm = create_block_mask(mm, 2, None, seqlen, seqlen, "cpu", BLOCK_SIZE=block)
        t = bm.as_tuple()
        counts = (t[2], t[4])
        sizes = (block, block)
        want = route._blocks_match(cu, counts, sizes, 2, seqlen, window, causal)
        assert bool(route._row_blocks_match(counts, sizes, seqlen, window, causal)) == bool(want)
        assert bool(want) is not other


def _doc_start(ids):
    """TorchTitan's batch-1 packed-document form: document index and per-document first token."""
    t = ids.shape[1]
    doc_id = ids[0].to(torch.int32)
    starts = torch.ones(t, dtype=torch.bool)
    starts[1:] = doc_id[1:] != doc_id[:-1]
    offsets = torch.full(((t + 1 + 127) // 128 * 128,), t, dtype=torch.int32)
    offsets.scatter_(
        0,
        torch.where(starts, doc_id, t).to(torch.int64),
        torch.where(starts, torch.arange(t, dtype=torch.int32), t),
    )
    return doc_id, offsets


@pytest.mark.parametrize("kind", ["doc_end", "doc_start"])
@pytest.mark.parametrize("window", [1, 128, 257])
@pytest.mark.parametrize("mean", [1, 129, 450, 4096])
def test_small_window_ids_of_doc_start_and_doc_end_masks(kind, window, mean):
    """The small-window ids of TorchTitan's packed-document masks give the dense mask."""
    batch = 1 if kind == "doc_start" else 3
    seqlen = 1152
    ids = _doc_ids(batch, seqlen, mean, seed=window)
    if kind == "doc_end":
        end = _doc_end(ids)
        bufs = (end,)
        mask_mod = _end_masks(end, window)
    else:
        doc_id, offsets = _doc_start(ids)
        bufs = (doc_id, offsets)

        def packed(b, h, q, kv):
            return kv >= offsets[doc_id[q]]

        mask_mod = and_masks(
            lambda b, h, q, kv: q >= kv, packed, lambda b, h, q, kv: q - kv < window
        )
    bm = create_block_mask(mask_mod, batch, None, seqlen, seqlen, "cpu", BLOCK_SIZE=128)
    t = bm.as_tuple()
    counts = (t[2], t[4])
    flat, valid = route._small_route(kind, bufs, counts, (128, 128), batch, seqlen, window)
    assert bool(valid)
    f = flat.view(batch, seqlen)
    q = torch.arange(seqlen).view(seqlen, 1)
    kv = torch.arange(seqlen).view(1, seqlen)
    band = (q >= kv) & (q - kv < window)
    for b in range(batch):
        kernel = band & (f[b].view(-1, 1) == f[b].view(1, -1))
        dense = mask_mod(torch.tensor(b), torch.tensor(0), q, kv)
        assert torch.equal(kernel, dense), (kind, window, mean, b)
    other = create_block_mask(
        lambda b, h, q, kv: q >= kv, batch, None, seqlen, seqlen, "cpu", BLOCK_SIZE=128
    ).as_tuple()
    sizes = (128, 128)
    _, valid = route._small_route(kind, bufs, (other[2], other[4]), sizes, batch, seqlen, window)
    assert not bool(valid)


def test_small_window_doc_start_offsets_must_be_document_starts():
    ids = _doc_ids(1, 1152, 129, seed=0)
    doc_id, offsets = _doc_start(ids)
    bad = offsets.clone()
    bad[1] += 1

    def packed(b, h, q, kv):
        return kv >= bad[doc_id[q]]

    mask_mod = and_masks(lambda b, h, q, kv: q >= kv, packed, lambda b, h, q, kv: q - kv < 128)
    t = create_block_mask(mask_mod, 1, None, 1152, 1152, "cpu", BLOCK_SIZE=128).as_tuple()
    _, valid = route._small_route(
        "doc_start", (doc_id, bad), (t[2], t[4]), (128, 128), 1, 1152, 128
    )
    assert not bool(valid)


def test_small_window_key_head_layouts():
    from torch_neuronx.python_ops.nki_kernels import _window_attn as w

    assert w._layout(16, 4, 2) == (2, 1)
    assert w._layout(8, 1, 2) == (1, 2)
    assert w._layout(16, 2, 2) == (1, 1)
    assert w._layout(12, 3, 2) is None
    assert w.supported(16, 4, 128, 1024, 128, 2, any_heads=True)
    assert not w.supported(16, 4, 128, 1024, 128, 2)
    # Eight query heads of d 128 per core do not fit the PSUM bank of one key head.
    assert not w.supported(16, 1, 128, 1024, 128, 2, any_heads=True)

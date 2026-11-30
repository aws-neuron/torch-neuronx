"""Kernel-level tests of the varlen attention kernels in ``varlen_attn.py`` and the
small-window kernels in ``_window_attn.py``.

They call the kernels' ``forward`` and ``backward`` directly and compare with CPU fp32 attention
per sequence.
"""

import contextlib
import functools
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import torch_neuronx
from torch_neuronx.python_ops.nki_kernels import _window_attn as wa
from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as vp

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)

_BF16 = torch.bfloat16
_FP32 = torch.float32


def _inputs(total, hq, hkv, d, seed):
    gen = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(total, h, d, generator=gen).to(_BF16) for h in (hq, hkv, hkv))
    return q, k, v, torch.randn(total, hq, d, generator=gen).to(_BF16)


def _reference(q, k, v, lens, causal, grad_out, window=0, scale=None):
    """Return CPU fp32 output, logsumexp ``(Hq, T)`` and input gradients, per sequence.

    ``window`` keeps the keys with ``q - kv < window`` (0 keeps all).
    """
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    groups = q.shape[1] // k.shape[1]
    outs, lses = [], []
    for qs, ks, vs in zip(qf.split(lens), kf.split(lens), vf.split(lens), strict=True):
        if qs.shape[0] == 0:
            continue
        kr, vr = (t.repeat_interleave(groups, 1).transpose(0, 1) for t in (ks, vs))
        scores = (qs.transpose(0, 1) @ kr.transpose(1, 2)) * scale
        if causal:
            n = qs.shape[0]
            drop = torch.ones(n, n, dtype=torch.bool).triu(1)
            if window:
                drop |= torch.ones(n, n, dtype=torch.bool).tril(-window)
            scores = scores.masked_fill(drop, float("-inf"))
        lses.append(torch.logsumexp(scores, -1).detach())
        outs.append(F.softmax(scores, -1).matmul(vr).transpose(0, 1))
    out = torch.cat(outs)
    grads = torch.autograd.grad(out, (qf, kf, vf), grad_out.float())
    return out.detach(), torch.cat(lses, 1), grads


def _floor(x):
    return (x.to(_BF16).float() - x).abs().max().item()


def _cu(lens):
    return torch.tensor([0, *lens]).cumsum(0).to(torch.int32)


@pytest.fixture(autouse=True)
def _fresh_caches():
    vp.clear_caches()
    yield
    vp.clear_caches()


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize(
    "lens, hq, hkv, d",
    [
        pytest.param([513, 600, 641, 1, 127, 255], 8, 2, 128, id="moved-back-gqa"),
        pytest.param([40, 1, 59], 8, 2, 128, id="below-tile"),
        pytest.param([300, 1, 129, 700, 66], 8, 1, 64, id="mqa"),
        pytest.param([257, 128, 511, 3], 8, 8, 64, id="mha"),
        pytest.param([1000, 1000, 48], 16, 4, 128, id="gqa-16"),
        pytest.param([0, 513, 0, 511, 0, 1], 8, 2, 96, id="empty-seqs"),
    ],
)
def test_kernels_match_cpu(lens, hq, hkv, d, causal):
    total = sum(lens)
    q, k, v, grad_out = _inputs(total, hq, hkv, d, total + hq + d)
    ref_out, ref_lse, ref_grads = _reference(q, k, v, [x for x in lens if x], causal, grad_out)
    dev = [t.to("neuron") for t in (q, k, v, grad_out)]
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(dev[0], dev[1], dev[2], cu, causal, None)
    grads = vp.backward(dev[3], dev[0], dev[1], dev[2], out, lse, cu, cu, causal, None)
    out, lse = out.cpu().float(), lse.cpu().float()
    assert (out - ref_out).abs().max().item() <= 3 * _floor(ref_out)
    assert (lse - ref_lse).abs().max().item() <= 1e-3
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        g = g.cpu().float()
        assert torch.isfinite(g).all(), name
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name


@pytest.mark.skipif(not vp.fast_paths(), reason="checks the flex/varlen fast paths")
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
def test_forward_matches_cpu_at_scores_of_1e9(causal):
    """q and k of about 3e4 give scaled scores of about 1e9, where fp32 steps by 128: the row sums
    neither under- nor overflow, so out and lse stay finite and match CPU fp64."""
    lens = [513, 600, 641, 1, 127, 255]
    q, k, v, _ = _inputs(sum(lens), 8, 2, 128, 7)
    q, k = ((t.float() * 3e4).to(_BF16) for t in (q, k))
    dev = [t.to("neuron") for t in (q, k, v)]
    out, lse = vp.forward(*dev, _cu(lens).to("neuron"), causal, None)
    out, lse = out.cpu().double(), lse.cpu().double()
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    outs, lses = [], []
    for qs, ks, vs in zip(q.split(lens), k.split(lens), v.split(lens), strict=True):
        kr, vr = (t.double().repeat_interleave(4, 1).transpose(0, 1) for t in (ks, vs))
        scores = (qs.double().transpose(0, 1) @ kr.transpose(1, 2)) * 128**-0.5
        if causal:
            n = qs.shape[0]
            scores = scores.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
        lses.append(torch.logsumexp(scores, -1))
        outs.append(F.softmax(scores, -1).matmul(vr).transpose(0, 1))
    ref_out, ref_lse = torch.cat(outs), torch.cat(lses, 1)
    assert ((out - ref_out).norm() / ref_out.norm()).item() < 1e-2
    # fp32 sums of 128 products of about 1e9 round each score by up to about 1e-5 of it.
    assert ((lse - ref_lse).abs() / ref_lse.abs()).max().item() < 1e-4


@pytest.mark.parametrize(
    "lens, layout_kernel",
    [
        pytest.param([300, 1, 700], False, id="in-place"),
        pytest.param([500, 12], False, id="in-place-at-tile"),
        pytest.param([500, 11], True, id="padded-below-tile"),
    ],
)
def test_eager_backward_reads_contiguous_inputs_in_place(lens, layout_kernel):
    """Contiguous inputs of at least 512 rows skip the layout NEFF, with the same gradients."""
    total = sum(lens)
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(total, 8, 2, 128, total))
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(q, k, v, cu, True, None)
    calls = []
    kernel = vp._backward_layouts_kernel()

    def counted(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    with patch.object(vp, "_backward_layouts_kernel", return_value=counted):
        grads = vp.backward(grad_out, q, k, v, out, lse, cu, cu, True, None)
    assert bool(calls) == (layout_kernel or not vp.fast_paths())
    with patch.object(vp, "_eager_backward_layouts", return_value=None):
        ref = vp.backward(grad_out, q, k, v, out, lse, cu, cu, True, None)
    for g, r in zip(grads, ref, strict=True):
        assert torch.equal(g.cpu(), r.cpu())


@pytest.mark.parametrize(
    "lens, hq, hkv",
    [
        pytest.param([700, 1, 1348], 8, 1, id="static-pass-mqa"),
        pytest.param([513, 600, 641, 1, 127, 255], 8, 2, id="static-pass-gqa"),
        # More than 256 query tiles: the dQ pass runs in a loop.
        pytest.param([16384, 1, 16511], 8, 1, id="looped-pass"),
    ],
)
def test_eager_backward_dq_rows_match_traced_bitwise(lens, hq, hkv):
    """The eager backward writes dq in the rows of the query, with the bytes of the traced dq."""
    total = sum(lens)
    q, k, v, grad_out = (t.to("neuron") for t in _inputs(total, hq, hkv, 64, total))
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(q, k, v, cu, True, None)
    grads = vp.backward(grad_out, q, k, v, out, lse, cu, cu, True, None)
    ref = vp.backward(grad_out, q, k, v, out, lse, cu, cu, True, None, traced=True)
    assert grads[0].shape == (total, hq, 64) and grads[0].is_contiguous()
    for g, r in zip(grads, ref, strict=True):
        assert torch.equal(g.cpu(), r.cpu())


@pytest.mark.parametrize(
    "total, heads, hkv, d",
    [(2048, 8, 2, 128), (2049, 8, 2, 128), (1000, 16, 4, 64), (100, 8, 2, 128)],
)
def test_forward_head_major_matches_eager_bitwise(total, heads, hkv, d):
    """The head-major kernel outputs hold the bytes of the eager outputs, for any token count."""
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_ops as ops

    lens = [total // 3, 1, total - total // 3 - 1]
    q, k, v, _ = (t.to("neuron") for t in _inputs(total, heads, hkv, d, total + heads))
    cu = _cu(lens).to("neuron")
    lnc = int(torch_neuronx.utils.get_logical_neuron_cores())
    n_lanes = vp.lanes(heads, lnc)
    hcc, hb = vp._head_chunks(heads, hkv, lnc)
    meta = (d**-0.5, True, n_lanes, hcc, hb, vp._SEC, vp._GQL, vp._SEP)
    tables = vp._forward_tables(vp._pad_cu(cu, total, True), total, True, n_lanes)
    out_b, lse_b = ops.varlen_attn_flat_fwd_nki(q, k, v, *tables, *meta)
    out_h, lse_h = ops.varlen_attn_flat_fwd_nki(q, k, v, *tables, *meta, head_major=True)
    assert out_h.shape == (heads, total, d) and lse_h.shape == (heads, total)
    assert torch.equal(out_h.permute(1, 0, 2).cpu(), out_b[:total].view(total, heads, d).cpu())
    assert torch.equal(lse_h.cpu(), lse_b[:total].t().cpu())


@pytest.mark.parametrize(
    "lens, hq, hkv, d, window",
    [
        pytest.param([1024], 8, 2, 128, 128, id="w128"),
        pytest.param([300, 1, 200, 7, 16, 1524], 8, 2, 128, 513, id="w513-docs"),
        pytest.param([2048], 8, 2, 128, 1025, id="w1025-mask-free-bwd-steps"),
        pytest.param([700, 0, 1348], 8, 2, 128, 700, id="w700-empty-seq"),
        pytest.param([300, 1, 129, 700, 66], 8, 1, 64, 256, id="w256-mqa"),
        pytest.param([1000, 1048], 8, 8, 64, 4096, id="window-above-length"),
        pytest.param([4096], 8, 2, 128, 2047, id="w2047-lanes"),
        pytest.param([5000, 1, 700], 8, 2, 128, 2049, id="w2049-groups-two-edge-blocks"),
        pytest.param([4300, 300], 8, 2, 128, 2561, id="w2561-groups-one-edge-block"),
    ],
)
def test_window_matches_cpu(lens, hq, hkv, d, window):
    total = sum(lens)
    q, k, v, grad_out = _inputs(total, hq, hkv, d, total + window)
    ref_out, ref_lse, ref_grads = _reference(
        q, k, v, [x for x in lens if x], True, grad_out, window
    )
    dev = [t.to("neuron") for t in (q, k, v, grad_out)]
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(dev[0], dev[1], dev[2], cu, True, None, traced=True, window=window)
    grads = vp.backward(
        dev[3], dev[0], dev[1], dev[2], out, lse, cu, cu, True, None, traced=True, window=window
    )
    out, lse = out.cpu().float(), lse.cpu().float()[:, :total]
    assert (out - ref_out).abs().max().item() <= 3 * _floor(ref_out)
    assert (lse - ref_lse).abs().max().item() <= 1e-3
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        g = g.cpu().float()
        assert torch.isfinite(g).all(), name
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name


@pytest.mark.parametrize(
    "causal, window, traced",
    [(True, 0, False), (False, 0, False), (True, 300, True)],
    ids=["causal", "full", "w300-traced"],
)
def test_scale_matches_cpu(causal, window, traced):
    """A softmax scale other than the default reaches every forward and backward site."""
    lens, scale = [513, 600, 1, 255, 700], 0.3
    total = sum(lens)
    q, k, v, grad_out = _inputs(total, 8, 2, 128, total + 3)
    ref_out, ref_lse, ref_grads = _reference(q, k, v, lens, causal, grad_out, window, scale)
    dev = [t.to("neuron") for t in (q, k, v, grad_out)]
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(dev[0], dev[1], dev[2], cu, causal, scale, traced=traced, window=window)
    grads = vp.backward(
        dev[3],
        dev[0],
        dev[1],
        dev[2],
        out,
        lse,
        cu,
        cu,
        causal,
        scale,
        traced=traced,
        window=window,
    )
    out, lse = out.cpu().float(), lse.cpu().float()[:, :total]
    assert (out - ref_out).abs().max().item() <= 3 * _floor(ref_out)
    assert (lse - ref_lse).abs().max().item() <= 1e-3
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        g = g.cpu().float()
        assert torch.isfinite(g).all(), name
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name


@pytest.mark.parametrize(
    "lens, window", [([513, 600, 1, 255], 0), ([2048], 513)], ids=["causal", "w513"]
)
def test_lse_gradient_matches_cpu(lens, window):
    """A loss that also depends on lse (attention sinks) adds its gradient to the backward."""
    total = sum(lens)
    q, k, v, grad_out = _inputs(total, 8, 2, 128, total + 7)
    grad_lse = torch.randn(8, total, generator=torch.Generator().manual_seed(1))
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    outs, lses = [], []
    for qs, ks, vs in zip(qf.split(lens), kf.split(lens), vf.split(lens), strict=True):
        n = qs.shape[0]
        kr, vr = (t.repeat_interleave(4, 1).transpose(0, 1) for t in (ks, vs))
        scores = (qs.transpose(0, 1) @ kr.transpose(1, 2)) * 128**-0.5
        drop = torch.ones(n, n, dtype=torch.bool).triu(1)
        if window:
            drop |= torch.ones(n, n, dtype=torch.bool).tril(-window)
        scores = scores.masked_fill(drop, float("-inf"))
        lses.append(torch.logsumexp(scores, -1))
        outs.append(F.softmax(scores, -1).matmul(vr).transpose(0, 1))
    loss = (torch.cat(outs) * grad_out.float()).sum() + (torch.cat(lses, 1) * grad_lse).sum()
    ref_grads = torch.autograd.grad(loss, (qf, kf, vf))
    dev = [t.to("neuron") for t in (q, k, v, grad_out)]
    cu = _cu(lens).to("neuron")
    out, lse = vp.forward(dev[0], dev[1], dev[2], cu, True, None, traced=True, window=window)
    grads = vp.backward(
        dev[3],
        dev[0],
        dev[1],
        dev[2],
        out,
        lse,
        cu,
        cu,
        True,
        None,
        traced=True,
        window=window,
        grad_lse=grad_lse.to("neuron"),
    )
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        g = g.cpu().float()
        assert torch.isfinite(g).all(), name
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name


# Small-window kernels: a query p sees the keys kv with p - window < kv <= p and an equal id.
def _window_ids(rows):
    """Flat ids of ``rows`` (lists of document lengths); ids never repeat across rows."""
    out, base = [], 0
    for lens in rows:
        for j, n in enumerate(lens):
            out += [base + j] * n
        base += len(lens) + 1
    return torch.tensor(out, dtype=torch.float32)


def _window_reference(q, k, v, ids, window, grad_out, grad_lse):
    """CPU fp32 output ``(N, H, d)``, logsumexp ``(N, H)`` and input gradients of flat tokens."""
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    n = q.shape[0]
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    keep = (j <= i) & (i - j < window) & (ids[:, None] == ids[None, :])
    rep = q.shape[1] // k.shape[1]
    kr, vr = (t.repeat_interleave(rep, 1).transpose(0, 1) for t in (kf, vf))
    scores = (qf.transpose(0, 1) @ kr.transpose(1, 2)) * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(scores, -1)
    out = torch.softmax(scores, -1).matmul(vr).transpose(0, 1)
    loss = (out * grad_out.float()).sum()
    if grad_lse is not None:
        loss = loss + (lse.t() * grad_lse).sum()
    return out.detach(), lse.t().detach(), torch.autograd.grad(loss, (qf, kf, vf))


def _window_run(rows, hq, hkv, d, window, with_grad_lse, tiles=None):
    ids = _window_ids(rows)
    n = ids.shape[0]
    b, t = (len(rows), sum(rows[0])) if len({sum(r) for r in rows}) == 1 else (1, n)
    gen = torch.Generator().manual_seed(n + window + d)
    q, k, v = (torch.randn(n, h, d, generator=gen).to(_BF16) for h in (hq, hkv, hkv))
    grad_out = torch.randn(n, hq, d, generator=gen).to(_BF16)
    grad_lse = torch.randn(n, hq, generator=gen) if with_grad_lse else None

    def bhtd(x):
        return x.reshape(b, t, *x.shape[1:]).transpose(1, 2).contiguous().to("neuron")

    def flat(x):
        return x.cpu().float().transpose(1, 2).reshape(n, *x.shape[1:2], *x.shape[3:])

    scale = d**-0.5
    qd, kd, vd, gd = (bhtd(x) for x in (q, k, v, grad_out))
    ids_d = ids.to("neuron")
    out, lse = wa.forward(qd, kd, vd, ids_d, scale, window, tiles=tiles)
    gl = None if grad_lse is None else bhtd(grad_lse)
    grads = wa.backward(gd, qd, kd, vd, out, lse, ids_d, scale, window, grad_lse=gl, tiles=tiles)
    again = wa.backward(gd, qd, kd, vd, out, lse, ids_d, scale, window, grad_lse=gl, tiles=tiles)
    for a, c in zip(grads, again, strict=True):
        assert torch.equal(a.cpu(), c.cpu()), "the backward is not deterministic"
    ref_out, ref_lse, ref_grads = _window_reference(q, k, v, ids, window, grad_out, grad_lse)
    floor = (ref_out.to(_BF16).float() - ref_out).abs().max().item()
    assert (flat(out) - ref_out).abs().max().item() <= max(3 * floor, 2e-3)
    lse_flat = lse.cpu().float().transpose(1, 2).reshape(n, hq)
    assert (lse_flat - ref_lse).abs().max().item() <= 1e-3
    for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
        g = flat(g)
        assert torch.isfinite(g).all(), name
        if r.norm() < 1e-3 * ref_grads[2].norm():
            # The window of one key: dq and dk are 0 in exact math.
            assert g.abs().max().item() < 1e-2 * ref_grads[2].abs().max().item(), name
        else:
            assert ((g - r).norm() / r.norm()).item() < 1e-2, name


@pytest.mark.parametrize(
    "rows, hq, hkv, d, window, with_grad_lse",
    [
        pytest.param([[1024], [1024]], 16, 2, 64, 128, True, id="gpt-oss-rows-w128"),
        pytest.param([[300, 1, 200, 7, 16, 500], [1024]], 16, 2, 64, 128, True, id="docs-w128"),
        pytest.param([[512], [512]], 16, 2, 64, 1, False, id="w1"),
        pytest.param([[768]], 16, 2, 64, 100, True, id="w100"),
        pytest.param([[1024], [1024]], 16, 2, 64, 200, True, id="rows-padded-w200"),
        pytest.param([[300, 1, 200, 523]], 16, 2, 64, 257, True, id="docs-padded-w257"),
        pytest.param([[300, 1, 200, 523]], 16, 4, 128, 128, True, id="fold2"),
        pytest.param([[1024], [1024]], 8, 1, 128, 128, True, id="rep2"),
        pytest.param([[1024]], 8, 8, 64, 200, False, id="mha-fold4-padded"),
        pytest.param([[129, 128, 130, 125]], 16, 2, 64, 129, True, id="docs-w129"),
        pytest.param([[1000, 152], [5, 1147]], 16, 2, 64, 200, True, id="docs-w200-three-tiles"),
        pytest.param([[768], [768]], 16, 2, 64, 257, False, id="w257"),
        pytest.param([[512]] * 4, 16, 2, 64, 128, True, id="batch4"),
        pytest.param([[384, 640]], 8, 2, 128, 128, True, id="d128"),
        pytest.param([[256]], 2, 2, 64, 128, False, id="one-head-per-core"),
        pytest.param([[127, 1, 128, 129, 255, 128]], 4, 2, 32, 128, True, id="d32-tile-edges"),
    ],
)
def test_window_kernels_match_cpu(rows, hq, hkv, d, window, with_grad_lse):
    _window_run(rows, hq, hkv, d, window, with_grad_lse)


@pytest.mark.parametrize("window", [128, 257])
def test_window_looped_backward_matches_cpu(window):
    """A small static cap runs the loop, the HBM carry and the last block of each row."""
    t = wa.blocks(window) * 128 * 5
    _window_run([[t // 2, t - t // 2], [t]], 16, 2, 64, window, True, tiles=4)


@pytest.mark.parametrize(
    "hq, hkv, d, seqlen, window",
    [
        (8, 8, 64, 1024, 128),  # several key heads per core
        (16, 2, 128, 1024, 128),  # 16 heads x d128 per core is over one PSUM bank
        (16, 2, 64, 1024, 258),  # window over three key tiles
        (16, 2, 96, 1024, 128),
    ],
)
def test_window_unsupported_shapes_are_refused(hq, hkv, d, seqlen, window):
    assert not wa.supported(hq, hkv, d, seqlen, window, 2)


@pytest.mark.parametrize("batch", [48])
def test_window_backward_large_batch_matches_cpu(batch):
    """Window 257 at the GPT-OSS heads per rank: the backward keeps dQ tiles per batch row in SBUF,
    so a large batch either runs and matches CPU or ``supported`` declines it."""
    from torch_neuronx.utils import get_logical_neuron_cores

    hq, hkv, d, t, window = 16, 2, 64, 1152, 257
    if not wa.supported(hq, hkv, d, t, window, int(get_logical_neuron_cores())):
        pytest.skip("the window kernels decline this head layout")
    gen = torch.Generator().manual_seed(batch)
    q, k, v = (torch.randn(batch, h, t, d, generator=gen).to(_BF16) for h in (hq, hkv, hkv))
    grad_out = torch.randn(batch, hq, t, d, generator=gen).to(_BF16)
    ids = torch.arange(batch, dtype=torch.float32).repeat_interleave(t)
    scale = d**-0.5
    qd, kd, vd, gd = (x.to("neuron") for x in (q, k, v, grad_out))
    ids_d = ids.to("neuron")
    out, lse = wa.forward(qd, kd, vd, ids_d, scale, window)
    grads = wa.backward(gd, qd, kd, vd, out, lse, ids_d, scale, window)
    out, lse = out.cpu().float(), lse.cpu().float()
    grads = [g.cpu().float() for g in grads]
    for b in range(batch):
        rows = [x[b].transpose(0, 1) for x in (q, k, v, grad_out)]
        ref_out, ref_lse, ref_grads = _window_reference(
            *rows[:3], torch.zeros(t), window, rows[3], None
        )
        floor = (ref_out.to(_BF16).float() - ref_out).abs().max().item()
        assert (out[b].transpose(0, 1) - ref_out).abs().max().item() <= max(3 * floor, 2e-3), b
        assert (lse[b].transpose(0, 1) - ref_lse).abs().max().item() <= 1e-3, b
        for name, g, r in zip(("dq", "dk", "dv"), grads, ref_grads, strict=True):
            g = g[b].transpose(0, 1)
            assert torch.isfinite(g).all(), (name, b)
            assert ((g - r).norm() / r.norm()).item() < 1e-2, (name, b)


def _window_reference_sinks(q, k, v, ids, window, sinks, grad_out):
    """CPU fp32 attention with one sink logit per head: output, lse and q / k / v / sink grads."""
    qf, kf, vf = (t.float().requires_grad_() for t in (q, k, v))
    sf = sinks.float().requires_grad_()
    n = q.shape[0]
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    keep = (j <= i) & (i - j < window) & (ids[:, None] == ids[None, :])
    rep = q.shape[1] // k.shape[1]
    kr, vr = (t.repeat_interleave(rep, 1).transpose(0, 1) for t in (kf, vf))
    scores = (qf.transpose(0, 1) @ kr.transpose(1, 2)) * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~keep, float("-inf"))
    full = torch.cat([scores, sf.view(-1, 1, 1).expand(-1, n, 1)], -1)
    lse = torch.logsumexp(full, -1)
    out = torch.softmax(full, -1)[..., :n].matmul(vr).transpose(0, 1)
    grads = torch.autograd.grad((out * grad_out.float()).sum(), (qf, kf, vf, sf))
    return out.detach(), lse.t().detach(), grads


@pytest.mark.parametrize(
    "rows, window, tiles",
    [
        pytest.param([[1024], [1024]], 128, None, id="rows-w128"),
        pytest.param([[300, 1, 200, 7, 16, 500], [1024]], 128, None, id="docs-w128"),
        pytest.param([[768], [768]], 257, None, id="w257"),
        pytest.param([[640, 640], [1280]], 128, 4, id="looped"),
    ],
)
def test_sinks_and_model_layout_match_cpu(rows, window, tiles):
    """Sinks in the forward and q / out / dq in the ``(B, T, H, d)`` layout of the model."""
    hq, hkv, d = 16, 2, 64
    ids = _window_ids(rows)
    n = ids.shape[0]
    b, t = len(rows), sum(rows[0])
    gen = torch.Generator().manual_seed(n + window)
    q, k, v = (torch.randn(n, h, d, generator=gen).to(_BF16) for h in (hq, hkv, hkv))
    grad_out = (torch.randn(n, hq, d, generator=gen) * 0.1).to(_BF16)
    sinks = (torch.randn(hq, generator=gen) * 2.0).to(_BF16)

    def bthd(x):
        return x.reshape(b, t, *x.shape[1:]).contiguous().to("neuron")

    kd, vd = (bthd(x).transpose(1, 2) for x in (k, v))
    qd, gd = bthd(q), bthd(grad_out)
    ids_d = ids.to("neuron")
    scale = d**-0.5
    kw = {"tiles": tiles, "bthd": True}
    out, lse = wa.forward(qd, kd, vd, ids_d, scale, window, sinks=sinks.to("neuron"), **kw)
    dd = (gd.float() * out.float()).sum(-1)
    grads = wa.backward(gd, qd, kd, vd, out, lse, ids_d, scale, window, dd=dd, **kw)
    ref_out, ref_lse, ref_grads = _window_reference_sinks(q, k, v, ids, window, sinks, grad_out)
    floor = (ref_out.to(_BF16).float() - ref_out).abs().max().item()
    assert (out.cpu().float().reshape(n, hq, d) - ref_out).abs().max().item() <= max(
        3 * floor, 2e-3
    )
    assert (lse.cpu().reshape(n, hq) - ref_lse).abs().max().item() <= 1e-3
    dq = grads[0].cpu().float().reshape(n, hq, d)
    dk, dv = (g.cpu().float().transpose(1, 2).reshape(n, hkv, d) for g in grads[1:])
    for name, g, r in zip(("dq", "dk", "dv"), (dq, dk, dv), ref_grads[:3], strict=True):
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name
    dsinks = -(torch.exp(sinks.float().view(1, 1, hq) - lse.cpu()) * dd.cpu()).sum((0, 1))
    assert ((dsinks - ref_grads[3]).norm() / ref_grads[3].norm()).item() < 1e-2


def test_model_layout_without_sinks_is_bitwise_the_flex_layout():
    """``bthd`` changes only the DMA access patterns, so it gives the same bits."""
    rows, hq, hkv, d, window = [[1024], [1024]], 16, 2, 64, 128
    gen = torch.Generator().manual_seed(7)
    q, go = (torch.randn(2, 1024, hq, d, generator=gen).to(_BF16).to("neuron") for _ in range(2))
    k, v = (
        torch.randn(2, 1024, hkv, d, generator=gen).to(_BF16).to("neuron").transpose(1, 2)
        for _ in range(2)
    )
    ids = _window_ids(rows).to("neuron")
    scale = d**-0.5
    out_a, lse_a = wa.forward(q, k, v, ids, scale, window, bthd=True)
    out_b, lse_b = wa.forward(q.transpose(1, 2).contiguous(), k, v, ids, scale, window)
    assert torch.equal(out_a.cpu(), out_b.transpose(1, 2).cpu())
    assert torch.equal(lse_a.cpu(), lse_b.transpose(1, 2).cpu())
    ga = wa.backward(go, q, k, v, out_a, lse_a, ids, scale, window, bthd=True)
    gb = wa.backward(
        go.transpose(1, 2).contiguous(),
        q.transpose(1, 2).contiguous(),
        k,
        v,
        out_b,
        lse_b,
        ids,
        scale,
        window,
    )
    assert torch.equal(ga[0].cpu(), gb[0].transpose(1, 2).cpu())
    for a, c in zip(ga[1:], gb[1:], strict=True):
        assert torch.equal(a.cpu(), c.cpu())


@pytest.mark.parametrize("rows", [1, 4, 130, 636])
def test_compact_keeps_kept_rows_in_order(rows):
    gen = torch.Generator().manual_seed(rows)
    tab = torch.randint(0, 1 << 20, (rows, 8), generator=gen, dtype=torch.int32)
    for keep, n_live in (
        (torch.rand(rows, generator=gen) < 0.3, rows),
        (torch.arange(rows) == rows - 1, rows),
        (torch.ones(rows, dtype=torch.bool), rows - 1),
        (torch.zeros(rows, dtype=torch.bool), rows),
    ):
        out, count = vp._b4_compact(tab, keep, torch.tensor([n_live], dtype=torch.int32))
        kept = tab[keep & (torch.arange(rows) < n_live)]
        assert count.tolist() == [kept.shape[0]]
        assert torch.equal(out[: kept.shape[0]], kept)
        assert not out[kept.shape[0] :].any()


@pytest.mark.slow
def test_forward_declines_131072_tokens():
    # The forward kernel reads out of bounds at T >= 131072, so every call declines there.
    from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route

    lens = [30708, 30790, 30935, 30447]
    for slots in (512, 1024, 2048):
        q = torch.empty(131072, 16, 64, dtype=_BF16, device="meta")
        k = torch.empty(131072, 2, 64, dtype=_BF16, device="meta")
        cu = torch.empty(slots // 2 + 1, dtype=torch.int32, device="meta")
        assert vp.seq_bucket(slots // 2) == slots
        for eager in (True, False):
            assert not vp.supported(q, k, k, cu, cu, True, eager=eager)
    for total, routes in ((131072, False), (sum(lens), True)):
        q = torch.empty(total, 16, 64, dtype=_BF16, device="meta")
        k = torch.empty(total, 2, 64, dtype=_BF16, device="meta")
        cu = torch.empty(601, dtype=torch.int32, device="meta")
        assert vp.seq_bucket(600) == 1024
        for eager in (True, False):
            assert vp.supported(q, k, k, cu, cu, True, eager=eager) is routes
        assert vp.plan(q, k, k, cu, cu, max(lens), True) == ("flat" if routes else None)
        shapes = ((1, 16, total, 64), (1, 2, total, 64), (1, 2, total, 64))
        for eager in (True, False):
            assert route.supported(*shapes, _BF16, eager=eager) is routes
    total = sum(lens)
    q, k, v, _ = _inputs(total, 16, 2, 64, seed=3)
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32)
    cu = torch.cat([cu, torch.full((600 - len(lens),), total, dtype=torch.int32)]).to("neuron")
    out, _ = vp.forward(*(t.to("neuron") for t in (q, k, v)), cu, True, None)
    out = out.cpu().float()
    qf, kf, vf = (t.float() for t in (q, k, v))
    s0 = 0
    for n in lens:
        for m0 in range(0, n, 1024):
            m1 = min(n, m0 + 1024)
            rows = slice(s0 + m0, s0 + m1)
            kr = kf[s0 : s0 + m1].repeat_interleave(8, 1).transpose(0, 1)
            vr = vf[s0 : s0 + m1].repeat_interleave(8, 1).transpose(0, 1)
            s = (qf[rows].transpose(0, 1) @ kr.transpose(1, 2)) * 64**-0.5
            drop = torch.arange(m0, m1)[:, None] < torch.arange(m1)[None, :]
            ref = (torch.softmax(s.masked_fill(drop, float("-inf")), -1) @ vr).transpose(0, 1)
            err = ((out[rows] - ref).norm() / ref.norm()).item()
            assert err < 2e-2, (s0 + m0, err)
        s0 += n


# torch.nn.attention.varlen_attn on the varlen kernels: aten::_flash_attention_forward and
# _flash_attention_backward pick them through varlen_attn_plan.attention.


@contextlib.contextmanager
def _flat_calls():
    """Record each forward and backward of the varlen kernels."""
    calls = []
    fwd, bwd = vp.forward, vp.backward

    def count(name, fn):
        def inner(*a, **k):
            calls.append(name)
            return fn(*a, **k)

        return inner

    with (
        patch.object(vp, "forward", count("fwd", fwd)),
        patch.object(vp, "backward", count("bwd", bwd)),
    ):
        yield calls


def _varlen_attn_run(q, k, v, grad_out, lens, causal, compiled=False, scale=None, cu_k=None):
    from torch.nn.attention.varlen import varlen_attn

    dev = [t.to("neuron").requires_grad_() for t in (q, k, v)]
    cu = _cu(lens).to("neuron")
    fn = torch.compile(varlen_attn, backend="neuron", dynamic=False) if compiled else varlen_attn
    out = fn(
        *dev,
        cu,
        cu if cu_k is None else cu_k.to("neuron"),
        max(lens),
        max(lens),
        scale=scale,
        window_size=(-1, 0) if causal else (-1, -1),
        enable_gqa=q.shape[1] != k.shape[1],
    )
    grads = torch.autograd.grad(out, dev, grad_out.to("neuron"))
    return out, grads


def _assert_varlen_attn_close(out, grads, ref_out, ref_grads):
    for name, g, r in (
        ("out", out, ref_out),
        *zip(("dq", "dk", "dv"), grads, ref_grads, strict=True),
    ):
        g = g.detach().cpu().float()
        assert torch.isfinite(g).all(), name
        assert ((g - r).norm() / r.norm()).item() < 1e-2, name


# The measured max_q rules pick the varlen backward only when max_q * k <= T (k = 2 at 4096 tokens).
@pytest.mark.parametrize(
    "lens, hq, hkv, causal, expected",
    [
        pytest.param([4096], 8, 2, True, ["fwd"], id="T4096-one-seq-causal"),
        pytest.param([512] * 8, 8, 2, True, ["fwd", "bwd"], id="T4096-equal-causal"),
        pytest.param(
            [3000, 1, 95, 2000, 3096], 8, 2, True, ["fwd", "bwd"], id="T8192-uneven-causal"
        ),
        pytest.param([4096] * 4, 8, 2, False, ["fwd", "bwd"], id="T16384-full"),
    ],
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_varlen_attn_runs_on_the_varlen_kernels(
    monkeypatch, lens, hq, hkv, causal, expected, compiled
):
    # Only the calls that the rules pick, not the warm call of the other path.
    monkeypatch.setattr(vp, "_prewarm", lambda *args: None)
    total = sum(lens)
    q, k, v, grad_out = _inputs(total, hq, hkv, 128, total)
    ref_out, _, ref_grads = _reference(q, k, v, lens, causal, grad_out)
    # A compiled call holds max_q as a constant, so it takes the same rules as an eager call.
    torch._dynamo.reset()
    try:
        with _flat_calls() as calls:
            out, grads = _varlen_attn_run(q, k, v, grad_out, lens, causal, compiled=compiled)
    finally:
        torch._dynamo.reset()
    assert calls == (expected if vp.fast_paths() or not compiled else []), calls
    _assert_varlen_attn_close(out, grads, ref_out, ref_grads)


# LNC 2. The forward falls back when max_q > T / k_fwd and the backward when max_q > T / k_bwd.
@pytest.mark.skipif(not vp.fast_paths(), reason="checks the flex/varlen fast paths")
@pytest.mark.parametrize(
    "total, heads, d, warm",
    [
        pytest.param(16384, 16, 64, (False, False), id="T16384-d64-gpt-oss"),
        pytest.param(8192, 16, 64, (True, True), id="T8192-d64"),
        pytest.param(4096, 8, 128, (False, True), id="T4096-d128"),
    ],
)
def test_prewarm_only_when_a_row_of_4096_tokens_reaches_the_fallback(total, heads, d, warm):
    if int(torch_neuronx.utils.get_logical_neuron_cores()) != 2:
        pytest.skip("the expected rules are for LNC 2")
    q = torch.empty(total, heads, d, device="meta")
    rules = (
        functools.partial(vp.forward_k, True, total),
        functools.partial(vp.backward_k, True, total),
    )
    assert tuple(vp._fallback_reachable(q, rule_k) for rule_k in rules) == warm


@pytest.mark.parametrize(
    "case", ["T1000", "fp32", "d256", "two-cu-tensors", "zero-scale", "compiled-T1000"]
)
def test_varlen_attn_keeps_the_nkilib_kernels(case):
    lens, d, dtype, scale, cu_k, compiled = [600, 400], 128, _BF16, None, None, False
    if case not in ("T1000", "compiled-T1000"):
        lens = [2048, 2048]
    if case == "d256":
        d = 256
    if case == "two-cu-tensors":
        cu_k = _cu(lens)
    if case == "zero-scale":
        scale = 0.0
    if case == "compiled-T1000":
        compiled = True
    total = sum(lens)
    q, k, v, grad_out = (
        t.to(_FP32 if case == "fp32" else dtype) for t in _inputs(total, 8, 2, d, 5)
    )
    ref_out, _, ref_grads = _reference(q, k, v, lens, True, grad_out, scale=scale)
    torch._dynamo.reset()
    try:
        with _flat_calls() as calls:
            out, grads = _varlen_attn_run(
                q, k, v, grad_out, lens, True, compiled=compiled, scale=scale, cu_k=cu_k
            )
    finally:
        torch._dynamo.reset()
    assert calls == [], calls
    if case == "zero-scale":
        ref_grads = ref_grads[2:]
        grads = grads[2:]
        torch.testing.assert_close(out.cpu().float(), ref_out, rtol=2e-2, atol=1e-2)
        assert ((grads[0].cpu().float() - ref_grads[0]).norm() / ref_grads[0].norm()) < 1e-2
        return
    _assert_varlen_attn_close(out, grads, ref_out, ref_grads)


# TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0 gives the varlen kernels and routes of release 2.34.

_FAST_PATH_STATES = pytest.mark.parametrize("fast", [True, False], ids=["fast", "release"])


@contextlib.contextmanager
def _flat_op_kwargs():
    """Record the keyword arguments of each eager varlen kernel forward and backward."""
    from torch_neuronx.python_ops.nki_kernels import varlen_attn_ops as ops

    calls = []
    fwd, bwd = ops.varlen_attn_flat_fwd_op, ops.varlen_attn_flat_bwd_op

    def record(name, fn):
        def inner(*a, **k):
            calls.append((name, k))
            return fn(*a, **k)

        return inner

    with (
        patch.object(ops, "varlen_attn_flat_fwd_op", record("fwd", fwd)),
        patch.object(ops, "varlen_attn_flat_bwd_op", record("bwd", bwd)),
    ):
        yield calls


@_FAST_PATH_STATES
def test_eager_varlen_kernels_follow_the_fast_path_flag(monkeypatch, fast):
    # Release 2.34 scales the scores in the exp and writes dq heads first.
    monkeypatch.setenv(vp.FAST_PATH_ENV, "1" if fast else "0")
    monkeypatch.setattr(vp, "_prewarm", lambda *args: None)
    lens = [512] * 8
    q, k, v, grad_out = _inputs(sum(lens), 8, 2, 128, 3)
    ref_out, _, ref_grads = _reference(q, k, v, lens, True, grad_out)
    with _flat_op_kwargs() as calls:
        out, grads = _varlen_attn_run(q, k, v, grad_out, lens, True)
    if fast:
        assert calls == [("fwd", {"prescale": True}), ("bwd", {"dq_rows": True})], calls
    else:
        assert calls == [("fwd", {"prescale": False}), ("bwd", {})], calls
    _assert_varlen_attn_close(out, grads, ref_out, ref_grads)


@_FAST_PATH_STATES
def test_compiled_varlen_constant_max_q_follows_the_fast_path_flag(monkeypatch, fast):
    # Release 2.34 runs every compiled varlen call on the nkilib kernels.
    monkeypatch.setenv(vp.FAST_PATH_ENV, "1" if fast else "0")
    monkeypatch.setattr(vp, "_prewarm", lambda *args: None)
    lens = [512] * 8
    q, k, v, grad_out = _inputs(sum(lens), 8, 2, 128, 4)
    ref_out, _, ref_grads = _reference(q, k, v, lens, True, grad_out)
    torch._dynamo.reset()
    try:
        with _flat_calls() as calls:
            out, grads = _varlen_attn_run(q, k, v, grad_out, lens, True, compiled=True)
    finally:
        torch._dynamo.reset()
    assert calls == (["fwd", "bwd"] if fast else []), calls
    _assert_varlen_attn_close(out, grads, ref_out, ref_grads)

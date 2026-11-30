"""Tests for the fused MoE combine (torch_neuronx.python_ops.moe_combine).

The fused forward and the routed-row gradient must be bitwise equal to an exact CPU model of
the op: an fp32 product rounded to bf16 per row, then an fp32 sum in row order. They must also be
bitwise equal to the unfused device combine (fp32 cast, row-scale multiply, cast back,
index_put(accumulate)) where that combine runs the gather-reduce kernel (n * D >= 2**20).
Smaller calls compare with the unfused combine on CPU, which sums in bf16, so they get a
tolerance.
The score gradient must equal the unfused device backward (fp32 multiply, then a last-dim sum)
bitwise, up to the sign of a zero sum.

Skipped when TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0 is exported before the process starts.
"""

import os

import pytest
import torch

from torch_neuronx.python_ops import moe_combine
from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.moe_scaled_combine_kernel import (
    pick_unroll,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") == "0",
    reason="TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0",
)

DEV = "neuron"


def _routing(T, E, K, D, seed=0):  # noqa: N803
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(T, E, generator=g)
    scores_tk, experts_tk = torch.topk(torch.softmax(logits, -1), K, dim=-1)
    perm = torch.argsort(experts_tk.reshape(-1), stable=True)
    scores = scores_tk.reshape(-1)[perm].contiguous()
    token_idx = perm // K
    routed = (torch.randn(T * K, D, generator=g) / 4).to(torch.bfloat16)
    grad = (torch.randn(T, D, generator=g) / 4).to(torch.bfloat16)
    return routed, scores, token_idx, grad


def _unfused(routed, scores, token_idx, T):  # noqa: N803
    out = torch.zeros(T, routed.shape[1], dtype=routed.dtype, device=routed.device)
    z = (routed.to(torch.float32) * scores.reshape(-1, 1)).to(routed.dtype)
    out = out.clone()
    out.index_put_((token_idx,), z, accumulate=True)
    return out


def _run(fn, routed, scores, token_idx, grad, T):  # noqa: N803
    r = routed.to(DEV).requires_grad_(True)
    s = scores.to(DEV).requires_grad_(True)
    out = fn(r, s, token_idx.to(DEV), T)
    assert out is not None
    out.backward(grad.to(DEV))
    return out.detach().cpu(), r.grad.cpu(), s.grad.cpu()


def _run_cpu_unfused(routed, scores, token_idx, grad, T):  # noqa: N803
    r = routed.clone().requires_grad_(True)
    s = scores.clone().requires_grad_(True)
    out = _unfused(r, s, token_idx, T)
    out.backward(grad)
    return out.detach(), r.grad, s.grad


def _fused(r, s, i, T):  # noqa: N803
    return moe_combine.scaled_combine(r, s, i, T)


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _score_grads_equal(a, b):
    """Bitwise, except that a zero matches a zero of either sign."""
    same_bits = a.view(torch.int32) == b.view(torch.int32)
    return bool((same_bits | ((a == 0) & (b == 0))).all())


def _exact_model(routed, scores, token_idx, grad, T):  # noqa: N803
    z = (routed.float() * scores.reshape(-1, 1)).to(torch.bfloat16).float()
    order = torch.argsort(token_idx, stable=True).reshape(T, -1)
    acc = torch.zeros(T, routed.shape[1])
    for k in range(order.shape[1]):
        acc += z[order[:, k]]
    d_routed = (grad.float()[token_idx] * scores.reshape(-1, 1)).to(torch.bfloat16)
    return acc.to(torch.bfloat16), d_routed


# (T, E, K, D): the three model shapes (Qwen3, DSv3, GPT-OSS per TP rank), then the tiling
# edges: T padded to the 256-row program stride, unroll 1 / 2 / 4, one and two D segments.
_SHAPES = [
    (16384, 128, 8, 2048),
    (16384, 64, 6, 2048),
    (16384, 32, 4, 2880),
    (320, 16, 4, 128),
    (384, 8, 2, 100),
    (512, 8, 2, 2048),
    (256, 4, 1, 2112),
    (2048, 32, 4, 64),
]


@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "T{}_E{}_K{}_D{}".format(*s))
def test_matches_unfused_combine(shape):
    T, E, K, D = shape  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D)
    before = dict(moe_combine.stats)
    out_f, dr_f, ds_f = _run(_fused, routed, scores, token_idx, grad, T)
    assert moe_combine.stats["fwd"] == before["fwd"] + 1
    assert moe_combine.stats["bwd"] == before["bwd"] + 1
    assert moe_combine.stats["declined"] == before["declined"]
    out_m, dr_m = _exact_model(routed, scores, token_idx, grad, T)
    assert _bits_equal(out_f, out_m)
    assert _bits_equal(dr_f, dr_m)
    out_u, dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    assert _score_grads_equal(ds_f, ds_u)
    if T * K * D >= 1 << 20:
        assert _bits_equal(out_f, out_u)
    else:
        out_u, dr_u, _ds_u = _run_cpu_unfused(routed, scores, token_idx, grad, T)
        torch.testing.assert_close(out_f, out_u, rtol=1.6e-2, atol=1e-2)
    assert _bits_equal(dr_f, dr_u)


@pytest.mark.parametrize("allow_list", ["1", "0"])
@pytest.mark.parametrize(
    "shape",
    [
        (16384, 64, 6, 2048),
        (512, 8, 2, 2880),
        (512, 8, 2, 640),
        (384, 8, 2, 100),
        (256, 8, 4, 8192),
    ],
    ids=lambda s: "T{}_E{}_K{}_D{}".format(*s),
)
def test_score_grad_matches_unfused_sum(shape, allow_list, monkeypatch):
    """The unfused sum is the default lowering with the allow list on, else sum_kernel.

    Each needs its own summation order, so each runs its own backward kernel. sum_kernel also
    fixes the sign of a zero sum, so that case compares every bit.
    """
    monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", allow_list)
    T, E, K, D = shape  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=9)
    grad[:3] = 0
    routed[token_idx < 3] = -routed[token_idx < 3].abs()
    before = moe_combine.stats["bwd_w1024"]
    _out_f, _dr_f, ds_f = _run(_fused, routed, scores, token_idx, grad, T)
    assert moe_combine.stats["bwd_w1024"] == before + (allow_list == "0")
    _out_u, _dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    if allow_list == "0":
        assert torch.equal(ds_f.view(torch.int32), ds_u.view(torch.int32))
    else:
        assert _score_grads_equal(ds_f, ds_u)


@pytest.mark.parametrize(
    "shape",
    [_SHAPES[0], _SHAPES[2], _SHAPES[3]],
    ids=lambda s: f"T{s[0]}_K{s[2]}_D{s[3]}",
)
def test_matches_cpu_fp32_reference(shape):
    T, E, K, D = shape  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=1)
    out_f, dr_f, ds_f = _run(_fused, routed, scores, token_idx, grad, T)
    r = routed.double()
    z = (r * scores.double().reshape(-1, 1)).to(torch.bfloat16).double()
    ref = torch.zeros(T, D, dtype=torch.float64).index_add_(0, token_idx, z)
    torch.testing.assert_close(
        out_f.double(), ref.to(torch.bfloat16).double(), rtol=8e-3, atol=1e-6
    )
    g_rows = grad.double()[token_idx]
    torch.testing.assert_close(
        dr_f.double(), (g_rows * scores.double().reshape(-1, 1)), rtol=8e-3, atol=1e-6
    )
    torch.testing.assert_close(ds_f.double(), (g_rows * r).sum(-1), rtol=1e-4, atol=1e-4)


def test_nan_stays_in_its_rows():
    T, E, K, D = 512, 8, 2, 2048  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=2)
    bad_row = 17
    routed[bad_row, 5] = float("nan")
    grad[3, 7] = float("nan")
    out_f, dr_f, ds_f = _run(_fused, routed, scores, token_idx, grad, T)
    out_u, dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    for f, u in ((out_f, out_u), (dr_f, dr_u), (ds_f, ds_u)):
        assert torch.equal(torch.isnan(f), torch.isnan(u))
    assert int(torch.isnan(out_f).any(-1).sum()) == 1
    nan_routed_rows = torch.isnan(dr_f).any(-1)
    assert torch.equal(nan_routed_rows, token_idx == 3)
    assert torch.equal(torch.isnan(ds_f), (token_idx == 3) | (torch.arange(T * K) == bad_row))


def _decline(routed, scores, token_idx, T):  # noqa: N803
    before = moe_combine.stats["declined"]
    assert moe_combine.scaled_combine(routed, scores, token_idx, T) is None
    assert moe_combine.stats["declined"] == before + 1


def test_declines_ineligible_calls():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, _grad = _routing(T, E, K, D)
    r, s, i = routed.to(DEV), scores.to(DEV), token_idx.to(DEV)
    _decline(routed, scores, token_idx, T)
    _decline(r.float(), s, i, T)
    _decline(r, s.to(torch.bfloat16), i, T)
    _decline(r[:-128], s[:-128], i[:-128], T)
    uneven = token_idx.clone()
    uneven[token_idx == 1] = 0
    _decline(r, s, uneven.to(DEV), T)


def test_one_neff_per_shape():
    T, E, K, D = 1024, 16, 4, 512  # noqa: N806
    keys = len(moe_combine._neffs)
    for seed in range(3):
        _run(_fused, *_routing(T, E, K, D, seed=seed), T)
    assert len(moe_combine._neffs) == keys + 2


def test_offset_views():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=3)
    out_u, dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    big_r = torch.cat([routed[:128], routed]).to(DEV)
    big_g = torch.cat([grad[:1], grad]).to(DEV)
    r = big_r.detach()[128:]
    r.requires_grad_(True)
    s = scores.to(DEV).requires_grad_(True)
    out = moe_combine.scaled_combine(r, s, token_idx.to(DEV), T)
    assert out is not None and r.storage_offset() != 0
    g = big_g[1:]
    assert g.storage_offset() != 0
    out.backward(g)
    torch.testing.assert_close(out.detach().cpu(), out_u, rtol=1.6e-2, atol=1e-2)
    assert _bits_equal(r.grad.cpu(), dr_u)
    assert _score_grads_equal(s.grad.cpu(), ds_u)


def test_async_collective_grad():
    from torch.distributed._functional_collectives import AsyncCollectiveTensor

    class _AsyncGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            return AsyncCollectiveTensor(g)

    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=4)
    out_u, dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    r = routed.to(DEV).requires_grad_(True)
    s = scores.to(DEV).requires_grad_(True)
    out = moe_combine.scaled_combine(r, s, token_idx.to(DEV), T)
    _AsyncGrad.apply(out).backward(grad.to(DEV))
    assert _bits_equal(r.grad.cpu(), dr_u)
    assert _score_grads_equal(s.grad.cpu(), ds_u)


def _runs(routed, scores, token_idx, grad, T):  # noqa: N803
    before = dict(moe_combine.stats)
    out_f, dr_f, _ds_f = _run(_fused, routed, scores, token_idx, grad, T)
    assert moe_combine.stats["fwd"] == before["fwd"] + 1
    assert moe_combine.stats["bwd"] == before["bwd"] + 1
    out_m, dr_m = _exact_model(routed, scores, token_idx, grad, T)
    assert _bits_equal(out_f, out_m)
    assert _bits_equal(dr_f, dr_m)


@pytest.mark.parametrize("D,runs", [(8191, True), (8192, True), (8193, False)])
def test_d_limit(D, runs):  # noqa: N803
    """D = 8192 runs the widest SBUF tiles with unroll 4 in both kernels. D = 8193 declines."""
    T, E, K = 256, 8, 4  # noqa: N806
    assert pick_unroll(T * K // (128 * moe_combine._GRID[0])) == 4
    routed, scores, token_idx, grad = _routing(T, E, K, D)
    if runs:
        _runs(routed, scores, token_idx, grad, T)
    else:
        _decline(routed.to(DEV), scores.to(DEV), token_idx.to(DEV), T)


@pytest.mark.parametrize("K,runs", [(15, True), (16, True), (17, False)])
def test_top_k_limit(K, runs):  # noqa: N803
    T = 256  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, 32, K, 128)
    if runs:
        _runs(routed, scores, token_idx, grad, T)
    else:
        _decline(routed.to(DEV), scores.to(DEV), token_idx.to(DEV), T)


@pytest.mark.parametrize("delta,runs", [(-1, False), (0, True), (1, False)])
def test_row_count_alignment(delta, runs):
    """N must be a multiple of 128 rows per program. Check one token below, at and above it."""
    K = 2  # noqa: N806
    T = 128 * moe_combine._GRID[0] + delta  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, 8, K, 256)
    if runs:
        _runs(routed, scores, token_idx, grad, T)
    else:
        _decline(routed.to(DEV), scores.to(DEV), token_idx.to(DEV), T)


def test_declines_empty_and_out_of_range_tokens():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, _grad = _routing(T, E, K, D)
    r, s = routed.to(DEV), scores.to(DEV)
    _decline(r[:0], s[:0], token_idx[:0].to(DEV), T)
    high = token_idx.clone()
    high[0] = T
    _decline(r, s, high.to(DEV), T)
    negative = token_idx.clone()
    negative[0] = -1
    _decline(r, s, negative.to(DEV), T)


def test_int32_token_index():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=5)
    out_f, dr_f, ds_f = _run(_fused, routed, scores, token_idx.to(torch.int32), grad, T)
    out_m, dr_m = _exact_model(routed, scores, token_idx, grad, T)
    assert _bits_equal(out_f, out_m)
    assert _bits_equal(dr_f, dr_m)
    _out_u, _dr_u, ds_u = _run(_unfused, routed, scores, token_idx, grad, T)
    assert _score_grads_equal(ds_f, ds_u)


def test_plan_cache_misses_on_in_place_index_change():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=6)
    i = token_idx.to(DEV)
    first = moe_combine.scaled_combine(routed.to(DEV), scores.to(DEV), i, T).cpu()
    perm = torch.randperm(T * K)
    i.copy_(token_idx[perm].to(DEV))
    second = moe_combine.scaled_combine(routed.to(DEV), scores.to(DEV), i, T).cpu()
    out_m, _dr_m = _exact_model(routed, scores, token_idx[perm], grad, T)
    assert _bits_equal(second, out_m)
    assert not _bits_equal(first, second)


def test_plan_cache_hit_reuses_the_table():
    T, E, K, D = 512, 8, 2, 256  # noqa: N806
    routed, scores, token_idx, _grad = _routing(T, E, K, D, seed=7)
    r, s, i = routed.to(DEV), scores.to(DEV), token_idx.to(DEV)
    moe_combine.scaled_combine(r, s, i, T)
    table = moe_combine._plan_cache.entry[2]
    moe_combine.scaled_combine(r, s, i, T)
    assert moe_combine._plan_cache.entry[2] is table


def test_padded_result_allows_in_place_add():
    """T = 320 pads the output to 512 rows. The caller can add to the result in place."""
    T, E, K, D = 320, 16, 4, 128  # noqa: N806
    routed, scores, token_idx, grad = _routing(T, E, K, D, seed=8)
    r = routed.to(DEV).requires_grad_(True)
    s = scores.to(DEV).requires_grad_(True)
    out = moe_combine.scaled_combine(r, s, token_idx.to(DEV), T)
    assert out.shape == (T, D)
    out += 1
    out.backward(grad.to(DEV))
    out_m, dr_m = _exact_model(routed, scores, token_idx, grad, T)
    assert _bits_equal(out.detach().cpu(), out_m + 1)
    assert _bits_equal(r.grad.cpu(), dr_m)

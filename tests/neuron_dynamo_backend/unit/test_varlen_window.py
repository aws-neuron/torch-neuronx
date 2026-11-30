"""CPU unit tests for the num_splits and window_size handling of varlen flash attention.

The small-window kernels are replaced by a CPU model of their contract (see ``_window_attn``), so
these tests check the routing, the masks, and the layouts around the kernels, against a reference
built as in the upstream PyTorch varlen tests.
"""

import math
import warnings

import pytest
import torch

from torch_neuronx.neuron_dynamo_backend import decompositions
from torch_neuronx.python_ops.nki_kernels import _window_attn
from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as vp


def _reference_keep(cu_q, cu_k, window_size, causal):
    """(total_q, total_k) keep-mask: the sequence blocks, then FlashAttention's window rule.

    A query i of a sequence keeps the keys from i - left to i + right, with the causal end aligned
    to the end of the key sequence, as in test_varlen_attention.py.
    """
    left, right = window_size
    if causal:
        right = 0
    keep = torch.zeros(int(cu_q[-1]), int(cu_k[-1]), dtype=torch.bool)
    for i in range(len(cu_q) - 1):
        q0, q1, k0, k1 = int(cu_q[i]), int(cu_q[i + 1]), int(cu_k[i]), int(cu_k[i + 1])
        qi = torch.arange(q1 - q0).view(-1, 1) + (k1 - k0) - (q1 - q0)
        kj = torch.arange(k1 - k0).view(1, -1)
        block = torch.ones(q1 - q0, k1 - k0, dtype=torch.bool)
        if left >= 0:
            block &= kj >= qi - left
        if right >= 0:
            block &= kj <= qi + right
        keep[q0:q1, k0:k1] = block
    return keep


def _reference_attention(q, k, v, keep, scale):
    """fp32 attention of packed (T, H, d) inputs under ``keep``: output (T, Hq, d), LSE (Hq, T)."""
    rep = q.shape[1] // k.shape[1]
    kk, vv = (x.float().repeat_interleave(rep, 1) for x in (k, v))
    s = torch.einsum("qhd,khd->hqk", q.float(), kk) * scale
    s = s.masked_fill(~keep, -math.inf)
    lse = torch.logsumexp(s, -1)
    out = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv)
    return out, lse


def _window_attn_model_forward(q, k, v, ids, scale, window, **kwargs):
    """CPU model of ``_window_attn.forward`` for one batch row: (B, Hq, T, d) out, (B, Hq, T)."""
    assert q.shape[0] == 1 and not kwargs
    p = torch.arange(q.shape[2])
    keep = (p.view(1, -1) <= p.view(-1, 1)) & (p.view(-1, 1) - p.view(1, -1) < window)
    keep &= ids.view(-1, 1) == ids.view(1, -1)
    rows = (x[0].transpose(0, 1) for x in (q, k, v))
    out, lse = _reference_attention(*rows, keep, scale)
    return out.transpose(0, 1).unsqueeze(0).to(q.dtype), lse.unsqueeze(0)


def _window_attn_model_backward(grad_out, q, k, v, out, lse, ids, scale, window, **kwargs):
    """CPU model of ``_window_attn.backward``: autograd through the forward model."""
    q, k, v = (x.detach().float().requires_grad_() for x in (q, k, v))
    out, _ = _window_attn_model_forward(q, k, v, ids, scale, window)
    return torch.autograd.grad(out, (q, k, v), grad_out.float())


@pytest.fixture
def lnc_1(monkeypatch):
    monkeypatch.setattr(decompositions, "get_logical_neuron_cores", lambda: 1)


class TestVarlenNumSplits:
    """num_splits of _flash_attention: 1 runs as None with one warning, other values raise."""

    @pytest.fixture(autouse=True)
    def _cpu_inputs_pass_checks(self, monkeypatch, lnc_1):
        monkeypatch.setattr(decompositions, "_varlen_check_device", lambda name, t: None)
        decompositions._warn_varlen_num_splits_one.cache_clear()

    @staticmethod
    def _check(num_splits):
        q, k, v = (torch.empty(256, 4, 64, dtype=torch.bfloat16) for _ in range(3))
        cu_seq = torch.tensor([0, 100, 256], dtype=torch.int32)
        decompositions._varlen_check_supported(q, k, v, cu_seq, cu_seq, num_splits=num_splits)

    def test_none_passes_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._check(None)

    def test_one_passes_and_warns_once(self):
        with pytest.warns(UserWarning, match="num_splits=1 runs as num_splits=None"):
            self._check(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._check(1)

    @pytest.mark.parametrize("num_splits", [0, 2, 8])
    def test_other_values_raise(self, num_splits):
        with pytest.raises(NotImplementedError, match=f"num_splits={num_splits} is not supported"):
            self._check(num_splits)


class TestVarlenResolveMask:
    @pytest.mark.parametrize(
        ("is_causal", "window_size", "expected"),
        [
            (False, (-1, -1), (False, 0)),
            (True, (-1, -1), (True, 0)),
            (False, (-1, 0), (True, 0)),
            (False, (None, None), (False, 0)),
            (False, (127, 0), (True, 128)),  # GPT-OSS sliding_window=128
            (True, (127, -1), (True, 128)),  # is_causal sets right to 0, as in FlashAttention
            (False, (0, 0), (True, 1)),
        ],
    )
    def test_supported(self, is_causal, window_size, expected):
        assert decompositions._varlen_resolve_mask(is_causal, *window_size) == expected

    @pytest.mark.parametrize("window_size", [(127, -1), (64, 64), (-1, 3), (-2, 0)])
    def test_unsupported_raise(self, window_size):
        with pytest.raises(NotImplementedError, match="window_size"):
            decompositions._varlen_resolve_mask(False, *window_size)

    @pytest.mark.parametrize("left", [0, 5, 127, 300])
    def test_window_counts_the_keys_upstream_keeps(self, left):
        """The window is the key count of a query deep inside its sequence, the query included."""
        cu = torch.tensor([0, 1024])
        keep = _reference_keep(cu, cu, (left, 0), causal=False)
        _, window = decompositions._varlen_resolve_mask(False, left, 0)
        assert int(keep[-1].sum()) == window


class TestVarlenKeyBoundsWindow:
    """The nkilib fallback bounds keep exactly the keys of the upstream window rule."""

    @staticmethod
    def _keep_from_bounds(cu_q, cu_k, q_len, k_len, window, bottom_right):
        lo, hi = decompositions._varlen_key_bounds(
            cu_q, cu_k, q_len, k_len, bottom_right_causal=bottom_right, window=window
        )
        kv = torch.arange(k_len, dtype=torch.float32).view(1, -1)
        keep = (kv >= lo.view(-1, 1)) & (kv < hi.view(-1, 1))
        if not bottom_right:
            # The kernel causal mask of one packing.
            keep &= kv <= torch.arange(q_len, dtype=torch.float32).view(-1, 1)
        return keep[: int(cu_q[-1]), : int(cu_k[-1])]

    @pytest.mark.parametrize("left", [0, 3, 127, 200])
    def test_same_packing(self, left):
        cu = torch.tensor([0, 100, 356, 384, 640], dtype=torch.int32)
        keep = self._keep_from_bounds(cu, cu, 640, 640, left + 1, bottom_right=False)
        assert torch.equal(keep, _reference_keep(cu, cu, (left, 0), causal=True))

    @pytest.mark.parametrize("left", [0, 3, 127])
    def test_bottom_right(self, left):
        cu_q = torch.tensor([0, 50, 250], dtype=torch.int32)
        cu_k = torch.tensor([0, 130, 384], dtype=torch.int32)
        keep = self._keep_from_bounds(cu_q, cu_k, 256, 384, left + 1, bottom_right=True)
        assert torch.equal(keep, _reference_keep(cu_q, cu_k, (left, 0), causal=True))

    def test_no_window_unchanged(self):
        cu = torch.tensor([0, 100, 256], dtype=torch.int32)
        with_zero = decompositions._varlen_key_bounds(cu, cu, 256, 256, window=0)
        default = decompositions._varlen_key_bounds(cu, cu, 256, 256)
        assert all(torch.equal(a, b) for a, b in zip(with_zero, default, strict=True))


class TestVarlenSequenceIds:
    def test_ids(self):
        cu = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
        ids = decompositions._varlen_sequence_ids(cu, 9)
        assert ids.dtype == torch.float32
        assert ids.tolist() == [0, 0, 0, 2, 2, 2, 2, 3, 3]


# GPT-OSS 20B attention per TP rank: 64 query and 8 key heads of dim 64 over TP 1, 4 and 8.
_GPT_OSS_HEADS = [(64, 8), (16, 2), (8, 1)]


class TestVarlenWindowRouting:
    @pytest.fixture(autouse=True)
    def _lnc(self, monkeypatch):
        monkeypatch.setattr(decompositions, "get_logical_neuron_cores", lambda: 2)

    @staticmethod
    def _route(hq=16, hkv=2, d=64, total=4096, window=128, dtype=torch.bfloat16, scale=0.125):
        q = torch.empty(total, hq, d, dtype=dtype)
        k = torch.empty(total, hkv, d, dtype=dtype)
        cu = torch.tensor([0, 1000, total], dtype=torch.int32)
        return decompositions._varlen_window_kernels(q, k, cu, cu, window, scale)

    @pytest.mark.parametrize(("hq", "hkv"), _GPT_OSS_HEADS)
    def test_gpt_oss_shapes_take_kernels(self, hq, hkv):
        assert self._route(hq=hq, hkv=hkv)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dtype": torch.float32},
            {"total": 4000},  # not whole 128-token tiles
            {"window": _window_attn.MAX_WINDOW + 1},
            {"window": 4096},  # not below the token count
            {"scale": 0.0},
            {"d": 80},
        ],
    )
    def test_other_calls_fall_back(self, kwargs):
        assert not self._route(**kwargs)

    def test_two_cu_seq_tensors_fall_back(self):
        q = torch.empty(4096, 16, 64, dtype=torch.bfloat16)
        k = torch.empty(4096, 2, 64, dtype=torch.bfloat16)
        cu = torch.tensor([0, 1000, 4096], dtype=torch.int32)
        assert not decompositions._varlen_window_kernels(q, k, cu, cu.clone(), 128, None)


class TestVarlenWindowAttention:
    """varlen_attention with a window, on a CPU model of the small-window kernels."""

    @pytest.fixture(autouse=True)
    def _model_kernels(self, monkeypatch, lnc_1):
        monkeypatch.setattr(_window_attn, "forward", _window_attn_model_forward)
        monkeypatch.setattr(_window_attn, "backward", _window_attn_model_backward)

    @pytest.mark.parametrize(("hq", "hkv"), [(8, 1), (4, 4)])
    @pytest.mark.parametrize("left", [0, 127])
    def test_forward_and_backward_match_reference(self, hq, hkv, left):
        torch.manual_seed(0)
        doc_lens = [100, 200, 3, 209]  # 512 tokens
        cu = torch.tensor([0, *torch.tensor(doc_lens).cumsum(0).tolist()], dtype=torch.int32)
        total, d, scale = sum(doc_lens), 64, 0.125
        q = torch.randn(total, hq, d).to(torch.bfloat16)
        k, v = (torch.randn(total, hkv, d).to(torch.bfloat16) for _ in range(2))
        causal, window = decompositions._varlen_resolve_mask(False, left, 0)
        assert decompositions._varlen_window_kernels(q, k, cu, cu, window, scale)

        out, lse = decompositions.varlen_attention(
            q, k, v, cu, cu, max(doc_lens), causal, scale, traced=False, window=window
        )
        keep = _reference_keep(cu, cu, (left, 0), causal=False)
        ref_out, ref_lse = _reference_attention(q, k, v, keep, scale)
        assert out.shape == q.shape and lse.shape == (hq, total)
        torch.testing.assert_close(out.float(), ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(lse, ref_lse, rtol=1e-5, atol=1e-5)

        grad_out = torch.randn_like(q)
        grads = decompositions.varlen_attention_backward(
            grad_out, q, k, v, out, lse, cu, cu, max(doc_lens), causal, scale, False, window
        )
        qr, kr, vr = (x.float().requires_grad_() for x in (q, k, v))
        ref = _reference_attention(qr, kr, vr, keep, scale)[0]
        ref_grads = torch.autograd.grad(ref, (qr, kr, vr), grad_out.float())
        for g, r, x in zip(grads, ref_grads, (q, k, v), strict=True):
            assert g.shape == x.shape
            torch.testing.assert_close(g.float(), r, rtol=1e-2, atol=1e-2)

    def test_window_past_the_tokens_is_causal(self, monkeypatch):
        """A window of at least the token count runs as plain causal attention."""
        calls = []
        monkeypatch.setattr(
            decompositions, "_varlen_kernels_measured", lambda *a: calls.append(a) or False
        )
        monkeypatch.setattr(
            decompositions, "_compute_varlen_attention_nki", lambda *a, **kw: ("nki", a[-1], kw)
        )
        q = torch.empty(256, 4, 64, dtype=torch.bfloat16)
        cu = torch.tensor([0, 256], dtype=torch.int32)
        result = decompositions.varlen_attention(q, q, q, cu, cu, 256, True, None, False, 256)
        assert result == ("nki", None, {"traced": False}) and calls


class TestVarlenEagerCu:
    """Eager cu_seq padding: pad sequences hold no tokens, so ids and bounds do not change."""

    def test_release_fast_path_flag_keeps_the_cu(self, monkeypatch):
        monkeypatch.setenv(vp.FAST_PATH_ENV, "0")
        cu = torch.arange(8, dtype=torch.int32) * 10
        assert decompositions._varlen_eager_cu(cu, 999) is cu

    @pytest.mark.skipif(not vp.fast_paths(), reason="checks the flex/varlen fast paths")
    @pytest.mark.parametrize(("batch", "bucket"), [(1, 8), (7, 8), (8, 16), (15, 16), (16, 32)])
    def test_pads_to_the_bucket(self, batch, bucket):
        cu = torch.arange(batch + 1, dtype=torch.int32) * 10
        padded = decompositions._varlen_eager_cu(cu, 999)
        assert padded.shape == (bucket + 1,) and padded.dtype == cu.dtype
        assert torch.equal(padded[: batch + 1], cu)
        assert bool((padded[batch + 1 :] == 999).all())

    @pytest.mark.parametrize("doc_lens", [[100, 200, 3, 209], [512], [1] * 9 + [503]])
    def test_sequence_ids_unchanged(self, doc_lens):
        cu = torch.tensor([0, *torch.tensor(doc_lens).cumsum(0).tolist()], dtype=torch.int32)
        total = sum(doc_lens) + 128  # tokens past cu[-1] form one more sequence
        ids = decompositions._varlen_sequence_ids(cu, total)
        padded = decompositions._varlen_sequence_ids(
            decompositions._varlen_eager_cu(cu, total), total
        )
        assert torch.equal(ids, padded)

    @pytest.mark.parametrize("window", [0, 128])
    @pytest.mark.parametrize("bottom_right", [False, True])
    def test_key_bounds_unchanged(self, window, bottom_right):
        cu_q = torch.tensor([0, 50, 250, 251], dtype=torch.int32)
        cu_k = torch.tensor([0, 130, 384, 390], dtype=torch.int32) if bottom_right else cu_q
        q_len, k_len = 256, 512 if bottom_right else 256
        args = {"bottom_right_causal": bottom_right, "window": window}
        ref = decompositions._varlen_key_bounds(cu_q, cu_k, q_len, k_len, **args)
        padded = decompositions._varlen_bounds_cu(cu_q, cu_k, q_len, k_len, traced=False)
        rows = (9,) if vp.fast_paths() else cu_q.shape
        assert padded[0].shape == rows and (padded[1] is padded[0]) == (not bottom_right)
        got = decompositions._varlen_key_bounds(*padded, q_len, k_len, **args)
        assert all(torch.equal(a, b) for a, b in zip(got, ref, strict=True))

    def test_traced_keeps_cu(self):
        cu = torch.tensor([0, 100, 256], dtype=torch.int32)
        cu_q, cu_k = decompositions._varlen_bounds_cu(cu, cu, 256, 256, traced=True)
        assert cu_q is cu and cu_k is cu


class TestFlexVarlenFastPathFlag:
    """TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0 gives the varlen plan of release 2.34."""

    @pytest.mark.parametrize(
        ("value", "fast"),
        [(None, True), ("1", True), ("true", True), ("0", False), ("false", False)],
    )
    def test_reads_the_env(self, monkeypatch, value, fast):
        if value is None:
            monkeypatch.delenv(vp.FAST_PATH_ENV, raising=False)
        else:
            monkeypatch.setenv(vp.FAST_PATH_ENV, value)
        assert vp.fast_paths() is fast

    @pytest.mark.parametrize("fast", [True, False], ids=["fast", "release"])
    def test_traced_constant_max_q(self, monkeypatch, fast):
        monkeypatch.setenv(vp.FAST_PATH_ENV, "1" if fast else "0")
        assert vp._static_max_q(4096) == (4096 if fast else None)
        assert vp._static_max_q(True) is None

    @pytest.mark.parametrize("fast", [True, False], ids=["fast", "release"])
    def test_traced_call_plan(self, monkeypatch, fast):
        monkeypatch.setenv(vp.FAST_PATH_ENV, "1" if fast else "0")
        monkeypatch.setattr(vp, "_plan_cached", lambda *args: "flat")
        q = torch.empty(4096, 8, 128, dtype=torch.bfloat16)
        cu = torch.tensor([0, 4096], dtype=torch.int32)
        assert vp.plan(q, q, q, cu, cu, 4096, True, traced=True) == ("flat" if fast else None)
        assert vp.plan(q, q, q, cu, cu, 4096, True, traced=False) == "flat"

    @pytest.mark.parametrize("fast", [True, False], ids=["fast", "release"])
    def test_prewarm_length(self, monkeypatch, fast):
        # k = 2: a call warms the nkilib path up to 2 x 4096 tokens, or 2 x 8192 in release 2.34.
        monkeypatch.setenv(vp.FAST_PATH_ENV, "1" if fast else "0")
        monkeypatch.setattr(vp, "get_logical_neuron_cores", lambda: 1)
        q = torch.empty(12288, 8, 128, dtype=torch.bfloat16)
        assert vp._fallback_reachable(q, lambda heads, d: 2) is not fast

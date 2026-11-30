"""
Unit tests for the sliding-window rewrite of the SdpaCausalMaskRewrite fx pass.
"""

import logging

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.fx.passes.infra.pass_manager import PassManager

from tests.neuron_dynamo_backend.unit.utils.test_utils import (
    CapturedGraphs,
    _make_capture_backend,
    get_aot_graphs,
)
from torch_neuronx.neuron_dynamo_backend import sdpa_sliding_window as swa
from torch_neuronx.neuron_dynamo_backend.fx.passes import sdpa_causal_mask
from torch_neuronx.neuron_dynamo_backend.fx.passes.sdpa_causal_mask import (
    SdpaCausalMaskRewrite,
)

_SDPA = torch._C._nn.scaled_dot_product_attention
B, H, L, E, W = 1, 2, 512, 64, 127


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "1")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    # A neuronx-cc release that takes every window. TestCompilerRelease sets older releases.
    monkeypatch.setenv("NEURONXCC_VERSION", "2.29.0.0")
    swa._neuronxcc_release.cache_clear()
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
    swa._neuronxcc_release.cache_clear()


def _set_neuronxcc_version(monkeypatch, version):
    monkeypatch.setenv("NEURONXCC_VERSION", version)
    swa._neuronxcc_release.cache_clear()


def _band(length, window):
    rows = torch.arange(length).unsqueeze(-1)
    cols = torch.arange(length).unsqueeze(0)
    return (cols <= rows) & (rows - cols <= window)


def _qkv(length=L, heads=H, kv_heads=None, dtype=torch.bfloat16, dim=E, batch=B):
    torch.manual_seed(0)
    kv_heads = heads if kv_heads is None else kv_heads
    return (
        torch.randn(batch, heads, length, dim, dtype=dtype),
        torch.randn(batch, kv_heads, length, dim, dtype=dtype),
        torch.randn(batch, kv_heads, length, dim, dtype=dtype),
    )


def _qkv_grad(**kwargs):
    return tuple(x.requires_grad_(True) for x in _qkv(**kwargs))


def _meta(heads=H, kv_heads=None, length=L, width=None, dim=E, dtype=torch.bfloat16):
    kv_heads = heads if kv_heads is None else kv_heads
    width = length if width is None else width
    return (
        torch.empty(B, heads, length, dim, dtype=dtype, device="meta"),
        torch.empty(B, kv_heads, width, dim, dtype=dtype, device="meta"),
        torch.empty(B, kv_heads, width, dim, dtype=dtype, device="meta"),
    )


class BandMask(nn.Module):
    """A causal sliding-window keep-mask, in the flash-attn convention ``i - j <= window``."""

    def __init__(self, window=W, scale=None, enable_gqa=False):
        super().__init__()
        self.window, self.scale, self.enable_gqa = window, scale, enable_gqa

    def forward(self, q, k, v):
        length, width = q.shape[-2], k.shape[-2]
        rows = (width - length) + torch.arange(length, device=q.device).unsqueeze(1)
        cols = torch.arange(width, device=q.device).unsqueeze(0)
        mask = (cols <= rows) & ((rows - cols) <= self.window)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=self.scale, enable_gqa=self.enable_gqa
        )


class HfWindowMask(nn.Module):
    """A Hugging Face style mask: ``sliding_window=W`` keeps ``i - j < W``.

    ``kind`` is "bool" for the keep-mask, or "min" or "-inf" for the additive float
    mask. ``shape`` is the mask shape that SDPA broadcasts.
    """

    def __init__(self, sliding_window=W + 1, kind="bool", shape="b1ll"):
        super().__init__()
        self.sliding_window, self.kind, self.shape = sliding_window, kind, shape

    def forward(self, q, k, v):
        batch, length = q.shape[0], q.shape[-2]
        rows = torch.arange(length, device=q.device).unsqueeze(1)
        cols = torch.arange(length, device=q.device).unsqueeze(0)
        mask = (cols <= rows) & (cols > rows - self.sliding_window)
        if self.kind != "bool":
            dropped = torch.finfo(q.dtype).min if self.kind == "min" else float("-inf")
            full = torch.full((length, length), dropped, dtype=q.dtype, device=q.device)
            mask = full.masked_fill(mask, 0.0)
        if self.shape == "11ll":
            mask = mask[None, None]
        elif self.shape == "b1ll":
            mask = mask[None, None].expand(batch, 1, length, length)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class FloatMask(nn.Module):
    """An additive float mask: 0 where the band keeps a key, ``dropped`` elsewhere.

    ``second`` replaces ``dropped`` on the diagonal next to the band.
    """

    def __init__(self, dropped=float("-inf"), window=W, second=None):
        super().__init__()
        self.dropped, self.window, self.second = dropped, window, second

    def forward(self, q, k, v):
        rows = torch.arange(q.shape[-2], device=q.device).unsqueeze(1)
        cols = torch.arange(k.shape[-2], device=q.device).unsqueeze(0)
        keep = (cols <= rows) & ((rows - cols) <= self.window)
        mask = torch.where(keep, 0.0, self.dropped)
        if self.second is not None:
            mask = torch.where(rows - cols == self.window + 1, self.second, mask)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))


class PerBatchMask(nn.Module):
    """Batch row 0 has a window of 127 and batch row 1 has a window of 255."""

    def forward(self, q, k, v):
        rows = torch.arange(q.shape[-2], device=q.device).unsqueeze(1)
        cols = torch.arange(k.shape[-2], device=q.device).unsqueeze(0)
        windows = torch.tensor([127, 255], device=q.device).view(2, 1, 1, 1)
        mask = (cols <= rows) & ((rows - cols) <= windows)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class CheckpointedBandMask(nn.Module):
    """The attention runs inside a torch.utils.checkpoint region, as in activation checkpointing."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, q, k, v):
        return torch.utils.checkpoint.checkpoint(self.inner, q, k, v, use_reentrant=False)


class BandDropout(nn.Module):
    def forward(self, q, k, v):
        rows = torch.arange(q.shape[-2], device=q.device).unsqueeze(1)
        cols = torch.arange(k.shape[-2], device=q.device).unsqueeze(0)
        mask = (cols <= rows) & ((rows - cols) <= W)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.5)


def _pre_aot_with_grad(model, *inputs):
    """Capture the pre-AOT graph with grad enabled, so that a checkpoint region stays a region."""
    captured = CapturedGraphs()
    torch.compile(model, backend=_make_capture_backend(captured))(*inputs)
    return captured.pre_aot_graph


def _run_pass(model, *inputs, grad=False):
    gm = (
        _pre_aot_with_grad(model, *inputs) if grad else get_aot_graphs(model, *inputs).pre_aot_graph
    )
    assert gm is not None, "pre-AOT graph was not captured"
    gm = PassManager(passes=[SdpaCausalMaskRewrite()])(gm).graph_module
    gm.graph.lint()
    return gm


def _nodes(gm):
    """Every node of ``gm`` and of its submodule graphs."""
    for module in gm.modules():
        if isinstance(module, torch.fx.GraphModule):
            yield from module.graph.nodes


def _window_calls(gm):
    return [
        n
        for n in _nodes(gm)
        if n.op == "call_function" and n.target is swa.sliding_window_attention
    ]


def _sdpa_calls(gm):
    return [n for n in _nodes(gm) if n.op == "call_function" and n.target is _SDPA]


def _assert_window(gm, window):
    (node,) = _window_calls(gm)
    assert not _sdpa_calls(gm)
    assert node.args[3] == window


def _assert_kept(gm):
    assert not _window_calls(gm)
    assert len(_sdpa_calls(gm)) == 1


class TestWindowOf:
    @pytest.mark.parametrize(("length", "window"), [(8, 1), (8, 3), (8, 6), (256, 64), (2048, 512)])
    def test_band_gives_its_window(self, length, window):
        assert swa.window_of(_band(length, window)) == window

    @pytest.mark.parametrize("window", [7, 8, 100])
    def test_full_causal_is_not_a_window(self, window):
        assert swa.window_of(_band(8, window)) is None

    def test_window_zero_is_not_a_window(self):
        assert swa.window_of(_band(8, 0)) is None

    def test_one_wrong_cell_is_not_a_window(self):
        keep = _band(16, 4)
        keep[9, 2] = True
        assert swa.window_of(keep) is None

    def test_non_causal_band_is_not_a_window(self):
        rows = torch.arange(16).unsqueeze(-1)
        cols = torch.arange(16).unsqueeze(0)
        assert swa.window_of((rows - cols).abs() <= 4) is None

    def test_non_square_or_non_bool_is_not_a_window(self):
        assert swa.window_of(_band(16, 4)[:8]) is None
        assert swa.window_of(_band(16, 4).float()) is None

    @pytest.mark.parametrize("cell", [(0, 1), (9, 2), (63, 0), (63, 63)])
    def test_the_check_compares_each_block_of_rows(self, monkeypatch, cell):
        """Blocks of 3 rows: a wrong cell in any block gives None."""
        monkeypatch.setattr(sdpa_causal_mask, "_BLOCK_CELLS", 3 * 64)
        keep = _band(64, 4)
        assert swa.window_of(keep) == 4
        keep[cell] = ~keep[cell]
        assert swa.window_of(keep) is None

    @pytest.mark.parametrize("window", [0, 5, 62])
    def test_is_band_matches_only_its_window(self, window):
        assert sdpa_causal_mask.is_band(_band(64, window), window)
        assert not sdpa_causal_mask.is_band(_band(64, window), window + 1)

    def test_is_band_with_a_full_window_is_tril(self):
        tril = torch.ones(64, 64, dtype=torch.bool).tril()
        assert sdpa_causal_mask.is_band(tril, 63)
        assert sdpa_causal_mask.is_band(tril, 100)
        assert not sdpa_causal_mask.is_band(tril, 62)


class TestRejection:
    """The kernel gates, on meta tensors."""

    @pytest.mark.parametrize("dim", [64, 128])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("scale", [None, 0.1])
    def test_supported_operands_pass(self, dim, dtype, scale):
        assert swa.sliding_window_rejection(*_meta(dim=dim, dtype=dtype), scale, False, W) is None

    def test_work_that_does_not_divide_by_the_core_count_passes(self):
        """B * H_kv = 3 with two logical cores: the backward launches gridless."""
        assert swa.sliding_window_rejection(*_meta(heads=3), None, False, W) is None

    @pytest.mark.parametrize(
        ("operands", "scale", "gqa", "reason"),
        [
            pytest.param(_meta(heads=4, kv_heads=2), None, False, "enable_gqa", id="no-gqa"),
            pytest.param(_meta(width=1024), None, False, "differ", id="kv-cache"),
            pytest.param(_meta(dtype=torch.float16), None, False, "forward", id="float16"),
            pytest.param(_meta(length=200), None, False, "length 200", id="length-200"),
            pytest.param(_meta(length=384), None, False, "length 384", id="length-384"),
            pytest.param(_meta(length=1100), None, False, "length 1100", id="length-1100"),
            pytest.param(_meta(length=1152), None, False, "length 1152", id="length-1152"),
            pytest.param(_meta(), 0.0, False, "forward", id="scale-zero"),
        ],
    )
    def test_each_gate_gives_its_reason(self, operands, scale, gqa, reason):
        assert reason in swa.sliding_window_rejection(*operands, scale, gqa, W)

    @pytest.mark.parametrize("length", [256, 1024, 1536])
    def test_kernel_lengths_pass(self, length):
        assert swa.sliding_window_rejection(*_meta(length=length), None, False, W) is None

    def test_training_checks_the_backward_gate(self, monkeypatch):
        monkeypatch.setattr(swa, "_can_use_nki_flash_attention_backward", lambda *_a, **_k: False)
        assert "backward" in swa.sliding_window_rejection(*_meta(), None, False, W)
        assert swa.sliding_window_rejection(*_meta(), None, False, W, training=False) is None

    @pytest.mark.parametrize(
        ("operands", "scale", "reason"),
        [
            pytest.param(_meta(length=1152), None, "length 1152", id="length-1152"),
            pytest.param(_meta(dtype=torch.float16), None, "forward", id="float16"),
            pytest.param(_meta(), 0.0, "forward", id="scale-zero"),
            pytest.param(_meta(width=1024), None, "differ", id="kv-cache"),
        ],
    )
    def test_inference_keeps_the_forward_gates(self, operands, scale, reason):
        assert reason in swa.sliding_window_rejection(*operands, scale, False, W, training=False)


class TestCompilerRelease:
    """A neuronx-cc release before 2.29 gives wrong gradients for some windows."""

    @pytest.mark.parametrize(
        ("version", "release"),
        [
            pytest.param("2.28.7631.0", (2, 28), id="sdk-2.33"),
            pytest.param("2.29.0.0", (2, 29), id="2.29"),
            pytest.param("2.0.1.0a0+0123abcd", None, id="development-build"),
            pytest.param("", None, id="empty"),
            pytest.param("unknown", None, id="unreadable"),
        ],
    )
    def test_the_release_is_read_from_the_version(self, monkeypatch, version, release):
        _set_neuronxcc_version(monkeypatch, version)
        assert swa._neuronxcc_release() == release

    def test_an_old_release_rejects_training_with_513_keys(self, monkeypatch):
        _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        reason = swa.sliding_window_rejection(*_meta(length=1024), None, False, 512)
        assert reason == "training with 513 keys needs Neuron SDK 2.34 or later (neuronx-cc 2.29)"

    @pytest.mark.parametrize("window", [127, 511])
    def test_an_old_release_accepts_training_with_a_multiple_of_128_keys(self, monkeypatch, window):
        _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        assert swa.sliding_window_rejection(*_meta(length=1024), None, False, window) is None

    def test_an_old_release_accepts_inference_with_513_keys(self, monkeypatch):
        _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        operands = _meta(length=1024)
        assert swa.sliding_window_rejection(*operands, None, False, 512, training=False) is None

    @pytest.mark.parametrize("version", ["2.29.0.0", "2.30.1.0", "2.0.1.0a0+0123abcd", ""], ids=str)
    def test_other_versions_accept_training_with_513_keys(self, monkeypatch, version):
        _set_neuronxcc_version(monkeypatch, version)
        assert swa.sliding_window_rejection(*_meta(length=1024), None, False, 512) is None

    def test_an_old_release_keeps_the_mask_for_training_with_513_keys(self, monkeypatch):
        _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        model = BandMask(window=512)
        _assert_kept(_run_pass(model, *_qkv_grad(length=1024), grad=True))
        _assert_window(_run_pass(model, *_qkv(length=1024)), 512)
        _assert_window(_run_pass(BandMask(window=511), *_qkv_grad(length=1024), grad=True), 511)

    def test_the_debug_log_gives_the_release_gate(self, monkeypatch, caplog):
        _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        with caplog.at_level(logging.DEBUG, logger=SdpaCausalMaskRewrite.__module__):
            _assert_kept(_run_pass(BandMask(window=512), *_qkv_grad(length=1024), grad=True))
        assert "the window is 512, but training with 513 keys needs Neuron SDK 2.34" in caplog.text


class TestRewrite:
    def test_band_mask_calls_the_kernels(self):
        gm = _run_pass(BandMask(), *_qkv())
        _assert_window(gm, W)
        (node,) = _window_calls(gm)
        assert node.kwargs == {"scale": None}

    def test_scale_is_kept(self):
        gm = _run_pass(BandMask(scale=0.25), *_qkv())
        (node,) = _window_calls(gm)
        assert node.kwargs == {"scale": 0.25}

    def test_mask_producers_are_erased(self):
        gm = _run_pass(BandMask(), *_qkv())
        targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
        assert torch.arange not in targets

    @pytest.mark.parametrize("dim", [64, 128])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_head_dims_and_dtypes_call_the_kernels(self, dim, dtype):
        _assert_window(_run_pass(BandMask(window=255), *_qkv(dim=dim, dtype=dtype)), 255)

    def test_band_mask_in_a_checkpoint_region_calls_the_kernels(self):
        q, k, v = (x.requires_grad_(True) for x in _qkv())
        gm = _run_pass(CheckpointedBandMask(BandMask()), q, k, v, grad=True)
        hops = [
            n for n in _nodes(gm) if n.target is torch.ops.higher_order.tag_activation_checkpoint
        ]
        assert hops, "the checkpoint region was not captured as a region"
        _assert_window(gm, W)

    def test_gqa_calls_the_kernels(self):
        _assert_window(_run_pass(BandMask(enable_gqa=True), *_qkv(heads=4, kv_heads=2)), W)

    def test_work_that_does_not_divide_by_the_core_count_calls_the_kernels(self):
        _assert_window(_run_pass(BandMask(), *_qkv(heads=3)), W)

    @pytest.mark.parametrize(
        ("window", "length"),
        [
            pytest.param(128, L, id="window-of-129-keys"),
            pytest.param(63, L, id="window-of-64-keys"),
            pytest.param(512, 1024, id="window-of-513-keys"),
        ],
    )
    def test_training_takes_every_window(self, window, length):
        """With neuronx-cc 2.29 or later, attention_bwd takes any number of keys."""
        model = BandMask(window=window)
        _assert_window(_run_pass(model, *_qkv_grad(length=length), grad=True), window)
        _assert_window(_run_pass(model, *_qkv(length=length)), window)


class TestAOTAutogradCache:
    """The rewrite target is an OpOverload, so AOTAutogradCache accepts the graph."""

    def test_a_rewritten_graph_is_cacheable(self):
        from torch._functorch._aot_autograd.autograd_cache import check_cacheable

        gm = _run_pass(BandMask(), *_qkv())
        _assert_window(gm, W)
        check_cacheable(gm)

    def test_a_rewritten_checkpoint_region_is_cacheable(self):
        from torch._functorch._aot_autograd.autograd_cache import check_cacheable

        q, k, v = (x.requires_grad_(True) for x in _qkv())
        gm = _run_pass(CheckpointedBandMask(BandMask()), q, k, v, grad=True)
        _assert_window(gm, W)
        check_cacheable(gm)


class TestConventions:
    """``i - j <= w`` (flash-attn) and ``i - j < W`` (Hugging Face) give one plane if W = w + 1."""

    @pytest.mark.parametrize(("length", "sliding_window"), [(512, 128), (1024, 512)])
    def test_hf_sliding_window_gives_w_minus_one(self, length, sliding_window):
        gm = _run_pass(HfWindowMask(sliding_window), *_qkv(length=length))
        _assert_window(gm, sliding_window - 1)

    def test_an_hf_window_of_513_keys_calls_the_kernels_for_training(self):
        _assert_window(_run_pass(HfWindowMask(513), *_qkv_grad(length=1024), grad=True), 512)

    def test_an_hf_window_of_513_keys_calls_the_kernels_for_inference(self):
        _assert_window(_run_pass(HfWindowMask(513), *_qkv(length=1024)), 512)


class TestMaskShapes:
    @pytest.mark.parametrize("shape", ["ll", "11ll", "b1ll"])
    def test_a_broadcast_mask_calls_the_kernels(self, shape):
        _assert_window(_run_pass(HfWindowMask(shape=shape), *_qkv(batch=2)), W)

    def test_a_mask_that_varies_per_batch_is_kept(self):
        _assert_kept(_run_pass(PerBatchMask(), *_qkv(batch=2)))


class TestFloatMasks:
    """An additive float mask with only 0 and one masked value of -inf or finfo.min."""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("kind", ["min", "-inf"])
    def test_an_hf_float_mask_calls_the_kernels(self, dtype, kind):
        _assert_window(_run_pass(HfWindowMask(kind=kind), *_qkv(dtype=dtype)), W)

    def test_a_zero_and_negative_infinity_mask_calls_the_kernels(self):
        _assert_window(_run_pass(FloatMask(), *_qkv()), W)

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(FloatMask(dropped=-1e4), id="finite-bias"),
            pytest.param(
                FloatMask(dropped=torch.finfo(torch.bfloat16).min / 2), id="half-of-finfo-min"
            ),
            pytest.param(FloatMask(second=torch.finfo(torch.bfloat16).min), id="two-masked-values"),
            pytest.param(FloatMask(second=-1.0), id="a-bias-next-to-the-band"),
            pytest.param(FloatMask(dropped=float("nan")), id="nan"),
        ],
    )
    def test_a_float_mask_with_other_values_is_kept(self, model):
        _assert_kept(_run_pass(model, *_qkv()))

    def test_a_float_causal_mask_is_kept(self):
        """The causal rewrite reads only a bool mask, and a causal plane is not a window."""
        gm = _run_pass(FloatMask(window=L), *_qkv())
        _assert_kept(gm)
        (node,) = _sdpa_calls(gm)
        assert node.kwargs.get("is_causal") is not True


class TestMaskIsKept:
    @pytest.mark.parametrize(
        ("model", "qkv"),
        [
            pytest.param(BandMask(), _qkv(length=200), id="length-not-a-multiple-of-128"),
            pytest.param(BandMask(), _qkv(dtype=torch.float16), id="float16"),
            pytest.param(BandMask(scale=0.0), _qkv(), id="scale-zero"),
            pytest.param(BandDropout(), _qkv(), id="dropout"),
        ],
    )
    def test_mask_is_kept(self, model, qkv):
        _assert_kept(_run_pass(model, *qkv))

    def test_operands_that_the_backward_gate_rejects_are_kept_for_training(self, monkeypatch):
        monkeypatch.setattr(swa, "_can_use_nki_flash_attention_backward", lambda *_a, **_k: False)
        _assert_kept(_run_pass(BandMask(), *_qkv_grad(), grad=True))
        _assert_window(_run_pass(BandMask(), *_qkv()), W)

    def test_one_operand_that_requires_grad_makes_the_graph_training(self, monkeypatch):
        monkeypatch.setattr(swa, "_can_use_nki_flash_attention_backward", lambda *_a, **_k: False)
        q, k, v = _qkv()
        _assert_kept(_run_pass(BandMask(), q, k, v.requires_grad_(True), grad=True))

    @pytest.mark.parametrize("length", [1100, 1152])
    def test_an_unaligned_length_keeps_the_mask_if_the_sdpa_gates_accept_it(
        self, monkeypatch, length
    ):
        """An SDPA gate that pads a length accepts it. The kernels get the real length."""
        monkeypatch.setattr(swa, "_can_use_nki_flash_attention", lambda *_a, **_k: True)
        monkeypatch.setattr(swa, "_can_use_nki_flash_attention_backward", lambda *_a, **_k: True)
        _assert_kept(_run_pass(BandMask(), *_qkv(length=length)))

    def test_disabled_nki_sdpa_keeps_the_mask(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "0")
        _assert_kept(_run_pass(BandMask(), *_qkv()))

    def test_a_raise_in_the_window_rewrite_keeps_the_mask(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("induced")

        monkeypatch.setattr(swa, "window_of", boom)
        _assert_kept(_run_pass(BandMask(), *_qkv()))

    def test_the_debug_log_gives_the_gate(self, caplog):
        with caplog.at_level(logging.DEBUG, logger=SdpaCausalMaskRewrite.__module__):
            _assert_kept(_run_pass(BandMask(), *_qkv(length=200)))
        assert "the window is 127, but the sequence length 200 is not 128, 256" in caplog.text


def _tiny_mistral(sliding_window):
    transformers = pytest.importorskip("transformers")
    config = transformers.MistralConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        max_position_embeddings=1024,
        use_cache=False,
        attn_implementation="sdpa",
    )
    return transformers.MistralForCausalLM(config)


class TestHuggingFace:
    """Hugging Face builds the sliding-window mask in the model. The weights are random."""

    def test_a_tiny_mistral_calls_the_kernels(self):
        model = _tiny_mistral(sliding_window=128).to(torch.bfloat16)
        gm = _run_pass(model, torch.randint(0, 128, (2, 512)))
        assert [n.args[3] for n in _window_calls(gm)] == [127, 127]
        assert not _sdpa_calls(gm)

    def test_a_tiny_mistral_with_a_window_of_100_keys_calls_the_kernels_for_training(self):
        model = _tiny_mistral(sliding_window=100).to(torch.bfloat16)
        gm = _run_pass(model, torch.randint(0, 128, (2, 512)), grad=True)
        assert [n.args[3] for n in _window_calls(gm)] == [99, 99]
        assert not _sdpa_calls(gm)

    def test_a_tiny_mistral_with_a_window_of_100_keys_calls_the_kernels_for_inference(self):
        model = _tiny_mistral(sliding_window=100).to(torch.bfloat16)
        gm = _run_pass(model, torch.randint(0, 128, (2, 512)))
        assert [n.args[3] for n in _window_calls(gm)] == [99, 99]


class TestOpFallback:
    """The op checks the backward gates when autograd needs a backward."""

    @pytest.mark.parametrize("gate", ["backward-gate", "old-release"])
    def test_operands_that_a_training_gate_rejects_give_sdpa_with_the_mask(self, monkeypatch, gate):
        def no_kernels(*_args):
            raise AssertionError("the op called the kernels")

        monkeypatch.setattr(swa._SlidingWindowAttention, "apply", no_kernels)
        if gate == "backward-gate":
            monkeypatch.setattr(
                swa, "_can_use_nki_flash_attention_backward", lambda *_a, **_k: False
            )
        else:
            # The window of 128 has 129 keys.
            _set_neuronxcc_version(monkeypatch, "2.28.7631.0")
        q, k, v = (x.float() for x in _qkv())
        grad_out = torch.randn_like(q)
        results = []
        for fn in (
            lambda q, k, v: swa.sliding_window_attention(q, k, v, 128, 0.2),
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, _band(L, 128), scale=0.2),
        ):
            leaves = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
            out = fn(*leaves)
            out.backward(grad_out)
            results.append([out.detach(), *(x.grad for x in leaves)])
        for got, ref in zip(*results, strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)

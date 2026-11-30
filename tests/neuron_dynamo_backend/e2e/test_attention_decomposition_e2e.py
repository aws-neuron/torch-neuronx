# ruff: noqa: N806

"""
Unit tests for attention decomposition (SDPA forward and backward)
"""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch.nn.attention import SDPBackend, sdpa_kernel

# =============================================================================
# Test Configuration
# =============================================================================


@dataclass
class SDPAConfig:
    """Configuration for a single SDPA test case."""

    dtype: torch.dtype
    shape: tuple  # (batch, q_heads, kv_heads, seq_len, head_dim)
    is_causal: bool
    dropout_p: float
    scale: float | None  # None means use default
    attn_bias: bool
    rtol: float
    atol: float


# Curated list of test configurations covering parameter space
SDPA_TEST_CONFIGS = [
    # === Basic dtype coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 4, 8), False, 0.0, None, False, 1e-3, 1e-4),
        id="f32-basic",
    ),
    pytest.param(
        SDPAConfig(torch.float16, (1, 2, 2, 4, 8), False, 0.0, None, False, 5e-2, 5e-2),
        id="f16-basic",
    ),
    pytest.param(
        SDPAConfig(torch.bfloat16, (1, 2, 2, 4, 8), False, 0.0, None, False, 5e-2, 5e-2),
        id="bf16-basic",
    ),
    # === Shape coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (2, 4, 4, 8, 16), False, 0.0, None, False, 1e-3, 1e-4),
        id="f32-standard",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (2, 8, 1, 12, 16), False, 0.0, None, False, 1e-3, 1e-4),
        id="f32-mqa",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (2, 8, 2, 10, 16), False, 0.0, None, False, 1e-3, 1e-4),
        id="f32-gqa",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (1, 4, 4, 6, 12), False, 0.0, None, False, 1e-3, 1e-4),
        id="f32-non_pow2",
    ),
    # === Causal mask coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 6, 8), True, 0.0, None, False, 1e-3, 1e-4),
        id="f32-causal",
    ),
    pytest.param(
        SDPAConfig(torch.float16, (2, 4, 4, 8, 16), True, 0.0, None, False, 5e-2, 5e-2),
        id="f16-causal",
    ),
    # === Dropout coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 4, 8), False, 0.3, None, False, 1e-3, 1e-4),
        id="f32-drop30",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (2, 4, 4, 8, 16), False, 0.5, None, False, 1e-3, 1e-4),
        id="f32-drop50",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 4, 8), False, 1.0, None, False, 1e-3, 1e-4),
        id="f32-drop100",
    ),
    # === Custom scale coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 4, 8), False, 0.0, 0.25, False, 1e-3, 1e-4),
        id="f32-scale25",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 4, 8), False, 0.0, 0.5, False, 1e-3, 1e-4),
        id="f32-scale50",
    ),
    # === Attention bias coverage ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 6, 8), False, 0.0, None, True, 1e-3, 1e-4),
        id="f32-bias",
    ),
    pytest.param(
        SDPAConfig(torch.float16, (1, 2, 2, 6, 8), False, 0.0, None, True, 5e-2, 5e-2),
        id="f16-bias",
    ),
    # === Combined configurations ===
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 6, 8), True, 0.3, None, False, 1e-3, 1e-4),
        id="f32-causal-drop",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (2, 4, 4, 8, 16), True, 0.0, 0.25, False, 1e-3, 1e-4),
        id="f32-causal-scale",
    ),
    pytest.param(
        SDPAConfig(torch.float32, (1, 2, 2, 6, 8), False, 0.3, 0.25, False, 1e-3, 1e-4),
        id="f32-drop-scale",
    ),
    pytest.param(
        SDPAConfig(torch.float16, (2, 4, 4, 8, 16), True, 0.3, None, False, 5e-2, 5e-2),
        id="f16-causal-drop",
    ),
    pytest.param(
        SDPAConfig(torch.bfloat16, (2, 8, 2, 10, 16), True, 0.0, None, False, 5e-2, 5e-2),
        id="bf16-gqa-causal",
    ),
]


class TestSDPAForward:
    """Forward-only tests for SDPA decomposition (no gradient computation)"""

    @pytest.mark.parametrize("config", SDPA_TEST_CONFIGS)
    def test_sdpa_forward(self, config: SDPAConfig):
        """Test SDPA forward with various configurations."""
        batch_size, q_heads, kv_heads, seq_len, head_dim = config.shape
        torch.manual_seed(42)

        query = torch.randn(batch_size, q_heads, seq_len, head_dim, dtype=config.dtype)
        key = torch.randn(batch_size, kv_heads, seq_len, head_dim, dtype=config.dtype)
        value = torch.randn(batch_size, kv_heads, seq_len, head_dim, dtype=config.dtype)
        attn_bias = (
            torch.randn(batch_size, q_heads, seq_len, seq_len, dtype=config.dtype)
            if config.attn_bias
            else None
        )

        # Build kwargs for SDPA
        sdpa_kwargs = {
            "is_causal": config.is_causal,
            "dropout_p": config.dropout_p,
            "enable_gqa": True,
        }
        if config.scale is not None:
            sdpa_kwargs["scale"] = config.scale
        if attn_bias is not None:
            sdpa_kwargs["attn_mask"] = attn_bias

        with torch.no_grad():
            torch.manual_seed(42)
            output_cpu = F.scaled_dot_product_attention(query, key, value, **sdpa_kwargs)

        with torch.no_grad():
            # Create compiled function with captured kwargs
            if attn_bias is not None:
                compiled_fn = torch.compile(
                    lambda q, k, v, bias: F.scaled_dot_product_attention(
                        q, k, v, **{**sdpa_kwargs, "attn_mask": bias}
                    ),
                    backend="neuron",
                )
                torch.manual_seed(42)
                output_neuron = compiled_fn(
                    query.clone().to("neuron"),
                    key.clone().to("neuron"),
                    value.clone().to("neuron"),
                    attn_bias.clone().to("neuron"),
                )
            else:
                compiled_fn = torch.compile(
                    lambda q, k, v: F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs),
                    backend="neuron",
                )
                torch.manual_seed(42)
                output_neuron = compiled_fn(
                    query.clone().to("neuron"),
                    key.clone().to("neuron"),
                    value.clone().to("neuron"),
                )

        assert output_neuron.cpu().shape == output_cpu.shape
        if config.dropout_p == 0.0 or config.dropout_p == 1.0:
            torch.testing.assert_close(
                output_neuron.cpu(), output_cpu, rtol=config.rtol, atol=config.atol
            )

    def test_sdpa_forward_cross_attention(self):
        """Test SDPA forward for cross-attention (different seq lengths - special case)."""
        torch.manual_seed(42)
        batch_size, num_heads, q_seq_len, kv_seq_len, head_dim = 2, 4, 6, 10, 16

        query = torch.randn(batch_size, num_heads, q_seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, kv_seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, kv_seq_len, head_dim)

        with torch.no_grad():
            torch.manual_seed(42)
            output_cpu = F.scaled_dot_product_attention(query, key, value, enable_gqa=True)

        with torch.no_grad():
            compiled_fn = torch.compile(
                lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
                backend="neuron",
            )
            torch.manual_seed(42)
            output_neuron = compiled_fn(
                query.clone().to("neuron"),
                key.clone().to("neuron"),
                value.clone().to("neuron"),
            )

        torch.testing.assert_close(output_neuron.cpu(), output_cpu, rtol=1e-3, atol=1e-4)


class TestSDPABackward:
    """Forward+backward tests for SDPA decomposition (gradient computation)"""

    def test_bf16_reported_shape_matches_eager(self):
        """Compile and eager Math2 must match for the reported training shape."""
        torch.manual_seed(1234)
        shape = (25, 32, 51, 48)
        query = torch.randn(shape, dtype=torch.bfloat16)
        key = torch.randn(shape, dtype=torch.bfloat16)
        value = torch.randn(shape, dtype=torch.bfloat16)
        grad_out = torch.randn(shape, dtype=torch.bfloat16)

        def run(operation):
            query_neuron = query.to("neuron").requires_grad_(True)
            key_neuron = key.to("neuron").requires_grad_(True)
            value_neuron = value.to("neuron").requires_grad_(True)
            output = operation(query_neuron, key_neuron, value_neuron)
            output.backward(grad_out.to("neuron"))
            return (
                output.cpu(),
                query_neuron.grad.cpu(),
                key_neuron.grad.cpu(),
                value_neuron.grad.cpu(),
            )

        eager = run(F.scaled_dot_product_attention)
        compiled = run(torch.compile(F.scaled_dot_product_attention, backend="neuron"))

        names = ("output", "query gradient", "key gradient", "value gradient")
        for name, eager_tensor, compiled_tensor in zip(
            names,
            eager,
            compiled,
            strict=True,
        ):
            torch.testing.assert_close(compiled_tensor, eager_tensor, rtol=0, atol=0, msg=name)

    @pytest.mark.parametrize("config", SDPA_TEST_CONFIGS)
    def test_sdpa_backward(self, config: SDPAConfig):
        """Test SDPA backward with various configurations."""
        batch_size, q_heads, kv_heads, seq_len, head_dim = config.shape
        torch.manual_seed(42)

        query_cpu = torch.randn(
            batch_size, q_heads, seq_len, head_dim, dtype=config.dtype, requires_grad=True
        )
        key_cpu = torch.randn(
            batch_size, kv_heads, seq_len, head_dim, dtype=config.dtype, requires_grad=True
        )
        value_cpu = torch.randn(
            batch_size, kv_heads, seq_len, head_dim, dtype=config.dtype, requires_grad=True
        )
        grad_out = torch.randn(batch_size, q_heads, seq_len, head_dim, dtype=config.dtype)
        attn_bias = (
            torch.randn(batch_size, q_heads, seq_len, seq_len, dtype=config.dtype)
            if config.attn_bias
            else None
        )

        query_neuron = query_cpu.detach().clone().to("neuron").requires_grad_(True)
        key_neuron = key_cpu.detach().clone().to("neuron").requires_grad_(True)
        value_neuron = value_cpu.detach().clone().to("neuron").requires_grad_(True)

        # Build kwargs for SDPA
        sdpa_kwargs = {
            "is_causal": config.is_causal,
            "dropout_p": config.dropout_p,
            "enable_gqa": True,
        }
        if config.scale is not None:
            sdpa_kwargs["scale"] = config.scale
        if attn_bias is not None:
            sdpa_kwargs["attn_mask"] = attn_bias

        # Reference forward + backward
        torch.manual_seed(42)
        output_cpu = F.scaled_dot_product_attention(query_cpu, key_cpu, value_cpu, **sdpa_kwargs)
        output_cpu.backward(grad_out)

        # Compiled forward + backward
        if attn_bias is not None:
            compiled_fn = torch.compile(
                lambda q, k, v, bias: F.scaled_dot_product_attention(
                    q, k, v, **{**sdpa_kwargs, "attn_mask": bias}
                ),
                backend="neuron",
            )
            torch.manual_seed(42)
            output_neuron = compiled_fn(
                query_neuron, key_neuron, value_neuron, attn_bias.clone().to("neuron")
            )
        else:
            compiled_fn = torch.compile(
                lambda q, k, v: F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs),
                backend="neuron",
            )
            torch.manual_seed(42)
            output_neuron = compiled_fn(query_neuron, key_neuron, value_neuron)

        output_neuron.backward(grad_out.clone().to("neuron"))

        # Verify forward output and gradients (skip for stochastic dropout)
        if config.dropout_p == 0.0 or config.dropout_p == 1.0:
            torch.testing.assert_close(
                output_neuron.cpu(), output_cpu, rtol=config.rtol, atol=config.atol
            )
            torch.testing.assert_close(
                query_neuron.grad.cpu(), query_cpu.grad, rtol=config.rtol, atol=config.atol
            )
            torch.testing.assert_close(
                key_neuron.grad.cpu(), key_cpu.grad, rtol=config.rtol, atol=config.atol
            )
            torch.testing.assert_close(
                value_neuron.grad.cpu(), value_cpu.grad, rtol=config.rtol, atol=config.atol
            )

    def test_sdpa_backward_mla_nki_kernel(self):
        """Test SDPA backward for MLA shapes (V head dim != Q/K head dim) on the NKI kernel."""
        from torch_neuronx.neuron_dynamo_backend.decompositions import (
            _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM,
            _can_use_nki_flash_attention,
            _can_use_nki_flash_attention_backward,
        )

        if not _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM:
            pytest.skip("installed nkilib attention kernel has no V head dim support")

        batch_size, num_heads, seq_len, head_dim, v_head_dim = 1, 2, 1024, 192, 128
        torch.manual_seed(42)
        query_cpu = torch.randn(batch_size, num_heads, seq_len, head_dim, requires_grad=True)
        key_cpu = torch.randn(batch_size, num_heads, seq_len, head_dim, requires_grad=True)
        value_cpu = torch.randn(batch_size, num_heads, seq_len, v_head_dim, requires_grad=True)
        grad_out = torch.randn(batch_size, num_heads, seq_len, v_head_dim)
        assert _can_use_nki_flash_attention(query_cpu, key_cpu, value_cpu)
        assert _can_use_nki_flash_attention_backward(query_cpu, key_cpu, value_cpu)
        # The kernel sizes its K/V SBUF sections from the Q/K head dim: a wider V head dim
        # stays on the decomposition.
        value_wide = torch.randn(batch_size, num_heads, seq_len, head_dim + 64)
        assert not _can_use_nki_flash_attention(query_cpu, key_cpu, value_wide)

        query_neuron = query_cpu.detach().clone().to("neuron").requires_grad_(True)
        key_neuron = key_cpu.detach().clone().to("neuron").requires_grad_(True)
        value_neuron = value_cpu.detach().clone().to("neuron").requires_grad_(True)

        output_cpu = F.scaled_dot_product_attention(query_cpu, key_cpu, value_cpu, is_causal=True)
        output_cpu.backward(grad_out)

        compiled_fn = torch.compile(
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
            backend="neuron",
        )
        output_neuron = compiled_fn(query_neuron, key_neuron, value_neuron)
        output_neuron.backward(grad_out.clone().to("neuron"))

        assert output_neuron.shape == (batch_size, num_heads, seq_len, v_head_dim)
        tol = {"rtol": 2e-2, "atol": 2e-2}
        torch.testing.assert_close(output_neuron.cpu(), output_cpu, **tol)
        torch.testing.assert_close(query_neuron.grad.cpu(), query_cpu.grad, **tol)
        torch.testing.assert_close(key_neuron.grad.cpu(), key_cpu.grad, **tol)
        torch.testing.assert_close(value_neuron.grad.cpu(), value_cpu.grad, **tol)

    def test_sdpa_backward_cross_attention(self):
        """Test SDPA backward for cross-attention (different seq lengths - special case)."""
        torch.manual_seed(42)
        batch_size, num_heads, q_seq_len, kv_seq_len, head_dim = 2, 4, 6, 10, 16

        query_cpu = torch.randn(batch_size, num_heads, q_seq_len, head_dim, requires_grad=True)
        key_cpu = torch.randn(batch_size, num_heads, kv_seq_len, head_dim, requires_grad=True)
        value_cpu = torch.randn(batch_size, num_heads, kv_seq_len, head_dim, requires_grad=True)
        grad_out = torch.randn(batch_size, num_heads, q_seq_len, head_dim)

        query_neuron = query_cpu.detach().clone().to("neuron").requires_grad_(True)
        key_neuron = key_cpu.detach().clone().to("neuron").requires_grad_(True)
        value_neuron = value_cpu.detach().clone().to("neuron").requires_grad_(True)

        # Reference forward + backward
        torch.manual_seed(42)
        output_cpu = F.scaled_dot_product_attention(query_cpu, key_cpu, value_cpu, enable_gqa=True)
        output_cpu.backward(grad_out)

        # Compiled forward + backward
        compiled_fn = torch.compile(
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
            backend="neuron",
        )
        torch.manual_seed(42)
        output_neuron = compiled_fn(query_neuron, key_neuron, value_neuron)
        output_neuron.backward(grad_out.clone().to("neuron"))

        torch.testing.assert_close(query_neuron.grad.cpu(), query_cpu.grad, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(key_neuron.grad.cpu(), key_cpu.grad, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(value_neuron.grad.cpu(), value_cpu.grad, rtol=1e-3, atol=1e-4)

    def test_sdpa_backward_causal_mask_in_a_checkpoint_region(self, monkeypatch):
        """A causal bool mask in a torch.utils.checkpoint region becomes is_causal=True."""
        from torch_neuronx.neuron_dynamo_backend.fx.passes.sdpa_causal_mask import (
            SdpaCausalMaskRewrite,
        )

        fired = []
        real_rewrite = SdpaCausalMaskRewrite._rewrite

        def spy(self, node, orphaned):
            fired.append(real_rewrite(self, node, orphaned))
            return fired[-1]

        monkeypatch.setattr(SdpaCausalMaskRewrite, "_rewrite", spy)

        def attention(q, k, v):
            mask = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device).tril()
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        def fn(q, k, v):
            return torch.utils.checkpoint.checkpoint(attention, q, k, v, use_reentrant=False)

        torch.manual_seed(42)
        shape = (1, 2, 512, 128)
        query, key, value, grad_out = (torch.randn(shape) for _ in range(4))
        cpu = [x.clone().requires_grad_(True) for x in (query, key, value)]
        output_cpu = fn(*cpu)
        output_cpu.backward(grad_out)

        torch._dynamo.reset()
        neuron = [x.clone().to("neuron").requires_grad_(True) for x in (query, key, value)]
        output_neuron = torch.compile(fn, backend="neuron")(*neuron)
        output_neuron.backward(grad_out.to("neuron"))

        assert fired and all(fired), "the pass did not rewrite the mask in the region"
        tol = {"rtol": 2e-2, "atol": 2e-2}
        torch.testing.assert_close(output_neuron.cpu(), output_cpu, **tol)
        for got, ref in zip(neuron, cpu, strict=True):
            torch.testing.assert_close(got.grad.cpu(), ref.grad, **tol)


def _varlen_cu_seq(doc_lens, total, num_entries):
    """Return cu_seq padded with `total` to `num_entries`, so each batch has one shape."""
    ends = torch.tensor(doc_lens).cumsum(0).tolist()
    return torch.tensor([0, *ends] + [total] * (num_entries - len(ends) - 1), dtype=torch.int32)


def _varlen_reference(q, k, v, doc_lens, causal, grad_out, scale=None):
    """Run CPU fp32 SDPA on each document. Return the packed output and the input grads."""
    q, k, v = (t.detach().float().requires_grad_() for t in (q, k, v))
    outs = [
        F.scaled_dot_product_attention(
            qd.transpose(0, 1),
            kd.transpose(0, 1),
            vd.transpose(0, 1),
            is_causal=causal,
            scale=scale,
            enable_gqa=True,
        ).transpose(0, 1)
        for qd, kd, vd in zip(q.split(doc_lens), k.split(doc_lens), v.split(doc_lens), strict=True)
    ]
    out = torch.cat(outs)
    out.backward(grad_out.float())
    return out.detach(), (q.grad, k.grad, v.grad)


class TestVarlenAttentionCompile:
    """torch.compile of torch.nn.attention.varlen_attn through the compile-only decompositions."""

    def test_varlen_attn_routes_to_compile_decomposition(self):
        from torch_neuronx.neuron_dynamo_backend.decompositions import (
            get_compile_decomposition_table,
        )

        table = get_compile_decomposition_table()
        assert torch.ops.aten._flash_attention_forward.default in table
        assert torch.ops.aten._flash_attention_backward.default in table
        assert torch.ops.torch_attn._varlen_attn.default in table
        assert torch.ops.torch_attn._varlen_attn_backward.default in table

    @pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
    def test_varlen_attn_forward_backward(self, causal):
        from torch.nn.attention.varlen import varlen_attn

        total, hq, hkv, head_dim, num_entries = 1024, 4, 2, 64, 9
        window = (-1, 0) if causal else (-1, -1)

        def fn(q, k, v, cu_seq):
            return varlen_attn(
                q, k, v, cu_seq, cu_seq, total, total, window_size=window, enable_gqa=True
            )

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        compiled_fn = torch.compile(fn, backend="neuron", dynamic=False)
        torch.manual_seed(42)
        # Two splits with the same padded cu_seq shape must reuse one compiled graph.
        for doc_lens in ([512, 512], [100, 300, 1, 500, 123]):
            q, k, v = (torch.randn(total, h, head_dim).to(torch.bfloat16) for h in (hq, hkv, hkv))
            grad_out = (torch.randn(total, hq, head_dim).clamp(-1, 1) * 0.1).to(torch.bfloat16)
            expected, expected_grads = _varlen_reference(q, k, v, doc_lens, causal, grad_out)

            inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
            cu_seq = _varlen_cu_seq(doc_lens, total, num_entries).to("neuron")
            out = compiled_fn(*inputs, cu_seq)
            out.backward(grad_out.to("neuron"))

            for actual, ref in zip(
                (out, *(t.grad for t in inputs)), (expected, *expected_grads), strict=True
            ):
                actual = actual.detach().cpu().float()
                torch.testing.assert_close(actual, ref, rtol=5e-2, atol=1e-2)
                assert (actual - ref).norm() / ref.norm() < 1e-2
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1

    def test_varlen_attn_output_merges_heads(self):
        """The output supports a view that merges the heads, as before an output projection.

        The kernel output is a transposed view, so this view needs the decomposition to return
        the upstream layout.
        """
        from torch.nn.attention.varlen import varlen_attn

        doc_lens, hq, hkv, head_dim = [300, 500, 200], 4, 2, 64
        total, max_len = sum(doc_lens), max(doc_lens)

        def fn(q, k, v, cu_seq, w):
            out = varlen_attn(
                q, k, v, cu_seq, cu_seq, max_len, max_len, window_size=(-1, 0), enable_gqa=True
            )
            return out.view(total, hq * head_dim) @ w

        torch._dynamo.reset()
        torch.manual_seed(42)
        q, k, v = (torch.randn(total, h, head_dim).to(torch.bfloat16) for h in (hq, hkv, hkv))
        w = (torch.randn(hq * head_dim, 32) * 0.1).to(torch.bfloat16)
        grad_out = (torch.randn(total, 32).clamp(-1, 1) * 0.1).to(torch.bfloat16)
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")

        results = []
        for f in (fn, torch.compile(fn, backend="neuron", dynamic=False)):
            inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
            y = f(*inputs, cu_seq, w.to("neuron"))
            y.backward(grad_out.to("neuron"))
            results.append([t.detach().cpu().float() for t in (y, *(t.grad for t in inputs))])
        for actual, expected in zip(*results, strict=True):
            torch.testing.assert_close(actual, expected, rtol=5e-2, atol=1e-2)

    def test_varlen_attn_zero_scale(self):
        """Causal attention with scale=0.0 compiles and matches CPU SDPA."""
        from torch.nn.attention.varlen import varlen_attn

        doc_lens, hq, hkv, head_dim = [300, 500, 200], 4, 2, 64
        total, max_len = sum(doc_lens), max(doc_lens)

        def fn(q, k, v, cu_seq):
            return varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                scale=0.0,
                window_size=(-1, 0),
                enable_gqa=True,
            )

        torch._dynamo.reset()
        torch.manual_seed(42)
        q, k, v = (torch.randn(total, h, head_dim).to(torch.bfloat16) for h in (hq, hkv, hkv))
        grad_out = (torch.randn(total, hq, head_dim).clamp(-1, 1) * 0.1).to(torch.bfloat16)
        # CPU flash attention gives NaN for causal scale=0.0, because it multiplies the -inf mask
        # by the scale. The math backend scales Q and K before the mask.
        with sdpa_kernel(SDPBackend.MATH):
            expected, expected_grads = _varlen_reference(
                q, k, v, doc_lens, True, grad_out, scale=0.0
            )

        inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")
        out = torch.compile(fn, backend="neuron", dynamic=False)(*inputs, cu_seq)
        out.backward(grad_out.to("neuron"))

        for actual, ref in zip((out, inputs[2].grad), (expected, expected_grads[2]), strict=True):
            actual = actual.detach().cpu().float()
            torch.testing.assert_close(actual, ref, rtol=5e-2, atol=1e-2)
            assert (actual - ref).norm() / ref.norm() < 1e-2
        # The scores do not depend on Q or K, so grad_q and grad_k must be exactly 0.
        for t, ref in zip(inputs[:2], expected_grads[:2], strict=True):
            assert not ref.any()
            assert not t.grad.cpu().any()

    @pytest.mark.parametrize(
        "q_lens,k_lens",
        [
            pytest.param([300, 500, 200], [500, 300, 200], id="T1000"),
            pytest.param([100, 700, 37], [612, 200, 101], id="Tq837-Tk913"),
        ],
    )
    def test_varlen_attn_different_query_and_key_documents(self, q_lens, k_lens):
        """Causal attention with different cu_seq_q and cu_seq_k compiles and matches eager."""
        from torch.nn.attention.varlen import varlen_attn

        def fn(q, k, v, cu_seq_q, cu_seq_k):
            return varlen_attn(
                q,
                k,
                v,
                cu_seq_q,
                cu_seq_k,
                max(q_lens),
                max(k_lens),
                window_size=(-1, 0),
                enable_gqa=True,
            )

        torch._dynamo.reset()
        torch.manual_seed(42)
        q = torch.randn(sum(q_lens), 4, 64).to(torch.bfloat16)
        k, v = (torch.randn(sum(k_lens), 2, 64).to(torch.bfloat16) for _ in range(2))
        grad_out = (torch.randn(sum(q_lens), 4, 64).clamp(-1, 1) * 0.1).to(torch.bfloat16)
        cu_seq_q, cu_seq_k = (
            torch.tensor([0, *lens], dtype=torch.int32).cumsum(0).to(torch.int32).to("neuron")
            for lens in (q_lens, k_lens)
        )

        results = []
        for f in (fn, torch.compile(fn, backend="neuron", dynamic=False)):
            inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
            out = f(*inputs, cu_seq_q, cu_seq_k)
            out.backward(grad_out.to("neuron"))
            results.append([t.detach().cpu().float() for t in (out, *(t.grad for t in inputs))])
        for actual, expected in zip(*results, strict=True):
            torch.testing.assert_close(actual, expected, rtol=5e-2, atol=1e-2)

    @pytest.mark.parametrize("arg", ["grad_out", "out", "logsumexp"])
    def test_flash_attention_backward_invalid_input_raises(self, arg):
        """The decomposition runs the eager backward checks on grad_out, out and the LSE."""
        doc_lens, hq, hkv, head_dim = [100, 156], 4, 2, 64
        total, max_len = sum(doc_lens), max(doc_lens)
        q = torch.empty(total, hq, head_dim, dtype=torch.bfloat16, device="neuron")
        k, v = (torch.empty(total, hkv, head_dim, dtype=q.dtype, device=q.device) for _ in range(2))
        inputs = {
            "grad_out": torch.empty_like(q),
            "out": torch.empty_like(q),
            "logsumexp": torch.empty(hq, total, dtype=torch.float32, device=q.device),
        }
        inputs[arg] = inputs[arg].new_empty((2, *inputs[arg].shape))
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")
        rng_state = torch.empty(2, dtype=torch.uint64, device=q.device)
        args = (inputs["grad_out"], q, k, v, inputs["out"], inputs["logsumexp"], cu_seq, cu_seq)

        def fn(*args):
            return torch.ops.aten._flash_attention_backward(
                *args, max_len, max_len, 0.0, False, rng_state, rng_state
            )

        torch._dynamo.reset()
        with pytest.raises(torch._dynamo.exc.BackendCompilerFailed, match=f"{arg} has shape"):
            torch.compile(fn, backend="neuron", dynamic=False)(*args)

    def test_varlen_attn_num_splits_one_matches_none(self):
        """num_splits=1 compiles and matches num_splits=None bitwise, as in eager."""
        from torch.nn.attention.varlen import varlen_attn

        doc_lens = [100, 156]
        total, max_len = sum(doc_lens), max(doc_lens)

        def make(num_splits):
            def fn(q, k, v, cu_seq):
                return varlen_attn(q, k, v, cu_seq, cu_seq, max_len, max_len, num_splits=num_splits)

            return fn

        torch.manual_seed(42)
        q, k, v = (torch.randn(total, 4, 64).to(torch.bfloat16).to("neuron") for _ in range(3))
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")
        results = []
        for num_splits in (None, 1):
            torch._dynamo.reset()
            fn = torch.compile(make(num_splits), backend="neuron", dynamic=False)
            results.append(fn(q, k, v, cu_seq).cpu())
        torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)

    @pytest.mark.parametrize("num_splits", [0, 2])
    def test_varlen_attn_num_splits_raises(self, num_splits):
        """num_splits other than None or 1 raises NotImplementedError under compile, as in eager."""
        from torch.nn.attention.varlen import varlen_attn

        doc_lens = [100, 156]
        total, max_len = sum(doc_lens), max(doc_lens)

        def fn(q, k, v, cu_seq):
            return varlen_attn(q, k, v, cu_seq, cu_seq, max_len, max_len, num_splits=num_splits)

        torch._dynamo.reset()
        torch.manual_seed(42)
        q, k, v = (torch.randn(total, 4, 64).to(torch.bfloat16).to("neuron") for _ in range(3))
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")
        # torch.compile wraps the NotImplementedError of the decomposition.
        with pytest.raises(
            torch._dynamo.exc.BackendCompilerFailed,
            match=f"num_splits={num_splits} is not supported on Neuron",
        ):
            torch.compile(fn, backend="neuron", dynamic=False)(q, k, v, cu_seq)

    @pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
    def test_varlen_attn_out(self, causal):
        """varlen_attn_out compiles in one graph, writes into the caller's out and matches eager."""
        from torch.nn.attention.varlen import AuxRequest, varlen_attn_out

        doc_lens, hq, hkv, head_dim = [300, 500, 200], 4, 2, 64
        total, max_len = sum(doc_lens), max(doc_lens)
        window = (-1, 0) if causal else (-1, -1)

        def fn(out, q, k, v, cu_seq):
            return varlen_attn_out(
                out,
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max_len,
                max_len,
                window_size=window,
                enable_gqa=True,
                return_aux=AuxRequest(lse=True),
            )

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        torch.manual_seed(42)
        q, k, v = (
            torch.randn(total, h, head_dim).to(torch.bfloat16).to("neuron") for h in (hq, hkv, hkv)
        )
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 1).to("neuron")

        results = []
        for f in (fn, torch.compile(fn, backend="neuron", dynamic=False)):
            out = torch.full_like(q, float("nan"))
            data_ptr = out.data_ptr()
            with torch.no_grad():
                result, lse = f(out, q, k, v, cu_seq)
            assert result is out
            assert out.data_ptr() == data_ptr
            results.append((out.cpu().float(), lse.cpu()))
        # A graph break would run the op eagerly, so check that it compiled.
        assert not torch._dynamo.utils.counters["graph_break"]
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
        for actual, expected in zip(*results, strict=True):
            torch.testing.assert_close(actual, expected, rtol=5e-2, atol=1e-2)


class TestVarlenAttentionCompileKernels:
    """A compiled varlen call with a constant max_q runs on the varlen kernels if a rule fits."""

    @pytest.mark.parametrize(
        "max_q,flat", [pytest.param(4096, True, id="rule"), pytest.param(16384, False, id="over")]
    )
    def test_constant_max_q_picks_the_kernels(self, monkeypatch, max_q, flat):
        from torch.nn.attention.varlen import varlen_attn

        from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

        calls = []
        forward, backward = plan.forward, plan.backward

        def record_forward(*a, **k):
            calls.append(("fwd", k.get("traced")))
            return forward(*a, **k)

        def record_backward(*a, **k):
            calls.append(("bwd", k.get("traced")))
            return backward(*a, **k)

        monkeypatch.setattr(plan, "forward", record_forward)
        monkeypatch.setattr(plan, "backward", record_backward)
        # The GPT-OSS TP4 shape: 4 query heads per core, head dim 64, 16384 tokens. The rules take
        # max_q <= 8192 forward and max_q <= 5461 backward.
        doc_lens, hq, hkv, head_dim = [1000, 3000, 2000, 2192] * 2, 8, 2, 64
        total = sum(doc_lens)

        def fn(q, k, v, cu_seq):
            return varlen_attn(
                q, k, v, cu_seq, cu_seq, max_q, max_q, window_size=(-1, 0), enable_gqa=True
            )

        torch._dynamo.reset()
        torch.manual_seed(42)
        q, k, v = (torch.randn(total, h, head_dim).to(torch.bfloat16) for h in (hq, hkv, hkv))
        grad_out = (torch.randn(total, hq, head_dim).clamp(-1, 1) * 0.1).to(torch.bfloat16)
        expected, expected_grads = _varlen_reference(q, k, v, doc_lens, True, grad_out)
        inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
        cu_seq = _varlen_cu_seq(doc_lens, total, len(doc_lens) + 3).to("neuron")
        out = torch.compile(fn, backend="neuron", dynamic=False)(*inputs, cu_seq)
        out.backward(grad_out.to("neuron"))
        flat = flat and plan.fast_paths()
        assert calls == ([("fwd", True), ("bwd", True)] if flat else []), calls
        for actual, ref in zip(
            (out, *(t.grad for t in inputs)), (expected, *expected_grads), strict=True
        ):
            actual = actual.detach().cpu().float()
            torch.testing.assert_close(actual, ref, rtol=5e-2, atol=1e-2)
            assert (actual - ref).norm() / ref.norm() < 1e-2

    def test_symbolic_max_q_runs_the_nkilib_kernels(self, monkeypatch):
        """A max_q that the trace does not hold as a constant runs both directions on the nkilib
        kernels, with no guard on its value."""
        from torch.nn.attention.varlen import varlen_attn

        from torch_neuronx.neuron_dynamo_backend import decompositions as dec
        from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan as plan

        calls = []

        def record(mod, name):
            fn = getattr(mod, name)

            def run(*a, **k):
                calls.append(name)
                return fn(*a, **k)

            monkeypatch.setattr(mod, name, run)

        record(plan, "forward")
        record(plan, "backward")
        record(dec, "_compute_varlen_attention_nki")
        record(dec, "_compute_varlen_attention_backward_nki")
        monkeypatch.setattr(torch._dynamo.config, "capture_scalar_outputs", True)
        hq, hkv, head_dim, total = 8, 2, 64, 4096

        def fn(q, k, v, cu_seq):
            max_q = (cu_seq[1:] - cu_seq[:-1]).max().item()
            return varlen_attn(
                q, k, v, cu_seq, cu_seq, max_q, max_q, window_size=(-1, 0), enable_gqa=True
            )

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        torch.manual_seed(42)
        for doc_lens in ([1000, 3096], [512] * 8):
            q, k, v = (torch.randn(total, h, head_dim).to(torch.bfloat16) for h in (hq, hkv, hkv))
            grad_out = (torch.randn(total, hq, head_dim).clamp(-1, 1) * 0.1).to(torch.bfloat16)
            expected, expected_grads = _varlen_reference(q, k, v, doc_lens, True, grad_out)
            inputs = [t.to("neuron").requires_grad_() for t in (q, k, v)]
            cu_seq = _varlen_cu_seq(doc_lens, total, 12).to("neuron")
            out = compiled(*inputs, cu_seq)
            out.backward(grad_out.to("neuron"))
            for actual, ref in zip(
                (out, *(t.grad for t in inputs)), (expected, *expected_grads), strict=True
            ):
                actual = actual.detach().cpu().float()
                assert (actual - ref).norm() / ref.norm() < 1e-2
        # The kernel choice is made once, at trace time.
        assert calls == [
            "_compute_varlen_attention_nki",
            "_compute_varlen_attention_backward_nki",
        ], calls
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
        torch._dynamo.reset()

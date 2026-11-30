"""Tests for scaled_dot_product_attention operation"""

import math
import time
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import AuxRequest, varlen_attn, varlen_attn_out

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    assert_raises,
    track_neuron_ops,
)
from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import convert_fx_to_stablehlo
from torch_neuronx.python_ops.base import ExecutionResult
from torch_neuronx.python_ops.compilation import hlo_cache
from torch_neuronx.python_ops.nki_kernels import varlen_attn_plan
from torch_neuronx.utils import use_mlir_aten_ops


def test_scaled_dot_product_attention_basic():
    """Basic test that SDPA runs on Neuron"""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(42)
    device = torch.device("neuron", 0)
    batch_size, num_heads, seq_len, d_head = 1, 8, 2048, 128

    with track_neuron_ops():
        q = torch.randn(batch_size, num_heads, seq_len, d_head, device=device)
        k = torch.randn(batch_size, num_heads, seq_len, d_head, device=device)
        v = torch.randn(batch_size, num_heads, seq_len, d_head, device=device)

        with torch.no_grad():
            output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

        assert output.shape == (batch_size, num_heads, seq_len, d_head)
        assert output.device.type == "neuron"
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")


# TODO: Remove this XFAIL after the compiler correctness defect is fixed.
@pytest.mark.xfail(
    reason="Compiler defect: unequal QK and V head dimensions exceed the output tolerance."
)
def test_scaled_dot_product_attention_different_head_dims():
    """Test SDPA with different KV head dims"""

    torch.manual_seed(42)
    device = torch.device("neuron", 0)

    batch_size, num_heads, seq_len = 1, 32, 2048
    qk_head_dim, v_head_dim = 192, 128

    q_cpu = torch.randn(
        batch_size, num_heads, seq_len, qk_head_dim, dtype=torch.float32, requires_grad=True
    )
    k_cpu = torch.randn(
        batch_size, num_heads, seq_len, qk_head_dim, dtype=torch.float32, requires_grad=True
    )
    v_cpu = torch.randn(
        batch_size, num_heads, seq_len, v_head_dim, dtype=torch.float32, requires_grad=True
    )

    output_cpu = F.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu, dropout_p=0.0, is_causal=True)
    grad_output = torch.randn_like(output_cpu)
    output_cpu.backward(grad_output)
    q_grad_cpu, k_grad_cpu, v_grad_cpu = q_cpu.grad, k_cpu.grad, v_cpu.grad

    with track_neuron_ops():
        q_neuron = q_cpu.detach().clone().to(device).requires_grad_()
        k_neuron = k_cpu.detach().clone().to(device).requires_grad_()
        v_neuron = v_cpu.detach().clone().to(device).requires_grad_()

        output_neuron = F.scaled_dot_product_attention(
            q_neuron, k_neuron, v_neuron, dropout_p=0.0, is_causal=True
        )
        output_neuron.backward(grad_output.to(device))

        assert output_neuron.shape == (batch_size, num_heads, seq_len, v_head_dim)
        assert q_neuron.grad.shape == q_neuron.shape
        assert k_neuron.grad.shape == k_neuron.shape
        assert v_neuron.grad.shape == v_neuron.shape

        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

        rtol, atol = 5e-2, 5e-3
        torch.testing.assert_close(output_neuron.cpu(), output_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(q_neuron.grad.cpu(), q_grad_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(k_neuron.grad.cpu(), k_grad_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(v_neuron.grad.cpu(), v_grad_cpu, rtol=rtol, atol=atol)


@patch(
    "torch_neuronx.python_ops.torch_mlir.ops.scaled_dot_product_attention."
    "ScaledDotProductAttnMLIRImpl.can_handle",
    return_value=False,
)
@patch(
    "torch_neuronx.python_ops.torch_mlir.ops.scaled_dot_product_attention."
    "ScaledDotProductAttnBackwardMLIRImpl.can_handle",
    return_value=False,
)
@pytest.mark.parametrize(
    "num_heads,kv_heads",
    [
        pytest.param(24, 24, id="kimi-k3"),
        pytest.param(4, 2, id="gqa"),
    ],
)
def test_scaled_dot_product_attention_different_head_dims_nki(
    _mock_bwd_mlir, _mock_fwd_mlir, num_heads, kv_heads, monkeypatch
):
    """Test asymmetric NKI SDPA forward and backward against CPU."""
    from torch_neuronx.neuron_dynamo_backend.decompositions import (
        _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM,
    )

    if not _NKI_ATTENTION_SUPPORTS_V_HEAD_DIM:
        pytest.skip("installed nkilib attention kernel has no V head dim support")

    monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "1")

    torch.manual_seed(42)
    device = torch.device("neuron", 0)

    batch_size, seq_len = 1, 512
    qk_head_dim, v_head_dim = 192, 128

    q_cpu = torch.randn(
        batch_size, num_heads, seq_len, qk_head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    k_cpu = torch.randn(
        batch_size, kv_heads, seq_len, qk_head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    v_cpu = torch.randn(
        batch_size, kv_heads, seq_len, v_head_dim, dtype=torch.bfloat16, requires_grad=True
    )

    output_cpu = F.scaled_dot_product_attention(
        q_cpu,
        k_cpu,
        v_cpu,
        dropout_p=0.0,
        is_causal=True,
        enable_gqa=num_heads != kv_heads,
    )
    grad_output = torch.randn_like(output_cpu)
    output_cpu.backward(grad_output)
    q_grad_cpu, k_grad_cpu, v_grad_cpu = q_cpu.grad, k_cpu.grad, v_cpu.grad

    with track_neuron_ops():
        q_neuron = q_cpu.detach().clone().to(device).requires_grad_()
        k_neuron = k_cpu.detach().clone().to(device).requires_grad_()
        v_neuron = v_cpu.detach().clone().to(device).requires_grad_()

        output_neuron = F.scaled_dot_product_attention(
            q_neuron,
            k_neuron,
            v_neuron,
            dropout_p=0.0,
            is_causal=True,
            enable_gqa=num_heads != kv_heads,
        )
        output_neuron.backward(grad_output.to(device))

        assert output_neuron.shape == (batch_size, num_heads, seq_len, v_head_dim)
        assert q_neuron.grad.shape == q_neuron.shape
        assert k_neuron.grad.shape == k_neuron.shape
        assert v_neuron.grad.shape == v_neuron.shape

        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

        rtol, atol = 5e-2, 1e-2
        torch.testing.assert_close(output_neuron.cpu(), output_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(q_neuron.grad.cpu(), q_grad_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(k_neuron.grad.cpu(), k_grad_cpu, rtol=rtol, atol=atol)
        torch.testing.assert_close(v_neuron.grad.cpu(), v_grad_cpu, rtol=rtol, atol=atol)


@pytest.fixture
def qkv_inputs(request):
    """Generate Q, K, V tensors for attention tests"""
    # Default parameters
    batch_size = 1
    q_heads = 8
    kv_heads = 8
    seq_len = 512
    d_head = 128
    dtype = torch.bfloat16
    requires_grad = False

    # Get parameters from test parametrization
    if hasattr(request, "node") and hasattr(request.node, "callspec"):
        callspec = request.node.callspec
        if "q_heads" in callspec.params:
            q_heads = callspec.params["q_heads"]
        if "kv_heads" in callspec.params:
            kv_heads = callspec.params["kv_heads"]
        if "d_head" in callspec.params:
            d_head = callspec.params["d_head"]
        if "seq_len" in callspec.params:
            seq_len = callspec.params["seq_len"]
        if "dtype" in callspec.params:
            dtype = callspec.params["dtype"]

    # Generate tensors
    q = torch.randn(batch_size, q_heads, seq_len, d_head, dtype=dtype, requires_grad=requires_grad)
    k = torch.randn(batch_size, kv_heads, seq_len, d_head, dtype=dtype, requires_grad=requires_grad)
    v = torch.randn(batch_size, kv_heads, seq_len, d_head, dtype=dtype, requires_grad=requires_grad)

    return q, k, v


@pytest.mark.parametrize(
    "dtype,q_heads,kv_heads",
    [
        pytest.param(
            torch.float32,
            8,
            8,
            marks=pytest.mark.xfail(
                reason="MHA float32 flaky test",
                strict=False,
            ),
        ),  # MHA float32
        (torch.float16, 8, 8),  # MHA float16
        (torch.bfloat16, 8, 8),  # MHA bfloat16
        (torch.float32, 24, 6),  # GQA float32
        (torch.float16, 24, 6),  # GQA float16
        (torch.bfloat16, 24, 6),  # GQA bfloat16
        (torch.float32, 8, 1),  # MQA float32
        (torch.float16, 8, 1),  # MQA float16
        (torch.bfloat16, 8, 1),  # MQA bfloat16
    ],
)
def test_scaled_dot_product_attention_accuracy(dtype, q_heads, kv_heads):
    """Test SDPA accuracy across different dtypes and head configurations"""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch_neuronx.synchronize()

    torch.manual_seed(42)
    device = torch.device("neuron", 0)
    batch_size, seq_len, d_head = 1, 512, 64

    # Generate tensors and clamp to reasonable range
    q_cpu = torch.randn(batch_size, q_heads, seq_len, d_head, dtype=dtype)
    k_cpu = torch.randn(batch_size, kv_heads, seq_len, d_head, dtype=dtype)
    v_cpu = torch.randn(batch_size, kv_heads, seq_len, d_head, dtype=dtype)

    q_cpu.requires_grad = True
    k_cpu.requires_grad = True
    v_cpu.requires_grad = True

    # CPU forward/backward
    output_cpu = F.scaled_dot_product_attention(q_cpu, k_cpu, v_cpu, dropout_p=0.0, enable_gqa=True)

    # Clamp grad_output to avoid tiny values
    grad_output = torch.randn_like(output_cpu).clamp(-1, 1) * 0.1

    output_cpu.backward(grad_output)
    q_grad_cpu, k_grad_cpu, v_grad_cpu = q_cpu.grad, k_cpu.grad, v_cpu.grad

    with track_neuron_ops():
        # Neuron forward/backward
        q_neuron = q_cpu.detach().clone().to(device).requires_grad_()
        k_neuron = k_cpu.detach().clone().to(device).requires_grad_()
        v_neuron = v_cpu.detach().clone().to(device).requires_grad_()

        output_neuron = F.scaled_dot_product_attention(
            q_neuron, k_neuron, v_neuron, dropout_p=0.0, enable_gqa=True
        )
        torch_neuronx.synchronize()
        output_neuron_snapshot = output_neuron.detach().cpu()

        output_neuron.backward(grad_output.to(device))

        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

        # Ensure backward has fully completed before reading gradients off-device.
        torch_neuronx.synchronize()
        q_grad_neuron = q_neuron.grad.detach().cpu()
        k_grad_neuron = k_neuron.grad.detach().cpu()
        v_grad_neuron = v_neuron.grad.detach().cpu()

    # Compare results with dtype-appropriate tolerances
    # C++ dispatch compiles via make_fx tracing which introduces slightly more
    # float32 rounding than direct kernel execution, so float32 needs wider tolerance.
    rtol, atol = (1e-2, 1e-2) if dtype == torch.float32 else (5e-2, 5e-3)

    torch.testing.assert_close(output_neuron_snapshot, output_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(q_grad_neuron, q_grad_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_grad_neuron, k_grad_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(v_grad_neuron, v_grad_cpu, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "case,expected_error",
    [
        ("wrong_device", RuntimeError),
        ("wrong_dtype", RuntimeError),
        ("invalid_gqa", RuntimeError),
    ],
)
def test_scaled_dot_product_attention_runtime_errors(case, expected_error):
    """Test RuntimeError cases through F.scaled_dot_product_attention"""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(42)
    device = torch.device("neuron", 0)

    if case == "wrong_device":
        q = torch.randn(1, 8, 512, 64, dtype=torch.float32)
        k = torch.randn(1, 8, 512, 64, dtype=torch.float32, device=device)
        v = torch.randn(1, 8, 512, 64, dtype=torch.float32, device=device)

        @assert_raises(
            expected_error, match="Expected query, key, and value to have the same device type"
        )
        def _test_wrong_device():
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        _test_wrong_device()

    elif case == "wrong_dtype":
        q = torch.randn(1, 8, 512, 64, dtype=torch.float32, device=device)
        k = torch.randn(1, 8, 512, 64, dtype=torch.float16, device=device)
        v = torch.randn(1, 8, 512, 64, dtype=torch.float32, device=device)

        @assert_raises(
            expected_error, match="Expected query, key, and value to have the same dtype"
        )
        def _test_wrong_dtype():
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        _test_wrong_dtype()

    elif case == "invalid_gqa":
        q = torch.randn(1, 12, 512, 64, dtype=torch.float32, device=device)
        k = torch.randn(1, 5, 512, 64, dtype=torch.float32, device=device)  # 12 not divisible by 5
        v = torch.randn(1, 5, 512, 64, dtype=torch.float32, device=device)

        @assert_raises(
            expected_error,
            match="Number of heads in key and value must divide the number of heads in query",
        )
        def _test_invalid_gqa():
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        _test_invalid_gqa()


@pytest.mark.parametrize(
    "q_heads,kv_heads,d_head,seq_len,dropout_p,dtype,is_causal,use_attn_bias",
    [
        (4, 4, 64, 256, 0.0, torch.bfloat16, False, False),
        (4, 2, 64, 512, 0.0, torch.float32, True, False),
        (4, 4, 256, 256, 0.0, torch.bfloat16, False, True),
        (4, 2, 256, 512, 0.0, torch.float32, True, False),
        (2, 1, 64, 577, 0.0, torch.bfloat16, False, False),
        pytest.param(
            2,
            2,
            64,
            256,
            0.1,
            torch.float32,
            False,
            True,
            marks=pytest.mark.xfail(
                reason="C++ dispatch traces dropout via torch.bernoulli in the HLO graph, "
                "which uses device-side RNG and cannot reproduce the CPU dropout mask "
                "from torch.manual_seed. Dropout is functionally correct for training "
                "(random mask each call) but won't match CPU reference numerically."
            ),
        ),
    ],
)
@patch(
    "torch_neuronx.python_ops.scaled_dot_product_fused_attention."
    "ScaledDotProductFusedAttentionNKIImpl.can_handle",
    return_value=False,
)
def test_scaled_dot_product_attention_mlir_fallback(
    mocked_handle,
    q_heads,
    kv_heads,
    d_head,
    seq_len,
    dropout_p,
    dtype,
    is_causal,
    use_attn_bias,
    qkv_inputs,
    monkeypatch,
):
    """Test MLIR fallback with CPU accuracy comparison (including GQA variants)"""

    # Check if Neuron device is available
    if not torch.neuron.is_available():
        print("Neuron device not available, skipping test")
        return

    device = torch.device("neuron", 0)

    seed = 42

    # Get tensors from fixture (will use parametrized q_heads, kv_heads)
    q_cpu, k_cpu, v_cpu = qkv_inputs

    # Handle GQA for CPU reference - expand KV to match Q heads
    batch_size, q_heads_actual, q_seq_len_actual, d_head_actual = q_cpu.shape
    _, kv_heads_actual, k_seq_len_actual, _ = k_cpu.shape

    # Create attention bias if needed
    attn_bias_cpu = None
    if use_attn_bias:
        attn_bias_cpu = torch.randn(
            batch_size, q_heads_actual, q_seq_len_actual, k_seq_len_actual, dtype=dtype
        )

    # Compute CPU reference
    torch.manual_seed(seed)
    with torch.no_grad():
        output_cpu = F.scaled_dot_product_attention(
            q_cpu,
            k_cpu,
            v_cpu,
            attn_mask=attn_bias_cpu,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=(q_heads_actual != kv_heads_actual),
        )
        output_cpu_2 = F.scaled_dot_product_attention(
            q_cpu,
            k_cpu,
            v_cpu,
            attn_mask=attn_bias_cpu,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=(q_heads_actual != kv_heads_actual),
        )

    # Move to Neuron
    q_neuron = q_cpu.to(device)
    k_neuron = k_cpu.to(device)
    v_neuron = v_cpu.to(device)
    attn_bias_neuron = attn_bias_cpu.to(device) if attn_bias_cpu is not None else None

    torch.manual_seed(seed)
    with (
        torch.no_grad(),
        track_neuron_ops(),
    ):
        output_neuron = F.scaled_dot_product_attention(
            q_neuron,
            k_neuron,
            v_neuron,
            attn_mask=attn_bias_neuron,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )

        # Call SDPA twice to verify RNG state changes match CPU behavior for dropout
        output_neuron_2 = F.scaled_dot_product_attention(
            q_neuron,
            k_neuron,
            v_neuron,
            attn_mask=attn_bias_neuron,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )

        # Verify the output is valid
        batch_size, q_heads_actual, seq_len, d_head = q_cpu.shape
        assert output_neuron.shape == (batch_size, q_heads_actual, seq_len, d_head)
        assert output_neuron.device.type == "neuron"

        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")

    # Compare MLIR fallback output with CPU reference
    output_neuron_cpu = output_neuron.cpu()
    output_neuron_cpu_2 = output_neuron_2.cpu()

    max_diff = torch.max(torch.abs(output_neuron_cpu - output_cpu)).item()
    mean_diff = torch.mean(torch.abs(output_neuron_cpu - output_cpu)).item()

    print(
        f"MLIR Fallback (Q:{q_heads}, KV:{kv_heads},"
        f" dropout:{dropout_p}, dtype:{dtype}, causal:{is_causal}) - Max difference: {max_diff:.6f}"
    )
    print(
        f"MLIR Fallback (Q:{q_heads}, KV:{kv_heads},"
        f" dropout:{dropout_p}, dtype:{dtype}, causal:{is_causal})"
        f" - Mean difference: {mean_diff:.6f}"
    )

    # Use reasonable tolerances for MLIR fallback comparison
    rtol = 5e-2  # 5% relative tolerance
    atol = 1e-2  # 0.01 absolute tolerance
    torch.testing.assert_close(output_neuron_cpu, output_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(output_neuron_cpu_2, output_cpu_2, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "q_heads,kv_heads,d_head,seq_len,dropout_p,dtype,is_causal,use_attn_bias",
    [
        (4, 4, 64, 256, 0.0, torch.bfloat16, False, False),
        (4, 2, 64, 512, 0.0, torch.float32, True, False),
        (4, 4, 256, 256, 0.0, torch.bfloat16, False, True),
        (4, 2, 256, 512, 0.0, torch.float32, True, False),
        (2, 1, 64, 577, 0.0, torch.bfloat16, False, False),
    ],
)
@patch(
    "torch_neuronx.python_ops.scaled_dot_product_fused_attention."
    "ScaledDotProductFusedAttentionNKIImpl.can_handle",
    return_value=False,
)
def test_scaled_dot_product_attention_backward_mlir_fallback(
    mocked_handle,
    q_heads,
    kv_heads,
    d_head,
    seq_len,
    dropout_p,
    dtype,
    is_causal,
    use_attn_bias,
    qkv_inputs,
    monkeypatch,
):
    """Test MLIR fallback backward pass with gradient comparison to CPU baseline"""

    # Check if Neuron device is available
    if not torch.neuron.is_available():
        print("Neuron device not available, skipping test")
        return

    device = torch.device("neuron", 0)
    seed = 42

    # Get tensors from fixture and enable gradients
    q_cpu, k_cpu, v_cpu = qkv_inputs
    q_cpu = q_cpu.requires_grad_(True)
    k_cpu = k_cpu.requires_grad_(True)
    v_cpu = v_cpu.requires_grad_(True)

    # Create gradient output tensor and attention bias
    batch_size, q_heads_actual, q_seq_len_actual, d_head_actual = q_cpu.shape
    _, kv_heads_actual, k_seq_len_actual, _ = k_cpu.shape
    grad_output = torch.randn(batch_size, q_heads_actual, q_seq_len_actual, d_head_actual)

    attn_bias_cpu = None
    if use_attn_bias:
        attn_bias_cpu = torch.randn(
            batch_size, q_heads_actual, q_seq_len_actual, k_seq_len_actual, dtype=dtype
        )

    # Compute CPU reference forward and backward
    torch.manual_seed(seed)
    output_cpu = F.scaled_dot_product_attention(
        q_cpu,
        k_cpu,
        v_cpu,
        attn_mask=attn_bias_cpu,
        dropout_p=dropout_p,
        is_causal=is_causal,
        enable_gqa=(q_heads_actual != kv_heads_actual),
    )
    output_cpu.backward(grad_output)

    grad_q_cpu = q_cpu.grad.clone()
    grad_k_cpu = k_cpu.grad.clone()
    grad_v_cpu = v_cpu.grad.clone()

    # Move to Neuron and enable gradients
    q_neuron = q_cpu.detach().clone().to(device).requires_grad_(True)
    k_neuron = k_cpu.detach().clone().to(device).requires_grad_(True)
    v_neuron = v_cpu.detach().clone().to(device).requires_grad_(True)
    attn_bias_neuron = attn_bias_cpu.to(device) if attn_bias_cpu is not None else None
    grad_output_neuron = grad_output.to(device)

    torch.manual_seed(seed)
    output_neuron = F.scaled_dot_product_attention(
        q_neuron,
        k_neuron,
        v_neuron,
        attn_mask=attn_bias_neuron,
        dropout_p=dropout_p,
        is_causal=is_causal,
        enable_gqa=(q_heads_actual != kv_heads_actual),
    )
    output_neuron.backward(grad_output_neuron)
    assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

    # Move gradients back to CPU
    grad_q_neuron = q_neuron.grad.cpu()
    grad_k_neuron = k_neuron.grad.cpu()
    grad_v_neuron = v_neuron.grad.cpu()

    # Compare gradients
    rtol = 5e-2  # 5% relative tolerance
    atol = 5e-2  # 0.05 absolute tolerance

    torch.testing.assert_close(grad_q_neuron, grad_q_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(grad_k_neuron, grad_k_cpu, rtol=rtol, atol=atol)
    torch.testing.assert_close(grad_v_neuron, grad_v_cpu, rtol=rtol, atol=atol)

    print(f"MLIR fallback gradients match CPU reference (Q:{q_heads}, KV:{kv_heads})")


@patch(
    "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
    wraps=convert_fx_to_stablehlo,
)
def test_sdpa_ir_cache_correctness(mock_compiler):
    """Test that IR cache is properly incremented and hit on subsequent calls."""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    # Disable persistent cache
    with patch.object(hlo_cache, "_enabled", False):
        device = torch.device("neuron", 0)
        batch_size, num_heads, seq_len, head_dim = 2, 4, 512, 128

        q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

        initial_count = mock_compiler.call_count

        # First call - should trace and cache IR
        with torch.no_grad():
            output1 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        assert mock_compiler.call_count >= initial_count + 1, "Compiler was not called as expected"
        traced_call_count = mock_compiler.call_count
        # Second call - should use cached IR (cache size unchanged)
        with torch.no_grad():
            output2 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        assert mock_compiler.call_count == traced_call_count, "Compiler called again"

        # Third call - should also use cached IR (cache size unchanged)
        with torch.no_grad():
            output3 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        assert mock_compiler.call_count == traced_call_count, "Compiler called again"

        # Verify outputs are consistent
        torch.testing.assert_close(output1.cpu(), output2.cpu(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(output1.cpu(), output3.cpu(), rtol=1e-5, atol=1e-5)


@patch(
    "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
    wraps=convert_fx_to_stablehlo,
)
def test_sdpa_ir_cache_different_inputs_same_shape(mock_compiler):
    """Test IR cache hit with different inputs, same shapes."""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    # Disable persistent cache
    with patch.object(hlo_cache, "_enabled", False):
        device = torch.device("neuron", 0)
        batch_size, num_heads, seq_len, head_dim = 2, 4, 512, 64

        # First call with specific input values
        torch.manual_seed(42)
        q1 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        k1 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        v1 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

        initial_count = mock_compiler.call_count

        with torch.no_grad():
            output1 = F.scaled_dot_product_attention(q1, k1, v1, dropout_p=0.0, is_causal=False)

        assert mock_compiler.call_count >= initial_count + 1, "Compiler was not called as expected"
        traced_call_count = mock_compiler.call_count

        # Second call with different input values but same shapes - should hit cache
        torch.manual_seed(123)
        q2 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        k2 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        v2 = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

        with torch.no_grad():
            output2 = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=0.0, is_causal=False)

        assert mock_compiler.call_count == traced_call_count, "Compiler called again"

        # Verify shapes are the same
        assert output1.shape == output2.shape

        # Verify outputs are different (since inputs are different)
        # Use a threshold to ensure they're meaningfully different
        # TODO: sub fails with non-contiguous tensors when MLIR is enabled, needs fix
        diff = torch.abs(output1.cpu() - output2.cpu()).mean().item()
        assert diff > 1e-3, f"Outputs should be different with different inputs, but diff={diff}"


@patch(
    "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
    wraps=convert_fx_to_stablehlo,
)
def test_sdpa_ir_cache_different_shapes(mock_compiler):
    """Test that IR cache creates separate entries for different shapes and different inputs."""
    # Disable HLO persistent cache — this test asserts on tracer call counts
    from torch_neuronx.python_ops.compilation import hlo_cache as _hlo_cache_mod

    _orig_enabled = _hlo_cache_mod._enabled
    _hlo_cache_mod._enabled = False

    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    device = torch.device("neuron", 0)

    initial_count = mock_compiler.call_count

    # First shape: batch_size=2, num_heads=4, seq_len=128, head_dim=64
    torch.manual_seed(42)
    q1 = torch.randn(1, 4, 512, 128, device=device)
    k1 = torch.randn(1, 4, 512, 128, device=device)
    v1 = torch.randn(1, 4, 512, 128, device=device)

    with torch.no_grad():
        output1 = F.scaled_dot_product_attention(q1, k1, v1, dropout_p=0.0, is_causal=False)

    assert mock_compiler.call_count >= initial_count + 1, "Compiler was not called as expected"
    traced_call_count = mock_compiler.call_count

    # Second shape: batch_size=1, num_heads=8, seq_len=256, head_dim=64 (different shape)
    torch.manual_seed(123)
    q2 = torch.randn(1, 8, 512, 128, device=device)
    k2 = torch.randn(1, 8, 512, 128, device=device)
    v2 = torch.randn(1, 8, 512, 128, device=device)

    with torch.no_grad():
        output2 = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=0.0, is_causal=False)

    assert mock_compiler.call_count >= traced_call_count + 1, "Compiler was not called as expected"
    traced_call_count = mock_compiler.call_count
    # Third call with first shape again - should hit cache (size stays at 2)
    torch.manual_seed(456)
    q3 = torch.randn(1, 4, 512, 128, device=device)
    k3 = torch.randn(1, 4, 512, 128, device=device)
    v3 = torch.randn(1, 4, 512, 128, device=device)

    with torch.no_grad():
        output3 = F.scaled_dot_product_attention(q3, k3, v3, dropout_p=0.0, is_causal=False)

    assert mock_compiler.call_count == traced_call_count, "Compiler was not called as expected"

    # Verify output shapes
    assert output1.shape == (1, 4, 512, 128)
    assert output2.shape == (1, 8, 512, 128)
    assert output3.shape == (1, 4, 512, 128)

    _hlo_cache_mod._enabled = _orig_enabled


def test_scaled_dot_product_attention_uses_mlir_with_dropout():
    """Test that dropout SDPA runs on Neuron (not NKI, which doesn't support dropout)."""

    device = "neuron"
    batch_size, num_heads, seq_len, head_dim = 1, 8, 512, 64

    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

    with torch.no_grad(), track_neuron_ops():
        output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)

    assert output.shape == (batch_size, num_heads, seq_len, head_dim)
    assert output.device.type == "neuron"
    assert_op_runs_on_neuron("_scaled_dot_product_fused_attention_overrideable")


@pytest.mark.parametrize(
    "is_causal,use_attn_bias",
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_scaled_dot_product_attention_dropout_backward_uses_forward_mask(is_causal, use_attn_bias):
    """Test that eager SDPA backward uses the dropout mask sampled by forward."""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(0)
    batch_size, num_heads, seq_len = 2, 2, 16
    q = torch.randn(batch_size, num_heads, seq_len, seq_len)
    k = torch.randn(batch_size, num_heads, seq_len, seq_len)
    v = torch.eye(seq_len).expand(batch_size, num_heads, seq_len, seq_len).contiguous()
    grad_output = torch.randn(batch_size, num_heads, seq_len, seq_len)
    attn_bias = torch.randn(batch_size, num_heads, seq_len, seq_len) if use_attn_bias else None

    q_neuron = q.to("neuron").requires_grad_()
    k_neuron = k.to("neuron").requires_grad_()
    v_neuron = v.to("neuron").requires_grad_()
    attn_bias_neuron = attn_bias.to("neuron") if attn_bias is not None else None

    with track_neuron_ops():
        output = F.scaled_dot_product_attention(
            q_neuron,
            k_neuron,
            v_neuron,
            attn_mask=attn_bias_neuron,
            dropout_p=0.3,
            is_causal=is_causal,
        )
        output.backward(grad_output.to("neuron"))

    # With V=I, output is the attention matrix after dropout. Its nonzero
    # entries identify the mask sampled by the Neuron forward.
    dropout_keep = output.detach().float().cpu() != 0
    q_reference = q.detach().clone().requires_grad_()
    k_reference = k.detach().clone().requires_grad_()
    v_reference = v.detach().clone().requires_grad_()
    attention_probs = F.scaled_dot_product_attention(
        q_reference,
        k_reference,
        v,
        attn_mask=attn_bias,
        dropout_p=0.0,
        is_causal=is_causal,
    )
    reference_output = (attention_probs * dropout_keep / 0.7) @ v_reference
    reference_output.backward(grad_output)

    for actual, expected in (
        (q_neuron.grad, q_reference.grad),
        (k_neuron.grad, k_reference.grad),
        (v_neuron.grad, v_reference.grad),
    ):
        torch.testing.assert_close(
            actual.float().cpu(),
            expected,
            rtol=1e-3,
            atol=1e-4,
        )
    assert_op_runs_on_neuron("_scaled_dot_product_fused_attention_overrideable")
    assert_op_runs_on_neuron("_scaled_dot_product_fused_attention_overrideable_backward")


def test_sdpa_stride_cache_hit_for_views():
    """Test that SDPA with different input strides (from slicing) shares cache entries.

    Views of different-sized parent tensors produce the same logical shape but
    different stride[0]. The cache key should normalize contiguous strides so
    these share a single compiled NEFF.
    """
    device = "neuron"
    b, h, s, d = 1, 8, 512, 64

    # Warmup: standard strides + non-standard strides (run twice to warm NRT path)
    for _ in range(2):
        q0 = torch.randn(b, h, s, d, device=device)
        with torch.no_grad():
            F.scaled_dot_product_attention(q0, q0, q0)
        parent0 = torch.randn(b, h + 2, s, d, device=device)
        q0 = parent0[:, :h, :, :]
        with torch.no_grad():
            F.scaled_dot_product_attention(q0, q0, q0)
        torch.neuron.synchronize()

    # Test: multiple different stride patterns should all be fast (<2ms)
    times = []
    for i in range(5):
        parent = torch.randn(b, h + i, s, d, device=device)
        q = parent[:, :h, :, :]
        torch.neuron.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            F.scaled_dot_product_attention(q, q, q)
        torch.neuron.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    # Median should be fast — no recompilation. Use median to filter jitter.
    median_time = sorted(times)[len(times) // 2]
    assert median_time < 10, (
        f"Median SDPA call took {median_time:.1f}ms (expected <10ms, "
        f"cache key may include strides). All times: " + ", ".join(f"{t:.1f}" for t in times)
    )


def test_fused_attention_overrideable_lse_shape():
    """Test that _scaled_dot_product_fused_attention_overrideable returns LSE with
    ATen-spec shape [B, H, S] (not the NKI tiled layout [B, H, 128, S/128]).

    Required for ring attention (diffusers context parallelism) which expects
    LSE shape [B, H, S] to accumulate partial attention results across ranks.
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    device = torch.device("neuron", 0)
    batch_size, num_heads, seq_len, head_dim = 1, 8, 512, 64

    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)

    # Call the overrideable op directly (training=True since requires_grad=True)
    result = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        q, k, v, attn_bias=None, dropout_p=0.0, is_causal=False, return_debug_mask=False
    )
    out, lse = result[0], result[1]

    # Output shape: [B, H, S, D]
    assert out.shape == (
        batch_size,
        num_heads,
        seq_len,
        head_dim,
    ), f"Unexpected output shape: {out.shape}"
    # LSE shape must match ATen spec: [B, H, S]
    assert lse.shape == (batch_size, num_heads, seq_len), (
        f"LSE shape {lse.shape} does not match ATen spec [B, H, S] = "
        f"[{batch_size}, {num_heads}, {seq_len}]. "
        f"NKI tiled layout [B, H, 128, S/128] must be reshaped before returning."
    )
    assert lse.dtype == torch.float32, f"LSE dtype should be float32, got {lse.dtype}"


def test_fused_attention_overrideable_lse_inside_autograd_function():
    """Test that LSE is non-empty inside torch.autograd.Function.forward.

    torch.autograd.Function.forward runs with grad disabled, so torch.is_grad_enabled()
    is False. The NKI kernel must still compute and return LSE because
    _scaled_dot_product_fused_attention_overrideable always returns LSE per its
    ATen output contract — ring attention depends on this.
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    device = torch.device("neuron", 0)
    batch_size, num_heads, seq_len, head_dim = 1, 8, 512, 64
    lse_results = {}

    class _TestFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            # grad is disabled here — LSE must still be computed
            assert (
                not torch.is_grad_enabled()
            ), "Expected grad to be disabled in autograd.Function.forward"
            result = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
                q, k, v, attn_bias=None, dropout_p=0.0, is_causal=False, return_debug_mask=False
            )
            lse_results["lse"] = result[1]
            return result[0]

        @staticmethod
        def backward(ctx, grad):
            return grad, grad, grad

    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, requires_grad=True)

    _TestFn.apply(q, k, v)

    lse = lse_results["lse"]
    assert lse.numel() > 0, "LSE must not be empty inside autograd.Function.forward (grad disabled)"
    assert lse.shape == (
        batch_size,
        num_heads,
        seq_len,
    ), f"LSE shape {lse.shape} != expected [{batch_size}, {num_heads}, {seq_len}]"


# ---------------------------------------------------------------------------
# Non-contiguous input stride tests
# ---------------------------------------------------------------------------
# The MLIR cases explicitly disable NKI selection. The NKI cases use a
# supported shape and exercise the default implementation ordering.
#
# For transpose(1,2), the original tensor has the shape (B, L, H, D).
# The transpose produces the supported shape (B, H, L, D).
# ---------------------------------------------------------------------------

_MLIR_NONCONTIG_CASES = [
    ("chunk_last_dim", lambda: torch.randn(1, 1, 512, 512 * 3).chunk(3, dim=-1)[0]),
    ("transpose_1_2", lambda: torch.randn(2, 4, 512, 512).transpose(1, 2)),
    (
        "as_strided_gaps",
        lambda: torch.randn(1, 1, 512, 1024).as_strided(
            (1, 1, 512, 512), (524288, 524288, 1024, 1)
        ),
    ),
    ("expand_zero_stride", lambda: torch.randn(1, 1, 512, 512).expand(2, 1, 512, 512)),
]

_NKI_NONCONTIG_CASES = [
    ("chunk_last_dim", lambda: torch.randn(1, 1, 512, 64 * 3).chunk(3, dim=-1)[0]),
    ("transpose_1_2", lambda: torch.randn(2, 512, 4, 64).transpose(1, 2)),  # (B,L,H,D) → (B,H,L,D)
    (
        "as_strided_gaps",
        lambda: torch.randn(1, 1, 512, 128).as_strided((1, 1, 512, 64), (32768, 32768, 128, 1)),
    ),
    ("expand_zero_stride", lambda: torch.randn(1, 1, 512, 64).expand(2, 1, 512, 64)),
]


def _run_noncontig_sdpa(q_cpu_fn):
    """Run SDPA on neuron and assert output strides and values match CPU."""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    q_cpu = q_cpu_fn()
    q_neu = q_cpu.to("neuron")
    with torch.no_grad():
        out_cpu = F.scaled_dot_product_attention(q_cpu, q_cpu, q_cpu)
        out_neu = F.scaled_dot_product_attention(q_neu, q_neu, q_neu)
    assert (
        out_neu.stride() == out_cpu.stride()
    ), f"stride mismatch: neuron={out_neu.stride()} cpu={out_cpu.stride()}"
    torch.testing.assert_close(out_neu.cpu(), out_cpu, rtol=5e-2, atol=5e-3)


@pytest.mark.parametrize(
    "name,q_cpu_fn", _MLIR_NONCONTIG_CASES, ids=[c[0] for c in _MLIR_NONCONTIG_CASES]
)
@patch(
    "torch_neuronx.python_ops.scaled_dot_product_fused_attention."
    "ScaledDotProductFusedAttentionNKIImpl.can_handle",
    return_value=False,
)
def test_sdpa_noncontig_mlir(_mocked_handle, name, q_cpu_fn):
    """SDPA output strides match CPU for non-contiguous inputs on the forced MLIR path."""
    _run_noncontig_sdpa(q_cpu_fn)


@pytest.mark.parametrize(
    "name,q_cpu_fn", _NKI_NONCONTIG_CASES, ids=[c[0] for c in _NKI_NONCONTIG_CASES]
)
def test_sdpa_noncontig_nki(name, q_cpu_fn):
    """SDPA output strides match CPU for non-contiguous inputs on the NKI path (D=64, L%512==0)."""
    _run_noncontig_sdpa(q_cpu_fn)


def test_scaled_dot_product_attention_fully_masked_rows():
    """Bool attn_mask with rows that are entirely False must produce finite output.

    Regression for fully-masked-row NaN in the MLIR softmax: a row of all-False
    bool mask is converted to additive -inf and makes max_logits = -inf, so the
    naive (logits - max_logits) subtraction yields NaN. The MLIR path now
    detects fully-masked rows and zeros their attention weights.
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(0)
    device = torch.device("neuron", 0)
    batch_size, num_heads, seq_len, d_head = 1, 4, 32, 32
    left_pad = 10

    q_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3
    k_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3
    v_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3

    # Bool mask: first `left_pad` query positions cannot attend to anything;
    # the active region is a (seq_len-left_pad)x(seq_len-left_pad) lower-triangular submatrix.
    i = torch.arange(seq_len).unsqueeze(1)
    j = torch.arange(seq_len).unsqueeze(0)
    attn_mask_cpu = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=torch.bool)
    attn_mask_cpu[0, 0] = (i >= left_pad) & (j >= left_pad) & (j <= i)

    sdpa_kwargs = {"dropout_p": 0.0, "scale": 1.0 / math.sqrt(d_head), "is_causal": False}

    with torch.no_grad():
        output_cpu = F.scaled_dot_product_attention(
            q_cpu, k_cpu, v_cpu, attn_mask=attn_mask_cpu, **sdpa_kwargs
        )

    with torch.no_grad(), track_neuron_ops():
        output_neuron = F.scaled_dot_product_attention(
            q_cpu.to(device),
            k_cpu.to(device),
            v_cpu.to(device),
            attn_mask=attn_mask_cpu.to(device),
            **sdpa_kwargs,
        )
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")

    output_neuron_cpu = output_neuron.cpu()
    assert torch.isfinite(output_neuron_cpu).all(), (
        f"Output contains non-finite values: "
        f"nan={int(torch.isnan(output_neuron_cpu).sum())}, "
        f"inf={int(torch.isinf(output_neuron_cpu).sum())}"
    )
    # The first `left_pad` query rows are fully masked → output is 0.
    assert torch.equal(
        output_neuron_cpu[:, :, :left_pad, :],
        torch.zeros(batch_size, num_heads, left_pad, d_head),
    )
    # The remaining rows should match CPU SDPA semantics on the active submatrix.
    torch.testing.assert_close(
        output_neuron_cpu[:, :, left_pad:, :],
        output_cpu[:, :, left_pad:, :],
        rtol=1e-2,
        atol=1e-2,
    )


def test_scaled_dot_product_attention_fully_masked_rows_backward():
    """Bool attn_mask with fully-False rows must produce finite gradients.

    Regression for fully-masked-row NaN in the MLIR backward: lse is -inf and
    logits is -inf for those rows, so exp(logits - lse) would be NaN and
    cascade into grad_q / grad_k / grad_v. The backward path now detects
    fully-masked rows and zeros their probs (and thus their grads).
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(0)
    device = torch.device("neuron", 0)
    batch_size, num_heads, seq_len, d_head = 1, 4, 32, 32
    left_pad = 10

    q_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3
    k_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3
    v_cpu = torch.rand(batch_size, num_heads, seq_len, d_head, dtype=torch.float32) * 3

    i = torch.arange(seq_len).unsqueeze(1)
    j = torch.arange(seq_len).unsqueeze(0)
    attn_mask_cpu = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=torch.bool)
    attn_mask_cpu[0, 0] = (i >= left_pad) & (j >= left_pad) & (j <= i)

    sdpa_kwargs = {"dropout_p": 0.0, "scale": 1.0 / math.sqrt(d_head), "is_causal": False}

    grad_output = torch.randn(batch_size, num_heads, seq_len, d_head, dtype=torch.float32)

    q_neuron = q_cpu.detach().clone().to(device).requires_grad_(True)
    k_neuron = k_cpu.detach().clone().to(device).requires_grad_(True)
    v_neuron = v_cpu.detach().clone().to(device).requires_grad_(True)

    with track_neuron_ops():
        output_neuron = F.scaled_dot_product_attention(
            q_neuron, k_neuron, v_neuron, attn_mask=attn_mask_cpu.to(device), **sdpa_kwargs
        )
        output_neuron.backward(grad_output.to(device))
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

    grad_q = q_neuron.grad.cpu()
    grad_k = k_neuron.grad.cpu()
    grad_v = v_neuron.grad.cpu()

    for name, grad in [("grad_q", grad_q), ("grad_k", grad_k), ("grad_v", grad_v)]:
        assert torch.isfinite(grad).all(), (
            f"{name} contains non-finite values: "
            f"nan={int(torch.isnan(grad).sum())}, inf={int(torch.isinf(grad).sum())}"
        )

    # The first `left_pad` query rows are fully masked → grad_q is 0 on those rows.
    assert torch.equal(
        grad_q[:, :, :left_pad, :], torch.zeros(batch_size, num_heads, left_pad, d_head)
    )


def _repeat_kv_expand_reshape(t: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Verbatim of transformers.integrations.sdpa_attention.repeat_kv.

    The expand+reshape produces a view with stride=0 on broadcast dims.
    """
    b, kv, s, d = t.shape
    return t[:, :, None, :, :].expand(b, kv, n_rep, s, d).reshape(b, kv * n_rep, s, d)


@pytest.mark.parametrize(
    "q_heads,kv_heads,seq_len,d_head,dtype",
    [
        # MLIR backward path (D > 128).
        (8, 1, 1280, 256, torch.bfloat16),
        # NKI backward path (D <= 128, L % 512 == 0).
        (8, 1, 512, 64, torch.bfloat16),
    ],
    ids=["mlir_path_d256", "nki_path_d64"],
)
def test_sdpa_backward_stride0_kv_from_expand_reshape(q_heads, kv_heads, seq_len, d_head, dtype):
    """Regression: SDPA backward must not crash on stride=0 K/V from repeat_kv.

    Numerical accuracy for GQA backward is covered by
    test_scaled_dot_product_attention_accuracy.
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(0)
    device = torch.device("neuron", 0)
    batch_size = 1
    n_rep = q_heads // kv_heads

    q = torch.randn(
        batch_size, q_heads, seq_len, d_head, dtype=dtype, device=device
    ).requires_grad_()
    k = torch.randn(
        batch_size, kv_heads, seq_len, d_head, dtype=dtype, device=device
    ).requires_grad_()
    v = torch.randn(
        batch_size, kv_heads, seq_len, d_head, dtype=dtype, device=device
    ).requires_grad_()

    k_in = _repeat_kv_expand_reshape(k, n_rep)
    v_in = _repeat_kv_expand_reshape(v, n_rep)
    assert k_in.stride()[:2] == (0, 0), f"expected stride=(0,0,...), got {k_in.stride()}"
    assert v_in.stride()[:2] == (0, 0), f"expected stride=(0,0,...), got {v_in.stride()}"

    grad_output = torch.randn(batch_size, q_heads, seq_len, d_head, dtype=dtype, device=device)

    with track_neuron_ops():
        out = F.scaled_dot_product_attention(
            q, k_in, v_in, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=False
        )
        out.backward(grad_output)  # used to raise overlap-write here

        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable")
        assert_op_runs_on_neuron("aten::_scaled_dot_product_fused_attention_overrideable_backward")

    # autograd sum-reduces grads back to the original kv_heads shape
    assert q.grad.shape == q.shape
    assert k.grad.shape == k.shape
    assert v.grad.shape == v.shape

    for name, g in [("q.grad", q.grad), ("k.grad", k.grad), ("v.grad", v.grad)]:
        assert torch.isfinite(g).all(), f"{name} contains non-finite values"

    # Check leaf grad strides match CPU reference
    cpu = torch.device("cpu")
    q_cpu = torch.randn(
        batch_size, q_heads, seq_len, d_head, dtype=dtype, device=cpu
    ).requires_grad_()
    k_cpu = torch.randn(
        batch_size, kv_heads, seq_len, d_head, dtype=dtype, device=cpu
    ).requires_grad_()
    v_cpu = torch.randn(
        batch_size, kv_heads, seq_len, d_head, dtype=dtype, device=cpu
    ).requires_grad_()
    assert q_cpu.device.type == "cpu"
    assert k_cpu.device.type == "cpu"
    assert v_cpu.device.type == "cpu"
    k_in_cpu = _repeat_kv_expand_reshape(k_cpu, n_rep)
    v_in_cpu = _repeat_kv_expand_reshape(v_cpu, n_rep)
    grad_output_cpu = torch.randn(batch_size, q_heads, seq_len, d_head, dtype=dtype, device=cpu)

    out_cpu = F.scaled_dot_product_attention(
        q_cpu,
        k_in_cpu,
        v_in_cpu,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
        enable_gqa=False,
    )
    out_cpu.backward(grad_output_cpu)

    assert q.grad.stride() == q_cpu.grad.stride(), (q.grad.stride(), q_cpu.grad.stride())
    assert k.grad.stride() == k_cpu.grad.stride(), (k.grad.stride(), k_cpu.grad.stride())
    assert v.grad.stride() == v_cpu.grad.stride(), (v.grad.stride(), v_cpu.grad.stride())


def test_scaled_dot_product_attention_zero_qk_head_dim():
    """Zero-size query/key head dim (embedding dim == 0).

    The fused NKI/MLIR kernels behind the 'overrideable' backend cannot handle
    empty inputs, so `_fused_sdp_choice_neuron` routes this to the math backend
    (matmul + softmax), which handles empty tensors like CPU/CUDA. Regression
    test for the "Expected Tensor but got InvalidTag" corruption on head_dim=0.
    """
    torch.manual_seed(0)
    device = torch.device("neuron", 0)
    for value_dim in (1, 8):
        for scale in (1.0, None):
            q = torch.empty((1, 16, 16, 0), device=device)
            k = torch.empty((1, 16, 16, 0), device=device)
            v = torch.randn((1, 16, 16, value_dim), device=device)

            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale)
            ref = F.scaled_dot_product_attention(
                q.cpu(), k.cpu(), v.cpu(), dropout_p=0.0, scale=scale
            )

            assert out.shape == (1, 16, 16, value_dim)
            assert out.device.type == "neuron"
            torch.testing.assert_close(out.cpu(), ref)


def test_scaled_dot_product_attention_empty_value():
    """Empty value tensor: head_dim_v == 0 (Q/K non-empty) and seq_k == 0.

    These are the empty-V edge cases. head_dim_v == 0 is caught only by the
    `value.numel() == 0` branch of `_fused_sdp_choice_neuron` (Q and K are
    non-empty there), so this guards that specific routing. The math backend
    produces the CPU-matching empty / all-zero output; the fused NKI/MLIR
    kernels reject empty inputs.
    """
    torch.manual_seed(0)
    device = torch.device("neuron", 0)

    # (label, q_shape, k_shape, v_shape) — expected out shape is q_shape[:-1] + (v_shape[-1],)
    cases = [
        ("head_dim_v=0", (1, 4, 10, 8), (1, 4, 10, 8), (1, 4, 10, 0)),
        ("seq_k=0", (1, 4, 10, 8), (1, 4, 0, 8), (1, 4, 0, 8)),
    ]
    for label, q_shape, k_shape, v_shape in cases:
        q = torch.randn(*q_shape, device=device, requires_grad=True)
        k = torch.randn(*k_shape, device=device, requires_grad=True)
        v = torch.randn(*v_shape, device=device, requires_grad=True)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

        expected_shape = (*q_shape[:-1], v_shape[-1])
        assert out.shape == expected_shape, label
        assert out.device.type == "neuron"

        ref = F.scaled_dot_product_attention(q.cpu(), k.cpu(), v.cpu(), dropout_p=0.0)
        torch.testing.assert_close(out.cpu(), ref)

        # Backward must produce input-shaped grads (matches upstream test_sdpa_zero_output).
        out.sum().backward()
        assert q.grad.shape == q.shape, label
        assert k.grad.shape == k.shape, label
        assert v.grad.shape == v.shape, label


def test_scaled_dot_product_attention_float64_downcasts():
    """A float64 query computes in float32 and returns float64.

    Neuron computes SDPA in float32, and the platform casts float64 to float32
    for every other op (add, matmul, softmax all accept float64). SDPA used to
    reject Double outright because it skips DowncastArgs.
    """
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(42)
    device = torch.device("neuron", 0)
    cpu_q = torch.randn(1, 2, 8, 16, dtype=torch.float64)

    with torch.no_grad():
        actual = F.scaled_dot_product_attention(
            cpu_q.to(device), cpu_q.to(device), cpu_q.to(device)
        )
        expected = F.scaled_dot_product_attention(cpu_q, cpu_q, cpu_q)

    assert actual.dtype == torch.float64
    assert actual.shape == expected.shape
    # Compared at float32 precision: the values are computed in float32 on Neuron.
    torch.testing.assert_close(
        actual.cpu().to(torch.float32), expected.to(torch.float32), rtol=1e-2, atol=1e-2
    )


def test_scaled_dot_product_attention_float64_with_mask():
    """A float64 attn_mask is downcast alongside query, key and value."""
    if not torch.neuron.is_available():
        pytest.skip("Neuron device not available")

    torch.manual_seed(42)
    device = torch.device("neuron", 0)
    cpu_q = torch.randn(1, 2, 8, 8, dtype=torch.float64)
    cpu_mask = torch.zeros(8, 8, dtype=torch.float64)

    with torch.no_grad():
        actual = F.scaled_dot_product_attention(
            cpu_q.to(device), cpu_q.to(device), cpu_q.to(device), cpu_mask.to(device)
        )
        expected = F.scaled_dot_product_attention(cpu_q, cpu_q, cpu_q, cpu_mask)

    assert actual.dtype == torch.float64
    torch.testing.assert_close(
        actual.cpu().to(torch.float32), expected.to(torch.float32), rtol=1e-2, atol=1e-2
    )


_VARLEN_FWD_OP = "aten::_flash_attention_forward"
_VARLEN_BWD_OP = "aten::_flash_attention_backward"
_VARLEN_OUT_OP = "aten::_flash_attention_forward_no_dropout_inplace"
_VARLEN_UNSUPPORTED_MATCH = "not supported on Neuron"
# The measured rel-L2 error of the output is approximately 0.0025 for bf16 and 0.003 for fp16 and
# fp32. The grad error is below 0.005 for every dtype.
_VARLEN_MAX_REL_L2 = 1e-2


def _varlen_doc_lens(total, split):
    """Return the document lengths for the named split of `total` packed tokens."""
    if split == "one_doc":
        lens = [total]
    elif split == "equal":
        lens = [total // 8] * 8
    elif split == "straddle":
        # Each document boundary is 64 tokens from a 128-token tile boundary.
        lens = [64] + [384] * ((total - 64) // 384)
        if total > sum(lens):
            lens.append(total - sum(lens))
    elif split == "len1":
        lens = [1, 1, 254, 1, total - 258, 1]
    else:
        max_len = {"short": 127, "random": total // 2}[split]
        gen = torch.Generator().manual_seed(0)
        lens = []
        while sum(lens) < total:
            n = int(torch.randint(1, max_len + 1, (1,), generator=gen))
            lens.append(min(n, total - sum(lens)))
    assert sum(lens) == total, (split, total)
    return lens


def _varlen_cu_seq(doc_lens, device):
    return torch.tensor([0, *doc_lens]).cumsum(0).to(dtype=torch.int32, device=device)


def _varlen_inputs(total, hq, hkv, head_dim, dtype):
    """Return the packed (T, H, D) query, key, value and grad_out on CPU."""
    gen = torch.Generator().manual_seed(0)
    # Generate the values in `dtype`, not as bf16 values, so that the error of fp16 and fp32
    # includes the bf16 rounding inside the kernel.
    q, k, v = (torch.randn(total, h, head_dim, generator=gen).to(dtype) for h in (hq, hkv, hkv))
    # A small grad_out, as in test_scaled_dot_product_attention_accuracy, keeps the bf16 grad
    # error below atol.
    grad_out = torch.randn(total, hq, head_dim, generator=gen).clamp(-1, 1) * 0.1
    return q, k, v, grad_out.to(dtype)


def _varlen_reference(query, key, value, doc_lens, *, causal, scale, grad_out=None):
    """Run CPU fp32 SDPA on each document. Return the packed output and the input grads."""
    q, k, v = (t.detach().float().requires_grad_(grad_out is not None) for t in (query, key, value))
    outs = []
    for qd, kd, vd in zip(q.split(doc_lens), k.split(doc_lens), v.split(doc_lens), strict=True):
        out = F.scaled_dot_product_attention(
            qd.transpose(0, 1),
            kd.transpose(0, 1),
            vd.transpose(0, 1),
            is_causal=causal,
            scale=scale,
            enable_gqa=True,
        )
        outs.append(out.transpose(0, 1))
    out = torch.cat(outs)
    if grad_out is None:
        return out.detach(), None
    out.backward(grad_out.float())
    return out.detach(), (q.grad, k.grad, v.grad)


def _varlen_reference_lse(query, key, doc_lens, *, causal, scale):
    """Return the CPU fp32 log-sum-exp of the scaled scores of each document, shape (Hq, T)."""
    q = query.float()
    k = key.float().repeat_interleave(q.shape[1] // key.shape[1], dim=1)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    lses = []
    for qd, kd in zip(q.split(doc_lens), k.split(doc_lens), strict=True):
        scores = torch.einsum("qhd,khd->hqk", qd, kd) * scale
        if causal:
            n = qd.shape[0]
            scores = scores.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
        lses.append(scores.logsumexp(dim=-1))
    return torch.cat(lses, dim=1)


def _varlen_reference_qk(query, key, value, q_lens, k_lens, *, causal, grad_out):
    """Run CPU fp32 attention with different query and key documents, as in FlashAttention.

    The causal mask aligns to the end of each document. A query with no keys gets output 0.
    Return the packed output and the input grads.
    """
    q, k, v = (t.detach().float().requires_grad_() for t in (query, key, value))
    groups = q.shape[1] // k.shape[1]
    outs = []
    for qd, kd, vd in zip(q.split(q_lens), k.split(k_lens), v.split(k_lens), strict=True):
        kd, vd = (t.repeat_interleave(groups, dim=1) for t in (kd, vd))
        mask = torch.ones(qd.shape[0], kd.shape[0], dtype=torch.bool)
        if causal:
            mask = mask.tril(kd.shape[0] - qd.shape[0])
        scores = torch.einsum("qhd,khd->hqk", qd, kd) / math.sqrt(q.shape[-1])
        probs = scores.masked_fill(~mask, -1e30).softmax(dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, vd) * mask.any(dim=1)[:, None, None]
        outs.append(out)
    out = torch.cat(outs)
    out.backward(grad_out.float())
    return out.detach(), (q.grad, k.grad, v.grad)


def _run_varlen_attn(query, key, value, doc_lens, *, causal=False, out=None, **kwargs):
    """Call varlen_attn, or varlen_attn_out if `out` is given. Q and K/V use the same documents."""
    cu_seq = _varlen_cu_seq(doc_lens, query.device)
    max_len = max(doc_lens)
    args = (query, key, value, cu_seq, cu_seq, max_len, max_len)
    kwargs.setdefault("window_size", (-1, 0) if causal else (-1, -1))
    kwargs["enable_gqa"] = query.shape[1] != key.shape[1]
    if out is None:
        return varlen_attn(*args, **kwargs)
    return varlen_attn_out(out, *args, **kwargs)


def _assert_varlen_close(actual, expected, dtype, name):
    """Compare with the SDPA accuracy tolerances, then compare the relative L2 error."""
    actual = actual.detach().cpu().float()
    # attention_cte computes in bf16, except the softmax statistics, so fp16 and fp32 get bf16
    # accuracy, and the fp32 tolerance is bf16-level too. The kernel rounds the bf16 softmax
    # weights before the PV matmul. In a short document whose value rows cancel, this gives an
    # absolute error near 5e-3, so use atol 1e-2 for every dtype.
    rtol, atol = (1e-2, 1e-2) if dtype == torch.float32 else (5e-2, 1e-2)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}")
    rel_l2 = ((actual - expected).norm() / expected.norm()).item()
    assert rel_l2 < _VARLEN_MAX_REL_L2, f"{name}: rel_l2={rel_l2:.4f}"


_VARLEN_PARAMS = "total,split,hq,hkv,head_dim,dtype,causal,scale"
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32


def _varlen_op_kwargs(backward=False):
    """Return neuron kwargs for aten::_flash_attention_forward, or _backward, on two documents.

    The backward tensors are empty. The tests that use them expect an error before the kernel runs.
    """
    doc_lens = [100, 156]
    q, k, v, _ = (t.to("neuron") for t in _varlen_inputs(sum(doc_lens), 4, 2, 64, _BF16))
    cu_seq = _varlen_cu_seq(doc_lens, q.device)
    kwargs = {
        "query": q,
        "key": k,
        "value": v,
        "cum_seq_q": cu_seq,
        "cum_seq_k": cu_seq,
        "max_q": max(doc_lens),
        "max_k": max(doc_lens),
        "dropout_p": 0.0,
        "is_causal": False,
    }
    if not backward:
        return {**kwargs, "return_debug_mask": False}
    rng_state = torch.empty(2, dtype=torch.uint64, device=q.device)
    return {
        **kwargs,
        "grad_out": torch.empty_like(q),
        "out": torch.empty_like(q),
        "logsumexp": torch.empty(q.shape[1], q.shape[0], dtype=torch.float32, device=q.device),
        "rng_state": rng_state,
        "unused": rng_state,
    }


def _varlen_invalid_like(t, problem):
    """Return an empty tensor like t, but on the CPU, with another dtype or with another shape."""
    if problem == "device":
        return torch.empty(t.shape, dtype=t.dtype)
    if problem == "dtype":
        return torch.empty_like(
            t, dtype=torch.float16 if t.dtype == torch.float32 else torch.float32
        )
    # copy_ broadcasts into this shape without an error.
    return t.new_empty((2, *t.shape))


class TestVarlenAttention:
    """varlen_attn on Neuron through aten::_flash_attention_forward and _backward."""

    @pytest.mark.parametrize(
        _VARLEN_PARAMS,
        [
            pytest.param(
                1024, "one_doc", 8, 8, 128, _BF16, True, None, id="one_doc-causal-mha-bf16"
            ),
            pytest.param(
                1500, "one_doc", 8, 2, 64, _FP32, False, None, id="one_doc-T1500-gqa-fp32"
            ),
            pytest.param(4096, "equal", 8, 2, 128, _BF16, True, None, id="equal-causal-gqa-bf16"),
            pytest.param(1000, "equal", 4, 4, 64, _FP16, False, None, id="equal-T1000-mha-fp16"),
            pytest.param(4096, "random", 8, 2, 128, _BF16, True, None, id="random-causal-gqa-bf16"),
            pytest.param(2048, "random", 8, 8, 128, _FP32, False, None, id="random-mha-fp32"),
            pytest.param(
                777, "random", 8, 1, 64, _FP16, True, 0.05, id="random-T777-causal-mqa-fp16-scale"
            ),
            pytest.param(2048, "short", 8, 8, 128, _BF16, True, None, id="short-causal-mha-bf16"),
            pytest.param(1000, "short", 8, 2, 64, _BF16, False, None, id="short-T1000-gqa-bf16"),
            pytest.param(
                4096, "straddle", 8, 2, 128, _BF16, True, None, id="straddle-causal-gqa-bf16"
            ),
            pytest.param(
                1500, "straddle", 4, 4, 128, _FP32, True, None, id="straddle-T1500-causal-mha-fp32"
            ),
            pytest.param(4096, "len1", 8, 2, 128, _BF16, True, None, id="len1-causal-gqa-bf16"),
            pytest.param(1027, "len1", 4, 4, 64, _FP32, False, None, id="len1-T1027-mha-fp32"),
            pytest.param(
                1024, "random", 4, 2, 256, _BF16, True, None, id="random-causal-gqa-bf16-d256"
            ),
            pytest.param(
                8192, "random", 8, 2, 128, _BF16, True, None, id="random-T8192-causal-gqa-bf16"
            ),
        ],
    )
    def test_matches_per_doc_sdpa(self, total, split, hq, hkv, head_dim, dtype, causal, scale):
        """The output and the grads match CPU SDPA that runs on each document."""
        doc_lens = _varlen_doc_lens(total, split)
        q, k, v, grad_out = _varlen_inputs(total, hq, hkv, head_dim, dtype)
        ref_out, ref_grads = _varlen_reference(
            q, k, v, doc_lens, causal=causal, scale=scale, grad_out=grad_out
        )

        q_n, k_n, v_n = (t.to("neuron").requires_grad_() for t in (q, k, v))
        with track_neuron_ops():
            out = _run_varlen_attn(q_n, k_n, v_n, doc_lens, causal=causal, scale=scale)
            out.backward(grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        assert out.shape == q.shape
        assert out.dtype == dtype
        _assert_varlen_close(out, ref_out, dtype, "out")
        for name, t, ref in zip(
            ("grad_q", "grad_k", "grad_v"), (q_n, k_n, v_n), ref_grads, strict=True
        ):
            assert t.grad.shape == t.shape
            _assert_varlen_close(t.grad, ref, dtype, name)

    def test_output_contract(self):
        """The output, the LSE and the raw grads have the layout of the upstream flash op."""
        total, hq, hkv = 1000, 8, 2
        doc_lens = _varlen_doc_lens(total, "short")
        q, k, v, grad_out = _varlen_inputs(total, hq, hkv, 128, _BF16)
        ref_out, ref_grads = _varlen_reference(
            q, k, v, doc_lens, causal=True, scale=None, grad_out=grad_out
        )
        ref_lse = _varlen_reference_lse(q, k, doc_lens, causal=True, scale=None)

        q_n, k_n, v_n = (t.to("neuron").requires_grad_() for t in (q, k, v))
        with track_neuron_ops():
            out, lse = _run_varlen_attn(
                q_n, k_n, v_n, doc_lens, causal=True, return_aux=AuxRequest(lse=True)
            )
            # autograd.grad returns the grads of the op. A leaf .grad can be a copy in a new layout.
            grads = torch.autograd.grad(out, (q_n, k_n, v_n), grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        assert out.shape == q_n.shape
        assert out.stride() == torch.empty_like(q_n).stride()
        assert lse.dtype == torch.float32
        assert lse.shape == (hq, total)
        assert lse.is_contiguous()
        for grad, t in zip(grads, (q_n, k_n, v_n), strict=True):
            assert grad.shape == t.shape
            assert grad.is_contiguous()
        _assert_varlen_close(out, ref_out, _BF16, "out")
        _assert_varlen_close(lse, ref_lse, _BF16, "lse")
        for name, grad, ref in zip(("grad_q", "grad_k", "grad_v"), grads, ref_grads, strict=True):
            _assert_varlen_close(grad, ref, _BF16, name)

    def test_noncontiguous_kv(self):
        """K and V can be strided views of one packed KV tensor, as in the upstream tests."""
        total = 2048
        doc_lens = _varlen_doc_lens(total, "random")
        q, k, v, grad_out = _varlen_inputs(total, 8, 2, 128, _BF16)
        ref_out, ref_grads = _varlen_reference(
            q, k, v, doc_lens, causal=True, scale=None, grad_out=grad_out
        )

        q_n = q.to("neuron").requires_grad_()
        kv_n = torch.stack((k, v), dim=1).to("neuron").requires_grad_()
        k_n, v_n = kv_n[:, 0], kv_n[:, 1]
        assert not k_n.is_contiguous()
        assert not v_n.is_contiguous()
        with track_neuron_ops():
            out = _run_varlen_attn(q_n, k_n, v_n, doc_lens, causal=True)
            out.backward(grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        _assert_varlen_close(out, ref_out, _BF16, "out")
        grads = (q_n.grad, kv_n.grad[:, 0], kv_n.grad[:, 1])
        for name, grad, ref in zip(("grad_q", "grad_k", "grad_v"), grads, ref_grads, strict=True):
            _assert_varlen_close(grad, ref, _BF16, name)

    @pytest.mark.parametrize(
        _VARLEN_PARAMS,
        [
            pytest.param(
                1000, "len1", 8, 2, 128, _BF16, True, None, id="len1-T1000-causal-gqa-bf16"
            ),
            pytest.param(
                1500, "straddle", 4, 4, 64, _FP16, False, 0.1, id="straddle-T1500-mha-fp16-scale"
            ),
        ],
    )
    def test_varlen_attn_out(self, total, split, hq, hkv, head_dim, dtype, causal, scale):
        """varlen_attn_out writes the output into `out` and returns the per-document LSE."""
        doc_lens = _varlen_doc_lens(total, split)
        q, k, v, _ = _varlen_inputs(total, hq, hkv, head_dim, dtype)
        ref_out, _ = _varlen_reference(q, k, v, doc_lens, causal=causal, scale=scale)
        ref_lse = _varlen_reference_lse(q, k, doc_lens, causal=causal, scale=scale)

        q_n, k_n, v_n = (t.to("neuron") for t in (q, k, v))
        out = torch.full_like(q_n, float("nan"))
        with torch.no_grad(), track_neuron_ops():
            result, lse = _run_varlen_attn(
                q_n,
                k_n,
                v_n,
                doc_lens,
                causal=causal,
                scale=scale,
                out=out,
                return_aux=AuxRequest(lse=True),
            )
            assert_op_runs_on_neuron(_VARLEN_OUT_OP)

        assert result is out
        assert lse.shape == (hq, total)
        assert lse.dtype == torch.float32
        _assert_varlen_close(out, ref_out, dtype, "out")
        _assert_varlen_close(lse, ref_lse, dtype, "lse")

    @pytest.mark.parametrize(
        "window_size,use_seqused_k",
        [
            pytest.param((64, 64), False, id="two_sided_window"),
            pytest.param((128, -1), False, id="left_window_not_causal"),
            pytest.param((-1, -1), True, id="seqused_k"),
        ],
    )
    def test_varlen_attn_unsupported_args_raise(self, window_size, use_seqused_k):
        """varlen_attn raises NotImplementedError for an unsupported argument."""
        doc_lens = [100, 156]
        q, k, v, _ = (t.to("neuron") for t in _varlen_inputs(sum(doc_lens), 4, 4, 64, _BF16))
        kwargs = {"window_size": window_size}
        if use_seqused_k:
            kwargs["seqused_k"] = torch.tensor(doc_lens, dtype=torch.int32, device=q.device)

        with pytest.raises(NotImplementedError, match=_VARLEN_UNSUPPORTED_MATCH):
            _run_varlen_attn(q, k, v, doc_lens, **kwargs)
            torch.neuron.synchronize()

    @pytest.mark.parametrize(
        "q_lens,k_lens,causal,dtype",
        [
            pytest.param([3, 5], [5, 3], True, _FP32, id="T8-causal-fp32"),
            pytest.param([300, 500, 200], [500, 300, 200], True, _BF16, id="causal-bf16"),
            pytest.param([300, 500, 200], [500, 300, 200], False, _BF16, id="full-bf16"),
            pytest.param(
                [100, 700, 37], [612, 200, 101], True, _FP32, id="Tq837-Tk913-causal-fp32"
            ),
            # The padded lengths differ: 300 pads to 512 and 900 pads to 1024.
            pytest.param([100, 200], [400, 500], True, _BF16, id="Tq300-Tk900-causal-bf16"),
            pytest.param([100, 200], [400, 500], False, _BF16, id="Tq300-Tk900-full-bf16"),
            pytest.param([400, 500], [100, 200], True, _FP32, id="Tq900-Tk300-causal-fp32"),
        ],
    )
    def test_different_query_and_key_documents(self, q_lens, k_lens, causal, dtype):
        """cu_seq_q and cu_seq_k can differ. The causal mask aligns to the end of each document."""
        q, _, _, grad_out = _varlen_inputs(sum(q_lens), 4, 2, 64, dtype)
        _, k, v, _ = _varlen_inputs(sum(k_lens), 4, 2, 64, dtype)
        ref_out, ref_grads = _varlen_reference_qk(
            q, k, v, q_lens, k_lens, causal=causal, grad_out=grad_out
        )

        q_n, k_n, v_n = (t.to("neuron").requires_grad_() for t in (q, k, v))
        with track_neuron_ops():
            out, lse = varlen_attn(
                q_n,
                k_n,
                v_n,
                _varlen_cu_seq(q_lens, q_n.device),
                _varlen_cu_seq(k_lens, q_n.device),
                max(q_lens),
                max(k_lens),
                window_size=(-1, 0) if causal else (-1, -1),
                enable_gqa=True,
                return_aux=AuxRequest(lse=True),
            )
            out.backward(grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        _assert_varlen_close(out, ref_out, dtype, "out")
        for name, t, ref in zip(
            ("grad_q", "grad_k", "grad_v"), (q_n, k_n, v_n), ref_grads, strict=True
        ):
            _assert_varlen_close(t.grad, ref, dtype, name)
        # A query with no keys gets LSE +inf, as in FlashAttention.
        no_keys = torch.cat(
            [
                torch.arange(lq) < (lq - lk if causal else 0)
                for lq, lk in zip(q_lens, k_lens, strict=True)
            ]
        )
        assert torch.isposinf(lse.cpu()[:, no_keys]).all()
        assert torch.isfinite(lse.cpu()[:, ~no_keys]).all()

    @pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
    def test_extra_key_rows(self, causal):
        """K and V can have rows after cu_seq[-1], with one cu_seq tensor for Q and K.

        The extra rows make the padded key length 512 and the padded query length 256. FA2 leaves
        the grads of the extra rows undefined, so compare only the rows inside cu_seq[-1].
        """
        doc_lens = [100, 156]
        total = sum(doc_lens)
        q, k, v, grad_out = _varlen_inputs(total, 4, 2, 64, _BF16)
        _, k_extra, v_extra, _ = _varlen_inputs(44, 4, 2, 64, _BF16)
        ref_out, ref_grads = _varlen_reference(
            q, k, v, doc_lens, causal=causal, scale=None, grad_out=grad_out
        )

        q_n = q.to("neuron").requires_grad_()
        k_n, v_n = (
            torch.cat(t).to("neuron").requires_grad_() for t in ((k, k_extra), (v, v_extra))
        )
        with track_neuron_ops():
            out = _run_varlen_attn(q_n, k_n, v_n, doc_lens, causal=causal)
            out.backward(grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        _assert_varlen_close(out, ref_out, _BF16, "out")
        grads = (q_n.grad, k_n.grad[:total], v_n.grad[:total])
        for name, grad, ref in zip(("grad_q", "grad_k", "grad_v"), grads, ref_grads, strict=True):
            _assert_varlen_close(grad, ref, _BF16, name)

    @pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
    def test_zero_scale(self, causal):
        """scale=0.0 matches CPU SDPA. attention_bwd alone changes a zero scale to 1/sqrt(d)."""
        doc_lens = [300, 500, 200]
        q, k, v, grad_out = _varlen_inputs(sum(doc_lens), 4, 2, 64, _BF16)
        # CPU flash attention gives NaN for causal scale=0.0, because it multiplies the -inf mask
        # by the scale. The math backend scales Q and K before the mask.
        with sdpa_kernel(SDPBackend.MATH):
            ref_out, ref_grads = _varlen_reference(
                q, k, v, doc_lens, causal=causal, scale=0.0, grad_out=grad_out
            )

        q_n, k_n, v_n = (t.to("neuron").requires_grad_() for t in (q, k, v))
        with track_neuron_ops():
            out = _run_varlen_attn(q_n, k_n, v_n, doc_lens, causal=causal, scale=0.0)
            out.backward(grad_out.to("neuron"))
            assert_op_runs_on_neuron(_VARLEN_FWD_OP)
            assert_op_runs_on_neuron(_VARLEN_BWD_OP)

        _assert_varlen_close(out, ref_out, _BF16, "out")
        _assert_varlen_close(v_n.grad, ref_grads[2], _BF16, "grad_v")
        # The scores do not depend on Q or K, so grad_q and grad_k must be exactly 0. A zero
        # reference has no rel-L2, so do not use _assert_varlen_close.
        for name, t, ref in zip(("grad_q", "grad_k"), (q_n, k_n), ref_grads[:2], strict=True):
            assert not ref.any(), name
            assert not t.grad.cpu().any(), name

    @pytest.mark.parametrize("case", ["dropout", "alibi_slopes", "block_table", "dense_layout"])
    def test_flash_attention_forward_unsupported_args_raise(self, case):
        """The forward op raises NotImplementedError for an unsupported argument."""
        doc_lens = [100, 156]
        total, max_len = sum(doc_lens), max(doc_lens)
        q, k, v, _ = (t.to("neuron") for t in _varlen_inputs(total, 4, 4, 64, _BF16))
        cu_seq = _varlen_cu_seq(doc_lens, q.device)
        kwargs = {
            "query": q,
            "key": k,
            "value": v,
            "cum_seq_q": cu_seq,
            "cum_seq_k": cu_seq,
            "max_q": max_len,
            "max_k": max_len,
            "dropout_p": 0.0,
            "is_causal": False,
            "return_debug_mask": False,
        }
        if case == "dropout":
            kwargs["dropout_p"] = 0.1
        elif case == "alibi_slopes":
            kwargs["alibi_slopes"] = torch.ones(4, dtype=torch.float32, device=q.device)
        elif case == "block_table":
            kwargs["block_table"] = torch.zeros(2, 1, dtype=torch.int32, device=q.device)
        else:
            kwargs.update(
                query=q[None],
                key=k[None],
                value=v[None],
                cum_seq_q=None,
                cum_seq_k=None,
                max_q=total,
                max_k=total,
            )

        with pytest.raises(NotImplementedError, match=_VARLEN_UNSUPPORTED_MATCH):
            torch.ops.aten._flash_attention_forward(**kwargs)
            torch.neuron.synchronize()

    @pytest.mark.parametrize(
        "arg,make_invalid,match",
        [
            pytest.param("query", lambda t: t[:, 0], "query has shape", id="query_2d"),
            pytest.param("key", lambda t: t[..., :32], "key and value have shapes", id="key_dim"),
            pytest.param("value", lambda t: t[:-1], "key and value have shapes", id="value_tokens"),
            pytest.param(
                "value", lambda t: t[:, :1], "key and value have shapes", id="value_heads"
            ),
            pytest.param(
                "value", lambda t: torch.empty_like(t, dtype=_FP32), "have dtypes", id="value_dtype"
            ),
            pytest.param("cum_seq_k", lambda t: t.cpu(), "cum_seq_k is on cpu", id="cu_seq_cpu"),
            pytest.param(
                "cum_seq_q",
                lambda t: t.cpu().long().to(t.device),
                "cum_seq_q has dtype torch.int64",
                id="cu_seq_int64",
            ),
            pytest.param("cum_seq_q", lambda t: t[None], "contiguous 1-D", id="cu_seq_2d"),
            pytest.param(
                "cum_seq_q",
                lambda t: t.cpu().repeat_interleave(2).to(t.device)[::2],
                "contiguous 1-D",
                id="cu_seq_strided",
            ),
            pytest.param("cum_seq_k", lambda t: t[:-1], "Use batch_size", id="cu_seq_lengths"),
        ],
    )
    def test_flash_attention_forward_invalid_inputs_raise(self, arg, make_invalid, match):
        """The forward op raises RuntimeError for the inputs that CUDA FlashAttention rejects."""
        kwargs = _varlen_op_kwargs()
        kwargs[arg] = make_invalid(kwargs[arg])

        with pytest.raises(RuntimeError, match=match):
            torch.ops.aten._flash_attention_forward(**kwargs)
            torch.neuron.synchronize()

    @pytest.mark.parametrize("problem", ["device", "dtype", "shape", "layout"])
    def test_varlen_attn_out_invalid_out_raises(self, problem):
        """varlen_attn_out raises RuntimeError for an out that copy_ would accept and convert."""
        doc_lens = [100, 156]
        q, k, v, _ = (t.to("neuron") for t in _varlen_inputs(sum(doc_lens), 4, 2, 64, _BF16))
        if problem == "layout":
            out, match = q.new_empty(q.shape[::-1]).permute(2, 1, 0), "out has stride"
        else:
            out = _varlen_invalid_like(q, problem)
            match = "out is on cpu" if problem == "device" else f"out has {problem}"

        with pytest.raises(RuntimeError, match=match):
            _run_varlen_attn(q, k, v, doc_lens, out=out)
            torch.neuron.synchronize()

    @pytest.mark.parametrize("problem", ["device", "dtype", "shape"])
    @pytest.mark.parametrize("arg", ["grad_out", "out", "logsumexp"])
    def test_flash_attention_backward_invalid_inputs_raise(self, arg, problem):
        """The backward op raises RuntimeError for a grad_out, out or LSE that does not match."""
        kwargs = _varlen_op_kwargs(backward=True)
        kwargs[arg] = _varlen_invalid_like(kwargs[arg], problem)
        match = f"{arg} is on cpu" if problem == "device" else f"{arg} has {problem}"

        with pytest.raises(RuntimeError, match=match):
            torch.ops.aten._flash_attention_backward(**kwargs)

    @pytest.mark.parametrize("use_out", [False, True], ids=["varlen_attn", "varlen_attn_out"])
    def test_num_splits_one_matches_none(self, use_out, monkeypatch):
        """num_splits=1 runs as None, bitwise in the output and the grads, and warns."""
        from torch_neuronx.neuron_dynamo_backend import decompositions

        decompositions._warn_varlen_num_splits_one.cache_clear()
        doc_lens = [100, 156]
        q, k, v, _ = _varlen_inputs(sum(doc_lens), 4, 4, 64, _BF16)

        def run(num_splits):
            qn, kn, vn = (t.to("neuron").requires_grad_(not use_out) for t in (q, k, v))
            out = torch.empty_like(qn) if use_out else None
            res = _run_varlen_attn(qn, kn, vn, doc_lens, out=out, num_splits=num_splits)
            if use_out:
                return [res.cpu()]
            res.sum().backward()
            return [t.cpu() for t in (res, qn.grad, kn.grad, vn.grad)]

        expected = run(None)
        with pytest.warns(UserWarning, match="num_splits=1 runs as num_splits=None"):
            actual = run(1)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)

    @pytest.mark.parametrize("num_splits", [0, 2])
    @pytest.mark.parametrize("use_out", [False, True], ids=["varlen_attn", "varlen_attn_out"])
    def test_num_splits_raises(self, num_splits, use_out):
        """num_splits other than None or 1 raises NotImplementedError."""
        doc_lens = [100, 156]
        q, k, v, _ = (t.to("neuron") for t in _varlen_inputs(sum(doc_lens), 4, 4, 64, _BF16))
        out = torch.empty_like(q) if use_out else None

        with pytest.raises(NotImplementedError, match=f"num_splits={num_splits} is not supported"):
            _run_varlen_attn(q, k, v, doc_lens, out=out, num_splits=num_splits)
            torch.neuron.synchronize()


def _gpt_oss_reference(q, k, v, sinks, doc_lens, left, scale, grad_out):
    """CPU fp32 upstream GPT-OSS varlen attention: output and the grads of q, k, v and sinks.

    Each query i of a document keeps the keys from i - left to i (left -1: all earlier keys).
    The sink rescale reads the LSE as a constant, as varlen_attn marks it non-differentiable.
    """
    q, k, v = (t.detach().float().requires_grad_() for t in (q, k, v))
    s = sinks.detach().float().requires_grad_()
    kk, vv = (t.repeat_interleave(q.shape[1] // k.shape[1], dim=1) for t in (k, v))
    keep = torch.zeros(q.shape[0], q.shape[0], dtype=torch.bool)
    start = 0
    for n in doc_lens:
        i, j = torch.arange(n).view(-1, 1), torch.arange(n).view(1, -1)
        keep[start : start + n, start : start + n] = (j <= i) & ((j >= i - left) | (left < 0))
        start += n
    scores = torch.einsum("qhd,khd->hqk", q, kk) * scale
    scores = scores.masked_fill(~keep, float("-inf"))
    lse = scores.logsumexp(-1)
    out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vv)
    out = out * torch.sigmoid(lse.detach().t() - s).unsqueeze(-1)
    out.backward(grad_out.float())
    return out.detach(), (q.grad, k.grad, v.grad, s.grad)


class TestVarlenGptOssWindow:
    """Upstream GPT-OSS varlen attention: sinks by out_transform, window_size (127, 0), doc mask.

    Shapes: one TP4 rank of GPT-OSS 20B (16 query and 2 key heads of dim 64), 2048 tokens.
    """

    _DOC_LENS = (700, 64, 1, 900, 383)
    _SCALE = 0.125

    def _run(self, left, compile_fn, monkeypatch):
        from torch_neuronx.neuron_dynamo_backend import decompositions

        # Count the calls that ran on the small-window kernels, and on nkilib with a window.
        calls = {"window": 0, "nki_window": 0}
        for name, key in (
            ("_varlen_window_attention", "window"),
            ("_varlen_window_attention_backward", "window"),
            ("_compute_varlen_attention_nki", "nki_window"),
            ("_compute_varlen_attention_backward_nki", "nki_window"),
        ):
            orig = getattr(decompositions, name)

            def spy(*args, _orig=orig, _key=key, **kwargs):
                if _key == "window" or kwargs.get("window"):
                    calls[_key] += 1
                return _orig(*args, **kwargs)

            monkeypatch.setattr(decompositions, name, spy)
        torch._dynamo.reset()
        doc_lens, total = list(self._DOC_LENS), sum(self._DOC_LENS)
        q, k, v, grad_out = _varlen_inputs(total, 16, 2, 64, _BF16)
        sinks = torch.randn(16, generator=torch.Generator().manual_seed(1))
        cu_seq = _varlen_cu_seq(doc_lens, "neuron")

        def layer(q, k, v, sinks):
            out, lse = varlen_attn(
                q,
                k,
                v,
                cu_seq,
                cu_seq,
                max(doc_lens),
                max(doc_lens),
                scale=self._SCALE,
                window_size=(left, 0),
                enable_gqa=True,
                num_splits=1,
                return_aux=AuxRequest(lse=True),
            )
            return out * torch.sigmoid(lse.t() - sinks).unsqueeze(-1).to(out.dtype)

        fn = torch.compile(layer, backend="neuron", dynamic=False) if compile_fn else layer
        inputs = [t.to("neuron").requires_grad_() for t in (q, k, v, sinks)]
        out = fn(*inputs)
        out.backward(grad_out.to("neuron"))
        ref_out, ref_grads = _gpt_oss_reference(
            q, k, v, sinks, doc_lens, left, self._SCALE, grad_out
        )
        _assert_varlen_close(out, ref_out, _BF16, "out")
        for name, x, ref in zip(("dq", "dk", "dv", "dsinks"), inputs, ref_grads, strict=True):
            _assert_varlen_close(x.grad, ref, _BF16, name)
        return calls

    @pytest.mark.parametrize("compile_fn", [False, True], ids=["eager", "compile"])
    def test_two_layers_match_cpu_reference(self, compile_fn, monkeypatch):
        """A sliding-window layer runs on the small-window kernels, then a full causal layer."""
        assert self._run(127, compile_fn, monkeypatch) == {"window": 2, "nki_window": 0}
        assert self._run(-1, compile_fn, monkeypatch) == {"window": 0, "nki_window": 0}

    def test_window_fallback_matches_cpu_reference(self, monkeypatch):
        """A window above the small-window limit runs on the nkilib kernels with bounds."""
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        calls = self._run(_window_attn.MAX_WINDOW, False, monkeypatch)
        assert calls == {"window": 0, "nki_window": 2}


@pytest.mark.skipif(not varlen_attn_plan.fast_paths(), reason="checks the flex/varlen fast paths")
class TestVarlenEagerPacking:
    """Eager varlen calls pad cu_seq to a sequence bucket inside the op.

    A new packing with a sequence count in a bucket that already ran compiles nothing, and the
    pad sequences hold no tokens, so the results match the unpadded cu_seq bitwise. Shapes: one
    TP4 rank of GPT-OSS 20B (16 query and 2 key heads of dim 64), 2048 tokens.
    """

    _SCALE = 0.125
    # 5 and 7 sequences fill the bucket of 8 entries, 8 sequences need the bucket of 16.
    _PACK_5 = (700, 64, 1, 900, 383)
    _PACK_7 = (300, 300, 300, 300, 300, 300, 248)
    _PACK_8 = (256,) * 8
    _PACK_11 = (200,) * 10 + (48,)

    @staticmethod
    def _left(path):
        from torch_neuronx.python_ops.nki_kernels import _window_attn

        return {"window_kernels": 127, "nki_window": _window_attn.MAX_WINDOW, "nki": -1}[path]

    def _run(self, doc_lens, left):
        total = sum(doc_lens)
        q, k, v, grad_out = _varlen_inputs(total, 16, 2, 64, _BF16)
        cu_seq = _varlen_cu_seq(list(doc_lens), "neuron")
        qn, kn, vn = (t.to("neuron").requires_grad_() for t in (q, k, v))
        out, lse = varlen_attn(
            qn,
            kn,
            vn,
            cu_seq,
            cu_seq,
            max(doc_lens),
            max(doc_lens),
            scale=self._SCALE,
            window_size=(left, 0),
            enable_gqa=True,
            return_aux=AuxRequest(lse=True),
        )
        out.backward(grad_out.to("neuron"))
        return [t.cpu() for t in (out, lse, qn.grad, kn.grad, vn.grad)]

    @staticmethod
    def _entries():
        return torch_neuronx._C._get_compilation_cache_stats()["total_entries"]

    @pytest.mark.parametrize("path", ["window_kernels", "nki_window", "nki"])
    def test_new_packing_in_a_bucket_compiles_nothing(self, path):
        left = self._left(path)
        self._run(self._PACK_5, left)
        torch.neuron.synchronize()
        before = self._entries()
        self._run(self._PACK_7, left)
        torch.neuron.synchronize()
        assert self._entries() == before

    @pytest.mark.parametrize("path", ["window_kernels", "nki_window", "nki"])
    def test_next_bucket_then_reuse(self, path, monkeypatch):
        """8 sequences pass the bucket of 8: cu_seq pads to 16, and then 11 sequences reuse it."""
        from torch_neuronx.neuron_dynamo_backend import decompositions

        lengths = []
        orig = decompositions._varlen_eager_cu

        def spy(cu, fill):
            padded = orig(cu, fill)
            lengths.append((cu.shape[0], padded.shape[0]))
            return padded

        monkeypatch.setattr(decompositions, "_varlen_eager_cu", spy)
        left = self._left(path)
        self._run(self._PACK_7, left)
        self._run(self._PACK_8, left)
        torch.neuron.synchronize()
        before = self._entries()
        self._run(self._PACK_11, left)
        torch.neuron.synchronize()
        assert self._entries() == before
        assert {(8, 9), (9, 17), (12, 17)} == set(lengths)

    @pytest.mark.parametrize("doc_lens", ["_PACK_5", "_PACK_7", "_PACK_8"])
    @pytest.mark.parametrize("path", ["window_kernels", "nki_window", "nki"])
    def test_padded_cu_seq_matches_unpadded_bitwise(self, path, doc_lens, monkeypatch):
        from torch_neuronx.neuron_dynamo_backend import decompositions

        left, doc_lens = self._left(path), getattr(self, doc_lens)
        padded = self._run(doc_lens, left)
        monkeypatch.setattr(decompositions, "_varlen_eager_cu", lambda cu, fill: cu)
        unpadded = self._run(doc_lens, left)
        for name, a, e in zip(("out", "lse", "dq", "dk", "dv"), padded, unpadded, strict=True):
            assert torch.equal(a, e), name

"""Check that a captured document mask goes to the decomposition and matches the reference.

The inputs are float32, and the first case has fewer queries than keys, so the document
route does not take these calls.
"""

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from tests.neuron_dynamo_backend.component.flex.test_nki_lowering_regressions import (
    assert_decomposed,
    decomposition_and_nki,
)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_long_captured_mask_decomposes_and_matches_reference(
    disable_flex_attention_device_check, backward
):
    torch.manual_seed(42)
    query = torch.randn(1, 2, 512, 128, requires_grad=backward)
    key = torch.randn(1, 2, 8192, 128, requires_grad=backward)
    value = torch.randn_like(key, requires_grad=backward)
    inputs = (query, key, value)
    neuron_inputs = [t.detach().to("neuron").requires_grad_(backward) for t in inputs]
    document_ids = (torch.arange(8192, dtype=torch.int32) % 3).reshape(1, -1)
    neuron_ids = document_ids.to("neuron")

    def mask_mod(batch, head, query_idx, key_idx):
        query_idx = query_idx + 4096
        return (key_idx <= query_idx) & (neuron_ids[batch, query_idx] == neuron_ids[batch, key_idx])

    block_mask = create_block_mask(
        mask_mod, 1, 2, 512, 8192, device="neuron", BLOCK_SIZE=(128, 128)
    )
    query_idx = torch.arange(512).reshape(-1, 1) + 4096
    key_idx = torch.arange(8192).reshape(1, -1)
    mask = (key_idx <= query_idx) & (document_ids[0, query_idx] == document_ids[0, key_idx])
    scores = query @ key.transpose(-1, -2) / (128**0.5)
    expected = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ value
    if backward:
        grad_out = torch.randn_like(expected)
        expected.backward(grad_out)

    @torch.compile(backend="neuron")
    def attention(q, k, v, block):
        return flex_attention(q, k, v, block_mask=block)

    with (
        decomposition_and_nki() as lowered_fwd,
        decomposition_and_nki(backward=True) as lowered_bwd,
        torch.set_grad_enabled(backward),
    ):
        actual = attention(*neuron_inputs, block_mask)
        if backward:
            actual.backward(grad_out.to("neuron"))

    assert_decomposed(*lowered_fwd)
    torch.testing.assert_close(actual.detach().cpu(), expected.detach(), rtol=2e-2, atol=1e-2)
    if backward:
        assert_decomposed(*lowered_bwd, "backward")
        for neuron_t, cpu_t, name in zip(neuron_inputs, inputs, "qkv", strict=True):
            torch.testing.assert_close(
                neuron_t.grad.cpu(),
                cpu_t.grad,
                rtol=2e-2,
                atol=2e-2,
                msg=lambda message, name=name: f"Gradient {name} differs.\n{message}",
            )


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_batched_captured_mask_reads_each_batch_row(disable_flex_attention_device_check, backward):
    """A (B, S) document-id capture with B > 1 and several heads goes to the decomposition.

    Each batch has different document boundaries, so a read of the wrong batch row is visible.
    """
    torch.manual_seed(0)
    batch, heads, seqlen, head_dim = 4, 2, 4096, 64
    query = torch.randn(batch, heads, seqlen, head_dim, requires_grad=backward)
    key = torch.randn_like(query, requires_grad=backward)
    value = torch.randn_like(query, requires_grad=backward)
    inputs = (query, key, value)
    neuron_inputs = [t.detach().to("neuron").requires_grad_(backward) for t in inputs]
    # Different document boundaries per batch row, so reading another row's ids is visible.
    document_ids = torch.stack(
        [(torch.arange(seqlen) * (b + 2) // seqlen).to(torch.int32) for b in range(batch)]
    )
    neuron_ids = document_ids.to("neuron")

    def mask_mod(b, h, query_idx, key_idx):
        return (key_idx <= query_idx) & (neuron_ids[b, query_idx] == neuron_ids[b, key_idx])

    block_mask = create_block_mask(
        mask_mod, batch, None, seqlen, seqlen, device="neuron", BLOCK_SIZE=(128, 128)
    )
    idx = torch.arange(seqlen)
    mask = (idx.view(1, -1, 1) >= idx.view(1, 1, -1)) & (
        document_ids[:, :, None] == document_ids[:, None, :]
    )
    scores = query @ key.transpose(-1, -2) / (head_dim**0.5)
    expected = scores.masked_fill(~mask[:, None], float("-inf")).softmax(-1) @ value
    if backward:
        grad_out = torch.randn_like(expected)
        expected.backward(grad_out)

    @torch.compile(backend="neuron")
    def attention(q, k, v, block):
        return flex_attention(q, k, v, block_mask=block)

    with (
        decomposition_and_nki() as lowered_fwd,
        decomposition_and_nki(backward=True) as lowered_bwd,
        torch.set_grad_enabled(backward),
    ):
        actual = attention(*neuron_inputs, block_mask)
        if backward:
            actual.backward(grad_out.to("neuron"))

    assert_decomposed(*lowered_fwd)
    torch.testing.assert_close(actual.detach().cpu(), expected.detach(), rtol=2e-2, atol=1e-2)
    if backward:
        assert_decomposed(*lowered_bwd, "backward")
        for neuron_t, cpu_t, name in zip(neuron_inputs, inputs, "qkv", strict=True):
            torch.testing.assert_close(
                neuron_t.grad.cpu(),
                cpu_t.grad,
                rtol=2e-2,
                atol=2e-2,
                msg=lambda message, name=name: f"Gradient {name} differs.\n{message}",
            )

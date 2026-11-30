"""Varlen flash attention for Neuron devices.

Implements aten::_flash_attention_forward, aten::_flash_attention_forward_no_dropout_inplace and
aten::_flash_attention_backward for the packed (varlen) layout of torch.nn.attention.varlen_attn.
The nkilib attention kernels take a [bound_min, bound_max) key range for each query token, so a
token attends only to the keys of its own sequence. A call runs on the varlen kernels of
``varlen_attn_plan`` instead when its measured rules pick them for the shape and ``max_q``.
"""

import torch

from torch_neuronx.neuron_dynamo_backend.decompositions import (
    _varlen_check_backward_inputs,
    _varlen_check_out,
    _varlen_check_supported,
    _varlen_resolve_mask,
    varlen_attention,
    varlen_attention_backward,
)
from torch_neuronx.utils import log_executed_op

from .cast_policy import ensure_contiguous_on_device
from .tensor_layout_utils import match_layout


def _varlen_forward(
    op_name,
    query,
    key,
    value,
    cum_seq_q,
    cum_seq_k,
    max_q,
    dropout_p,
    is_causal,
    return_debug_mask,
    scale,
    window_size_left,
    window_size_right,
    seqused_k,
    alibi_slopes,
    block_table,
    num_splits,
    out=None,
):
    _varlen_check_supported(
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        dropout_p,
        return_debug_mask,
        seqused_k,
        alibi_slopes,
        block_table,
        num_splits,
    )
    if out is not None:
        # Check out before copy_, which would cast or broadcast into it.
        _varlen_check_out(out, query)
    causal, window = _varlen_resolve_mask(is_causal, window_size_left, window_size_right)
    log_executed_op(op_name)
    result, lse = varlen_attention(
        query, key, value, cum_seq_q, cum_seq_k, max_q, causal, scale, traced=False, window=window
    )
    return result, ensure_contiguous_on_device(lse)


def flash_attention_forward_neuron(
    query,
    key,
    value,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    block_table=None,
    num_splits=None,
):
    """aten::_flash_attention_forward for the packed (varlen) layout.

    max_q picks the kernels and max_k does not change the result. num_splits must be None or
    1. The kernels never split the keys, so 1 runs as None, with a warning that the output is not
    guaranteed batch invariant.
    """
    out, lse = _varlen_forward(
        "aten::_flash_attention_forward",
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        max_q,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale,
        window_size_left,
        window_size_right,
        seqused_k,
        alibi_slopes,
        block_table,
        num_splits,
    )
    # rng_state and unused carry no data without dropout. uint64 has no MLIR fill, so use empty.
    rng_state = torch.empty((2,), dtype=torch.uint64, device=query.device)
    unused = torch.empty((), dtype=torch.uint64, device=query.device)
    debug_attn_mask = torch.empty(0, dtype=query.dtype, device=query.device)
    return match_layout(out, query), lse, rng_state, unused, debug_attn_mask


def flash_attention_forward_no_dropout_inplace_neuron(
    out,
    query,
    key,
    value,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    block_table=None,
    num_splits=None,
):
    """aten::_flash_attention_forward_no_dropout_inplace: write the output into out."""
    result, lse = _varlen_forward(
        "aten::_flash_attention_forward_no_dropout_inplace",
        query,
        key,
        value,
        cum_seq_q,
        cum_seq_k,
        max_q,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale,
        window_size_left,
        window_size_right,
        seqused_k,
        alibi_slopes,
        block_table,
        num_splits,
        out=out,
    )
    out.copy_(result)
    return lse


def flash_attention_backward_neuron(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    rng_state,
    unused,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
):
    """aten::_flash_attention_backward for the packed (varlen) layout."""
    _varlen_check_supported(query, key, value, cum_seq_q, cum_seq_k, dropout_p)
    _varlen_check_backward_inputs(grad_out, query, out, logsumexp)
    causal, window = _varlen_resolve_mask(is_causal, window_size_left, window_size_right)
    log_executed_op("aten::_flash_attention_backward")
    args = (grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q)
    grads = varlen_attention_backward(*args, causal, scale, traced=False, window=window)
    return tuple(match_layout(g, ref) for g, ref in zip(grads, (query, key, value), strict=True))

"""Causal sliding-window attention through the nkilib attention kernels.

A model gives scaled_dot_product_attention a causal sliding window as a mask:
query i keeps key j if j <= i and i - j <= window. With a mask, SDPA cannot use
the NKI flash kernels and materializes the L x S scores. The pre-AOT pass
``SdpaCausalMaskRewrite`` finds such a mask and calls the custom op
``torch.ops.neuron.sliding_window_attention``, which runs nkilib attention_cte
and attention_bwd with the window. The pass keeps the mask if the mask is not a
trace constant, if it differs between batch rows or heads, if the query and key
lengths differ, or if a gate in ``sliding_window_rejection`` fails.
"""

import functools
import math
import os
import re

import torch
import torch.nn.functional as F  # noqa: N812

from torch_neuronx.neuron_dynamo_backend.decompositions import (
    _can_use_nki_flash_attention,
    _can_use_nki_flash_attention_backward,
    wrapped_flash_bwd,
    wrapped_flash_fwd,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.sdpa_causal_mask import is_band
from torch_neuronx.utils import get_logical_neuron_cores


def window_of(keep: torch.Tensor) -> int | None:
    """Return the window of a causal sliding-window keep-mask, or None.

    Args:
        keep (torch.Tensor): A square bool plane of shape ``(L, L)``.

    Returns:
        int | None: The window ``w`` if ``keep[i, j]`` is ``j <= i and i - j <= w``
            for every cell, and ``0 < w < L - 1``. None for every other plane. A
            window of ``L - 1`` or more is a plain causal mask, which the causal
            rewrite handles.

    Note:
        The comparison is exact over every cell, for the reason that the
        ``SdpaCausalMaskRewrite`` module docstring gives. Both window conventions
        give the same plane: flash-attn ``window_size=(w, 0)`` keeps ``w + 1``
        keys, and Hugging Face ``sliding_window=W`` keeps ``W`` keys (``w = W - 1``).
    """
    if keep.dtype != torch.bool or keep.ndim != 2:
        return None
    length, width = keep.shape
    if length != width or length < 3:
        return None
    window = int(keep[-1].sum().item()) - 1
    if not 0 < window < length - 1:
        return None
    return window if is_band(keep, window) else None


# attention_cte (with the softmax cache) and attention_bwd tile the query by 128 tokens.
# attention_bwd tiles the keys by min(512, L) tokens, in sections of 8192 tokens.
_Q_TILE, _K_TILE, _K_SECTION = 128, 512, 8192
# In neuronx-cc releases before 2.29 (Neuron SDK 2.33 and earlier), attention_bwd gives wrong
# gradients if the number of keys is not a multiple of 128. neuronx-cc 2.29 is in Neuron SDK 2.34.
_MIN_RELEASE_FOR_ANY_WINDOW = (2, 29)
_BWD_WINDOW_MULTIPLE = 128


@functools.cache
def _neuronxcc_release() -> tuple[int, int] | None:
    """Return the (major, minor) version of a neuronx-cc release, or None.

    torch_neuronx sets ``NEURONXCC_VERSION`` from ``neuronxcc.__version__``. A
    release has a version such as ``2.28.7631.0``. A development build has the
    major and minor version 2.0 and gives None, because main CI and the
    development images use the newest neuronx-cc. A version that cannot be read
    also gives None.
    """
    match = re.match(r"(\d+)\.(\d+)", os.environ.get("NEURONXCC_VERSION", ""))
    if match is None:
        return None
    release = (int(match[1]), int(match[2]))
    return None if release == (2, 0) else release


def sliding_window_rejection(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    enable_gqa: bool,
    window: int,
    training: bool = True,
) -> str | None:
    """Return the reason that the nkilib kernels cannot run this call, or None.

    Args:
        query (torch.Tensor): Query tensor of shape ``(B, H, L, E)``. A fake tensor is valid.
        key (torch.Tensor): Key tensor of shape ``(B, H_kv, S, E)``.
        value (torch.Tensor): Value tensor of shape ``(B, H_kv, S, D_v)``.
        scale (float | None): The SDPA scale.
        enable_gqa (bool): The SDPA ``enable_gqa`` flag.
        window (int): The keep-mask window.
        training (bool, optional): Also check the gates of attention_bwd. Defaults to ``True``.

    Returns:
        str | None: None if the forward gates pass: the lengths match, the head
            counts are valid for SDPA, the length is 128, 256 or a multiple of 512
            and the NKI flash forward gate passes. If ``training`` is True, also
            the NKI flash backward gate must pass, and with a neuronx-cc release
            before 2.29, ``window + 1`` must be a multiple of 128. Otherwise, the
            first gate that failed.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return "an operand is not 4-D"
    if query.shape[1] != key.shape[1] and not enable_gqa:
        return "the head counts differ and enable_gqa is False"
    if query.shape[-2] != key.shape[-2]:
        return "the query length and the key length differ"
    # Check the real length here. An SDPA gate can accept a length that only its padding fits.
    length = query.shape[-2]
    key_tile = min(_K_TILE, length)
    if length % _Q_TILE or length % key_tile or _K_SECTION % key_tile:
        return f"the sequence length {length} is not 128, 256 or a multiple of 512"
    if not _can_use_nki_flash_attention(query, key, value, None, 0.0, scale=scale):
        return "the NKI flash forward gate rejects the operands"
    if not training:
        return None
    release = _neuronxcc_release()
    if release and release < _MIN_RELEASE_FOR_ANY_WINDOW and (window + 1) % _BWD_WINDOW_MULTIPLE:
        return f"training with {window + 1} keys needs Neuron SDK 2.34 or later (neuronx-cc 2.29)"
    if not _can_use_nki_flash_attention_backward(
        query, key, value, None, 0.0, scale=scale, is_causal=True
    ):
        return "the NKI flash backward gate rejects the operands"
    return None


def _attention_cte(query, key, value, window, scale, cache_softmax):
    """Run attention_cte with ``sliding_window=window + 1``.

    Returns the output of shape ``(B, H, L, D_v)``. If ``cache_softmax`` is True,
    also return the log-sum-exp in the tiled layout of the kernel.
    """
    batch, heads, length, qk_dim = query.shape
    kv_heads = key.shape[1]
    v_dim = value.shape[-1]
    grid = (int(get_logical_neuron_cores()),)
    # In sliding-window mode attention_cte needs scale=1.0, so scale a copy of the
    # query. attention_bwd takes the scale, so autograd saves the unscaled query.
    result = wrapped_flash_fwd[grid](
        (query * scale if scale != 1.0 else query).reshape(batch * heads, length, qk_dim),
        key.reshape(batch * kv_heads, length, qk_dim),
        value.reshape(batch * kv_heads, length, v_dim),
        tp_q=True,
        tp_k=True,
        scale=1.0,
        causal_mask=True,
        sliding_window=window + 1,
        cache_softmax=cache_softmax,
    )
    if not cache_softmax:
        return result.reshape(batch, heads, length, v_dim)
    output, neg_max, sum_recip = result
    # The kernel keeps the log-sum-exp tiled as (B * H, 128, L // 128). The
    # backward kernel reads that layout as (B, H, 128, L // 128).
    lse = -(neg_max + torch.log(sum_recip))
    lse = lse.to(torch.float32).reshape(batch, heads, *lse.shape[-2:])
    return output.reshape(batch, heads, length, v_dim), lse


class _SlidingWindowAttention(torch.autograd.Function):
    """nkilib causal sliding-window attention for training."""

    @staticmethod
    def forward(ctx, query, key, value, window, scale):
        """Run attention_cte with the softmax cache.

        Args:
            ctx: Autograd context.
            query (torch.Tensor): Query tensor of shape ``(B, H, L, E)``.
            key (torch.Tensor): Key tensor of shape ``(B, H_kv, L, E)``.
            value (torch.Tensor): Value tensor of shape ``(B, H_kv, L, D_v)``.
            window (int): The keep-mask window.
            scale (float): The SDPA scale.

        Returns:
            torch.Tensor: Output of shape ``(B, H, L, D_v)``.
        """
        output, lse = _attention_cte(query, key, value, window, scale, cache_softmax=True)
        ctx.save_for_backward(query, key, value, output, lse)
        ctx.window, ctx.scale = window, scale
        return output

    @staticmethod
    def backward(ctx, grad_out):
        """Run attention_bwd with the same window and scale.

        Args:
            ctx: Autograd context.
            grad_out (torch.Tensor): Output gradient of shape ``(B, H, L, D_v)``.

        Returns:
            tuple: Gradients of the query, the key and the value, and None for the
                window and the scale.
        """
        query, key, value, output, lse = ctx.saved_tensors
        logical_neuron_cores = int(get_logical_neuron_cores())
        # Launch gridless when the work does not divide evenly. See
        # _compute_attention_backward_nki.
        divides = query.shape[0] * key.shape[1] % logical_neuron_cores == 0
        grid = (logical_neuron_cores,) if divides else ()
        grad_q, grad_k, grad_v = wrapped_flash_bwd[grid](
            query.transpose(-2, -1),
            key.transpose(-2, -1),
            value.transpose(-2, -1),
            output.transpose(-2, -1),
            grad_out.transpose(-2, -1),
            lse,
            use_causal_mask=True,
            mixed_precision=True,
            softmax_scale=ctx.scale,
            sliding_window=ctx.window + 1,
        )
        grads = (grad_q.transpose(-2, -1), grad_k.transpose(-2, -1), grad_v.transpose(-2, -1))
        return *grads, None, None


# A custom op (an OpOverload in the pre-AOT graph) instead of a Python function, so that
# AOTAutogradCache accepts the graph. CompositeImplicitAutograd lets AOTAutograd trace
# through it to the kernels.
_LIB = torch.library.Library("neuron", "FRAGMENT")
_LIB.define(
    "sliding_window_attention(Tensor query, Tensor key, Tensor value, int window, "
    "float? scale=None) -> Tensor"
)


def _sliding_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute SDPA under the keep-mask ``j <= i and i - j <= window``.

    Args:
        query (torch.Tensor): Query tensor of shape ``(B, H, L, E)``.
        key (torch.Tensor): Key tensor of shape ``(B, H_kv, L, E)``.
        value (torch.Tensor): Value tensor of shape ``(B, H_kv, L, D_v)``.
        window (int): The number of keys before the query position that the query keeps.
        scale (float | None, optional): Scale; ``None`` means ``1 / sqrt(E)``. Defaults to ``None``.

    Returns:
        torch.Tensor: Output of shape ``(B, H, L, D_v)``.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (query, key, value)):
        return _attention_cte(query, key, value, window, scale, cache_softmax=False)
    gqa = query.shape[1] != key.shape[1]
    if sliding_window_rejection(query, key, value, scale, gqa, window) is None:
        return _SlidingWindowAttention.apply(query, key, value, window, scale)
    # The pass rewrote the call as inference, but autograd needs a backward that
    # attention_bwd cannot give. Compute SDPA with the window mask instead.
    rows = torch.arange(query.shape[-2], device=query.device).unsqueeze(-1)
    cols = torch.arange(key.shape[-2], device=query.device)
    mask = (cols <= rows) & (cols >= rows - window)
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, scale=scale, enable_gqa=gqa
    )


_LIB.impl("sliding_window_attention", _sliding_window_attention, "CompositeImplicitAutograd")
sliding_window_attention = torch.ops.neuron.sliding_window_attention.default

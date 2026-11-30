"""Fused MoE combine: ``out[t] = sum over rows r of token t of bf16(fp32(routed[r]) * scores[r])``.

This is the combine of the local token dispatcher in one NKI pass. The unfused form is an fp32
cast, a row-scale multiply, a cast back and an ``index_put(accumulate)``. Each of those ops
reads or writes the full ``[N, D]`` routed rows. The result is bitwise equal to the unfused form
when that form runs the dynamic gather-reduce kernel: the same per-row rounding to the routed
dtype, then an fp32 sum in row order.

The backward computes the routed-row gradient and the score gradient in one pass. Both are bitwise
equal to the unfused backward. The score gradient uses the summation order of the unfused sum.

``scaled_combine`` returns ``None`` when the call is not eligible, and the caller then runs its
own unfused combine.
"""

import threading

import numpy as np
import torch

from torch_neuronx.nki_hop import nki_op, wrap_nki
from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.moe_scaled_combine_kernel import (
    scaled_gather_reduce_kernel,
    scaled_gather_rowdot_kernel,
    scaled_gather_rowdot_w1024_kernel,
)
from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import get_dynamic_nki_entry
from torch_neuronx.utils import get_logical_neuron_cores, use_dynamic_nki_kernels

try:
    from torch.distributed._functional_collectives import AsyncCollectiveTensor
except ImportError:
    AsyncCollectiveTensor = ()

_TILE_M = 128
_GRID = (int(get_logical_neuron_cores()),)
_MAX_TOP_K = 16
_MAX_D = 8192

_fwd_kernel = wrap_nki(scaled_gather_reduce_kernel)
_bwd_kernel = wrap_nki(scaled_gather_rowdot_kernel)
_bwd_w1024_kernel = wrap_nki(scaled_gather_rowdot_w1024_kernel)

stats = {"fwd": 0, "bwd": 0, "bwd_w1024": 0, "declined": 0}
_neffs = {}
_plan_cache = threading.local()


@nki_op("neuron_moe::scaled_gather_reduce", mutates_args={})
def _fwd_op(routed: torch.Tensor, scale: torch.Tensor, inv_idx: torch.Tensor) -> torch.Tensor:
    return _fwd_kernel[_GRID](routed, scale, inv_idx)


@nki_op("neuron_moe::scaled_gather_rowdot", mutates_args={"d_scale"})
def _bwd_op(
    grad: torch.Tensor,
    routed: torch.Tensor,
    scale: torch.Tensor,
    token_idx: torch.Tensor,
    d_scale: torch.Tensor,
) -> torch.Tensor:
    return _bwd_kernel[_GRID](grad, routed, scale, token_idx, d_scale)


@nki_op("neuron_moe::scaled_gather_rowdot_w1024", mutates_args={"d_scale"})
def _bwd_w1024_op(
    grad: torch.Tensor,
    routed: torch.Tensor,
    scale: torch.Tensor,
    token_idx: torch.Tensor,
    d_scale: torch.Tensor,
) -> torch.Tensor:
    return _bwd_w1024_kernel[_GRID](grad, routed, scale, token_idx, d_scale)


_BWD_OPS = {
    False: ("neuron_moe_scaled_gather_rowdot", _bwd_op),
    True: ("neuron_moe_scaled_gather_rowdot_w1024", _bwd_w1024_op),
}


def _run(name, fn, inputs, outputs):
    from torch_neuronx import _C
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
        _compile_or_load_neff,
    )

    # A functional-collective result has no device storage until it is waited on.
    inputs = [t.wait() if isinstance(t, AsyncCollectiveTensor) else t for t in inputs]
    key = (name, *((tuple(t.shape), t.dtype) for t in inputs))
    if key not in _neffs:
        meta_in = tuple(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in inputs)
        meta_out = tuple(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in outputs)
        kernel = TorchMlirKernel(torch_fn=fn, op_name=name)
        _neffs[key] = _compile_or_load_neff(kernel, name, meta_in, meta_out)[1]
    _C.execute_compiled_graph(name, _neffs[key], list(inputs), list(outputs), False)


def _plan(token_idx, num_tokens):
    """[T_pad, top_k] int32 table of the routed rows of each token, in ascending row order, or None.

    The call is eligible only when every token has the same row count N / T.
    """
    n = token_idx.numel()
    if n % num_tokens:
        return None
    top_k = n // num_tokens
    key = (
        token_idx.data_ptr(),
        token_idx.shape,
        token_idx.stride(),
        token_idx._version,
        num_tokens,
    )
    # A write that keeps the version counter (for example through .data) is not seen here.
    cached = getattr(_plan_cache, "entry", None)
    if cached is not None and cached[0] == key:
        return cached[2]
    ids = token_idx.cpu().numpy().astype(np.int64, copy=False)
    table = None
    in_range = top_k <= _MAX_TOP_K and ids.min() >= 0 and ids.max() < num_tokens
    if in_range and np.all(np.bincount(ids, minlength=num_tokens) == top_k):
        # A 16-bit key takes numpy's radix sort; the stable order is the same.
        keys = ids.astype(np.uint16) if num_tokens <= 1 << 16 else ids
        order = np.argsort(keys, kind="stable").astype(np.int32).reshape(num_tokens, top_k)
        rows = _TILE_M * _GRID[0]
        padded = np.zeros((-(-num_tokens // rows) * rows, top_k), dtype=np.int32)
        padded[:num_tokens] = order
        table = torch.from_numpy(padded).to(token_idx.device)
    _plan_cache.entry = (key, token_idx, table)
    return table


def _index_words(token_idx):
    """``[N, 2]`` int32 view of the token index. Column 0 holds the index (the int64 low word)."""
    if token_idx.dtype == torch.int64:
        return token_idx.contiguous().view(torch.int32).reshape(-1, 2)
    return torch.stack([token_idx, token_idx], dim=1)


class _ScaledCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, routed, scores, num_tokens, table, token_idx):
        n, d = routed.shape
        t_pad = table.shape[0]
        scale = scores.reshape(n, 1)
        out = torch.empty(t_pad, d, dtype=routed.dtype, device=routed.device)
        _run(
            "neuron_moe_scaled_gather_reduce",
            _fwd_op,
            (routed, scale, table),
            (out,),
        )
        stats["fwd"] += 1
        ctx.save_for_backward(routed, scores, token_idx)
        return out

    @staticmethod
    def backward(ctx, grad):
        routed, scores, token_idx = ctx.saved_tensors
        n, d = routed.shape
        grad = grad.contiguous()
        d_routed = torch.empty(n, d, dtype=grad.dtype, device=grad.device)
        # A mutated operand must hold device memory before the launch, so it cannot be a lazy empty.
        d_scale = torch.zeros(n, 1, dtype=torch.float32, device=grad.device)
        # The unfused score-gradient sum runs sum_kernel when the dynamic "sum" entry is enabled,
        # else the default sum lowering. Each has its own summation order.
        w1024 = get_dynamic_nki_entry("sum") is not None
        name, op = _BWD_OPS[w1024]
        _run(
            name,
            op,
            (
                grad,
                routed,
                scores.reshape(n, 1),
                _index_words(token_idx),
                d_scale,
            ),
            (d_routed, d_scale),
        )
        stats["bwd"] += 1
        stats["bwd_w1024"] += w1024
        return d_routed, d_scale.reshape(n).to(scores.dtype), None, None, None


def _eligible(routed, scores, token_idx, num_tokens):
    if not use_dynamic_nki_kernels():
        return False
    if not all(isinstance(t, torch.Tensor) for t in (routed, scores, token_idx)):
        return False
    if routed.device.type != "neuron" or scores.device != routed.device:
        return False
    if token_idx.device != routed.device or token_idx.dtype not in (torch.int32, torch.int64):
        return False
    if routed.dim() != 2 or routed.dtype != torch.bfloat16 or not routed.is_contiguous():
        return False
    if (
        scores.dtype != torch.float32
        or scores.numel() != routed.shape[0]
        or not scores.is_contiguous()
    ):
        return False
    n, d = routed.shape
    if token_idx.dim() != 1 or token_idx.shape[0] != n or not 0 < d <= _MAX_D:
        return False
    return num_tokens > 0 and n > 0 and n % (_TILE_M * _GRID[0]) == 0


def scaled_combine(routed, scores, token_idx, num_tokens):
    """Fused combine of routed expert rows into ``num_tokens`` token rows, or None.

    Args:
        routed (torch.Tensor): ``[N, D]`` bfloat16 expert-output rows.
        scores (torch.Tensor): ``[N]`` float32 router score of each row.
        token_idx (torch.Tensor): ``[N]`` token of each row.
        num_tokens (int): Output row count ``T``.

    Returns:
        torch.Tensor or None: ``[T, D]`` combined rows, or None when the call is not eligible.
    """
    if not _eligible(routed, scores, token_idx, num_tokens):
        stats["declined"] += 1
        return None
    table = _plan(token_idx, int(num_tokens))
    if table is None:
        stats["declined"] += 1
        return None
    out = _ScaledCombine.apply(routed, scores, int(num_tokens), table, token_idx)
    # Slice the pad rows outside the Function, so that the caller can modify the result in place.
    return out if out.shape[0] == num_tokens else out[:num_tokens]

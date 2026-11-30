"""Packed-weight quantized matmuls written as plain tensor math.

PyTorch ships these kernels for CPU or CUDA only. The Neuron eager lowering
and the torch.compile decomposition both import this module, so the two paths
cannot drift.

The int4 pack layout is private to this module. ``_convert_weight_to_int4pack``
only feeds ``_weight_int4pack_mm``, so the pack must agree with the unpack and
with the meta kernel's output shape and dtype, nothing else.

The dyn_quant pack is the weight bytes, then the scales, then the bias, all as
float32. That is the CPU reference kernel's layout on a build without KleidiAI.
With KleidiAI (aarch64), the CPU kernel and the meta kernel instead produce a
KleidiAI-specific uint8 blob. Neuron does not implement that layout, so
``check_dyn_quant_pack_4bit_weight`` and ``check_dyn_quant_matmul_4bit`` reject
it instead of returning a result whose shape and dtype disagree with the meta
kernel.

Input validation lives in the ``check_*`` functions, not in the math. They must
see the caller's original dtypes. The eager lowering runs them through
``validate_static_inputs``, which gets the arguments before the dispatcher
widens int8/uint8 tensors to int32. The decompositions call them directly.
The math functions below therefore must not check dtypes: in eager they see the
widened int32 weights.
"""

import torch

_FLOAT_INPUT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


# ── Input validation (mirrors the CPU kernels and torch/_meta_registrations.py) ──


def check_weight_int8pack_mm(x, w, scales, *args, **kwargs):
    """Reject the inputs the CPU kernel rejects, with the CPU messages."""
    op = "_weight_int8pack_mm"
    torch._check(x.dim() == 2, lambda: f"{op} : expect A to be 2D tensor.")
    torch._check(
        x.dtype in _FLOAT_INPUT_DTYPES,
        lambda: f"{op} : expect A to be either 32-bit or 16-bit float tensor.",
    )
    torch._check(w.dtype is torch.int8, lambda: f"{op} : expect B to be int8 tensor.")
    torch._check(w.dim() == 2, lambda: f"{op} : expect B to be 2D tensor.")
    torch._check(w.size(1) == x.size(1), lambda: f"{op} : expect B.size(1) == {x.size(1)}")
    torch._check(
        scales.dim() == 1 and scales.size(0) == w.size(0),
        lambda: f"{op} : expect scales to be 1d tensor with size {w.size(0)}",
    )


def check_convert_weight_to_int4pack(w, inner_k_tiles, *args, **kwargs):
    """Mirror the meta kernel, then require the sizes the pack tiles exactly."""
    op = "_convert_weight_to_int4pack"
    torch._check(w.dim() == 2, lambda: "w must be a 2D tensor")
    torch._check(w.dtype is torch.uint8, lambda: f"expected w to be uint8, got {w.dtype}")
    torch._check(
        inner_k_tiles in (2, 4, 8),
        lambda: f"{op} : expect inner_k_tiles to be 2, 4, or 8, got {inner_k_tiles}",
    )
    n, k = w.size(0), w.size(1) * 2
    torch._check(n % 8 == 0, lambda: f"{op} : expect N = w.size(0) to be a multiple of 8, got {n}")
    torch._check(
        k % (inner_k_tiles * 16) == 0,
        lambda: f"{op} : expect K = 2 * w.size(1) to be a multiple of "
        f"{inner_k_tiles * 16}, got {k}",
    )


def check_weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros, *args, **kwargs):
    """Mirror the meta kernel, then check w and q_scale_and_zeros against x."""
    op = "_weight_int4pack_mm"
    torch._check(x.dim() == 2, lambda: "x must be a 2D tensor")
    torch._check(w.dim() == 4, lambda: "w must be a 4D tensor")
    torch._check(
        x.dtype in _FLOAT_INPUT_DTYPES, lambda: f"expected x to be f32/f16/bf16, got {x.dtype}"
    )
    torch._check(w.dtype is torch.int32, lambda: f"expected w to be int32, got {w.dtype}")
    torch._check(
        q_group_size in (32, 64, 128, 256),
        lambda: f"{op} : expect q_group_size to be 32, 64, 128, or 256, got {q_group_size}",
    )
    n, k = w.size(0) * 8, x.size(1)
    # w is [N/8, K/(16*inner_k_tiles), 32, inner_k_tiles/2] (see convert_weight_to_int4pack).
    k_w = w.size(1) * w.size(3) * 32
    torch._check(
        w.size(2) == 32 and k_w == k,
        lambda: f"{op} : expect w to pack K = x.size(1) = {k}, got w of shape {list(w.shape)}",
    )
    torch._check(
        k % q_group_size == 0,
        lambda: f"{op} : expect K = {k} to be a multiple of q_group_size = {q_group_size}",
    )
    expected = [k // q_group_size, n, 2]
    torch._check(
        list(q_scale_and_zeros.shape) == expected,
        lambda: (
            f"{op} : expect q_scale_and_zeros to have shape {expected}, "
            f"got {list(q_scale_and_zeros.shape)}"
        ),
    )


def _uses_kleidiai_layout(scales_zeros, block_size, in_features):
    """True when the CPU and meta kernels would emit the KleidiAI uint8 blob.

    Same condition as ``meta__dyn_quant_pack_4bit_weight`` in
    torch/_meta_registrations.py.
    """
    return torch.backends.kleidiai.is_available() and (
        (block_size == in_features and scales_zeros.dtype == torch.float)
        or (
            block_size < in_features
            and block_size % 32 == 0
            and in_features % block_size == 0
            and scales_zeros.dtype == torch.bfloat16
        )
    )


def check_dyn_quant_pack_4bit_weight(
    weights, scales_zeros, bias, block_size, in_features, out_features, *args, **kwargs
):
    op = "_dyn_quant_pack_4bit_weight"
    torch._check(weights.dtype is torch.uint8, lambda: f"{op} : expect weight to be kByte.")
    torch._check(
        block_size > 0 and in_features % block_size == 0,
        lambda: f"{op} : expect in_features = {in_features} to be a multiple of "
        f"block_size = {block_size}",
    )
    torch._check(
        weights.numel() * 2 == out_features * in_features,
        lambda: f"{op} : expect weight to hold out_features * in_features / 2 = "
        f"{out_features * in_features // 2} bytes, got {weights.numel()}",
    )
    torch._check(
        scales_zeros.numel() * block_size == out_features * in_features,
        lambda: f"{op} : expect scales_zeros to have out_features * in_features / block_size = "
        f"{out_features * in_features // block_size} elements, got {scales_zeros.numel()}",
    )
    torch._check(
        bias is None or bias.numel() == out_features,
        lambda: f"{op} : expect bias to have out_features = {out_features} elements",
    )
    torch._check_not_implemented(
        not _uses_kleidiai_layout(scales_zeros, block_size, in_features),
        lambda: f"{op} : the KleidiAI packed layout is not supported on Neuron",
    )


def check_dyn_quant_matmul_4bit(
    inp, packed_weights, block_size, in_features, out_features, *args, **kwargs
):
    op = "_dyn_quant_matmul_4bit"
    torch._check(inp.dim() == 2, lambda: "input must be a 2D tensor")
    torch._check(
        inp.dtype == torch.float32 or (inp.dtype == torch.bfloat16 and block_size == in_features),
        lambda: f"{op} : expect input to be float32 or bfloat16 tensor. "
        f"(bfloat16 requires block_size == in_features, got {inp.dtype}, "
        f"block_size={block_size}, in_features={in_features})",
    )
    torch._check(
        inp.size(1) == in_features,
        lambda: f"{op} : expect input.size(1) == in_features = {in_features}, got {inp.size(1)}",
    )
    torch._check_not_implemented(
        packed_weights.dtype == torch.float32,
        lambda: f"{op} : expect packed_weights to be the float32 layout of "
        f"_dyn_quant_pack_4bit_weight, got {packed_weights.dtype} "
        "(the KleidiAI packed layout is not supported on Neuron)",
    )
    torch._check(
        block_size > 0 and in_features % block_size == 0,
        lambda: f"{op} : expect in_features = {in_features} to be a multiple of "
        f"block_size = {block_size}",
    )
    base = out_features * in_features // 2 + out_features * in_features // block_size
    torch._check(
        packed_weights.dim() == 1 and packed_weights.numel() in (base, base + out_features),
        lambda: f"{op} : expect packed_weights to be 1D with {base} elements "
        f"({base + out_features} with bias), got shape {list(packed_weights.shape)}",
    )


# ── Math (shared by the eager lowering and the decompositions) ──


def _shift_amount(x, bits):
    """Shift amount as a 0-d tensor of x's dtype.

    A tensor shift always lowers to a native integer shift. A Python-int shift on
    the compile path, and ``// 2**n``, once lowered through float32 and lost bits
    above 2**24 (``_bytes_to_int32`` shifts by 24); both are exact on current main,
    so this is defensive.
    """
    return torch.full((), bits, dtype=x.dtype, device=x.device)


def _bytes_to_int32(b):
    """Pack 4 byte values along the last dim into one int32 (little endian)."""
    b = b.to(torch.int32)
    out = b[..., 0]
    for i in range(1, 4):
        out = out | (b[..., i] << _shift_amount(b, 8 * i))
    return out


def _int32_to_bytes(x):
    """Inverse of ``_bytes_to_int32``. Returns the 4 byte values on a new last dim."""
    return torch.stack([(x >> _shift_amount(x, 8 * i)) & 0xFF for i in range(4)], dim=-1)


def _unpack_nibbles(b, high_first):
    """Split byte values [N, K/2] into 4-bit values [N, K]."""
    hi, lo = (b >> _shift_amount(b, 4)) & 0xF, b & 0xF
    pair = (hi, lo) if high_first else (lo, hi)
    return torch.stack(pair, dim=-1).reshape(b.shape[0], -1)


def _dequantize_groups(q, group_size, scale, zero=None):
    """(q - 8) * scale (+ zero), with one scale/zero per group of ``group_size`` along K.

    q is [N, K]. scale and zero are [N, K / group_size]. They broadcast over a
    [N, K / group_size, group_size] view of q, so no expanded [N, K] copy of the
    scales is ever built. Returns float32 [N, K].
    """
    n, k = q.shape
    w = (q.reshape(n, k // group_size, group_size) - 8).to(torch.float32) * scale.unsqueeze(-1)
    if zero is not None:
        w = w + zero.unsqueeze(-1)
    return w.reshape(n, k)


def weight_int8pack_mm(x, w, scales):
    """x [M, K] @ (w int8 [N, K] * scales [N]).T -> [M, N] in the dtype of x."""
    # TODO: Matmul in x.dtype instead of float32: torch.mm(x, w.to(x.dtype).t()) * scales
    # is exact for int8 and moves half the weight bytes for bf16 (same for the int4 paths).
    out = torch.mm(x.to(torch.float32), w.to(torch.float32).t()) * scales.to(torch.float32)
    return out.to(x.dtype)


def convert_weight_to_int4pack(w, inner_k_tiles):
    """uint8 [N, K/2] -> int32 [N/8, K/(16*inner_k_tiles), 32, inner_k_tiles/2].

    The output has the element count of the meta kernel. The bytes keep their
    row-major order, 4 bytes per int32.
    """
    n, half_k = w.shape
    k = half_k * 2
    packed = _bytes_to_int32(w.reshape(n, k // 8, 4))
    return packed.reshape(n // 8, k // (inner_k_tiles * 16), 32, inner_k_tiles // 2)


def weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros):
    """Unpack ``convert_weight_to_int4pack`` output, dequantize, then matmul.

    ``w`` must come from Neuron's ``_convert_weight_to_int4pack``. The layout is
    private: a CUDA pack holds the same number of int32 elements, so it reshapes
    cleanly here and returns wrong numbers. That cannot be detected, so a packed
    weight must not be moved between devices.

    ``q_scale_and_zeros`` is [K/q_group_size, N, 2]. Each byte holds two 4-bit
    values, the even k in the high nibble. w = (q - 8) * scale + zero.
    """
    # TODO: Match the CUDA (tinygemm) int4 layout, so torchao / gpt-fast checkpoints are
    # portable. Until then a CUDA-packed w passes the shape checks and gives wrong results.
    n = w.shape[0] * 8
    k = q_scale_and_zeros.shape[0] * q_group_size
    q = _unpack_nibbles(_int32_to_bytes(w.reshape(n, k // 8)).reshape(n, k // 2), high_first=True)
    sz = q_scale_and_zeros.to(torch.float32).permute(1, 0, 2)  # [N, K/g, 2]
    w_deq = _dequantize_groups(q, q_group_size, sz[..., 0], sz[..., 1])  # [N, K]
    # TODO: Dequantize and matmul in x.dtype instead of float32 (see weight_int8pack_mm).
    return torch.mm(x.to(torch.float32), w_deq.t()).to(x.dtype)


def dyn_quant_pack_4bit_weight(weights, scales_zeros, bias, block_size, in_features, out_features):
    """Concatenate the weight bytes, the scales, and the bias into one float32 vector."""
    parts = [weights.reshape(-1).to(torch.float32), scales_zeros.reshape(-1).to(torch.float32)]
    if bias is not None:
        parts.append(bias.reshape(-1).to(torch.float32))
    return torch.cat(parts)


def dyn_quant_matmul_4bit(inp, packed_weights, block_size, in_features, out_features):
    """Unpack ``dyn_quant_pack_4bit_weight`` output, dequantize, then matmul.

    Each weight byte holds two 4-bit values, the even k in the low nibble. The
    values encode q + 8 with a symmetric per-block scale: w = (q - 8) * scale.
    """
    n, k = out_features, in_features
    n_w = n * k // 2
    n_s = n * k // block_size
    q = _unpack_nibbles(packed_weights[:n_w].to(torch.int32).reshape(n, k // 2), high_first=False)
    scales = packed_weights[n_w : n_w + n_s].reshape(n, k // block_size)
    w_deq = _dequantize_groups(q, block_size, scales)  # [N, K]
    # TODO: Dequantize and matmul in inp.dtype instead of float32 (see weight_int8pack_mm).
    out = torch.mm(inp.to(torch.float32), w_deq.t())
    if packed_weights.shape[0] > n_w + n_s:
        out = out + packed_weights[n_w + n_s :]
    return out.to(inp.dtype)

"""Packed-weight quantized matmuls written as plain tensor math.

PyTorch ships these kernels for CPU or CUDA only. The Neuron eager lowering
and the torch.compile decomposition both import this module, so the two paths
cannot drift.

The int4 pack layout is private to this module. ``_convert_weight_to_int4pack``
only feeds ``_weight_int4pack_mm``, so the pack must agree with the unpack and
with the meta kernel's output shape and dtype, nothing else.

The dyn_quant pack is the weight bytes, then the scales, then the bias, all as
float32. That is the CPU reference kernel's layout on a build without KleidiAI.
With KleidiAI (aarch64), the CPU kernel and the meta kernel instead produce the
KleidiAI uint8 layout. Neuron then produces the same bytes as CPU (see "KleidiAI
layout" below), so a pack from either device works on the other.
``_dyn_quant_matmul_4bit`` reads the layout from the dtype of ``packed_weights``.

Input validation lives in the ``check_*`` functions, not in the math. They must
see the caller's original dtypes. The eager lowering runs them through
``validate_static_inputs``, which gets the arguments before the dispatcher
widens int8/uint8 tensors to int32. The decompositions call them directly.
The math functions below therefore must not check dtypes: in eager they see the
widened int32 weights.
"""

import torch
from torch._meta_registrations import get_kai_packed_weight_size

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


def _uses_kleidiai_layout(scales_dtype, block_size, in_features):
    """True when the CPU and meta kernels would emit the KleidiAI uint8 blob.

    Same condition as ``meta__dyn_quant_pack_4bit_weight`` in
    torch/_meta_registrations.py.
    """
    return torch.backends.kleidiai.is_available() and (
        (block_size == in_features and scales_dtype == torch.float)
        or (
            block_size < in_features
            and block_size % 32 == 0
            and in_features % block_size == 0
            and scales_dtype == torch.bfloat16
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
    torch._check(
        block_size > 0 and in_features % block_size == 0,
        lambda: f"{op} : expect in_features = {in_features} to be a multiple of "
        f"block_size = {block_size}",
    )
    if packed_weights.dtype == torch.uint8:
        torch._check(
            block_size == in_features or block_size % 32 == 0,
            lambda: f"{op}: Group size should be multiple of 32, in_features [{in_features}]. "
            f"Provided {block_size}",
        )
        size = get_kai_packed_weight_size(4, out_features, in_features, block_size)
        torch._check(
            packed_weights.dim() == 1 and packed_weights.numel() == size,
            lambda: f"{op} : expect packed_weights to be 1D with {size} elements "
            f"(the KleidiAI layout), got shape {list(packed_weights.shape)}",
        )
        return
    torch._check(
        packed_weights.dtype == torch.float32,
        lambda: f"{op} : expect packed_weights to be float32, or uint8 in the KleidiAI "
        f"layout, got {packed_weights.dtype}",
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


# KleidiAI layout
#
# On a KleidiAI host, PyTorch packs with the dotprod micro-kernel parameters nr = 8,
# kr = 16, sr = 2 on every CPU (get_kai_packed_weight_size in
# torch/_meta_registrations.py). The functions below write and read the bytes of the
# KleidiAI pack routines for those parameters:
#   groupwise, bf16 scales:     kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0
#   channelwise, fp32 scales:   kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0
# Each group of 8 rows holds the 4-bit values, then per-row values. A row past N
# repeats row N - 1, like the clamped reads of the pack routines.

_KAI_NR = 8


def _round_up(x, multiple):
    return (x + multiple - 1) // multiple * multiple


def _pad_rows(x, rows):
    """Repeat the last row of x until x has ``rows`` rows."""
    if x.shape[0] == rows:
        return x
    return torch.cat([x, x[-1:].expand(rows - x.shape[0], *x.shape[1:])])


def _f32_bytes(x):
    """float32 [...] -> its little-endian bytes [..., 4] as int32."""
    return _int32_to_bytes(x.to(torch.float32).contiguous().view(torch.int32))


def _bytes_f32(b):
    """Inverse of ``_f32_bytes``."""
    return _bytes_to_int32(b).view(torch.float32)


def _kai_interleave(q):
    """4-bit values [N', K'] -> KleidiAI bytes [N'/8, K'/32, 2, 8, 8].

    N' is a multiple of 8 and K' a multiple of 32. The output dims are the row group,
    the 32-value chunk of K, the half s, the row in the group, and the byte u. Byte u
    holds k = 8 * s + u of the chunk in the low nibble and k + 16 in the high nibble.
    The stored nibble is q ^ 8, a signed int4 for a zero point of 8.
    """
    n, k = q.shape
    q = q.reshape(n // _KAI_NR, _KAI_NR, k // 32, 2, 2, 8)  # [R, row, chunk, lo/hi, s, u]
    b = (q[:, :, :, 0] | (q[:, :, :, 1] << _shift_amount(q, 4))) ^ 0x88
    return b.permute(0, 2, 3, 1, 4)


def _kai_deinterleave(b, rows, cols):
    """Inverse of ``_kai_interleave``: bytes [N'/8, K'/32, 2, 8, 8] -> int32 [N', K']."""
    b = b.to(torch.int32)
    lo = (b & 0xF) ^ 8
    hi = ((b >> _shift_amount(b, 4)) & 0xF) ^ 8
    q = torch.stack([lo, hi], dim=2)  # [R, chunk, lo/hi, s, row, u]
    return q.permute(0, 4, 1, 2, 3, 5).reshape(rows, cols)


def _kai_pack_groupwise(q, scales, bias, block_size):
    """Per row group: for each block, the bytes then the bf16 scales. Then the float32
    row sums and the float32 bias."""
    n, k = q.shape
    n_pad = _round_up(n, _KAI_NR)
    groups, blocks = n_pad // _KAI_NR, k // block_size
    q = _pad_rows(q, n_pad)
    scales = _pad_rows(scales.reshape(n, blocks).to(torch.bfloat16), n_pad)
    data = _kai_interleave(q).reshape(groups, blocks, -1)
    # Read the bf16 bits with a same-size view. On Neuron, a 16-bit shift of the
    # float32 bits gives zeros for some shapes (for example K = 4096, block_size = 128).
    bits = scales.view(torch.int16).to(torch.int32) & 0xFFFF
    scale_bytes = torch.stack([bits & 0xFF, (bits >> _shift_amount(bits, 8)) & 0xFF], dim=-1)
    scale_bytes = scale_bytes.reshape(groups, _KAI_NR, blocks, 2)
    scale_bytes = scale_bytes.permute(0, 2, 1, 3).reshape(groups, blocks, -1)
    scales = scales.to(torch.float32)
    # The pack routine adds (q - 8) * scale for each 16 values to a float32 sum, in pack
    # order. A product has at most 8 + 8 significant bits, so it is exact, and the same
    # sequence of adds gives the same bits.
    piece = (q - 8).reshape(n_pad, k // 32, 2, 2, 8).sum(dim=(2, 4), dtype=torch.int32)
    terms = piece.reshape(n_pad, blocks, -1).to(torch.float32) * scales.unsqueeze(-1)
    sums = torch.zeros(n_pad, dtype=torch.float32, device=q.device)
    for term in terms.reshape(n_pad, -1).unbind(1):
        sums = sums + term
    if bias is None:
        bias = torch.zeros(n_pad, dtype=torch.float32, device=q.device)
    else:
        bias = _pad_rows(bias.reshape(n).to(torch.float32), n_pad)
    row_groups = [
        torch.cat([data, scale_bytes], dim=-1).reshape(groups, -1),
        _f32_bytes(sums).reshape(groups, -1),
        _f32_bytes(bias).reshape(groups, -1),
    ]
    return torch.cat(row_groups, dim=-1).reshape(-1)


def _kai_pack_channelwise(q, scales, bias):
    """Per row group: the bytes, then the int32 row sums * 16, the float32 scales / 16,
    and the float32 bias. K is padded to a multiple of 32 with the zero point."""
    n, k = q.shape
    n_pad, k_pad = _round_up(n, _KAI_NR), _round_up(k, 32)
    groups = n_pad // _KAI_NR
    q = _pad_rows(q, n_pad)
    if k_pad > k:
        q = torch.cat([q, torch.full((n_pad, k_pad - k), 8, dtype=q.dtype, device=q.device)], 1)
    sums = (q - 8).sum(dim=1, dtype=torch.int32) * 16
    scales = _pad_rows(scales.reshape(n).to(torch.float32), n_pad) * 0.0625
    if bias is None:
        bias = torch.zeros(n_pad, dtype=torch.float32, device=q.device)
    else:
        bias = _pad_rows(bias.reshape(n).to(torch.float32), n_pad)
    row_groups = [
        _kai_interleave(q).reshape(groups, -1),
        _int32_to_bytes(sums).reshape(groups, -1),
        _f32_bytes(scales).reshape(groups, -1),
        _f32_bytes(bias).reshape(groups, -1),
    ]
    return torch.cat(row_groups, dim=-1).reshape(-1)


def _kai_unpack(packed, block_size, k, n):
    """KleidiAI bytes -> 4-bit values [N, K], scales [N, K / block_size], bias [N]."""
    n_pad = _round_up(n, _KAI_NR)
    rows = packed.reshape(n_pad // _KAI_NR, -1)
    groups = rows.shape[0]
    tail = rows[:, -2 * 4 * _KAI_NR :].reshape(groups, 2, _KAI_NR, 4)
    bias = _bytes_f32(tail[:, 1]).reshape(n_pad)
    if block_size == k:
        k_pad = _round_up(k, 32)
        data = rows[:, : _KAI_NR * k_pad // 2].reshape(groups, k_pad // 32, 2, _KAI_NR, 8)
        q = _kai_deinterleave(data, n_pad, k_pad)[:, :k]
        scales = (_bytes_f32(tail[:, 0]).reshape(n_pad) * 16).unsqueeze(1)
    else:
        blocks, block_bytes = k // block_size, _KAI_NR * (block_size // 2 + 2)
        data = rows[:, : blocks * block_bytes].reshape(groups, blocks, block_bytes)
        q = _kai_deinterleave(
            data[..., : _KAI_NR * block_size // 2].reshape(groups, k // 32, 2, _KAI_NR, 8),
            n_pad,
            k,
        )
        sb = data[..., _KAI_NR * block_size // 2 :].reshape(groups, blocks, _KAI_NR, 2)
        scales = _bytes_f32(torch.cat([torch.zeros_like(sb), sb], dim=-1))
        scales = scales.permute(0, 2, 1).reshape(n_pad, blocks)
    return q[:n], scales[:n], bias[:n]


def dyn_quant_pack_4bit_weight(
    weights, scales_zeros, bias, block_size, in_features, out_features, scales_dtype=None
):
    """Pack the weights in the layout of the CPU and meta kernels on this host.

    Without KleidiAI: the weight bytes, the scales, and the bias in one float32 vector.
    With KleidiAI: the KleidiAI bytes in the dtype of ``weights``. That is uint8, except
    in eager, where the dispatcher widens the inputs to int32. The dispatcher infers the
    output dtype from the uint8 inputs, so it narrows the int32 bytes back to uint8.

    ``scales_dtype`` is the caller's dtype of ``scales_zeros``. It selects the layout.
    Eager passes it, because the dispatcher converts float64 scales to float32.
    """
    if scales_dtype is None:
        scales_dtype = scales_zeros.dtype
    if _uses_kleidiai_layout(scales_dtype, block_size, in_features):
        n, k = out_features, in_features
        q = _unpack_nibbles(weights.to(torch.int32).reshape(n, k // 2), high_first=False)
        if block_size == k:
            packed = _kai_pack_channelwise(q, scales_zeros, bias)
        else:
            packed = _kai_pack_groupwise(q, scales_zeros, bias, block_size)
        return packed.to(weights.dtype)
    parts = [weights.reshape(-1).to(torch.float32), scales_zeros.reshape(-1).to(torch.float32)]
    if bias is not None:
        parts.append(bias.reshape(-1).to(torch.float32))
    return torch.cat(parts)


def dyn_quant_matmul_4bit(inp, packed_weights, block_size, in_features, out_features):
    """Unpack ``dyn_quant_pack_4bit_weight`` output, dequantize, then matmul.

    A float32 ``packed_weights`` holds the reference layout: each weight byte holds two
    4-bit values, the even k in the low nibble. Any other dtype holds the KleidiAI
    layout (uint8, or int32 after the eager dispatcher widens it). The values encode
    q + 8 with a symmetric per-block scale: w = (q - 8) * scale.
    """
    n, k = out_features, in_features
    if packed_weights.dtype != torch.float32:
        q, scales, bias = _kai_unpack(packed_weights, block_size, k, n)
    else:
        n_w = n * k // 2
        n_s = n * k // block_size
        q = _unpack_nibbles(
            packed_weights[:n_w].to(torch.int32).reshape(n, k // 2), high_first=False
        )
        scales = packed_weights[n_w : n_w + n_s].reshape(n, k // block_size)
        bias = packed_weights[n_w + n_s :] if packed_weights.shape[0] > n_w + n_s else None
    w_deq = _dequantize_groups(q, block_size, scales)  # [N, K]
    # TODO: Dequantize and matmul in inp.dtype instead of float32 (see weight_int8pack_mm).
    out = torch.mm(inp.to(torch.float32), w_deq.t())
    if bias is not None:
        out = out + bias
    return out.to(inp.dtype)

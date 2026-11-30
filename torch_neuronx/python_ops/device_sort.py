"""Exact sort, argsort and topk of one long row with a bitonic NKI kernel in SBUF.

The kernel sorts (key, payload) pairs in lexicographic order. The payload holds the input index, so
the result is the stable order. Float keys sort as fp32, with NaN as the largest value. An int32
key splits into ``x >> 7`` (the key) and ``x & 127`` (folded into the payload). An int64 key sorts
on its low 32 bits, the word the compile path computes int64 on.
"""

import math

import torch

MIN_NUMEL = 1 << 14
MIN_SORT_NUMEL = 1 << 10
MIN_TOPK_K = 64
MAX_NUMEL_1CORE = 1 << 18
MAX_NUMEL_LNC2 = 1 << 19
# (x & 127) * n_pad + i must stay below 2**24.
MAX_INT_SPLIT_PAD = 1 << 17

_FLOAT = (torch.float32, torch.bfloat16, torch.float16)
_INT_KEYS = (torch.int32, torch.int64)
_EXACT_IN_F32 = (torch.int8, torch.uint8, torch.int16, torch.bool)


def _lnc():
    from torch_neuronx.utils import get_logical_neuron_cores

    return int(get_logical_neuron_cores())


def padded_numel(n):
    """Return the kernel length: the next power of two, and at least ``MIN_NUMEL``."""
    return max(1 << (n - 1).bit_length(), MIN_NUMEL)


def max_numel():
    return MAX_NUMEL_LNC2 if _lnc() == 2 else MAX_NUMEL_1CORE


def enabled():
    """Return False when ``TORCH_NEURONX_DEVICE_SORT`` is false."""
    from torch_neuronx.neuron_dynamo_backend.settings import _getenv_bool

    return _getenv_bool("TORCH_NEURONX_DEVICE_SORT", True)


def supported(x, dim=-1):
    """Return True when the device sort serves ``x`` along ``dim`` with no long-row radix sort.

    ``dim`` must hold every element of ``x``, except for int32 and int64 keys, which sort in more
    rows in radix passes. int64 keys sort on their low 32 bits.
    """
    if not enabled() or not isinstance(x, torch.Tensor) or x.dim() == 0 or not isinstance(dim, int):
        return False
    n, numel = x.shape[dim], x.numel()
    if not isinstance(n, int) or not isinstance(numel, int) or not 2 <= n <= numel <= max_numel():
        return False
    if numel != n:
        return x.dtype in _INT_KEYS
    if x.dtype in _FLOAT or x.dtype in _EXACT_IN_F32:
        return True
    return x.dtype in _INT_KEYS and padded_numel(n) <= MAX_INT_SPLIT_PAD


def serves(x, dim=-1):
    """Return True when the device sort serves ``sort`` or ``topk`` of ``x`` along ``dim``.

    It also serves one int32 or int64 row of up to ``max_numel()`` elements, in radix passes.
    """
    if supported(x, dim):
        return True
    if not enabled() or not isinstance(x, torch.Tensor) or x.dtype not in _INT_KEYS:
        return False
    if x.dim() == 0 or not isinstance(dim, int):
        return False
    n, numel = x.shape[dim], x.numel()
    return isinstance(n, int) and isinstance(numel, int) and 2 <= n <= numel <= max_numel()


def _two_cores(n_pad):
    return _lnc() == 2 and n_pad >= 2 * MIN_NUMEL


def _sort_pairs(k, v, n_pad):
    from torch_neuronx.nki_hop import wrap_nki

    from .nki_kernels import device_sort as kernels

    if _two_cores(n_pad):
        shape = (2, 128, n_pad // 256)
        kernel = kernels.bitonic_pairs_lnc2_kernel
    else:
        shape = (128, n_pad // 128)
        kernel = kernels.bitonic_pairs_kernel
    return wrap_nki(kernel)[(_lnc(),)](k.reshape(shape), v.reshape(shape)).reshape(n_pad)


def _pad(t, n_pad, value=None, start=0):
    """Pad ``t`` to ``n_pad`` elements with ``value``, or with ``start, start + 1, ...``."""
    m = n_pad - t.shape[0]
    if m == 0:
        return t
    if value is None:
        tail = torch.arange(m, device=t.device, dtype=t.dtype) + start
    else:
        tail = torch.full((m,), value, device=t.device, dtype=t.dtype)
    return torch.cat([t, tail])


def _pair_inputs(x, descending):
    """Return fp32 (k, v) in the stable order of ``x``. ``v & (n_pad - 1)`` is the index."""
    n = x.shape[0]
    n_pad = padded_numel(n)
    index = torch.arange(n, device=x.device, dtype=torch.int32)
    if x.dtype in _INT_KEYS:
        xi = x.to(torch.int32)
        xi = torch.bitwise_not(xi) if descending else xi
        k = torch.bitwise_right_shift(xi, 7).to(torch.float32)
        v = (torch.bitwise_and(xi, 127) * n_pad + index).to(torch.float32)
    else:
        xf = x.to(torch.float32)
        nan = torch.isnan(xf)
        # A -inf literal lowers to -FLT_MAX, so descending keys negate a +inf.
        k = torch.where(nan, torch.full_like(xf, math.inf), xf)
        if descending:
            k = -k
        v = index.to(torch.float32) + nan.to(torch.float32) * (-n_pad if descending else n_pad)
    # The padding sorts last: +inf keys with payloads past every index and every NaN payload.
    return _pad(k, n_pad, math.inf), _pad(v, n_pad, start=2 * n_pad), n_pad


def argsort_1d(x, descending=False):
    """Return the stable int64 argsort of a 1-D tensor that ``supported`` accepts."""
    k, v, n_pad = _pair_inputs(x, descending)
    srt = _sort_pairs(k, v, n_pad)[: x.shape[0]]
    return torch.bitwise_and(srt.to(torch.int32), n_pad - 1).to(torch.int64)


def _int_radix_sort(x, dim, descending):
    """Return the stable ``(values, indices)`` of integer ``x`` along ``dim`` in pair-sort passes.

    Each pass sorts exact fp32 keys, with the position after the last pass as the payload: the
    low 16 bits, then the high 16 bits, then the row. Up to 256 rows fold into the high-bits key.
    """
    xt = x.movedim(dim, -1)
    n = xt.shape[-1]
    flat = xt.reshape(-1)
    m = flat.numel()
    n_pad = padded_numel(m)
    xi = flat.to(torch.int32)
    xi = torch.bitwise_not(xi) if descending else xi
    rows = m // n
    row = torch.arange(rows, device=x.device, dtype=torch.int32).unsqueeze(1).expand(rows, n)
    row = row.reshape(-1)
    hi = torch.bitwise_right_shift(xi, 16)
    keys = [torch.bitwise_and(xi, 0xFFFF)]
    keys += [hi + row * 65536] if rows <= 256 else [hi, row]
    position = _pad(torch.arange(m, device=x.device, dtype=torch.float32), n_pad, start=m)
    order = None
    for key in keys:
        if order is not None:
            key = key[order]
        srt = _sort_pairs(_pad(key.to(torch.float32), n_pad, math.inf), position, n_pad)
        srt = srt[:m].to(torch.int64)
        order = srt if order is None else order[srt]
    indices = (order - row * n).reshape(xt.shape).movedim(-1, dim)
    return flat[order].reshape(xt.shape).movedim(-1, dim), indices


def sort(x, dim=-1, descending=False):
    """Return the stable ``(values, indices)`` of ``x`` along ``dim``.

    ``x`` is an input that ``serves`` accepts.
    """
    numel = x.numel()
    split = numel == x.shape[dim] and padded_numel(numel) <= MAX_INT_SPLIT_PAD
    if x.dtype in _INT_KEYS and not split:
        return _int_radix_sort(x, dim, descending)
    flat = x.reshape(-1)
    idx = argsort_1d(flat, descending)
    return flat[idx].reshape(x.shape), idx.reshape(x.shape)


def topk(x, k, dim=-1, largest=True):
    """Return the sorted top ``k`` of ``x`` along ``dim``. A tie keeps the lower index first.

    ``x`` is an input that ``serves`` accepts for this ``k``.
    """
    vals, idx = sort(x, dim, descending=largest)
    return vals.narrow(dim, 0, k), idx.narrow(dim, 0, k)

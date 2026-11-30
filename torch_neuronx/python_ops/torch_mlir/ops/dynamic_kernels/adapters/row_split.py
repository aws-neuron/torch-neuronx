"""Composites for the static-lowering bandwidth cliff of large, highly aligned tensors.

The default lowering of add / sub / mul and of a last-dim sum runs at a quarter to a half of
HBM bandwidth when the element count is a power of two of at least ``POW2_SPLIT_MIN``
(for example [131072, 2048]), or when the byte size is a multiple of ``CLIFF_ALIGN_BYTES``
of at least ``CLIFF_MIN_BYTES`` (for example fp32 [98304, 2048] = 3 * 2^28 bytes). Split dim 0
into a 15/16 part and a 1/16 part. The 15/16 part is off the cliff. The 1/16 part is off it
unless the tensor is 16x larger again; a part on the cliff splits again. Each part writes its
rows of one output buffer. In-place ``add_`` splits the same way, each part in place.

``aten::index`` with one 1-D row index has the same cliff in the size of its result. There the
gather runs at full speed only when its index is a graph input: the aten.index lowering wraps
negative indices in the graph first. So on the cliff, wrap them in a separate op and gather
with ``index_select``.
"""

import torch

from torch_neuronx import _C

from ..registry import DynamicNkiEntry, register_dynamic_nki

# The C++ dispatcher checks the same thresholds before it calls Python.
_THRESHOLDS = _C._dynamic_nki_shape_gates()["thresholds"]
POW2_SPLIT_MIN = _THRESHOLDS["POW2_SPLIT_MIN"]
CLIFF_MIN_BYTES = _THRESHOLDS["CLIFF_MIN_BYTES"]
CLIFF_ALIGN_BYTES = _THRESHOLDS["CLIFF_ALIGN_BYTES"]

_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def is_pow2_cliff(t) -> bool:
    """Return True for a contiguous neuron float tensor with a power-of-two numel on the cliff."""
    if not isinstance(t, torch.Tensor) or t.device.type != "neuron" or t.dim() < 2:
        return False
    if not t.is_contiguous():
        return False
    n = t.numel()
    return n >= POW2_SPLIT_MIN and (n & (n - 1)) == 0 and t.dtype in _FLOAT_DTYPES


def _aligned_cliff_bytes(nbytes: int) -> bool:
    return nbytes >= CLIFF_MIN_BYTES and nbytes % CLIFF_ALIGN_BYTES == 0


def is_cliff(t) -> bool:
    """Return True for a contiguous neuron float tensor of rank >= 2 on the cliff."""
    if is_pow2_cliff(t):
        return True
    if not isinstance(t, torch.Tensor) or t.device.type != "neuron" or t.dim() < 2:
        return False
    if not t.is_contiguous() or t.dtype not in _FLOAT_DTYPES:
        return False
    return _aligned_cliff_bytes(t.numel() * t.element_size())


def _cut(m: int) -> int | None:
    return m - m // 16 if m >= 32 and m % 16 == 0 else None


def _reusable(dest, shape, dtype, device) -> bool:
    return (
        isinstance(dest, torch.Tensor)
        and dest.shape == shape
        and dest.dtype == dtype
        and dest.device == device
        and dest.is_contiguous()
    )


def _no_partial_overlap(a, b) -> bool:
    """Return True when a and b use different storage or are the same view."""
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return True
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride()


def _out_buffer(dest, shape, dtype, device):
    if _reusable(dest, shape, dtype, device):
        return dest
    return torch.empty(shape, dtype=dtype, device=device)


def _can_handle_binary(a, b, alpha=1, out=None) -> bool:
    if not (is_cliff(a) and isinstance(b, torch.Tensor)):
        return False
    if b.device != a.device or b.dtype != a.dtype or b.dim() != a.dim():
        return False
    if b.shape[0] != a.shape[0] or not b.is_contiguous():
        return False
    try:
        shape = torch.broadcast_shapes(a.shape, b.shape)
    except RuntimeError:
        return False
    if out is not None and not (
        _reusable(out, a.shape, a.dtype, a.device)
        and _no_partial_overlap(out, a)
        and _no_partial_overlap(out, b)
    ):
        return False
    return shape == a.shape and _cut(a.shape[0]) is not None


def _can_handle_binary_rev(a, b, alpha=1, out=None) -> bool:
    """mul is commutative: also take ``s [M, 1] * x [M, H]``."""
    return _can_handle_binary(a, b, alpha, out) or (
        isinstance(b, torch.Tensor) and _can_handle_binary(b, a, alpha, out)
    )


def _make_binary_run(fn, has_alpha):
    def run(a, b, alpha=1, dest=None, **_):
        big = a if _can_handle_binary(a, b) else b
        m = big.shape[0]
        cut = _cut(m)
        out = _out_buffer(dest, big.shape, big.dtype, big.device)
        extra = {"alpha": alpha} if has_alpha else {}
        for lo, hi in ((0, cut), (cut, m)):
            fn(a[lo:hi], b[lo:hi], out=out[lo:hi], **extra)
        return out

    return run


def _last_dim(t, dim) -> bool:
    dims = dim if isinstance(dim, list | tuple) else [dim]
    return len(dims) == 1 and dims[0] in (t.dim() - 1, -1)


def _can_handle_sum(self, dim=None, keepdim=False, dtype=None, out=None) -> bool:
    if dtype is not None or dim is None or not is_pow2_cliff(self):
        return False
    if self.dim() != 2 or not _last_dim(self, dim) or _cut(self.shape[0]) is None:
        return False
    shape = torch.Size((self.shape[0], 1) if keepdim else (self.shape[0],))
    return out is None or _reusable(out, shape, self.dtype, self.device)


def _run_sum(self, dim=None, keepdim=False, dtype=None, dest=None, **_):
    m = self.shape[0]
    cut = _cut(m)
    shape = (m, 1) if keepdim else (m,)
    out = _out_buffer(dest, torch.Size(shape), self.dtype, self.device)
    for lo, hi in ((0, cut), (cut, m)):
        torch.sum(self[lo:hi], dim=1, keepdim=keepdim, out=out[lo:hi])
    return out


def _can_handle_add_inplace(self, other, alpha=1, out=None) -> bool:
    if out is not None or not _can_handle_binary(self, other, alpha):
        return False
    # A part must not read rows that an earlier part wrote.
    return _no_partial_overlap(self, other)


def _run_add_inplace(self, other, alpha=1, dest=None, **_):
    m = self.shape[0]
    cut = _cut(m)
    for lo, hi in ((0, cut), (cut, m)):
        self[lo:hi].add_(other[lo:hi], alpha=alpha)
    return self


def _index_rows(self, indices):
    if not isinstance(indices, list | tuple) or len(indices) != 1:
        return None
    idx = indices[0]
    if not isinstance(idx, torch.Tensor) or idx.dim() != 1:
        return None
    if idx.dtype not in (torch.int32, torch.int64) or idx.device != self.device:
        return None
    return idx


def _can_handle_index(self, indices, out=None) -> bool:
    """``self[idx]``: one 1-D integer index on dim 0 of a float tensor, the result on the cliff."""
    if out is not None or not isinstance(self, torch.Tensor) or self.device.type != "neuron":
        return False
    if self.dim() < 2 or self.dtype not in _FLOAT_DTYPES or self.shape[0] == 0:
        return False
    idx = _index_rows(self, indices)
    if idx is None:
        return False
    n = idx.shape[0] * (self.numel() // self.shape[0])
    if n == 0:
        return False
    pow2 = n >= POW2_SPLIT_MIN and (n & (n - 1)) == 0
    return pow2 or _aligned_cliff_bytes(n * self.element_size())


def _run_index(self, indices, dest=None, **_):
    idx = _index_rows(self, indices)
    m = self.shape[0]
    # Wrap only [-m, 0), so the bounds check of index_select still rejects an index below -m.
    wrapped = torch.where((idx < 0) & (idx >= -m), idx + m, idx)
    return torch.index_select(self, 0, wrapped)


def _unused_compile(_key):
    raise RuntimeError("row-split entries run as a composite and never compile")


def _entry(can_handle, run_fn):
    return DynamicNkiEntry(
        compile_fn=_unused_compile,
        can_handle=can_handle,
        prepare_io=_unused_compile,
        run_fn=run_fn,
    )


def register():
    """Register the cliff composites."""
    binary = _make_binary_run
    register_dynamic_nki("mul_row_split", _entry(_can_handle_binary_rev, binary(torch.mul, False)))
    register_dynamic_nki("add_row_split", _entry(_can_handle_binary, binary(torch.add, True)))
    register_dynamic_nki("sub_row_split", _entry(_can_handle_binary, binary(torch.sub, True)))
    register_dynamic_nki("sum_row_split", _entry(_can_handle_sum, _run_sum))
    register_dynamic_nki("add_inplace_row_split", _entry(_can_handle_add_inplace, _run_add_inplace))
    register_dynamic_nki("index_select_cliff", _entry(_can_handle_index, _run_index))

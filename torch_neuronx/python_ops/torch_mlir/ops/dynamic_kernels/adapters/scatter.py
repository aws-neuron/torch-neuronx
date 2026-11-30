"""Row scatter-add dynamic NKI adapters (dim 0): scatter_add, index_put(accumulate), index_add
and index_select_backward.

out[t] = base[t] + sum of the src rows i with index[i] == t, for any duplicate pattern.

- n <= T: the row kernels add the n src rows in 128-row tiles, in order, and nothing is padded
  to T. A same-target matmul merges the duplicates of a tile. T, H, dtype and the index width
  are baked; n is dynamic. The index bound check runs first, in NEFFs of its own that keep the
  compiler gather/scatter bound check.
- n > T: the host sorts the index into a [T, slots] table of the source rows of each target
  row. The gather-reduce kernel sums the slots of each row in fp32, with one writer per row.
  A slot that a row does not use points at a zero pad row of src. T, slots, H and dtype are
  baked. This path reads the index on the host.
"""

import contextlib
import threading
from collections import OrderedDict

import numpy as np
import torch

from torch_neuronx.python_ops import one_hot_reduce
from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds
from torch_neuronx.utils import skip_op_preconditions

from ..adapter_utils import (
    _SUPPORTED_DTYPES,
    _TILE_M,
    _compile_or_load_neff,
    _num_tiles_tensor,
    _pad_rows_to,
)
from ..combine_gather_reduce_kernel import row_layout
from ..registry import DynamicNkiEntry, register_dynamic_nki, unrestricted_dynamic_kernels

_ROWS_CTRL_CACHE_MAX_SIZE = 512
_ROWS_CTRL_CACHE: OrderedDict = OrderedDict()

# The gather-reduce kernel unrolls the slots, and the table has T * slots entries.
_MAX_SLOTS = 64
_MAX_TABLE_RATIO = 8
# Below this n * H the host index read costs more than the default lowering saves.
_MIN_GATHER_ELEMS = 1 << 20
# The dynamic copy kernels advance their element cursor in fp32, which is exact below 2^24.
_EXACT_CURSOR = 1 << 24

# Last plan with its index, so a matching address and version means the same index storage. A
# write that does not bump the version (through .data) is not seen. An inference tensor has no
# version, so can_handle rebuilds its plan.
_plan_cache = threading.local()


def _rows_ctrl(n, device):
    """(ctrl, tail) operands of the row kernels for n src rows, cached per (n, device).

    tail[p] = (src row of partition p of the last partial tile, 1 if that row is real else 0).
    """
    key = (int(n), device.type, device.index if device.index is not None else -1)
    hit = _ROWS_CTRL_CACHE.get(key)
    if hit is None:
        full = n // _TILE_M
        ctrl = torch.tensor([[full, int(n % _TILE_M != 0)]], dtype=torch.int32)
        rows = torch.arange(full * _TILE_M, (full + 1) * _TILE_M, dtype=torch.int32)
        tail = torch.stack([rows.clamp(max=n - 1), (rows < n).to(torch.int32)], dim=1)
        hit = (ctrl.to(device), tail.to(device))
        _ROWS_CTRL_CACHE[key] = hit
        if len(_ROWS_CTRL_CACHE) > _ROWS_CTRL_CACHE_MAX_SIZE:
            _ROWS_CTRL_CACHE.popitem(last=False)
    else:
        _ROWS_CTRL_CACHE.move_to_end(key)
    return hit


def _rows_index(idx_1d):
    """Int32 ``[n, w]`` index operand. An int64 index is its ``[lo, hi]`` view, with no cast."""
    idx_1d = idx_1d.contiguous()
    if idx_1d.dtype == torch.int64:
        from torch_neuronx import _C

        return _C._packed_int64_physical_view(idx_1d)
    return idx_1d.reshape(-1, 1)


def _check_rows_index(idx_1d, T, wrap):  # noqa: N803
    """Fault on an index out of [-T, T) (wrap) or [0, T).

    Two power-of-two windows cover the index, so the check compiles once per window size and not
    once per n. An int64 index also checks its high word.
    """
    if skip_op_preconditions():
        return
    n = idx_1d.shape[0]
    size = 1 << (n.bit_length() - 1)
    lo = -T if wrap else 0
    for window in (idx_1d[:size],) if size == n else (idx_1d[:size], idx_1d[n - size :]):
        window = window.contiguous()
        if window.dtype != torch.int64:
            assert_index_in_bounds(window, T, lo=lo)
            continue
        from torch_neuronx import _C

        words = _C._packed_int64_physical_view(window)
        low, high = words[:, 0].contiguous(), words[:, 1].contiguous()
        assert_index_in_bounds(low, T, lo=lo)
        # The high word is the sign of the low word: 0 or -1.
        assert_index_in_bounds(high - (low >> 31) if wrap else high, 1)


def _target_copies(H):  # noqa: N803
    """Target copies of the row kernels: one per program when the programs cannot split H."""
    from torch_neuronx.utils import get_logical_neuron_cores

    lnc = int(get_logical_neuron_cores())
    return 1 if H % lnc == 0 else lnc


def _rows_mode(in_place, wrap, H):  # noqa: N803
    """Row kernel: "scatter" in place, "into" out of place, "index_put" in place with wrap.

    With one target copy per program, out of place runs "scatter" on the copies.
    """
    if wrap:
        return "index_put"
    return "scatter" if in_place or _target_copies(H) > 1 else "into"


def _span_end(t):
    """One past the last storage element ``t`` reads."""
    return (
        t.storage_offset()
        + sum((d - 1) * st for d, st in zip(t.shape, t.stride(), strict=True))
        + 1
    )


def _rows_helpers(idx_1d, src):
    """Lift the allowlist for the copies the rows path makes only while every element they read
    or write sits below the exact cursor range of the dynamic copy kernels."""
    ends = [idx_1d.element_size() // 4 * _span_end(idx_1d)]
    if src.shape[0] < _TILE_M or not src.is_contiguous():
        ends += [_span_end(src), _TILE_M * src.shape[1]]
    if max(ends) < _EXACT_CURSOR:
        return unrestricted_dynamic_kernels()
    return contextlib.nullcontext()


def _rows_io(base, idx_1d, src, mode):
    """Inputs and outputs of the row kernels. The runtime rejects an input smaller than its
    traced size (128 rows), so n < 128 pads src and index; the kernel never reads the pad."""
    n = src.shape[0]
    ctrl, tail = _rows_ctrl(n, base.device)
    src, idx = src.contiguous(), _rows_index(idx_1d)
    if n < _TILE_M:
        src, idx = _pad_rows_to(src, _TILE_M), _pad_rows_to(idx, _TILE_M)
    copies = _target_copies(base.shape[1])
    if copies > 1:
        target = base.repeat(copies, 1)
        return (src, idx, target, ctrl, tail), (target,)
    out = torch.empty_like(base) if mode == "into" else base
    return (src, idx, base, ctrl, tail), (out,)


def _row_layout(T):  # noqa: N803
    """(padded row count, loop iterations of each program) of the gather-reduce kernel."""
    from torch_neuronx.utils import get_logical_neuron_cores

    return row_layout(T, int(get_logical_neuron_cores()))


def _version(index):
    """The version counter, or None for a tensor that has none (an inference tensor)."""
    try:
        return index._version
    except RuntimeError:
        return None


def _plan_key(index, T, wrap):  # noqa: N803
    return (
        index.data_ptr(),
        tuple(index.shape),
        tuple(index.stride()),
        index.dtype,
        index.device,
        _version(index),
        T,
        wrap,
    )


def _build_plan(index, T, wrap):  # noqa: N803
    """(slots, [T, slots] int32 table) for a 1-D index into T rows, or None if not eligible.

    An index out of [-T, T) (wrap) or [0, T) returns None, so the default lowering reports
    the error.
    """
    ids = index.cpu().numpy()
    n = ids.size
    if ids.min() < (-T if wrap else 0) or ids.max() >= T:
        return None
    if ids.min() < 0:
        ids = np.where(ids < 0, ids + T, ids)
    counts = np.bincount(ids, minlength=T)
    slots = int(counts.max())
    # slots is in the NEFF key. A power of two keeps a ragged index to at most 7 NEFFs.
    if T * slots != n:
        slots = 1 << (slots - 1).bit_length()
    if slots > _MAX_SLOTS or T * slots > _MAX_TABLE_RATIO * n:
        return None
    # A plain sort of (row << shift | position) is a stable argsort, and about 3x faster.
    shift = max(1, (n - 1).bit_length())
    key_type = np.uint32 if (T - 1).bit_length() + shift <= 32 else np.uint64
    keys = np.sort((ids.astype(key_type) << key_type(shift)) | np.arange(n, dtype=key_type))
    order = (keys & key_type((1 << shift) - 1)).astype(np.int32)
    if T * slots == n:
        return slots, order.reshape(T, slots)
    table = np.full((T, slots), n, dtype=np.int32)
    rows = (keys >> key_type(shift)).astype(np.int64)
    table[rows, np.arange(n) - (np.cumsum(counts) - counts)[rows]] = order
    return slots, table


def _plan(index, T, wrap, *, rebuild=False):  # noqa: N803
    key = _plan_key(index, T, wrap)
    cached = getattr(_plan_cache, "entry", None)
    if rebuild or cached is None or cached[0] != key:
        cached = (key, index, _build_plan(index, T, wrap), {})
        _plan_cache.entry = cached
    return cached[2]


def _device_table(index, T, wrap, rows, device):  # noqa: N803
    """The plan's [rows, slots] int32 table on ``device``, uploaded once per plan."""
    _slots, table = _plan(index, T, wrap)
    uploaded = _plan_cache.entry[3]
    if (rows, device) not in uploaded:
        uploaded[(rows, device)] = _pad_rows_to(torch.from_numpy(table).to(device), rows)
    return uploaded[(rows, device)]


def _scatter_args(self, dim, index, src, **_):
    if dim not in (0, -2) or not isinstance(index, torch.Tensor) or index.dim() != 2:
        return None
    # Only an index that is constant along the free dim is a row scatter.
    if tuple(index.shape) != tuple(src.shape) or (index.shape[1] > 1 and index.stride(1) != 0):
        return None
    if self.dim() != 2 or index.shape[1] != self.shape[1]:
        return None
    return self, self.shape[0], src, index[:, 0], False


def _index_put_args(self, indices, values, accumulate=False, unsafe=False, **_):
    if not accumulate or not isinstance(indices, list | tuple) or len(indices) != 1:
        return None
    if self.dim() != 2:
        return None
    return self, self.shape[0], values, indices[0], True


def _index_add_args(self, dim, index, source, alpha=1, **_):
    if dim not in (0, -2) or self.dim() != 2 or alpha != 1:
        return None
    return self, self.shape[0], source, index, False


def _index_select_backward_args(grad, input_sizes, dim, index, **_):
    if dim not in (0, -2) or len(input_sizes) != 2 or grad.dim() != 2:
        return None
    if input_sizes[1] != grad.shape[1]:
        return None
    return None, input_sizes[0], grad, index, False


def _eligible(base, T, src, index, wrap, gather_only=False):  # noqa: N803
    """base [T, H] or None (zeros), src [n, H], 1-D int index of length n.

    wrap: a negative index counts from the end (index_put); else it is out of bounds.
    """
    if not isinstance(src, torch.Tensor) or not isinstance(index, torch.Tensor):
        return False
    if src.device.type != "neuron" or src.dtype not in _SUPPORTED_DTYPES or src.dim() != 2:
        return False
    if index.dim() != 1 or index.dtype not in (torch.int32, torch.int64):
        return False
    if index.device != src.device:
        return False
    n, H = src.shape  # noqa: N806
    # The row kernels compare and wrap target rows in fp32.
    if T == 0 or T >= 1 << 24 or H == 0 or n == 0 or index.shape[0] != n:
        return False
    if base is not None and (
        base.device != src.device or base.dtype != src.dtype or tuple(base.shape) != (T, H)
    ):
        return False
    if n <= T:
        return not gather_only and base is not None and base.is_contiguous()
    if n * H < _MIN_GATHER_ELEMS:
        return False
    return _plan(index, T, wrap, rebuild=_version(index) is None) is not None


# can_handle checks that the 1-D targets are unique. run_fn of the same dispatch reuses the index.
_vector_cache = threading.local()


def _vector_args(self, indices, values, accumulate=False, unsafe=False, **_):
    """(self, index, values) of a 1-D index_put(accumulate) that plans as Form.VECTOR, else None."""
    if not accumulate or not isinstance(indices, list | tuple) or len(indices) != 1:
        return None
    index = indices[0]
    if not all(isinstance(t, torch.Tensor) for t in (self, values, index)) or self.dim() != 1:
        return None
    if self.device.type == "cpu" or values.device != self.device or index.device != self.device:
        return None
    if one_hot_reduce.plan(self, 0, index, values) is not one_hot_reduce.Form.VECTOR:
        return None
    return self, index, values


def _vector_unique(*args, **kwargs):
    parsed = _vector_args(*args, **kwargs)
    if parsed is None:
        return None
    self, index, _values = parsed
    unique = one_hot_reduce.vector_unique(self, index, wrap=True)
    _vector_cache.entry = (index, unique)
    return unique


def _run_vector(*args, dest=None, **kwargs):
    cached = getattr(_vector_cache, "entry", None)
    parsed = _vector_args(*args, **kwargs)
    if parsed is None or cached is None or cached[0] is not parsed[1] or cached[1] is None:
        return None
    self, _index, values = parsed
    _vector_cache.entry = None
    return one_hot_reduce.vector_add_(self, values, cached[1])


def _make_entry(parse, in_place, gather_only):
    def can_handle(*args, **kwargs):
        if parse is _index_put_args and _vector_unique(*args, **kwargs) is not None:
            return True
        parsed = parse(*args, **kwargs)
        return parsed is not None and _eligible(*parsed, gather_only=gather_only)

    def compile_key(*args, **kwargs):
        base, T, src, index, wrap = parse(*args, **kwargs)  # noqa: N806
        H, dtype = int(src.shape[1]), src.dtype  # noqa: N806
        if src.shape[0] <= T:
            width = 2 if index.dtype == torch.int64 else 1
            return ("rows", int(T), H, dtype, width, _rows_mode(in_place, wrap, H))
        return ("gather", int(T), _plan(index, T, wrap)[0], H, dtype)

    def prepare_io(*args, dest=None, **kwargs):
        base, T, src, index, wrap = parse(*args, **kwargs)  # noqa: N806
        n, H = src.shape  # noqa: N806
        device = src.device
        if n <= T:
            with _rows_helpers(index, src):
                _check_rows_index(index, T, wrap)
                inputs, outputs = _rows_io(base, index, src, _rows_mode(in_place, wrap, H))
            return inputs, outputs, n
        slots, _table = _plan(index, T, wrap)
        rows, iters = _row_layout(T)
        nt = _num_tiles_tensor(iters, device)
        idx = _device_table(index, T, wrap, rows, device)
        # -0.0 pad rows add nothing, so a row with no slot keeps its bits.
        routed = _pad_rows_to(src.contiguous(), T * slots, fill=-0.0)
        if base is None:
            outbuf = torch.zeros(rows, H, dtype=src.dtype, device=device)
        elif in_place and rows == T and base.is_contiguous():
            outbuf = base
        else:
            outbuf = _pad_rows_to(base.clone(memory_format=torch.contiguous_format), rows)
        fresh = torch.empty(rows, H, dtype=src.dtype, device=device)
        return (routed, idx, outbuf, nt), (fresh, outbuf), n

    def reshape_output(outputs, original_args):
        base, T, _src, _index, _wrap = parse(*original_args)  # noqa: N806
        result = outputs[-1]
        if result.shape[0] != T:
            result = result[:T]
        if in_place and result.data_ptr() != base.data_ptr():
            base.copy_(result)
            return base
        return result

    return DynamicNkiEntry(
        compile_fn=_compile_row_scatter,
        can_handle=can_handle,
        prepare_io=prepare_io,
        reshape_output=reshape_output,
        compile_key_fn=compile_key,
        run_fn=_run_vector if parse is _index_put_args else None,
    )


def _compile_row_scatter(compile_key) -> tuple[bytes, str]:
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    from ..wrappers import (
        dynamic_combine_gather_reduce_nki,
        dynamic_index_put_rows_nki,
        dynamic_scatter_rows_into_nki,
        dynamic_scatter_rows_nki,
    )

    if compile_key[0] == "rows":
        _, T, H, dtype, width, mode = compile_key  # noqa: N806
        fn = {
            "scatter": dynamic_scatter_rows_nki,
            "into": dynamic_scatter_rows_into_nki,
            "index_put": dynamic_index_put_rows_nki,
        }[mode]
        name = f"dynamic_nki_{mode}_rows_w{width}"
        src = torch.empty(_TILE_M, H, dtype=dtype, device="meta")
        idx = torch.zeros(_TILE_M, width, dtype=torch.int32, device="meta")
        target = torch.empty(T * _target_copies(H), H, dtype=dtype, device="meta")
        ctrl = torch.zeros(1, 2, dtype=torch.int32, device="meta")
        tail = torch.zeros(_TILE_M, 2, dtype=torch.int32, device="meta")
        kernel = TorchMlirKernel(torch_fn=fn, op_name=name)
        if mode != "into":
            # One NEFF output that aliases target (operand 2), so the NEFF updates it in place.
            kernel.alias_outputs_in_place = True
            kernel.operand_output_aliases = {2: 0}
        return _compile_or_load_neff(kernel, name, (src, idx, target, ctrl, tail), target)

    _, T, slots, H, dtype = compile_key  # noqa: N806
    rows, iters = _row_layout(T)
    name = "dynamic_nki_combine_gather_reduce"
    routed = torch.empty(T * slots, H, dtype=dtype, device="meta")
    idx = torch.zeros(rows, slots, dtype=torch.int32, device="meta")
    nt = torch.tensor([[iters]], dtype=torch.int32, device="meta")
    outbuf = torch.empty(rows, H, dtype=dtype, device="meta")
    # The NEFF outputs are the declared output and the aliased out_buffer (operand 2).
    fresh = torch.empty(rows, H, dtype=dtype, device="meta")
    kernel = TorchMlirKernel(torch_fn=dynamic_combine_gather_reduce_nki, op_name=name)
    return _compile_or_load_neff(kernel, name, (routed, idx, outbuf, nt), (fresh, outbuf))


def register():
    """Register the row scatter-add adapters."""
    # index_add and index_select_backward take only a large n > T gather. The default lowering
    # is faster for the other shapes, and it checks the index.
    for name, parse, in_place, gather_only in (
        ("scatter_add", _scatter_args, False, False),
        ("scatter_add_", _scatter_args, True, False),
        ("_index_put_impl_", _index_put_args, True, False),
        ("index_add", _index_add_args, False, True),
        ("index_add_", _index_add_args, True, True),
        ("index_select_backward", _index_select_backward_args, False, True),
    ):
        register_dynamic_nki(name, _make_entry(parse, in_place, gather_only))

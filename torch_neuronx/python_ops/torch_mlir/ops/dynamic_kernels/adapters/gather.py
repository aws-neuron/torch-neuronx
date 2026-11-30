"""Row-gather dynamic NKI adapters: ``x[idx]`` (aten::index) and ``x.gather(0, idx)``.

Both compute out[i, :] = self[idx[i], :] with n (gathered rows) dynamic. For n >= 128,
``gather_rows_kernel`` bakes H, dtype, the index width and a batch size m that depends on n (at
most five values), and reads an int64 index in place. A smaller n uses the pad-to-T kernel.
aten::gather qualifies only when its index is constant along the free dim, which is how the
backward of a row scatter_add_ arrives.
"""

from collections import OrderedDict

import torch

from torch_neuronx.utils import get_logical_neuron_cores

from ..adapter_utils import (
    _ROW_GATHER_CHUNKS,
    _SUPPORTED_DTYPES,
    _TILE_M,
    _ceil_to_tile,
    _compile_or_load_neff,
    _dest_buffer,
    _num_tiles_tensor,
    _pad_rows_to,
)
from ..registry import DynamicNkiEntry, register_dynamic_nki


def _index_row_index(self, indices, **_):
    """Row index of ``x[idx]`` for the MoE row-gather pattern (a single 1-D int
    index on dim 0), else None."""
    if not isinstance(indices, list | tuple) or len(indices) == 0:
        return None
    present = [t for t in indices if t is not None]
    if len(present) != 1:
        return None
    idx = present[0]
    if indices[0] is None:  # leading None => indexing a later dim
        return None
    if not isinstance(idx, torch.Tensor) or idx.dim() != 1:
        return None
    if idx.dtype not in (torch.int32, torch.int64):
        return None
    return idx


def _gather_row_index(self, dim, index, sparse_grad=False, **_):
    """Row index of ``gather(0, idx2d)`` when idx2d is constant along the free dim
    (stride 0, full width), else None.

    That is a row gather in disguise, and it is how the backward of
    ``scatter_add_(0, idx.unsqueeze(1).expand_as(src), src)`` arrives — the MoE
    expert-combine step. Column 0 is the row index; the expanded width is never read.
    """
    if dim != 0 or sparse_grad:
        return None
    if not isinstance(index, torch.Tensor) or index.dim() != 2:
        return None
    if index.dtype not in (torch.int32, torch.int64):
        return None
    if index.stride(1) != 0 or index.shape[1] != self.shape[1]:
        return None
    return index[:, 0]


# A DMA descriptor holds at most 64 KiB in its innermost dim: one gathered row, or m stored rows.
_DESC_BYTES = 64 * 1024
_MAX_BATCH = 16
_WINDOWS_CACHE_MAX_SIZE = 512
_WINDOWS_CACHE: OrderedDict = OrderedDict()


def _rows_path(self, idx) -> bool:
    """``gather_rows_kernel`` needs a window of 128 rows or more, a contiguous index, and rows
    that fit one descriptor."""
    return (
        idx.numel() >= _TILE_M
        and idx.is_contiguous()
        and self.shape[1] * self.element_size() <= _DESC_BYTES
    )


def _window_length(n):
    """Rows in each program window: n split across the programs, or all of n when one share
    would have fewer than 128 rows."""
    programs = int(get_logical_neuron_cores())
    return -(-n // programs) if n >= _TILE_M * programs else n


def _windows(n, m, device):
    """Int32 ``[programs, 4]`` of (trips, first row, rows per trip, last-trip shift). The windows
    have one length, because unequal trip counts across programs can hang the device."""
    key = (int(n), int(m), device.type, device.index if device.index is not None else -1)
    ctrl = _WINDOWS_CACHE.get(key)
    if ctrl is None:
        length = _window_length(n)
        trip_rows = min(_ROW_GATHER_CHUNKS * _TILE_M * m, length)
        trips = -(-length // trip_rows)
        shift = trips * trip_rows - length
        rows = []
        for p in range(int(get_logical_neuron_cores())):
            start = min(p * length, n - length)
            rows.append([trips, start, trip_rows, shift])
        ctrl = torch.tensor(rows, dtype=torch.int32, device=device)
        _WINDOWS_CACHE[key] = ctrl
        if len(_WINDOWS_CACHE) > _WINDOWS_CACHE_MAX_SIZE:
            _WINDOWS_CACHE.popitem(last=False)
    else:
        _WINDOWS_CACHE.move_to_end(key)
    return ctrl


def _batch(self, n):
    """The largest power-of-two m whose m rows fit one descriptor, while the window holds
    _ROW_GATHER_CHUNKS chunks of 128 * m rows. Each m is a separate NEFF."""
    row_bytes = self.shape[1] * self.element_size()
    length = _window_length(n)
    m = 1
    while (
        m * 2 <= _MAX_BATCH
        and m * 2 * row_bytes <= _DESC_BYTES
        and _ROW_GATHER_CHUNKS * _TILE_M * m * 2 <= length
    ):
        m *= 2
    return m


def _index_operand(idx_1d):
    """The int32 ``[n, w]`` index operand. An int64 index is its ``[lo, hi]`` view, with no cast."""
    if idx_1d.dtype == torch.int64:
        from torch_neuronx import _C

        return _C._packed_int64_physical_view(idx_1d)
    return idx_1d.reshape(-1, 1)


def _row_gather_compile_key(self, idx):
    """compile_key = ("rows", H, dtype, w, m) for ``gather_rows_kernel``, else (T, H, dtype)
    for the pad-to-T kernel."""
    if _rows_path(self, idx):
        width = 2 if idx.dtype == torch.int64 else 1
        return ("rows", int(self.shape[1]), self.dtype, width, _batch(self, idx.numel()))
    return (int(self.shape[0]), int(self.shape[1]), self.dtype)


def _compile_row_gather(compile_key) -> tuple[bytes, str]:
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    if compile_key[0] == "rows":
        from ..wrappers import dynamic_gather_rows_nki

        _, H, dtype, width, m = compile_key  # noqa: N806
        name = f"dynamic_nki_gather_rows_w{width}_m{m}"
        programs = int(get_logical_neuron_cores())
        source = torch.empty(_TILE_M, H, dtype=dtype, device="meta")
        idx = torch.zeros(_TILE_M * m, width, dtype=torch.int32, device="meta")
        ctrl = torch.zeros(programs, 4, dtype=torch.int32, device="meta")
        out = torch.empty(_TILE_M * m, H, dtype=dtype, device="meta")
        kernel = TorchMlirKernel(torch_fn=dynamic_gather_rows_nki, op_name=name)
        return _compile_or_load_neff(kernel, name, (source, idx, ctrl), out)

    from ..wrappers import dynamic_gather_nki

    T, H, dtype = compile_key  # noqa: N806
    source = torch.empty(T, H, dtype=dtype, device="meta")
    idx = torch.zeros(T, 1, dtype=torch.int32, device="meta")  # valid (0) for cold gather
    nm = torch.tensor([[1]], dtype=torch.int32, device="meta")
    out = torch.empty(T, H, dtype=dtype, device="meta")

    kernel = TorchMlirKernel(torch_fn=dynamic_gather_nki, op_name="dynamic_nki_gather")
    return _compile_or_load_neff(kernel, "dynamic_nki_gather", (source, idx, nm), out)


def _gather_rows_io(self, idx_1d, dest=None) -> tuple[tuple, tuple, int]:
    """Inputs and the ``[n, H]`` output buffer of ``gather_rows_kernel``."""
    n = idx_1d.numel()
    H = self.shape[1]  # noqa: N806
    inputs = (self.contiguous(), _index_operand(idx_1d), _windows(n, _batch(self, n), self.device))
    return inputs, (_dest_buffer(dest, n, H, self.dtype, self.device),), n


def _row_gather_io(self, idx_1d) -> tuple[tuple, tuple, int]:
    """Marshal (source, 1-D row index) -> gather kernel.

    T (source rows) + H are baked, so the index is padded to the baked size
    [T, 1] (NOT n): first n real, rest ZERO (row 0 is a valid source row =>
    in-bounds gather, sliced off). num_m_tiles = ceil(n / 128) walks whole tiles;
    rows n..ceil(n) read the zero-padded index (row 0) and are sliced off too.
    """
    T, H = self.shape  # noqa: N806
    n = idx_1d.numel()
    idx = _pad_rows_to(idx_1d.reshape(n, 1).to(torch.int32), T)
    nm = _num_tiles_tensor(_ceil_to_tile(n) // _TILE_M, self.device)
    inputs = (self.contiguous(), idx, nm)
    outputs = (torch.empty((T, H), dtype=self.dtype, device=self.device),)
    return inputs, outputs, n


def _row_gather_entry(row_index_of, rows_above_source=True) -> DynamicNkiEntry:
    """Entry for one row-gather op. ``row_index_of(*args, **kwargs)`` returns that
    op's 1-D row index, or None when its arguments aren't a row gather.

    One entry per op name (so each has its own memo), but the compile_key and the
    kernel are shared: whichever op compiles a (T, H, dtype) first, the other loads
    that same NEFF instead of compiling a second one.
    """

    def can_handle(self, *args, **kwargs) -> bool:
        """Determine whether arguments describe a supported row gather.

        Args:
            self (torch.Tensor): Source tensor containing rows to gather.
            *args (Any): Positional arguments for the gather operation.
            **kwargs (Any): Keyword arguments for the gather operation.

        Returns:
            bool: ``True`` when the row-gather kernel can serve the operation.
        """
        if not isinstance(self, torch.Tensor) or self.device.type != "neuron":
            return False
        if self.dtype not in _SUPPORTED_DTYPES or self.dim() != 2:
            return False
        if self.shape[1] == 0:  # H is arbitrary — kernel tiles the free dim at trace time
            return False
        idx = row_index_of(self, *args, **kwargs)
        if idx is None or idx.device != self.device:
            return False
        if _rows_path(self, idx) and (rows_above_source or idx.numel() <= self.shape[0]):
            return True
        # n rows gathered as ceil(n/128) whole 128-tiles; index padded to T, so the
        # padded count ceil(n/128)*128 must still fit within T source rows.
        n = idx.numel()
        return n > 0 and _ceil_to_tile(n) <= self.shape[0]

    def prepare_io(self, *args, dest=None, **kwargs) -> tuple[tuple, tuple, int]:
        """Marshal a supported row gather for kernel execution.

        Args:
            self (torch.Tensor): Source tensor containing rows to gather.
            *args (Any): Positional arguments used to locate the row index.
            dest (torch.Tensor, optional): Unused destination buffer. Defaults to ``None``.
            **kwargs (Any): Keyword arguments used to locate the row index.

        Returns:
            tuple: Kernel inputs, output buffers, and gathered row count.
        """
        idx = row_index_of(self, *args, **kwargs)
        if _rows_path(self, idx):
            return _gather_rows_io(self, idx, dest)
        return _row_gather_io(self, idx)

    def reshape_output(outputs, original_args):
        """Slice the kernel output to the gathered row count.

        Args:
            outputs (tuple): Kernel output buffers with source-row capacity.
            original_args (tuple): Original operation arguments.

        Returns:
            torch.Tensor: The gathered rows with padded capacity removed.
        """
        return outputs[0][: row_index_of(*original_args).numel()]

    def compile_key(self, *args, **kwargs):
        """Compile key of the kernel that serves these arguments."""
        return _row_gather_compile_key(self, row_index_of(self, *args, **kwargs))

    return DynamicNkiEntry(
        compile_fn=_compile_row_gather,
        can_handle=can_handle,
        prepare_io=prepare_io,
        reshape_output=reshape_output,
        compile_key_fn=compile_key,
    )


def register():
    """Register index and gather row-gather adapters."""
    # x[idx] with n > T (the MoE token gather) declines. The default lowering gathers HBM to
    # HBM, and this kernel stages the rows in SBUF, which was about 8% slower at MoE shapes.
    register_dynamic_nki("index", _row_gather_entry(_index_row_index, rows_above_source=False))
    register_dynamic_nki("gather", _row_gather_entry(_gather_row_index))

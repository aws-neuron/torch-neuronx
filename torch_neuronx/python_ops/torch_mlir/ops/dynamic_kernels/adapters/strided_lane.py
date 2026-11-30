"""clamp and lt / gt / le / ge with a scalar on a stride-2 last-dim view (``x[..., ::2]``).

The default lowering reads such a view with 2-byte strided DMAs. The lane kernel loads the whole
interleaved rows as one flat stream and picks the lane on chip. A scalar must be exact in the
input dtype, so the result does not depend on the precision of the compare. One NEFF per
(ops, lane, tile width, dtype) covers every length in the width tier and every scalar.
"""

import functools
import math

import torch

from torch_neuronx import _C
from torch_neuronx.nki_hop import nki_op, wrap_nki
from torch_neuronx.utils import get_logical_neuron_cores

from ..adapter_utils import (
    _SUPPORTED_DTYPES,
    _TILE_M,
    _compile_or_load_neff,
    _device_key,
    _scalar_operand,
)
from ..registry import DynamicNkiEntry, register_dynamic_nki
from ..strided_lane_kernel import UNROLL, lane_elementwise_kernel

_GRID = (int(get_logical_neuron_cores()),)
_wrapped = wrap_nki(lane_elementwise_kernel)


@nki_op("dynamic_nki_lane::elementwise", mutates_args={})
def _lane_op(
    pairs: torch.Tensor,
    scalars: torch.Tensor,
    meta: torch.Tensor,
    lane: int,
    op0: str,
    op1: str,
    out_bool: bool,
) -> torch.Tensor:
    """Run the lane kernel on a flat stream of element pairs.

    Args:
        pairs (torch.Tensor): ``[2n, 1]`` contiguous element pairs.
        scalars (torch.Tensor): ``[128, 2]`` fp32 replication of the two scalars.
        meta (torch.Tensor): Int32 ``[4, 1]`` loop counts and last-tile offsets.
        lane (int): Element of each pair to read.
        op0 (str): First ALU op name.
        op1 (str): Second ALU op name, or ``""``.
        out_bool (bool): Return a bool mask.

    Returns:
        torch.Tensor: ``[n, 1]`` result.
    """
    return _wrapped[_GRID](pairs, scalars, meta, lane, op0, op1, out_bool)


# The C++ dispatcher checks the same ops and sizes before it calls Python.
_GATES = _C._dynamic_nki_shape_gates()
LANE_OPS = frozenset(_GATES["lane_ops"])

# Below this size, the launch costs more than the strided read of the default lowering.
LANE_MIN_NUMEL = _GATES["thresholds"]["LANE_MIN_NUMEL"]

# Below this size, the default lowering of clamp is as fast as the lane kernel.
LANE_CLAMP_MIN_NUMEL = _GATES["thresholds"]["LANE_CLAMP_MIN_NUMEL"]

# The kernel keeps element offsets of the 2n-element input in int32.
LANE_MAX_NUMEL = _GATES["thresholds"]["LANE_MAX_NUMEL"]

# Output elements per partition in one tile: the widest tier with n >= 128 * width.
LANE_WIDTHS = (2048, 256, 32)

# Memoized: torch.tensor(..., device="neuron") copies host->device on every call.
_SCALARS_CACHE: dict = {}
_META_CACHE: dict = {}


def lane_width(n):
    """The tile width for ``n`` output elements, or None below the narrowest tier."""
    return next((w for w in LANE_WIDTHS if n >= _TILE_M * w), None)


def lane_view(x, op=None):
    """Return (pairs, lane) for a stride-2 last-dim view of whole interleaved rows, else None.

    ``pairs`` is the ``[2n, 1]`` contiguous block that holds the view, and ``lane`` is 0 or 1.
    The block must stay inside the storage, so ``x[..., 1::2]`` uses lane 1. For ``op="clamp"``
    the view must have at least ``LANE_CLAMP_MIN_NUMEL`` elements.
    """
    if not isinstance(x, torch.Tensor):
        return None
    n = x.numel()
    if n < (LANE_CLAMP_MIN_NUMEL if op == "clamp" else LANE_MIN_NUMEL) or n > LANE_MAX_NUMEL:
        return None
    if x.device.type != "neuron" or x.dim() < 1 or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if x.stride(-1) != 2 or lane_width(n) is None:
        return None
    h = x.shape[-1]
    expected = 2 * h
    for d in range(x.dim() - 2, -1, -1):
        if x.shape[d] != 1 and x.stride(d) != expected:
            return None
        expected *= x.shape[d]
    size = x.untyped_storage().nbytes() // x.element_size()
    for lane in (0, 1):
        start = x.storage_offset() - lane
        if start >= 0 and start + 2 * n <= size:
            return x.as_strided((2 * n, 1), (1, 1), start), lane
    return None


def _meta(n, width, device):
    key = (n, width, *_device_key(device))
    t = _META_CACHE.get(key)
    if t is None:
        tiles, tail = n // (_TILE_M * width), n - _TILE_M * width
        t = torch.tensor(
            [[tiles // UNROLL], [tiles % UNROLL], [tail], [2 * tail]], dtype=torch.int32
        )
        t = t.to(device)
        _META_CACHE[key] = t
    return t


def _scalars(v0, v1, device):
    # float.hex keeps -0.0 and 0.0 apart.
    key = (v0.hex(), v1.hex(), *_device_key(device))
    t = _SCALARS_CACHE.get(key)
    if t is None:
        t = torch.tensor([[v0, v1]] * _TILE_M, dtype=torch.float32, device=device)
        _SCALARS_CACHE[key] = t
    return t


def _exact_scalar(value, dtype):
    v = _scalar_operand(value)
    if v is None or not math.isfinite(v):
        return None
    return v if float(torch.tensor(v, dtype=dtype)) == v else None


def _alu_chain(name, x, args, kwargs):
    """Return (op0, value0, op1, value1) for the kernel, or None to decline."""
    if name != "clamp":
        v = _exact_scalar(args[0] if args else kwargs.get("other"), x.dtype)
        return None if v is None else (name, v, "", 0.0)
    lo_arg = args[0] if args else kwargs.get("min")
    hi_arg = args[1] if len(args) > 1 else kwargs.get("max")
    lo = None if lo_arg is None else _exact_scalar(lo_arg, x.dtype)
    hi = None if hi_arg is None else _exact_scalar(hi_arg, x.dtype)
    if (lo_arg is not None and lo is None) or (hi_arg is not None and hi is None):
        return None
    # torch.clamp(x, lo, hi) = min(max(x, lo), hi), also when lo > hi.
    if lo is not None and hi is not None:
        return "max", lo, "min", hi
    if lo is not None:
        return "max", lo, "", 0.0
    if hi is not None:
        return "min", hi, "", 0.0
    return None


def _make_entry(name):
    out_bool = name != "clamp"

    def out_dtype(x):
        return torch.bool if out_bool else x.dtype

    def can_handle(x, *args, out=None, **kwargs):
        if lane_view(x, name) is None or _alu_chain(name, x, args, kwargs) is None:
            return False
        if out is None:
            return True
        # The kernel writes out while it reads x, so out must not share the storage of x.
        return (
            out.shape == x.shape
            and out.dtype == out_dtype(x)
            and out.device == x.device
            and out.is_contiguous()
            and out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        )

    def compile_key(x, *args, **kwargs):
        op0, _v0, op1, _v1 = _alu_chain(name, x, args, kwargs)
        return (op0, op1, lane_view(x)[1], lane_width(x.numel()), x.dtype)

    def compile_fn(key):
        from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

        op0, op1, lane, width, dtype = key
        graph_name = f"dynamic_nki_lane_{op0}_{op1 or 'none'}_l{lane}_w{width}"
        n = _TILE_M * width
        pairs = torch.empty(2 * n, 1, dtype=dtype, device="meta")
        scalars = torch.empty(_TILE_M, 2, dtype=torch.float32, device="meta")
        meta = torch.empty(4, 1, dtype=torch.int32, device="meta")
        out = torch.empty(n, 1, dtype=torch.bool if out_bool else dtype, device="meta")
        fn = functools.partial(_lane_op, lane=lane, op0=op0, op1=op1, out_bool=out_bool)
        kernel = TorchMlirKernel(torch_fn=fn, op_name=graph_name)
        return _compile_or_load_neff(kernel, graph_name, (pairs, scalars, meta), out)

    def prepare_io(x, *args, dest=None, **kwargs):
        pairs, _ = lane_view(x)
        _op0, v0, _op1, v1 = _alu_chain(name, x, args, kwargs)
        n = x.numel()
        out = (
            dest.view(n, 1)
            if dest is not None
            else torch.empty(n, 1, dtype=out_dtype(x), device=x.device)
        )
        meta = _meta(n, lane_width(n), x.device)
        return (pairs, _scalars(v0, v1, x.device), meta), (out,), n

    def reshape_output(outputs, args):
        return outputs[0].view(args[0].shape)

    return DynamicNkiEntry(
        compile_fn=compile_fn,
        can_handle=can_handle,
        prepare_io=prepare_io,
        reshape_output=reshape_output,
        compile_key_fn=compile_key,
    )


def register():
    """Register the clamp and compare lane adapters under ``<op>_lane``."""
    for name in LANE_OPS:
        register_dynamic_nki(f"{name}_lane", _make_entry(name))

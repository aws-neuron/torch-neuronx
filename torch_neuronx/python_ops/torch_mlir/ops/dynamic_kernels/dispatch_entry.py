"""C++ dispatch entry point for dynamic NKI kernels.

``try_dynamic_nki_dispatch`` is the single, ``self``-free implementation of the
dynamic-NKI fast path. It is called two ways:

- from C++ ``NeuronDispatcher::DispatchImpl``, as a guarded pre-check before the
  standard lower/compile/execute; and
- from Python ``TorchMlirKernel._call_impl``, via a thin wrapper.

Both share this one code path so the compile/execute logic has a single source
of truth. Returns the result tensor(s) if the op was handled, else ``None`` (the
caller then proceeds with the default lowering).
"""

import logging

import torch

from torch_neuronx import _C
from torch_neuronx.python_ops.shared.config import CompilationConfig

from .adapters.row_split import is_cliff
from .adapters.strided_lane import LANE_OPS, lane_view
from .registry import get_dynamic_nki_entry

logger = logging.getLogger(__name__)

# Destination kwargs consumed here (become the output buffer), not op args.
_DEST_KWARGS = ("out", "grad_input")


def _short_name(op_name: str) -> str:
    """aten::scatter_add_.default -> scatter_add_ ; mm.out -> mm."""
    return op_name.replace("aten::", "").split(".")[0]


def _is_transpose_view(t) -> bool:
    """True if `t` is a 2-D transpose view: stride (1, rows), i.e. a .t() of a
    contiguous tensor."""
    return (
        isinstance(t, torch.Tensor)
        and t.dim() == 2
        and t.stride(0) == 1
        and t.stride(1) == t.size(0)
    )


_ROW_SPLIT_OPS = {
    "mul": "mul_row_split",
    "add": "add_row_split",
    "sub": "sub_row_split",
    "sum": "sum_row_split",
    "add_": "add_inplace_row_split",
}


def _row_split_entry(short_name, args):
    if short_name == "index":
        return get_dynamic_nki_entry("index_select_cliff")
    name = _ROW_SPLIT_OPS.get(short_name)
    if name is not None and any(is_cliff(t) for t in args[:2]):
        return get_dynamic_nki_entry(name)
    return None


def _lane_entry(short_name, args):
    if short_name in LANE_OPS and args and lane_view(args[0], short_name) is not None:
        return get_dynamic_nki_entry(f"{short_name}_lane")
    return None


def _resolve_entry(short_name, args):
    """Pick the dynamic-NKI entry, disambiguating aten::mm by operand layout.

    grad_input and grad_weight are both aten::mm; they differ in which dim is the
    dynamic token count. grad_weight = matᵀ @ grad, so its mat1 arrives as a
    transpose view -> dynamic-K "mm_k"; grad_input / forward mat1 are contiguous ->
    dynamic-M "mm". Routing is intent-only; the entry's can_handle still gates shape.
    """
    if short_name == "mm" and args and _is_transpose_view(args[0]):
        entry_k = get_dynamic_nki_entry("mm_k")
        if entry_k is not None:
            return entry_k
    return get_dynamic_nki_entry(short_name)


def _deliver(result, dest):
    """out=/grad_input=: the result must land in the caller's buffer. The dest-reuse
    fast path (adapter_utils._dest_buffer) already writes into dest -> result aliases
    it (same data_ptr), so this copy is skipped. It only fires when the adapter
    couldn't reuse dest — e.g. padding a sub-tile M up to one 128-row tile forces a
    fresh, larger kernel buffer whose sliced result must be copied back."""
    if (
        isinstance(dest, torch.Tensor)
        and isinstance(result, torch.Tensor)
        and result.data_ptr() != dest.data_ptr()
    ):
        if dest.shape != result.shape:
            # out= semantics: ATen composites such as logsumexp pass an empty tensor.
            dest.resize_(result.shape)
        dest.copy_(result)
        return dest
    return result


# C++ dispatch calls this also inside a torch.compile region. Dynamo must not trace it.
@torch._dynamo.disable
def try_dynamic_nki_dispatch(op_name, args, kwargs=None):
    """Try to execute an operation through its registered dynamic NKI path.

    Args:
        op_name (str): Operation name used to resolve the dynamic NKI entry.
        args (Iterable): Raw positional operation arguments.
        kwargs (Mapping, optional): Raw keyword operation arguments. Defaults to ``None``.

    Returns:
        torch.Tensor | tuple | None: Handled result, or ``None`` to use default lowering.
            When a destination is supplied, it is updated and returned.

    Raises:
        RuntimeError: If tensors are noncontiguous, off the Neuron device, or span device IDs.
        TypeError: If forwarded operation keywords are incompatible with the adapter.

    Note:
        Compilation is memoized per compile key, then execution is submitted to the current
        Neuron stream through ``execute_compiled_graph`` without I/O-size validation. Reusable
        destination kwargs alias output buffers; otherwise the result is copied back. Destination
        kwargs do not enter the compile key, and framework-specific kwargs are dropped.
    """
    short_name = _short_name(op_name)
    args = tuple(args)
    entry = _resolve_entry(short_name, args)  # flag-gated: None unless feature on
    split_entry = _row_split_entry(short_name, args) or _lane_entry(short_name, args)
    if entry is None and split_entry is None:
        return None

    # Split kwargs: out=/grad_input= are the destination buffer; framework params
    # (device, memory_format, ...) aren't op args — drop both. What remains are
    # real op kwargs, forwarded to can_handle / compile_key_fn / prepare_io.
    kwargs = dict(kwargs) if kwargs else {}
    dest = None
    for k in _DEST_KWARGS:
        if kwargs.get(k) is not None:
            dest = kwargs[k]
            break
    op_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in _DEST_KWARGS and k not in CompilationConfig.PYTORCH_SPECIFIC_PARAMS
    }

    # The gate also sees the dest, as `out` whichever kwarg carried it, so an adapter can
    # decline one it can't write in place (that would fall to the copy-back below, a
    # stride-keyed op). compile_key_fn takes no dest — it must not enter the compile_key.
    gate_kwargs = op_kwargs if dest is None else {**op_kwargs, "out": dest}
    if split_entry is not None and split_entry.can_handle(*args, **gate_kwargs):
        entry = split_entry
    elif entry is None or not entry.can_handle(*args, **gate_kwargs):
        return None

    # Composite adapters run the op as a few existing dynamic kernels; None = not their
    # shape, fall through to the single-graph path.
    run_fn = getattr(entry, "run_fn", None)
    if run_fn is not None:
        result = run_fn(*args, dest=dest, **op_kwargs)
        if isinstance(result, tuple):
            # An in-place op with no output. run_fn records its own executions.
            return result
        if result is not None:
            entry.record_exec(result.shape[0] if result.dim() else 1)
            logger.debug("dynamic NKI composite op=%s out=%s", short_name, tuple(result.shape))
            return _deliver(result, dest)

    compile_key_fn = getattr(entry, "compile_key_fn", None)
    compile_key = compile_key_fn(*args, **op_kwargs) if compile_key_fn is not None else None
    _hlo_bytes, cache_key = entry.get_compiled(compile_key)

    inputs, outputs, actual_m = entry.prepare_io(*args, dest=dest, **op_kwargs)
    entry.record_exec(actual_m)  # instrumentation: dynamic kernel is about to run

    logger.debug(
        "dynamic NKI execute op=%s cache_key=%s... in=%s out=%s",
        short_name,
        cache_key[:48],
        [tuple(t.shape) for t in inputs],
        [tuple(t.shape) for t in outputs],
    )

    _C.execute_compiled_graph(
        short_name,
        cache_key,
        list(inputs),
        list(outputs),
        False,  # has_collectives
    )

    reshape_output = getattr(entry, "reshape_output", None)
    if reshape_output is not None:
        result = reshape_output(outputs, args)
    else:
        result = outputs[0].reshape(args[0].shape)

    return _deliver(result, dest)

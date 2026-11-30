"""Per-op lowering contract between the eager and the ``torch.compile`` paths.

The eager path applies per-op handling in the ``@register_aten`` compute function
(dtype policy, rank-0 short-circuits, broadcasting, CPU fallback for ops with no
lowering). The compile path traces the raw ATen graph and does not call those
functions. This module states, for each op that needs it, how compile obeys the
same contract. It follows two PyTorch patterns:

* ``NATIVE``: a reference function, registered as a compile decomposition. This is
  the ``torch._refs`` + ``torch._decomp`` pattern. A reference is compile-only and
  states the ATen result on its input domain (the ``scatter`` multiply reference
  follows eager for duplicate indices). ``_when`` limits it to that domain;
  outside it the reference returns ``NotImplemented``, and ``_guarded`` keeps the
  previous decomposition or the direct lowering. A reference may call pure helpers
  of the eager op modules, not their ``@register_aten`` compute functions. Compile
  does not run eager validators or dispatch checks, so a reference raises the ATen
  errors of its domain itself. A numeric formula that both paths need goes in one
  such helper (for example ``unary._cosh_finite``).
* ``FALLBACK``: compile leaves the op out of the graph (a Dynamo graph break), and
  the call runs through eager dispatch, which falls back to CPU. This is the
  ``torch._inductor.lowering.make_fallback`` pattern. As in ``make_fallback``, an
  op routed to the fallback must not also have a native contract. Under
  ``fullgraph=True`` a route raises or warns (``FullGraph``).
* Graph rules: a few eager rules hold for a whole graph, not one op (a graph that
  only moves fp8 values, in a dtype that the platform cannot compile). The backend
  runs such a graph through eager dispatch, op by op, before lowering. This is the
  graph-level form of Inductor's ``fallback_node_due_to_unsupported_type``.

Order of the compile decisions for one call:

1. Dynamo: the ``graph_break_ops.py`` block lists, then the ``FALLBACK`` routes.
2. AOT: ``get_compile_decomposition_table()``. The ``NATIVE`` references are
   applied last, over the shared and the compile-only decompositions.
3. Backend: ``GRAPH_RULES``, then the FX passes and torch-mlir.

Compile does not run ``can_handle``, ``preprocessing``, ``translate_args_fn``,
or the C++ dispatch steps. Kernel selection that does not change the result
(NKI or torch-mlir) is not part of this contract.

The references and the other compile-only decompositions go in
``get_compile_decomposition_table()``, not in the shared ``neuron_decompositions``
table, which eager also traces. A compile-only decomposition for an op that has no
eager per-op handling (for example ``channel_shuffle``) is not a contract entry.
An eager caller of an op is an eager compute function whose trace with the
shared table contains the op. A new or changed shared entry changes the trace of
each eager caller that reaches it, and is acceptable only when all of these hold:

1. It gives the ATen result on the inputs it accepts and returns ``NotImplemented``
   for the others (a dtype or shape gate; none if it is correct on all inputs).
   Check: CPU samples on both sides of the gate.
2. No eager caller reaches the accepted inputs, or the change is intended. Check:
   find the callers (call sites, then traces) and run their eager tests.
3. No re-entry: the entry does not call the op on the inputs it accepts, and the
   op's own compute function calls the op there only to delegate, not beside a
   formula of its own. Check: trace the compute function with the shared table.

``tests/neuron_dynamo_backend/unit/test_op_contract.py`` checks the table without a
device. ``tests/neuron_dynamo_backend/test_op_contract_parity.py`` runs every
contract sample in eager and in compile on a device and compares with CPU.
``tests/neuron_dynamo_backend/test_op_contract_fullgraph.py`` checks the
``fullgraph=True`` policy on a device.

Eager-only features (ops concatenation, lazy materialization, prologue and epilogue
in the C++ dispatcher) are not part of this contract. They stay in the eager path.
"""

import enum
import functools
import logging
import operator
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.utils._pytree as pytree

aten = torch.ops.aten


class Policy(enum.Enum):
    NATIVE = "native"
    FALLBACK = "fallback"


class FullGraph(enum.Enum):
    """What a ``FALLBACK`` route does under ``fullgraph=True``, where no graph break is legal.

    ``RAISE``: raise ``Unsupported``. Use it when the predicate is a static property
    (dtype, shape, argument) for which the in-graph lowering is wrong or fails.
    ``WARN``: keep the in-graph lowering and warn once per trace and call site. Use it
    only when the gap depends on runtime values the trace cannot see and the in-graph
    lowering is correct on the rest of the domain, so existing fullgraph programs keep
    working.
    """

    RAISE = "raise"
    WARN = "warn"


@dataclass(frozen=True)
class OpContract:
    """One contract entry.

    Args:
        name (str): Short op name, used in messages and tests.
        policy (Policy): ``NATIVE`` or ``FALLBACK``.
        overloads (tuple): ATen overloads that get the reference (``NATIVE`` only).
        ref (Callable, optional): Reference function for ``NATIVE``.
        callables (tuple): Python callables that Dynamo must not put in the graph
            (``FALLBACK`` only).
        methods (tuple[str, ...]): Tensor method names with the same rule.
        break_when (Callable, optional): Predicate over fake tensors and constants.
            ``None`` breaks every call. A predicate that returns False keeps the call
            in the graph.
        fullgraph (FullGraph): ``FALLBACK`` policy under ``fullgraph=True``.
            Defaults to ``RAISE``.
        eager_cpu_ops (tuple[str, ...]): ``FALLBACK`` only. The ATen ops (without
            overload) that eager runs on CPU for the samples. The parity test checks
            them, so a route goes stale visibly once eager lowers the op natively.
        notes (str): Free text for review. Not compared.
    """

    name: str
    policy: Policy
    overloads: tuple = ()
    ref: Callable | None = None
    callables: tuple = ()
    methods: tuple[str, ...] = ()
    break_when: Callable[..., bool] | None = None
    fullgraph: FullGraph = FullGraph.RAISE
    eager_cpu_ops: tuple[str, ...] = ()
    notes: str = field(default="", compare=False)


# Re-entry guard. A reference calls the same ATen op on a canonical input. The
# inner call must lower natively (or use the previous decomposition of the
# overload), not re-enter the reference.
_active = threading.local()


def _guarded(name: str, ref: Callable, prev: Callable | None) -> Callable:
    @functools.wraps(ref)
    def decomp(*args, **kwargs):
        stack = getattr(_active, "names", None)
        if stack is None:
            stack = _active.names = []
        if name in stack:
            return prev(*args, **kwargs) if prev is not None else NotImplemented
        stack.append(name)
        try:
            out = ref(*args, **kwargs)
        finally:
            stack.pop()
        if out is NotImplemented:
            return prev(*args, **kwargs) if prev is not None else NotImplemented
        # A functional ATen op returns a new tensor. Do not return an input alias.
        if isinstance(out, torch.Tensor) and any(out is a for a in args):
            out = out.clone()
        return out

    return decomp


def _when(pred: Callable[..., bool], fn: Callable) -> Callable:
    """Apply ``fn`` only when ``pred`` holds; otherwise keep the existing lowering."""

    def ref(*args, **kwargs):
        return fn(*args, **kwargs) if pred(*args, **kwargs) else NotImplemented

    ref.__name__ = getattr(fn, "__name__", "ref")
    return ref


def _rank0(x, *_args, **_kwargs) -> bool:
    return isinstance(x, torch.Tensor) and x.dim() == 0


def _not_float(x, *_args, **_kwargs) -> bool:
    return isinstance(x, torch.Tensor) and not (x.is_floating_point() or x.is_complex())


# Input domains of the references. Each holds on the inputs where the direct lowering
# differs from ATen. Outside its domain a reference returns ``NotImplemented``, so the
# call keeps the previous decomposition or the direct lowering.


def _ranked_float(x, *_args, **_kwargs) -> bool:
    """Floating-point input of rank 1 or more."""
    # 0-d floating input keeps the existing lowering: an in-graph 0-d float constant,
    # such as the scalar weight of lerp, must not take the where form of _abs_ref.
    return isinstance(x, torch.Tensor) and x.is_floating_point() and x.dim() > 0


def _float32_64_or_not_float(x, *_args, **_kwargs) -> bool:
    """float32, float64, integer or bool input. float16, bfloat16 and complex input
    keep the existing lowering."""
    return isinstance(x, torch.Tensor) and (
        x.dtype in (torch.float32, torch.float64) or _not_float(x)
    )


def _gather_rank_mismatch(x, _dim=None, index=None, *_args, **_kwargs) -> bool:
    """A 0-d operand with a 1-d operand. Eager ``torch_gather`` aligns these ranks."""
    return (
        isinstance(x, torch.Tensor)
        and isinstance(index, torch.Tensor)
        and {x.dim(), index.dim()} == {0, 1}
    )


def _ranked_int_cumsum(x, _dim=None, *_args, dtype=None, **_kwargs) -> bool:
    """Input of rank 1 or more with an integer result: ``dtype``, else int64 for integer
    and bool input, as ATen promotes."""
    from torch_neuronx.python_ops.torch_mlir.ops.reduction import _CUMSUM_INT_DTYPES

    if not isinstance(x, torch.Tensor) or x.dim() == 0:
        return False
    if dtype is None:
        return _not_float(x)
    return dtype in _CUMSUM_INT_DTYPES


def _roll_flat(x, shifts=(), dims=(), *_args, **_kwargs) -> bool:
    """Empty ``dims``: ``torch.roll`` rolls the flattened input."""
    if not isinstance(x, torch.Tensor):
        return False
    dims = list(dims) if isinstance(dims, list | tuple) else [dims]
    return not dims


# ---------------------------------------------------------------------------
# References. Each states the ATen result on its domain, including the ATen errors.
# ---------------------------------------------------------------------------


def _check_rank0_dims(dim) -> None:
    """Raise ATen's ``IndexError`` for a dim outside ``[-1, 0]`` of a rank-0 input."""
    from torch._prims_common import canonicalize_dims

    canonicalize_dims(0, dim)


def _prod_rank0_ref(x, dim, keepdim=False, *, dtype=None):
    """A rank-0 product is the input, in int64 for integer and bool input."""
    _check_rank0_dims(dim)
    if dtype is None and _not_float(x):
        dtype = torch.int64
    return x.clone() if dtype is None else x.to(dtype)


def _mean_rank0_ref(x, dim=None, keepdim=False, *, dtype=None):
    """A rank-0 mean over a dim is the input. An integer result dtype keeps the
    existing lowering, which raises ATen's dtype error."""
    out_dtype = dtype if dtype is not None else x.dtype
    if dim is None or not (out_dtype.is_floating_point or out_dtype.is_complex):
        return NotImplemented
    _check_rank0_dims(dim)
    return x.clone() if dtype is None else x.to(dtype)


def _int_cumsum_ref(x, dim, *, dtype=None):
    """The eager scan of integer adds, ``reduction._int_cumsum_to``.

    The direct lowering is a matmul with a triangular mask, and neuronx-cc gives wrong
    integer sums for it.
    """
    from torch._prims_common import canonicalize_dim

    from torch_neuronx.python_ops.torch_mlir.ops.reduction import _int_cumsum_to

    dim = canonicalize_dim(x.dim(), dim)
    return _int_cumsum_to(x, dim, dtype if dtype is not None else torch.int64)


def _gather_rank_mix_ref(x, dim, index, *, sparse_grad=False):
    """ATen treats a 0-d operand as rank 1, and the result has the index shape."""
    from torch._prims_common import canonicalize_dim

    canonicalize_dim(1, dim)
    if index.numel() == 0:
        return x.new_zeros(index.shape)
    return torch.gather(x.reshape(-1), 0, index.reshape(-1)).reshape(index.shape)


def _abs_ref(x):
    """The absolute value of -0.0 is +0.0."""
    return torch.where(x == 0, torch.zeros_like(x), torch.abs(x))


def _erf_ref(x):
    """Integer and bool input computes in the default float dtype."""
    return torch.erf(x.to(torch.get_default_dtype()))


def _to_float(x):
    """Integer and bool input computes in the default float dtype, as ATen does."""
    return x if x.is_floating_point() else x.to(torch.get_default_dtype())


def _cosh_ref(x):
    """The eager formula ``unary._cosh_finite`` for finite float32 and float64 input.

    The reduced exponential is more accurate than the hardware exp. Integer and bool
    input computes in the default float dtype. Non-finite input, and float16 or
    bfloat16 as the default float dtype, use the direct lowering.
    """
    from torch_neuronx.python_ops.torch_mlir.ops.unary import _cosh_finite

    x = _to_float(x)
    if x.dtype not in (torch.float32, torch.float64):
        return torch.cosh(x)
    computed = _cosh_finite(x)
    return torch.where(torch.isfinite(x), computed, torch.cosh(x))


def _sinh_ref(x):
    """The eager formula ``unary._sinh_finite`` for finite float32 and float64 input.

    The same fallbacks as ``_cosh_ref``.
    """
    from torch_neuronx.python_ops.torch_mlir.ops.unary import _sinh_finite

    x = _to_float(x)
    if x.dtype not in (torch.float32, torch.float64):
        return torch.sinh(x)
    computed = _sinh_finite(x)
    return torch.where(torch.isfinite(x), computed, torch.sinh(x))


def _roll_one_dim(x, shift, dim):
    from torch._prims_common import canonicalize_dim

    dim = canonicalize_dim(x.dim(), dim)
    n = x.shape[dim]
    if n == 0:
        return x
    shift = shift % n
    if shift == 0:
        return x
    return torch.cat([x.narrow(dim, n - shift, shift), x.narrow(dim, 0, n - shift)], dim)


def _roll_ref(x, shifts, dims=()):
    """Roll the flattened input with ``narrow`` and ``cat`` (empty ``dims``)."""
    shifts = list(shifts) if isinstance(shifts, list | tuple) else [shifts]
    if not shifts:
        raise RuntimeError("`shifts` required")
    if len(shifts) != 1:
        raise RuntimeError(f"shifts and dimensions must align. shifts: {len(shifts)}, dims:0")
    return _roll_one_dim(x.reshape(-1), shifts[0], 0).reshape(x.shape)


def _masked_fill_ref(x, mask, value):
    """Convert the fill value with ``!= 0`` for a bool tensor, as ATen does."""
    if x.dtype != torch.bool:
        return NotImplemented
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            return NotImplemented
        return torch.where(mask, value != 0, x)
    if isinstance(value, bool):
        return NotImplemented
    return torch.masked_fill(x, mask, bool(value))


_NARROW_INTS = (torch.uint8, torch.int8, torch.int16)


def _index_add_ref(x, dim, index, source, *, alpha=1):
    """Add in int32 for 8- and 16-bit integers, then wrap to the input dtype.

    ATen computes ``x + alpha * source`` in the integer dtype with wraparound. Wrap
    the int32 sum with a bit mask before the convert, so that the convert gets only
    values in the range of the input dtype.
    """
    if x.dtype not in _NARROW_INTS:
        return NotImplemented
    info = torch.iinfo(x.dtype)
    wide = torch.index_add(x.to(torch.int32), dim, index, source.to(torch.int32), alpha=alpha)
    wrapped = torch.bitwise_and(wide - info.min, info.max - info.min) + info.min
    return wrapped.to(x.dtype)


def _scatter_reduce_ref(x, dim, index, src, reduce):
    """``reduce="multiply"`` is ``scatter_reduce(reduce="prod", include_self=True)``, as in ATen.

    ``scatter.value_reduce`` passes a scalar ``src``; it is filled to the index shape.
    """
    if reduce != "multiply":
        return NotImplemented
    if not isinstance(src, torch.Tensor):
        src = torch.full_like(index, src, dtype=x.dtype)
    if src.dim() == 0:
        src = src.expand_as(index)
    if src.dtype != x.dtype:
        src = src.to(x.dtype)
    return torch.scatter_reduce(x, dim, index, src, "prod", include_self=True)


def _full_like_uint16_ref(x, fill_value, *, dtype=None, **_kwargs):
    """Build a uint16 fill from the input with bitwise ops.

    The graph then has no uint16 constant and no convert to uint16. ``x & 0 | v`` is
    the fill, wrapped modulo 2**16 as ATen does.
    """
    out = dtype if dtype is not None else x.dtype
    if out != torch.uint16 or x.dtype != torch.uint16 or not isinstance(fill_value, int):
        return NotImplemented
    return torch.bitwise_or(torch.bitwise_and(x, 0), int(fill_value) & 0xFFFF)


# ---------------------------------------------------------------------------
# Fallback predicates (run by Dynamo on fake tensors and constants).
# ---------------------------------------------------------------------------


def _avg_pool3d_break(
    _input=None,
    kernel_size=None,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
    *_a,
    **_k,
) -> bool:
    """Break for ``ceil_mode`` without ``divisor_override``, forward and backward.

    Other calls keep the in-graph lowering. With ``divisor_override``, that is the
    shared ``avg_pool3d`` decomposition, which also handles ``ceil_mode``.
    """
    return bool(ceil_mode) and divisor_override is None


def _bool_sort_break(input=None, dim=-1, *_a, **k) -> bool:
    """Break for bool input that the device sort does not take.

    The device sort (``_use_device_sort`` in ``decompositions.py``) sorts bool in the graph.
    The other bool sorts lower to ``topk``, which has no bool lowering.
    """
    if not isinstance(input, torch.Tensor) or input.dtype != torch.bool:
        return False
    dim = k.get("dim", dim)
    if not isinstance(dim, int):
        return True
    from torch_neuronx.neuron_dynamo_backend.decompositions import _use_device_sort

    return not _use_device_sort(input, dim)


def _embedding_max_norm_break(
    _input=None, _weight=None, padding_idx=None, max_norm=None, *_a, **_k
) -> bool:
    return max_norm is not None


def _adaptive_pool3d_uneven_break(input=None, output_size=None, *_a, **_k) -> bool:
    """Break when a pooled dimension does not divide evenly. Even windows stay in the graph."""
    if not isinstance(input, torch.Tensor) or input.dim() < 3:
        return True
    out = (output_size,) * 3 if isinstance(output_size, int) else output_size
    if not isinstance(out, tuple | list) or len(out) != 3:
        return True
    for size, o in zip(input.shape[-3:], out, strict=True):
        if o is None:
            continue
        if not isinstance(o, int) or o <= 0 or size % o != 0:
            return True
    return False


def _nan_to_num_64bit_break(input=None, *_a, **_k) -> bool:
    """Break for int64, uint64 and float64 input. Other input stays in the graph.

    The float64 replacement for ``inf`` (``finfo(float64).max``) is outside the
    float32 range. On integer and bool input ``nan_to_num`` is a copy (a compile-only
    decomposition in ``decompositions.py``), and an in-graph copy of a 64-bit integer
    graph input is not exact.
    """
    if not isinstance(input, torch.Tensor):
        return True
    return input.dtype in (torch.int64, torch.uint64, torch.float64)


def _complex_shapes_differ_break(real=None, imag=None, *_a, **_k) -> bool:
    """Break for float16 parts (complex32) and when ``real`` and ``imag`` need broadcasting.

    Equal-shape float32 and float64 parts stay in the graph.
    """
    if not isinstance(real, torch.Tensor) or not isinstance(imag, torch.Tensor):
        return True
    return real.dtype == torch.float16 or real.shape != imag.shape


# ---------------------------------------------------------------------------
# The contract table.
# ---------------------------------------------------------------------------

CONTRACTS: tuple[OpContract, ...] = (
    # --- NATIVE: a reference, limited to its domain with _when. ---
    OpContract(
        "prod",
        Policy.NATIVE,
        overloads=(aten.prod.dim_int,),
        ref=_when(_rank0, _prod_rank0_ref),
    ),
    OpContract(
        "mean",
        Policy.NATIVE,
        overloads=(aten.mean.dim,),
        ref=_when(_rank0, _mean_rank0_ref),
    ),
    OpContract(
        "cumsum",
        Policy.NATIVE,
        overloads=(aten.cumsum.default,),
        ref=_when(_ranked_int_cumsum, _int_cumsum_ref),
        notes="integer result of rank 1 or more; a float result keeps the matmul lowering",
    ),
    OpContract(
        "gather",
        Policy.NATIVE,
        overloads=(aten.gather.default,),
        ref=_when(_gather_rank_mismatch, _gather_rank_mix_ref),
    ),
    OpContract(
        "abs",
        Policy.NATIVE,
        overloads=(aten.abs.default,),
        ref=_when(_ranked_float, _abs_ref),
        notes="floating input of rank 1 or more; -0.0 gives +0.0",
    ),
    OpContract(
        "erf",
        Policy.NATIVE,
        overloads=(aten.erf.default,),
        ref=_when(_not_float, _erf_ref),
    ),
    OpContract(
        "cosh",
        Policy.NATIVE,
        overloads=(aten.cosh.default,),
        ref=_when(_float32_64_or_not_float, _cosh_ref),
        notes="float32, float64, integer and bool input",
    ),
    OpContract(
        "sinh",
        Policy.NATIVE,
        overloads=(aten.sinh.default,),
        ref=_when(_float32_64_or_not_float, _sinh_ref),
        notes="float32, float64, integer and bool input",
    ),
    OpContract(
        "roll",
        Policy.NATIVE,
        overloads=(aten.roll.default,),
        ref=_when(_roll_flat, _roll_ref),
    ),
    OpContract(
        "scatter",
        Policy.NATIVE,
        overloads=(aten.scatter.reduce, aten.scatter.value_reduce),
        ref=_scatter_reduce_ref,
        notes="multiply: scatter_reduce prod, repeated indices included",
    ),
    OpContract(
        "masked_fill",
        Policy.NATIVE,
        overloads=(aten.masked_fill.Scalar, aten.masked_fill.Tensor),
        ref=_masked_fill_ref,
    ),
    OpContract(
        "index_add",
        Policy.NATIVE,
        overloads=(aten.index_add.default,),
        ref=_index_add_ref,
    ),
    OpContract(
        "full_like",
        Policy.NATIVE,
        overloads=(aten.full_like.default,),
        ref=_full_like_uint16_ref,
        notes="uint16 only; other dtypes keep the existing lowering",
    ),
    # --- FALLBACK: compile routes the call to eager, which falls back to CPU. ---
    OpContract(
        "avg_pool3d",
        Policy.FALLBACK,
        callables=(torch._C._nn.avg_pool3d,),
        break_when=_avg_pool3d_break,
        eager_cpu_ops=("aten::avg_pool3d",),
        notes="ceil_mode without divisor_override; other calls stay in the graph",
    ),
    OpContract(
        "polygamma",
        Policy.FALLBACK,
        callables=(torch.polygamma, torch.special.polygamma),
        methods=("polygamma", "polygamma_"),
        eager_cpu_ops=("aten::polygamma",),
    ),
    OpContract(
        "lgamma",
        Policy.FALLBACK,
        callables=(torch.lgamma, torch.special.gammaln),
        methods=("lgamma", "lgamma_"),
        fullgraph=FullGraph.WARN,
        eager_cpu_ops=("aten::lgamma",),
    ),
    OpContract(
        "erfc",
        Policy.FALLBACK,
        callables=(torch.erfc, torch.special.erfc),
        methods=("erfc", "erfc_"),
        fullgraph=FullGraph.WARN,
        eager_cpu_ops=("aten::erfc",),
    ),
    OpContract(
        "digamma",
        Policy.FALLBACK,
        callables=(torch.digamma, torch.special.digamma, torch.special.psi),
        methods=("digamma", "digamma_"),
        fullgraph=FullGraph.WARN,
        eager_cpu_ops=("aten::digamma",),
        notes="every dtype, float32 included; WARN: the gap depends on input values (poles)",
    ),
    OpContract(
        "adaptive_avg_pool3d",
        Policy.FALLBACK,
        callables=(torch._C._nn.adaptive_avg_pool3d, torch.nn.functional.adaptive_avg_pool3d),
        break_when=_adaptive_pool3d_uneven_break,
        eager_cpu_ops=("aten::_adaptive_avg_pool3d",),
    ),
    OpContract(
        "complex",
        Policy.FALLBACK,
        callables=(torch.complex,),
        break_when=_complex_shapes_differ_break,
        eager_cpu_ops=("aten::complex",),
    ),
    OpContract(
        "sort_bool",
        Policy.FALLBACK,
        callables=(torch.sort, torch.argsort),
        methods=("sort", "argsort"),
        break_when=_bool_sort_break,
        eager_cpu_ops=("aten::sort",),
    ),
    OpContract(
        "nan_to_num",
        Policy.FALLBACK,
        callables=(torch.nan_to_num,),
        methods=("nan_to_num", "nan_to_num_"),
        break_when=_nan_to_num_64bit_break,
        eager_cpu_ops=("aten::nan_to_num",),
        notes="int64, uint64 and float64 input; other input keeps the in-graph lowering "
        "(a copy for integer and bool input)",
    ),
    OpContract(
        "embedding_renorm_",
        Policy.FALLBACK,
        callables=(torch.embedding_renorm_,),
        eager_cpu_ops=("aten::embedding_renorm_",),
    ),
    OpContract(
        "embedding_max_norm",
        Policy.FALLBACK,
        callables=(torch.nn.functional.embedding,),
        break_when=_embedding_max_norm_break,
        eager_cpu_ops=("aten::embedding_renorm_",),
        notes="Dynamo keeps F.embedding whole, so key on it",
    ),
)

# An op is NATIVE or FALLBACK, not both. ``test_op_contract.py`` checks this, as
# ``make_fallback`` asserts for Inductor.


def native_contracts() -> tuple[OpContract, ...]:
    return tuple(c for c in CONTRACTS if c.policy is Policy.NATIVE)


def fallback_contracts() -> tuple[OpContract, ...]:
    return tuple(c for c in CONTRACTS if c.policy is Policy.FALLBACK)


def compile_contract_decompositions(base: dict) -> dict:
    """Return the NATIVE references as decompositions over ``base``.

    A reference that declines a call (``NotImplemented``) or re-enters its own op
    uses the decomposition that ``base`` already had for the overload.
    """
    table = {}
    for c in native_contracts():
        for op in c.overloads:
            table[op] = _guarded(c.name, c.ref, base.get(op))
    return table


# ---------------------------------------------------------------------------
# Graph rules: eager rules that hold for a whole graph.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphRule:
    """A rule that sends a whole graph to eager dispatch before lowering.

    A graph rule does not break the graph, so it has no ``fullgraph`` policy: under
    ``fullgraph=True`` the whole graph also runs through eager dispatch.

    Args:
        name (str): Rule name, used in logs and tests.
        applies (Callable): Predicate over the AOT graph (nodes carry ``meta["val"]``).
        eager_source (str): The eager rule that the graph rule mirrors.
        log_level (int): Level of the backend log line when the rule fires. A rule
            that takes real work out of compilation logs at ``WARNING``.
    """

    name: str
    applies: Callable[[torch.fx.GraphModule], bool]
    eager_source: str
    log_level: int = logging.DEBUG


def _tensor_vals(node: torch.fx.Node) -> list:
    return [v for v in pytree.tree_leaves(node.meta.get("val")) if isinstance(v, torch.Tensor)]


# (dtype, platform check). ``None``: the rule treats the dtype as unsupported on every
# platform. float8_e5m2 is left out on purpose, so its graphs go to the compiler.
_FP8_PLATFORM_CHECKS = (
    ("float8_e4m3fn", "is_float8_e4m3fn_supported"),
    ("float8_e8m0fnu", "is_float8_e8m0fnu_supported"),
    ("float8_e4m3fnuz", None),
    ("float8_e5m2fnuz", None),
)


# ATen ops (after AOT tracing) that only reinterpret or move bytes, never compute.
_LAYOUT_OPS = frozenset(
    {
        "view",
        "_unsafe_view",
        "_reshape_alias",
        "reshape",
        "alias",
        "t",
        "transpose",
        "permute",
        "expand",
        "squeeze",
        "unsqueeze",
        "slice",
        "select",
        "narrow",
        "unflatten",
        "as_strided",
        "split",
        "split_with_sizes",
        "unbind",
        "chunk",
        "detach",
        "clone",
    }
)
_LAYOUT_OPS = _LAYOUT_OPS | {f"{n}_copy" for n in _LAYOUT_OPS}


def _is_layout(node: torch.fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target is operator.getitem:
        return True
    packet = getattr(node.target, "overloadpacket", None)
    return packet is not None and packet.__name__ in _LAYOUT_OPS


def _fp8_layout_only(gm: torch.fx.GraphModule, fp8: set) -> set:
    """Return the fp8 dtypes of ``gm`` when every node producing or reading one is a layout op.

    Returns an empty set when the graph has no fp8 value or computes on one (a cast,
    arithmetic, a matmul). Such graphs go to the compiler.
    """
    found: set = set()
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        dts = {v.dtype for v in _tensor_vals(node) if v.dtype in fp8}
        dts |= {v.dtype for a in node.all_input_nodes for v in _tensor_vals(a) if v.dtype in fp8}
        if not dts:
            continue
        if not _is_layout(node):
            return set()
        found |= dts
    return found


def _has_unsupported_fp8(gm: torch.fx.GraphModule) -> bool:
    """True when the graph only moves fp8 values that this platform cannot compile.

    Every node that produces or reads an fp8 value is a layout op (``view``, ``t``,
    ``permute``, ...), so the graph computes nothing and eager dispatch is bit-exact.
    Graphs with fp8 casts or arithmetic, and graphs on a platform that supports the
    dtype, go to the compiler.
    """
    fp8 = {getattr(torch, d): check for d, check in _FP8_PLATFORM_CHECKS if hasattr(torch, d)}
    found = _fp8_layout_only(gm, set(fp8))
    if not found:
        return False
    from torch_neuronx import utils

    try:
        return any(fp8[dt] is None or not getattr(utils, fp8[dt])() for dt in found)
    except RuntimeError:
        return False


GRAPH_RULES: tuple[GraphRule, ...] = (
    GraphRule(
        "fp8_layout_only",
        _has_unsupported_fp8,
        "eager dispatch moves fp8 bytes (layout ops only); utils.is_float8_*_supported",
        log_level=logging.WARNING,
    ),
)
GRAPH_RULES_BY_NAME = {rule.name: rule for rule in GRAPH_RULES}


def graph_runs_in_eager(gm: torch.fx.GraphModule) -> str | None:
    """Return the name of the first graph rule that applies to ``gm``, or ``None``."""
    for rule in GRAPH_RULES:
        if rule.applies(gm):
            return rule.name
    return None

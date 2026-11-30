"""Force ``torch.compile`` graph breaks on ops that Neuron cannot lower.

Three block lists feed one registry. ``CONDITIONAL_TARGET_OPS`` is configured by
hand: each entry carries a predicate that runs on the fake tensors and the
constant arguments of the call, so only the calls Neuron cannot serve break.
``UNCONDITIONAL_TARGET_OPS`` covers ops that always break, checked at
``trace_rules.lookup`` to catch C-extension built-ins that bypass the call-time
hooks (``torch._grouped_mm``). ``DEFAULT_TARGET_OPS`` holds ops with no Neuron
lowering at all, collected on import from the installed torch, torch-mlir, and
Neuron decompositions. An entry without a predicate always breaks, so all three
lists share one code path.

Known gap in the collected list: the coverage test cannot see through a
decomposition. ``torch.svd`` has a ``CompositeImplicitAutograd`` kernel, so the
collection skips it, but it decomposes to ``aten::_linalg_svd``, which Neuron
does not lower. Dynamo only sees the ``torch.svd`` call, so it gets no break.

Dynamo decides a graph break during tracing, upstream of the backend, so the
active backend comes from the ``InstructionTranslator``. All hooks return early
unless the traced frame is bound for ``backend="neuron"``.

Three entry points need a patch, because Dynamo routes a free function, a
method, and a re-classified callable differently:

* ``TorchInGraphFunctionVariable.call_function`` -- ``torch.topk(x, k)``. Only
  this hook sees the call arguments.
* ``TensorVariable.call_method`` -- ``x.topk(k)``, which the other hook misses.
* ``trace_rules.lookup`` -- classifies a callable at variable-build time,
  needed for C-extension built-ins that retrace through frame restart.

A break needs ``fullgraph=False`` (the default). ``fullgraph=True`` raises
``Unsupported`` on a target op.

The per-op contract (``op_contract.py``) adds its ``FALLBACK`` routes as a second,
separate table (``_CONTRACT_BY_FN``, ``_CONTRACT_BY_METHOD``). The hooks check the
block lists first, unchanged, and then the routes, which carry their own
``fullgraph=True`` policy (``RAISE`` or ``WARN``) and error text.
"""

import contextlib
import functools
import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch._dynamo.trace_rules as _trace_rules
import torch._dynamo.variables.tensor as _tensor_variables
import torch._dynamo.variables.torch as _torch_variables
from torch._dynamo.exc import unimplemented
from torch._dynamo.variables.functions import SkipFunctionVariable

from torch_neuronx.neuron_dynamo_backend.graph_break_target_ops import collect_unsupported_ops
from torch_neuronx.utils import use_dynamic_nki_kernels, use_tiled_grouped_mm_kernels

logger = logging.getLogger(__name__)

SORT_SIZE_LIMIT = 16384

_NO_LOWERING = "Neuron has no lowering for this op."


@dataclass(frozen=True)
class BlockedOp:
    """Store one graph-break registry entry.

    Args:
        name (str): Tensor method name and name included in the break message.
        reason (str): Explanation included in the graph-break diagnostic.
        supported (Callable, optional): Predicate over resolved call arguments;
            ``None`` makes the operation always break. Defaults to ``None``.

    Note:
        Predicates receive fake tensors and resolved Python constants and must type-check
        every argument because Dynamo cannot always resolve a value.
    """

    name: str
    reason: str
    supported: Callable[..., bool] | None = None


def _above_limit(value: Any, limit: int) -> bool:
    """True only when ``value`` is known to exceed ``limit``.

    ``statically_known_true`` reports False for a ``SymInt`` that Dynamo cannot
    resolve, so a dynamic shape leaves the op in the graph and adds no guard.
    """
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    if isinstance(value, torch.SymInt):
        return bool(statically_known_true(value > limit))
    return isinstance(value, int) and value > limit


def _device_sort_supported(input: Any, dim: Any) -> bool:
    from torch_neuronx.python_ops import device_sort

    return device_sort.supported(input, dim)


_INT_KEYS = (torch.int32, torch.int64)


def _int_exact(input: torch.Tensor, dim: int) -> bool:
    """True when an int32 or int64 sort or topk stays exact in the graph.

    The compiler TopK rounds integers to fp32, so any call that the device sort does not serve
    leaves the graph. int64 keys sort on their low 32 bits. One element needs no sort.
    """
    from torch_neuronx.python_ops import device_sort

    n = input.shape[dim] if input.dim() > 0 else 1
    return (isinstance(n, int) and n <= 1) or device_sort.serves(input, dim)


def _sort_dim_supported(input: Any, dim: Any = -1, *_args: Any, **_kwargs: Any) -> bool:
    """False when the sorted dimension is too long for the compiler TopK and no device sort fits."""
    if not isinstance(input, torch.Tensor) or not isinstance(dim, int):
        return True
    if input.dtype in _INT_KEYS:
        return _int_exact(input, dim)
    if not _above_limit(input.shape[dim], SORT_SIZE_LIMIT):
        return True
    return _device_sort_supported(input, dim)


def _msort_supported(input: Any, *_args: Any, **_kwargs: Any) -> bool:
    return _sort_dim_supported(input, 0)


@functools.lru_cache(maxsize=256)
def compiler_topk_fits(n: int, k: int) -> bool:
    """True when the compiler TopK compiles a topk of ``k`` over ``n`` elements.

    A row longer than ``SORT_SIZE_LIMIT`` splits into equal chunks: the largest divisor of ``n``
    in ``[8, SORT_SIZE_LIMIT]`` gives the chunk length. The second stage scans
    ``ceil(k / 8) * 8`` candidates of each chunk, at most ``SORT_SIZE_LIMIT`` in total.
    ``k == SORT_SIZE_LIMIT`` already fails to compile.
    """
    if not 1 <= k < SORT_SIZE_LIMIT:
        return False
    if n <= SORT_SIZE_LIMIT:
        return True
    part = next((d for d in range(SORT_SIZE_LIMIT, 7, -1) if n % d == 0), None)
    return part is not None and n // part * -(-k // 8) * 8 <= SORT_SIZE_LIMIT


def _topk_k_supported(
    input: Any, k: Any = None, dim: Any = -1, *_args: Any, **_kwargs: Any
) -> bool:
    """False when the compiler TopK cannot compile this topk and no device sort fits."""
    n = None
    if isinstance(input, torch.Tensor) and isinstance(dim, int):
        n = input.shape[dim] if input.dim() > 0 else 1
    if n is not None and input.dtype in _INT_KEYS:
        return k == 0 or _int_exact(input, dim)
    if not isinstance(n, int) or not isinstance(k, int):
        return not _above_limit(k, SORT_SIZE_LIMIT - 1)
    return compiler_topk_fits(n, k) or _device_sort_supported(input, dim)


def _median_supported(input: Any, dim: Any = None, *_args: Any, **_kwargs: Any) -> bool:
    """False for an int32 or int64 median or nanmedian that the device sort does not serve.

    It decomposes into a topk along ``dim``, or over the flattened input when ``dim`` is None.
    """
    if not isinstance(input, torch.Tensor) or input.dtype not in _INT_KEYS:
        return True
    if dim is None:
        input, dim = torch.empty(input.numel(), dtype=input.dtype, device="meta"), 0
    if not isinstance(dim, int):
        return True
    n = input.shape[dim] if input.dim() > 0 else 1
    return isinstance(n, int) and _int_exact(input, dim)


def _kthvalue_supported(
    input: Any, _k: Any = None, dim: Any = -1, *_args: Any, **_kwargs: Any
) -> bool:
    """False for an int32 or int64 kthvalue that the device sort does not serve."""
    if not isinstance(input, torch.Tensor) or input.dtype not in _INT_KEYS:
        return True
    return not isinstance(dim, int) or _int_exact(input, dim)


def _grouped_mm_supported(
    mat_a: Any = None,
    mat_b: Any = None,
    offs: Any = None,
    bias: Any = None,
    out_dtype: Any = None,
    *_args: Any,
    **kwargs: Any,
) -> bool:
    """False unless the ragged NKI kernels take the call and its backward inside a graph.

    A call that needs an in-graph transpose of an expert weight also breaks, because
    neuronx-cc can place a live NKI output in the memory of that transpose. A failed check
    breaks, because no other grouped_mm path can run in a graph.
    """
    from torch_neuronx.python_ops.grouped_mm import grouped_mm_in_graph

    mat_a = kwargs.get("input", kwargs.get("self", mat_a))
    mat_b = kwargs.get("mat2", mat_b)
    try:
        return grouped_mm_in_graph(mat_a, mat_b, offs, bias, out_dtype)
    except Exception as e:
        logger.debug(f"grouped_mm graph check failed, so the call breaks the graph: {e}")
        return False


_EXACT_REASON = (
    "The compiler TopK compares integers as fp32, and the device sort does not serve this "
    "integer shape."
)
_SORT_REASON = (
    f"The sorted dimension is longer than the Neuron limit of {SORT_SIZE_LIMIT}, or the integer "
    "keys do not stay exact. " + _EXACT_REASON
)
_TOPK_REASON = (
    f"The compiler TopK cannot keep k candidates of each {SORT_SIZE_LIMIT}-element chunk, or the "
    "integer keys do not stay exact. " + _EXACT_REASON
)
_GROUPED_MM_REASON = (
    "The ragged grouped_mm kernels do not take this call in a graph. They need dynamic NKI "
    "kernels, static shapes, no bias, the input dtype as out_dtype, and an expert weight "
    "that needs no in-graph transpose."
)


CONDITIONAL_TARGET_OPS: dict[Callable[..., Any], BlockedOp] = {
    torch.sort: BlockedOp("sort", _SORT_REASON, _sort_dim_supported),
    torch.argsort: BlockedOp("argsort", _SORT_REASON, _sort_dim_supported),
    torch.msort: BlockedOp("msort", _SORT_REASON, _msort_supported),
    torch.topk: BlockedOp("topk", _TOPK_REASON, _topk_k_supported),
    torch.median: BlockedOp("median", _EXACT_REASON, _median_supported),
    torch.nanmedian: BlockedOp("nanmedian", _EXACT_REASON, _median_supported),
    torch.kthvalue: BlockedOp("kthvalue", _EXACT_REASON, _kthvalue_supported),
}
if use_dynamic_nki_kernels():
    CONDITIONAL_TARGET_OPS[torch.nn.functional.grouped_mm] = BlockedOp(
        "grouped_mm", _GROUPED_MM_REASON, _grouped_mm_supported
    )
    CONDITIONAL_TARGET_OPS[torch._grouped_mm] = BlockedOp(
        "_grouped_mm", _GROUPED_MM_REASON, _grouped_mm_supported
    )


# The ragged and the tiled grouped_mm kernels lower grouped_mm in the graph.
UNCONDITIONAL_TARGET_OPS: dict[Callable[..., Any], BlockedOp] = (
    {}
    if use_dynamic_nki_kernels() or use_tiled_grouped_mm_kernels()
    else {
        torch.nn.functional.grouped_mm: BlockedOp("grouped_mm", _GROUPED_MM_REASON),
        torch._grouped_mm: BlockedOp("_grouped_mm", _GROUPED_MM_REASON),
    }
)


def _collect_default_targets() -> tuple[frozenset[Any], frozenset[str]]:
    """Collect the full block list.

    A missing or changed dependency must degrade to "no full block list" instead
    of a failed ``import torch_neuronx``.
    """
    try:
        return collect_unsupported_ops()
    except Exception as e:
        logger.warning(
            f"Could not collect the Neuron graph-break block list; an op with no "
            f"Neuron lowering may reach the backend. Error: {e}"
        )
        return frozenset(), frozenset()


DEFAULT_TARGET_OPS, DEFAULT_TARGET_METHODS = _collect_default_targets()


def _build_registry() -> tuple[dict[Any, BlockedOp], dict[str, BlockedOp]]:
    """Merge both block lists into a by-callable and a by-method-name lookup."""
    by_fn: dict[Any, BlockedOp] = {
        fn: BlockedOp(getattr(fn, "__name__", str(fn)), _NO_LOWERING) for fn in DEFAULT_TARGET_OPS
    }
    by_method: dict[str, BlockedOp] = {
        name: BlockedOp(name, _NO_LOWERING) for name in DEFAULT_TARGET_METHODS
    }
    # A conditional entry wins, so a limit is never masked by an unconditional break.
    by_fn.update(CONDITIONAL_TARGET_OPS)
    by_method.update({op.name: op for op in CONDITIONAL_TARGET_OPS.values()})
    by_fn.update(UNCONDITIONAL_TARGET_OPS)
    by_method.update({op.name: op for op in UNCONDITIONAL_TARGET_OPS.values()})
    return by_fn, by_method


_BY_FN, _BY_METHOD = _build_registry()


def _build_contract_routes() -> tuple[dict[Any, tuple], dict[str, tuple]]:
    """Index the op-contract FALLBACK routes by callable and by method name."""
    from torch_neuronx.neuron_dynamo_backend.op_contract import fallback_contracts

    by_fn: dict[Any, tuple] = {}
    by_method: dict[str, tuple] = {}
    for c in fallback_contracts():
        for fn in c.callables:
            by_fn[fn] = (*by_fn.get(fn, ()), c)
        for name in c.methods:
            by_method[name] = (*by_method.get(name, ()), c)
    return by_fn, by_method


_CONTRACT_BY_FN, _CONTRACT_BY_METHOD = _build_contract_routes()

_detection_warned = False


def _is_neuron_compile(tx: Any = None) -> bool:
    global _detection_warned
    try:
        if tx is None:
            import torch._dynamo.symbolic_convert as _sc

            tx = _sc.InstructionTranslator.current_tx()
        compiler_fn = tx.output.compiler_fn
    except Exception as e:
        if not _detection_warned:
            logger.warning(
                f"Neuron backend detection failed; a blocked op may lower to Neuron. Error: {e}"
            )
            _detection_warned = True
        return False
    if getattr(compiler_fn, "compiler_name", None) == "neuron":
        return True
    # A backend passed as a callable is named after its function, so check where it is defined.
    orig = getattr(compiler_fn, "_torchdynamo_orig_backend", None)
    fn = getattr(orig, "compiler_fn", orig)
    return getattr(fn, "__module__", None) == "torch_neuronx.neuron_dynamo_backend.backend"


def _resolve(var: Any) -> Any:
    """Resolve a Dynamo ``VariableTracker`` to a fake tensor or to a constant.

    Returns None when neither is available.
    """
    proxy = getattr(var, "proxy", None)
    if proxy is not None:
        example = proxy.node.meta.get("example_value")
        if example is not None:
            return example
    try:
        if var.is_python_constant():
            return var.as_python_constant()
    except Exception:
        pass
    return None


def _should_break(op: BlockedOp, args: list[Any], kwargs: dict[str, Any]) -> bool:
    """True when this call must leave the graph.

    An op with no predicate always breaks. A predicate that cannot judge the
    call reports supported, so an unexpected signature never breaks a graph that
    Neuron can serve.
    """
    if op.supported is None:
        return True
    try:
        return not op.supported(
            *(_resolve(arg) for arg in args),
            **{name: _resolve(value) for name, value in kwargs.items()},
        )
    except Exception as e:
        logger.debug(f"Neuron graph-break check skipped for {op.name}: {e}")
        return False


def _graph_break(op_name: str, reason: str) -> None:
    """Force a Dynamo graph break at the current instruction."""
    unimplemented(
        gb_type="Op not supported by the Neuron backend",
        context=f"{op_name}: {reason}",
        explanation=f"The Neuron backend cannot lower this call to {op_name}. {reason}",
        hints=["This op runs in eager mode. The rest of the function still compiles."],
    )


def _route_applies(route: Any, args: list[Any], kwargs: dict[str, Any]) -> bool:
    """True when the route sends this call to eager. A predicate that raises keeps the call."""
    if route.break_when is None:
        return True
    try:
        return bool(
            route.break_when(
                *(_resolve(arg) for arg in args),
                **{name: _resolve(value) for name, value in kwargs.items()},
            )
        )
    except Exception as e:
        logger.debug(f"Neuron op-contract check skipped for {route.name}: {e}")
        return False


def _route_reason(route: Any) -> str:
    return f"The op contract routes {route.name} to eager. See op_contract.py."


def _breaks_allowed(tx: Any) -> bool:
    """True when the frame can take a graph break (``fullgraph=False``)."""
    return not (getattr(tx, "one_graph", False) or getattr(tx, "error_on_graph_break", False))


def _contract_break(call: str, reason: str) -> None:
    """Break the graph for a contract route, so that the call runs in eager mode."""
    unimplemented(
        gb_type="Neuron compile differs from eager",
        context=f"{call}: {reason}",
        explanation=f"{call} runs in eager mode to give the eager result. {reason}",
        hints=["The rest of the function still compiles."],
    )


def _fullgraph_error(call: str, reason: str) -> None:
    """Raise ``Unsupported`` for a call that must run in eager mode under ``fullgraph=True``."""
    unimplemented(
        gb_type="Neuron compile differs from eager",
        context=f"{call}: {reason}",
        explanation=(
            f"fullgraph=True allows no graph break, but {call} must run in eager mode "
            f"for this input. {reason}"
        ),
        hints=["Use fullgraph=False. Then this call runs in eager mode and the rest compiles."],
    )


def _warn_once(tx: Any, call: str, reason: str) -> None:
    """Warn that fullgraph keeps the call in the graph, once per call and call site in a trace."""
    from torch._guards import CompileContext

    compile_id = CompileContext.current_compile_id()
    code = getattr(tx, "f_code", None)
    site = (getattr(code, "co_filename", "?"), getattr(tx, "lineno", None))
    # De-duplicate within one trace only (the OutputGraph is per trace); every new
    # compile, including after torch._dynamo.reset(), warns again.
    seen = getattr(tx, "output", None)
    warned = getattr(seen, "_neuron_fullgraph_warned", None)
    if warned is None:
        warned = set()
        with contextlib.suppress(AttributeError):
            seen._neuron_fullgraph_warned = warned
    key = (call, site)
    if key in warned:
        return
    warned.add(key)
    msg = (
        f"fullgraph=True keeps {call} in the Neuron graph (compile {compile_id}, "
        f"{site[0]}:{site[1]}); the result can differ from eager. {reason} "
        "Use fullgraph=False to get the eager result."
    )
    logger.debug(msg)
    warnings.warn_explicit(msg, UserWarning, site[0], site[1] or 0)


def _check_routes(tx: Any, call: str, routes: tuple, args: list[Any], kwargs: dict) -> None:
    """Apply the contract routes to one call: break, raise, warn, or keep it in the graph.

    Normal mode: the first matching route breaks the graph. ``fullgraph=True``: any
    matching ``RAISE`` route raises; if every match is ``WARN``, the call keeps its
    in-graph lowering and warns.
    """
    from torch_neuronx.neuron_dynamo_backend.op_contract import FullGraph

    hits = [r for r in routes if _route_applies(r, args, kwargs)]
    if not hits:
        return
    if _breaks_allowed(tx):
        _contract_break(call, _route_reason(hits[0]))
    raising = [r for r in hits if r.fullgraph is FullGraph.RAISE]
    if raising:
        _fullgraph_error(call, _route_reason(raising[0]))
    _warn_once(tx, call, _route_reason(hits[0]))


_patch_applied = False


def _apply_dynamo_graph_break_patch():
    """Install the three Dynamo hooks. A second call does nothing."""
    global _patch_applied
    if _patch_applied:
        return
    _patch_applied = True

    _orig_call_function = _torch_variables.TorchInGraphFunctionVariable.call_function
    _orig_call_method = _tensor_variables.TensorVariable.call_method
    _orig_lookup = _trace_rules.lookup

    def _patched_call_function(self, tx, args, kwargs):
        op = _BY_FN.get(self.value)
        if op is not None and _is_neuron_compile(tx) and _should_break(op, list(args), kwargs):
            _graph_break(f"torch.{op.name}", op.reason)
        routes = _CONTRACT_BY_FN.get(self.value)
        if routes and _is_neuron_compile(tx):
            name = getattr(self.value, "__name__", routes[0].name)
            _check_routes(tx, f"torch.{name}", routes, list(args), kwargs)
        return _orig_call_function(self, tx, args, kwargs)

    def _patched_call_method(self, tx, name, args, kwargs):
        op = _BY_METHOD.get(name)
        if op is not None and _is_neuron_compile(tx) and _should_break(op, [self, *args], kwargs):
            _graph_break(f"Tensor.{name}", op.reason)
        routes = _CONTRACT_BY_METHOD.get(name)
        if routes and _is_neuron_compile(tx):
            _check_routes(tx, f"Tensor.{name}", routes, [self, *args], kwargs)
        return _orig_call_method(self, tx, name, args, kwargs)

    def _patched_lookup(obj):
        op = UNCONDITIONAL_TARGET_OPS.get(obj)
        if op is not None and _is_neuron_compile():
            return SkipFunctionVariable
        return _orig_lookup(obj)

    _torch_variables.TorchInGraphFunctionVariable.call_function = _patched_call_function
    _tensor_variables.TensorVariable.call_method = _patched_call_method
    _trace_rules.lookup = _patched_lookup

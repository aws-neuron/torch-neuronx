"""NeuronOpInfo — extends PyTorch OpInfo with an op-specific shape registry.

Design:
- The shape registry is the primary source of inputs.
- `_schema_make_sample` reads the op schema to build a SampleInput from a
  `{arg_name: shape_or_spec}` dict, so JSON-loaded shapes work for any op
  without per-op code.
- PyTorch's op_db is a secondary fallback for base/`.default`/out overloads.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterable
from math import prod
from typing import ClassVar

import torch
from torch.testing._internal.opinfo.core import OpInfo, SampleInput, _dispatch_dtypes

# Default length for ``Tensor[]`` / ``List[Tensor]`` args when the registry
# entry provides a single shape tuple rather than an explicit list-of-specs.
# Defined BEFORE the shape-registry import so neuron_shape_defaults_generated
# (imported transitively from neuron_shape_registry at module load) can
# reference it without a circular import.
TENSOR_LIST_DEFAULT_COUNT = 15

from .correctness import case_seed, seeded  # noqa: E402
from .neuron_shape_registry import (  # noqa: E402
    BUILTIN_SOURCE,
    SHAPE_REGISTRY,
    max_tensor_elems,
)

logger = logging.getLogger(__name__)


# Stub handed to OpInfo when the real op can't be resolved; never invoked
# because we override `sample_inputs_func`.
def _noop(*_args, **_kwargs):
    return None


_DTYPE_MAP = {
    "long": torch.long,
    "int64": torch.long,
    "int": torch.int32,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
    "double": torch.float64,
    "float64": torch.float64,
    "float": None,  # sentinel: use caller's default dtype
    "float32": None,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "float8_e8m0fnu": torch.float8_e8m0fnu,
}


# dtype names in _DTYPE_MAP that denote an integer domain.
_INTEGER_DTYPE_NAMES = frozenset(
    {"long", "int64", "int", "int32", "int16", "int8", "uint8", "bool"}
)


def _entry_is_integer_domain(arg_shapes: dict) -> bool:
    """Return True when every tensor arg in the entry has an integer dtype.

    A compiler cache key does not record a Scalar operand value, so the
    registry fills a type-based placeholder (float ``0.0``). That float is
    wrong for an integer op: an int tensor compared to, shifted by, or filled
    with a float scalar promotes to float and leaves the native integer path
    (eager bounces to CPU; compile rejects a float bitwise shift). Detect such
    an entry so the sample builder can coerce the placeholder back to int.
    """
    saw_tensor = False
    for val in arg_shapes.values():
        specs = val if isinstance(val, list) else [val]
        for spec in specs:
            if isinstance(spec, dict) and "shape" in spec:
                saw_tensor = True
                if spec.get("dtype", "float") not in _INTEGER_DTYPE_NAMES:
                    return False
            elif isinstance(spec, tuple | list) and spec and isinstance(spec[0], int):
                # A bare shape builds a tensor with the caller's default (float) dtype.
                return False
    return saw_tensor


def _resolve_op(op_name: str):
    clean = op_name.replace("aten::", "")
    parts = clean.split(".", 1)
    base, overload = parts[0], (parts[1] if len(parts) > 1 else "default")
    pkt = getattr(torch.ops.aten, base, None)
    if pkt is None:
        return None
    return getattr(pkt, overload, None) or getattr(pkt, "default", None)


def _is_out_variant(schema) -> bool:
    """Schema has at least one writable kwarg alias (e.g. `out=`)."""
    return any(
        a.kwarg_only and getattr(getattr(a, "alias_info", None), "is_write", False)
        for a in schema.arguments
    )


def _tensor_from_spec(spec, device, default_dtype):
    """Build a tensor from a shape tuple/list or a dict spec.

    Supported dict keys:
      shape (required), dtype, low, high, sigmoid, log_softmax, names, sorted,
      starts_at, ends_at, expand, distinct, distinct_dims, multiple_of.

    ``log_softmax`` (a dim) replaces the float tensor by its log_softmax along that dim.

    When ``names`` is provided (tuple of strings matching ``len(shape)``),
    the tensor is tagged with those names via ``refine_names`` so it can be
    passed to ``.dimname`` / ``.names_out`` schema variants that require
    named-tensor inputs.

    When ``sorted`` is True, the tensor values are sorted in ascending order.
    When ``starts_at`` is set, the first element is forced to that value.
    When ``ends_at`` is set, the last element is forced to that value.
    These are useful for ops like embedding_bag that require monotonically
    increasing offsets starting at 0, and for the varlen attention cu_seq
    offsets, which also end at the total token count.

    When ``expand`` is provided, the tensor built from ``shape`` is broadcast
    (via ``.expand``) to the ``expand`` size, producing zero-stride dims. Used
    by ``aten::scatter_add_``: its index must broadcast a 1-D ``(n,)`` row
    index to ``(n, H)`` with ``stride(1)==0`` so the static NKI scatter_add
    routes to its fast kernel (a materialized contiguous ``(n, H)`` index
    falls back to the slow GP-SIMD path). ``allocate_to_device`` re-applies the
    broadcast on the target device so the zero stride survives the move.
    """
    if isinstance(spec, dict):
        shape = tuple(spec["shape"])
        dt = _DTYPE_MAP.get(spec.get("dtype", "float"))
        dt = dt if dt is not None else default_dtype
        if dt in (torch.long, torch.int32, torch.int16, torch.int8, torch.uint8):
            if spec.get("distinct"):
                # Draw each index only once. A repeated index makes an overwrite undefined
                # and makes the order of an accumulate unknown.
                low, high = spec.get("low", 0), spec.get("high", 4)
                dims = spec.get("distinct_dims")
                if dims is None:
                    n = int(prod(shape))
                    t = (low + torch.randperm(high - low, device=device)[:n]).to(dt).reshape(shape)
                else:
                    dims = [d % len(shape) for d in dims]
                    rest = [s for d, s in enumerate(shape) if d not in dims]
                    n = int(prod(shape[d] for d in dims))
                    perm = torch.rand((high - low, *rest), device=device).argsort(dim=0)[:n]
                    t = (low + perm).reshape(*(shape[d] for d in dims), *rest)
                    t = t.movedim(list(range(len(dims))), dims).to(dt)
            else:
                t = torch.randint(
                    spec.get("low", 0), spec.get("high", 4), shape, device=device, dtype=dt
                )
            mul = spec.get("multiple_of")
            if mul:
                t = t * mul
        elif dt is torch.bool:
            t = torch.randint(0, 2, shape, device=device, dtype=torch.bool)
        elif dt in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e8m0fnu):
            # No randn for 8-bit floats. An e8m0 scale takes |x| so that it is finite.
            t = torch.randn(shape, device=device).abs().to(dt)
        else:
            t = torch.randn(shape, device=device, dtype=dt)
            if spec.get("sigmoid"):
                t = t.sigmoid()
            if "log_softmax" in spec:
                t = t.log_softmax(spec["log_softmax"])
        if spec.get("sorted"):
            t = t.sort().values
        if "starts_at" in spec:
            t[0] = spec["starts_at"]
        if "ends_at" in spec:
            t[-1] = spec["ends_at"]
        names = spec.get("names")
        if names:
            t = t.refine_names(*names)
        expand = spec.get("expand")
        if expand is not None:
            # Insert trailing singleton dims to match the expand rank, then
            # broadcast — e.g. (n,) -> (n, 1) -> (n, H) with stride(1)==0.
            while t.dim() < len(expand):
                t = t.unsqueeze(-1)
            t = t.expand(*expand)
        return t
    return torch.randn(tuple(spec), device=device, dtype=default_dtype)


# Default length for `Tensor[]` / `List[Tensor]` args when the registry entry
# provides a single shape tuple rather than an explicit list-of-specs. Foreach
# ops and any co-varying list-typed args (e.g. ``scalars``) in the same entry
# must have a matching element count — see neuron_shape_defaults_generated.py.


def _tensor_list_from_spec(raw, device, default_dtype, count_default=TENSOR_LIST_DEFAULT_COUNT):
    """Build a list of tensors from a shape, a list of shape-dicts, a list of
    shape-tuples, or a passthrough."""
    if isinstance(raw, tuple | list) and raw and isinstance(raw[0], int):
        # Single shape tuple → count_default identical tensors
        return [torch.randn(*raw, device=device, dtype=default_dtype) for _ in range(count_default)]
    if isinstance(raw, list | tuple) and raw and isinstance(raw[0], dict):
        # List of shape-dicts → one tensor per dict
        return [_tensor_from_spec(d, device, default_dtype) for d in raw]
    if isinstance(raw, list | tuple) and raw and isinstance(raw[0], tuple | list):
        # List of shape tuples → one tensor per shape. Each element must be
        # a tuple/list of ints (explicit shapes).
        return [torch.randn(tuple(s), device=device, dtype=default_dtype) for s in raw]
    return raw


def _build_value(type_str, raw, device, dtype):
    if (
        "Tensor[]" in type_str
        or "Tensor?[]" in type_str
        or "List[Tensor]" in type_str
        or "List[Optional[Tensor]]" in type_str
    ):
        return _tensor_list_from_spec(raw, device, dtype)
    if "Tensor" in type_str:
        if raw is None:
            return None
        if isinstance(raw, tuple | list) and (not raw or isinstance(raw[0], int)):
            return torch.randn(tuple(raw), device=device, dtype=dtype)
        if isinstance(raw, dict):
            return _tensor_from_spec(raw, device, dtype)
        return raw
    if isinstance(raw, tuple):
        return list(raw)
    # Convert dtype strings (e.g., "bfloat16") to torch.dtype objects
    if isinstance(raw, str):
        attr = getattr(torch, raw, None)
        if isinstance(attr, torch.dtype):
            return attr
    return raw


def _schema_positional_index(schema, name) -> int:
    """Positional index of ``name`` among the schema's positional args, or a
    large sentinel if ``name`` is kwarg-only / absent."""
    idx = 0
    for a in schema.arguments:
        if a.kwarg_only:
            continue
        if a.name == name:
            return idx
        idx += 1
    return 1 << 30


def _schema_positional_bounds(schema) -> tuple[int, int]:
    """(min_required, max_accepted) positional-arg counts for schema."""
    positional = [a for a in schema.arguments if not a.kwarg_only]
    required = sum(1 for a in positional if not a.has_default_value())
    return required, len(positional)


def _arg_default(arg, type_str, dtype=None):
    """Return default value for a missing positional arg, or raise KeyError to bail."""
    if arg.has_default_value():
        return arg.default_value
    if "?" in type_str or "Optional" in type_str:
        return None
    # ``out_dtype`` is a required ScalarType positional on the *.dtype_out
    # matmul overloads (mm/bmm/addmm/baddbmm.dtype_out).
    if arg.name == "out_dtype" and dtype is not None:
        return dtype
    # Required ``dim`` on reduction ``.out``/dtype-out overloads (norm.out, ...)
    if arg.name == "dim" and "str" not in type_str:
        return [0] if ("[]" in type_str or "List" in type_str) else 0
    # Required ``keepdim`` bool flag with no schema default.
    if arg.name == "keepdim" and type_str == "bool":
        return False
    raise KeyError(arg.name)


def _schema_make_sample(op, arg_shapes, device, dtype):
    """Build SampleInput from arg_shapes dict + op schema for arg ordering.

    Returns None if a required positional arg is missing from the registry entry.
    """
    schema = getattr(op, "_schema", None)
    if schema is None:
        return None

    integer_domain = _entry_is_integer_domain(arg_shapes)

    positional, kwargs = [], {}
    for arg in schema.arguments:
        type_str = str(arg.type)
        if arg.name in arg_shapes:
            raw = arg_shapes[arg.name]
            # Repair a lost Scalar capture: an integer-domain op must get an int
            # scalar, not the registry's float placeholder (see
            # _entry_is_integer_domain).
            if (
                integer_domain
                and type_str in ("Scalar", "number")
                and isinstance(raw, float)
                and raw.is_integer()
            ):
                raw = int(raw)
            val = _build_value(type_str, raw, device, dtype)
        elif arg.kwarg_only:
            # Kwarg-only args not in the entry. If the schema has a default,
            # skip and PyTorch uses it. Otherwise, if the type is Optional or
            # has "?" (e.g. Generator?, str[]?) AND is not a write-alias, pass
            # None explicitly — some ops (aten::rand.generator_out,
            # aten::normal.out, etc.) require the kwarg even though it's
            # Optional. Write-alias kwargs are filled later by _with_out_kwargs.
            if arg.has_default_value():
                continue
            if ("?" in type_str or "Optional" in type_str) and not getattr(
                getattr(arg, "alias_info", None), "is_write", False
            ):
                kwargs[arg.name] = None
            continue
        else:
            try:
                val = _arg_default(arg, type_str, dtype)
            except KeyError:
                return None
        if arg.kwarg_only:
            kwargs[arg.name] = val
        else:
            positional.append(val)

    if not positional:
        return None

    return SampleInput(positional[0], args=tuple(positional[1:]), kwargs=kwargs)


def _is_out_schema(schema) -> bool:
    """True if any argument is a write alias, positional (rrelu_with_noise) or kwarg-only."""
    return any(getattr(getattr(a, "alias_info", None), "is_write", False) for a in schema.arguments)


def _is_placeholder_out(val) -> bool:
    """True if ``val`` is a placeholder out buffer (a 0-element tensor, or a
    list of them) rather than a correctly-shaped one. Registry entries use a
    ``(0,)`` shape when the real out shape isn't known at authoring time."""
    if isinstance(val, torch.Tensor):
        return val.numel() == 0
    if isinstance(val, list | tuple):
        return bool(val) and all(isinstance(t, torch.Tensor) and t.numel() == 0 for t in val)
    return False


def _functional_probe_candidates(op, n_positional: int):
    """Functional (non-out) overloads of ``op``'s packet, best-match first."""
    schema = getattr(op, "_schema", None)
    if schema is None:
        return []
    base_name = schema.name.split("::")[-1]
    pkt = getattr(torch.ops.aten, base_name, None)
    if pkt is None:
        return []

    candidates = []
    for overload in pkt.overloads():
        cand = getattr(pkt, overload)
        cand_schema = getattr(cand, "_schema", None)
        # Keep a functional op that writes a positional buffer (rrelu_with_noise
        # writes `noise`). Only a kwarg-only write alias marks an out variant.
        if cand_schema is None or _is_out_variant(cand_schema):
            continue
        positional = [a for a in cand_schema.arguments if not a.kwarg_only]
        required = [a for a in positional if not a.has_default_value()]
        arity_ok = len(required) <= n_positional <= len(positional)
        candidates.append((arity_ok, cand))
    # Stable sort: arity-matching overloads first, original packet order within.
    candidates.sort(key=lambda c: not c[0])
    return [cand for _, cand in candidates]


def _probe_device() -> str | None:
    """Name of the registered PrivateUse1 device (``neuron``), or None if no backend renamed it."""
    name = torch._C._get_privateuse1_backend_name()
    return None if name == "privateuseone" else name


def _to_fake(value, device: str):
    """Fake copy of each tensor in ``value`` on ``device``. Call it inside a FakeTensorMode."""
    if isinstance(value, torch.Tensor):
        return torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=device)
    if isinstance(value, list | tuple):
        return type(value)(_to_fake(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _to_fake(v, device) for k, v in value.items()}
    return value


def _probe_out_specs(op, sample) -> list[tuple[torch.Size, torch.dtype] | None] | None:
    """Infer expected out-variant output shapes+dtypes via FakeTensorMode.

    Runs the op's functional overload inside FakeTensorMode so no real kernel
    executes and no tensor storage is allocated. This prevents sample building
    from triggering Neuron compilation as a side effect (e.g., when a
    composite op decomposes onto device-sensitive primitives).

    Probe on the device under test first. An output shape can depend on the
    device: in inference, batch norm returns an empty save_mean on CPU but a
    (C,) save_mean on other devices. If that probe fails, probe on CPU. Only
    the CPU probe can use the real fallback kernel of an op with no meta.

    Returns one ``(shape, dtype)`` per output tensor — a single-element list
    for ordinary ops and a multi-element list for multi-output ops. An
    undefined output (None, for example a convolution_backward output that
    output_mask turns off) gives a None entry.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    kw = {k: v for k, v in sample.kwargs.items() if k != "out"}
    schema = getattr(op, "_schema", None)

    # Non-out ops (or ops with no schema) probe directly.
    if schema is None or not _is_out_schema(schema):
        probe_ops = [op]
    else:
        # Out overload: probe via a functional sibling. Try arity-ordered
        # candidates and keep the first that dispatches under fake tensors.
        probe_ops = _functional_probe_candidates(op, 1 + len(sample.args)) or [op]

    args = (sample.input, *sample.args)
    probe_device = _probe_device()
    for device in (probe_device, None) if probe_device else (None,):
        for probe_op in probe_ops:
            try:
                with FakeTensorMode(
                    allow_non_fake_inputs=True, allow_fallback_kernels=device is None
                ):
                    if device is None:
                        out = probe_op(*args, **kw)
                    else:
                        out = probe_op(*_to_fake(args, device), **_to_fake(kw, device))
                if isinstance(out, torch.Tensor):
                    return [(out.shape, out.dtype)]
                if (
                    isinstance(out, tuple | list)
                    and out
                    and all(o is None or isinstance(o, torch.Tensor) for o in out)
                ):
                    return [None if o is None else (o.shape, o.dtype) for o in out]
            except Exception as e:
                logger.debug("out-probe failed for %s via %s on %s: %s", op, probe_op, device, e)
    return None


def _drop_trailing_defaults(schema, sample):
    """Remove each trailing positional arg that equals its schema default.

    The call is the same, because the dispatcher fills the default. Some out
    wrappers in torch._refs make an arg kwarg-only that the ATen schema makes
    positional (`alpha` on add.Scalar_out). A positional value then fails the
    fake-tensor trace with "Too many positional arguments".
    """
    positional = [a for a in schema.arguments if not a.kwarg_only]
    args = list(sample.args)
    while args and len(args) < len(positional):
        arg, val = positional[len(args)], args[-1]
        if not (arg.has_default_value() and _is_plain_default(val, arg.default_value)):
            break
        args.pop()
    if len(args) == len(sample.args):
        return sample
    return SampleInput(sample.input, args=tuple(args), kwargs=sample.kwargs)


def _is_plain_default(val, default) -> bool:
    """True if a non-tensor ``val`` equals ``default``. A bool matches only a bool.

    An int default matches an equal float value. A schema gives the Scalar default
    ``alpha=1`` as an int, but a sample for a float input gives ``1.0``.
    """
    if val is None or default is None:
        return val is default
    if not isinstance(val, bool | int | float | str):
        return False
    return isinstance(val, bool) == isinstance(default, bool) and val == default


def _shape_of(spec) -> list:
    """Shape list from a tuple/list or dict spec."""
    if isinstance(spec, dict):
        return list(spec.get("shape", []))
    if isinstance(spec, list | tuple):
        return list(spec)
    return []


def _platform_runs_scales(arg_shapes: dict) -> bool:
    """False for float8_e8m0fnu (MXFP8) scales on a platform without e8m0 support."""
    from torch_neuronx import utils

    scales = []
    for name in ("scale_a", "scale_b"):
        value = arg_shapes.get(name)
        scales.extend(value if isinstance(value, list | tuple) else [value])
    is_mx = any(isinstance(v, dict) and v.get("dtype") == "float8_e8m0fnu" for v in scales)
    return not is_mx or bool(utils.get_fp8_support(torch.float8_e8m0fnu))


def _has_index_into_size1(arg_shapes: dict) -> bool:
    """True if any indices[i] targets a size-1 dim of self (only 0 is valid)."""
    self_shape = _shape_of(arg_shapes.get("self"))
    indices = arg_shapes.get("indices")
    # NeuronShapeRegistry.register normalizes list values to tuples on ingest,
    # so accept either.
    if not isinstance(indices, list | tuple):
        return False
    return any(
        idx is not None and i < len(self_shape) and self_shape[i] == 1
        for i, idx in enumerate(indices)
    )


class NeuronOpInfo(OpInfo):
    """Extends OpInfo with the Neuron shape registry as primary input source.

    Input sources (in order):
      1. Shape registry entries (primary — extensible via CSV/JSON)
      2. PyTorch op_db sample_inputs_func (fallback for base/`.default`/out variants)
    """

    def __init__(
        self,
        name: str,
        *,
        op: Callable | None = None,
        op_name: str = "",
        op_group: str = "unknown",
        **kwargs,
    ):
        resolved = op if op is not None else _resolve_op(op_name or f"aten::{name}")
        self.op_resolved = resolved is not None
        self._resolved_op = resolved

        kwargs.pop("sample_inputs_func", None)
        self._pytorch_sample_inputs_func = kwargs.pop("_pytorch_sample_inputs_func", None)
        kwargs.setdefault("dtypes", _dispatch_dtypes({torch.float32, torch.bfloat16}))

        super().__init__(
            name,
            op=resolved or _noop,
            sample_inputs_func=self._sample_inputs,
            **kwargs,
        )

        self.op_name = op_name or f"aten::{name}"
        self.op_group = op_group

    # ── sample construction ──────────────────────────────────────────────────

    def make_sample(self, arg_shapes, device, dtype) -> SampleInput | None:
        """Build one SampleInput from an arg_shapes dict."""
        if self._resolved_op is None:
            return None
        return _schema_make_sample(self._resolved_op, arg_shapes, device, dtype)

    # Shapes like [1,16,8192,8192] (4 GB per tensor) trigger a native
    # SIGABRT inside libnrt during compilation or execution — likely due to
    # compiler-internal memory pressure or runtime scratch buffer overflow
    # at that scale (trn2 LNC=2 provides 24 GiB per logical core, but the
    # abort occurs before tensor allocation saturates HBM). Cap per-tensor
    # element count to a safe empirical limit: 512M elements x 4 bytes =
    # 2 GB per tensor keeps all tested shapes crash-free.
    _MAX_TENSOR_ELEMS = int(os.environ.get("NEURON_MAX_TENSOR_ELEMS", str(512 * 1024 * 1024)))

    # Ops that invoke the full neuronx-cc compiler per shape (convolutions,
    # attention, linear, fused optimizers) take 1-3 min per cold-compile.
    # With 10 shapes they can exceed the workload TTL. Cap these to 5
    # shapes so they complete within budget when parallelized across xdist
    # workers.
    _SLOW_COMPILE_OPS = frozenset(
        {
            "aten::convolution_backward",
            "aten::convolution_backward.out",
            "aten::_scaled_dot_product_fused_attention_overrideable",
            "aten::_scaled_dot_product_fused_attention_overrideable_backward",
            "aten::linear",
            "aten::linear_backward",
            "aten::embedding_dense_backward",
            "aten::embedding_dense_backward.out",
            "aten::cross_entropy_loss",
            "aten::_fused_adamw_",
        }
    )
    _SLOW_COMPILE_MAX_SHAPES = 5

    # Per-op predicates that drop model-traced entries whose random-fill would
    # violate a value-level constraint (alignment, bounds, sum). Keyed by base
    # op name so one entry covers all overloads. Builtin defaults encode the
    # required metadata and pass unchanged, unless the platform cannot run them.
    _ENTRY_VALIDATORS: ClassVar[dict[str, Callable[[dict], bool]]] = {
        # offs must be sorted + multiple of 128 (NKI tile alignment).
        "_grouped_mm": lambda s: not (
            isinstance(s.get("offs"), dict) and "multiple_of" not in s["offs"]
        ),
        # index into a size-1 dim: only value 0 is valid.
        "index": lambda s: not _has_index_into_size1(s),
        # output_size must equal sum(repeats); random repeats rarely match.
        "repeat_interleave": lambda s: (
            s.get("output_size") is None
            or not isinstance(s.get("repeats"), dict)
            or "low" in s["repeats"]
        ),
        # MXFP8 needs Trn3.
        "_scaled_mm": _platform_runs_scales,
        "_scaled_mm_v2": _platform_runs_scales,
    }

    @classmethod
    def _entry_is_valid(cls, op_name: str, arg_shapes: dict) -> bool:
        """Drop entries that violate op-specific preconditions or that the platform cannot run."""
        base = op_name.replace("aten::", "").split(".")[0]
        validator = cls._ENTRY_VALIDATORS.get(base)
        return validator(arg_shapes) if validator else True

    def _registry_entries(self) -> list:
        """Registry entries for this op. Propagation at registry-load time
        (see NeuronShapeRegistry.propagate_to_compatible_overloads) already
        covered schema-compatible ``.out`` / ``.default`` overloads, so no
        name-based runtime fallbacks are needed here.

        Caps the vended list to the top-N entries, where N comes from the
        ``NEURON_MAX_SHAPES_PER_OP`` env var (default ``DEFAULT_MAX_SHAPES_PER_OP``).
        Set by conftest from the ``--max-shapes-per-op`` CLI option. Model-traced registries
        generated from compile-cache keys can carry 500-1000 entries per op
        with tensors up to multiple GB, which turns a single op's coverage
        run into a multi-hour cold-compile sweep and can OOM HBM on the
        largest shapes. The cap keeps model-traced shapes before builtin
        defaults, then the largest tensors first, so a real model shape is
        never dropped in favor of a builtin default. A non-positive value
        disables the cap.

        ``NEURON_TRACED_MODEL`` (``--traced-model``) restricts the vended list to
        one model's traced shapes. Without it, a run pointed at a model registry
        still sees that op's ``builtin`` defaults.
        """
        # ``NEURON_TRACED_MODEL`` (``--traced-model``) narrows to one model's traced shapes.
        entries = SHAPE_REGISTRY.get(
            self.op_name, model=os.environ.get("NEURON_TRACED_MODEL") or None
        )
        if entries and os.environ.get("NEURON_MODEL_SHAPES_ONLY"):
            entries = [e for e in entries if any(s != BUILTIN_SOURCE for s in e.sources)]

        # Drop entries whose largest tensor exceeds a single NeuronCore's
        # usable HBM. Without this, shapes like [1,16,8192,8192] (4 GB per
        # tensor) get selected by the top-N sort below and SIGABRT the xdist
        # worker when libnrt can't allocate device memory.
        if entries:
            entries = [
                e
                for e in entries
                if max_tensor_elems(e.arg_shapes, self.op_name) <= self._MAX_TENSOR_ELEMS
            ]

        # Drop entries that violate op-specific value-level preconditions
        # (alignment, bounds, consistency) that the cache-key parser cannot
        # capture — only shapes/dtypes are recorded, not tensor values.
        if entries:
            entries = [e for e in entries if self._entry_is_valid(self.op_name, e.arg_shapes)]

        from .common import DEFAULT_MAX_SHAPES_PER_OP

        max_per_op = int(os.environ.get("NEURON_MAX_SHAPES_PER_OP", DEFAULT_MAX_SHAPES_PER_OP))
        if self.op_name in self._SLOW_COMPILE_OPS:
            max_per_op = min(max_per_op, self._SLOW_COMPILE_MAX_SHAPES)
        # max_per_op <= 0 disables the cap: select ALL shapes registered for this op (no top-N
        # truncation). max_per_op > 0 keeps the N top entries: model-traced shapes rank before
        # builtin defaults, then the largest tensors first.
        if max_per_op > 0 and len(entries) > max_per_op:
            entries = sorted(
                entries,
                key=lambda e: (
                    any(s != BUILTIN_SOURCE for s in e.sources),
                    max_tensor_elems(e.arg_shapes, self.op_name),
                ),
                reverse=True,
            )[:max_per_op]
        return entries

    def _registry_samples(self, device, dtype) -> Iterable[SampleInput]:
        for config in self._registry_entries():
            try:
                # Seed each entry from its own key, so a change of the shape budget
                # does not change the values of the other samples.
                with seeded(case_seed(self.op_name, config.shapes_key)):
                    sample = self.make_sample(config.arg_shapes, device, dtype)
            except Exception as e:
                logger.debug("%s: sample build failed: %s", self.op_name, e)
                continue
            if sample is not None and (sample := self._with_out_kwargs(sample)) is not None:
                yield sample

    def _opdb_samples(self, op_info, device, dtype, requires_grad, **kwargs):
        if self._pytorch_sample_inputs_func is None or not self.op_resolved:
            return
        schema = getattr(self._resolved_op, "_schema", None)
        overload = self.op_name.split(".", 1)[1] if "." in self.op_name else ""
        is_base = not overload or overload == "default"
        if not (is_base or (schema is not None and _is_out_variant(schema))):
            return
        # Schema arg names the target op will accept — used to filter kwargs
        # coming from the functional variant's opdb sample_inputs_func. Factory
        # `.out` overloads (aten::arange.out, aten::full.out, aten::randn.out,
        # ...) don't accept dtype/layout/device/pin_memory/memory_format/names
        # kwargs that opdb includes for the functional variant. Dropping those
        # prevents spurious "expected at most N args but received M" errors
        # that were surfacing as false-positive `status=supported` rows.
        schema_arg_names = {a.name for a in schema.arguments} if schema is not None else None
        # Required args the target overload declares but the functional opdb
        # sample omits (no schema default, not Optional, not the write-alias
        # `out`). Synthesized by name via `_arg_default` so the opdb sample
        # matches the overload — e.g. ``out_dtype`` on *.dtype_out, ``dim``/
        # ``keepdim`` on reduction .out/dtype-out. A positional arg passed as a
        # kwarg is accepted by the ATen dispatcher.
        synth_required = []
        if schema is not None:
            for a in schema.arguments:
                ts = str(a.type)
                if a.has_default_value() or "?" in ts or "Optional" in ts:
                    continue
                if getattr(getattr(a, "alias_info", None), "is_write", False):
                    continue  # `out` filled by _with_out_kwargs
                # KeyError = tensor/self args etc. — nothing to synthesize.
                with contextlib.suppress(KeyError):
                    synth_required.append((a.name, _arg_default(a, ts, dtype)))
        # Positional-arity window of the overload bound to this op row. The
        # functional opdb sample_inputs_func emits samples for every functional
        # shape of the base op (e.g. eye(n) AND eye(n, m));
        pos_max = _schema_positional_bounds(schema)[1] if schema is not None else None
        # The op_db samples share one generator, so seed it once for the op.
        torch.random.default_generator.manual_seed(case_seed(self.op_name))
        try:
            for sample in self._pytorch_sample_inputs_func(
                op_info, device, dtype, requires_grad, **kwargs
            ):
                if pos_max is not None and (1 + len(sample.args)) > pos_max:
                    continue
                if schema_arg_names is not None and sample.kwargs:
                    filtered = {k: v for k, v in sample.kwargs.items() if k in schema_arg_names}
                    if len(filtered) != len(sample.kwargs):
                        sample = SampleInput(sample.input, args=sample.args, kwargs=filtered)
                if synth_required and schema is not None:
                    n_pos = 1 + len(sample.args)
                    missing = {
                        nm: v
                        for nm, v in synth_required
                        if nm not in sample.kwargs and _schema_positional_index(schema, nm) >= n_pos
                    }
                    if missing:
                        sample = SampleInput(
                            sample.input, args=sample.args, kwargs={**sample.kwargs, **missing}
                        )
                if (sample := self._with_out_kwargs(sample)) is not None:
                    yield sample
        except Exception as e:
            logger.debug("%s: opdb fallback failed: %s", self.op_name, e)

    def _sample_inputs(self, op_info, device, dtype, requires_grad, **kwargs):
        """Yield samples in priority order:

        1. Shape registry (exact op_name match, or base name for .default)
        2. PyTorch op_db (only for base, .default, and .out overloads)
        3. If neither yields anything, the test marks the op as pending_registry.
        """
        yielded = False
        for s in self._registry_samples(device, dtype):
            yielded = True
            yield s
        if not yielded:
            yield from self._opdb_samples(op_info, device, dtype, requires_grad, **kwargs)

    def _with_out_kwargs(self, sample: SampleInput) -> SampleInput | None:
        """Return a new SampleInput with writable alias kwargs populated when missing.

        Uses a functional probe to learn expected shape/dtype instead of string heuristics.

        Registry entries sometimes carry a placeholder out value (a 0-element
        ``(0,)`` tensor) when the true out shape isn't known at authoring time.
        Treat such placeholders the same as a missing kwarg so the FakeTensor
        probe re-derives the correct shape. For data-dependent ops
        (``masked_select.out``, ``nonzero.out``, ...) the probe raises and returns
        None, so the placeholder is left untouched — exactly as before.

        Returns None when no out tensor can express the sample (an undefined
        output, see _probe_out_specs).
        """
        if self._resolved_op is None:
            return sample
        schema = getattr(self._resolved_op, "_schema", None)
        if schema is None:
            return sample
        if _is_out_variant(schema):
            sample = _drop_trailing_defaults(schema, sample)

        all_write = [
            a
            for a in schema.arguments
            if a.kwarg_only and getattr(getattr(a, "alias_info", None), "is_write", False)
        ]
        missing_write = [
            a
            for a in all_write
            if a.name not in sample.kwargs or _is_placeholder_out(sample.kwargs[a.name])
        ]
        if not missing_write:
            return sample

        # Probe against a copy with all out values dropped, so the functional
        # probe sees a clean call and no stale (0,) buffer leaks in.
        # Keep the original sample for the fallback paths below — if the probe
        # can't derive a shape (e.g. data-dependent ops), the original (with its
        # placeholder) is returned unchanged, exactly as before this change.
        write_names = {a.name for a in all_write}
        probe_sample = SampleInput(
            sample.input,
            args=sample.args,
            kwargs={k: v for k, v in sample.kwargs.items() if k not in write_names},
        )

        specs = _probe_out_specs(self._resolved_op, probe_sample)
        if specs is None:
            return sample

        single_tensor_list = len(all_write) == 1 and (
            "Tensor[]" in str(all_write[0].type) or "List[Tensor]" in str(all_write[0].type)
        )
        if not single_tensor_list and len(specs) < len(all_write):
            return sample

        extra = {}
        for arg in missing_write:
            # Output i of the functional op fills out arg i. The registry entry
            # can already give some of the out args.
            i = all_write.index(arg)
            type_str = str(arg.type)
            # Match both C++ schema style ("Tensor[]") and Python-style
            # ("List[Tensor]") — torch returns the latter for _foreach_*_out.
            is_list = "Tensor[]" in type_str or "List[Tensor]" in type_str
            spec = specs[0] if is_list else specs[i]
            if spec is None:
                # An out tensor cannot stand for an undefined output, so no call
                # can express this sample. Drop it.
                logger.info("%s: drop the sample. Output %s is undefined.", self.op_name, arg.name)
                return None
            shape, out_dtype = spec
            if is_list:
                # list length inferred from first tensor-list input, else 2
                n_list = 2
                for a in (sample.input, *sample.args):
                    if isinstance(a, list) and a and isinstance(a[0], torch.Tensor):
                        n_list = len(a)
                        break
                extra[arg.name] = [torch.empty(shape, dtype=out_dtype) for _ in range(n_list)]
            elif "Tensor" in type_str:
                extra[arg.name] = torch.empty(shape, dtype=out_dtype)
            else:
                return sample

        return SampleInput(sample.input, args=sample.args, kwargs={**sample.kwargs, **extra})

    # ── public helpers ───────────────────────────────────────────────────────

    def shape_sweep_inputs(self, device, dtype, **_kwargs) -> Iterable[SampleInput]:
        """All registered shapes for this op — for perf sweeps."""
        yield from self._registry_samples(device, dtype)

    @classmethod
    def from_schema(cls, op_name: str, op_group: str = "unknown") -> NeuronOpInfo:
        """Auto-generate from op schema."""
        base = op_name.replace("aten::", "").split(".")[0]
        return cls(name=base, op_name=op_name, op_group=op_group)

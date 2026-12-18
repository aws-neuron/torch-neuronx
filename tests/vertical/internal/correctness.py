"""CPU float64 reference and correctness metric for the vertical op suites.

The op runs on CPU with each floating input upcast to float64. The check rounds the
reference to the expected output dtype and compares the device output to it. The
metric depends on the kind of op (see ``op_kind``):

  exact     - integer and bool outputs, and data-movement ops. Every element must match.
  ulp       - pointwise float ops. The worst element error in ULP of the output dtype.
  normwise  - reductions, norms, matmul, and other float ops. ||actual - ref|| / ||ref||.
  tolerance - an op of no known kind, or a reference that is not float64. The
              assert_close tolerance that the suites used before.

For ulp and normwise, the op also runs on CPU at the input dtype. The error of that
result sets the budget (see ``allowed_error``).
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._pytree import tree_leaves, tree_map_only

from .target_ops import TARGET_ATEN_OP_GROUP

EXACT, ULP, NORMWISE, TOLERANCE = "exact", "ulp", "normwise", "tolerance"

# Budgets. Tune them from device data and keep each reason current.
# A ulp or normwise case fails if the device error is more than
# allowed_error(base, cpu_error). cpu_error is the error of the CPU kernel at the
# input dtype. Users accept the CPU kernel, so an error of the same size is not a
# device bug. The factor accepts an equal approximation that rounds differently.
CPU_ERROR_FACTOR = 2.0
# A correctly rounded pointwise op is within 0.5 ULP. The base also accepts the
# approximations that the device uses for transcendental functions.
BASE_ULP = 4.0
# The ULP of an element is at least ULP_FLOOR_SCALE x the ULP of min(1, max |reference|)
# of the tensor. A result near zero from the cancellation of terms of the tensor's
# magnitude has an absolute error of about that ULP. The cap at 1 keeps the floor of the
# order-1 sample inputs. A tensor of small values gets a small floor, so its relative
# error counts.
ULP_FLOOR_SCALE = 1.0
# Above this many elements (inputs plus outputs), skip the float64 reference. This is a guard
# against an extreme shape, not a filter: the largest model shapes are where accuracy
# problems show. A gate run with no cap judged cases up to about 6.2e8 elements (inputs plus
# outputs) on a trn2.48xlarge host with no memory problem, so the cap sits above that.
MAX_REFERENCE_ELEMENTS = 2**30
# A reduction or a matmul adds its terms in a different order than the CPU, so the
# error grows with the reduction length. The float32 base accepts about sqrt(n)
# unit roundoffs for n up to 1e6. The 16-bit bases accept a few output roundings.
NORMWISE_BUDGET = {torch.float32: 1e-4, torch.bfloat16: 2e-2, torch.float16: 4e-3}
# The tolerance that the suites used before this check.
FALLBACK_RTOL, FALLBACK_ATOL = 1e-2, 1e-3

# Op groups (target_ops.TARGET_ATEN_OP_GROUP) whose float ops use the normwise metric
# when PyTorch does not tag the op as pointwise. The "random" group is not here.
_NORMWISE_GROUPS = frozenset(
    {"elementwise", "fft", "foreach", "indexing", "linalg", "nn", "reduction", "shape"}
)
# Ops that only copy elements, so a float output must match bit for bit.
_DATA_MOVEMENT_OPS = frozenset(
    """
    _chunk_cat _stack _unsafe_view alias as_strided cat channel_shuffle clone column_stack
    constant_pad_nd embedding flip fliplr flipud gather hstack index index_select permute
    pixel_shuffle pixel_unshuffle reflection_pad1d reflection_pad2d reflection_pad3d repeat
    repeat_interleave replication_pad2d replication_pad3d roll select_backward slice
    slice_backward split split_with_sizes split_with_sizes_copy stack take tile transpose
    tril triu unfold_copy vstack
    """.split()
)


def case_seed(*parts: str) -> int:
    """Seed from a stable case id. This is the method of accuracy/metrics.seed_for."""
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return int.from_bytes(digest[:4], "big")


@contextlib.contextmanager
def seeded(seed: int):
    """Seed the CPU generator for the block, then restore its state.

    Only the CPU generator changes. torch.manual_seed also seeds the device generator.
    """
    generator = torch.random.default_generator
    state = generator.get_state()
    try:
        generator.manual_seed(seed)
        yield
    finally:
        generator.set_state(state)


def _is_rng_op(op) -> bool:
    try:
        return torch.Tag.nondeterministic_seeded in op.tags
    except (AttributeError, TypeError):
        return False


def _base_name(op_name: str) -> str:
    return op_name.replace("aten::", "").split(".")[0].rstrip("_")


def op_kind(op, op_name: str) -> str:
    """Metric kind for the float outputs of an op. Integer and bool outputs are always exact."""
    if _base_name(op_name) in _DATA_MOVEMENT_OPS:
        return EXACT
    with contextlib.suppress(AttributeError, TypeError):
        if torch.Tag.pointwise in op.tags:
            return ULP
    if TARGET_ATEN_OP_GROUP.get(op_name) in _NORMWISE_GROUPS:
        return NORMWISE
    return TOLERANCE


def _copy_upcast(x):
    def upcast(t):
        return t.to(torch.float64, copy=True) if t.is_floating_point() else t.clone()

    return tree_map_only(torch.Tensor, upcast, x)


def _copy(x):
    return tree_map_only(torch.Tensor, torch.Tensor.clone, x)


# Ops whose float64 run is a different op. On an aarch64 host, the CPU kernel packs
# float64 scales into another layout than the bf16 or fp32 scales that the device gets.
_NATIVE_DTYPE_OPS = {torch.ops.aten._dyn_quant_pack_4bit_weight.default}


def reference(op, cpu_args, cpu_kwargs):
    """Run the op on CPU in float64. Return ``(output, precision)``.

    Some CPU kernels have no float64 version. Then run the op at the input dtype,
    and the check uses the earlier tolerance. ``precision`` tells which one ran.
    The op runs on copies, so an in-place or out= op does not change the inputs.
    """
    with torch.no_grad():
        if op in _NATIVE_DTYPE_OPS:
            return op(*_copy(cpu_args), **_copy(cpu_kwargs)), "native"
        try:
            return op(*_copy_upcast(cpu_args), **_copy_upcast(cpu_kwargs)), "float64"
        except Exception:
            return op(*_copy(cpu_args), **_copy(cpu_kwargs)), "native"


def _leaves(x) -> list:
    if isinstance(x, list | tuple):
        return [leaf for v in x for leaf in _leaves(v)]
    return [x]


def _dtype_tree(x):
    if isinstance(x, list | tuple):
        return [_dtype_tree(v) for v in x] if isinstance(x, list) else tuple(map(_dtype_tree, x))
    return x.dtype if isinstance(x, torch.Tensor) else None


def expected_dtypes(op, cpu_args, cpu_kwargs):
    """Output dtypes of the op at the input dtypes, from a fake run (no compute).

    Return the output structure with a dtype for each tensor, or None if the fake
    run fails. The float64 reference cannot give these dtypes. The op runs on fake
    copies, so an in-place or out= op does not change the inputs.
    """
    try:
        mode = FakeTensorMode(allow_non_fake_inputs=True)
        args, kwargs = tree_map_only(torch.Tensor, mode.from_tensor, (cpu_args, cpu_kwargs))
        with mode:
            return _dtype_tree(op(*args, **kwargs))
    except Exception:
        return None


# --- output filters ---------------------------------------------------------
# The CPU reference and the device can give different values for an output that
# is not unique. Both suites apply these filters to every output before the compare.

# Ops that return multiple outputs where only a subset is mathematically unique;
# the rest are valid-but-implementation-defined intermediates (e.g. an LU
# factorization's L/U/pivots are non-unique; many valid pivotings give the same
# determinant). For these, correctness is checked only on the listed output
# indices. Keyed by aten op name (without overload), matched by substring.
_OPS_CORRECTNESS_OUTPUT_INDICES: dict[str, tuple[int, ...]] = {
    # _linalg_det returns (det, LU, pivots); only the determinant is unique.
    "_linalg_det": (0,),
    # mode returns (values, indices); the value is unique but index may not
    # match CPU unstable sort
    "aten::mode": (0,),
    # topk returns (values, indices); with sorted=False the k values come back in an
    # unspecified order and the indices are tie-unstable -- compare values only, made
    # order-invariant by _normalize_unordered below.
    "aten::topk": (0,),
}


def _filter_outputs(out, indices: tuple[int, ...] | None):
    """Select only the given output indices from a tuple/list output, or pass through."""
    if indices is not None and isinstance(out, tuple | list):
        return tuple(out[i] for i in indices)
    return out


def _correctness_output_indices(op_name: str) -> tuple[int, ...] | None:
    """Return the output indices to compare for correctness, or None for all."""
    for pat, idxs in _OPS_CORRECTNESS_OUTPUT_INDICES.items():
        if pat in op_name:
            return idxs
    return None


def _trim_grouped_mm_undefined_rows(op_name, out, cpu_args):
    """aten::_grouped_mm leaves output rows >= offs[-1] undefined (uninitialized) on
    CPU and Neuron alike, so a value comparison there is meaningless. For the 2Dx3D
    form (2D output) compare only the defined rows [0, offs[-1])."""
    if "_grouped_mm" not in op_name:
        return out
    if not (torch.is_tensor(out) and out.dim() == 2):
        return out
    if len(cpu_args) < 3 or not torch.is_tensor(cpu_args[2]) or cpu_args[2].dim() != 1:
        return out
    n = int(cpu_args[2][-1])
    return out[:n] if 0 <= n < out.shape[0] else out


_EMBEDDING_BAG_OPS = (
    "aten::_embedding_bag",
    "aten::_embedding_bag.out",
    "aten::_embedding_bag_forward_only",
    "aten::_embedding_bag_forward_only.out",
)
# op -> index of its `training` arg (None: always eval)
_BATCH_NORM_OPS: dict[str, int | None] = {
    "aten::native_batch_norm": 5,
    "aten::_native_batch_norm_legit_no_training": None,
    "aten::_native_batch_norm_legit_no_training.out": None,
}


def _fill_cpu_placeholder_outputs(op_name, cpu_out, cpu_args):
    """CPU returns empty/zero placeholders for backward-only outputs in some modes, while
    other devices compute them. Rebuild the expected values: batch norm (eval) as in
    torch's decomposition, _embedding_bag (sum mode) from CPU's mean-mode kernel."""
    if op_name in _BATCH_NORM_OPS:
        training_idx = _BATCH_NORM_OPS[op_name]
        if training_idx is not None and cpu_args[training_idx]:
            return cpu_out
        out = list(cpu_out)
        # Compute the statistics at the dtype of the output (float64 for the reference).
        running_mean, running_var = (cpu_args[i].to(out[0].dtype) for i in (3, 4))
        out[1], out[2] = running_mean.clone(), 1 / torch.sqrt(running_var + cpu_args[-1])
        return tuple(out)
    if op_name in _EMBEDDING_BAG_OPS:
        weight, indices, offsets, *rest = cpu_args
        scale_grad, mode, sparse, _, include_last, padding_idx = (
            *rest,
            *(False, 0, False, None, False, -1)[len(rest) :],
        )
        output, offset2bag, bag_size, max_indices = cpu_out
        if mode == 0:
            mean_out = torch.ops.aten._embedding_bag.default(
                weight, indices, offsets, scale_grad, 1, sparse, None, include_last, padding_idx
            )
            offset2bag, bag_size = mean_out[1], mean_out[2]
        if mode != 2:
            max_indices = indices.new_empty(0)
        return (output, offset2bag, bag_size, max_indices)
    return cpu_out


# Ops whose output ordering is unspecified -- e.g. topk with sorted=False returns the k values
# in arbitrary order.
_OPS_ORDER_INSENSITIVE: tuple[str, ...] = ("aten::topk",)


def _normalize_unordered(op_name: str, out):
    """Sort compared value tensors along the last dim for order-unspecified ops."""
    if not any(pat in op_name for pat in _OPS_ORDER_INSENSITIVE):
        return out

    def _srt(x):
        return torch.sort(x, dim=-1).values if torch.is_tensor(x) and x.dim() else x

    return _srt(out) if torch.is_tensor(out) else type(out)(_srt(x) for x in out)


def comparable(op_name: str, out, cpu_args, *, from_cpu: bool):
    """Apply the output filters to one op output. ``from_cpu`` marks a CPU kernel output."""
    if from_cpu:
        out = _fill_cpu_placeholder_outputs(op_name, out, cpu_args)
    out = _normalize_unordered(op_name, _filter_outputs(out, _correctness_output_indices(op_name)))
    return _trim_grouped_mm_undefined_rows(op_name, out, cpu_args)


# --- skip states ------------------------------------------------------------

SKIP_RNG = "skip_accuracy_check_rng"
SKIP_NAN = "skip_nan"
SKIP_NONDETERMINISTIC = "skip_nondeterministic"
SKIP_LARGE_REFERENCE = "skip_large_reference"
SKIP_FLOAT64_OUTPUT = "skip_platform_float64"
SKIP_NO_CPU = "skip_no_cpu"
SKIP_CPU_INVALID_SAMPLE = "skip_cpu_invalid_sample"

# Text of a CPU error that tells that the CPU has no kernel for the case.
_CPU_GAP_TEXT = ("Could not run", "not implemented for", "does not support", "not implemented:")


def _index_put_has_duplicates(args, kwargs) -> bool:
    """True if index_put writes one element two times without accumulate."""
    self_, indices = args[0], args[1]
    accumulate = args[3] if len(args) > 3 else kwargs.get("accumulate", False)
    pairs = [(t, self_.shape[d]) for d, t in enumerate(indices) if t is not None]
    if accumulate or not pairs or any(t.dtype == torch.bool for t, _ in pairs):
        return False
    tensors = torch.broadcast_tensors(*(t for t, _ in pairs))
    positions = torch.stack([(t % n).reshape(-1) for t, (_, n) in zip(tensors, pairs, strict=True)])
    return torch.unique(positions, dim=1).shape[1] < positions.shape[1]


def _scatter_has_duplicates(args, kwargs) -> bool:
    """True if value_selecting_reduction_backward scatters two values to one element."""
    dim, indices, keepdim = args[1], args[2], args[4]
    if not keepdim:
        indices = indices.unsqueeze(dim)
    if indices.shape[dim] < 2:
        return False
    ordered = indices.sort(dim=dim).values
    n = ordered.shape[dim] - 1
    return bool((ordered.narrow(dim, 1, n) == ordered.narrow(dim, 0, n)).any())


def _unpool_has_duplicates(spatial_dims: int) -> Callable:
    def has_duplicates(args, kwargs) -> bool:
        indices = args[1]
        if indices.numel() == 0:
            return False
        per_plane = indices.reshape(-1, math.prod(indices.shape[-spatial_dims:])).sort(dim=-1)
        return bool((per_plane.values[:, 1:] == per_plane.values[:, :-1]).any())

    return has_duplicates


_INDEX_PUT_REASON = (
    "The indices write one element more than one time and accumulate is False. "
    "The value that stays is not defined."
)
_SCATTER_REASON = (
    "The indices put more than one value in one output element. "
    "The value that stays is not defined."
)
_UNPOOL_REASON = (
    "The indices put more than one input in one output element. "
    "The value that stays is not defined."
)
# Ops with a result that is not defined for some samples: base name -> (condition, reason).
# The check skips a sample when the condition is True.
_NONDETERMINISTIC_SAMPLES: dict[str, tuple[Callable, str]] = {
    "index_put": (_index_put_has_duplicates, _INDEX_PUT_REASON),
    "_index_put_impl": (_index_put_has_duplicates, _INDEX_PUT_REASON),
    "value_selecting_reduction_backward": (_scatter_has_duplicates, _SCATTER_REASON),
    "max_unpool2d": (_unpool_has_duplicates(2), _UNPOOL_REASON),
    "max_unpool3d": (_unpool_has_duplicates(3), _UNPOOL_REASON),
}


def nondeterministic_reason(op_name: str, cpu_args, cpu_kwargs) -> str | None:
    """Return the reason if the result of this sample is not defined, else None."""
    entry = _NONDETERMINISTIC_SAMPLES.get(_base_name(op_name))
    if entry is None:
        return None
    condition, reason = entry
    try:
        return reason if condition(cpu_args, cpu_kwargs) else None
    except Exception:
        return None


# --- metric -----------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    passed: bool
    metric: str
    error: float
    budget: float
    detail: str
    # A skip_* state: the check did not judge the case.
    skip: str = ""
    # The error of the CPU kernel at the input dtype, if the budget uses it.
    cpu_error: float | None = None

    @property
    def ratio(self) -> float:
        if self.budget > 0:
            return self.error / self.budget
        return 0.0 if self.error == 0 else math.inf


def allowed_error(base: float, cpu_error: float | None) -> float:
    """The budget of a ulp or normwise case. A CPU error that is not finite does not count."""
    if cpu_error is None or not math.isfinite(cpu_error):
        return base
    return max(base, CPU_ERROR_FACTOR * cpu_error)


def _verdict(metric: str, error: float, budget: float, cpu_error: float | None = None) -> Verdict:
    passed = error <= budget
    relation = "is in" if passed else "exceeds"
    detail = f"{metric} error {error:.3g} {relation} {budget:.3g}."
    if cpu_error is not None:
        detail += f" The CPU error at the input dtype is {cpu_error:.3g}."
    return Verdict(passed, metric, error, budget, detail, cpu_error=cpu_error)


def _fail(metric: str, detail: str) -> Verdict:
    return Verdict(False, metric, math.inf, 0.0, detail)


def _skip(state: str, detail: str) -> Verdict:
    return Verdict(False, "", 0.0, 0.0, detail, skip=state)


def ulp_error(a64: torch.Tensor, r64: torch.Tensor, dtype) -> float:
    """Worst element error in ULP of ``dtype``. The ULP is at least the floor (see ULP_FLOOR_SCALE).

    A NaN or an infinity counts as correct only where the reference has the same value.
    """
    finfo = torch.finfo(dtype)
    scale = float(r64.abs().nan_to_num(nan=0.0, posinf=0.0).max().clamp(finfo.tiny, 1.0))
    # The floor is at least the smallest normal value, so a flushed subnormal is in budget.
    floor = max(ULP_FLOOR_SCALE * finfo.eps / 2 * 2 ** math.frexp(scale)[1], finfo.tiny)
    _, exponent = torch.frexp(r64)
    ulp = torch.ldexp(torch.full_like(r64, finfo.eps / 2), exponent).clamp_min(floor)
    same = (a64 == r64) | (a64.isnan() & r64.isnan())
    err = torch.where(same, 0.0, (a64 - r64).abs() / ulp)
    return float(err.nan_to_num(nan=math.inf, posinf=math.inf).max())


def normwise_error(a64: torch.Tensor, r64: torch.Tensor) -> float | None:
    """||a - r|| / ||r|| on the finite parts. None if a NaN or an infinity is not at its place."""
    same = (a64 == r64) | (a64.isnan() & r64.isnan())
    if bool((~same & ~(a64.isfinite() & r64.isfinite())).any()):
        return None
    num = float(torch.linalg.vector_norm(torch.where(same, 0.0, a64 - r64)))
    den = float(torch.linalg.vector_norm(torch.where(r64.isfinite(), r64, 0.0)))
    return 0.0 if num == 0 else (num / den if den > 0 else math.inf)


def _metric_error(metric: str, a64, r64, dtype) -> float | None:
    return ulp_error(a64, r64, dtype) if metric == ULP else normwise_error(a64, r64)


def _compare_tensor(a: torch.Tensor, r: torch.Tensor, dtype, metric: str, cpu=None) -> Verdict:
    if a.shape != r.shape:
        return _fail(metric, f"the shape {tuple(a.shape)} is not the reference {tuple(r.shape)}.")
    if a.dtype != dtype:
        return _fail(metric, f"the dtype {a.dtype} is not the expected {dtype}.")
    if dtype.is_complex:
        metric = TOLERANCE
    elif not dtype.is_floating_point:
        metric = EXACT
    if metric == NORMWISE and dtype not in NORMWISE_BUDGET:
        metric = TOLERANCE
    if a.numel() == 0:
        return _verdict(metric, 0.0, 0.0)
    # Compare in the output dtype: round the reference first.
    r = r.to(dtype)
    if metric == TOLERANCE:
        try:
            torch.testing.assert_close(
                a, r, rtol=FALLBACK_RTOL, atol=FALLBACK_ATOL, equal_nan=True, check_dtype=False
            )
            return Verdict(True, metric, 0.0, 0.0, "assert_close passed.")
        except AssertionError as e:
            return _fail(metric, f"assert_close failed: {str(e).splitlines()[0]}")
    a64, r64 = a.double(), r.double()
    if metric == EXACT:
        same = (a64 == r64) | (a64.isnan() & r64.isnan())
        return _verdict(metric, float((~same).sum()), 0.0)
    error = _metric_error(metric, a64, r64, dtype)
    if error is None:
        return _fail(metric, "a NaN or an infinity is not at the same place as in the reference.")
    cpu_error = None
    if isinstance(cpu, torch.Tensor) and cpu.shape == r.shape and cpu.dtype == dtype:
        cpu_error = _metric_error(metric, cpu.double(), r64, dtype)
    base = BASE_ULP if metric == ULP else NORMWISE_BUDGET[dtype]
    return _verdict(metric, error, allowed_error(base, cpu_error), cpu_error)


def compare(actual, ref, expected, metric: str, precision: str, cpu=None) -> Verdict:
    """Compare the device output to the reference. Return the first failing output, or the worst.

    ``expected`` is the output of ``expected_dtypes`` (or None). ``precision`` is
    the second value of ``reference``. ``cpu`` is the CPU output at the input dtype
    (or None). Its error sets the ulp and normwise budgets.
    """
    a_leaves, r_leaves = _leaves(actual), _leaves(ref)
    e_leaves = _leaves(expected) if expected is not None else [None] * len(a_leaves)
    if not len(a_leaves) == len(r_leaves) == len(e_leaves):
        return _fail(metric, f"{len(a_leaves)} outputs, but the reference has {len(r_leaves)}.")
    c_leaves = _leaves(cpu) if cpu is not None else []
    if len(c_leaves) != len(a_leaves):
        c_leaves = [None] * len(a_leaves)
    if precision != "float64":
        metric = TOLERANCE
    verdict = _compare_leaves(a_leaves, r_leaves, e_leaves, c_leaves, metric)
    if precision != "float64":
        note = "The CPU has no float64 kernel, so the reference ran at the input dtype."
        verdict = replace(verdict, detail=f"{verdict.detail} {note}")
    return verdict


def _compare_leaves(a_leaves, r_leaves, e_leaves, c_leaves, metric: str) -> Verdict:
    worst = None
    for a, r, e, c in zip(a_leaves, r_leaves, e_leaves, c_leaves, strict=False):
        if isinstance(a, torch.Tensor) and isinstance(r, torch.Tensor):
            v = _compare_tensor(a, r, e if isinstance(e, torch.dtype) else a.dtype, metric, c)
        elif isinstance(a, torch.Tensor) or isinstance(r, torch.Tensor):
            v = _fail(
                metric, f"the output {type(a).__name__} is not the reference {type(r).__name__}."
            )
        elif isinstance(a, float) and isinstance(r, float):
            ok = math.isclose(a, r, rel_tol=FALLBACK_RTOL, abs_tol=FALLBACK_ATOL) or a == r
            v = Verdict(ok, TOLERANCE, abs(a - r), FALLBACK_ATOL, f"scalar {a} vs {r}.")
        else:
            v = Verdict(a == r, EXACT, 0.0 if a == r else math.inf, 0.0, f"value {a!r} vs {r!r}.")
        if not v.passed:
            return v
        if worst is None or v.ratio > worst.ratio:
            worst = v
    return worst or _verdict(metric, 0.0, 0.0)


def check(op, cpu_args, cpu_kwargs, run_device: Callable, op_name: str) -> Verdict:
    """Check the device output against the CPU float64 reference.

    ``run_device`` returns the raw device output on CPU. It runs after the skip
    checks of the inputs. Its error propagates, because it is a failure of the op.
    """
    if _is_rng_op(op):
        return _skip(SKIP_RNG, "The op reads the RNG state, so the device and CPU values differ.")
    # Do not scan kwargs: the out= buffer is not initialized and can read as NaN.
    if any(
        isinstance(x, torch.Tensor) and x.is_floating_point() and x.isnan().any()
        for x in _leaves(cpu_args)
    ):
        return _skip(SKIP_NAN, "An input has a NaN, so the compare is not meaningful.")
    reason = nondeterministic_reason(op_name, cpu_args, cpu_kwargs)
    if reason:
        return _skip(SKIP_NONDETERMINISTIC, reason)
    expected = expected_dtypes(op, cpu_args, cpu_kwargs)
    if expected is not None and torch.float64 in _leaves(expected):
        return _skip(
            SKIP_FLOAT64_OUTPUT,
            "The op returns float64. The device computes float64 as float32 by the cast policy.",
        )
    actual = run_device()
    tensors = tree_leaves((cpu_args, cpu_kwargs, actual))
    elements = sum(t.numel() for t in tensors if isinstance(t, torch.Tensor))
    if elements > MAX_REFERENCE_ELEMENTS:
        return _skip(
            SKIP_LARGE_REFERENCE,
            f"The sample has {elements} elements, more than {MAX_REFERENCE_ELEMENTS}.",
        )
    try:
        ref, precision = reference(op, cpu_args, cpu_kwargs)
        ref = comparable(op_name, ref, cpu_args, from_cpu=True)
    except Exception as e:
        text = f"The CPU reference raised {type(e).__name__}: {' '.join(str(e).split())}"
        gap = isinstance(e, NotImplementedError) or any(t in str(e) for t in _CPU_GAP_TEXT)
        return _skip(SKIP_NO_CPU if gap else SKIP_CPU_INVALID_SAMPLE, text)
    kind = op_kind(op, op_name)
    cpu = None
    if precision == "float64" and kind in (ULP, NORMWISE):
        # Without a CPU kernel at the input dtype, the base budget applies.
        with contextlib.suppress(Exception), torch.no_grad():
            cpu = comparable(
                op_name, op(*_copy(cpu_args), **_copy(cpu_kwargs)), cpu_args, from_cpu=True
            )
    return compare(
        comparable(op_name, actual, cpu_args, from_cpu=False),
        ref,
        _filter_outputs(expected, _correctness_output_indices(op_name)),
        kind,
        precision,
        cpu,
    )


def record_verdict(out: dict, verdict: Verdict) -> None:
    """Store the verdict in a per-sample result dict of the op suites."""
    out["correctness"] = verdict.skip or ("pass" if verdict.passed else "fail")
    out["correctness_metric"] = verdict.metric
    out["correctness_error"] = verdict.error
    out["correctness_budget"] = verdict.budget
    out["correctness_cpu_error"] = verdict.cpu_error
    out["correctness_detail"] = verdict.detail

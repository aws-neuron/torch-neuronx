"""Tests for dynamic-shape NKI kernel dispatch.

With the dynamic NKI kernels on and a supported shape, an op routes to its
dynamic NKI kernel instead of the default lowering.

Each op is one ``OpSpec`` row (registry name, input+reference builder, invoke fn);
generic tests fan out over ``_OP_SPECS`` via parametrize, so a new op is one table
entry. Every op is checked for both: the dynamic kernel ran (not a silent
fallback), and the result matches the CPU reference for each supported dtype.
Plus sweeps: arbitrary-H (free-dim remainder tiling) and compile-once (one NEFF
reused across M / the MoE-forward loop).

Skipped unless TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST=0 is exported before the process starts.
"""

import contextlib
import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops

_DTYPES = [torch.bfloat16, torch.float32, torch.float16]
_DTYPE_ID = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bool: "bool",
}
_TOL = {
    torch.float32: (1e-4, 1e-4),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (5e-3, 5e-3),
    torch.bool: (0, 0),
}


def _cast_tol(src_dtype, dst_dtype):
    """Exact when the cast is lossless (same dtype, or widening to fp32); the
    destination's tolerance when it rounds."""
    if src_dtype is dst_dtype or dst_dtype is torch.float32:
        return (0, 0)
    return _TOL[dst_dtype]


# These tests cover every registered kernel, so they need the allow list off.
_FLAG_ON = (
    os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") != "0"
    and os.environ.get("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST") == "0"
)
_FLAG_OFF_REASON = "Needs TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST=0 and the dynamic NKI kernels on"

# The row split and lane kernels are on the allow list, so their tests also run with it on.
_DYN_ON = os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") != "0"


@pytest.fixture
def shape_gate(monkeypatch):
    """Set a shape threshold in an adapter module and in the C++ pre-check; restore both."""
    saved = torch_neuronx._C._dynamic_nki_shape_gates()["thresholds"]

    def set_gate(module, name, value):
        monkeypatch.setattr(module, name, value)
        torch_neuronx._C._set_dynamic_nki_shape_gate(name, value)

    yield set_gate
    for name, value in saved.items():
        torch_neuronx._C._set_dynamic_nki_shape_gate(name, value)


def _exact_src(rows, cols, dtype):
    """Bit-exact source values; int dtypes can't use randn."""
    if dtype.is_floating_point:
        return torch.randn(rows, cols, dtype=dtype) / 8
    return torch.arange(rows * cols, dtype=dtype).reshape(rows, cols)


def _entry(op_name):
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
        get_dynamic_nki_entry,
    )

    e = get_dynamic_nki_entry(op_name)
    assert e is not None, f"{op_name} not registered (is the flag exported?)"
    return e


@contextlib.contextmanager
def _assert_dynamic_ran(op_name, min_execs=1):
    """Assert the dynamic kernel ran (exec_count advanced). Guards the
    silent-fallback trap: a correct result can come from the default lowering."""
    e = _entry(op_name)
    before = e._exec_count
    yield e
    got = e._exec_count - before
    assert got >= min_execs, (
        f"{op_name}: dynamic kernel did NOT run (exec_count +{got}, expected "
        f">= {min_execs}) — the op fell back to the default lowering"
    )


@contextlib.contextmanager
def _static_lowering():
    """Run the block on the default lowering. ``get_dynamic_nki_entry`` re-reads the env var per
    call, so flipping it is enough -- the C++ pre-check just gets None back."""
    prev = os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS")
    os.environ["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"] = "0"
    try:
        yield
    finally:
        if prev is None:
            del os.environ["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"]
        else:
            os.environ["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"] = prev


@contextlib.contextmanager
def _assert_dynamic_skipped(op_name):
    """Assert the dynamic kernel did NOT run (op declined -> default lowering)."""
    e = _entry(op_name)
    before = e._exec_count
    yield e
    assert e._exec_count == before, f"{op_name}: dynamic kernel ran but should have declined"


def _op_of_cache_key(key):
    """Op name from a compilation-cache key."""
    import re

    head = re.split(r"__[0-9a-f]{6,}", key.split("--")[0])[0].split(":")[0].replace("aten::", "")
    m = re.search(r"([a-z_]+_kernel)", head)
    return m.group(1) if m else head.split(".")[0]


def _recompiling_ops(step_fn, warm_seed, probe_seeds):
    """Set of ops that compile a new NEFF as routing changes, via a compilation-cache
    entry diff — path-complete (sees C++-dispatched and glue ops, not just registry
    kernels). step_fn(seed) runs one MoE step at that routing."""
    import torch_neuronx._C as _C

    def keys():
        return {e["cache_key"] for e in _C._get_compilation_cache_entries()}

    step_fn(warm_seed)
    recompiled = set()
    prev = keys()
    for s in probe_seeds:
        step_fn(s)
        now = keys()
        recompiled |= {_op_of_cache_key(k) for k in now - prev}
        prev = now
    return recompiled


# ── per-op specification table ───────────────────────────────────────────────
# One row per dynamic op. build(dtype, *, rows, h) -> (run_args, cpu_ref), where
# run_args are neuron operands; run(*run_args) invokes the op on neuron. `rows` is
# the dynamic dim (M / gather-scatter n), `h` the free dim; sweeps vary both.


def _tol(spec, dtype):
    """The spec's own tolerance if it declares one, else the per-dtype default."""
    return spec.tol if spec.tol is not None else _TOL[dtype]


@dataclass
class OpSpec:
    name: str  # registry entry name, e.g. "exp", "mm", "scatter_add_"
    build: Callable  # (dtype, *, rows, h) -> (run_args, cpu_ref)
    run: Callable  # (*run_args) -> neuron result tensor
    dtypes: tuple = tuple(_DTYPES)
    arbitrary_h: bool = False  # in the free-dim remainder sweep
    compile_once: bool = False  # in the compile-once-per-shape sweep
    non_128: bool = True  # in the non-128-count sweeps
    min_rows: int = 1  # smallest M the op accepts (in-place copy_ needs a whole tile)
    label: str | None = None  # test-id stem; defaults to name (set when name repeats)
    # (rtol, atol) override; None -> the per-dtype _TOL. Ops that are bit-exact by
    # construction must set (0, 0) — a tolerance there can only hide a mis-tiled or
    # partially written result, never a real numeric difference.
    tol: tuple | None = None

    @property
    def id(self) -> str:
        return self.label or self.name


def _unary_spec(name, fn, **flags):
    """Unary elementwise (silu/exp/sin/cos); 3-D input exercises the flatten to [M, H]."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(1, rows, h, dtype=dtype) / 8
        return (x.to("neuron"),), fn(x)

    return OpSpec(name, build, lambda x: fn(x), **flags)


def _log_spec(**flags):
    """log: unary, but the input must be positive (log domain)."""

    def build(dtype, *, rows=512, h=2048):
        x = (torch.randn(1, rows, h, dtype=dtype) / 8).abs() + 0.1
        return (x.to("neuron"),), torch.log(x)

    return OpSpec("log", build, torch.log, **flags)


def _binary_spec(name, fn, **flags):
    """Binary elementwise (add/mul): two operands of identical shape/dtype."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(1, rows, h, dtype=dtype) / 8
        y = torch.randn(1, rows, h, dtype=dtype) / 8
        return (x.to("neuron"), y.to("neuron")), fn(x, y)

    return OpSpec(name, build, lambda x, y: fn(x, y), **flags)


def _sigmoid_backward_spec(**flags):
    """sigmoid_backward(grad_output, output): grad_input = grad_output * output * (1 - output).
    output is a valid sigmoid activation (in (0, 1)); reference is the aten op."""

    def build(dtype, *, rows=512, h=2048):
        go = torch.randn(1, rows, h, dtype=dtype) / 8
        out = torch.sigmoid(torch.randn(1, rows, h, dtype=dtype) / 8)
        ref = torch.ops.aten.sigmoid_backward(go, out)
        return (go.to("neuron"), out.to("neuron")), ref

    return OpSpec(
        "sigmoid_backward",
        build,
        lambda go, out: torch.ops.aten.sigmoid_backward(go, out),
        **flags,
    )


def _sum_spec(**flags):
    """Free-dim sum over a 2-D [rows, h] input -> [rows, 1] (keepdim). Reference
    accumulates in fp32 then casts back, matching the kernel's fp32 accumulator +
    single output cast (a bf16 running sum would drift far more than the kernel)."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(rows, h, dtype=dtype) / 8
        ref = x.float().sum(dim=1, keepdim=True).to(dtype)
        return (x.to("neuron"),), ref

    return OpSpec("sum", build, lambda x: x.sum(dim=1, keepdim=True), **flags)


def _compare_spec(name, fn, other=0.0, plant=False, **flags):
    """Compare-with-scalar. The reference is fp32 because both neuron paths compare in fp32 -- a
    bf16 one disagrees at boundaries. ``plant`` writes ``other`` into a third of the columns so
    eq/ne see a mixed mask."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(1, rows, h, dtype=dtype) / 8
        if plant:
            x[..., ::3] = other
        return (x.to("neuron"),), fn(x.float(), other)

    return OpSpec(name, build, lambda x: fn(x, other), tol=(0, 0), min_rows=128, **flags)


def _compare_tensor_spec(name, fn, **flags):
    """The .Tensor overload: two same-shape operands, a third of the columns copied across so
    eq/ne see equal values."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(1, rows, h, dtype=dtype) / 8
        y = torch.randn(1, rows, h, dtype=dtype) / 8
        y[..., ::3] = x[..., ::3]
        return (x.to("neuron"), y.to("neuron")), fn(x.float(), y.float())

    return OpSpec(
        name,
        build,
        lambda x, y: fn(x, y),
        tol=(0, 0),
        min_rows=128,
        label=f"{name}_tensor",
        **flags,
    )


def _logical_and_spec(bool_operands, **flags):
    """bool operands take the packed kernel, float operands the mask kernel -- the ALU evaluates
    ``(a != 0) & (b != 0)``, hence the planted zeros. tol=(0, 0): no numeric error term."""

    def build(dtype, *, rows=512, h=2048):
        if bool_operands:
            a = torch.rand(1, rows, h) > 0.5
            b = torch.rand(1, rows, h) > 0.5
        else:
            a = torch.randn(1, rows, h, dtype=dtype) / 8
            b = torch.randn(1, rows, h, dtype=dtype) / 8
            a[..., ::4] = 0.0
            b[..., ::3] = 0.0
        return (a.to("neuron"), b.to("neuron")), torch.logical_and(a, b)

    return OpSpec(
        "logical_and",
        build,
        torch.logical_and,
        dtypes=(torch.bool,) if bool_operands else tuple(_DTYPES),
        tol=(0, 0),
        min_rows=128,
        label="logical_and_bool" if bool_operands else "logical_and_float",
        **flags,
    )


def _div_spec(form, **flags):
    """div by a same-shape tensor, a [*, 1] column, or a scalar; divisors stay away from zero.

    The reference mirrors the hardware (``a * reciprocal(b)`` in fp32, which is also what the
    static lowering does), so tol=(0, 0) holds and no 1-ULP slack can hide a mis-tiled result.
    Accuracy of recip-then-multiply is asserted separately in test_dynamic_nki_div_accuracy."""
    divisor_scalar = 3.5

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(1, rows, h, dtype=dtype) / 8
        if form == "scalar":
            return (x.to("neuron"),), (x.float() * (1.0 / divisor_scalar)).to(dtype)
        shape = (1, rows, h) if form == "tensor" else (1, rows, 1)
        y = (torch.randn(*shape, dtype=dtype) / 8).abs() + 0.05
        return (x.to("neuron"), y.to("neuron")), (x.float() * y.float().reciprocal()).to(dtype)

    run = (lambda x: torch.div(x, divisor_scalar)) if form == "scalar" else torch.div
    return OpSpec("div", build, run, tol=(0, 0), min_rows=128, label=f"div_{form}", **flags)


def _to_copy_spec(dst_dtype, **flags):
    """``x.to(dst_dtype)`` (aten::_to_copy): dtype cast, fresh output.

    The sweep's ``dtype`` is the SOURCE dtype — one spec per target, sources being
    the other two (same-dtype declines). Tolerance is the destination dtype's,
    since the cast rounds to that precision. min_rows matches ``copy_``: since #1687
    the cast adapter declines sub-128 M instead of padding it."""

    def build(dtype, *, rows=512, h=2048):
        x = torch.randn(rows, h, dtype=dtype) / 8
        return (x.to("neuron"),), x.to(dst_dtype)

    return OpSpec(
        "_to_copy",
        build,
        lambda x: x.to(dst_dtype),
        dtypes=tuple(d for d in _DTYPES if d != dst_dtype),
        label=f"_to_copy_{_DTYPE_ID[dst_dtype]}",
        min_rows=128,
        # Widening to fp32 is lossless (bf16 and fp16 are both exactly
        # representable) -> exact; narrowing rounds to the destination's precision.
        tol=(0, 0) if dst_dtype is torch.float32 else _TOL[dst_dtype],
        **flags,
    )


def _copy_spec(**flags):
    """``dst.copy_(src)`` (aten::copy_): in-place, same dtype — a pure data move, so
    the reference is `src` itself and the comparison is exact. min_rows keeps the
    sub-tile counts, which decline, out of the shared sweeps."""

    def build(dtype, *, rows=512, h=2048):
        src = torch.randn(rows, h, dtype=dtype) / 8
        dst = torch.zeros(rows, h, dtype=dtype)
        return (dst.to("neuron"), src.to("neuron")), src

    return OpSpec(
        "copy_",
        build,
        lambda dst, src: dst.copy_(src),
        min_rows=128,
        tol=(0, 0),
        **flags,
    )


def _mm_spec():
    """mm is bf16-only; K=2048, N=4096 (both % 1024 == 0); any M > 0."""

    def build(dtype, *, rows=256, h=None):
        k, n = 2048, 4096
        a = torch.randn(rows, k, dtype=dtype) / 8
        w = torch.randn(k, n, dtype=dtype) / 8
        return (a.to("neuron"), w.to("neuron")), a @ w

    return OpSpec("mm", build, lambda a, w: a @ w, dtypes=(torch.bfloat16,))


def _index_spec(**flags):
    """x[idx] row-gather: source [T, H], 1-D index of n rows (any n, ceil(n / 128) * 128 <= T)."""

    def build(dtype, *, rows=512, h=2048):
        t = 2 * rows  # n < T exercises the index-padding path
        src = torch.randn(t, h, dtype=dtype) / 8
        idx = torch.randperm(t)[:rows]
        return (src.to("neuron"), idx.to("neuron")), src[idx]

    return OpSpec("index", build, lambda src, idx: src[idx], **flags)


def _rope_gather_spec(index_dtype, **flags):
    """x[idx] as the RoPE cache gather: n positions from a cache of 8 * n rows."""

    def build(dtype, *, rows=512, h=2048):
        src = torch.randn(8 * rows, h, dtype=dtype) / 8
        idx = torch.randint(0, 8 * rows, (rows,)).to(index_dtype)
        return (src.to("neuron"), idx.to("neuron")), src[idx.long()]

    label = f"rope_gather_{'i64' if index_dtype == torch.int64 else 'i32'}"
    return OpSpec("index", build, lambda src, idx: src[idx], label=label, tol=(0, 0), **flags)


def _wide_gather_spec(**flags):
    """gather(0, idx) with a broadcast index and n > T, as in the backward of the MoE combine."""

    def build(dtype, *, rows=512, h=2048):
        src = torch.randn(128, h, dtype=dtype) / 8
        idx = torch.randint(0, 128, (rows,))
        idx_n = idx.to("neuron").unsqueeze(1).expand(rows, h)
        return (src.to("neuron"), idx_n), src[idx]

    return OpSpec(
        "gather",
        build,
        lambda src, idx: src.gather(0, idx),
        label="gather_n_above_t",
        tol=(0, 0),
        **flags,
    )


def _gather_spec(**flags):
    """gather(0, idx) with the index constant along the free dim — a row gather in
    disguise, as produced by the backward of a row scatter_add_. Same [T, H] source as
    _index_spec. The expand must come AFTER the device copy: ``.to()`` on an expanded
    view materializes it contiguous, and a contiguous index is not a row gather."""

    def build(dtype, *, rows=512, h=2048):
        t = 2 * rows  # n < T exercises the index-padding path
        src = torch.randn(t, h, dtype=dtype) / 8
        idx = torch.randperm(t)[:rows]
        idx_n = idx.to("neuron").unsqueeze(1).expand(rows, h)
        return (src.to("neuron"), idx_n), src[idx]

    # tol=(0, 0): every output element is a verbatim copy of a source row element.
    return OpSpec("gather", build, lambda src, idx: src.gather(0, idx), tol=(0, 0), **flags)


def _scatter_add_spec(**flags):
    """in-place scatter_add_ into [T, H] at n unique rows (MoE token->row unique)."""

    def build(dtype, *, rows=512, h=2048):
        t, n = 2 * rows, rows
        src = torch.randn(n, h, dtype=dtype) / 8
        idx = torch.randperm(t)[:n]
        ref = torch.zeros(t, h, dtype=dtype)
        ref.scatter_add_(0, idx.unsqueeze(1).expand(n, h).to(torch.int64), src)
        out = torch.zeros(t, h, dtype=dtype).to("neuron")
        idx_n = idx.to("neuron").unsqueeze(1).expand(n, h)
        return (out, idx_n, src.to("neuron")), ref

    def run(out, idx_n, src):
        out.scatter_add_(0, idx_n, src)  # in-place -> "scatter_add_" entry
        return out

    return OpSpec("scatter_add_", build, run, **flags)


def _index_put_spec(**flags):
    """in-place index_put_ (accumulate=True) into [T, H] at n unique rows.

    Lowers to aten::_index_put_impl_ — the same row-accumulate as scatter_add_,
    but reached via the index_put_ op. This is the op the MoE combine and the
    loss's masked assignment emit; a single 1-D integer row index on dim 0 with
    accumulate=True routes to the dynamic row-scatter kernel.
    """

    def build(dtype, *, rows=512, h=2048):
        t, n = 2 * rows, rows  # n < T, unique target rows
        src = torch.randn(n, h, dtype=dtype) / 8
        idx = torch.randperm(t)[:n]
        ref = torch.zeros(t, h, dtype=dtype)
        ref.index_put_((idx.to(torch.int64),), src, accumulate=True)
        out = torch.zeros(t, h, dtype=dtype).to("neuron")
        return (out, idx.to("neuron"), src.to("neuron")), ref

    def run(out, idx_n, src):
        out.index_put_((idx_n,), src, accumulate=True)  # -> aten::_index_put_impl_
        return out

    return OpSpec("_index_put_impl_", build, run, label="index_put", **flags)


def _where_spec(**flags):
    """where.self: bool condition selects between two float operands of one shape.
    tol=(0, 0): every output element is a verbatim copy of an input element."""

    def build(dtype, *, rows=512, h=2048):
        cond = torch.rand(1, rows, h) > 0.5
        a = torch.randn(1, rows, h, dtype=dtype) / 8
        b = torch.randn(1, rows, h, dtype=dtype) / 8
        return (cond.to("neuron"), a.to("neuron"), b.to("neuron")), torch.where(cond, a, b)

    return OpSpec("where", build, torch.where, tol=(0, 0), **flags)


def _bitwise_or_spec(**flags):
    """bitwise_or.Tensor: two bool masks (bitwise OR == logical OR on 0/1).
    tol=(0, 0): a bitwise op on bool has no numeric error term."""

    def build(dtype, *, rows=512, h=2048):
        a = torch.rand(1, rows, h) > 0.5
        b = torch.rand(1, rows, h) > 0.5
        return (a.to("neuron"), b.to("neuron")), torch.bitwise_or(a, b)

    return OpSpec("bitwise_or", build, torch.bitwise_or, dtypes=(torch.bool,), tol=(0, 0), **flags)


_CMP_NAMES = ["ge", "lt", "ne", "le", "eq"]

_OP_SPECS = [
    _unary_spec("silu", torch.nn.functional.silu, arbitrary_h=True, compile_once=True),
    _unary_spec("exp", torch.exp, arbitrary_h=True, compile_once=True),
    _unary_spec("sin", torch.sin, arbitrary_h=True, compile_once=True),
    _unary_spec("cos", torch.cos, arbitrary_h=True, compile_once=True),
    _unary_spec("sigmoid", torch.sigmoid, arbitrary_h=True, compile_once=True),
    _log_spec(arbitrary_h=True, compile_once=True),
    _unary_spec("neg", torch.neg, arbitrary_h=True, compile_once=True),
    # tol=(0, 0): every element is exactly 1.0, representable in every dtype.
    _unary_spec("ones_like", torch.ones_like, arbitrary_h=True, compile_once=True, tol=(0, 0)),
    _where_spec(arbitrary_h=True, compile_once=True),
    _bitwise_or_spec(arbitrary_h=True, compile_once=True),
    _compare_spec("ge", torch.ge, arbitrary_h=True, compile_once=True),
    _compare_spec("lt", torch.lt, arbitrary_h=True, compile_once=True),
    _compare_spec("ne", torch.ne, arbitrary_h=True, compile_once=True, plant=True),
    _compare_spec("le", torch.le, arbitrary_h=True, compile_once=True),
    _compare_spec("eq", torch.eq, arbitrary_h=True, compile_once=True, plant=True),
    # the .Tensor overload of each: same kernel family, second full-width operand
    _compare_tensor_spec("ge", torch.ge, arbitrary_h=True, compile_once=True),
    _compare_tensor_spec("lt", torch.lt),
    _compare_tensor_spec("ne", torch.ne),
    _compare_tensor_spec("le", torch.le),
    _compare_tensor_spec("eq", torch.eq, arbitrary_h=True, compile_once=True),
    _logical_and_spec(True, arbitrary_h=True, compile_once=True),
    _logical_and_spec(False, arbitrary_h=True, compile_once=True),
    _div_spec("tensor", arbitrary_h=True, compile_once=True),
    _div_spec("row", arbitrary_h=True, compile_once=True),
    _div_spec("scalar", arbitrary_h=True, compile_once=True),
    _binary_spec("add", torch.add, compile_once=True),
    _binary_spec("sub", torch.sub, compile_once=True),
    _binary_spec("mul", torch.mul),
    _sigmoid_backward_spec(compile_once=True),
    _sum_spec(arbitrary_h=True, compile_once=True),
    _to_copy_spec(torch.float32, arbitrary_h=True, compile_once=True),
    # No arbitrary_h / compile_once for the bf16 target: those sweeps hardcode a
    # bf16 source, which would be a same-dtype (declined) _to_copy.
    _to_copy_spec(torch.bfloat16),
    _copy_spec(arbitrary_h=True, compile_once=True),
    _mm_spec(),
    _index_spec(arbitrary_h=True),
    _gather_spec(arbitrary_h=True),
    _rope_gather_spec(torch.int64, arbitrary_h=True),
    _rope_gather_spec(torch.int32),
    _wide_gather_spec(arbitrary_h=True),
    _scatter_add_spec(arbitrary_h=True),
    _index_put_spec(arbitrary_h=True),
]

# one correctness case per op per supported dtype
_OP_DTYPE_CASES = [(s, dt) for s in _OP_SPECS for dt in s.dtypes]
_OP_DTYPE_IDS = [f"{s.id}-{_DTYPE_ID[dt]}" for s, dt in _OP_DTYPE_CASES]
_ARBITRARY_H_SPECS = [s for s in _OP_SPECS if s.arbitrary_h]
_COMPILE_ONCE_SPECS = [s for s in _OP_SPECS if s.compile_once]
# spec.min_rows drops the sub-tile counts per op in the non-128 sweeps.
_NON_128_CASES = [(s, dt) for s, dt in _OP_DTYPE_CASES if s.non_128]
_NON_128_IDS = [f"{s.id}-{_DTYPE_ID[dt]}" for s, dt in _NON_128_CASES]
_NON_128_ONCE_SPECS = [s for s in _COMPILE_ONCE_SPECS if s.non_128]
# Ops that use make_elementwise_entry: exact rows for M >= 128, one runtime-count tail.
_EXACT_ROW_ELEMENTWISE_NAMES = {
    "silu",
    "exp",
    "sin",
    "cos",
    "sigmoid",
    "log",
    "neg",
    "ones_like",
    "add",
    "sub",
    "mul",
    "sigmoid_backward",
}
_EXACT_ROW_ELEMENTWISE_SPECS = [s for s in _OP_SPECS if s.name in _EXACT_ROW_ELEMENTWISE_NAMES]


def _sweep_rand(rows, h=64):
    return (torch.randn(rows, h, dtype=torch.bfloat16) / 8).to("neuron")


def _sweep_mask(rows, h=64):
    return (torch.rand(rows, h) > 0.5).to("neuron")


def _sweep_half(rows):
    """A strided ``.chunk(2, -1)`` view. The exact-row path makes it contiguous."""
    return _sweep_rand(rows, 128).chunk(2, dim=-1)[0]


# (registry name, fn(rows) -> result) for the no-recompile row sweep.
_ROW_SWEEP_CASES = [
    ("silu", lambda r: torch.nn.functional.silu(_sweep_rand(r))),
    ("add", lambda r: torch.add(_sweep_rand(r), _sweep_rand(r))),
    ("mul", lambda r: torch.mul(_sweep_rand(r), _sweep_rand(r))),
    ("where", lambda r: torch.where(_sweep_mask(r), _sweep_rand(r), _sweep_rand(r))),
    ("bitwise_or", lambda r: torch.bitwise_or(_sweep_mask(r), _sweep_mask(r))),
    ("silu", lambda r: torch.nn.functional.silu(_sweep_half(r))),
    ("mul", lambda r: torch.mul(_sweep_half(r), _sweep_half(r))),
]
_ROW_SWEEP_IDS = ["silu", "add", "mul", "where", "bitwise_or", "silu-strided", "mul-strided"]

# Rows after the out= view. One full tile covers the largest overrun a tail store can make.
_GUARD_ROWS = 128


def _guarded_out(rows, width, dtype, fill):
    """Return a ``[rows + _GUARD_ROWS, width]`` buffer filled with ``fill`` and its
    ``[rows, width]`` front view. The view is contiguous, so the dynamic path writes it
    in place, and the guard rows after it are directly after the output in memory."""
    base = torch.full((rows + _GUARD_ROWS, width), fill, dtype=dtype, device="neuron")
    return base, base[:rows]


def _guarded_case(op, rows):
    """(registry name, fn() -> result, cpu ref, base, view, fill, tol) for one guarded
    out= case. Tail-tile rows past the row count hold zeros or stale SBUF data, so an
    overrun almost certainly writes a value that differs from ``fill``."""
    h = 1024
    if op == "bitwise_or":
        a = (torch.rand(rows, h) > 0.5).to("neuron")
        b = (torch.rand(rows, h) > 0.5).to("neuron")
        base, out = _guarded_out(rows, h, torch.bool, True)
        return op, lambda: torch.bitwise_or(a, b, out=out), a.cpu() | b.cpu(), base, out, True, 0
    if op == "cat":
        a = (torch.randn(rows, h, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(rows, h // 2, dtype=torch.bfloat16) / 8).to("neuron")
        base, out = _guarded_out(rows, h + h // 2, torch.bfloat16, 7.0)
        ref = torch.cat([a.cpu(), b.cpu()], dim=-1)
        return op, lambda: torch.cat([a, b], dim=-1, out=out), ref, base, out, 7.0, 0
    x = (torch.randn(rows, h, dtype=torch.bfloat16) / 8).to("neuron")
    y = (torch.randn(rows, h, dtype=torch.bfloat16) / 8).to("neuron")
    base, out = _guarded_out(rows, h, torch.bfloat16, 7.0)
    if op == "where":
        cond = (torch.rand(rows, h) > 0.5).to("neuron")
        ref = torch.where(cond.cpu(), x.cpu(), y.cpu())
        return op, lambda: torch.where(cond, x, y, out=out), ref, base, out, 7.0, 0
    fn, tol = {"add": (torch.add, 1e-2), "sub": (torch.sub, 0)}[op]
    return op, lambda: fn(x, y, out=out), fn(x.cpu(), y.cpu()), base, out, 7.0, tol


@pytest.mark.skipif(
    not _FLAG_ON,
    reason=_FLAG_OFF_REASON,
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestDynamicNkiKernels:
    SHAPE = (1, 512, 12288)

    @pytest.fixture(autouse=True)
    def _seed_rng(self):
        # Specs' build() draw inputs from global RNG (randn/randperm). Seed per test
        # so a case is reproducible regardless of suite ordering — otherwise a draw
        # near the fp16 tolerance edge can pass alone but fail in the full suite.
        torch.manual_seed(0)

    def _bf16_neuron(self, *shapes):
        return [torch.randn(s, dtype=torch.bfloat16).to("neuron") for s in shapes]

    def test_dynamic_packed_int64_gather_compile_once(self):
        from torch_neuronx.packed_storage import packed_int64_execution_view

        def run(numel):
            values = torch.arange(numel, dtype=torch.int64)
            low = packed_int64_execution_view(values.to("neuron"))
            torch.testing.assert_close(low.cpu(), values.to(torch.int32))

        run(63)
        run(128)
        before = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        assert any("dynamic_packed_int64_gather_small--" in key for key in before)
        assert any("dynamic_packed_int64_gather--" in key for key in before)

        for numel in (1, 127, 129, 190, 218, 289, 327, 654):
            run(numel)

        after = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        assert after == before, f"dynamic numel sweep compiled new NEFFs: {after - before}"

    # ── per-op correctness: routes to dynamic kernel AND matches CPU ──
    @pytest.mark.parametrize("spec,dtype", _OP_DTYPE_CASES, ids=_OP_DTYPE_IDS)
    def test_dynamic_nki_op(self, spec, dtype):
        rtol, atol = _tol(spec, dtype)
        run_args, ref = spec.build(dtype)
        with _assert_dynamic_ran(spec.name):
            got = spec.run(*run_args).cpu()
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    # ── free-dim remainder sweep ──
    # H values hitting the remainder tile: 640=512+128, 576=512+64, 384 (single
    # short tile), 1000=512+488 (non-128 remainder). H is baked, so the kernel
    # tiles the free dim at trace time (512-wide + final short tile), no padding.
    @pytest.mark.parametrize("H", [640, 576, 384, 1000])
    @pytest.mark.parametrize("spec", _ARBITRARY_H_SPECS, ids=lambda s: s.id)
    def test_dynamic_nki_arbitrary_h(self, spec, H):  # noqa: N803
        rtol, atol = _tol(spec, torch.bfloat16)
        run_args, ref = spec.build(torch.bfloat16, h=H)
        with _assert_dynamic_ran(spec.name):
            got = spec.run(*run_args).cpu()
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    # ── single-tile sweep: rows=128 -> one tile of rows. The exact-row kernels run
    # zero full-tile trips and one 128-row tail; tile-count kernels run the
    # runtime loop (nl.fori_loop) exactly once. Guards the count==1 boundary: body must
    # execute once and cross-iteration state (m_tile_start / k_off) must be
    # initialized correctly. rows=128 is the one-tile boundary for every dynamic
    # kernel, so one case covers them all. ──
    @pytest.mark.parametrize("spec,dtype", _OP_DTYPE_CASES, ids=_OP_DTYPE_IDS)
    def test_dynamic_nki_single_tile(self, spec, dtype):
        rtol, atol = _tol(spec, dtype)
        run_args, ref = spec.build(dtype, rows=128)
        with _assert_dynamic_ran(spec.name):
            got = spec.run(*run_args).cpu()
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    # ── non-128 count sweep: exact-row kernels run without padding for M >= 128;
    # gather/scatter and sub-128 compatibility paths still pad. 129 and 255 give a
    # 1-row and a 127-row tail after one full tile; 256 gives one full tile and a
    # full 128-row tail. ──
    @pytest.mark.parametrize("rows", [200, 129, 383, 255, 256])
    @pytest.mark.parametrize("spec,dtype", _NON_128_CASES, ids=_NON_128_IDS)
    def test_dynamic_nki_non_128_count(self, spec, dtype, rows):
        rtol, atol = _tol(spec, dtype)
        run_args, ref = spec.build(dtype, rows=rows)
        with _assert_dynamic_ran(spec.name):
            got = spec.run(*run_args).cpu()
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("spec", _EXACT_ROW_ELEMENTWISE_SPECS, ids=lambda s: s.id)
    def test_dynamic_nki_elementwise_prepare_io_does_not_pad(self, spec, monkeypatch):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import elementwise

        def fail_padding(*_args, **_kwargs):
            pytest.fail("exact-row elementwise prepare_io called the padding helper")

        monkeypatch.setattr(elementwise, "_pad_or_contig", fail_padding)
        run_args, _ = spec.build(torch.bfloat16, rows=129, h=64)
        inputs, outputs, actual_m = _entry(spec.name).prepare_io(*run_args)
        assert actual_m == 129
        assert inputs[0].shape[0] == 129
        assert outputs[0].shape[0] == 129
        if spec.name == "ones_like":
            assert inputs[0] is outputs[0]

    def test_dynamic_nki_elementwise_prepare_io_pads_sub_tile(self):
        spec = next(s for s in _OP_SPECS if s.name == "silu")
        run_args, _ = spec.build(torch.bfloat16, rows=17, h=64)
        inputs, outputs, actual_m = _entry("silu").prepare_io(*run_args)
        assert actual_m == 17
        assert inputs[0].shape[0] == 128
        assert outputs[0].shape[0] == 128

    def test_dynamic_nki_runtime_row_controls_do_not_recompile(self):
        inputs = [
            (torch.randn(rows, 64, dtype=torch.bfloat16) / 8).to("neuron")
            for rows in (129, 200, 383)
        ]
        torch.nn.functional.silu(inputs[0]).cpu()
        before = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        for x in inputs[1:]:
            torch.nn.functional.silu(x).cpu()
        after = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        assert after == before, f"runtime row controls compiled new NEFFs: {after - before}"

    # ── unrolled stages: exp/log/neg/sigmoid/sub/mul (and ones_like) run several
    # full tiles in each loop trip, split over stages by shift and mask of the
    # full-tile count. 1024 -> 7 full tiles + a 128-row tail, 1025 -> 8 full tiles
    # (the bulk stage only) + 1 row, 1153 -> 9 full tiles (bulk and scalar stages)
    # + 1 row, 2047 -> 15 full tiles (every stage) + 127 rows. ──
    @pytest.mark.parametrize("rows", [1024, 1025, 1153, 2047])
    @pytest.mark.parametrize("spec", _EXACT_ROW_ELEMENTWISE_SPECS, ids=lambda s: s.id)
    def test_dynamic_nki_elementwise_unrolled_stages(self, spec, rows):
        rtol, atol = _tol(spec, torch.bfloat16)
        run_args, ref = spec.build(torch.bfloat16, rows=rows, h=512)
        with _assert_dynamic_ran(spec.name):
            got = spec.run(*run_args).cpu()
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("name, fn", _ROW_SWEEP_CASES, ids=_ROW_SWEEP_IDS)
    def test_dynamic_nki_row_sweep_does_not_recompile(self, name, fn):
        """A new row count compiles no NEFF anywhere on the path. The check uses the
        compilation cache, so it also sees a per-shape ``aten::contiguous`` on a
        strided input."""
        with _assert_dynamic_ran(name):
            fn(129).cpu()
        before = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        for rows in (200, 255, 383, 1025):
            with _assert_dynamic_ran(name):
                fn(rows).cpu()
        after = {entry["cache_key"] for entry in torch_neuronx._C._get_compilation_cache_entries()}
        assert after == before, f"{name}: a new row count compiled NEFFs: {after - before}"

    # ── out= at a non-128 count: the exact-row path now hands the caller's buffer to
    # the NEFF for any M >= 128, so the runtime-count tail writes it directly. ──
    @pytest.mark.parametrize("rows", [129, 255])
    def test_dynamic_nki_add_sub_out_non_128_count(self, rows):
        x = (torch.randn(rows, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        y = (torch.randn(rows, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        # The NaN fill shows any row that the tail store misses.
        for name, fn, tol in (("add", torch.add, 1e-2), ("sub", torch.sub, 0)):
            buf = torch.full_like(x, float("nan"))
            with _assert_dynamic_ran(name):
                got = fn(x, y, out=buf)
            assert got.data_ptr() == buf.data_ptr()
            torch.testing.assert_close(buf.cpu(), fn(x.cpu(), y.cpu()), rtol=tol, atol=tol)

    @pytest.mark.parametrize("rows", [129, 255])
    def test_dynamic_nki_where_out_non_128_count(self, rows):
        cond = (torch.rand(rows, 2048) > 0.5).to("neuron")
        a = (torch.randn(rows, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(rows, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        buf = torch.full_like(a, float("nan"))
        with _assert_dynamic_ran("where"):
            torch.where(cond, a, b, out=buf)
        torch.testing.assert_close(
            buf.cpu(), torch.where(cond.cpu(), a.cpu(), b.cpu()), rtol=0, atol=0
        )

    @pytest.mark.parametrize("rows", [129, 255])
    def test_dynamic_nki_bitwise_or_out_non_128_count(self, rows):
        a = (torch.rand(rows, 2048) > 0.5).to("neuron")
        b = (torch.rand(rows, 2048) > 0.5).to("neuron")
        buf = torch.zeros_like(a)
        with _assert_dynamic_ran("bitwise_or"):
            torch.bitwise_or(a, b, out=buf)
        torch.testing.assert_close(buf.cpu(), a.cpu() | b.cpu(), rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [129, 255])
    def test_dynamic_nki_cat_last_dim_out_non_128_count(self, rows):
        a = (torch.randn(rows, 1024, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(rows, 512, dtype=torch.bfloat16) / 8).to("neuron")
        dest = torch.full((rows, 1536), float("nan"), dtype=torch.bfloat16, device="neuron")
        with _assert_dynamic_ran("cat"):
            got = torch.cat([a, b], dim=-1, out=dest)
        assert got.data_ptr() == dest.data_ptr()
        ref = torch.cat([a.cpu(), b.cpu()], dim=-1)
        torch.testing.assert_close(dest.cpu(), ref, rtol=0, atol=0)

    # ── stores stay inside the output: CI disables the DMA bound check, and an exact-row
    # out= buffer has no padding after it, so a tail store that writes too many rows
    # would silently overwrite the next allocation. The guard rows catch that. ──
    @pytest.mark.parametrize("rows", [129, 255, 256, 383, 1025])
    @pytest.mark.parametrize("op", ["add", "sub", "where", "bitwise_or", "cat"])
    def test_dynamic_nki_out_store_stays_in_bounds(self, op, rows):
        name, fn, ref, base, out, fill, tol = _guarded_case(op, rows)
        with _assert_dynamic_ran(name):
            got = fn()
        # The NEFF must write the caller's storage, or the guard rows prove nothing.
        assert got.data_ptr() == base.data_ptr(), f"{op}: out= was not written in place"
        torch.testing.assert_close(out.cpu(), ref, rtol=tol, atol=tol)
        guard = base[rows:].cpu()
        bad = int((guard != fill).sum())
        assert bad == 0, f"{op} at {rows} rows wrote {bad} elements past the end of out="

    @pytest.mark.parametrize("rows", [1025, 1153])
    def test_dynamic_nki_ones_like_unrolled_stages(self, rows):
        # Eight full tiles use only the bulk stage; nine also use the scalar stage.
        x = torch.empty(rows, 2048, dtype=torch.bfloat16, device="neuron")
        with _assert_dynamic_ran("ones_like"):
            got = torch.ones_like(x).cpu()
        torch.testing.assert_close(got, torch.ones_like(got), rtol=0, atol=0)

    def test_dynamic_nki_runtime_scalar_cache_is_lru_bounded(self, monkeypatch):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels import adapter_utils

        cache = adapter_utils._RUNTIME_SCALAR_CACHE
        original = cache.copy()
        cache.clear()
        monkeypatch.setattr(adapter_utils, "_RUNTIME_SCALAR_CACHE_MAX_SIZE", 2)
        device = torch.device("cpu")
        key1 = (1, "cpu", -1)
        key2 = (2, "cpu", -1)

        try:
            one = adapter_utils._runtime_scalar_tensor(1, device)
            adapter_utils._runtime_scalar_tensor(2, device)
            assert adapter_utils._runtime_scalar_tensor(1, device) is one

            adapter_utils._runtime_scalar_tensor(3, device)
            assert list(cache) == [key1, (3, "cpu", -1)]
            assert key2 not in cache
        finally:
            cache.clear()
            cache.update(original)

    def test_dynamic_nki_bespoke_prepare_io_does_not_pad(self, monkeypatch):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import (
            bitwise,
            concat,
            matmul,
            matmul_k,
            reduction,
            silu_bwd,
            where,
        )

        def fail_padding(*_args, **_kwargs):
            pytest.fail("exact-row prepare_io called the padding helper")

        monkeypatch.setattr(concat, "_pad_or_contig", fail_padding)
        monkeypatch.setattr(matmul, "_pad_rows_to", fail_padding)
        monkeypatch.setattr(matmul_k, "_pad_rows_to", fail_padding)
        monkeypatch.setattr(reduction, "_pad_or_contig", fail_padding)
        monkeypatch.setattr(silu_bwd, "_pad_or_contig", fail_padding)
        monkeypatch.setattr(where, "_pad_or_contig", fail_padding)
        monkeypatch.setattr(bitwise, "_pad_or_contig", fail_padding)

        a = torch.randn(129, 64, dtype=torch.bfloat16).to("neuron")
        b = torch.randn(129, 32, dtype=torch.bfloat16).to("neuron")
        cat_inputs, cat_outputs, _ = concat._prepare_cat_io([a, b], dim=-1)
        assert cat_inputs[0].shape[0] == cat_outputs[0].shape[0] == 129

        weight = torch.randn(64, 128, dtype=torch.bfloat16).to("neuron")
        mm_inputs, mm_outputs, _ = matmul._prepare_mm_io(a, weight)
        assert mm_inputs[0].shape[0] == mm_outputs[0].shape[0] == 129

        lhs = torch.randn(128, 129, dtype=torch.bfloat16).to("neuron")
        rhs = torch.randn(129, 128, dtype=torch.bfloat16).to("neuron")
        mmk_inputs, _, _ = matmul_k._prepare_mm_k_io(lhs, rhs)
        assert mmk_inputs[0].shape[0] == mmk_inputs[1].shape[0] == 129

        grad = torch.randn(129, 64, dtype=torch.bfloat16).to("neuron")
        sb_inputs, sb_outputs, _ = silu_bwd._prepare_silu_bwd_io(grad, a)
        assert sb_inputs[0].shape[0] == sb_outputs[0].shape[0] == 129

        sum_inputs, sum_outputs, _ = reduction._prepare_sum_io(a, dim=-1)
        assert sum_inputs[0].shape[0] == sum_outputs[0].shape[0] == 129

        condition = (torch.rand(129, 64) > 0.5).to("neuron")
        where_inputs, where_outputs, _ = where._prepare_io(condition, a, grad)
        assert where_inputs[0].shape[0] == where_outputs[0].shape[0] == 129

        mask_b = (torch.rand(129, 64) > 0.5).to("neuron")
        bit_inputs, bit_outputs, _ = bitwise._prepare_io(condition, mask_b)
        assert bit_inputs[0].shape[0] == bit_outputs[0].shape[0] == 129

    # ── compile-once-per-shape sweep ──
    @pytest.mark.parametrize("spec", _COMPILE_ONCE_SPECS, ids=lambda s: s.id)
    def test_dynamic_nki_compile_once(self, spec):
        """Compile for one M, run on other Ms without recompiling — the
        warm-restart / MoE-routing scenario. Runs at every M while one (H, dtype)
        stays one NEFF (compiled count grows <=1)."""
        entry = _entry(spec.name)
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        ms = (128, 256, 512)
        for m in ms:
            run_args, _ = spec.build(torch.bfloat16, rows=m, h=2048)
            spec.run(*run_args).cpu()

        # ran at every M ...
        assert entry._exec_count - exec_before == len(
            ms
        ), f"dynamic {spec.name} did not run for every M"
        assert entry._exec_ms.issuperset(
            set(ms)
        ), f"expected to execute at Ms {set(ms)}, saw {entry._exec_ms}"
        # ... but one (H, dtype) is one compile_key -> <=1 NEFF added.
        assert len(entry._compiled) - compiled_before <= 1, "recompiled across M values"

    # ── non-128 counts don't recompile: the row count is not in the compile_key,
    # so distinct non-128 counts (distinct tile counts and tails) reuse one NEFF. This
    # is the recompile-avoidance guarantee for realistic (unfloored) routing. ──
    @pytest.mark.parametrize("spec", _NON_128_ONCE_SPECS, ids=lambda s: s.id)
    def test_dynamic_nki_non_128_no_recompile(self, spec):
        entry = _entry(spec.name)
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        # 100/200/300 -> three distinct tile counts; min_rows drops the sub-tile one.
        rows = tuple(m for m in (100, 200, 300) if m >= spec.min_rows)
        for m in rows:
            run_args, _ = spec.build(torch.bfloat16, rows=m, h=2048)
            spec.run(*run_args).cpu()

        assert entry._exec_count - exec_before == len(
            rows
        ), f"dynamic {spec.name} did not run for every non-128 count"
        assert entry._exec_ms.issuperset(
            set(rows)
        ), f"expected exec at actual (unpadded) counts {set(rows)}, saw {entry._exec_ms}"
        # Dynamic dim is not in compile_key -> one (H, dtype) is one NEFF.
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "recompiled across non-128 counts (padded dim leaked into compile_key?)"

    # ── comparison-specific: plan shapes, arbitrary M, NEFF reuse, overloads ──
    _CMP_FNS: ClassVar = {
        "ge": torch.ge,
        "lt": torch.lt,
        "ne": torch.ne,
        "le": torch.le,
        "eq": torch.eq,
    }

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_plan_shapes(self, name):
        """The plan's shapes: [1, seq] and 1-D collapse to [numel, 1], [rows, H]
        keeps the last dim as H."""
        fn = self._CMP_FNS[name]
        for shape in ((1, 512), (512,), (6144, 720)):
            x = (torch.randn(*shape, dtype=torch.bfloat16) / 8).to("neuron")
            with _assert_dynamic_ran(name):
                got = fn(x, 0.0).cpu()
            torch.testing.assert_close(got, fn(x.cpu().float(), 0.0), rtol=0, atol=0)

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_arbitrary_m_no_pad(self, name):
        """Any M >= 128, no padding: the tail tile covers the remainder. rem=1 and
        rem=127 included; the whole sweep must stay on one NEFF."""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        compiled_before = len(entry._compiled)
        for m in (128, 129, 200, 255, 256, 383, 512, 1001):
            x = (torch.randn(m, 2048, dtype=torch.bfloat16) / 8).to("neuron")
            with _assert_dynamic_ran(name):
                got = fn(x, 0.0).cpu()
            torch.testing.assert_close(got, fn(x.cpu().float(), 0.0), rtol=0, atol=0, msg=f"M={m}")
        assert len(entry._compiled) - compiled_before <= 1, "recompiled across M values"

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_m_below_one_tile_declines(self, name):
        """M < 128 leaves no room for the tail tile -> declined."""
        fn = self._CMP_FNS[name]
        x = (torch.randn(4, 8, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped(name):
            got = fn(x, 0.0).cpu()
        torch.testing.assert_close(got, fn(x.cpu().float(), 0.0), rtol=0, atol=0)

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_no_recompile_on_seqlen(self, name):
        """Warm-restart scenario: same op, different seq length (plan #8/#10 go
        512 -> 4096). One NEFF, including seq lengths that are not 128-multiples."""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        seqs = (512, 4096, 777, 4097, 256)
        for seq in seqs:
            x = (torch.randn(1, seq, dtype=torch.bfloat16) / 8).to("neuron")
            got = fn(x, 0.0).cpu()
            torch.testing.assert_close(
                got, fn(x.cpu().float(), 0.0), rtol=0, atol=0, msg=f"seq={seq}"
            )
        assert entry._exec_count - exec_before == len(seqs), f"{name} skipped a seq"
        assert len(entry._compiled) - compiled_before <= 1, f"{name}: recompiled across seq lengths"

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_scalar_no_recompile(self, name):
        """The threshold is a runtime operand, not baked: distinct scalars must NOT
        add NEFFs. (H is unique to this test so sibling tests can't mask a miss.)"""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        h = 1234  # no sibling spec uses this H
        x = (torch.randn(256, h, dtype=torch.bfloat16) / 8).to("neuron")
        fn(x, 0.0).cpu()  # compile the (h, bf16) NEFF
        compiled_before = len(entry._compiled)
        for other in (0.3, -1.5, 7.25, 0.0):
            got = fn(x, other).cpu()
            torch.testing.assert_close(
                got, fn(x.cpu().float(), other), rtol=0, atol=0, msg=f"other={other}"
            )
        assert len(entry._compiled) == compiled_before, (
            f"{name}: a distinct threshold compiled a new NEFF -- the scalar leaked "
            f"into the compile_key"
        )

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_tensor_plan_shapes(self, name):
        """The .Tensor overload on the plan's shapes, including the 1-D / [1, seq] cases that
        collapse to [numel, 1]."""
        fn = self._CMP_FNS[name]
        for shape in ((1, 512), (512,), (6144, 720), (1001, 313)):
            x = (torch.randn(*shape, dtype=torch.bfloat16) / 8).to("neuron")
            y = (torch.randn(*shape, dtype=torch.bfloat16) / 8).to("neuron")
            with _assert_dynamic_ran(name):
                got = fn(x, y).cpu()
            expected = fn(x.cpu().float(), y.cpu().float())
            torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=f"shape={shape}")

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_tensor_no_recompile_on_seqlen(self, name):
        """Warm restart: one NEFF across seq lengths, 128-multiples or not."""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        seqs = (512, 4096, 777, 4097, 256)
        for seq in seqs:
            x = (torch.randn(seq, 128, dtype=torch.bfloat16) / 8).to("neuron")
            y = (torch.randn(seq, 128, dtype=torch.bfloat16) / 8).to("neuron")
            got = fn(x, y).cpu()
            expected = fn(x.cpu().float(), y.cpu().float())
            torch.testing.assert_close(got, expected, rtol=0, atol=0, msg=f"seq={seq}")
        assert entry._exec_count - exec_before == len(seqs), f"{name} skipped a seq"
        assert len(entry._compiled) - compiled_before <= 1, f"{name}: recompiled across seqs"

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_overloads_are_separate_neffs(self, name):
        """Scalar and tensor `other` are different kernels, so the overload must be in the
        compile_key -- one NEFF each."""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        h = 1178  # unique to this test, so sibling specs can't mask a miss
        x = (torch.randn(256, h, dtype=torch.bfloat16) / 8).to("neuron")
        y = (torch.randn(256, h, dtype=torch.bfloat16) / 8).to("neuron")
        keys_before = set(entry._compiled)
        fn(x, 0.0).cpu()
        fn(x, y).cpu()
        added = set(entry._compiled) - keys_before
        assert added == {(h, torch.bfloat16, False), (h, torch.bfloat16, True)}, added

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_tensor_operand_declines(self, name):
        """Operands one access pattern can't read: broadcast shape, dtype mismatch, or a 0-d
        device tensor (reading its value would sync)."""
        fn = self._CMP_FNS[name]
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        others = (
            torch.randn(1, 2048, dtype=torch.bfloat16).to("neuron"),  # broadcast
            torch.randn(256, 2048, dtype=torch.float32).to("neuron"),  # dtype mismatch
            torch.tensor(0.5, dtype=torch.bfloat16).to("neuron"),  # 0-d on device
        )
        for other in others:
            assert not _entry(name).can_handle(x, other), f"took {tuple(other.shape)}"
            with _assert_dynamic_skipped(name):
                got = fn(x, other).cpu()
            expected = fn(x.cpu().float(), other.cpu().float())
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_nonfinite_declines(self, name):
        """NaN/inf compare semantics on the ALU are unverified -> declined."""
        fn = self._CMP_FNS[name]
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        for other in (float("nan"), float("inf")):
            with _assert_dynamic_skipped(name):
                fn(x, other).cpu()

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_out_writes_in_place(self, name):
        """Unpadded, so the kernel writes into out= directly -- result aliases it."""
        fn = self._CMP_FNS[name]
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        buf = torch.empty(256, 2048, dtype=torch.bool).to("neuron")
        with _assert_dynamic_ran(name):
            res = fn(x, 0.0, out=buf)
        assert res.data_ptr() == buf.data_ptr(), "out= was not written in place"
        torch.testing.assert_close(buf.cpu(), fn(x.cpu().float(), 0.0), rtol=0, atol=0)

    @pytest.mark.parametrize("name", _CMP_NAMES)
    def test_dynamic_nki_compare_noncontiguous_out_is_honored(self, name):
        """out= must hold the result and be the returned tensor (the `Tensor(a!) out`
        contract), non-contiguous included. can_handle declines a dest it can't alias --
        serving it means a stride-keyed copy_ back -- so the static lowering honours it."""
        fn = self._CMP_FNS[name]
        entry = _entry(name)
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")

        # transposed view, pre-zeroed so a missed write is deterministically detectable
        buf = torch.zeros(2048, 256, dtype=torch.bool).to("neuron").t()
        assert buf.shape == (256, 2048) and not buf.is_contiguous()

        assert not entry.can_handle(x, 0.0, out=buf), "can_handle took a dest it can't alias"
        assert entry.can_handle(x, 0.0, out=buf.contiguous())

        with _assert_dynamic_skipped(name):
            res = fn(x, 0.0, out=buf)
        expected = fn(x.cpu().float(), 0.0)
        torch.testing.assert_close(res.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)
        assert res.data_ptr() == buf.data_ptr(), "out= was not written in place"

    def test_dynamic_nki_ctrl_tensor_layouts(self):
        """The full tiles stop before the tail, except for an unroll of 4+ at a multiple of 512."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
            _ctrl_tensor,
        )

        cases = {128: [0, 0, 0], 300: [2, 2, 172], 512: [3, 4, 384], 2048: [15, 16, 1920]}
        for m, want in cases.items():
            assert _ctrl_tensor(m, torch.device("cpu")).flatten().tolist() == want, m

    def test_dynamic_nki_barrier_free_flags_only_for_tested_kernels(self, monkeypatch):
        """Only the kernels that are tested with the barrier-free flags compile with them."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
            _BARRIER_FREE_CC_FLAGS,
        )

        compile_graph = torch_neuronx._C.compile_graph
        flags = []

        def record(cache_key, hlo_bytes, has_collectives, **kwargs):
            flags.append(kwargs.get("extra_args", ""))
            return compile_graph(cache_key, hlo_bytes, has_collectives, **kwargs)

        monkeypatch.setattr(torch_neuronx._C, "compile_graph", record)
        x = (torch.randn(300, 512, dtype=torch.bfloat16) / 8).to("neuron")
        mask = (torch.rand(300, 512) > 0.5).to("neuron")
        cases = (
            ("lt", lambda: torch.lt(x, 0.0), True),
            ("div", lambda: torch.div(x, 3.0), True),
            ("logical_and", lambda: torch.logical_and(mask, mask), True),
            ("mul", lambda: x * x, False),
        )
        for name, fn, barrier_free in cases:
            _entry(name)._compiled.clear()
            flags.clear()
            with _assert_dynamic_ran(name):
                fn().cpu()
            assert flags, f"{name} did not compile"
            assert (_BARRIER_FREE_CC_FLAGS in flags[-1]) == barrier_free, name

    # ── add-specific declining / routing (not in the op table) ──
    # ── logical_and: two kernels behind one entry (bool packed / float mask) ──
    def test_dynamic_nki_logical_and_plan_shape(self):
        """Plan #56: [6144, 720] bool masks, warm -> cold row count on one NEFF. A 1-byte operand
        load with a dynamic offset is exactly what the int16 view exists to fix."""
        entry = _entry("logical_and")
        compiled_before = len(entry._compiled)
        for rows in (6144, 12288, 6145):
            a = torch.rand(rows, 720) > 0.5
            b = torch.rand(rows, 720) > 0.5
            with _assert_dynamic_ran("logical_and"):
                got = torch.logical_and(a.to("neuron"), b.to("neuron")).cpu()
            ref = torch.logical_and(a, b)
            torch.testing.assert_close(got, ref, rtol=0, atol=0, msg=f"rows={rows}")
        assert len(entry._compiled) - compiled_before <= 1, "recompiled across row counts"

    def test_dynamic_nki_logical_and_odd_h_declines_for_bool_only(self):
        """The int16 view needs an even H; float operands load at full width, so odd H is fine."""
        entry = _entry("logical_and")
        a_bool = (torch.rand(256, 721) > 0.5).to("neuron")
        b_bool = (torch.rand(256, 721) > 0.5).to("neuron")
        assert not entry.can_handle(a_bool, b_bool)
        with _assert_dynamic_skipped("logical_and"):
            got = torch.logical_and(a_bool, b_bool).cpu()
        torch.testing.assert_close(got, torch.logical_and(a_bool.cpu(), b_bool.cpu()))

        a = (torch.randn(256, 721, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(256, 721, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_ran("logical_and"):
            got = torch.logical_and(a, b).cpu()
        torch.testing.assert_close(got, torch.logical_and(a.cpu(), b.cpu()), rtol=0, atol=0)

    def test_dynamic_nki_logical_and_mixed_dtype_declines(self):
        """One access pattern serves both operands, so a promoted bool/float pair declines."""
        entry = _entry("logical_and")
        a = (torch.rand(256, 720) > 0.5).to("neuron")
        b = (torch.randn(256, 720, dtype=torch.bfloat16) / 8).to("neuron")
        assert not entry.can_handle(a, b)
        with _assert_dynamic_skipped("logical_and"):
            got = torch.logical_and(a, b).cpu()
        torch.testing.assert_close(got, torch.logical_and(a.cpu(), b.cpu()), rtol=0, atol=0)

    @pytest.mark.parametrize("bool_operands", [True, False], ids=["bool", "float"])
    def test_dynamic_nki_logical_and_out_writes_in_place(self, bool_operands):
        """Nothing is padded, so out= backs the output directly -- including the bool dest the
        packed kernel writes through an int16 view."""
        if bool_operands:
            a = (torch.rand(256, 720) > 0.5).to("neuron")
            b = (torch.rand(256, 720) > 0.5).to("neuron")
        else:
            a = (torch.randn(256, 720, dtype=torch.bfloat16) / 8).to("neuron")
            b = (torch.randn(256, 720, dtype=torch.bfloat16) / 8).to("neuron")
        buf = torch.empty(256, 720, dtype=torch.bool).to("neuron")
        with _assert_dynamic_ran("logical_and"):
            res = torch.logical_and(a, b, out=buf)
        assert res.data_ptr() == buf.data_ptr(), "out= was not written in place"
        torch.testing.assert_close(buf.cpu(), torch.logical_and(a.cpu(), b.cpu()), rtol=0, atol=0)

    # ── div: three divisor forms, one NEFF each ──
    def test_dynamic_nki_div_plan_shapes(self):
        """Plan #38's [512,4] / [512,1] and larger reruns: one NEFF for every row count."""
        entry = _entry("div")
        compiled_before = len(entry._compiled)
        for rows in (512, 4096, 513):
            x = torch.randn(rows, 4, dtype=torch.bfloat16) / 8
            d = (torch.randn(rows, 1, dtype=torch.bfloat16) / 8).abs() + 0.05
            with _assert_dynamic_ran("div"):
                got = torch.div(x.to("neuron"), d.to("neuron")).cpu()
            ref = (x.float() * d.float().reciprocal()).to(torch.bfloat16)
            torch.testing.assert_close(got, ref, rtol=0, atol=0, msg=f"rows={rows}")
        assert len(entry._compiled) - compiled_before <= 1, "recompiled across row counts"

    def test_dynamic_nki_div_scalar_no_recompile(self):
        """The divisor column is a runtime operand, so distinct scalars must not add NEFFs. H is
        unique to this test so sibling specs can't mask a miss."""
        entry = _entry("div")
        h = 1102
        x = (torch.randn(256, h, dtype=torch.bfloat16) / 8).to("neuron")
        torch.div(x, 2.0).cpu()  # compile the (h, bf16, scalar) NEFF
        compiled_before = len(entry._compiled)
        for other in (0.3, -1.5, 7.25, 2.0):
            got = torch.div(x, other).cpu()
            ref = (x.cpu().float() * (1.0 / other)).to(torch.bfloat16)
            torch.testing.assert_close(got, ref, rtol=0, atol=0, msg=f"other={other}")
        assert len(entry._compiled) == compiled_before, "a distinct divisor compiled a NEFF"

    @pytest.mark.parametrize("dtype", _DTYPES, ids=[_DTYPE_ID[d] for d in _DTYPES])
    def test_dynamic_nki_div_accuracy(self, dtype):
        """a * reciprocal(b) in fp32 lands on the correctly rounded quotient exactly for
        bf16/fp16, and within one ULP for fp32 (the reciprocal's own rounding)."""
        x = torch.randn(256, 512, dtype=dtype) / 8
        y = (torch.randn(256, 512, dtype=dtype) / 8).abs() + 0.05
        with _assert_dynamic_ran("div"):
            got = torch.div(x.to("neuron"), y.to("neuron")).cpu()
        exact = (x.double() / y.double()).to(dtype)
        if dtype is torch.float32:
            torch.testing.assert_close(got, exact, rtol=2**-23, atol=0)
        else:
            torch.testing.assert_close(got, exact, rtol=0, atol=0)

    @pytest.mark.parametrize("form", ["tensor", "row"])
    def test_dynamic_nki_div_matches_static_lowering(self, form):
        """Bit-for-bit against the default lowering, which does the same recip-then-multiply.
        Not the scalar form: static rounds the divisor to the operand dtype first, the dynamic
        path keeps the fp32 value (and is the closer of the two)."""
        x = torch.randn(300, 256, dtype=torch.bfloat16) / 8
        shape = (300, 256) if form == "tensor" else (300, 1)
        y = (torch.randn(*shape, dtype=torch.bfloat16) / 8).abs() + 0.05
        xn, yn = x.to("neuron"), y.to("neuron")
        entry = _entry("div")
        with _assert_dynamic_ran("div"):
            dynamic = torch.div(xn, yn).cpu()
        # Look the entry up before the toggle: get_dynamic_nki_entry is itself flag-gated.
        exec_before = entry._exec_count
        with _static_lowering():
            static = torch.div(xn, yn).cpu()
        assert entry._exec_count == exec_before, "flag off but the dynamic kernel still ran"
        torch.testing.assert_close(dynamic, static, rtol=0, atol=0)

    @pytest.mark.parametrize("divisors", ["in_range", "with_pos_zero", "with_neg_zero", "special"])
    def test_dynamic_nki_div_bf16_matches_torch(self, divisors):
        """The fast bf16 path is exact for 2**-43 to 2**40 and +0.0. Other divisors take the
        exact redo, so every normal divisor matches torch."""
        low, high = (-126, 128) if divisors == "special" else (-40, 39)
        k = torch.randint(low, high, (256, 512)).float()
        sign = torch.where(torch.rand(256, 512) < 0.5, -1, 1)
        y = (1 + torch.rand(256, 512)) * torch.exp2(k) * sign
        if divisors == "with_pos_zero":
            y[torch.rand(256, 512) < 0.01] = 0.0
        elif divisors == "with_neg_zero":
            y[torch.rand(256, 512) < 0.01] = -0.0
        elif divisors == "special":
            for i, v in enumerate((0.0, -0.0, float("inf"), float("-inf"), float("nan"))):
                y[i::7] = v
        x = torch.randn(256, 512) * 4
        x[::5] = 0.0
        xb, yb = x.to(torch.bfloat16), y.to(torch.bfloat16)
        with _assert_dynamic_ran("div"):
            got = torch.div(xb.to("neuron"), yb.to("neuron")).cpu()
        torch.testing.assert_close(got, torch.div(xb, yb), rtol=0, atol=0, equal_nan=True)

    def test_dynamic_nki_div_by_zero_matches_torch(self):
        """The ALU produces inf / -inf / nan just as torch does, so a zero divisor needs no gate."""
        x = torch.tensor([[1.0, -2.0, 0.0, 3.0]] * 256, dtype=torch.float32)
        z = torch.zeros(256, 4, dtype=torch.float32)
        with _assert_dynamic_ran("div"):
            got = torch.div(x.to("neuron"), z.to("neuron")).cpu()
        torch.testing.assert_close(got, torch.div(x, z), rtol=0, atol=0, equal_nan=True)

    def test_dynamic_nki_div_declines(self):
        """rounding_mode, a 0-d device tensor divisor (reading it would sync), and a broadcast
        the kernel can't tile."""
        entry = _entry("div")
        x = (torch.randn(256, 64, dtype=torch.bfloat16) / 8).to("neuron")
        assert not entry.can_handle(x, 2.0, rounding_mode="floor")
        assert not entry.can_handle(x, torch.tensor(2.0, dtype=torch.bfloat16).to("neuron"))
        assert not entry.can_handle(x, (torch.randn(1, 64, dtype=torch.bfloat16)).to("neuron"))
        with _assert_dynamic_skipped("div"):
            got = torch.div(x, 2.0, rounding_mode="floor").cpu()
        torch.testing.assert_close(got, torch.div(x.cpu(), 2.0, rounding_mode="floor"))

    def test_dynamic_nki_div_out_writes_in_place(self):
        """Unpadded, so the kernel writes into out= directly -- result aliases it."""
        x = (torch.randn(256, 720, dtype=torch.bfloat16) / 8).to("neuron")
        buf = torch.empty(256, 720, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("div"):
            res = torch.div(x, 3.5, out=buf)
        assert res.data_ptr() == buf.data_ptr(), "out= was not written in place"
        ref = (x.cpu().float() * (1.0 / 3.5)).to(torch.bfloat16)
        torch.testing.assert_close(buf.cpu(), ref, rtol=0, atol=0)

    def test_dynamic_nki_div_out_aliasing_an_operand_declines(self):
        """The tail can divide a row two times, so an out= that shares memory with an operand
        takes the static lowering."""
        entry = _entry("div")
        for m in (256, 300, 2048):
            x = torch.randn(m, 512, dtype=torch.bfloat16) / 8
            y = (torch.randn(m, 512, dtype=torch.bfloat16) / 8).abs() + 0.05
            xn, yn = x.to("neuron"), y.to("neuron")
            assert not entry.can_handle(xn, yn, out=xn)
            assert not entry.can_handle(xn, yn, out=yn)
            with _assert_dynamic_skipped("div"):
                torch.div(xn, yn, out=xn)
            ref = (x.float() * y.float().reciprocal()).to(torch.bfloat16)
            torch.testing.assert_close(xn.cpu(), ref, rtol=0, atol=0, msg=f"M={m}")

    def test_dynamic_nki_div_scalar_tensor_dividend_declines(self):
        """A 0-d scalar dividend has no last dim; can_handle must decline it (not raise)
        and fall back to the static lowering."""
        entry = _entry("div")
        x = torch.tensor(7.5, dtype=torch.bfloat16).to("neuron")  # 0-dim, dim()==0
        assert x.dim() == 0
        # can_handle must not raise and must decline (scalar -> M=1 < _TILE_M).
        assert not entry.can_handle(x, 2.0)
        with _assert_dynamic_skipped("div"):
            got = torch.div(x, 2.0).cpu()
        torch.testing.assert_close(got, torch.div(x.cpu(), 2.0))

    def test_dynamic_nki_add_alpha_declines(self):
        # alpha != 1 can't be honored by the a+b kernel -> can_handle rejects -> fallback.
        x, y = self._bf16_neuron(self.SHAPE, self.SHAPE)
        with _assert_dynamic_skipped("add"):
            out = torch.add(x, y, alpha=2).cpu()
        torch.testing.assert_close(out, x.cpu() + 2 * y.cpu(), rtol=1e-2, atol=1e-2)

    def test_dynamic_nki_add_alpha_one_routes(self):
        # alpha == 1 (default) -> dynamic path handles it.
        x, y = self._bf16_neuron(self.SHAPE, self.SHAPE)
        with _assert_dynamic_ran("add"):
            out = torch.add(x, y, alpha=1).cpu()
        torch.testing.assert_close(out, x.cpu() + y.cpu(), rtol=1e-2, atol=1e-2)

    def test_dynamic_nki_add_out_writes_in_place(self):
        # out= is the destination buffer; dynamic path writes into it.
        x, y = self._bf16_neuron(self.SHAPE, self.SHAPE)
        buf = torch.empty_like(x)
        with _assert_dynamic_ran("add"):
            torch.add(x, y, out=buf)
        torch.testing.assert_close(buf.cpu(), x.cpu() + y.cpu(), rtol=1e-2, atol=1e-2)

    # These two assert bit-exactness (rtol=atol=0): a single bf16 subtract of the
    # same two bf16 inputs is one correctly-rounded op on both CPU and Neuron, so
    # there is no accumulation to accrue error. A tolerance here would only mask a
    # real dispatch/indexing bug (e.g. a mis-tiled or partially-written result).
    def test_dynamic_nki_sub_alpha_declines(self):
        # alpha != 1 can't be honored by the a-b kernel -> can_handle rejects -> fallback.
        x, y = self._bf16_neuron(self.SHAPE, self.SHAPE)
        with _assert_dynamic_skipped("sub"):
            out = torch.sub(x, y, alpha=2).cpu()
        torch.testing.assert_close(out, x.cpu() - 2 * y.cpu(), rtol=0, atol=0)

    def test_dynamic_nki_sub_out_writes_in_place(self):
        # out= is the destination buffer; dynamic path writes into it.
        x, y = self._bf16_neuron(self.SHAPE, self.SHAPE)
        buf = torch.empty_like(x)
        with _assert_dynamic_ran("sub"):
            torch.sub(x, y, out=buf)
        torch.testing.assert_close(buf.cpu(), x.cpu() - y.cpu(), rtol=0, atol=0)

    # ── sum-specific: N-D last-dim reduce flattens leading dims; non-last / dtype
    # / all-reduce decline to the default lowering ──
    @pytest.mark.parametrize("shape", [(256, 2048), (2, 256, 2048), (1, 128, 2048)])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_dynamic_nki_sum_last_dim_nd(self, shape, keepdim):
        # last-dim reduce of a 2-D+ input: leading dims flatten to M, kernel runs,
        # output shape matches torch (fp32-accumulated ref to match the kernel).
        x = torch.randn(*shape, dtype=torch.bfloat16) / 8
        ref = x.float().sum(dim=-1, keepdim=keepdim).to(torch.bfloat16)
        with _assert_dynamic_ran("sum"):
            got = x.to("neuron").sum(dim=-1, keepdim=keepdim).cpu()
        assert got.shape == ref.shape, f"{got.shape} != {ref.shape}"
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    def test_dynamic_nki_sum_non_last_dim_declines(self):
        # reducing a non-last dim isn't the [M, H] free-dim reduce -> fallback.
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("sum"):
            got = x.sum(dim=0).cpu()
        torch.testing.assert_close(got, x.cpu().float().sum(dim=0).bfloat16(), rtol=1e-2, atol=1e-2)

    def test_dynamic_nki_sum_all_reduce_declines(self):
        # dim=None (reduce every dim) isn't a single free-dim reduce -> fallback.
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("sum"):
            x.sum()

    def test_dynamic_nki_sum_resizes_empty_out(self):
        # logsumexp calls sum.IntList_out with an empty out= tensor.
        x = torch.randn(2, 256, 2048) / 8
        with _assert_dynamic_ran("sum"):
            got = torch.logsumexp(x.to("neuron"), dim=-1).cpu()
        torch.testing.assert_close(got, torch.logsumexp(x, dim=-1), rtol=1e-4, atol=1e-4)
        out = torch.empty(0, device="neuron")
        with _assert_dynamic_ran("sum"):
            torch.sum(x.to("neuron"), dim=-1, out=out)
        assert out.shape == (2, 256)
        torch.testing.assert_close(out.cpu(), x.sum(dim=-1), rtol=1e-4, atol=1e-4)

    # ── cat-specific, two shapes. FREE DIM: 2-input last-dim concat (backward of
    # .chunk(2, -1)) on one NEFF; N-D flattens leading dims; unequal widths OK; >2
    # tensors and dtype-or-lead mismatch decline. ROW DIM: K-input dim-0 concat
    # (TorchTitan's MoE for-loop) as K composite copies, so no row count is baked, or as
    # one fused NEFF when every source has a single row;
    # a strided input or any middle dim declines. ──
    @pytest.mark.parametrize(
        "shape_a,shape_b",
        [
            ((256, 2048), (256, 2048)),  # equal widths (the .chunk(2) case)
            ((256, 2048), (256, 1024)),  # unequal widths
            ((2, 256, 1024), (2, 256, 1024)),  # 3-D: leading dims flatten
        ],
    )
    def test_dynamic_nki_cat_last_dim(self, shape_a, shape_b):
        a = torch.randn(*shape_a, dtype=torch.bfloat16) / 8
        b = torch.randn(*shape_b, dtype=torch.bfloat16) / 8
        ref = torch.cat([a, b], dim=-1)
        with _assert_dynamic_ran("cat"):
            got = torch.cat([a.to("neuron"), b.to("neuron")], dim=-1).cpu()
        assert got.shape == ref.shape, f"{got.shape} != {ref.shape}"
        # concat is pure data movement — bit-exact, no accumulation.
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [256, 129, 383])
    def test_dynamic_nki_cat_non_128_count(self, rows):
        # M >= 128 goes to the kernel unpadded; the runtime-count tail covers the ragged rows.
        a = torch.randn(rows, 1024, dtype=torch.bfloat16) / 8
        b = torch.randn(rows, 1024, dtype=torch.bfloat16) / 8
        ref = torch.cat([a, b], dim=-1)
        with _assert_dynamic_ran("cat"):
            got = torch.cat([a.to("neuron"), b.to("neuron")], dim=-1).cpu()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_three_tensors_declines(self):
        # kernel concatenates exactly two operands -> 3-tensor cat falls back.
        ts = [torch.randn(256, 1024, dtype=torch.bfloat16).to("neuron") for _ in range(3)]
        with _assert_dynamic_skipped("cat"):
            got = torch.cat(ts, dim=-1).cpu()
        torch.testing.assert_close(got, torch.cat([t.cpu() for t in ts], dim=-1), rtol=0, atol=0)

    @pytest.mark.parametrize(
        "counts,width",
        [
            ([400, 500, 383], 352),  # DSv3 per-expert rows, w1/w3 width (1408/TP4)
            ([128, 129, 384, 1024], 2048),  # DSv3 w2 width
            ([37, 400, 60, 511], 352),  # sub-tile blocks mixed with full ones
            ([8, 17, 120], 352),  # every block below one tile
            ([0, 400, 0, 250], 2048),  # an empty expert contributes no rows
            ([1, 400, 129], 352),  # a 1-row block: one token routed to an expert
        ],
    )
    def test_dynamic_nki_cat_row_dim(self, counts, width):
        """dim-0 concat of K same-width blocks — TorchTitan's MoE for-loop
        ``cat([chunk_e @ w_e ...], dim=0)``. Bit-exact: a concat does no arithmetic."""
        parts = [_exact_src(n, width, torch.bfloat16) for n in counts]
        ref = torch.cat(parts, dim=0)
        with _assert_dynamic_ran("cat"):
            got = torch.cat([p.to("neuron") for p in parts], dim=0).cpu()
        assert got.shape == ref.shape, f"{got.shape} != {ref.shape}"
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_row_dim_3d(self):
        """Dims after the first flatten into the row width."""
        parts = [_exact_src(n, 8 * 256, torch.bfloat16).reshape(n, 8, 256) for n in (300, 411)]
        ref = torch.cat(parts, dim=0)
        with _assert_dynamic_ran("cat"):
            got = torch.cat([p.to("neuron") for p in parts], dim=0).cpu()
        assert got.shape == ref.shape, f"{got.shape} != {ref.shape}"
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_row_dim_no_recompile(self):
        """The point of the composite path: 64 blocks with fresh row counts compile
        nothing. The static lowering keys on ALL K counts -> 2 NEFFs per new routing."""
        import random

        import torch_neuronx._C as _C

        rng = random.Random(0)

        def step():
            for width in (352, 2048):
                counts = [rng.randint(1, 480) for _ in range(64)]
                parts = [
                    (torch.randn(n, width, dtype=torch.bfloat16) / 8).to("neuron") for n in counts
                ]
                assert torch.cat(parts, dim=0).shape == (sum(counts), width)

        step()  # warm: one copy NEFF per width
        for width in (352, 2048):  # plus the 1-row block's fixed [1, H] fallback
            blocks = [
                (torch.randn(n, width, dtype=torch.bfloat16) / 8).to("neuron") for n in (1, 200)
            ]
            torch.cat(blocks, dim=0)
        before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
        for _ in range(3):
            step()
        new = {e["cache_key"] for e in _C._get_compilation_cache_entries()} - before
        assert not new, f"recompiled for new per-expert counts: {sorted(new)}"

    # ── fused dim-0 concat: exactly one row per source. Each result row offset is then a
    # compile-time constant, which is what lets ONE NEFF move every source HBM->HBM with
    # no SBUF stage. Any other row count keeps the K composite copies. ──
    @pytest.mark.parametrize(
        "count,rest",
        [
            (4, (1024, 2048)),  # the DTensor reduce-scatter cat: 4 MiB per source
            (2, (352,)),
            (3, (64, 352)),
            (64, (2048,)),
        ],
    )
    def test_dynamic_nki_cat_rows_fused(self, count, rest):
        parts = [(torch.randn(1, *rest, dtype=torch.bfloat16) / 8) for _ in range(count)]
        ref = torch.cat(parts, dim=0)
        nrn = [p.to("neuron") for p in parts]
        torch.neuron.synchronize()
        copies = _entry("copy_")._exec_count
        with _assert_dynamic_ran("cat"):
            got = torch.cat(nrn, dim=0).cpu()
        assert _entry("copy_")._exec_count == copies, "the fused NEFF must issue no copy_"
        assert got.shape == ref.shape, f"{got.shape} != {ref.shape}"
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    def test_dynamic_nki_cat_rows_fused_dtypes(self, dtype):
        """The dtype is baked in the key, and the DMA only moves bytes: all exact."""
        parts = [_exact_src(1, 352, dtype) for _ in range(3)]
        ref = torch.cat(parts, dim=0)
        nrn = [p.to("neuron") for p in parts]
        torch.neuron.synchronize()
        with _assert_dynamic_ran("cat"):
            got = torch.cat(nrn, dim=0).cpu()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_rows_two_row_blocks_stay_composite(self):
        """2 rows per source is outside the fused gate, so the K copies still run — the
        path a routing with moving row counts needs."""
        parts = [(torch.randn(2, 352, dtype=torch.bfloat16) / 8).to("neuron") for _ in range(3)]
        torch.neuron.synchronize()
        copies = _entry("copy_")._exec_count
        with _assert_dynamic_ran("cat"):
            got = torch.cat(parts, dim=0).cpu()
        assert _entry("copy_")._exec_count - copies == 3
        ref = torch.cat([p.cpu() for p in parts], dim=0)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_rows_fused_no_recompile(self):
        """K and H are the only baked dims, so the same shape compiles exactly once."""
        import torch_neuronx._C as _C

        def cat4():
            parts = [
                (torch.randn(1, 64, 352, dtype=torch.bfloat16) / 8).to("neuron") for _ in range(4)
            ]
            assert torch.cat(parts, dim=0).shape == (4, 64, 352)

        cat4()  # warm: one fused NEFF for (K=4, H=22528)
        before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
        for _ in range(3):
            cat4()
        new = {e["cache_key"] for e in _C._get_compilation_cache_entries()} - before
        assert not new, f"the fused concat recompiled: {sorted(new)}"

    def test_dynamic_nki_cat_rows_fused_out(self):
        """out= is written in place: the destination IS the NEFF's result buffer."""
        parts = [(torch.randn(1, 352, dtype=torch.bfloat16) / 8).to("neuron") for _ in range(3)]
        dest = torch.empty(3, 352, dtype=torch.bfloat16, device="neuron")
        torch.neuron.synchronize()
        with _assert_dynamic_ran("cat"):
            got = torch.cat(parts, dim=0, out=dest)
        assert got.data_ptr() == dest.data_ptr()
        ref = torch.cat([p.cpu() for p in parts], dim=0)
        torch.testing.assert_close(dest.cpu(), ref, rtol=0, atol=0)

    def test_dynamic_nki_cat_rows_fused_backward(self):
        """The fused NEFF runs below autograd, so cat's backward still works."""
        parts = [torch.randn(1, 352) for _ in range(3)]
        w = torch.randn(3, 352)
        cpu_leaves = [p.clone().requires_grad_(True) for p in parts]
        (torch.cat(cpu_leaves, dim=0) * w).sum().backward()

        nrn_leaves = [p.to(torch.bfloat16).to("neuron").requires_grad_(True) for p in parts]
        with _assert_dynamic_ran("cat"):
            out = torch.cat(nrn_leaves, dim=0)
        (out.float() * w.to("neuron")).sum().backward()
        for got, ref in zip(nrn_leaves, cpu_leaves, strict=True):
            torch.testing.assert_close(got.grad.float().cpu(), ref.grad, rtol=2e-2, atol=2e-2)

    def test_dynamic_nki_cat_row_dim_backward(self):
        """The composite copies run below autograd, so cat's backward still works."""
        counts = (400, 90, 511)
        parts = [(torch.randn(n, 352, dtype=torch.bfloat16) / 8).float() for n in counts]
        w = torch.randn(sum(counts), 352)
        cpu_leaves = [p.clone().requires_grad_(True) for p in parts]
        (torch.cat(cpu_leaves, dim=0) * w).sum().backward()

        nrn_leaves = [p.to(torch.bfloat16).to("neuron").requires_grad_(True) for p in parts]
        with _assert_dynamic_ran("cat"):
            out = torch.cat(nrn_leaves, dim=0)
        (out.float() * w.to("neuron")).sum().backward()
        for got, ref in zip(nrn_leaves, cpu_leaves, strict=True):
            torch.testing.assert_close(got.grad.float().cpu(), ref.grad, rtol=2e-2, atol=2e-2)

    def test_dynamic_nki_cat_row_dim_non_contiguous_declines(self):
        """A strided block would bake its stride into the copy NEFF -> fall back."""
        wide = (torch.randn(400, 704, dtype=torch.bfloat16) / 8).to("neuron")
        parts = [wide[:, :352], wide[:, 352:]]
        assert not parts[0].is_contiguous()
        with _assert_dynamic_skipped("cat"):
            got = torch.cat(parts, dim=0).cpu()
        torch.testing.assert_close(got, torch.cat([p.cpu() for p in parts], dim=0), rtol=0, atol=0)

    def test_dynamic_nki_cat_middle_dim_declines(self):
        """Neither the row dim nor the free dim -> fallback."""
        a = (torch.randn(2, 256, 1024, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(2, 128, 1024, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("cat"):
            torch.cat([a, b], dim=1)

    # ── where / bitwise_or / ones_like: the decline guards (the generic sweeps only
    # build routable cases, and the arbitrary-H sweep only uses even H) plus the out=
    # destinations. All three are bit-exact, so every comparison here is rtol=atol=0. ──
    def test_dynamic_nki_where_odd_h_declines(self):
        # The condition is DMA'd as an int16 view, which needs an even H.
        cond = (torch.rand(256, 1025) > 0.5).to("neuron")
        a = (torch.randn(256, 1025, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(256, 1025, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("where"):
            got = torch.where(cond, a, b).cpu()
        torch.testing.assert_close(got, torch.where(cond.cpu(), a.cpu(), b.cpu()), rtol=0, atol=0)

    def test_dynamic_nki_bitwise_or_odd_h_declines(self):
        # Same int16-view constraint, on both operands and the output.
        a = (torch.rand(256, 1025) > 0.5).to("neuron")
        b = (torch.rand(256, 1025) > 0.5).to("neuron")
        with _assert_dynamic_skipped("bitwise_or"):
            got = torch.bitwise_or(a, b).cpu()
        torch.testing.assert_close(got, a.cpu() | b.cpu(), rtol=0, atol=0)

    def test_dynamic_nki_where_scalar_other_declines(self):
        # where.ScalarOther lands here too; a scalar operand can't ride the kernel.
        cond = (torch.rand(256, 2048) > 0.5).to("neuron")
        a = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("where"):
            got = torch.where(cond, a, 0.0).cpu()
        torch.testing.assert_close(got, torch.where(cond.cpu(), a.cpu(), 0.0), rtol=0, atol=0)

    def test_dynamic_nki_where_broadcast_declines(self):
        # All three shapes must match; a broadcast condition must fall back.
        cond = (torch.rand(256, 1) > 0.5).to("neuron")
        a = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("where"):
            got = torch.where(cond, a, b).cpu()
        torch.testing.assert_close(got, torch.where(cond.cpu(), a.cpu(), b.cpu()), rtol=0, atol=0)

    def test_dynamic_nki_bitwise_or_int_dtype_declines(self):
        # Only bool is enabled (_BITWISE_DTYPES); integer operands fall back.
        a = torch.randint(0, 255, (256, 2048), dtype=torch.int32).to("neuron")
        b = torch.randint(0, 255, (256, 2048), dtype=torch.int32).to("neuron")
        with _assert_dynamic_skipped("bitwise_or"):
            got = torch.bitwise_or(a, b).cpu()
        torch.testing.assert_close(got, a.cpu() | b.cpu(), rtol=0, atol=0)

    def test_dynamic_nki_ones_like_dtype_override_declines(self):
        # The NEFF bakes x's dtype, so a dtype override must fall back.
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_skipped("ones_like"):
            got = torch.ones_like(x, dtype=torch.float32).cpu()
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, torch.ones(256, 2048), rtol=0, atol=0)

    def test_dynamic_nki_ones_like_same_dtype_routes(self):
        # ... but the guard must not over-decline an explicit dtype equal to x's.
        x = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        with _assert_dynamic_ran("ones_like"):
            got = torch.ones_like(x, dtype=torch.bfloat16).cpu()
        torch.testing.assert_close(got, torch.ones(256, 2048, dtype=torch.bfloat16), rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [256, 200])
    def test_dynamic_nki_ones_like_strided_input_untouched(self, rows):
        # reads_input=False: prepare_io hands the output buffer to arg0 instead of
        # padding/contiguifying the caller's tensor, so a strided input at an aligned
        # and an unaligned M must still route and leave the source untouched.
        base = (torch.randn(rows, 4096, dtype=torch.bfloat16) / 8).to("neuron")
        x = base.chunk(2, dim=-1)[1]  # strided view, H=2048
        before = x.cpu().clone()
        with _assert_dynamic_ran("ones_like"):
            got = torch.ones_like(x).cpu()
        torch.testing.assert_close(
            got, torch.ones(rows, 2048, dtype=torch.bfloat16), rtol=0, atol=0
        )
        torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)

    def test_dynamic_nki_where_out_writes_in_place(self):
        # out= is the destination buffer; dynamic path writes into it.
        cond = (torch.rand(256, 2048) > 0.5).to("neuron")
        a = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        b = (torch.randn(256, 2048, dtype=torch.bfloat16) / 8).to("neuron")
        buf = torch.empty_like(a)
        with _assert_dynamic_ran("where"):
            torch.where(cond, a, b, out=buf)
        torch.testing.assert_close(
            buf.cpu(), torch.where(cond.cpu(), a.cpu(), b.cpu()), rtol=0, atol=0
        )

    def test_dynamic_nki_bitwise_or_out_writes_in_place(self):
        # The bool out= buffer is handed to the NEFF as an int16 view — the one dest
        # reuse in the registry that crosses a dtype view.
        a = (torch.rand(256, 2048) > 0.5).to("neuron")
        b = (torch.rand(256, 2048) > 0.5).to("neuron")
        buf = torch.empty_like(a)
        with _assert_dynamic_ran("bitwise_or"):
            torch.bitwise_or(a, b, out=buf)
        torch.testing.assert_close(buf.cpu(), a.cpu() | b.cpu(), rtol=0, atol=0)

    # ── _to_copy-specific: every dtype pair, the plan's warm-restart shapes, the
    # dim1-dynamic ([1, seq]) collapse, and the declines (same dtype / unsupported
    # dtype / non-contiguous source) ──
    @pytest.mark.parametrize("src_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("dst_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    def test_dynamic_nki_to_copy_dtype_pairs(self, src_dtype, dst_dtype):
        """All 9 (src, dst) pairs: the 6 casts run dynamically and match CPU; the 3
        same-dtype ones are short-circuited before the dynamic path."""
        x = torch.randn(512, 256, dtype=src_dtype) / 8
        x_n = x.to("neuron")
        ref = x.to(dst_dtype)
        expect_dynamic = src_dtype != dst_dtype
        ctx = _assert_dynamic_ran if expect_dynamic else _assert_dynamic_skipped
        with ctx("_to_copy"):
            got = x_n.to(dst_dtype).cpu()
        assert got.dtype == dst_dtype
        rtol, atol = _cast_tol(src_dtype, dst_dtype)
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)

    def test_dynamic_nki_to_copy_plan_shapes_no_recompile(self):
        """Plan's _to_copy row: [512, 256] (warm) and [4096, 256] (cold) bf16 -> fp32
        on ONE NEFF."""
        entry = _entry("_to_copy")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        for rows in (512, 4096):
            x = (torch.randn(rows, 256, dtype=torch.bfloat16) / 8).to("neuron")
            got = x.to(torch.float32).cpu()
            torch.testing.assert_close(got, x.cpu().to(torch.float32), rtol=1e-4, atol=1e-4)

        assert entry._exec_count - exec_before == 2, "_to_copy did not run at both shapes"
        assert entry._exec_ms.issuperset({512, 4096}), f"saw Ms {entry._exec_ms}"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "_to_copy recompiled between [512,256] and [4096,256]"

    def test_dynamic_nki_to_copy_1d_no_recompile(self):
        """Change the 1-D seq length. Check that _to_copy keeps one NEFF."""
        entry = _entry("_to_copy")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count

        for seq in (512, 4096):
            x = (torch.randn(seq, dtype=torch.bfloat16) / 8).to("neuron")
            with _assert_dynamic_ran("_to_copy"):
                got = x.to(torch.float32).cpu()
            assert got.shape == (seq,)
            torch.testing.assert_close(got, x.cpu().to(torch.float32), rtol=1e-4, atol=1e-4)

        assert entry._exec_count - exec_before == 2
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "_to_copy recompiled across the 1-D length change"

    @pytest.mark.parametrize("n", [4097, 262145, 1000003])
    @pytest.mark.parametrize("src_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("dst_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    def test_dynamic_nki_copy_rank1_wide(self, n, src_dtype, dst_dtype):
        """Copy a ragged [n] into a slice of a larger buffer. Check the slice and its borders."""
        src = torch.randn(n, dtype=src_dtype) / 8
        src_n = src.to("neuron")
        pad = 1000
        buf = torch.full((n + 2 * pad,), 7, dtype=dst_dtype).to("neuron")
        with _assert_dynamic_ran("copy_", min_execs=2):
            buf.narrow(0, pad, n).copy_(src_n)
        got = buf.cpu()
        rtol, atol = _cast_tol(src_dtype, dst_dtype)
        torch.testing.assert_close(got[pad:-pad], src.to(dst_dtype), rtol=rtol, atol=atol)
        assert torch.all(got[:pad] == 7) and torch.all(got[-pad:] == 7), "wrote outside the slice"

    def test_dynamic_nki_copy_rank1_wide_no_recompile(self):
        """Copy two lengths that use the same width. Check that they share one NEFF."""
        entry = _entry("copy_")
        src = (torch.randn(1000003, dtype=torch.bfloat16) / 8).to("neuron")
        dst = torch.empty_like(src)
        dst[:262145].copy_(src[:262145])
        wide_key = ("contig", 2048, torch.bfloat16, torch.bfloat16)
        assert wide_key in entry._compiled, "The rank-1 copy did not use the wide layout."
        compiled = len(entry._compiled)
        with _assert_dynamic_ran("copy_", min_execs=2):
            dst.copy_(src)
        assert len(entry._compiled) == compiled, "copy_ recompiled across a rank-1 length change"
        torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)

    @pytest.mark.parametrize("n", [4097, 1000003])
    def test_dynamic_nki_to_copy_rank1_wide(self, n):
        """Cast a ragged [n] with x.to(dtype). Compare the result with the CPU result."""
        x = torch.randn(n, dtype=torch.float32) / 8
        x_n = x.to("neuron")
        with _assert_dynamic_ran("_to_copy"):
            got = x_n.to(torch.bfloat16).cpu()
        assert got.shape == (n,)
        rtol, atol = _cast_tol(torch.float32, torch.bfloat16)
        torch.testing.assert_close(got, x.to(torch.bfloat16), rtol=rtol, atol=atol)

    def test_dynamic_nki_to_copy_unsupported_dtype_declines(self):
        # fp64 is not a kernel dtype -> fallback (NRT/CPU-bounce path), still correct.
        x = torch.randn(512, 256, dtype=torch.float64, device="neuron")
        with _assert_dynamic_skipped("_to_copy"):
            got = x.to(torch.float32).cpu()
        torch.testing.assert_close(got, x.cpu().to(torch.float32))

    def test_dynamic_nki_to_copy_non_contiguous_declines(self):
        # A transposed source must keep its dense strides -> decline to the
        # framework's strided path.
        x = (torch.randn(256, 512, dtype=torch.float32) / 8).to("neuron").t()
        assert not x.is_contiguous()
        with _assert_dynamic_skipped("_to_copy"):
            got = x.to(torch.bfloat16).cpu()
        torch.testing.assert_close(got, x.cpu().to(torch.bfloat16), rtol=1e-2, atol=1e-2)

    # ── copy_-specific: in-place (the destination buffer IS `self`) — casts, the
    # plan's [512, 1] shapes, broadcast, row slices, ragged counts, declines ──
    @pytest.mark.parametrize("src_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("dst_dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    def test_dynamic_nki_copy_dtype_pairs(self, src_dtype, dst_dtype):
        """dst.copy_(src), all 9 dtype pairs: casts src into dst's dtype in place
        (same-dtype included — copy_ is a real data move)."""
        src = torch.randn(512, 256, dtype=src_dtype) / 8
        dst_n = torch.zeros(512, 256, dtype=dst_dtype).to("neuron")
        with _assert_dynamic_ran("copy_"):
            out = dst_n.copy_(src.to("neuron"))
        assert out.data_ptr() == dst_n.data_ptr(), "copy_ must return the mutated self"
        rtol, atol = _cast_tol(src_dtype, dst_dtype)
        torch.testing.assert_close(dst_n.cpu(), src.to(dst_dtype), rtol=rtol, atol=atol)

    def test_dynamic_nki_copy_plan_shapes_no_recompile(self):
        """Plan's copy_ row: [512, 1] (warm) and [4096, 1] (cold) on ONE NEFF."""
        entry = _entry("copy_")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        for rows in (512, 4096):
            src = torch.randn(rows, 1, dtype=torch.bfloat16) / 8
            dst = torch.zeros(rows, 1, dtype=torch.bfloat16).to("neuron")
            dst.copy_(src.to("neuron"))
            torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)

        assert entry._exec_count - exec_before == 2, "copy_ did not run at both shapes"
        assert entry._exec_ms.issuperset({512, 4096}), f"saw Ms {entry._exec_ms}"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "copy_ recompiled between [512,1] and [4096,1]"

    def test_dynamic_nki_strided_large_width_compiles(self):
        # Wide contiguous runs within the unroll budget compile (was an unroll failure).
        entry = _entry("copy_")
        f32 = torch.float32
        for width in (1024, 5_000_000, 8_388_608):
            entry.compile_fn(("strided", width, 1, width, 1, f32, f32))

    def test_dynamic_nki_strided_over_budget_declines(self):
        # ceil(width / knee) beyond _MAX_H_SEGMENTS -> can_handle declines (falls back).
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.strided_copy_kernel import (
            width_within_unroll_budget,
        )

        assert width_within_unroll_budget(8_388_608, 4)  # 8192 segs
        assert not width_within_unroll_budget(8_388_609, 4)  # 8193 segs

    def test_dynamic_nki_copy_broadcast_src(self):
        """A broadcast source is expanded to self's shape before this path, so the
        dynamic kernel handles it."""
        src = torch.randn(1, 2048, dtype=torch.bfloat16) / 8
        dst = torch.zeros(512, 2048, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("copy_"):
            dst.copy_(src.to("neuron"))
        torch.testing.assert_close(dst.cpu(), src.expand(512, 2048), rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [129, 200, 255, 383, 1001])
    def test_dynamic_nki_copy_non_128_runs(self, rows):
        """A ragged row count runs in place: the tail tile is backward-aligned at row
        M-128, so `self` is written exactly on [0, M)."""
        src = torch.randn(rows, 2048, dtype=torch.bfloat16) / 8
        dst = torch.zeros(rows, 2048, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("copy_"):
            dst.copy_(src.to("neuron"))
        torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)

    @pytest.mark.parametrize("op", ["copy_", "_to_copy"])
    def test_dynamic_nki_cast_ragged_no_recompile(self, op):
        """The point of dropping the padding: ragged counts stay on ONE NEFF — M is not
        in the compile_key and there is no pad buffer whose shape could recompile."""
        entry = _entry(op)
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        rows = (129, 200, 255, 383, 1001)
        for m in rows:
            src = torch.randn(m, 2048, dtype=torch.bfloat16) / 8
            if op == "copy_":
                dst = torch.zeros(m, 2048, dtype=torch.bfloat16).to("neuron")
                dst.copy_(src.to("neuron"))
                torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)
            else:
                got = src.to("neuron").to(torch.float32).cpu()
                torch.testing.assert_close(got, src.to(torch.float32), rtol=0, atol=0)

        assert entry._exec_count - exec_before == len(rows), f"{op} did not run at every count"
        assert entry._exec_ms.issuperset(
            set(rows)
        ), f"expected exec at {set(rows)}, saw {entry._exec_ms}"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), f"{op} recompiled across ragged counts {rows}"

    # ── sub-tile M: the same strided kernel, built with tile_m == 1 ──
    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float16, torch.float32, torch.int32],
        ids=["bf16", "fp16", "fp32", "int32"],
    )
    # rows=1 excluded: a [1, H] slice is contiguous, so it is the contiguous test's case.
    @pytest.mark.parametrize("rows", [2, 16, 64, 100, 119, 127])
    def test_dynamic_nki_copy_sub_tile_strided_src(self, rows, dtype):
        """A sub-tile M takes the strided kernel's tile_m == 1 variant, which walks single
        rows, instead of declining to the shape-baking prologue. Byte-exact: a copy does no
        arithmetic, so any tolerance would hide a wrong access-pattern offset."""
        wide = _exact_src(rows, 2048, dtype)
        src_n = wide.to("neuron")[:, :1024]
        assert not src_n.is_contiguous()
        dst_n = torch.zeros(rows, 1024, dtype=dtype).to("neuron")
        with _assert_dynamic_ran("copy_"):
            dst_n.copy_(src_n)
        torch.testing.assert_close(dst_n.cpu(), wide[:, :1024].contiguous(), rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [1, 2, 64, 127])
    def test_dynamic_nki_copy_sub_tile_contiguous_src(self, rows):
        """A CONTIGUOUS sub-tile copy takes the row-walking variant too: the cast kernel's
        tail would start at row M - 128. Declining would compile per row count."""
        src = _exact_src(rows, 1024, torch.bfloat16)
        dst = torch.zeros(rows, 1024, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("copy_"):
            dst.copy_(src.to("neuron"))
        torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)

    def test_dynamic_nki_copy_into_row_slice_no_recompile(self):
        """The dst is one row block of a bigger buffer (how the dim-0 concat fills its
        output): neither its storage offset nor the row count may reach the NEFF key."""
        import torch_neuronx._C as _C

        def fill(counts):
            buf = torch.empty(sum(counts), 352, dtype=torch.bfloat16).to("neuron")
            off = 0
            for n in counts:
                src = _exact_src(n, 352, torch.bfloat16)
                buf[off : off + n].copy_(src.to("neuron"))
                torch.testing.assert_close(buf[off : off + n].cpu(), src, rtol=0, atol=0)
                off += n

        fill([200, 64])  # warm: full-tile copy NEFF + row-walk NEFF
        before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
        for counts in ([383, 129], [1001, 7], [17, 500]):
            fill(counts)
        new = {e["cache_key"] for e in _C._get_compilation_cache_entries()} - before
        assert not new, f"recompiled for a new block size / offset: {sorted(new)}"

    def test_dynamic_nki_copy_single_row_shares_the_sub_tile_neff(self):
        """A 1-row block is what a 1-token MoE expert hands the dim-0 concat. It must reuse
        the row-walking NEFF; a fixed [1, H] one was DSv3's residual per-run copy_ pair."""
        import torch_neuronx._C as _C

        for width in (352, 2048):
            buf = torch.empty(200, width, dtype=torch.bfloat16).to("neuron")
            warm = _exact_src(64, width, torch.bfloat16)
            buf[:64].copy_(warm.to("neuron"))
            before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
            one = _exact_src(1, width, torch.bfloat16)
            with _assert_dynamic_ran("copy_"):
                buf[70:71].copy_(one.to("neuron"))
            torch.testing.assert_close(buf[70:71].cpu(), one, rtol=0, atol=0)
            new = {e["cache_key"] for e in _C._get_compilation_cache_entries()} - before
            assert not new, f"the 1-row copy compiled its own NEFF: {sorted(new)}"

    def test_dynamic_nki_copy_sub_tile_strided_src_no_recompile(self):
        """One NEFF per (width, dyn_stride, dtype) covers every sub-tile row count."""
        import torch_neuronx._C as _C

        def move(rows):
            wide = _exact_src(rows, 2048, torch.bfloat16)
            dst = torch.zeros(rows, 1024, dtype=torch.bfloat16).to("neuron")
            dst.copy_(wide.to("neuron")[:, :1024])
            torch.neuron.synchronize()
            torch.testing.assert_close(dst.cpu(), wide[:, :1024].contiguous(), rtol=0, atol=0)

        move(64)  # warm
        before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
        for rows in [2, 16, 100, 127]:
            move(rows)
        new = {e["cache_key"] for e in _C._get_compilation_cache_entries()} - before
        assert not new, f"recompiled for a new sub-tile M: {sorted(new)}"

    @pytest.mark.parametrize("rows", [2, 64, 127])
    def test_dynamic_nki_copy_sub_tile_broadcast_src(self, rows):
        """Stride-0 fan-out works at tile_m == 1 as well: the kernel replicates in SBUF, so
        the DMA never reads stride 0."""
        col = torch.randn(rows, 1, dtype=torch.bfloat16) / 8
        src_n = col.to("neuron").expand(rows, 1024)
        dst_n = torch.zeros(rows, 1024, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("copy_"):
            dst_n.copy_(src_n)
        torch.testing.assert_close(dst_n.cpu(), col.expand(rows, 1024), rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [129, 200, 383])
    def test_dynamic_nki_copy_ragged_row_slice_no_clobber(self, rows):
        """Tightest guard on the tail: a ragged in-place destination that is a row slice
        in the MIDDLE of a bigger tensor — padding would corrupt the rows after it."""
        big = torch.zeros(1024, 2048, dtype=torch.bfloat16).to("neuron")
        dst = big[128 : 128 + rows]
        assert dst.is_contiguous() and dst.storage_offset() != 0
        src = torch.randn(rows, 2048, dtype=torch.bfloat16) / 8
        with _assert_dynamic_ran("copy_"):
            dst.copy_(src.to("neuron"))
        out = big.cpu()
        torch.testing.assert_close(out[128 : 128 + rows], src, rtol=0, atol=0)
        assert out[:128].eq(0).all(), "wrote before the slice"
        assert out[128 + rows :].eq(0).all(), "wrote past the ragged slice end"

    def test_dynamic_nki_copy_into_row_slice(self):
        """A row-slice destination is contiguous but starts at a non-zero storage
        offset — the NEFF must write at that offset and leave the rest untouched."""
        big = torch.zeros(512, 2048, dtype=torch.bfloat16).to("neuron")
        dst = big[128:384]  # contiguous view, storage_offset = 128 * 2048
        assert dst.is_contiguous() and dst.storage_offset() != 0
        src = torch.randn(256, 2048, dtype=torch.bfloat16) / 8
        with _assert_dynamic_ran("copy_"):
            dst.copy_(src.to("neuron"))
        out = big.cpu()
        torch.testing.assert_close(out[128:384], src, rtol=0, atol=0)
        # rows outside the slice must be untouched (a base-pointer write would clobber them)
        assert out[:128].eq(0).all() and out[384:].eq(0).all(), "wrote outside the slice"

    def test_dynamic_nki_copy_non_contiguous_dst_declines(self):
        # A strided destination can't be written by the contiguous-tile kernel.
        base = torch.zeros(2048, 512, dtype=torch.bfloat16).to("neuron")
        dst = base.t()  # [512, 2048], non-contiguous
        src = torch.randn(512, 2048, dtype=torch.bfloat16) / 8
        with _assert_dynamic_skipped("copy_"):
            dst.copy_(src.to("neuron"))
        torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)

    # ── row-gather via aten::gather (scatter_add_'s backward) ──

    def test_dynamic_nki_gather_no_recompile_across_n(self):
        """One NEFF per (T, H, dtype) while the gathered row count n varies — the
        MoE-backward guarantee, where n is a per-expert token count."""
        T, H = 512, 2048  # noqa: N806
        entry = _entry("gather")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        src = torch.randn(T, H, dtype=torch.bfloat16) / 8
        src_n = src.to("neuron")
        ns = (128, 200, 383, 512)
        for n in ns:
            idx = torch.randperm(T)[:n]
            idx_n = idx.to("neuron").unsqueeze(1).expand(n, H)
            torch.testing.assert_close(src_n.gather(0, idx_n).cpu(), src[idx], rtol=0, atol=0)

        assert entry._exec_count - exec_before == len(ns), "gather did not run for every n"
        assert entry._exec_ms.issuperset(
            set(ns)
        ), f"expected exec at n={set(ns)}, saw {entry._exec_ms}"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "recompiled across n (did n leak into the compile_key?)"

    def test_dynamic_nki_wide_gather_no_recompile_across_n(self):
        """One NEFF while n varies above T (n = T * top_k). All of these n select the same m."""
        T, H = 1024, 2048  # noqa: N806
        entry = _entry("gather")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        src = torch.randn(T, H, dtype=torch.bfloat16) / 8
        src_n = src.to("neuron")
        ns = (8192, 9000, 12345, 16384)
        for n in ns:
            idx = torch.randint(0, T, (n,))
            idx_n = idx.to("neuron").unsqueeze(1).expand(n, H)
            torch.testing.assert_close(src_n.gather(0, idx_n).cpu(), src[idx], rtol=0, atol=0)
        assert entry._exec_count - exec_before == len(ns), "gather did not run for every n"
        assert len(entry._compiled) - compiled_before <= 1, "recompiled across n"

    def test_dynamic_nki_index_above_source_rows_declines(self):
        """x[idx] with n > T uses the default lowering, and the result stays exact."""
        src = torch.randn(256, 2048, dtype=torch.bfloat16) / 8
        idx = torch.randint(0, 256, (2048,))
        with _assert_dynamic_skipped("index"):
            out = src.to("neuron")[idx.to("neuron")]
        torch.testing.assert_close(out.cpu(), src[idx], rtol=0, atol=0)

    def test_dynamic_nki_rope_gather_int64_runs_no_narrowing(self, monkeypatch):
        """An int64 index reaches the kernel without a narrowing cast to int32."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels import packed_int64_gather

        narrowed = []
        original = packed_int64_gather.try_run_dynamic_packed_int64_gather

        def counting(grouped, out, numel):
            narrowed.append(numel)
            return original(grouped, out, numel)

        monkeypatch.setattr(packed_int64_gather, "try_run_dynamic_packed_int64_gather", counting)
        src = torch.randn(40960, 256, dtype=torch.float32)
        idx = torch.arange(4096) % 1000
        src_n, idx_n = src.to("neuron"), idx.to("neuron")
        with _assert_dynamic_ran("index"):
            out = src_n[idx_n]
        torch.testing.assert_close(out.cpu(), src[idx], rtol=0, atol=0)
        assert narrowed == [], f"the int64 index was narrowed first: {narrowed}"

    def test_dynamic_nki_index_put_no_recompile_across_n(self):
        """One NEFF per (T, H, dtype) while the scattered row count n varies — the
        MoE-combine guarantee for aten::_index_put_impl_ (accumulate=True). n is the
        per-expert token count; it is padded to the baked T in prepare_io, so it must
        not enter the compile_key. Shares the scatter_add kernel."""
        T, H = 512, 2048  # noqa: N806
        entry = _entry("_index_put_impl_")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count
        entry._exec_ms.clear()

        ns = (128, 200, 383, 512)  # non-128 and 128-multiple counts, all n <= T
        for n in ns:
            idx = torch.randperm(T)[:n]  # unique target rows
            src = torch.randn(n, H, dtype=torch.bfloat16) / 8
            ref = torch.zeros(T, H, dtype=torch.bfloat16)
            ref.index_put_((idx.to(torch.int64),), src, accumulate=True)
            out = torch.zeros(T, H, dtype=torch.bfloat16).to("neuron")
            out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
            torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-2, msg=f"n={n}")

        assert entry._exec_count - exec_before == len(ns), "index_put did not run for every n"
        assert entry._exec_ms.issuperset(
            set(ns)
        ), f"expected exec at n={set(ns)}, saw {entry._exec_ms}"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "recompiled across n (did n leak into the compile_key?)"

    # ── row scatter-add (n <= T): no padding to T, and an int64 index is read without a cast ──

    @pytest.mark.parametrize("n", [1, 100, 128, 129, 383, 512])
    @pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
    @pytest.mark.parametrize("op", ["scatter_add_", "scatter_add", "index_put_"])
    def test_dynamic_nki_scatter_rows_match_cpu(self, op, idx_dtype, n):
        """n unique target rows of [512, 640], with a partial last tile and n < 128. Each target
        gets one add, so the result is exact; out-of-place scatter_add leaves self unchanged."""
        T, H = 512, 640  # noqa: N806
        idx = torch.randperm(T)[:n].to(idx_dtype)
        src = torch.randn(n, H, dtype=torch.bfloat16) / 8
        base = torch.randn(T, H, dtype=torch.bfloat16) / 8
        ref = base.clone()
        ref.index_add_(0, idx.to(torch.int64), src)
        self_n, idx_n, src_n = base.to("neuron"), idx.to("neuron"), src.to("neuron")
        with _assert_dynamic_ran("_index_put_impl_" if op == "index_put_" else op):
            if op == "index_put_":
                out = self_n.index_put_((idx_n,), src_n, accumulate=True)
            else:
                out = getattr(self_n, op)(0, idx_n.unsqueeze(1).expand(n, H), src_n)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
        if op == "scatter_add":
            torch.testing.assert_close(self_n.cpu(), base, rtol=0, atol=0)

    def test_dynamic_nki_index_put_negative_index(self):
        """index_put counts a negative index from the end of self."""
        T, H, n = 512, 256, 300  # noqa: N806
        idx = torch.randperm(T)[:n]
        idx[:100] -= T
        src = torch.randn(n, H, dtype=torch.bfloat16) / 8
        base = torch.randn(T, H, dtype=torch.bfloat16) / 8
        ref = base.clone()
        ref.index_put_((idx,), src, accumulate=True)
        out = base.to("neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    def test_dynamic_nki_scatter_add_element_index_declines(self):
        """A per-element index is not a row scatter; the default lowering serves it."""
        T, H, n = 256, 128, 64  # noqa: N806
        idx = torch.stack([torch.randperm(T)[:n] for _ in range(H)], dim=1)
        src = torch.randn(n, H, dtype=torch.bfloat16) / 8
        base = torch.randn(T, H, dtype=torch.bfloat16) / 8
        out = base.to("neuron")
        with _assert_dynamic_skipped("scatter_add_"):
            out.scatter_add_(0, idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(out.cpu(), base.scatter_add(0, idx, src), rtol=0, atol=0)

    def test_dynamic_nki_scatter_add_non_contiguous_self_declines(self):
        """The row kernel updates a contiguous self in place; a transposed self declines."""
        T, H, n = 256, 128, 64  # noqa: N806
        idx = torch.randperm(T)[:n]
        src = torch.randn(n, H, dtype=torch.bfloat16) / 8
        base = torch.randn(H, T, dtype=torch.bfloat16) / 8
        out = base.to("neuron").t()
        with _assert_dynamic_skipped("scatter_add_"):
            out.scatter_add_(0, idx.to("neuron").unsqueeze(1).expand(n, H), src.to("neuron"))
        ref = base.t().scatter_add(0, idx.unsqueeze(1).expand(n, H), src)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    def test_dynamic_nki_scatter_rows_no_recompile_across_n(self):
        """One NEFF for each index width while n varies, including n < 128."""
        T, H = 512, 640  # noqa: N806
        entry = _entry("scatter_add_")
        compiled_before = len(entry._compiled)
        base = torch.zeros(T, H, dtype=torch.bfloat16)
        for idx_dtype in (torch.int32, torch.int64):
            for n in (100, 128, 200, 383, 512):
                idx = torch.randperm(T)[:n].to(idx_dtype)
                src = torch.randn(n, H, dtype=torch.bfloat16) / 8
                out = base.to("neuron")
                out.scatter_add_(0, idx.to("neuron").unsqueeze(1).expand(n, H), src.to("neuron"))
                ref = base.clone().index_add_(0, idx.to(torch.int64), src)
                torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
        assert len(entry._compiled) - compiled_before <= 2, "n or the routing entered the key"

    # ── MoE combine: many-to-one scatter_add (N = T*top_k) via gather-reduce ──

    @staticmethod
    def _combine_case(T, top_k, H, *, seed=0):  # noqa: N803
        """Expert-sorted combine inputs: routed[N,H], expanded index[N,H], and the
        torch.scatter_add reference into a zeros [T,H] buffer. N = T*top_k."""
        g = torch.Generator().manual_seed(seed)
        n = T * top_k
        # each token appears exactly top_k times, shuffled into expert-sorted order
        token_ids = torch.arange(T).repeat(top_k)[torch.randperm(n, generator=g)]
        src = torch.randn(n, H, generator=g, dtype=torch.bfloat16) / 8
        index = token_ids.reshape(n, 1).expand(n, H)
        ref = torch.zeros(T, H, dtype=torch.float32)
        ref.scatter_add_(0, index.to(torch.int64), src.float())
        return src, index, ref

    def test_dynamic_nki_combine_scatter_add_correct(self):
        """Many-to-one combine (N = T*top_k, top_k=6 rows per token) matches
        torch.scatter_add and runs the gather-reduce kernel (not a fallback)."""
        T, top_k, H = 512, 6, 2048  # noqa: N806
        src, index, ref = self._combine_case(T, top_k, H)
        out = torch.zeros(T, H, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("scatter_add_"):
            out.scatter_add_(0, index.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)

    def test_dynamic_nki_combine_index_put_correct(self):
        """Same many-to-one combine (N = T*top_k > T) reached via index_put_
        (accumulate=True) — the row-gather backward path. It must route to the
        gather-reduce kernel (not the slow static scatter) and match torch."""
        T, top_k, H = 512, 6, 2048  # noqa: N806
        src, index, ref = self._combine_case(T, top_k, H)
        idx_1d = index[:, 0].contiguous()  # combine index is free-dim-constant; take col 0
        out = torch.zeros(T, H, dtype=torch.bfloat16).to("neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            out.index_put_((idx_1d.to("neuron"),), src.to("neuron"), accumulate=True)
        torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)

    def test_dynamic_nki_combine_no_recompile_across_routing(self):
        """One NEFF per (T, top_k, H, dtype): at fixed T the combine reuses it as
        routing (the index values) changes. T is baked (kernel output/APs are
        traced at T), so distinct T compile distinct NEFFs — but T is a static
        model dim, so a real run has one combine shape."""
        T, top_k, H = 512, 6, 2048  # noqa: N806
        entry = _entry("scatter_add_")
        compiled_before = len(entry._compiled)
        exec_before = entry._exec_count

        seeds = (0, 1, 2, 3)  # same T, different routing (index values) each time
        for seed in seeds:
            src, index, ref = self._combine_case(T, top_k, H, seed=seed)
            out = torch.zeros(T, H, dtype=torch.bfloat16).to("neuron")
            out.scatter_add_(0, index.to("neuron"), src.to("neuron"))
            torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-2, atol=2e-2)

        assert entry._exec_count - exec_before == len(seeds), "combine did not run every case"
        assert (
            len(entry._compiled) - compiled_before <= 1
        ), "combine recompiled across routing (did the index values leak into the key?)"

    # Row scatter-add with any duplicate pattern.

    _ROW_SCATTER_OPS: ClassVar = {
        "scatter_add_": lambda b, i, s: b.scatter_add_(0, i.unsqueeze(1).expand_as(s), s),
        "scatter_add": lambda b, i, s: b.scatter_add(0, i.unsqueeze(1).expand_as(s), s),
        "_index_put_impl_": lambda b, i, s: b.index_put_((i,), s, accumulate=True),
        "index_add_": lambda b, i, s: b.index_add_(0, i, s),
        "index_add": lambda b, i, s: torch.index_add(b, 0, i, s),
    }

    @staticmethod
    def _row_index(pattern, T, g):  # noqa: N803
        if pattern == "dup_in_tile":
            return torch.arange(T) // 2
        if pattern == "partial_tile":
            return torch.arange(T - 24).flip(0)
        if pattern == "dup_partial_tile":
            return torch.arange(T - 24).flip(0) // 2
        if pattern == "skewed":
            idx = torch.cat([torch.arange(T), torch.arange(T // 2), torch.arange(T // 4)])
            return idx[torch.randperm(idx.numel(), generator=g)]
        if pattern == "negative":
            idx = torch.arange(T).repeat(2)
            return torch.where(torch.rand(2 * T, generator=g) < 0.5, idx - T, idx)
        if pattern == "negative_rows_le_t":
            return torch.randint(-T, T, (T,), generator=g)
        return torch.arange(T).repeat(3)[torch.randperm(3 * T, generator=g)]

    # Only index_put accepts a negative index. index_add runs only for n > T.
    _ROW_SCATTER_CASES: ClassVar = [
        (op, pattern)
        for op in _ROW_SCATTER_OPS
        for pattern in ("dup_in_tile", "partial_tile", "dup_partial_tile", "skewed", "uniform")
        if not (op.startswith("index_add") and "tile" in pattern)
    ] + [("_index_put_impl_", "negative"), ("_index_put_impl_", "negative_rows_le_t")]

    @pytest.mark.parametrize("op,pattern", _ROW_SCATTER_CASES)
    def test_dynamic_nki_row_scatter_duplicates(self, op, pattern):
        """Duplicate targets inside one tile, a partial last tile that targets row 0, uneven
        counts and negative indices match CPU. n <= T runs the in-order scatter kernel. n > T
        runs the host-sorted gather-reduce."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        idx = self._row_index(pattern, T, g)
        src = torch.randn(idx.numel(), H, generator=g)
        base = torch.randn(T, H, generator=g)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.clone(), idx if pattern != "negative" else idx % T, src)
        with _assert_dynamic_ran(op):
            got = fn(base.to("neuron"), idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("op", ["scatter_add_", "_index_put_impl_"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_dynamic_nki_row_scatter_cross_tile_duplicates(self, op, dtype, index_dtype):
        """n <= T: a target that two 128-row tiles share gets both updates."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        idx = torch.arange(T // 2).repeat(2)[torch.randperm(T, generator=g)].to(index_dtype)
        src = torch.randn(T, H, generator=g).to(dtype)
        base = torch.randn(T, H, generator=g).to(dtype)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.float().clone(), idx.long(), src.float())
        with _assert_dynamic_ran(op):
            got = fn(base.to("neuron"), idx.to("neuron"), src.to("neuron"))
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got.cpu().float(), ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize("op", ["scatter_add_", "_index_put_impl_", "scatter_add"])
    def test_dynamic_nki_row_scatter_one_target_many_tiles(self, op):
        """n <= T: one target row in each of 8 tiles, run 20 times. Each logical core program
        updates only its own columns, so no update is lost or counted twice."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(T, generator=g)
        idx[torch.arange(8) * 128 + 5] = 7
        src = torch.randn(T, H, generator=g)
        base = torch.randn(T, H, generator=g)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.clone(), idx, src)
        args = (idx.to("neuron"), src.to("neuron"))
        for _ in range(20):
            with _assert_dynamic_ran(op):
                got = fn(base.to("neuron"), *args)
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    @pytest.mark.parametrize("op", ["scatter_add_", "scatter_add", "_index_put_impl_"])
    @pytest.mark.parametrize("bad", [1024, -1025, (1 << 32) + 3])
    def test_dynamic_nki_row_scatter_out_of_range_raises(self, op, bad):
        """n <= T: an index out of range raises, also one whose int64 high word is set. No update
        lands in the tensors around self."""
        T, H, n = 1024, 1024, 700  # noqa: N806
        idx = torch.randperm(T)[:n]
        src = torch.ones(n, H).to("neuron")
        fn = self._ROW_SCATTER_OPS[op]
        # A valid call first, so the call below does not sync before the row kernel runs.
        fn(torch.zeros(T, H).to("neuron"), idx.to("neuron"), src)
        idx[n - 1] = bad
        near = [torch.zeros(T, H).to("neuron") for _ in range(4)]
        base = torch.zeros(T, H).to("neuron")
        near += [torch.zeros(T, H).to("neuron") for _ in range(4)]
        with _assert_dynamic_ran(op), pytest.raises((IndexError, RuntimeError)):
            fn(base, idx.to("neuron"), src).cpu()
        assert not any(t.cpu().any() for t in near)

    @pytest.mark.parametrize("op", ["scatter_add_", "scatter_add", "_index_put_impl_"])
    def test_dynamic_nki_row_scatter_unchecked_out_of_range_stays_in_self(self, op, monkeypatch):
        """n <= T: with the index check off, the kernel still keeps every update inside self."""
        monkeypatch.setenv("TORCH_NEURONX_SKIP_OP_PRECONDITIONS", "1")
        T, H, n = 1024, 1024, 700  # noqa: N806
        idx = torch.randperm(T)[:n]
        idx[:8] = torch.arange(T, T + 8)
        near = [torch.zeros(T, H).to("neuron") for _ in range(4)]
        base = torch.zeros(T, H).to("neuron")
        near += [torch.zeros(T, H).to("neuron") for _ in range(4)]
        with _assert_dynamic_ran(op):
            self._ROW_SCATTER_OPS[op](base, idx.to("neuron"), torch.ones(n, H).to("neuron")).cpu()
        assert not any(t.cpu().any() for t in near)

    # 1-D index_put(accumulate) with unique targets: the VECTOR form.

    @staticmethod
    def _vector_case(t, n, dtype, index_dtype, seed, wrap=False):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(t, generator=g)[:n]
        if wrap:
            idx = torch.where(torch.rand(n, generator=g) < 0.5, idx - t, idx)
        x = torch.randn(t, generator=g).to(dtype)
        src = torch.randn(n, generator=g).to(dtype)
        return x, idx.to(index_dtype), src

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("wrap", [False, True])
    def test_dynamic_nki_vector_index_put_bitwise(self, dtype, index_dtype, wrap):
        """Unique 1-D targets: one add each, bitwise equal to CPU, in place."""
        x, idx, src = self._vector_case(1 << 18, 1 << 17, dtype, index_dtype, 0, wrap)
        ref = x.clone().index_put_((idx.long(),), src, accumulate=True)
        out = x.to("neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            got = out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        assert got.data_ptr() == out.data_ptr()
        assert torch.equal(
            got.cpu().view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
            ref.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
        )

    def test_dynamic_nki_vector_index_put_compiles_two_graphs(self):
        """The VECTOR form compiles one graph to check and mark the targets and one to add, and
        a new index of the same shape compiles nothing."""
        import torch_neuronx._C as _C

        def keys():
            return {e["cache_key"] for e in _C._get_compilation_cache_entries()}

        t, n = (1 << 18) + 384, (1 << 17) + 256
        x, idx, src = self._vector_case(t, n, torch.float32, torch.int64, 1)
        before = keys()
        with _assert_dynamic_ran("_index_put_impl_"):
            x.to("neuron").index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True).cpu()
        first = keys()
        assert len(first - before) <= 2, sorted(first - before)
        x, idx, src = self._vector_case(t, n, torch.float32, torch.int64, 2)
        got = x.to("neuron").index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        torch.testing.assert_close(
            got.cpu(), x.index_put((idx,), src, accumulate=True), rtol=0, atol=0
        )
        assert keys() == first

    def test_dynamic_nki_vector_index_put_repeated_target(self):
        """A repeated target keeps the default index_put, which sums both values."""
        x, idx, src = self._vector_case(1 << 18, 1 << 17, torch.float32, torch.int64, 3)
        idx[7] = idx[8]
        ref = x.clone().index_put_((idx,), src, accumulate=True)
        got = x.to("neuron").index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-6, atol=1e-6)

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    @pytest.mark.parametrize("bad", [1 << 18, -(1 << 18) - 1, (1 << 32) + 3])
    def test_dynamic_nki_vector_index_put_out_of_range_raises(self, bad):
        x, idx, src = self._vector_case(1 << 18, 1 << 17, torch.float32, torch.int64, 4)
        idx[5] = bad
        with pytest.raises((IndexError, RuntimeError)):
            x.to("neuron").index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True).cpu()

    @staticmethod
    def _odd_width(lnc_multiple_plus):
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        if lnc == 1:
            pytest.skip("One logical core program splits any width.")
        return lnc * lnc_multiple_plus[0] + lnc_multiple_plus[1]

    @pytest.mark.parametrize("width", [(0, 1), (128, 1)], ids=["h1", "h_lnc128p1"])
    @pytest.mark.parametrize("n", [100, 256, 300])
    @pytest.mark.parametrize(
        "op,neg_dtype",
        [
            ("scatter_add_", None),
            ("scatter_add", None),
            ("_index_put_impl_", None),
            ("_index_put_impl_", torch.int32),
            ("_index_put_impl_", torch.int64),
        ],
        ids=["scatter_add_", "scatter_add", "_index_put_impl_", "neg_i32", "neg_i64"],
    )
    def test_dynamic_nki_row_scatter_odd_width(self, op, neg_dtype, n, width):
        """n <= T with a width the programs cannot split: each program updates its own copy of
        self. Duplicates within and across tiles, negative indices, 10 runs, out-of-place leaves
        self unchanged."""
        T, H = 512, self._odd_width(width)  # noqa: N806
        g = torch.Generator().manual_seed(n)
        if neg_dtype is None:
            idx = torch.randint(0, T // 2, (n,), generator=g)
        else:
            idx = torch.randint(-T, T, (n,), generator=g).to(neg_dtype)
        src = torch.randn(n, H, generator=g)
        base = torch.randn(T, H, generator=g)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.clone(), idx, src)
        args = (idx.to("neuron"), src.to("neuron"))
        for _ in range(10):
            self_n = base.to("neuron")
            with _assert_dynamic_ran(op):
                got = fn(self_n, *args)
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-5, atol=1e-5)
            if op == "scatter_add":
                torch.testing.assert_close(self_n.cpu(), base, rtol=0, atol=0)
            else:
                assert got.data_ptr() == self_n.data_ptr()

    @pytest.mark.parametrize("allow_list", ["0", "1"], ids=["all", "allowlist"])
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_dynamic_nki_row_scatter_odd_width_no_recompile_across_n(
        self, monkeypatch, index_dtype, allow_list
    ):
        """The MoE router-weight gradient: index_put(accumulate) into fp32 [512, 1] with a new
        per-expert count each step compiles no new NEFF after the first, and matches CPU. Also
        under the allowlist, where the ops the adapter runs internally are not on it."""
        import torch_neuronx._C as _C

        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", allow_list)

        def keys():
            return {e["cache_key"] for e in _C._get_compilation_cache_entries()}

        T, H = 512, self._odd_width((0, 1))  # noqa: N806
        g = torch.Generator().manual_seed(0)

        def step(n):
            idx = torch.randperm(T, generator=g)[:n].to(index_dtype)
            src = torch.randn(n, H, generator=g)
            ref = torch.zeros(T, H).index_put_((idx.long(),), src, accumulate=True)
            out = torch.zeros(T, H).to("neuron")
            with _assert_dynamic_ran("_index_put_impl_"):
                out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
            torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

        # One n per bound-check window size (64, 128, 256 and 512).
        for n in (300, 64, 130, 512):
            step(n)
        before = keys()
        for n in (221, 232, 278, 293, 100, 129, 512):
            step(n)
        assert keys() == before, sorted(keys() - before)

    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("H", [1, 262145], ids=["lifted", "past_exact_cursor"])
    def test_dynamic_nki_row_scatter_allowlist_helpers(self, monkeypatch, index_dtype, H):  # noqa: N803
        """Under the allowlist, the rows path pads n < 128 rows with the dynamic copy_ only while
        its fp32 element cursor stays exact (below 2^24). 127 rows of width 262145 start rows at
        odd offsets past 2^24, so the pad takes the default lowering, and the result matches CPU."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import _registry

        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "1")
        T, n = 256, 127  # noqa: N806
        g = torch.Generator().manual_seed(H)
        idx = torch.randperm(T, generator=g)[:n].to(index_dtype)
        src = torch.randn(n, H, generator=g)
        base = torch.randn(T, H, generator=g)
        ref = base.clone().index_put_((idx.long(),), src, accumulate=True)
        out = base.to("neuron")
        copies = _registry["copy_"]._exec_count
        with _assert_dynamic_ran("_index_put_impl_"):
            out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        assert (_registry["copy_"]._exec_count > copies) == (H == 1)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    @pytest.mark.parametrize("op", ["scatter_add_", "_index_put_impl_"])
    @pytest.mark.parametrize("pattern", ["unique", "dup_in_tile"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_dynamic_nki_row_scatter_non_finite(self, op, pattern, dtype):
        """n <= T: an inf or a NaN in src changes only its own target row, as on CPU, also with
        a duplicate target in the tile. +inf and -inf into one cell give NaN."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(T, generator=g)
        if pattern == "dup_in_tile":
            idx = idx // 2
        src = torch.randn(T - 24, H, generator=g)
        idx = idx[: T - 24]
        src[3, 5], src[200, 7], src[T - 25, 9] = float("inf"), float("-inf"), float("nan")
        if pattern == "dup_in_tile":
            mate = int((idx == idx[10]).nonzero()[-1])
            src[10, 11], src[mate, 11] = float("inf"), float("-inf")
        base = torch.randn(T, H, generator=g)
        src, base = src.to(dtype), base.to(dtype)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.float().clone(), idx, src.float())
        with _assert_dynamic_ran(op):
            got = fn(base.to("neuron"), idx.to("neuron"), src.to("neuron")).cpu().float()
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol, equal_nan=True)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_dynamic_nki_scatter_rows_exact_dtypes(self, dtype):
        """n <= T unique targets in fp32 and fp16 match CPU exactly."""
        T, H, n = 512, 640, 383  # noqa: N806
        idx = torch.randperm(T)[:n]
        src = (torch.randn(n, H) / 8).to(dtype)
        base = (torch.randn(T, H) / 8).to(dtype)
        ref = base.clone().index_add_(0, idx, src)
        out = base.to("neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    def test_dynamic_nki_row_scatter_inference_mode(self):
        """n > T under inference_mode runs the gather-reduce, and a new index gets a new plan."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        src = torch.randn(2 * T, H, generator=g)
        with torch.inference_mode():
            s = src.to("neuron")
            for _ in range(2):
                idx = torch.arange(T).repeat(2)[torch.randperm(2 * T, generator=g)]
                ref = torch.zeros(T, H).index_put_((idx,), src, accumulate=True)
                out = torch.zeros(T, H, device="neuron")
                with _assert_dynamic_ran("_index_put_impl_"):
                    out.index_put_((idx.to("neuron"),), s, accumulate=True)
                torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_row_scatter_row_limit(self):
        """The row kernels compare target rows in fp32, so T >= 2**24 declines."""
        T, H = 1 << 24, 2  # noqa: N806
        put = _entry("_index_put_impl_")
        src = torch.randn(4, H).to("neuron")
        idx = torch.arange(4).to("neuron")
        assert put.can_handle(torch.zeros(T - 1, H).to("neuron"), (idx,), src, True)
        assert not put.can_handle(torch.zeros(T, H).to("neuron"), (idx,), src, True)

    @pytest.mark.parametrize("n", [512, 2048])
    @pytest.mark.parametrize("op", ["scatter_add", "index_add"])
    def test_dynamic_nki_row_scatter_out_of_place_keeps_base(self, op, n):
        """Out-of-place scatter_add and index_add leave self unchanged, for n <= T and n > T."""
        T, H = 1024, 1024  # noqa: N806
        g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, T, (n,), generator=g)
        src = torch.randn(n, H, generator=g)
        base = torch.randn(T, H, generator=g)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.clone(), idx, src)
        base_n = base.to("neuron")
        # index_add takes only the n > T gather.
        runs = n > T or op == "scatter_add"
        with _assert_dynamic_ran(op) if runs else _assert_dynamic_skipped(op):
            got = fn(base_n, idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(base_n.cpu(), base, rtol=0, atol=0)

    def test_dynamic_nki_row_scatter_inplace_padded_rows(self):
        """In-place on T rows that the kernel pads (T not a row-group multiple) updates self."""
        T, H = 1000, 1024  # noqa: N806
        idx = torch.arange(T).repeat(2)[torch.randperm(2 * T)]
        src = torch.randn(2 * T, H)
        ref = torch.zeros(T, H).index_put_((idx,), src, accumulate=True)
        out = torch.zeros(T, H).to("neuron")
        ptr = out.data_ptr()
        with _assert_dynamic_ran("_index_put_impl_"):
            out.index_put_((idx.to("neuron"),), src.to("neuron"), accumulate=True)
        assert out.data_ptr() == ptr
        torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_row_scatter_noncontiguous_self(self):
        T, H = 1024, 1024  # noqa: N806
        idx = torch.arange(T).repeat(2)[torch.randperm(2 * T)]
        src = torch.randn(2 * T, H)
        base = torch.randn(T, H)
        ref = base.clone().index_add_(0, idx, src)
        out = base.t().contiguous().to("neuron").t()
        with _assert_dynamic_ran("index_add_"):
            out.index_add_(0, idx.to("neuron"), src.to("neuron"))
        torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_index_select_backward(self):
        """The backward of a row index_select with duplicate indices runs the gather-reduce."""
        T, H = 1024, 256  # noqa: N806
        idx = torch.arange(T).repeat(4)[torch.randperm(4 * T)]
        grad = torch.randn(4 * T, H)
        x = torch.randn(T, H)
        ref = torch.zeros(T, H).index_add_(0, idx, grad)
        xn = x.to("neuron").requires_grad_()
        with _assert_dynamic_ran("index_select_backward"):
            xn.index_select(0, idx.to("neuron")).backward(grad.to("neuron"))
        torch.testing.assert_close(xn.grad.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_row_scatter_declines(self):
        """alpha != 1, a CPU index and a per-element index decline. index_add and
        index_select_backward decline n <= T. For n > T, an out-of-range index and a table
        with too many slots also decline."""
        T, H = 1024, 1024  # noqa: N806
        base = torch.zeros(T, H).to("neuron")
        src = torch.randn(2 * T, H).to("neuron")
        idx = torch.arange(T).repeat(2).to("neuron")
        add = _entry("index_add_")
        assert add.can_handle(base, 0, idx, src)
        assert not add.can_handle(base, 0, idx, src, alpha=2)
        rows = torch.arange(T).to("neuron")
        assert not add.can_handle(base, 0, rows, src[:T])
        assert not _entry("index_add").can_handle(base, 0, rows, src[:T])
        assert not _entry("index_select_backward").can_handle(src[:T], [T, H], 0, rows)
        assert _entry("index_select_backward").can_handle(src, [T, H], 0, idx)
        assert not add.can_handle(base, 0, idx.cpu(), src)
        oob = idx.clone()
        oob[3] = T
        assert not add.can_handle(base, 0, oob, src)
        assert not add.can_handle(base, 0, idx - T, src)
        assert not add.can_handle(base, 0, torch.zeros(2 * T, dtype=torch.int64).to("neuron"), src)
        elem = torch.randint(0, T, (256, H)).to("neuron")
        assert not _entry("scatter_add_").can_handle(base, 0, elem, src[:256])

    @pytest.mark.skipif(
        "--disable-internal-gather-scatter-bound-check" in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="The global bound-check flag turns off the index check of the default lowering.",
    )
    @pytest.mark.parametrize("bad", [1024, -1])
    def test_dynamic_nki_index_select_backward_rows_le_t_out_of_range(self, bad):
        """n <= T: an out-of-range index_select_backward index raises IndexError."""
        T, H = 1024, 1024  # noqa: N806
        idx = torch.arange(T)
        idx[5] = bad
        with _assert_dynamic_skipped("index_select_backward"), pytest.raises(IndexError):
            torch.ops.aten.index_select_backward(
                torch.randn(T, H).to("neuron"), [T, H], 0, idx.to("neuron")
            ).cpu()

    @staticmethod
    def _bound_index(case, T):  # noqa: N803
        rows2 = torch.arange(T).repeat(2)
        if case.startswith("ratio"):
            idx = rows2.clone()
            # A count of 9 rounds up to 16 slots, so it hits the same limit as a count of 16.
            idx[: 8 if case.startswith("ratio-rounded") else 15] = 0
            return idx if case.endswith("at-limit") else idx[:-1]
        if case == "uint64-keys":
            return torch.cat([rows2, torch.arange(5)])
        if case.startswith("slots"):
            # 16 per row, and row 0 gets 64 or 65: 65 rounds up to 128 slots.
            idx = torch.arange(T).repeat(16)
            idx[T : T + (49 if case.endswith("at-limit") else 50)] = 0
            return idx
        return rows2

    # (case, op, T, H, runs): n * H >= 2**20 for the gather and for index_add, T * slots <= 8 * n,
    # and a sort key wider than 32 bits.
    _ROW_BOUND_CASES: ClassVar = [
        ("gather-at-limit", "scatter_add_", 1024, 512, True),
        ("gather-below-limit", "scatter_add_", 1024, 511, False),
        ("index-add-at-limit", "index_add_", 1024, 512, True),
        ("index-add-below-limit", "index_add_", 1024, 511, False),
        ("ratio-at-limit", "index_add_", 1024, 1024, True),
        ("ratio-above-limit", "index_add_", 1024, 1024, False),
        ("ratio-rounded-at-limit", "index_add_", 1024, 1024, True),
        ("ratio-rounded-above-limit", "index_add_", 1024, 1024, False),
        ("uint64-keys", "index_add_", 1 << 16, 8, True),
        ("slots-at-limit", "index_add_", 1024, 64, True),
        ("slots-above-limit", "index_add_", 1024, 64, False),
    ]

    @pytest.mark.parametrize("case,op,T,H,runs", _ROW_BOUND_CASES, ids=str)
    def test_dynamic_nki_row_scatter_bounds(self, case, op, T, H, runs):  # noqa: N803
        """Each size limit of the row adapter runs at the limit and declines past it. Both
        stay correct."""
        g = torch.Generator().manual_seed(0)
        idx = self._bound_index(case, T)
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        src = torch.randn(idx.numel(), H, generator=g)
        base = torch.randn(T, H, generator=g)
        fn = self._ROW_SCATTER_OPS[op]
        ref = fn(base.clone(), idx, src)
        args = (base.to("neuron"), idx.to("neuron"), src.to("neuron"))
        index = args[1].unsqueeze(1).expand(-1, H) if op.startswith("scatter") else args[1]
        assert _entry(op).can_handle(args[0], 0, index, args[2]) == runs
        if runs:
            with _assert_dynamic_ran(op):
                got = fn(*args)
        else:
            got = fn(*args)
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_row_scatter_slots_bucketed(self):
        """n > T: a ragged index rounds the slot count up to a power of two. A uniform index
        keeps the exact count."""
        T, H = 1024, 1024  # noqa: N806
        base = torch.zeros(T, H).to("neuron")
        add = _entry("index_add_")
        uniform = torch.arange(T).repeat(3)
        for idx, slots in ((uniform, 3), (torch.cat([uniform, torch.arange(5).repeat(2)]), 8)):
            src = torch.randn(idx.numel(), H)
            ref = base.cpu().index_add(0, idx, src)
            idx, src = idx.to("neuron"), src.to("neuron")
            assert add.can_handle(base, 0, idx, src)
            assert add.compile_key_fn(base, 0, idx, src)[2] == slots
            with _assert_dynamic_ran("index_add"):
                got = torch.index_add(base, 0, idx, src)
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-4, atol=1e-4)

    def test_dynamic_nki_gather_non_row_index_declines(self):
        """Only a free-dim-constant index on dim 0 is a row gather. A per-element
        index falls back to the default lowering and stays correct."""
        T, H = 512, 256  # noqa: N806
        src = torch.randn(T, H, dtype=torch.bfloat16) / 8
        elem = torch.randint(0, T, (256, H))  # a genuine element gather, not an expand
        with _assert_dynamic_skipped("gather"):
            got = src.to("neuron").gather(0, elem.to("neuron")).cpu()
        torch.testing.assert_close(got, src.gather(0, elem), rtol=0, atol=0)

    # ── E2E MoE forward: no recompiles as routing (token counts) change ──
    # per-expert SwiGLU FFN: index -> mm -> silu -> mul -> mm -> scatter_add.
    # Routing changes per-expert token counts (M) each step; each op must reuse
    # one NEFF across all M instead of recompiling.
    MOE_T = 1024  # tokens (multiple of 128)
    MOE_E = 4  # experts
    MOE_H = 2048  # hidden (multiple of mm N-block 1024)
    MOE_H4 = 4096  # FFN inner (multiple of mm N-block 1024)
    # ops the loop exercises. scatter_add_ (in-place) is the variant the loop calls.
    MOE_OPS: ClassVar = ["index", "mm", "silu", "mul", "scatter_add_"]

    def _moe_routing_128(self, route_seed):
        """Partition MOE_T tokens across MOE_E experts (each count a 128-multiple)
        into 1-D int32 index tensors. Different seed -> different M shapes."""
        T, E, tile = self.MOE_T, self.MOE_E, 128  # noqa: N806
        n_tiles = T // tile
        g = torch.Generator().manual_seed(route_seed)
        tiles_per_expert = [1] * E
        for _ in range(n_tiles - E):
            tiles_per_expert[int(torch.randint(0, E, (1,), generator=g).item())] += 1
        perm = torch.randperm(T, generator=g)
        idx, start = [], 0
        for e in range(E):
            n_e = tiles_per_expert[e] * tile
            idx.append(perm[start : start + n_e].to(torch.int32))
            start += n_e
        return idx

    @staticmethod
    def _moe_expert_loop(x, w1, w2, w3, expert_indices, output, num_experts):
        """One MoE forward pass (SwiGLU per expert), accumulating into output."""
        for e in range(num_experts):
            idx = expert_indices[e]
            if idx.numel() == 0:
                continue
            x_expert = x[idx]  # index (gather)
            up = x_expert @ w1[e]  # mm
            gate = x_expert @ w2[e]  # mm
            gated = torch.nn.functional.silu(up) * gate  # silu, mul
            out = gated @ w3[e]  # mm
            # scatter_add_ index must be int64 on CPU
            idx_expanded = idx.to(torch.int64).unsqueeze(1).expand_as(out)
            output.scatter_add_(0, idx_expanded, out)  # scatter_add_

    def test_dynamic_nki_moe_forward_no_recompile(self):
        """E2E MoE forward across changing routing: routes dynamically, is
        correct, and does NOT recompile.

        Step 0 warms the NEFF cache. Steps 1..n use DIFFERENT routing (new
        per-expert token counts = new M shapes). Asserts, across the warm steps:
          - every MoE op executed on the dynamic path (exec_count advanced);
          - the ops saw MULTIPLE distinct M values (proving shape variation);
          - NO new NEFF was compiled (compiled count flat) — recompile-free.
        """
        T, E, H, H4 = self.MOE_T, self.MOE_E, self.MOE_H, self.MOE_H4  # noqa: N806
        torch.manual_seed(0)
        w1 = [(torch.randn(H, H4, dtype=torch.bfloat16) / 64) for _ in range(E)]
        w2 = [(torch.randn(H, H4, dtype=torch.bfloat16) / 64) for _ in range(E)]
        w3 = [(torch.randn(H4, H, dtype=torch.bfloat16) / 64) for _ in range(E)]
        x = torch.randn(T, H, dtype=torch.bfloat16) / 8

        w1_n = [w.to("neuron") for w in w1]
        w2_n = [w.to("neuron") for w in w2]
        w3_n = [w.to("neuron") for w in w3]
        x_n = x.to("neuron")

        entries = {name: _entry(name) for name in self.MOE_OPS}

        def _step(route_seed):
            idx = self._moe_routing_128(route_seed)
            idx_n = [i.to("neuron") for i in idx]
            out_n = torch.zeros(T, H, dtype=torch.bfloat16).to("neuron")
            self._moe_expert_loop(x_n, w1_n, w2_n, w3_n, idx_n, out_n, E)
            ref = torch.zeros(T, H, dtype=torch.bfloat16)
            self._moe_expert_loop(x, w1, w2, w3, idx, ref, E)
            torch.testing.assert_close(out_n.cpu(), ref, rtol=2e-2, atol=2e-2)

        # Warmup step compiles the NEFFs for the baked dims (H, H4, T, dtype).
        _step(route_seed=1)
        compiled_after_warmup = {n: len(e._compiled) for n, e in entries.items()}
        exec_after_warmup = {n: e._exec_count for n, e in entries.items()}
        for e in entries.values():
            e._exec_ms.clear()

        # Warm steps: different routing => different per-expert token counts (M).
        # Use seeds spaced apart so the partitions genuinely differ.
        warm_seeds = (5, 9, 13)
        for route_seed in warm_seeds:
            _step(route_seed)

        for name, e in entries.items():
            # 1. dynamic kernel ran during the warm steps (>= one exec per step).
            execs = e._exec_count - exec_after_warmup[name]
            assert execs >= len(warm_seeds), (
                f"{name}: dynamic kernel ran only {execs} times across "
                f"{len(warm_seeds)} warm steps — likely fell back to default lowering"
            )
            # 2. it executed on MULTIPLE distinct M shapes (shape variation).
            assert len(e._exec_ms) >= 2, (
                f"{name}: executed at only Ms={e._exec_ms}; expected multiple "
                f"distinct token counts across routing changes"
            )
            # 3. NO recompile: compiled-NEFF count did not grow after warmup.
            assert len(e._compiled) == compiled_after_warmup[name], (
                f"{name}: recompiled on routing change — compiled NEFFs grew from "
                f"{compiled_after_warmup[name]} to {len(e._compiled)} "
                f"(dynamic shapes not reused)"
            )

    @pytest.mark.parametrize("H", [640, 576, 384, 1000])
    def test_dynamic_nki_arbitrary_h_silu_backward(self, H):  # noqa: N803
        M = 256  # noqa: N806
        x = (torch.randn(M, H, dtype=torch.bfloat16) / 4).to("neuron").requires_grad_(True)
        grad_out = (torch.randn(M, H, dtype=torch.bfloat16) / 4).to("neuron")
        with _assert_dynamic_ran("silu_backward"):
            (dx,) = torch.autograd.grad(torch.nn.functional.silu(x), x, grad_out)
        x_c = x.detach().cpu().float().requires_grad_(True)
        (dx_ref,) = torch.autograd.grad(torch.nn.functional.silu(x_c), x_c, grad_out.cpu().float())
        torch.testing.assert_close(dx.cpu().float(), dx_ref, rtol=1e-2, atol=1e-2)

    # backward mm disambiguation: grad_weight (transposed mat1) -> "mm_k",
    # grad_input/fwd (contiguous mat1) -> "mm". See dispatch_entry._resolve_entry.
    def test_dynamic_nki_mm_backward_routing_no_recompile(self):
        """grad_weight routes to mm_k, everything else to mm; no recompile on a
        token-count change."""
        H, H4 = 2048, 4096  # noqa: N806
        mm = _entry("mm")
        mm_k = _entry("mm_k")

        def _fwd_bwd(n):
            dt = torch.bfloat16
            x = (torch.randn(n, H, dtype=dt) / 64).to("neuron").requires_grad_(True)
            w1 = (torch.randn(H, H4, dtype=dt) / 64).to("neuron").requires_grad_(True)
            w3 = (torch.randn(H4, H, dtype=dt) / 64).to("neuron").requires_grad_(True)
            out = torch.nn.functional.silu(x @ w1) @ w3
            (out * out).sum().backward()  # non-degenerate loss (no stride-0 grad seed)
            torch_neuronx.synchronize()

        _fwd_bwd(384)  # warmup
        mm_neffs, mmk_neffs = len(mm._compiled), len(mm_k._compiled)
        mm_execs, mmk_execs = mm._exec_count, mm_k._exec_count

        _fwd_bwd(512)  # different token count -> must not recompile

        assert mm_k._exec_count > mmk_execs, "grad_weight not routed to mm_k"
        assert mm._exec_count > mm_execs, "fwd/grad_input not routed to mm"
        assert len(mm._compiled) == mm_neffs, "mm recompiled on token change"
        assert len(mm_k._compiled) == mmk_neffs, "mm_k recompiled on token change"

    @pytest.mark.parametrize("n", [200, 129, 383])
    def test_dynamic_nki_mm_backward_non_128_count(self, n):
        """Forward and backward use exact non-128 token counts and match CPU."""
        H, H4 = 2048, 4096  # noqa: N806
        mm, mm_k, sb = _entry("mm"), _entry("mm_k"), _entry("silu_backward")

        def _fwd_bwd(device):
            g = torch.Generator().manual_seed(3)
            x = (torch.randn(n, H, dtype=torch.bfloat16, generator=g) / 64).to(device)
            w1 = (torch.randn(H, H4, dtype=torch.bfloat16, generator=g) / 64).to(device)
            w3 = (torch.randn(H4, H, dtype=torch.bfloat16, generator=g) / 64).to(device)
            x, w1, w3 = (t.detach().requires_grad_(True) for t in (x, w1, w3))
            out = torch.nn.functional.silu(x @ w1) @ w3
            (out * out).sum().backward()
            if device == "neuron":
                torch_neuronx.synchronize()
            return [t.grad.cpu() for t in (x, w1, w3)]

        mm_e, mmk_e, sb_e = mm._exec_count, mm_k._exec_count, sb._exec_count
        neuron_grads = _fwd_bwd("neuron")
        assert mm._exec_count > mm_e, "grad_input not routed to mm at non-128 count"
        assert mm_k._exec_count > mmk_e, "grad_weight not routed to mm_k at non-128 count"
        assert sb._exec_count > sb_e, "silu_backward not routed at non-128 count"
        for gi, (gn, gc) in enumerate(zip(neuron_grads, _fwd_bwd("cpu"), strict=True)):
            torch.testing.assert_close(gn, gc, rtol=3e-2, atol=3e-2, msg=f"grad[{gi}] mismatch")

    # generalized mm: any positive K, N a multiple of num_programs (ragged k-tile /
    # n-tile), sharded.
    @pytest.mark.parametrize(
        "K, N",
        [
            (2048, 4096),  # both %1024 (regression)
            (2048, 1408),  # N = 512+512+384 (non-%512 remainder)
            (1408, 2048),  # K = 11 tiles (partial final k-block)
            (256, 256),  # tiny K, N < 512
            (128, 128),  # smallest single tile
            (2048, 352),  # dsv3 16B TP4 w1/w3: N=352 not %128 (ragged n-tile)
            (352, 2048),  # dsv3 16B TP4 w2: K=352 not %128 (partial final k-tile, width 96)
            (352, 352),  # both K and N ragged (non-128)
            (129, 256),  # K=129: final k-tile width 1 (smallest remainder)
            (255, 256),  # K=255: final k-tile width 127 (largest remainder)
            (256, 130),  # N=130: ragged n-tile, even so LNC-shardable
            (16384, 4096),  # adaptive block_size_n -> 512
            (32768, 512),  # adaptive block_size_n -> 256
            (65536, 256),  # adaptive block_size_n -> 128
        ],
    )
    def test_dynamic_nki_mm_generalized_shapes(self, K, N):  # noqa: N803
        mm = _entry("mm")
        execs = mm._exec_count
        a = torch.randn(384, K, dtype=torch.bfloat16) / 8
        w = torch.randn(K, N, dtype=torch.bfloat16) / 8
        ref = a.float() @ w.float()
        with _assert_dynamic_ran("mm"):
            got = torch.mm(a.to("neuron"), w.to("neuron")).cpu().float()
        assert mm._exec_count > execs
        torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)

    def test_dynamic_nki_mm_over_capacity_declines(self):
        # Weight-resident rhs is (K/128)*block_width*2 bytes/partition; SBUF is 192 KiB.
        # The kernel picks an adaptive block_width (1024/512/256/128 by K), so it declines
        # only when even width-128 over-subscribes: (K/128)*min(128,shard_n)*2 > budget.
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters.matmul import (
            _can_handle_mm,
        )

        # K=16384,N=4096: width-1024 = 256 KiB (over), but width-512 = 128 KiB fits ->
        # ACCEPTED (runs dynamically at the shrunk block width).
        big_a = torch.empty(128, 16384, dtype=torch.bfloat16, device="neuron")
        big_w = torch.empty(16384, 4096, dtype=torch.bfloat16, device="neuron")
        assert _can_handle_mm(big_a, big_w) is True
        # K=131072,N=256: even width-128 = 256 KiB/partition over budget -> DECLINES.
        # (N=256 keeps the rhs alloc ~67 MB — can_handle only reads shape metadata.)
        huge_a = torch.empty(128, 131072, dtype=torch.bfloat16, device="neuron")
        huge_w = torch.empty(131072, 256, dtype=torch.bfloat16, device="neuron")
        assert _can_handle_mm(huge_a, huge_w) is False
        ok_a = torch.empty(128, 2048, dtype=torch.bfloat16, device="neuron")
        ok_w = torch.empty(2048, 4096, dtype=torch.bfloat16, device="neuron")
        assert _can_handle_mm(ok_a, ok_w) is True
        # N not divisible by num_programs (e.g. odd N under LNC>=2) declines -> native.
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        if lnc >= 2:
            odd_a = torch.empty(128, 256, dtype=torch.bfloat16, device="neuron")
            odd_w = torch.empty(256, lnc * 4 + 1, dtype=torch.bfloat16, device="neuron")
            assert _can_handle_mm(odd_a, odd_w) is False

    # Generalized mm_k: M and N are baked, so the kernel peels a short final tile.
    # A decline is not free here. This op is the MoE backward dW, so a decline becomes a
    # `prologue` recompile. DSv3-16B at TP4 has M or N = 1408/4 = 352 on every expert.
    @pytest.mark.parametrize(
        "M, N",
        [
            (2048, 4096),  # both aligned (regression)
            (2048, 512),  # smallest aligned N
            (2048, 352),  # dsv3 16B TP4 w1/w3 dW: N below one n-tile
            (352, 2048),  # dsv3 16B TP4 w2 dW: M = 128 + 128 + 96
            (352, 352),  # both dims ragged
            (96, 130),  # no full tile in either dim
            (128, 4096),  # single m-tile, 8 full n-tiles
            (129, 513),  # 1-wide m-tail and n-tail (smallest remainders)
        ],
    )
    def test_dynamic_nki_mm_k_generalized_shapes(self, M, N):  # noqa: N803
        """grad_weight = x_e.T @ dout for a ragged M and N, at a K of 2 contraction tiles."""
        K = 200  # noqa: N806  (K_ceil = 256)
        g = torch.Generator().manual_seed(M + N)
        x = torch.randn(K, M, dtype=torch.bfloat16, generator=g) / 8
        d = torch.randn(K, N, dtype=torch.bfloat16, generator=g) / 8
        ref = x.float().t() @ d.float()
        mat1 = x.to("neuron").t()  # stride (1, M) -> _resolve_entry routes to mm_k
        with _assert_dynamic_ran("mm_k"):
            got = torch.mm(mat1, d.to("neuron")).cpu().float()
        torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)

    # The K tail (1..128 rows at a runtime count) runs through the same ragged-M/N
    # tile helpers as the full K tiles. 129 -> 1 full K tile + 1 row, 255 -> + 127
    # rows, 256 -> + a full 128-row tail, 128 -> 0 full K tiles + 128 rows.
    @pytest.mark.parametrize("K", [128, 129, 255, 256, 383])
    @pytest.mark.parametrize("M, N", [(2048, 352), (352, 352), (129, 513), (96, 130)])
    def test_dynamic_nki_mm_k_k_tail_with_ragged_m_n(self, M, N, K):  # noqa: N803
        g = torch.Generator().manual_seed(M * 7 + N * 3 + K)
        x = torch.randn(K, M, dtype=torch.bfloat16, generator=g) / 8
        d = torch.randn(K, N, dtype=torch.bfloat16, generator=g) / 8
        ref = x.float().t() @ d.float()
        mat1 = x.to("neuron").t()  # stride (1, M) -> _resolve_entry routes to mm_k
        with _assert_dynamic_ran("mm_k"):
            got = torch.mm(mat1, d.to("neuron")).cpu().float()
        torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)

    def test_dynamic_nki_mm_k_no_recompile_across_k(self):
        """One NEFF for each (M, N) at the DSv3 dW shapes. Every per-expert token count
        reuses it, also a count below one contraction tile."""
        mm_k = _entry("mm_k")
        for M, N in ((2048, 352), (352, 2048)):  # noqa: N806
            compiled = None
            for K in (46, 130, 200, 384, 500):  # noqa: N806
                x = (torch.randn(K, M, dtype=torch.bfloat16) / 8).to("neuron")
                d = (torch.randn(K, N, dtype=torch.bfloat16) / 8).to("neuron")
                with _assert_dynamic_ran("mm_k"):
                    torch.mm(x.t(), d)
                torch_neuronx.synchronize()
                if compiled is None:
                    compiled = len(mm_k._compiled)
                assert len(mm_k._compiled) == compiled, (
                    f"mm_k recompiled at M={M} N={N} K={K}: NEFFs "
                    f"{compiled} -> {len(mm_k._compiled)}"
                )

    def test_dynamic_nki_pad_rows_compiles_nothing_per_count(self):
        """`_pad_rows_to` must not key a NEFF on target_rows. A 128-multiple ceiling puts
        every padded row in the last tile, so only that fixed block needs zeroing."""
        import torch_neuronx._C as _C
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
            _ceil_to_tile,
            _pad_rows_to,
        )

        def keys():
            return {e["cache_key"] for e in _C._get_compilation_cache_entries()}

        C = 2048  # noqa: N806
        warm = (torch.randn(46, C, dtype=torch.bfloat16) / 8).to("neuron")
        _pad_rows_to(warm, _ceil_to_tile(46)).sum().to("cpu")
        before = keys()
        for K in (200, 384, 500, 700):  # noqa: N806
            src = (torch.randn(K, C, dtype=torch.bfloat16) / 8).to("neuron")
            out = _pad_rows_to(src, _ceil_to_tile(K))
            torch_neuronx.synchronize()
            assert tuple(out.shape) == (_ceil_to_tile(K), C)
            torch.testing.assert_close(out[:K].cpu(), src.cpu(), rtol=0, atol=0)
            assert bool((out[K:].cpu() == 0).all()), f"pad rows not zero at K={K}"
        new = sorted(keys() - before)
        assert not new, f"pad compiled {len(new)} new NEFF(s): {new}"

    def test_dynamic_nki_mm_k_over_capacity_declines(self):
        """Decline an N that is wider than the [128, N] SBUF buffer. Also decline a zero
        extent."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapter_utils import (
            _MM_RESIDENT_BUDGET,
        )
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters.matmul_k import (
            _can_handle_mm_k,
        )

        nb = {"dtype": torch.bfloat16, "device": "neuron"}
        n_max = _MM_RESIDENT_BUDGET // 2  # bf16: 2 bytes/element/partition
        mat1 = torch.empty(2048, 200, **nb)
        assert _can_handle_mm_k(mat1, torch.empty(200, 4096, **nb)) is True
        assert _can_handle_mm_k(mat1, torch.empty(200, n_max, **nb)) is True
        assert _can_handle_mm_k(mat1, torch.empty(200, n_max + 1, **nb)) is False
        # K == 0 has nothing to contract. N == 0 has no output column.
        assert _can_handle_mm_k(torch.empty(2048, 0, **nb), torch.empty(0, 352, **nb)) is False
        assert _can_handle_mm_k(mat1, torch.empty(200, 0, **nb)) is False

    # backward ops asserted on (mm/mm_k = grad_input/grad_weight).
    MOE_BWD_OPS: ClassVar = [
        "mm",
        "mm_k",
        "silu_backward",
        "index",
        "mul",
        "scatter_add_",
        "gather",
    ]

    @staticmethod
    def _moe_expert_loop_autograd(x, w1, w2, w3, expert_indices, T, H, num_experts):  # noqa: N803
        """MoE forward whose expert-combine is the real scatter_add_ over an expanded
        row index, so the backward goes through aten::gather. index_add's backward is
        index_select and never reaches the row-gather path the MoE actually hits."""
        output = torch.zeros(T, H, dtype=x.dtype, device=x.device)
        for e in range(num_experts):
            idx = expert_indices[e]
            if idx.numel() == 0:
                continue
            x_expert = x[idx]
            gated = torch.nn.functional.silu(x_expert @ w1[e]) * (x_expert @ w2[e])
            out = gated @ w3[e]
            # scatter_add_ index must be int64 on CPU
            output.scatter_add_(0, idx.to(torch.int64).unsqueeze(1).expand_as(out), out)
        return output

    def test_dynamic_nki_moe_backward_no_recompile(self):
        """E2E MoE fwd+bwd across changing routing: every backward op runs dynamic,
        grads match CPU, and no NEFF recompiles after warmup."""
        T, E, H, H4 = self.MOE_T, self.MOE_E, self.MOE_H, self.MOE_H4  # noqa: N806
        torch.manual_seed(0)

        def _mk_weights(device):
            g = torch.Generator().manual_seed(1)
            w1 = [(torch.randn(H, H4, dtype=torch.bfloat16, generator=g) / 64) for _ in range(E)]
            w2 = [(torch.randn(H, H4, dtype=torch.bfloat16, generator=g) / 64) for _ in range(E)]
            w3 = [(torch.randn(H4, H, dtype=torch.bfloat16, generator=g) / 64) for _ in range(E)]
            xv = torch.randn(T, H, dtype=torch.bfloat16, generator=g) / 8

            def move(t):
                return t.to(device).detach().requires_grad_(True)

            return [move(w) for w in w1], [move(w) for w in w2], [move(w) for w in w3], move(xv)

        entries = {name: _entry(name) for name in self.MOE_BWD_OPS}

        def _step(route_seed, on_neuron):
            device = "neuron" if on_neuron else "cpu"
            w1, w2, w3, x = _mk_weights(device)
            idx = self._moe_routing_128(route_seed)
            idx_d = [i.to(device) for i in idx]
            out = self._moe_expert_loop_autograd(x, w1, w2, w3, idx_d, T, H, E)
            (out * out).sum().backward()
            if on_neuron:
                torch_neuronx.synchronize()
            grads = [x.grad, *[w.grad for w in w1], *[w.grad for w in w2], *[w.grad for w in w3]]
            return [g.cpu() for g in grads]

        _step(route_seed=1, on_neuron=True)  # warmup
        compiled_after_warmup = {n: len(e._compiled) for n, e in entries.items()}
        exec_after_warmup = {n: e._exec_count for n, e in entries.items()}
        for e in entries.values():
            e._exec_ms.clear()

        warm_seeds = (5, 9, 13)  # different routing -> different token counts
        for route_seed in warm_seeds:
            neuron_grads = _step(route_seed, on_neuron=True)
            cpu_grads = _step(route_seed, on_neuron=False)
            for gi, (gn, gc) in enumerate(zip(neuron_grads, cpu_grads, strict=True)):
                torch.testing.assert_close(gn, gc, rtol=3e-2, atol=3e-2, msg=f"grad[{gi}] mismatch")

        for name, e in entries.items():
            execs = e._exec_count - exec_after_warmup[name]
            assert execs >= len(warm_seeds), f"{name}: ran only {execs}x (fell back?)"
            assert len(e._exec_ms) >= 2, f"{name}: only saw Ms={e._exec_ms}"
            assert (
                len(e._compiled) == compiled_after_warmup[name]
            ), f"{name}: recompiled on routing change"

    # Ops still expected to recompile per token count (not yet covered). The test fails
    # if the real set diverges either way: a NEW op recompiles, or a listed op stops
    # (cover it, then remove it here).
    MOE_BWD_EXPECTED_RECOMPILES: ClassVar = set()

    def test_dynamic_nki_moe_backward_recompile_set(self):
        """Path-complete recompile check over the fwd+bwd MoE loop (cache-key diff): sees
        every op, not just the ported registry kernels, so it catches recompiling glue
        (cat/sum/index_put) the _compiled-based assertion is blind to."""
        T, E, H, H4 = self.MOE_T, self.MOE_E, self.MOE_H, self.MOE_H4  # noqa: N806

        def _mk(device, g):
            def mk(*s):
                return (
                    (torch.randn(*s, dtype=torch.bfloat16, generator=g) / 64)
                    .to(device)
                    .detach()
                    .requires_grad_(True)
                )

            return (
                [mk(H, H4) for _ in range(E)],
                [mk(H, H4) for _ in range(E)],
                [mk(H4, H) for _ in range(E)],
            )

        def _step(route_seed):
            g = torch.Generator().manual_seed(0)
            w1, w2, w3 = _mk("neuron", g)
            x = (
                (torch.randn(T, H, dtype=torch.bfloat16, generator=g) / 8)
                .to("neuron")
                .detach()
                .requires_grad_(True)
            )
            idx = [i.to("neuron") for i in self._moe_routing_128(route_seed)]
            out = self._moe_expert_loop_autograd(x, w1, w2, w3, idx, T, H, E)
            (out * out).sum().backward()
            torch_neuronx.synchronize()

        got = _recompiling_ops(_step, warm_seed=1, probe_seeds=(5, 9, 13))
        exp = self.MOE_BWD_EXPECTED_RECOMPILES
        assert got == exp, (
            f"recompiling-op set changed: got {sorted(got)}, expected {sorted(exp)}. "
            f"New op -> cover it or add here; missing op -> a gap closed, remove it."
        )


_BOUND_CHECK_FLAG = "--disable-internal-gather-scatter-bound-check"


def _cc_flags_env(global_flag):
    env = os.environ.copy()
    flags = [f for f in env.pop("NEURON_CC_FLAGS", "").split() if f != _BOUND_CHECK_FLAG]
    if global_flag:
        flags.append(_BOUND_CHECK_FLAG)
    if flags:
        env["NEURON_CC_FLAGS"] = " ".join(flags)
    return env


def _subprocess_core():
    visible = os.environ.get("NEURON_RT_VISIBLE_CORES")
    if visible:
        cores = []
        for part in visible.split(","):
            first, _, last = part.partition("-")
            cores.extend(range(int(first), int(last or first) + 1))
    else:
        cores = list(range(int(os.environ.get("TOTAL_DEVICE_COUNT", torch_neuronx.device_count()))))
    worker = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0").removeprefix("gw"))
    # Count down from the last core: the test workers take free cores from the first core up.
    return cores[-1 - worker % len(cores)]


def _run_snippet(snippet, env, *argv):
    env = {**env, "NEURON_RT_VISIBLE_CORES": str(_subprocess_core())}
    env.pop("NEURON_RT_NUM_CORES", None)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet), *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=1200,
    )
    assert result.returncode == 0 and "PASS" in result.stdout, (
        f"rc={result.returncode}\nSTDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )


@pytest.mark.skipif(not _FLAG_ON, reason=_FLAG_OFF_REASON)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.needs_process_isolation(reason="Starts a Neuron subprocess that needs its own core.")
# multi_device stops the root conftest from taking the core of this process.
@pytest.mark.multi_device
class TestDynamicKernelBoundCheck:
    """Adapter NEFFs run without the gather/scatter bound-check flag in NEURON_CC_FLAGS."""

    def test_adapters_run_without_global_flag(self):
        snippet = """
            import torch
            import torch_neuronx
            from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
                get_dynamic_nki_entry,
            )

            for numel in (2, 64, 127, 128, 129, 255, 1000, 4097, 131072, 131073):
                values = torch.randint(-(2**40), 2**40, (numel,), dtype=torch.int64)
                device_values = values.to("neuron")
                torch_neuronx.clear_op_tracking()
                low = device_values.to(torch.int32)
                torch_neuronx.synchronize()
                executed = torch_neuronx.get_executed_ops()
                assert any(op.startswith("dynamic_packed_int64_gather") for op in executed), numel
                assert torch.equal(low.cpu(), values.to(torch.int32)), numel
                print("ok int64_to_int32", numel, flush=True)

            mul = get_dynamic_nki_entry("mul")
            count = mul._exec_count
            a = torch.randn(1, 512, 2048, dtype=torch.bfloat16)
            b = torch.randn(1, 512, 2048, dtype=torch.bfloat16)
            torch.testing.assert_close((a.to("neuron") * b.to("neuron")).cpu(), a * b)
            assert mul._exec_count > count, "mul did not run the dynamic kernel"
            print("PASS")
        """
        env = _cc_flags_env(global_flag=False)
        env["PYTHONFAULTHANDLER"] = "1"
        _run_snippet(snippet, env)

    @pytest.mark.parametrize("global_flag", [False, True])
    def test_compiler_command_has_no_repeated_flags(self, tmp_path, global_flag):
        log = tmp_path / "neuronx-cc.log"
        shim = tmp_path / "bin" / "neuronx-cc"
        shim.parent.mkdir()
        shim.write_text(
            f'#!/bin/bash\necho "$*" >> {log}\nexec {shutil.which("neuronx-cc")} "$@"\n'
        )
        shim.chmod(0o755)
        snippet = """
            import sys
            import torch
            import torch_neuronx

            def step(name):
                with open(sys.argv[1], "a") as f:
                    f.write(f"# {name}\\n")

            a = torch.randn(64, 96)
            idx = torch.tensor([0, 5, 63])
            step("xla")
            out = torch.index_select(a.to("neuron"), 0, idx.to("neuron"))
            torch.testing.assert_close(out.cpu(), a[idx])
            step("compile")
            fn = torch.compile(lambda x: torch.sin(x) * 2, backend="neuron")
            torch.testing.assert_close(fn(a.to("neuron")).cpu(), torch.sin(a) * 2)
            step("adapter")
            values = torch.randint(-(2**40), 2**40, (1000,), dtype=torch.int64)
            assert torch.equal(values.to("neuron").to(torch.int32).cpu(), values.to(torch.int32))
            print("PASS")
        """
        env = _cc_flags_env(global_flag)
        env["PATH"] = f"{shim.parent}:{env['PATH']}"
        for name in ("NEFF_CACHE_DIR", "NEFF_LOCAL_CACHE_DIR", "HLO_CACHE_DIR"):
            env[f"TORCH_NEURONX_{name}"] = str(tmp_path / name)
        _run_snippet(snippet, env, str(log))

        commands = {}
        step = None
        for line in log.read_text().splitlines():
            if line.startswith("# "):
                step = line[2:]
            elif line.startswith("compile "):
                commands.setdefault(step, []).append(line.split())
        assert set(commands) == {"xla", "compile", "adapter"}, commands
        for step, cmds in commands.items():
            for cmd in cmds:
                names = [arg.split("=")[0] for arg in cmd if arg.startswith("-")]
                assert len(names) == len(set(names)), f"{step}: {' '.join(cmd)}"
                if global_flag:
                    assert _BOUND_CHECK_FLAG in cmd, f"{step}: {' '.join(cmd)}"
                elif step != "adapter":
                    assert _BOUND_CHECK_FLAG not in cmd, f"{step}: {' '.join(cmd)}"
        assert any(_BOUND_CHECK_FLAG in cmd for cmd in commands["adapter"]), commands["adapter"]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.needs_process_isolation(reason="Starts a Neuron subprocess that needs its own core.")
@pytest.mark.multi_device
class TestRowScatterBoundCheck:
    """n <= T: the row scatter-add checks its index in a NEFF of its own, which keeps the compiler
    gather/scatter bound check that the row kernel NEFF turns off."""

    @pytest.mark.skipif(
        _BOUND_CHECK_FLAG in os.environ.get("NEURON_CC_FLAGS", ""),
        reason="NEURON_CC_FLAGS removes the device bound check",
    )
    @pytest.mark.parametrize("dynamic", [False, True], ids=["default", "dynamic"])
    def test_out_of_range_index_stays_in_self(self, dynamic):
        """n <= T, out-of-range index: the call raises and no update lands in the tensors around
        self, with and without dynamic NKI kernels. A valid call first keeps the bad call from
        syncing before the kernel runs."""
        snippet = """
            import torch
            import torch_neuronx

            T, H, n = 1024, 256, 512
            src = torch.ones(n, H).to("neuron")
            for op in ("scatter_add_", "index_put_"):
                def call(base, idx):
                    if op == "scatter_add_":
                        return base.scatter_add_(0, idx.unsqueeze(1).expand(n, H), src)
                    return base.index_put_((idx,), src, accumulate=True)

                idx = torch.randperm(T)[:n]
                call(torch.zeros(T, H).to("neuron"), idx.to("neuron"))
                torch_neuronx.synchronize()
                idx[:8] = torch.arange(T, T + 8)
                near = [torch.zeros(T, H).to("neuron") for _ in range(4)]
                base = torch.zeros(T, H).to("neuron")
                near += [torch.zeros(T, H).to("neuron") for _ in range(4)]
                try:
                    call(base, idx.to("neuron"))
                    base.cpu()
                    raise AssertionError(f"{op}: no error")
                except (IndexError, RuntimeError):
                    pass
                torch_neuronx.synchronize()
                assert not any(t.cpu().any() for t in near), op
            print("PASS")
        """
        env = _cc_flags_env(global_flag=False)
        env["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"] = "1" if dynamic else "0"
        _run_snippet(snippet, env)

    def test_bound_check_neff_keeps_compiler_check(self, tmp_path):
        log = tmp_path / "neuronx-cc.log"
        shim = tmp_path / "bin" / "neuronx-cc"
        shim.parent.mkdir()
        shim.write_text(
            f'#!/bin/bash\necho "$*" >> {log}\nexec {shutil.which("neuronx-cc")} "$@"\n'
        )
        shim.chmod(0o755)
        snippet = """
            import sys
            import torch
            import torch_neuronx
            from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
                get_dynamic_nki_entry,
            )

            def step(name):
                with open(sys.argv[1], "a") as f:
                    f.write(f"# {name}\\n")

            T, H, n = 1024, 256, 512
            base = torch.zeros(T, H).to("neuron")
            src = torch.ones(n, H).to("neuron")
            entry = get_dynamic_nki_entry("scatter_add_")
            idx = torch.randperm(T)[:n].to(torch.int32)
            step("rows")
            base.scatter_add_(0, idx.to("neuron").unsqueeze(1).expand(n, H), src)
            torch_neuronx.synchronize()
            assert entry._exec_count == 1, entry._exec_count
            ref = torch.zeros(T, H).index_add(0, idx.long(), torch.ones(n, H))
            assert torch.equal(base.cpu(), ref)
            step("out_of_range")
            idx[7] = T
            try:
                base.scatter_add_(0, idx.to("neuron").unsqueeze(1).expand(n, H), src)
                base.cpu()
            except (IndexError, RuntimeError):
                print("PASS")
        """
        env = _cc_flags_env(global_flag=False)
        env["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"] = "1"
        env["PATH"] = f"{shim.parent}:{env['PATH']}"
        for name in ("NEFF_CACHE_DIR", "NEFF_LOCAL_CACHE_DIR", "HLO_CACHE_DIR"):
            env[f"TORCH_NEURONX_{name}"] = str(tmp_path / name)
        _run_snippet(snippet, env, str(log))

        commands = {}
        step = None
        for line in log.read_text().splitlines():
            if line.startswith("# "):
                step = line[2:]
            elif line.startswith("compile "):
                commands.setdefault(step, []).append(line.split())
        rows = commands["rows"]
        # The row kernel compiles as an adapter NEFF with the flag. The check compiles on the eager
        # path, whose commands carry --internal-disable-fma-on-ios.
        adapter = [cmd for cmd in rows if _BOUND_CHECK_FLAG in cmd]
        checks = [cmd for cmd in rows if "--internal-disable-fma-on-ios" in cmd]
        assert len(adapter) == 1, rows
        assert len(checks) == 1, rows
        assert _BOUND_CHECK_FLAG not in checks[0], checks[0]
        assert "out_of_range" not in commands, commands["out_of_range"]


# ═══════════════════════════════════════════════════════════════════════════════
# Dynamic block-strided gather (column-slice copy without recompilation)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.skipif(not _DYN_ON, reason="dynamic NKI kernels are off")
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.needs_process_isolation(reason="Starts a Neuron subprocess that needs its own core.")
@pytest.mark.multi_device
class TestDynamicKernelInCompiledFrame:
    def test_eager_op_in_compiled_frame(self):
        """An op that runs eagerly in a torch.compile frame runs its dynamic kernel, with strict
        fallback on. A fresh process makes the kernel compile cold, as in a model run."""
        snippet = """
            import torch
            import torch_neuronx
            from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
                get_dynamic_nki_entry,
            )

            def execs(name):
                return get_dynamic_nki_entry(name)._exec_count

            @torch.compile(backend="neuron")
            def masked_rows(x, mask):
                return (x * 2)[mask] + 1

            x = torch.randn(256, 64)
            mask = torch.arange(256) % 6 == 0
            before = execs("index")
            got = masked_rows(x.to("neuron"), mask.to("neuron"))
            torch.testing.assert_close(got.cpu(), (x * 2)[mask] + 1)
            assert execs("index") > before, "x[mask] did not run the dynamic kernel"

            @torch.compiler.disable(recursive=False)
            def gather_scatter(x, idx, base, rows, src):
                return x[idx], base.index_add_(0, rows, src)

            @torch.compile(backend="neuron")
            def step(x, idx, base, rows, src):
                gathered, added = gather_scatter(x * 2, idx, base, rows, src)
                return gathered + 1, added * 2

            x2 = torch.randn(512, 32)
            idx = torch.randperm(512)[:100]
            T, H = 1024, 1024
            rows = torch.arange(T).repeat(2)[torch.randperm(2 * T)]
            src = torch.randn(2 * T, H)
            base = torch.randn(T, H)
            ref_added = base.clone().index_add_(0, rows, src) * 2
            index_before, add_before = execs("index"), execs("index_add_")
            args = (x2.to("neuron"), idx.to("neuron"), base.to("neuron"), rows.to("neuron"))
            gathered, added = step(*args, src.to("neuron"))
            torch.testing.assert_close(gathered.cpu(), x2[idx] * 2 + 1)
            torch.testing.assert_close(added.cpu(), ref_added, rtol=1e-4, atol=1e-4)
            assert execs("index") > index_before, "x[idx] did not run the dynamic kernel"
            assert execs("index_add_") > add_before, "index_add_ did not run the dynamic kernel"
            print("PASS")
        """
        env = os.environ.copy()
        env["TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"] = "1"
        _run_snippet(snippet, env)


@pytest.mark.skipif(not _FLAG_ON, reason=_FLAG_OFF_REASON)
class TestDynamicBlockStridedGather:
    """Tests for the dynamic block-strided gather kernel.

    The kernel copies contiguous blocks at regular offsets — the "row-gap" pattern
    from column-slice views (e.g., ``gate_up[:, :1024]`` where ``gate_up`` is
    ``[M, 2048]``). Compiled once per (block_size, row_stride, dtype); M is dynamic.
    """

    @pytest.mark.parametrize("num_rows", [128, 200, 211, 256, 300, 512])
    def test_correctness_varying_m(self, num_rows):
        """Correct results for varying M with H=1024, row_stride=2048."""
        wide = torch.randn(num_rows, 2048, dtype=torch.bfloat16, device="neuron")
        src = wide[:, :1024]
        dst = torch.empty(num_rows, 1024, dtype=torch.bfloat16, device="neuron")
        torch.ops.neuron.nki_strided_copy_(src, dst)
        torch.neuron.synchronize()
        torch.testing.assert_close(dst.cpu(), wide.cpu()[:, :1024].contiguous(), rtol=0, atol=0)

    def test_second_half_offset(self):
        """Handles non-zero storage offset (second half of buffer)."""
        for num_r in [211, 300]:
            wide = torch.randn(num_r, 2048, dtype=torch.bfloat16, device="neuron")
            src = wide[:, 1024:]
            dst = torch.empty(num_r, 1024, dtype=torch.bfloat16, device="neuron")
            torch.ops.neuron.nki_strided_copy_(src, dst)
            torch.neuron.synchronize()
            torch.testing.assert_close(dst.cpu(), wide.cpu()[:, 1024:].contiguous(), rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_dtypes(self, dtype):
        """Works for all supported float dtypes."""
        wide = torch.randn(256, 2048, dtype=dtype, device="neuron")
        dst = torch.empty(256, 1024, dtype=dtype, device="neuron")
        torch.ops.neuron.nki_strided_copy_(wide[:, :1024], dst)
        torch.neuron.synchronize()
        torch.testing.assert_close(dst.cpu(), wide.cpu()[:, :1024].contiguous(), rtol=0, atol=0)

    def test_compile_once_varying_m(self):
        """Compiles nki_strided_copy_ once and handles multiple M values without recompiling.

        Source data is built on CPU and moved to device (a DMA, not a compiled NEFF) so the
        compilation-cache delta measures only nki_strided_copy_ -- an on-device randn would
        itself compile a new NEFF per shape and pollute the recompile count.
        """
        import torch_neuronx._C as _C

        # Warmup: compiles nki_strided_copy_ for (H=1024, row_stride=2048, bf16)
        wide0 = torch.randn(200, 2048, dtype=torch.bfloat16).to("neuron")
        dst0 = torch.empty(200, 1024, dtype=torch.bfloat16, device="neuron")
        torch.ops.neuron.nki_strided_copy_(wide0[:, :1024], dst0)
        torch.neuron.synchronize()

        before = {e["cache_key"] for e in _C._get_compilation_cache_entries()}

        # Multiple M values — all must reuse the same nki_strided_copy_ NEFF
        for num_r in [211, 256, 275, 300, 400]:
            wide = torch.randn(num_r, 2048, dtype=torch.bfloat16).to("neuron")
            dst = torch.empty(num_r, 1024, dtype=torch.bfloat16, device="neuron")
            torch.ops.neuron.nki_strided_copy_(wide[:, :1024], dst)
            torch.neuron.synchronize()
            torch.testing.assert_close(dst.cpu(), wide.cpu()[:, :1024].contiguous(), rtol=0, atol=0)

        after = {e["cache_key"] for e in _C._get_compilation_cache_entries()}
        new_keys = after - before
        assert len(new_keys) == 0, (
            f"nki_strided_copy_ recompiled! {len(new_keys)} new entries: "
            f"{sorted(k[:80] for k in new_keys)}"
        )

    @pytest.mark.parametrize(
        "block_size,row_stride",
        [(512, 1024), (1024, 2048), (256, 1024), (1024, 4096)],
        ids=["H512_S1024", "H1024_S2048", "H256_S1024", "H1024_S4096"],
    )
    def test_different_geometries(self, block_size, row_stride):
        """Different (block_size, row_stride) pairs each compile their own NEFF."""
        num_r = 256
        wide = torch.randn(num_r, row_stride, dtype=torch.bfloat16, device="neuron")
        src = wide[:, :block_size]
        dst = torch.empty(num_r, block_size, dtype=torch.bfloat16, device="neuron")
        torch.ops.neuron.nki_strided_copy_(src, dst)
        torch.neuron.synchronize()
        torch.testing.assert_close(
            dst.cpu(), wide.cpu()[:, :block_size].contiguous(), rtol=0, atol=0
        )


# grouped_mm ragged (pad-free) path. Enabled by TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1
# and gated by ``ragged_grouped_mm_supported``; the aligned factory otherwise pads to
# 128 and slices the padded output before returning.
_GMM_RAGGED_CASES = [
    # (r, d1, d2, g) -- r >= 128 is a kernel constraint
    (384, 256, 128, 4),
    (1024, 512, 352, 8),
    (2048, 256, 128, 16),
    # A last group with many tiles alongside earlier single-tile groups at unaligned
    # bases. Caught a shared-weight-buffer hazard that the cases above do not reach.
    (2048, 512, 352, 8),
]

_GMM_RAGGED_KINDS = [
    "even",
    "first_takes_all",
    "last_takes_all",
    "one_row_each",
    "just_under_128",
    "aligned",  # the ragged kernel must also handle the easy case
    "random",
]


def _gmm_ragged_offs(total, g, kind, seed=0):
    """Group boundaries with no alignment. `kind` names the routing pattern."""
    if kind == "even":
        offs = [min(total, (i + 1) * (total // g)) for i in range(g)]
    elif kind == "first_takes_all":
        offs = [total] * g
    elif kind == "last_takes_all":
        offs = [0] * (g - 1) + [total]
    elif kind == "one_row_each":
        offs = [min(i + 1, total) for i in range(g)]
    elif kind == "just_under_128":
        offs = [min(total, (i + 1) * 128 - 1) for i in range(g)]
    elif kind == "aligned":
        offs = [min(total, (i + 1) * 128) for i in range(g)]
    else:  # random, unaligned
        gen = torch.Generator().manual_seed(seed)
        cuts = torch.randint(0, total + 1, (g - 1,), generator=gen)
        offs = torch.sort(cuts).values.tolist()
    offs = [*offs[: g - 1], total]
    return torch.tensor(offs, dtype=torch.int32)


@pytest.mark.skipif(
    not _FLAG_ON,
    reason=_FLAG_OFF_REASON,
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestGroupedMMRagged:
    """Pad-free grouped_mm: arbitrary offs, no alignment requirement.

    The aligned path is covered by test_grouped_mm.py.
    """

    @pytest.mark.parametrize("form", ["2d3d", "2d2d"])
    def test_declined_shape_runs_on_the_padded_lowering(self, form):
        """A shape that the ragged kernels decline must run on the padded lowering: 2Dx3D with
        fewer rows than one tile, 2Dx2D with one group."""
        from torch_neuronx.python_ops.grouped_mm import ragged_grouped_mm_supported

        torch.manual_seed(0)
        if form == "2d3d":
            offs = torch.tensor([32, 64], dtype=torch.int32)
            a, b = torch.randn(64, 128), torch.randn(2, 128, 256)
        else:
            offs = torch.tensor([256], dtype=torch.int32)
            a, b = torch.randn(128, 256), torch.randn(256, 512)
        a, b = a.to(torch.bfloat16), b.to(torch.bfloat16)
        assert not ragged_grouped_mm_supported(a, b, offs)
        ref = torch._grouped_mm(a.float(), b.float(), offs)
        with track_neuron_ops():
            got = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")
        torch.testing.assert_close(got.float().cpu(), ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("kind", _GMM_RAGGED_KINDS)
    @pytest.mark.parametrize("r, d1, d2, g", _GMM_RAGGED_CASES)
    def test_ragged_2d_3d(self, r, d1, d2, g, kind):
        """a (r, d1) @ b (g, d1, d2) -> (r, d2) with unaligned offs."""
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((r, d1), dtype=dtype) / d1**0.5
        b = torch.randn((g, d1, d2), dtype=dtype) / d1**0.5
        offs = _gmm_ragged_offs(r, g, kind)

        # fp32 oracle: the kernel accumulates wider than bf16.
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.dtype == dtype, "ragged 2Dx3D must return the input dtype"
        assert result.shape == (r, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("kind", _GMM_RAGGED_KINDS)
    @pytest.mark.parametrize("t, d1, d2, g", _GMM_RAGGED_CASES)
    def test_ragged_2d_2d(self, t, d1, d2, g, kind):
        """a (d1, t) @ b (t, d2) -> (g, d1, d2) with unaligned offs."""
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((d1, t), dtype=dtype) / t**0.5
        b = torch.randn((t, d2), dtype=dtype) / t**0.5
        offs = _gmm_ragged_offs(t, g, kind)

        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.dtype == dtype, "ragged 2Dx2D must return the input dtype"
        assert result.shape == (g, d1, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("d1", [352, 200, 96])
    def test_ragged_2d_3d_short_contraction(self, d1):
        """Contraction dim that is not a multiple of 128, so the last chunk is short.

        352 is the MoE hidden dim per shard at TP4, i.e. the down projection's
        contraction; 96 is a single short chunk. Only the 2Dx3D form allows this; the
        2Dx2D d1 is a different axis. Neuron needs a row stride that is a multiple of
        16 bytes, so d1 must stay a multiple of 8 for bfloat16.
        """
        r, d2, g = 1024, 256, 8
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((r, d1), dtype=dtype) / d1**0.5
        b = torch.randn((g, d1, d2), dtype=dtype) / d1**0.5
        offs = _gmm_ragged_offs(r, g, "random")
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.shape == (r, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("d2", [1280, 2048])
    def test_ragged_2d_3d_wide_output(self, d2):
        """Per-core output share above the 512 moving-operand limit, so it tiles.

        Every other case has a share <= 512 and one tile, leaving the final tile's
        width uncomputed.
        """
        r, d1, g = 384, 256, 4
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((r, d1), dtype=dtype) / d1**0.5
        b = torch.randn((g, d1, d2), dtype=dtype) / d1**0.5
        offs = _gmm_ragged_offs(r, g, "just_under_128")
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert result.shape == (r, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("g", [128, 129, 256])
    def test_ragged_2d_2d_many_groups(self, g):
        """g at and past one partition block: the 2Dx2D schedule is computed in blocks
        of 128 experts, so a boundary crossing must not shift the table."""
        d1, t, d2 = 256, 2048, 128
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((d1, t), dtype=dtype) / t**0.5
        b = torch.randn((t, d2), dtype=dtype) / t**0.5
        offs = _gmm_ragged_offs(t, g, "random")
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert result.shape == (g, d1, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("kind", ["random", "one_row_each", "aligned"])
    @pytest.mark.parametrize(
        "d1, d2",
        [
            (352, 128),  # short final D1 tile only
            (256, 2048),  # d2 past the moving free-dim limit only
            (352, 2048),  # both, as a DeepSeek-V3 w1/w3 weight gradient does
        ],
    )
    def test_ragged_2d_2d_wgrad_shapes(self, d1, d2, kind):
        """The 2Dx2D shapes a MoE backward pass asks for.

        A weight gradient has a (d_out, tokens) and b (tokens, d_in), so d1 and d2 are
        free of the 128 and 512 limits.
        """
        t, g = 2048, 8
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((d1, t), dtype=dtype) / t**0.5
        b = torch.randn((t, d2), dtype=dtype) / t**0.5
        offs = _gmm_ragged_offs(t, g, kind)
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.shape == (g, d1, d2)
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=1.6e-2, atol=1e-2)

    @pytest.mark.parametrize("form", ["2d3d", "2d2d"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_ragged_dtypes(self, dtype, form):
        """_RAGGED_DTYPES admits fp16 and fp32 for both forms, so cover both."""
        n, d1, d2, g = 384, 256, 128, 4
        torch.manual_seed(0)
        if form == "2d3d":
            a = (torch.randn((n, d1), dtype=torch.float32) / d1**0.5).to(dtype)
            b = (torch.randn((g, d1, d2), dtype=torch.float32) / d1**0.5).to(dtype)
            expected_shape = (n, d2)
        else:
            a = (torch.randn((d1, n), dtype=torch.float32) / n**0.5).to(dtype)
            b = (torch.randn((n, d2), dtype=torch.float32) / n**0.5).to(dtype)
            expected_shape = (g, d1, d2)
        offs = _gmm_ragged_offs(n, g, "random")
        result_ref = torch._grouped_mm(a.float(), b.float(), offs)
        rtol, atol = _TOL[dtype]

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert result.dtype == dtype
        assert result.shape == expected_shape
        torch.testing.assert_close(result.float().cpu(), result_ref, rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "opts",
        [{"bias": True}, {"out_dtype": torch.float32}],
        ids=["bias", "out_dtype"],
    )
    def test_grouped_mm_declines_unsupported_options(self, opts):
        """The kernels add no bias and always return the input dtype, so a call
        asking for either must raise rather than silently ignoring it."""
        from torch_neuronx.python_ops.grouped_mm import torch_grouped_mm

        r, d1, d2, g = 384, 256, 128, 4
        a = torch.empty((r, d1), dtype=torch.bfloat16, device="meta")
        b = torch.empty((g, d1, d2), dtype=torch.bfloat16, device="meta")
        offs = torch.empty((g,), dtype=torch.int32, device="meta")

        kwargs = dict(opts)
        if kwargs.pop("bias", None):
            kwargs["bias"] = torch.empty((d2,), dtype=torch.bfloat16, device="meta")
        with pytest.raises(NotImplementedError):
            torch_grouped_mm(a, b, offs, **kwargs)

    def test_ragged_no_recompile_across_routings(self):
        """Routing is data, not shape: offs values change every step at fixed shapes."""
        r, d1, d2, g = 2048, 512, 352, 8
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = (torch.randn((r, d1), dtype=dtype) / d1**0.5).to("neuron")
        b = (torch.randn((g, d1, d2), dtype=dtype) / d1**0.5).to("neuron")

        def step(seed):
            offs = _gmm_ragged_offs(r, g, "random", seed=seed).to("neuron")
            torch._grouped_mm(a, b, offs)
            torch_neuronx.synchronize()

        got = _recompiling_ops(step, warm_seed=1, probe_seeds=(5, 9, 13))
        assert not got, f"routing change must not recompile, got {sorted(got)}"


@pytest.mark.skipif(
    not _DYN_ON,
    reason=_FLAG_OFF_REASON,
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestRowSplitPow2:
    """Power-of-two-numel add / sub / mul / last-dim sum run as two row parts; results match CPU."""

    @pytest.fixture(autouse=True)
    def _small_threshold(self, shape_gate):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import row_split

        shape_gate(row_split, "POW2_SPLIT_MIN", 1 << 16)
        torch.manual_seed(0)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize(
        "form",
        [
            "mul_same",
            "mul_rows",
            "mul_rows_swapped",
            "add",
            "add_alpha",
            "sub_alpha",
            "mul_out",
            "mul_3d",
        ],
    )
    def test_binary(self, dtype, form):
        shape = (64, 32, 64) if form == "mul_3d" else (512, 256)
        x = torch.randn(shape).to(dtype)
        y = torch.randn(shape).to(dtype)
        s = torch.rand(*shape[:-1], 1).to(dtype)
        fns = {
            "mul_same": (lambda a, b, c: a * b, "mul"),
            "mul_rows": (lambda a, b, c: a * c, "mul"),
            "mul_rows_swapped": (lambda a, b, c: c * a, "mul"),
            "add": (lambda a, b, c: a + b, "add"),
            "add_alpha": (lambda a, b, c: torch.add(a, b, alpha=2), "add"),
            "sub_alpha": (lambda a, b, c: torch.sub(a, b, alpha=0.5), "sub"),
            "mul_out": (lambda a, b, c: torch.mul(a, b, out=torch.empty_like(a)), "mul"),
            "mul_3d": (lambda a, b, c: a * c, "mul"),
        }
        fn, op = fns[form]
        ref = fn(x, y, s)
        dev = [t.to("neuron") for t in (x, y, s)]
        with _assert_dynamic_ran(f"{op}_row_split"):
            got = fn(*dev).cpu()
        assert got.shape == ref.shape and got.dtype == ref.dtype
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_sum_last_dim(self, dtype, keepdim):
        x = torch.randn(512, 256).to(dtype)
        with _assert_dynamic_ran("sum_row_split"):
            got = x.to("neuron").sum(-1, keepdim=keepdim).cpu()
        ref = x.float().sum(-1, keepdim=keepdim)
        rtol, atol = _TOL[dtype]
        torch.testing.assert_close(got.float(), ref, rtol=rtol, atol=atol * 16)

    def test_declines(self):
        cases = [
            (torch.randn(512, 255), torch.randn(512, 255)),  # numel not a power of two
            (torch.randn(4, 128, 128), torch.randn(4, 128, 128)),  # dim 0 too short to split
            (torch.randn(512, 256), torch.randn(1, 256)),  # dim-0 broadcast
            (torch.randn(512, 256), torch.randn(512, 256).bfloat16()),  # mixed dtypes promote
            (torch.randn(256, 512).t(), torch.randn(512, 256)),  # non-contiguous operand
        ]
        for a, b in cases:
            with _assert_dynamic_skipped("mul_row_split"):
                got = (a.to("neuron") * b.to("neuron")).cpu()
            torch.testing.assert_close(got, a * b)
        a, b = torch.randn(512, 256), torch.randn(512, 256)
        out = torch.empty(256, 512, device="neuron").t()
        with _assert_dynamic_skipped("mul_row_split"):
            torch.mul(a.to("neuron"), b.to("neuron"), out=out)
        torch.testing.assert_close(out.cpu(), a * b)
        x = torch.randn(512, 256)
        with _assert_dynamic_skipped("sum_row_split"):
            torch.testing.assert_close(x.to("neuron").sum(0).cpu(), x.sum(0), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "shape,split",
        [
            ((256, 256), True),
            ((512, 256), True),
            ((32, 2048), True),
            ((128, 256), False),
            ((256, 255), False),
            ((65536,), False),
        ],
        ids=["at_min", "past_min", "dim0_32", "below_min", "not_pow2", "rank1"],
    )
    def test_threshold(self, shape, split):
        x, s = torch.randn(shape), torch.rand(*shape[:-1], 1)
        check = _assert_dynamic_ran if split else _assert_dynamic_skipped
        with check("mul_row_split"):
            got = (x.to("neuron") * s.to("neuron")).cpu()
        torch.testing.assert_close(got, x * s, rtol=0, atol=0)

    @pytest.mark.parametrize("rows,execs", [(512, 1), (1024, 2)], ids=["one_split", "nested"])
    def test_short_part_on_the_cliff_splits_again(self, rows, execs):
        x, s = torch.randn(rows, 1024), torch.rand(rows, 1)
        with _assert_dynamic_ran("mul_row_split") as e:
            before = e._exec_count
            got = (x.to("neuron") * s.to("neuron")).cpu()
            assert e._exec_count - before == execs
        torch.testing.assert_close(got, x * s, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "op,fn",
        [
            ("mul", lambda x, s: (x * 8).int() * (s * 8).int()),
            ("mul", lambda x, s: x * x[0]),
            ("mul", lambda x, s: x * x.t().contiguous().t()),
            ("add", lambda x, s: s + x),
            ("sum", lambda x, s: x.sum(-1, dtype=torch.float32)),
            ("sum", lambda x, s: x.sum()),
        ],
        ids=["int32", "rank1_operand", "strided_second", "add_small_first", "sum_dtype", "sum_all"],
    )
    def test_gate_declines(self, op, fn):
        x, s = torch.randn(512, 256), torch.rand(512, 1)
        with _assert_dynamic_skipped(f"{op}_row_split"):
            got = fn(x.to("neuron"), s.to("neuron")).cpu()
        torch.testing.assert_close(got, fn(x, s), rtol=1e-4, atol=1e-4)

    def test_combine_autograd(self):
        """The MoE combine ``(x.float() * s[:, None]).to(x.dtype)``, forward and backward."""
        x = torch.randn(512, 256).bfloat16()
        s = torch.rand(512)
        go = torch.randn(512, 256).bfloat16()
        res = {}
        for dev in ("cpu", "neuron"):
            xr = x.clone().to(dev).requires_grad_(True)
            sr = s.clone().to(dev).requires_grad_(True)
            y = (xr.to(torch.float32) * sr.reshape(-1, 1)).to(torch.bfloat16)
            y.backward(go.to(dev))
            res[dev] = (y.detach().cpu(), xr.grad.cpu(), sr.grad.cpu())
        torch.testing.assert_close(res["neuron"][0], res["cpu"][0], rtol=0, atol=0)
        torch.testing.assert_close(res["neuron"][1], res["cpu"][1], rtol=0, atol=0)
        torch.testing.assert_close(res["neuron"][2], res["cpu"][2], rtol=1e-5, atol=1e-4)

    def test_in_place_and_resized_out_decline(self, monkeypatch):
        a, b = torch.randn(512, 256), torch.randn(512, 256)
        x = a.to("neuron")
        with _assert_dynamic_skipped("mul_row_split"):
            x.mul_(b.to("neuron"))
        torch.testing.assert_close(x.cpu(), a * b)
        # Keep the plain dynamic add off: it cannot resize out= either.
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "1")
        out = torch.empty(0, device="neuron")
        with _assert_dynamic_skipped("add_row_split"):
            torch.add(a.to("neuron"), b.to("neuron"), out=out)
        assert out.shape == (512, 256)
        torch.testing.assert_close(out.cpu(), a + b)

    @pytest.mark.parametrize(
        "op,shape,fn",
        [
            ("mul", (16, 4096), lambda x, y: x * y),
            ("sum", (64, 32, 64), lambda x, y: x.sum(-1)),
        ],
        ids=["mul_short_dim0", "sum_rank3"],
    )
    def test_decline_falls_through_to_plain_entry(self, monkeypatch, op, shape, fn):
        """A cliff call the split declines runs the plain dynamic entry, as without the split."""
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "0")
        x, y = torch.randn(shape), torch.randn(shape)
        with _assert_dynamic_skipped(f"{op}_row_split"), _assert_dynamic_ran(op):
            got = fn(x.to("neuron"), y.to("neuron")).cpu()
        torch.testing.assert_close(got, fn(x, y), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "form",
        ["mul_rows", "mul_same", "add_alpha", "sub", "sum_keepdim"],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=lambda d: _DTYPE_ID[d])
    def test_bitwise_equal_to_unsplit(self, dtype, form):
        x = torch.randn(512, 256)
        x[0, :4] = torch.tensor([float("inf"), float("-inf"), float("nan"), -0.0])
        x, y, s = x.to(dtype), torch.randn(512, 256).to(dtype), torch.rand(512, 1).to(dtype)
        s[1] = float("inf")
        fns = {
            "mul_rows": (lambda a, b, c: a * c, "mul"),
            "mul_same": (lambda a, b, c: a * b, "mul"),
            "add_alpha": (lambda a, b, c: torch.add(a, b, alpha=0.5), "add"),
            "sub": (lambda a, b, c: a - b, "sub"),
            "sum_keepdim": (lambda a, b, c: a.sum(-1, keepdim=True), "sum"),
        }
        fn, op = fns[form]
        dev = [t.to("neuron") for t in (x, y, s)]
        with _static_lowering():
            ref = fn(*dev).cpu()
        with _assert_dynamic_ran(f"{op}_row_split"):
            got = fn(*dev).cpu()
        assert got.shape == ref.shape and got.dtype == ref.dtype
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        assert torch.equal(got.view(bits), ref.view(bits))


@pytest.mark.skipif(
    not _DYN_ON,
    reason="dynamic NKI is disabled. Export TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1 to run.",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestRowSplitGate:
    """The row split takes exactly the power-of-two cliff shapes at the real threshold."""

    @staticmethod
    def _empty(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="neuron")

    def test_is_pow2_cliff(self):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters.row_split import (
            POW2_SPLIT_MIN,
            is_pow2_cliff,
        )

        assert POW2_SPLIT_MIN == 1 << 27
        e = self._empty
        assert is_pow2_cliff(e(65536, 2048))
        assert is_pow2_cliff(e(131072, 2048, dtype=torch.bfloat16))
        assert is_pow2_cliff(e(65536, 2048, dtype=torch.float16))
        assert is_pow2_cliff(e(64, 1024, 2048))
        assert not is_pow2_cliff(e(32768, 2048))  # 2^26
        assert not is_pow2_cliff(e(65535, 2048))
        assert not is_pow2_cliff(e(131072, 2040))
        assert not is_pow2_cliff(e(1 << 27))  # rank 1
        assert not is_pow2_cliff(e(65536, 2048, dtype=torch.int32))
        assert not is_pow2_cliff(e(2048, 65536).t())
        assert not is_pow2_cliff(torch.empty(65536, 2048))

    def test_binary_gate(self):
        e = self._empty
        x = e(65536, 2048)
        mul, add = _entry("mul_row_split"), _entry("add_row_split")
        assert mul.can_handle(x, e(65536, 2048))
        assert mul.can_handle(x, e(65536, 1))
        assert mul.can_handle(e(65536, 1), x)
        assert add.can_handle(x, e(65536, 1), alpha=2)
        assert not add.can_handle(e(65536, 1), x)
        assert not mul.can_handle(x, e(1, 2048))
        assert not mul.can_handle(x, e(2048))
        assert not mul.can_handle(x, e(65536, 1, dtype=torch.bfloat16))
        assert not mul.can_handle(x, 2.0)
        assert not mul.can_handle(x, e(2048, 65536).t())
        assert mul.can_handle(x, x, out=e(65536, 2048))
        assert not mul.can_handle(x, x, out=e(0))
        assert not mul.can_handle(x, x, out=e(2048, 65536).t())

    def test_sum_gate(self):
        e = self._empty
        x = e(65536, 2048)
        s = _entry("sum_row_split")
        assert s.can_handle(x, [-1])
        assert s.can_handle(x, [1], True)
        assert s.can_handle(x, [1], True, out=e(65536, 1))
        assert not s.can_handle(x, [0])
        assert not s.can_handle(x, [-1], dtype=torch.float32)
        assert not s.can_handle(x, None)
        assert not s.can_handle(e(64, 1024, 2048), [-1])
        assert not s.can_handle(x, [-1], out=e(65536, 1))

    def test_cliff_shape_bitwise_equal_to_unsplit(self):
        x = torch.randn(65536, 2048).bfloat16().to("neuron")
        s = torch.rand(65536, 1).bfloat16().to("neuron")
        with _static_lowering():
            ref = (x * s).cpu()
        with _assert_dynamic_ran("mul_row_split"):
            got = (x * s).cpu()
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(
    not _DYN_ON,
    reason="dynamic NKI is disabled. Export TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1 to run.",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestAlignedCliff:
    """Byte-aligned cliff shapes (not a power-of-two numel): mul / add / sub split, in-place add_
    splits, and a row index runs as index_select. Thresholds are lowered so the shapes are small;
    the power-of-two branch is switched off so only the aligned branch can fire."""

    @pytest.fixture(autouse=True)
    def _small_thresholds(self, shape_gate):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import row_split

        shape_gate(row_split, "POW2_SPLIT_MIN", 1 << 40)
        shape_gate(row_split, "CLIFF_MIN_BYTES", 1 << 19)
        shape_gate(row_split, "CLIFF_ALIGN_BYTES", 1 << 18)
        torch.manual_seed(0)

    @staticmethod
    def _rows(dtype):
        # 3 * 2^18 bytes in either dtype width
        return 192 if dtype == torch.float32 else 384

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize(
        "form", ["mul_rows", "mul_rows_swapped", "mul_same", "add_alpha", "sub"]
    )
    def test_binary_bitwise(self, dtype, form):
        m = self._rows(dtype)
        x = torch.randn(m, 1024)
        x[0, :4] = torch.tensor([float("inf"), float("-inf"), float("nan"), -0.0])
        x, y, s = x.to(dtype), torch.randn(m, 1024).to(dtype), torch.rand(m, 1).to(dtype)
        fns = {
            "mul_rows": (lambda a, b, c: a * c, "mul"),
            "mul_rows_swapped": (lambda a, b, c: c * a, "mul"),
            "mul_same": (lambda a, b, c: a * b, "mul"),
            "add_alpha": (lambda a, b, c: torch.add(a, b, alpha=0.5), "add"),
            "sub": (lambda a, b, c: a - b, "sub"),
        }
        fn, op = fns[form]
        dev = [t.to("neuron") for t in (x, y, s)]
        with _static_lowering():
            ref = fn(*dev).cpu()
        with _assert_dynamic_ran(f"{op}_row_split"):
            got = fn(*dev).cpu()
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        assert got.shape == ref.shape and torch.equal(got.view(bits), ref.view(bits))
        torch.testing.assert_close(got, fn(x, y, s), rtol=0, atol=0, equal_nan=True)

    def test_sum_stays_unsplit(self):
        """A split fp32 sum is not bitwise equal to the unsplit one, so sum keeps the power-of-two
        rule only."""
        x = torch.randn(self._rows(torch.float32), 1024)
        with _assert_dynamic_skipped("sum_row_split"):
            got = x.to("neuron").sum(-1, keepdim=True).cpu()
        torch.testing.assert_close(got, x.sum(-1, keepdim=True), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "rows,split",
        [(128, True), (320, True), (64, False), (160, False), (200, False)],
        ids=["at_min_2^19", "aligned_5x2^18", "below_min", "unaligned_5x2^17", "unaligned_rows"],
    )
    def test_threshold(self, rows, split):
        x, s = torch.randn(rows, 1024), torch.rand(rows, 1)
        check = _assert_dynamic_ran if split else _assert_dynamic_skipped
        with check("mul_row_split"):
            got = (x.to("neuron") * s.to("neuron")).cpu()
        torch.testing.assert_close(got, x * s, rtol=0, atol=0)

    @pytest.mark.parametrize("rows", [24, 40], ids=["under_32_rows", "rows_not_multiple_of_16"])
    def test_aligned_rows_without_cut_decline(self, rows):
        """An aligned byte size whose row count cannot split keeps the default lowering."""
        x, s = torch.randn(rows, 16384), torch.rand(rows, 1)
        with _assert_dynamic_skipped("mul_row_split"):
            got = (x.to("neuron") * s.to("neuron")).cpu()
        torch.testing.assert_close(got, x * s, rtol=0, atol=0)

    @pytest.mark.parametrize("rows,split", [(128, True), (64, False)], ids=["at_min", "below_min"])
    def test_add_inplace_threshold(self, rows, split):
        a, b = torch.randn(rows, 1024), torch.randn(rows, 1024)
        x = a.to("neuron")
        check = _assert_dynamic_ran if split else _assert_dynamic_skipped
        with check("add_inplace_row_split"):
            x.add_(b.to("neuron"))
        torch.testing.assert_close(x.cpu(), a + b, rtol=0, atol=0)

    def test_add_inplace_partial_overlap_declines(self):
        """other in the same storage at another offset is a partial overlap with self."""
        m = self._rows(torch.float32)
        buf = torch.randn(m + 16, 1024).to("neuron")
        x, y = buf[:m], buf[16 : m + 16]
        assert x.is_contiguous() and y.is_contiguous()
        with _assert_dynamic_skipped("add_inplace_row_split"), contextlib.suppress(RuntimeError):
            x.add_(y)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("form", ["same", "rows", "alpha", "self"])
    def test_add_inplace(self, dtype, form):
        m = self._rows(dtype)
        a, b, s = (
            torch.randn(m, 1024).to(dtype),
            torch.randn(m, 1024).to(dtype),
            torch.rand(m, 1).to(dtype),
        )
        fns = {
            "same": lambda x, y, z: x.add_(y),
            "rows": lambda x, y, z: x.add_(z),
            "alpha": lambda x, y, z: x.add_(y, alpha=-2),
            "self": lambda x, y, z: x.add_(x),
        }
        fn = fns[form]
        with _static_lowering():
            ref = fn(a.to("neuron"), b.to("neuron"), s.to("neuron")).cpu()
        x = a.to("neuron")
        ptr = x.data_ptr()
        with _assert_dynamic_ran("add_inplace_row_split"):
            ret = fn(x, b.to("neuron"), s.to("neuron"))
        assert ret.data_ptr() == ptr and x.data_ptr() == ptr
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        assert torch.equal(x.cpu().view(bits), ref.view(bits))
        torch.testing.assert_close(x.cpu(), fn(a.clone(), b, s), rtol=0, atol=0)

    def test_add_inplace_declines(self):
        m = self._rows(torch.float32)
        a, b = torch.randn(m, 1024), torch.randn(m, 1024)
        cases = [
            (lambda: torch.randn(1024, m).to("neuron").t(), lambda: b.to("neuron")),  # strided self
            (
                lambda: torch.randn(160, 1024).to("neuron"),
                lambda: torch.randn(160, 1024).to("neuron"),
            ),  # off the cliff
            (lambda: a.to("neuron"), lambda: b.bfloat16().to("neuron")),  # mixed dtype
        ]
        for mk_x, mk_y in cases:
            x, y = mk_x(), mk_y()
            ref = x.cpu() + y.cpu()
            with _assert_dynamic_skipped("add_inplace_row_split"):
                x.add_(y)
            torch.testing.assert_close(x.cpu(), ref, rtol=1e-2, atol=1e-2)
        x = a.to("neuron")
        with _assert_dynamic_skipped("add_inplace_row_split"):
            x.add_(1.5)
        torch.testing.assert_close(x.cpu(), a + 1.5)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32], ids=["i64", "i32"])
    def test_index_select_route(self, dtype, idx_dtype):
        T, H = 64, 1024  # noqa: N806
        n = self._rows(dtype)
        x = torch.randn(T, H).to(dtype)
        x[3, :3] = torch.tensor([float("inf"), float("nan"), -0.0]).to(dtype)
        idx = torch.randint(0, T, (n,)).to(idx_dtype)
        with _assert_dynamic_ran("index_select_cliff"):
            got = x.to("neuron")[idx.to("neuron")].cpu()
        assert got.dtype == dtype and got.shape == (n, H)
        torch.testing.assert_close(got, x[idx], rtol=0, atol=0, equal_nan=True)

    def test_index_select_route_at_min(self):
        """128 rows of fp32 [*, 1024] = 2^19 bytes, the smallest aligned cliff size."""
        x, idx = torch.randn(64, 1024), torch.randint(0, 64, (128,))
        with _assert_dynamic_ran("index_select_cliff"):
            got = x.to("neuron")[idx.to("neuron")].cpu()
        torch.testing.assert_close(got, x[idx], rtol=0, atol=0)

    def test_index_select_route_negative_and_rank3(self):
        T = 64  # noqa: N806
        x = torch.randn(T, 4, 256)
        idx = torch.randint(-T, T, (192,))
        with _assert_dynamic_ran("index_select_cliff"):
            got = x.to("neuron")[idx.to("neuron")].cpu()
        torch.testing.assert_close(got, x[idx], rtol=0, atol=0)

    @pytest.mark.parametrize("bad", ["below_minus_rows", "at_rows"])
    def test_index_select_route_out_of_range_raises(self, bad):
        """An index outside [-T, T) raises IndexError, as on the default lowering."""
        T = 64  # noqa: N806
        x = torch.randn(T, 4, 256)
        idx = torch.randint(0, T, (192,))
        idx[7] = -T - 1 if bad == "below_minus_rows" else T
        assert _entry("index_select_cliff").can_handle(x.to("neuron"), [idx.to("neuron")])
        with pytest.raises(IndexError):
            x.to("neuron")[idx.to("neuron")].cpu()

    def test_binary_out_partial_overlap_declines(self):
        """An out= in the storage of an input at another offset declines; out=input still splits."""
        m = self._rows(torch.float32)
        a, b = torch.randn(m + 16, 1024), torch.randn(m, 1024)
        buf, bd = a.to("neuron"), b.to("neuron")
        with _assert_dynamic_skipped("mul_row_split"), contextlib.suppress(RuntimeError):
            torch.mul(buf[:m], bd, out=buf[16 : m + 16])
        x = a[:m].clone().to("neuron")
        with _assert_dynamic_ran("mul_row_split"):
            torch.mul(x, bd, out=x)
        torch.testing.assert_close(x.cpu(), a[:m] * b, rtol=0, atol=0)

    def test_index_select_route_autograd(self):
        x = torch.randn(64, 512)
        idx = torch.randint(0, 64, (384,))  # 3 * 2^18 bytes, a shape no other case traces
        go = torch.randn(384, 512)
        xd = x.to("neuron").requires_grad_(True)
        with _assert_dynamic_ran("index_select_cliff"):
            y = xd[idx.to("neuron")]
        y.backward(go.to("neuron"))
        xc = x.clone().requires_grad_(True)
        xc[idx].backward(go)
        torch.testing.assert_close(y.detach().cpu(), x[idx], rtol=0, atol=0)
        torch.testing.assert_close(xd.grad.cpu(), xc.grad, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "form",
        [
            "unaligned",
            "below_min",
            "dim1",
            "two_indices",
            "bool_mask",
            "rank1_self",
            "int_self",
            "empty_index",
            "empty_self",
        ],
    )
    def test_index_declines(self, form):
        x = torch.randn(64, 1024)
        i = torch.randint(0, 64, (192,))
        fns = {
            "unaligned": lambda t, j: t[j[:160]],
            "below_min": lambda t, j: t[j[:64]],  # 2^18 bytes: aligned, below CLIFF_MIN_BYTES
            "empty_index": lambda t, j: t[j[:0]],
            "empty_self": lambda t, j: t[:0][j[:0]],
            "dim1": lambda t, j: t[:, j % 1024],
            "two_indices": lambda t, j: t[j, j],
            "bool_mask": lambda t, j: t[t[:, 0] > 0],
            "rank1_self": lambda t, j: t.reshape(-1)[j],
            "int_self": lambda t, j: (t * 8).int()[j],
        }
        fn = fns[form]
        with _assert_dynamic_skipped("index_select_cliff"):
            got = fn(x.to("neuron"), i.to("neuron")).cpu()
        torch.testing.assert_close(got, fn(x, i), rtol=0, atol=0)

    def test_index_gate_declines_cpu_index(self):
        """aten.index moves a CPU index to the device before dispatch, so test the gate itself."""
        x = torch.empty(192, 1024, device="neuron")
        i = torch.randint(0, 192, (192,))
        can = _entry("index_select_cliff").can_handle
        assert can(x, [i.to("neuron")])
        assert not can(x, [i])

    def test_index_pow2_branch(self, shape_gate):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import row_split

        shape_gate(row_split, "POW2_SPLIT_MIN", 1 << 16)
        shape_gate(row_split, "CLIFF_MIN_BYTES", 1 << 40)
        x, idx = torch.randn(64, 256), torch.randint(0, 64, (256,))  # 2^16 elements
        with _assert_dynamic_ran("index_select_cliff"):
            got = x.to("neuron")[idx.to("neuron")].cpu()
        torch.testing.assert_close(got, x[idx], rtol=0, atol=0)
        with _assert_dynamic_skipped("index_select_cliff"):
            got = x.to("neuron")[idx[:255].to("neuron")].cpu()
        torch.testing.assert_close(got, x[idx[:255]], rtol=0, atol=0)


@pytest.mark.skipif(
    not _DYN_ON,
    reason="dynamic NKI is disabled. Export TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1 to run.",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestAlignedCliffReal:
    """The real thresholds: the gate on model shapes, and one model-size run per new branch."""

    @staticmethod
    def _empty(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="neuron")

    def test_is_cliff(self):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters.row_split import (
            CLIFF_ALIGN_BYTES,
            CLIFF_MIN_BYTES,
            is_cliff,
        )

        assert (CLIFF_MIN_BYTES, CLIFF_ALIGN_BYTES) == (1 << 29, 1 << 28)
        e = self._empty
        bf = torch.bfloat16
        assert is_cliff(e(98304, 2048))  # 3 * 2^28 B, DeepSeek-V3 combine
        assert is_cliff(e(163840, 2048))  # 5 * 2^28 B
        assert is_cliff(e(196608, 2048, dtype=bf))  # 3 * 2^28 B
        assert is_cliff(e(24576, 8192))
        assert is_cliff(e(131072, 2048, dtype=bf))  # power of two
        assert not is_cliff(e(98304, 2048, dtype=bf))  # 3 * 2^27 B
        assert not is_cliff(e(81920, 2048))  # 5 * 2^27 B
        assert not is_cliff(e(49152, 2048))  # 3 * 2^27 B
        assert not is_cliff(e(98303, 2048))
        assert not is_cliff(e(98304, 2048, dtype=torch.int32))
        assert not is_cliff(e(2048, 98304).t())
        assert not is_cliff(torch.empty(98304, 2048))

    def test_index_gate(self):
        form = _entry("index_select_cliff").can_handle
        e = self._empty
        x = e(16384, 2048, dtype=torch.bfloat16)
        assert form(x, [e(131072, dtype=torch.int64)])  # Qwen3 dispatch, 2^29 B
        assert form(e(16384, 2048), [e(98304, dtype=torch.int32)])  # fp32, 3 * 2^28 B
        assert form(e(16384, 1024), [e(131072, dtype=torch.int64)])  # 2^27 elements
        assert not form(x, [e(98304, dtype=torch.int64)])  # DeepSeek-V3 bf16, 3 * 2^27 B
        assert not form(e(16384, 2880, dtype=torch.bfloat16), [e(65536, dtype=torch.int64)])
        assert not form(x, [None, e(2048, dtype=torch.int64)])
        assert not form(x, [e(131072, 1, dtype=torch.int64)])
        assert not form(e(16384, 2048, dtype=torch.int32), [e(131072, dtype=torch.int64)])
        assert not form(
            x, [e(131072, dtype=torch.int64)], out=e(131072, 2048, dtype=torch.bfloat16)
        )

    def test_dsv3_combine_mul(self):
        x = torch.randn(98304, 2048)
        s = torch.rand(98304, 1)
        with _assert_dynamic_ran("mul_row_split"):
            got = (x.to("neuron") * s.to("neuron")).cpu()
        assert torch.equal(got, x * s)

    def test_qwen3_dispatch_index(self):
        x = torch.randn(16384, 2048).bfloat16()
        idx = torch.arange(16384).repeat_interleave(8)[torch.randperm(131072)]
        with _assert_dynamic_ran("index_select_cliff"):
            got = x.to("neuron")[idx.to("neuron")].cpu()
        assert torch.equal(got, x[idx])

    def test_aligned_add_inplace(self):
        a, b = torch.randn(98304, 2048), torch.randn(98304, 2048)
        x = a.to("neuron")
        with _assert_dynamic_ran("add_inplace_row_split"):
            x.add_(b.to("neuron"))
        assert torch.equal(x.cpu(), a + b)

    def test_pow2_add_inplace(self):
        a, b = torch.randn(131072, 2048).bfloat16(), torch.randn(131072, 2048).bfloat16()
        x = a.to("neuron")
        with _assert_dynamic_ran("add_inplace_row_split"):
            x.add_(b.to("neuron"))
        assert torch.equal(x.cpu(), a + b)


@pytest.mark.skipif(not _DYN_ON, reason="dynamic NKI kernels are off")
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestStridedLane:
    """clamp and lt / gt / le / ge with a scalar on x[..., ::2] run the lane kernel, bitwise
    equal to the default lowering and to CPU."""

    _OPS: ClassVar[dict] = {
        "clamp_max": (lambda v: v.clamp(min=None, max=7.0), "clamp"),
        "clamp_min": (lambda v: v.clamp(min=-7.0), "clamp"),
        "clamp_both": (lambda v: v.clamp(min=-7.0, max=7.0), "clamp"),
        "clamp_inverted": (lambda v: v.clamp(min=3.0, max=-2.0), "clamp"),
        "clamp_tensor_bounds": (lambda v: torch.clamp(v, max=torch.tensor(7.0)), "clamp"),
        "clamp_out": (lambda v: torch.clamp(v, max=7.0, out=torch.empty_like(v)), "clamp"),
        "lt": (lambda v: torch.lt(v, 7.0), "lt"),
        "gt": (lambda v: torch.gt(v, -7.0), "gt"),
        "le": (lambda v: torch.le(v, 7.0), "le"),
        "ge": (lambda v: torch.ge(v, -7.0), "ge"),
        "lt_out": (
            lambda v: torch.lt(v, 7.0, out=torch.empty(v.shape, dtype=torch.bool, device=v.device)),
            "lt",
        ),
    }

    @staticmethod
    def _src(shape, dtype):
        x = (torch.randn(shape) * 6).to(dtype)
        x.view(-1)[::97] = 7.0
        x.view(-1)[1::97] = -7.0
        x.view(-1)[2::97] = float("inf")
        x.view(-1)[3::97] = -float("inf")
        x.view(-1)[4::97] = -0.0
        return x

    def _check(self, x, view, fn, op):
        ref_cpu = fn(view(x))
        xd = x.to("neuron")
        with _static_lowering():
            ref_dev = fn(view(xd)).cpu()
        with _assert_dynamic_ran(f"{op}_lane"):
            got = fn(view(xd)).cpu()
        assert got.shape == ref_cpu.shape and got.dtype == ref_cpu.dtype
        as_int = {torch.bool: torch.uint8, torch.float32: torch.int32}.get(got.dtype, torch.int16)
        assert torch.equal(got.view(as_int), ref_dev.view(as_int))
        assert torch.equal(got.view(as_int), ref_cpu.view(as_int))

    @pytest.fixture(autouse=True)
    def _seed(self, shape_gate, request):
        torch.manual_seed(0)
        if not request.node.name.startswith("test_clamp_min_numel"):
            from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import (
                strided_lane,
            )

            shape_gate(strided_lane, "LANE_CLAMP_MIN_NUMEL", strided_lane.LANE_MIN_NUMEL)

    @pytest.mark.parametrize("rows,runs", [(16383, False), (16384, True), (16385, True)])
    def test_clamp_min_numel(self, rows, runs):
        """clamp takes the lane kernel only from 2**24 view elements; lt keeps the lower limit."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import strided_lane

        assert strided_lane.LANE_CLAMP_MIN_NUMEL == 1 << 24
        x = self._src((rows, 2048), torch.bfloat16)  # H = 1024, so numel = 1024 * rows
        self._run_or_decline(x, lambda t: t[..., ::2], "clamp_both", runs)
        self._run_or_decline(x, lambda t: t[..., ::2], "lt", True)

    @pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("name", list(_OPS))
    @pytest.mark.parametrize("lane", [0, 1])
    def test_ops(self, dtype, name, lane):
        fn, op = self._OPS[name]
        self._check(self._src((256, 192), dtype), lambda t: t[..., lane::2], fn, op)

    @pytest.mark.parametrize(
        "layout",
        ["rank1", "rank3", "size1_dim", "row_offset", "row_offset_odd", "tail", "multi_tile"],
    )
    def test_layouts(self, layout):
        views = {
            "rank1": ((65536,), lambda t: t[1::2]),
            "rank3": ((4, 64, 192), lambda t: t[..., ::2]),
            "size1_dim": ((1, 256, 192), lambda t: t[:, :, 1::2]),
            "row_offset": ((300, 192), lambda t: t[44:, ::2]),
            "row_offset_odd": ((300, 192), lambda t: t[44:, 1::2]),
            # 24605 elements: the last tile overlaps the full tiles.
            "tail": ((259, 190), lambda t: t[..., 1::2]),
            # Many trips of the widest tile.
            "multi_tile": ((2048, 8640), lambda t: t[..., ::2]),
        }
        shape, view = views[layout]
        for name in ("clamp_both", "lt"):
            fn, op = self._OPS[name]
            self._check(self._src(shape, torch.bfloat16), view, fn, op)

    def _run_or_decline(self, x, view, name, runs):
        fn, op = self._OPS[name]
        if runs:
            self._check(x, view, fn, op)
            return
        with _assert_dynamic_skipped(f"{op}_lane"):
            got = fn(view(x.to("neuron"))).cpu()
        as_int = torch.uint8 if got.dtype == torch.bool else torch.int16
        assert torch.equal(got.view(as_int), fn(view(x)).view(as_int))

    @pytest.mark.parametrize("rows,runs", [(255, False), (256, True), (257, True)])
    def test_numel_threshold(self, rows, runs):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import strided_lane

        assert strided_lane.LANE_MIN_NUMEL == 128 * 128
        x = self._src((rows, 128), torch.bfloat16)  # H = 64, so numel = 64 * rows
        self._run_or_decline(x, lambda t: t[..., ::2], "clamp_both", runs)
        self._run_or_decline(x, lambda t: t[..., ::2], "lt", runs)

    @pytest.mark.parametrize("delta,runs", [(1, True), (0, True), (-1, False)])
    def test_max_numel(self, shape_gate, delta, runs):
        """The int32 offset limit, moved down to this size: below, at and above it."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import strided_lane

        assert strided_lane.LANE_MAX_NUMEL == (2**31 - 1) // 2
        shape_gate(strided_lane, "LANE_MAX_NUMEL", 300 * 64 + delta)
        x = self._src((300, 128), torch.bfloat16)  # H = 64, so numel = 64 * 300
        self._run_or_decline(x, lambda t: t[..., ::2], "lt", runs)

    @pytest.mark.parametrize(
        "rows,width", [(511, 32), (512, 256), (513, 256), (4095, 256), (4096, 2048), (4097, 2048)]
    )
    def test_width_tiers(self, monkeypatch, rows, width):
        """The tile width is the widest tier with n >= 128 * width. Check each side of each tier."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import strided_lane

        entry = _entry("lt_lane")
        keys = []
        key_fn = entry.compile_key_fn

        def spy(*args, **kwargs):
            keys.append(key_fn(*args, **kwargs))
            return keys[-1]

        monkeypatch.setattr(entry, "compile_key_fn", spy)
        x = self._src((rows, 128), torch.bfloat16)  # H = 64, so numel = 64 * rows
        self._check(x, lambda t: t[..., ::2], self._OPS["lt"][0], "lt")
        assert strided_lane.lane_width(64 * rows) == width
        assert keys and all(k[3] == width for k in keys), keys

    @pytest.mark.parametrize("rows", [32767, 32768, 32769, 36864])
    def test_unroll_boundaries(self, rows):
        """7, 8, 8 plus a tail, and 9 tiles of the widest tier: the unrolled loop, the single-tile
        loop and the last tile each run alone and together."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels import strided_lane_kernel

        assert strided_lane_kernel.UNROLL == 8
        x = self._src((rows, 128), torch.bfloat16)  # numel = 64 * rows; one tile = 128 * 2048
        self._check(x, lambda t: t[..., 1::2], self._OPS["clamp_both"][0], "clamp")

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=lambda d: _DTYPE_ID[d])
    @pytest.mark.parametrize("rows", [4096, 4097])
    def test_widest_tier_four_byte_and_half(self, dtype, rows):
        """The widest tier in fp32 splits each tile row into segments; fp16 keeps one."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import strided_lane

        assert strided_lane.lane_width(64 * rows) == 2048
        x = self._src((rows, 128), dtype)  # H = 64, so numel = 64 * rows
        for name in ("clamp_both", "lt"):
            fn, op = self._OPS[name]
            self._check(x, lambda t: t[..., 1::2], fn, op)

    def test_signed_zero_scalars(self):
        """clamp(min=0.0) and clamp(min=-0.0) keep their own scalars: the sign of zero survives."""
        x = (torch.randn(256, 192) * 6).to(torch.bfloat16)  # no exact zeros, so no ties at 0
        for lo in (0.0, -0.0, 0.0):
            self._check(x, lambda t: t[..., ::2], lambda v, lo=lo: v.clamp(min=lo), "clamp")

    def test_one_neff_for_every_scalar_and_row_count(self):
        """Scalars and the length are runtime values: one NEFF per (ops, lane, width, dtype)."""
        entry = _entry("clamp_lane")
        before = len(entry._compiled)
        for rows, hi in ((400, 7.0), (1000, 3.0), (2000, -2.0), (2700, 0.5)):
            x = self._src((rows, 192), torch.bfloat16)
            self._check(x, lambda t: t[..., ::2], lambda v, hi=hi: v.clamp(max=hi), "clamp")
        assert len(entry._compiled) - before <= 1, entry._compiled.keys()

    def test_out_sharing_input_storage_declines(self):
        """The kernel reads x while it writes out, so an out in the storage of x declines."""
        xd = self._src((256, 192), torch.bfloat16).to("neuron")
        out = xd.view(-1)[: 256 * 96].view(256, 96)
        with _assert_dynamic_skipped("clamp_lane"), contextlib.suppress(RuntimeError):
            torch.clamp(xd[..., ::2], max=7.0, out=out)

    def test_lane_choice(self):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters.strided_lane import (
            lane_view,
        )

        x = torch.empty(256, 192, dtype=torch.bfloat16, device="neuron")
        base, lane = lane_view(x[..., ::2])
        assert lane == 0 and base.numel() == x.numel() and base.storage_offset() == 0
        base, lane = lane_view(x[..., 1::2])
        assert lane == 1 and base.storage_offset() == 0
        base, lane = lane_view(x[10:, 1::2])
        assert lane == 1 and base.storage_offset() == 10 * 192
        # One element of storage past the view: lane 0 at offset 1 fits.
        y = torch.empty(256 * 192 + 1, dtype=torch.bfloat16, device="neuron")
        base, lane = lane_view(y[1:].view(256, 192)[..., ::2])
        assert lane == 0 and base.storage_offset() == 1

    def test_declines(self):
        x = self._src((256, 194), torch.bfloat16)
        xd = x.to("neuron")
        cases = [
            ("clamp", lambda t: t[..., ::2].clamp(max=7.01)),  # not exact in bf16
            ("clamp", lambda t: t[..., ::2].clamp(max=float("inf"))),
            ("lt", lambda t: torch.lt(t[..., ::2], 7.01)),
            ("lt", lambda t: torch.lt(t[..., ::2], t[..., 1::2])),  # tensor operand
            ("lt", lambda t: torch.lt(t[..., ::4], 7.0)),  # stride 4
            ("clamp", lambda t: t[:, :192:2].clamp(max=7.0)),  # rows wider than the view
            ("clamp", lambda t: t.t()[::2].clamp(max=7.0)),  # inner stride is not 2
            (
                "clamp",
                lambda t: torch.clamp(
                    t[..., ::2],
                    max=7.0,
                    out=torch.empty(97, 256, dtype=t.dtype, device=t.device).t(),
                ),
            ),
        ]
        for op, fn in cases:
            with _static_lowering():
                ref = fn(xd).cpu()
            with _assert_dynamic_skipped(f"{op}_lane"):
                got = fn(xd).cpu()
            assert torch.equal(got, ref), op
        xi = torch.arange(256 * 194, dtype=torch.int32).view(256, 194)
        with _assert_dynamic_skipped("clamp_lane"):
            got = xi.to("neuron")[..., ::2].clamp(max=7).cpu()
        assert torch.equal(got, xi[..., ::2].clamp(max=7))

    def test_nan_matches_default_lowering(self):
        """The default lowering of clamp returns a bound for NaN; the lane kernel matches it."""
        x = self._src((256, 192), torch.bfloat16)
        x.view(-1)[5::97] = float("nan")
        xd = x.to("neuron")
        for name in ("clamp_max", "clamp_both", "lt", "gt"):
            fn, op = self._OPS[name]
            with _static_lowering():
                ref = fn(xd[..., ::2]).cpu()
            with _assert_dynamic_ran(f"{op}_lane"):
                got = fn(xd[..., ::2]).cpu()
            as_int = torch.uint8 if got.dtype == torch.bool else torch.int16
            assert torch.equal(got.view(as_int), ref.view(as_int)), name

    def test_gptoss_swiglu_grads(self):
        """GPT-OSS swiglu forward and backward: the clamps and the clamp-backward masks run the
        lane kernel; output and input grad are bitwise equal to the default lowering."""

        def swiglu(h):
            g, lin = h[..., ::2].clamp(max=7.0), h[..., 1::2].clamp(min=-7.0, max=7.0)
            out = g * torch.sigmoid(1.702 * g)
            return torch.addcmul(out, out, lin)

        h = (torch.randn(512, 192) * 6).bfloat16()
        go = torch.randn(512, 96).bfloat16()

        def run():
            hd = h.to("neuron").requires_grad_(True)
            y = swiglu(hd)
            y.backward(go.to("neuron"))
            return y.detach().cpu(), hd.grad.cpu()

        with _static_lowering():
            ref = run()
        with (
            _assert_dynamic_ran("clamp_lane", 2),
            _assert_dynamic_ran("lt_lane", 2),
            _assert_dynamic_ran("gt_lane", 1),
        ):
            got = run()
        for a, b in zip(got, ref, strict=True):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))

    @pytest.mark.parametrize("name", ["clamp_max", "clamp_both", "lt", "gt"])
    def test_gptoss_shape(self, name):
        """The per-rank GPT-OSS-20B gate/up output: [65536, 1440] bf16."""
        fn, op = self._OPS[name]
        lane = 0 if name in ("clamp_max", "lt") else 1
        self._check(self._src((65536, 1440), torch.bfloat16), lambda t: t[..., lane::2], fn, op)


@pytest.mark.skipif(
    not _FLAG_ON,
    reason="dynamic NKI is disabled. Export TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1 to run.",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestGatherReducePlanReuse:
    """The n > T index_put plan is built once per (index storage, version) and reused after."""

    T, K, H = 512, 4, 1024

    @pytest.fixture
    def builds(self, monkeypatch):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import scatter

        calls = []
        real = scatter._build_plan

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(scatter, "_build_plan", spy)
        monkeypatch.setattr(scatter._plan_cache, "entry", None, raising=False)
        return calls

    def _route(self, seed):
        g = torch.Generator().manual_seed(seed)
        n = self.T * self.K
        idx = torch.arange(self.T).repeat_interleave(self.K)[torch.randperm(n, generator=g)]
        src = torch.randn(n, self.H, generator=g)
        return idx, src

    def _put(self, idx_dev, src_dev):
        z = torch.zeros(self.T, self.H, device="neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            return z.index_put_((idx_dev,), src_dev, accumulate=True).cpu()

    def _ref(self, idx, src):
        return torch.zeros(self.T, self.H).index_put_((idx,), src, accumulate=True)

    def test_same_index_builds_once(self, builds):
        idx, src = self._route(0)
        i, s = idx.to("neuron"), src.to("neuron")
        for _ in range(3):
            torch.testing.assert_close(self._put(i, s), self._ref(idx, src), rtol=1e-5, atol=1e-5)
        assert len(builds) == 1

    def test_view_of_same_index_reuses(self, builds):
        """The model's combine indexes with idx.reshape(-1, 1).expand(-1, H)[:, 0]; x[idx]'s
        backward indexes with idx itself."""
        idx, src = self._route(1)
        i, s = idx.to("neuron"), src.to("neuron")
        view = i.reshape(-1, 1).expand(-1, self.H)[:, 0]
        torch.testing.assert_close(self._put(view, s), self._ref(idx, src), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(self._put(i, s), self._ref(idx, src), rtol=1e-5, atol=1e-5)
        assert len(builds) == 1

    def test_in_place_change_rebuilds(self, builds):
        idx, src = self._route(2)
        idx2, _ = self._route(3)
        i, s = idx.to("neuron"), src.to("neuron")
        torch.testing.assert_close(self._put(i, s), self._ref(idx, src), rtol=1e-5, atol=1e-5)
        i.copy_(idx2.to("neuron"))
        torch.testing.assert_close(self._put(i, s), self._ref(idx2, src), rtol=1e-5, atol=1e-5)
        view = i.view(-1)
        view[:2] = view[:2].flip(0)  # a write through a view also bumps the version
        idx3 = idx2.clone()
        idx3[:2] = idx3[:2].flip(0)
        torch.testing.assert_close(self._put(i, s), self._ref(idx3, src), rtol=1e-5, atol=1e-5)
        assert len(builds) == 3

    def test_new_index_rebuilds(self, builds):
        idx, src = self._route(4)
        idx2, _ = self._route(5)
        s = src.to("neuron")
        torch.testing.assert_close(
            self._put(idx.to("neuron"), s), self._ref(idx, src), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            self._put(idx2.to("neuron"), s), self._ref(idx2, src), rtol=1e-5, atol=1e-5
        )
        assert len(builds) == 2

    def test_changed_rows_or_wrap_rebuilds(self, builds):
        """The same index with another row count T, or as index_add (no negative wrap), builds
        a new plan."""
        idx, src = self._route(7)
        i, s = idx.to("neuron"), src.to("neuron")
        torch.testing.assert_close(self._put(i, s), self._ref(idx, src), rtol=1e-5, atol=1e-5)
        z = torch.zeros(2 * self.T, self.H, device="neuron")
        with _assert_dynamic_ran("_index_put_impl_"):
            got = z.index_put_((i,), s, accumulate=True).cpu()
        ref = torch.zeros(2 * self.T, self.H).index_put_((idx,), src, accumulate=True)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
        z = torch.zeros(self.T, self.H, device="neuron")
        with _assert_dynamic_ran("index_add_"):
            got = z.index_add_(0, i, s).cpu()
        torch.testing.assert_close(got, self._ref(idx, src), rtol=1e-5, atol=1e-5)
        assert len(builds) == 3

    def test_device_table_uploads_once(self, builds):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import scatter

        idx, src = self._route(8)
        i, s = idx.to("neuron"), src.to("neuron")
        self._put(i, s)
        uploaded = scatter._plan_cache.entry[3]
        assert len(uploaded) == 1
        table = next(iter(uploaded.values()))
        for _ in range(2):
            self._put(i, s)
        assert scatter._plan_cache.entry[3] is uploaded
        assert len(uploaded) == 1 and next(iter(uploaded.values())) is table
        assert len(builds) == 1

    def test_data_write_keeps_the_plan(self, builds):
        """A write through ``.data`` does not bump the version counter, so the plan is reused.
        This pins the documented contract: the cache does not see such a write."""
        idx, src = self._route(9)
        i, s = idx.to("neuron"), src.to("neuron")
        self._put(i, s)
        version = i._version
        i.data.copy_(i.data.flip(0))
        assert i._version == version
        self._put(i, s)
        assert len(builds) == 1

    def test_dispatch_combine_autograd(self, builds):
        """x[idx] -> combine by index_put on a view of idx, under activation checkpointing as in
        the model: the recompute builds a plan in the backward thread, and the backward of x[idx]
        there reuses it. 2 builds (forward, recompute) instead of 3; grads match CPU."""
        from torch.utils.checkpoint import checkpoint

        idx, _ = self._route(6)
        x = torch.randn(self.T, self.H)
        go = torch.randn(self.T, self.H)

        def block(xr, i):
            routed = xr[i] * 2
            return torch.zeros(self.T, self.H, device=xr.device).index_put(
                (i.reshape(-1, 1).expand(-1, self.H)[:, 0],), routed, accumulate=True
            )

        res = {}
        for dev in ("cpu", "neuron"):
            xr = x.clone().to(dev).requires_grad_(True)
            out = checkpoint(block, xr, idx.to(dev), use_reentrant=False)
            out.backward(go.to(dev))
            res[dev] = (out.detach().cpu(), xr.grad.cpu())
        torch.testing.assert_close(res["neuron"][0], res["cpu"][0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(res["neuron"][1], res["cpu"][1], rtol=1e-5, atol=1e-5)
        assert len(builds) == 2


# ===============================================================================
# Dynamic strided copy: element cursor past 2^24
# ===============================================================================


@pytest.mark.skipif(not _FLAG_ON, reason="TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS != 1")
@pytest.mark.skipif(
    os.environ.get("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST") == "1",
    reason="the allow list sends contiguous and copy_ to the default lowering",
)
class TestDynamicStridedCopyCursor:
    """The strided-copy kernel stays byte-exact when its element cursor passes 2^24."""

    @pytest.mark.parametrize(
        "rows, width, op",
        [
            # Every element offset of x[:, 1:] stays below 2^24.
            (4095, 4096, "contiguous"),
            # The loop's cursor passes 2^24 at row 4096.
            (4352, 4096, "contiguous"),
            (8200, 4096, "copy_"),
            # ... and at row 32768 of a 513-wide source.
            (40000, 513, "contiguous"),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=_DTYPE_ID.get)
    def test_cursor_past_2_24(self, rows, width, op, dtype):
        src = _exact_src(rows, width, dtype)
        view = src.to("neuron")[:, 1:]
        with _assert_dynamic_ran(op):
            if op == "contiguous":
                out = view.contiguous()
            else:
                out = torch.zeros(rows, width - 1, dtype=dtype).to("neuron")
                out.copy_(view)
        torch.testing.assert_close(out.cpu(), src[:, 1:].contiguous(), rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") == "0",
    reason="Needs the dynamic NKI kernels on",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestDynamicNkiPreFilter:
    """With the allow list on, the C++ pre-check calls Python only for allow-listed ops."""

    @pytest.fixture
    def python_calls(self, monkeypatch):
        import torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.dispatch_entry as de

        calls = []
        real = de._resolve_entry

        def spy(short_name, args):
            calls.append(short_name)
            return real(short_name, args)

        monkeypatch.setattr(de, "_resolve_entry", spy)
        return calls

    def _ops(self):
        x = torch.randn(128, 128, dtype=torch.bfloat16).to("neuron")
        x + x
        x * x
        x.t().to(torch.float32)
        x.t().contiguous()
        torch.empty_like(x).copy_(x.t())
        torch_neuronx.synchronize()
        return x

    def test_unlisted_ops_skip_python(self, monkeypatch, python_calls):
        monkeypatch.delenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", raising=False)
        x = self._ops()
        assert python_calls == []
        x[torch.tensor([0, 3, 5], device="neuron")]
        assert "index" in python_calls

    def test_shape_gated_ops_call_python_only_at_their_shapes(
        self, monkeypatch, python_calls, shape_gate
    ):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import row_split

        monkeypatch.delenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", raising=False)
        shape_gate(row_split, "POW2_SPLIT_MIN", 1 << 16)
        below = torch.randn(128, 256).to("neuron")  # 2^15 elements
        odd = torch.randn(255, 256).to("neuron")
        lane_below = torch.randn(255, 128).bfloat16().to("neuron")[..., ::2]  # 16320 elements
        dense = torch.randn(256, 128).bfloat16().to("neuron")
        below * below
        odd + odd
        torch.lt(lane_below, 0)
        torch.lt(dense, 0)
        dense.clamp(min=0)
        torch_neuronx.synchronize()
        assert python_calls == []

        at_min = torch.randn(256, 256).to("neuron")  # 2^16 elements
        with _assert_dynamic_ran("mul_row_split"):
            got = at_min * at_min
        assert "mul" in python_calls
        torch.testing.assert_close(got.cpu(), at_min.cpu() * at_min.cpu(), rtol=0, atol=0)
        python_calls.clear()
        lane = torch.randn(256, 128).bfloat16().to("neuron")[..., ::2]  # 16384 elements
        with _assert_dynamic_ran("lt_lane"):
            got = lane < 0
        assert "lt" in python_calls
        assert torch.equal(got.cpu(), lane.cpu() < 0)

    def test_unrestricted_calls_python(self, monkeypatch, python_calls):
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
            unrestricted_dynamic_kernels,
        )

        monkeypatch.delenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", raising=False)
        x = torch.randn(128, 128, dtype=torch.bfloat16).to("neuron")
        with unrestricted_dynamic_kernels():
            x.t().contiguous()
        torch_neuronx.synchronize()
        assert "contiguous" in python_calls
        python_calls.clear()
        x.t().contiguous()
        torch_neuronx.synchronize()
        assert python_calls == []

    def test_allow_list_off_calls_python(self, monkeypatch, python_calls):
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "0")
        self._ops()
        assert {"add", "mul", "_to_copy", "contiguous", "copy_"} <= set(python_calls)

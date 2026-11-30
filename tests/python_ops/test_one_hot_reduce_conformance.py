"""Conformance suite for the scatter-reduce planner (torch_neuronx/python_ops/one_hot_reduce.py).

Every planner form runs the same checks against CPU eager, in eager and in compile
(``fullgraph=True``): duplicate, negative and out-of-range indices, NaN and Inf, -0.0, a nonzero
``self``, and the bf16 error vs fp64 compared to CPU bf16. Small integer values keep every sum
exact, so those comparisons are bitwise.

To add a form, add a ``Case`` to ``CASES``. Set ``paths`` to the paths that route the op through
``plan`` for the case shape.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from torch._dynamo.utils import counters

import torch_neuronx
from torch_neuronx.python_ops import one_hot_reduce
from torch_neuronx.python_ops.one_hot_reduce import Form

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


@dataclass(frozen=True)
class Case:
    """One op whose case shape ``plan`` routes to ``form``.

    ``fn(x, index, src)`` runs the op. ``wrap`` is True when PyTorch accepts a negative index.
    ``reduces`` is True when duplicate indices add up. A cell that gets no value keeps its bits.
    A select also keeps the bits of the value. A sum that is zero may be +0.0 where IEEE gives -0.0.
    """

    name: str
    form: Form
    op: str
    fn: Callable
    x_shape: tuple
    index_shape: tuple
    src_shape: tuple | None
    dim: int
    wrap: bool
    paths: tuple
    reduces: bool = True
    # "perm": unique 1-D targets, unless a test asks for repeats.
    index_kind: str = "random"


def _row_scatter_add(x, i, s):
    return x.scatter_add(0, i.view(-1, 1).expand(-1, s.shape[1]), s)


CASES = [
    Case(
        "scatter_add_last_dim", Form.LAST_DIM, "sum", lambda x, i, s: x.scatter_add(-1, i, s),
        (16, 64), (16, 32), (16, 32), -1, wrap=False, paths=("eager", "compile"),
    ),
    Case(
        "scatter_add_dim0", Form.DIM0, "sum", lambda x, i, s: x.scatter_add(0, i, s),
        (33, 16), (256, 16), (256, 16), 0, wrap=False, paths=("eager", "compile"),
    ),
    Case(
        "row_kernel_scatter_add", Form.ROW_KERNEL, "sum", _row_scatter_add,
        (2048, 64), (4096,), (4096, 64), 0, wrap=False, paths=("eager", "compile"),
    ),
    Case(
        "vector_index_put", Form.VECTOR, "sum",
        lambda x, i, s: x.index_put((i,), s, accumulate=True),
        (1 << 18,), (1 << 17,), (1 << 17,), 0, wrap=True, paths=("eager",), index_kind="perm",
    ),
    Case(
        "gather_last_dim", Form.LAST_DIM, "gather", lambda x, i, s: x.gather(-1, i),
        (16, 64), (16, 8), None, -1, wrap=False, paths=("compile",), reduces=False,
    ),
    Case(
        "scatter_value_last_dim", Form.LAST_DIM, "assign",
        lambda x, i, s: x.scatter(-1, i, s.item()),
        (16, 64), (16, 8), (), -1, wrap=False, paths=("eager",), reduces=False,
    ),
    Case(
        "index_put_rows", Form.ROWS, "sum",
        lambda x, i, s: x.index_put((i,), s, accumulate=True),
        (33, 16), (256,), (256, 16), 0, wrap=True, paths=("compile",),
    ),
    Case(
        "row_scatter_add_rows", Form.ROWS, "sum", _row_scatter_add,
        (33, 16), (256,), (256, 16), 0, wrap=False, paths=("compile",),
    ),
]  # fmt: skip
# This compiler flag removes the device check that makes an index outside the range fault.
NO_DEVICE_CHECK = "--disable-internal-gather-scatter-bound-check" in os.environ.get(
    "NEURON_CC_FLAGS", ""
)
needs_device_check = pytest.mark.skipif(
    NO_DEVICE_CHECK, reason="NEURON_CC_FLAGS removes the device bound check"
)
PATH_CASES = [pytest.param(c, p, id=f"{c.name}-{p}") for c in CASES for p in ("eager", "compile")]


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _size(case):
    return case.x_shape[case.dim]


def _inputs(case, dtype=torch.float32, seed=0, lo=0, hi=None):
    """Values in [-2, 2], so that every sum is exact in bf16."""
    x = torch.randint(-2, 3, case.x_shape, generator=_gen(seed)).to(dtype)
    hi = _size(case) if hi is None else hi
    if case.index_kind == "perm" and hi - lo >= case.index_shape[0]:
        index = torch.randperm(hi - lo, generator=_gen(seed + 1))[: case.index_shape[0]] + lo
    else:
        index = torch.randint(lo, hi, case.index_shape, generator=_gen(seed + 1))
    src = None
    if case.src_shape is not None:
        src = torch.randint(-2, 3, case.src_shape, generator=_gen(seed + 2)).to(dtype)
    return x, index, src


def _run(case, path, x, index, src):
    args = [t.to("neuron") if isinstance(t, torch.Tensor) else t for t in (x, index, src)]
    counters["neuron"].clear()
    fn = case.fn
    if path == "compile":
        torch._dynamo.reset()
        fn = torch.compile(case.fn, backend="neuron", fullgraph=True)
    out = fn(*args).cpu()
    if path == "compile" and case.form in one_hot_reduce.IMPLEMENTED:
        hits = counters["neuron"].get(f"one_hot_{case.form.value}_{case.op}", 0)
        assert hits >= 1, f"{case.name}: the compiled graph did not take {case.form}"
    return out


def _skip_unwired(case, path):
    if path not in case.paths:
        pytest.skip(f"{case.name}: the {path} path does not route this op through plan()")


def _known_gap(request, case, reason):
    """Mark a check that a TODO form fails on its current path."""
    request.applymarker(pytest.mark.xfail(strict=False, reason=f"{case.form.value}: {reason}"))


DYNAMIC = os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") != "0"


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _same(got, ref):
    torch.testing.assert_close(got, ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_plan_picks_form(case):
    x, index, src = _inputs(case)
    assert one_hot_reduce.plan(x, case.dim, index, src, op=case.op) is case.form


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case,path", PATH_CASES)
def test_duplicate_indices(case, path, dtype):
    """Few distinct targets, so most targets get several values. Each sum stays exact in bf16."""
    _skip_unwired(case, path)
    hi = min(_size(case), max(4, math.prod(case.index_shape) // 8))
    x, index, src = _inputs(case, dtype, seed=3, hi=hi)
    _same(_run(case, path, x, index, src), case.fn(x, index, src))


@pytest.mark.parametrize("case,path", PATH_CASES)
def test_negative_indices(case, path, request):
    _skip_unwired(case, path)
    if case.form is Form.ROW_KERNEL and path == "compile":
        _known_gap(request, case, "the compiled row index_put wraps a negative index")
    if not case.wrap and NO_DEVICE_CHECK:
        pytest.skip("NEURON_CC_FLAGS removes the device bound check")
    x, index, src = _inputs(case, seed=4, lo=-_size(case))
    if case.wrap:
        _same(_run(case, path, x, index, src), case.fn(x, index, src))
        return
    with pytest.raises((IndexError, RuntimeError)):
        case.fn(x, index, src)
    with pytest.raises(RuntimeError):
        _run(case, path, x, index, src)


@needs_device_check
@pytest.mark.parametrize("case,path", PATH_CASES)
def test_out_of_range_indices_fault(case, path, request):
    """The in-graph bound check faults, as PyTorch raises."""
    _skip_unwired(case, path)
    if case.form is Form.VECTOR and not DYNAMIC:
        _known_gap(request, case, "without dynamic NKI kernels the default index_put runs")
    x, index, src = _inputs(case, seed=5)
    index.view(-1)[3] = _size(case)
    with pytest.raises((IndexError, RuntimeError)):
        case.fn(x, index, src)
    with pytest.raises(RuntimeError):
        _run(case, path, x, index, src)


@pytest.mark.parametrize("case,path", PATH_CASES)
def test_out_of_range_unchecked_adds_nothing(case, path, monkeypatch):
    """With the bound check disabled, an index outside the range adds nothing."""
    _skip_unwired(case, path)
    if path == "eager" or not case.reduces or case.form not in one_hot_reduce.IMPLEMENTED:
        pytest.skip("the unchecked form is defined for the compiled planner sums")
    monkeypatch.setenv("TORCH_NEURONX_SKIP_OP_PRECONDITIONS", "1")
    x, index, src = _inputs(case, seed=6)
    index.view(-1)[:2] = torch.tensor([_size(case), -_size(case) - 1])
    keep = (index >= 0) & (index < _size(case))
    if case.form is Form.ROWS:
        ref = case.fn(x, index[keep], src[keep])
    else:
        ref = case.fn(x, torch.where(keep, index, 0), torch.where(keep, src, 0))
    _same(_run(case, path, x, index, src), ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case,path", PATH_CASES)
def test_non_finite_values(case, path, dtype):
    """A NaN or an Inf changes only the cells that it goes to."""
    _skip_unwired(case, path)
    x, index, src = _inputs(case, dtype, seed=7)
    if case.op == "gather":
        x.view(-1)[:4] = torch.tensor([math.inf, -math.inf, math.nan, math.inf])
    elif case.op == "assign":
        src = torch.tensor(math.nan, dtype=dtype)
        x.view(-1)[:2] = torch.tensor([math.inf, -math.inf])
    else:
        flat = src.view(-1)
        flat[:5] = torch.tensor([math.inf, -math.inf, math.nan, math.inf, -math.inf])
        x.view(-1)[7] = -math.inf
    _same(_run(case, path, x, index, src), case.fn(x, index, src))


@pytest.mark.parametrize("case,path", PATH_CASES)
def test_negative_zero(case, path, request):
    """A cell that gets no value keeps -0.0. A select keeps a picked -0.0."""
    _skip_unwired(case, path)
    if case.form is Form.ROW_KERNEL:
        _known_gap(request, case, "the current row scatter writes +0.0 to rows that get no value")
    hi = None if case.index_kind == "perm" else min(4, _size(case))
    x, index, src = _inputs(case, seed=8, hi=hi)
    x = torch.full_like(x, -0.0)
    if src is not None:
        src = torch.full_like(src, -0.0)
    got, ref = _run(case, path, x, index, src), case.fn(x, index, src)
    assert torch.equal(got, ref)
    if not case.reduces:
        assert torch.equal(_bits(got), _bits(ref))
        return
    if case.form is Form.ROWS:
        untouched = ~torch.isin(torch.arange(_size(case)), index)
    else:
        untouched = ~torch.zeros_like(x, dtype=torch.bool).scatter(case.dim, index, True)
    assert torch.equal(_bits(got)[untouched], _bits(ref)[untouched])


@pytest.mark.parametrize("case,path", PATH_CASES)
def test_nonzero_self(case, path):
    _skip_unwired(case, path)
    x, index, src = _inputs(case, seed=9)
    x = x + 0.5
    _same(_run(case, path, x, index, src), case.fn(x, index, src))


@pytest.mark.parametrize("case,path", PATH_CASES)
def test_bf16_error_vs_fp64(case, path, request):
    """Random bf16 values and a nonzero self: no larger error vs fp64 than CPU bf16."""
    _skip_unwired(case, path)
    if case.form is Form.ROW_KERNEL:
        _known_gap(request, case, "the current row scatter adds in bf16")
    if not case.reduces:
        pytest.skip("a select has no rounding")
    g = _gen(10)
    x = torch.randn(case.x_shape, generator=g).bfloat16()
    if case.index_kind == "perm":
        index = torch.randperm(_size(case), generator=g)[: case.index_shape[0]]
    else:
        index = torch.randint(0, min(4, _size(case)), case.index_shape, generator=g)
    src = torch.randn(case.src_shape, generator=g).bfloat16()
    ref = case.fn(x.double(), index, src.double())
    err = (_run(case, path, x, index, src).double() - ref).abs().max()
    cpu_err = (case.fn(x, index, src).double() - ref).abs().max()
    assert err <= cpu_err, (err, cpu_err)

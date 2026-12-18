"""Unit tests for the correctness check: budget rule, ULP floor, skip states, and input safety."""

from __future__ import annotations

import math

import pytest
import torch

from . import correctness
from .correctness import (
    BASE_ULP,
    CPU_ERROR_FACTOR,
    SKIP_CPU_INVALID_SAMPLE,
    SKIP_FLOAT64_OUTPUT,
    SKIP_LARGE_REFERENCE,
    SKIP_NAN,
    SKIP_NO_CPU,
    SKIP_NONDETERMINISTIC,
    SKIP_RNG,
    ULP,
    allowed_error,
    check,
    compare,
    expected_dtypes,
    nondeterministic_reason,
    ulp_error,
)

aten = torch.ops.aten
EPS = torch.finfo(torch.float32).eps


def _no_device():
    raise AssertionError("a skipped sample must not run on the device")


def _ulps_above(r: torch.Tensor, n: int) -> torch.Tensor:
    """r (float32) moved up by n ULP."""
    out = r.clone()
    for _ in range(n):
        out = torch.nextafter(out, torch.full_like(out, math.inf))
    return out


class TestBudget:
    def test_base_applies_without_a_cpu_error(self):
        assert allowed_error(BASE_ULP, None) == BASE_ULP
        assert allowed_error(BASE_ULP, math.inf) == BASE_ULP
        assert allowed_error(BASE_ULP, math.nan) == BASE_ULP

    def test_cpu_error_scales_the_budget(self):
        assert allowed_error(BASE_ULP, 1.0) == BASE_ULP
        assert allowed_error(BASE_ULP, 10.0) == CPU_ERROR_FACTOR * 10.0

    def test_device_error_is_judged_against_the_cpu_error(self):
        r = torch.full((8,), 1.5, dtype=torch.float32)
        cpu = _ulps_above(r, 10)
        ok, bad = _ulps_above(r, 15), _ulps_above(r, 25)
        v_ok = compare(ok, r.double(), None, ULP, "float64", cpu)
        v_bad = compare(bad, r.double(), None, ULP, "float64", cpu)
        assert v_ok.passed and v_ok.budget == 20.0 and v_ok.cpu_error == 10.0
        assert not v_bad.passed and v_bad.error == 25.0
        assert not compare(bad, r.double(), None, ULP, "float64").passed


class TestUlpFloor:
    def test_one_ulp_at_one(self):
        r = torch.ones(4, dtype=torch.float64)
        assert ulp_error(_ulps_above(r.float(), 1).double(), r, torch.float32) == 1.0

    def test_cancellation_near_zero_in_a_unit_tensor_passes(self):
        r = torch.tensor([1.0, -0.75, 1e-12], dtype=torch.float64)
        a = r + torch.tensor([0.0, 0.0, EPS / 2], dtype=torch.float64)
        # Without the floor the error is about 1e7 ULP of the reference.
        assert ulp_error(a, r, torch.float32) == pytest.approx(0.5)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("factor", [0.0, 2.0])
    def test_small_outputs_keep_their_relative_error(self, dtype, factor):
        # sigmoid(-8) is about 3.3e-4. A device value of 0 or 2x is wrong.
        r = torch.full((8,), 3.3e-4, dtype=dtype).double()
        assert not compare((r * factor).to(dtype), r, None, ULP, "float64").passed

    def test_nan_counts_only_at_the_same_place(self):
        r = torch.tensor([math.nan, 1.0], dtype=torch.float64)
        assert ulp_error(r.clone(), r, torch.float32) == 0.0
        assert ulp_error(torch.tensor([1.0, 1.0], dtype=torch.float64), r, torch.float32) == (
            math.inf
        )


class TestInputsStayUnchanged:
    def test_expected_dtypes_does_not_mutate(self):
        x, y = torch.randn(4, 8), torch.randn(4, 8)
        x0 = x.clone()
        assert expected_dtypes(aten.add_.Tensor, (x, y), {}) == torch.float32
        assert torch.equal(x, x0)

    def test_check_of_an_inplace_op_does_not_mutate(self):
        x, y = torch.randn(64, 64), torch.randn(64, 64)
        x0, actual = x.clone(), x + y
        verdict = check(aten.add_.Tensor, (x, y), {}, lambda: actual, "aten::add_.Tensor")
        assert verdict.passed, verdict.detail
        assert torch.equal(x, x0)

    def test_check_of_an_out_op_does_not_mutate(self):
        x, out = torch.randn(64), torch.zeros(64)
        verdict = check(aten.exp.out, (x,), {"out": out}, x.exp, "aten::exp.out")
        assert verdict.passed, verdict.detail
        assert torch.equal(out, torch.zeros(64))


class TestSkipStates:
    def test_index_put_with_duplicate_indices(self):
        x, v = torch.zeros(8, 4), torch.randn(3, 4)
        dup, distinct = torch.tensor([1, 1, 2]), torch.tensor([1, -1, 2])
        assert nondeterministic_reason("aten::index_put", (x, [dup], v, False), {})
        assert nondeterministic_reason("aten::index_put", (x, [distinct], v, False), {}) is None
        assert nondeterministic_reason("aten::index_put", (x, [dup], v, True), {}) is None
        # -1 and 7 are the same row.
        same_row = torch.tensor([7, -1, 2])
        assert nondeterministic_reason("aten::index_put.out", (x, [same_row], v), {})
        verdict = check(
            aten.index_put.default, (x, [dup], v, False), {}, _no_device, "aten::index_put"
        )
        assert verdict.skip == SKIP_NONDETERMINISTIC

    def test_value_selecting_backward_with_duplicate_indices(self):
        grad = torch.randn(2, 3)
        dup, distinct = torch.tensor([[0, 4, 0], [1, 2, 3]]), torch.tensor([[0, 4, 1], [1, 2, 3]])
        op = "aten::value_selecting_reduction_backward"
        assert nondeterministic_reason(op, (grad, -1, dup, [2, 8], True), {})
        assert nondeterministic_reason(op, (grad, -1, distinct, [2, 8], True), {}) is None
        # keepdim=False: each index selects one element, so no element gets two values.
        assert nondeterministic_reason(op, (grad, 1, dup, [2, 8, 3], False), {}) is None

    def test_max_unpool_with_shared_indices(self):
        x = torch.randn(1, 1, 2, 2)
        shared = torch.tensor([[[[0, 0], [5, 6]]]])
        distinct = torch.tensor([[[[0, 1], [5, 6]]]])
        assert nondeterministic_reason("aten::max_unpool2d", (x, shared, [4, 4]), {})
        assert nondeterministic_reason("aten::max_unpool2d", (x, distinct, [4, 4]), {}) is None

    def test_float64_output_is_a_platform_skip(self):
        x = torch.rand(8)
        verdict = check(
            aten.float_power.Scalar, (2.0, x), {}, _no_device, "aten::float_power.Scalar"
        )
        assert verdict.skip == SKIP_FLOAT64_OUTPUT

    def test_cpu_error_is_a_skip_with_the_text(self):
        def not_implemented(*args):
            raise NotImplementedError("foo not implemented: use a backend")

        def invalid(*args):
            raise RuntimeError("Expected max_exp_avg_sqs.empty() to be true")

        x = torch.randn(4)
        v = check(not_implemented, (x,), {}, lambda: x, "aten::foo")
        assert v.skip == SKIP_NO_CPU and "NotImplementedError" in v.detail
        v = check(invalid, (x,), {}, lambda: x, "aten::bar")
        assert v.skip == SKIP_CPU_INVALID_SAMPLE and "max_exp_avg_sqs" in v.detail

    def test_rng_op_and_nan_input_skip_before_the_device_run(self):
        x = torch.rand(8)
        assert check(aten.bernoulli.default, (x,), {}, _no_device, "aten::bernoulli").skip == (
            SKIP_RNG
        )
        x[0] = math.nan
        assert check(aten.exp.default, (x,), {}, _no_device, "aten::exp").skip == SKIP_NAN

    def test_large_sample_skips_the_reference(self, monkeypatch):
        monkeypatch.setattr(correctness, "MAX_REFERENCE_ELEMENTS", 15)
        x = torch.randn(8)
        assert check(aten.exp.default, (x,), {}, x.exp, "aten::exp").skip == SKIP_LARGE_REFERENCE

    def test_device_error_is_not_a_skip(self):
        def device_error():
            raise RuntimeError("exp not implemented for 'Float'")

        with pytest.raises(RuntimeError):
            check(aten.exp.default, (torch.randn(8),), {}, device_error, "aten::exp")


class TestOutputFilters:
    def test_topk_unsorted_compares_values_in_any_order(self):
        x = torch.randn(16, 32)
        values = torch.topk(x, 4, sorted=True).values
        actual = (values.flip(-1), torch.zeros(16, 4, dtype=torch.int64))
        verdict = check(
            aten.topk.default, (x, 4, -1, True, False), {}, lambda: actual, "aten::topk"
        )
        assert verdict.passed, verdict.detail


class TestNativeDtypeOps:
    def test_dyn_quant_pack_reference_keeps_the_scale_dtype(self):
        op = aten._dyn_quant_pack_4bit_weight.default
        w = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
        args = (w, torch.randn(16, dtype=torch.bfloat16), None, 32, 64, 8)
        ref, precision = correctness.reference(op, args, {})
        assert precision == "native"
        torch.testing.assert_close(ref, op(*args), rtol=0, atol=0)

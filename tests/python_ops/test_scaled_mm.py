"""Per-op correctness tests for ``torch._scaled_mm`` on Neuron (eager + torch.compile).

Mirrors the harness style of ``test_grouped_mm.py``: inputs are built on CPU, moved to the
Neuron device, and the Neuron result (eager and compiled) is compared against the CPU
``torch._scaled_mm`` reference. Supported fp8 configurations are expected to lower on-device;
declined configurations are expected to raise on Neuron (the decomposition returns
``NotImplemented``, which the eager ``register_aten`` wrapper surfaces as ``NotImplementedError``).

Intended hardware: Trainium 3 (trn3), where both ``float8_e4m3fn`` and ``float8_e5m2`` are
supported. On trn2 the ``e4m3fn`` supported-path cases would be declined (EVRF051).
"""

import warnings

import pytest
import torch
from torch.nn.functional import ScalingType, SwizzleType

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    get_executed_op_list,
    track_neuron_ops,
)
from torch_neuronx import utils

E4M3 = torch.float8_e4m3fn
E5M2 = torch.float8_e5m2

# fp8 has a narrow range; keep magnitudes small so the fp8 cast is well-behaved, and compare in
# the (bf16) output domain with a tolerance that absorbs fp8 quantization of the inputs.
_RTOL = 2e-2
_ATOL = 2e-2


def _fp8(shape, dtype, seed):
    """Build a small-magnitude fp8 tensor on CPU."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=gen) * 0.25).to(dtype)


def _to_neuron(*tensors):
    return tuple(t.to("neuron") if t is not None else None for t in tensors)


def _supported_on_this_arch(dtype):
    """True if ``dtype`` is a supported fp8 input on the running platform."""
    return utils.get_fp8_support(dtype) is True


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestScaledMm:
    """torch._scaled_mm eager and compile parity against the CPU reference."""

    # ---- supported math: eager ----

    @pytest.mark.parametrize("dtype", [E5M2, E4M3])
    @pytest.mark.parametrize("k", [0, 32])
    def test_tensorwise_eager(self, dtype, k):
        if not _supported_on_this_arch(dtype):
            pytest.skip(f"{dtype} not supported on this arch")
        m, n = 16, 8
        a = _fp8((m, k), dtype, 1)
        b = _fp8((k, n), dtype, 2)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.25]], dtype=torch.float32)

        # The CPU tensorwise kernel does not give a valid reference for K=0.
        ref = (
            torch.zeros(m, n, dtype=torch.bfloat16)
            if k == 0
            else torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
        )

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        rtol, atol = (0, 0) if k == 0 else (_RTOL, _ATOL)
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [E5M2, E4M3])
    @pytest.mark.parametrize("k", [0, 6])
    def test_rowwise_eager(self, dtype, k):
        if not _supported_on_this_arch(dtype):
            pytest.skip(f"{dtype} not supported on this arch")
        m, n = 4, 8
        a = _fp8((m, k), dtype, 3)
        b = _fp8((k, n), dtype, 4)
        scale_a = torch.rand((m, 1), dtype=torch.float32) + 0.5  # [M,1]
        scale_b = torch.rand((1, n), dtype=torch.float32) + 0.5  # [1,N]

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        rtol, atol = (0, 0) if k == 0 else (_RTOL, _ATOL)
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=rtol, atol=atol)

    @pytest.mark.parametrize("k", [0, 16])
    def test_bias_eager(self, k):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, n = 8, 4
        a = _fp8((m, k), E5M2, 5)
        b = _fp8((k, n), E5M2, 6)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)
        bias = torch.randn(n, dtype=torch.bfloat16)

        ref = (
            bias.expand(m, n)
            if k == 0
            else torch._scaled_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=torch.bfloat16)
        )

        a_n, b_n, sa_n, sb_n, bias_n = _to_neuron(a, b, scale_a, scale_b, bias)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, bias=bias_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        rtol, atol = (0, 0) if k == 0 else (_RTOL, _ATOL)
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=rtol, atol=atol)

    def test_fp8_output_requantize_eager(self):
        """Supported fp8 output exercises the scale_result requantize branch."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 8, 16, 4
        a = _fp8((m, k), E5M2, 7)
        b = _fp8((k, n), E5M2, 8)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)
        scale_result = torch.tensor(2.0, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, scale_result=scale_result, out_dtype=E5M2)

        a_n, b_n, sa_n, sb_n, sr_n = _to_neuron(a, b, scale_a, scale_b, scale_result)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, scale_result=sr_n, out_dtype=E5M2)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_out_variant_eager(self):
        """The aten::_scaled_mm.out overload writes into the caller's buffer."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 8, 16, 4
        a = _fp8((m, k), E5M2, 9)
        b = _fp8((k, n), E5M2, 10)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        out_buffer = torch.empty((m, n), dtype=torch.bfloat16, device="neuron")
        with track_neuron_ops():
            torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16, out=out_buffer)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out_buffer.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    # ---- non-contiguous operands in eager ----
    # Eager lays out a non-contiguous fp8 operand on the device before the kernel runs (the
    # lazy-materialization prologue), which torch.compile does not do. The upstream OpInfo
    # samples (sample_inputs_scaled_mm) failed here: every sample has a column-major mat2. Each
    # test below isolates one property of those samples; the last two cover other layouts that
    # take the same prologue path.

    @pytest.mark.parametrize("dtype", [E5M2, E4M3])
    def test_column_major_mat2_eager(self, dtype):
        """Column-major mat2 (stride (1, K)), the layout every upstream sample uses."""
        if not _supported_on_this_arch(dtype):
            pytest.skip(f"{dtype} not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((m, k), dtype, 11)
        b = _fp8((n, k), dtype, 12).t()
        assert b.stride() == (1, k)
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        assert b_n.stride() == (1, k)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    @pytest.mark.parametrize(
        "mat1_dtype, mat2_dtype", [(E4M3, E5M2), (E5M2, E4M3)], ids=["e4m3fn_e5m2", "e5m2_e4m3fn"]
    )
    def test_mixed_fp8_column_major_mat2_eager(self, mat1_dtype, mat2_dtype):
        """Different fp8 dtypes for mat1 and a column-major mat2 (upstream samples 1 and 2)."""
        if not (_supported_on_this_arch(mat1_dtype) and _supported_on_this_arch(mat2_dtype)):
            pytest.skip(f"{mat1_dtype} or {mat2_dtype} not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((m, k), mat1_dtype, 13)
        b = _fp8((n, k), mat2_dtype, 14).t()
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    @pytest.mark.parametrize("dtype", [E5M2, E4M3])
    def test_column_major_mat2_fp8_output_eager(self, dtype):
        """out_dtype=None (fp8 output, the upstream default) with a column-major mat2."""
        if not _supported_on_this_arch(dtype):
            pytest.skip(f"{dtype} not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((m, k), dtype, 15)
        b = _fp8((n, k), dtype, 16).t()
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b)
        assert ref.dtype == dtype

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        assert out.dtype == dtype
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_column_major_mat2_out_resize_eager(self):
        """out= with the wrong shape is resized with a warning (upstream test_out_warning)."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((m, k), E5M2, 17)
        b = _fp8((n, k), E5M2, 18).t()
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        out_buffer = torch.zeros((m, n + 1), dtype=torch.bfloat16, device="neuron")
        with pytest.warns(UserWarning, match="An output with one or more elements was resized"):
            torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16, out=out_buffer)

        assert out_buffer.shape == (m, n)
        torch.testing.assert_close(out_buffer.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_transposed_mat1_eager(self):
        """Column-major mat1 (stride (1, M)): the same prologue transpose, on the other operand."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((k, m), E5M2, 19).t()
        assert a.stride() == (1, m)
        b = _fp8((k, n), E5M2, 20)
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_sliced_mat2_eager(self):
        """mat2 as a column slice of a wider matrix (stride (2N, 1)): the prologue slice path."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 15, 16, 32
        a = _fp8((m, k), E5M2, 21)
        wide = _fp8((k, 2 * n), E5M2, 22)
        scale_a = torch.tensor(0.5, dtype=torch.float32)
        scale_b = torch.tensor(0.25, dtype=torch.float32)

        ref = torch._scaled_mm(a, wide[:, n:], scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, sa_n, sb_n = _to_neuron(a, scale_a, scale_b)
        b_n = wide.to("neuron")[:, n:]
        assert b_n.stride() == (2 * n, 1)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    # ---- supported math: torch.compile ----

    @pytest.mark.parametrize("dtype", [E5M2, E4M3])
    def test_tensorwise_compile(self, dtype):
        if not _supported_on_this_arch(dtype):
            pytest.skip(f"{dtype} not supported on this arch")
        m, k, n = 16, 32, 8
        a = _fp8((m, k), dtype, 11)
        b = _fp8((k, n), dtype, 12)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.25]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        compiled = torch.compile(torch._scaled_mm, backend="neuron", dynamic=False)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        out = compiled(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_rowwise_compile(self):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 4, 6, 8
        a = _fp8((m, k), E5M2, 13)
        b = _fp8((k, n), E5M2, 14)
        scale_a = torch.rand((m, 1), dtype=torch.float32) + 0.5
        scale_b = torch.rand((1, n), dtype=torch.float32) + 0.5

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        compiled = torch.compile(torch._scaled_mm, backend="neuron", dynamic=False)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        out = compiled(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    # ---- F1: out_dtype=None defaults to the input dtype (fp8), not bf16 ----

    def test_out_dtype_none_eager(self):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 8, 16, 4
        a = _fp8((m, k), E5M2, 45)
        b = _fp8((k, n), E5M2, 46)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b)  # out_dtype=None -> e5m2
        assert ref.dtype == E5M2

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with track_neuron_ops():
            out = torch._scaled_mm(a_n, b_n, sa_n, sb_n)  # out_dtype=None
            assert_op_runs_on_neuron("aten::_scaled_mm")

        assert out.dtype == E5M2, f"expected e5m2 output, got {out.dtype}"
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_out_dtype_none_compile(self):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 8, 16, 4
        a = _fp8((m, k), E5M2, 47)
        b = _fp8((k, n), E5M2, 48)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b)  # out_dtype=None -> e5m2

        compiled = torch.compile(torch._scaled_mm, backend="neuron", dynamic=False)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        out = compiled(a_n, b_n, sa_n, sb_n)  # out_dtype=None

        assert out.dtype == E5M2, f"expected e5m2 output, got {out.dtype}"
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    # ---- declines: expected to raise on Neuron (eager handler surfaces NotImplemented) ----

    def test_decline_unsupported_input_dtype(self):
        """FNUZ is rejected on every Neuron arch, so the op must not run on-device."""
        m, k, n = 8, 16, 4
        a = _fp8((m, k), torch.float8_e4m3fnuz, 21)
        b = _fp8((k, n), torch.float8_e4m3fnuz, 22)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with pytest.raises(NotImplementedError):
            torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)

    def test_decline_unsupported_input_dtype_v2(self):
        """Eager _scaled_mm_v2 raises the declined error when the TensorWise path declines."""
        a = _fp8((8, 16), torch.float8_e4m3fnuz, 21)
        b = _fp8((16, 4), torch.float8_e4m3fnuz, 22)
        scale = torch.tensor([0.5], dtype=torch.float32)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale, scale)
        with pytest.raises(NotImplementedError, match=r"torch\._scaled_mm_v2 on Neuron does not"):
            torch._scaled_mm_v2(
                a_n, b_n, [sa_n], _TENSORWISE, [], [sb_n], _TENSORWISE, [], None, torch.bfloat16
            )

    # ---- use_fast_accum=True: ignored with a one-time warning ----
    # Each test resets the warn-once flag and uses its own shapes, so an earlier test's warning
    # or cached kernel cannot hide this test's warning.

    def test_use_fast_accum_eager(self, reset_fast_accum_warning):
        """Eager runs on Neuron, matches CPU, and warns that the flag is ignored."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 12, 16, 8
        a = _fp8((m, k), E5M2, 23)
        b = _fp8((k, n), E5M2, 24)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with (
            track_neuron_ops(),
            pytest.warns(
                UserWarning,
                match="use_fast_accum=True is ignored on Neuron",
            ),
        ):
            out = torch._scaled_mm(
                a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16, use_fast_accum=True
            )
            assert_op_runs_on_neuron("aten::_scaled_mm")

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_use_fast_accum_compile(self, reset_fast_accum_warning):
        """torch.compile lowers on Neuron, matches CPU, and warns that the flag is ignored."""
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 12, 32, 8
        a = _fp8((m, k), E5M2, 27)
        b = _fp8((k, n), E5M2, 28)
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)

        ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        compiled = torch.compile(torch._scaled_mm, backend="neuron", dynamic=False)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with pytest.warns(
            UserWarning,
            match="use_fast_accum=True is ignored on Neuron",
        ):
            out = compiled(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16, use_fast_accum=True)

        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)

    def test_decline_non_f32_scale(self):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        m, k, n = 8, 16, 4
        a = _fp8((m, k), E5M2, 25)
        b = _fp8((k, n), E5M2, 26)
        scale_a = torch.tensor([[0.5]], dtype=torch.bfloat16)  # non-f32 -> block/MX, declined
        scale_b = torch.tensor([[0.5]], dtype=torch.bfloat16)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with pytest.raises(NotImplementedError):
            torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)

    # ---- validation (torch._check) raises ----

    def test_validation_k_mismatch(self):
        if not _supported_on_this_arch(E5M2):
            pytest.skip("e5m2 not supported on this arch")
        a = _fp8((8, 16), E5M2, 31)
        b = _fp8((8, 4), E5M2, 32)  # K mismatch: 16 != 8
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)
        a_n, b_n, sa_n, sb_n = _to_neuron(a, b, scale_a, scale_b)
        with pytest.raises(RuntimeError):
            torch._scaled_mm(a_n, b_n, sa_n, sb_n, out_dtype=torch.bfloat16)


def test_fp8_support_check_map():
    """utils._FP8_SUPPORT_CHECK_MAP maps each torch fp8 dtype to a callable check (device-free)."""
    expected = {
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
    }
    assert set(utils._FP8_SUPPORT_CHECK_MAP) == expected
    assert all(callable(fn) for fn in utils._FP8_SUPPORT_CHECK_MAP.values())
    # FNUZ variants are unsupported on every Neuron arch.
    assert utils.is_float8_e4m3fnuz_supported() is False
    assert utils.is_float8_e5m2fnuz_supported() is False


# ---- Gate/dtype tests: call _scaled_mm_decomp with a patched platform target. Patch
# get_platform_target, NOT the helpers: _FP8_SUPPORT_CHECK_MAP holds helper references; the
# helpers read get_platform_target() lazily. Where a case runs depends on the test machine:
#
#   test kind               on the target arch                    on any other machine
#   error cases             direct call + torch.compile           direct call on CPU
#   expected-value cases    torch.compile on the device           direct call on CPU
#   device-vs-CPU parity    torch.compile on the device vs CPU    skipped
#   declines                direct call on the device             direct call on CPU
#
# The direct call gives line/branch coverage of our function. torch.compile checks what a user
# sees, so error cases expect a separate message for it: PyTorch's meta function rejects some
# inputs before our decomposition runs.


def _detect_real_platform_target():
    """Return the test machine's platform target, or None when it has no Neuron device.

    Called once at import, before any test patches get_platform_target.
    """
    if torch_neuronx.device_count() == 0:
        return None
    try:
        return utils.get_platform_target()
    except RuntimeError:
        return None


_REAL_PLATFORM_TARGET = _detect_real_platform_target()


def _target_device(monkeypatch, arch, purpose):
    """Patch the platform target to ``arch`` and return "neuron" if this machine is ``arch``.

    Prints where the case runs (shown with ``pytest -s``).
    """
    monkeypatch.setattr(utils, "get_platform_target", lambda: arch)
    device = "neuron" if arch == _REAL_PLATFORM_TARGET else "cpu"
    where = "the Neuron device" if device == "neuron" else "CPU"
    print(
        f"[test_scaled_mm] {arch} {purpose} running on {where}"
        f" (test machine: {_REAL_PLATFORM_TARGET or 'no Neuron device'})"
    )
    return device


def _to_device(value, device):
    """Return ``value`` with its tensors on ``device``. A list holds the v2 scales."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    return value


def _move(args, kwargs, device):
    """Return copies of the positional and keyword tensors on ``device``."""
    moved_args = [_to_device(value, device) for value in args]
    moved_kwargs = {name: _to_device(value, device) for name, value in kwargs.items()}
    return moved_args, moved_kwargs


def _compiled_scaled_mm(args, kwargs, api="_scaled_mm"):
    """Run ``torch._scaled_mm`` (or the ``api`` op) under torch.compile on the Neuron device.

    Compiles the ATen op rather than ``_scaled_mm_decomp`` itself: the backend applies the
    decomposition during AOT tracing, as it does for users. (Dynamo cannot trace the
    decomposition directly; its torch._check message lambdas capture tensors.)
    """
    device_args, device_kwargs = _move(args, kwargs, "neuron")
    compiled = torch.compile(getattr(torch, api), backend="neuron", fullgraph=True, dynamic=False)
    return compiled(*device_args, **device_kwargs).cpu()


@pytest.fixture
def run_decomp(monkeypatch):
    """Call ``_scaled_mm_decomp`` (or ``<api>_decomp``) directly, on the device when this machine
    is ``arch``."""
    from torch_neuronx.neuron_dynamo_backend import decompositions

    def run(args, kwargs, *, arch="trn3", api="_scaled_mm"):
        device = _target_device(monkeypatch, arch, "direct call")
        moved_args, moved_kwargs = _move(args, kwargs, device)
        result = getattr(decompositions, f"{api}_decomp")(*moved_args, **moved_kwargs)
        return result.cpu() if isinstance(result, torch.Tensor) else result

    return run


@pytest.fixture
def expect_errors(monkeypatch, run_decomp):
    """Assert the direct call raises ``error`` with ``direct_message`` and, on the target device,
    that torch.compile of the ``api`` op raises ``compile_message``."""

    def check(
        args, kwargs, direct_message, compile_message, *, arch="trn3", api="_scaled_mm",
        error=RuntimeError,
    ):  # fmt: skip
        with pytest.raises(error, match=direct_message):
            run_decomp(args, kwargs, arch=arch, api=api)
        if _target_device(monkeypatch, arch, "torch.compile check") != "neuron":
            print("[test_scaled_mm] torch.compile check skipped: not on the target device")
            return
        with pytest.raises(RuntimeError, match=compile_message):
            _compiled_scaled_mm(args, kwargs, api)

    return check


@pytest.fixture
def run_for_expected_value(monkeypatch, run_decomp):
    """Compute a result to compare with a hardcoded expected value: torch.compile on the
    target device, otherwise a direct call on CPU."""

    def run(args, kwargs, *, arch="trn3", api="_scaled_mm"):
        if _target_device(monkeypatch, arch, "expected-value case") == "neuron":
            return _compiled_scaled_mm(args, kwargs, api)
        return run_decomp(args, kwargs, arch=arch, api=api)

    return run


@pytest.mark.parametrize("arch", ["trn2", "trn3"])
def test_bias_rejects_n_by_1(expect_errors, arch):
    """P2: an [N,1] bias must be rejected (it would broadcast per row, not per column).

    M == N on purpose: with M != N the add itself raises, so the test could not tell whether our
    check fired. With M == N an [N,1] bias would silently add per row, a wrong result.
    """
    a = _fp8((4, 16), E5M2, 53)
    b = _fp8((16, 4), E5M2, 54)
    sa = torch.tensor([[0.5]], dtype=torch.float32)
    sb = torch.tensor([[0.5]], dtype=torch.float32)
    bad_bias = torch.zeros(4, 1, dtype=torch.bfloat16)
    kwargs = {"bias": bad_bias, "out_dtype": torch.bfloat16}
    expect_errors((a, b, sa, sb), kwargs, "Bias must have shape", "Bias must have shape", arch=arch)


@pytest.mark.parametrize(
    "arch, e4m3fn, e5m2, e8m0fnu",
    [
        ("trn1", False, False, False),
        ("trn2", False, True, False),
        ("trn3", True, True, True),
        ("trn_unreleased", True, True, True),
    ],
)
def test_fp8_helpers_by_arch(monkeypatch, arch, e4m3fn, e5m2, e8m0fnu):
    """utils fp8 helpers + _FP8_SUPPORT_CHECK_MAP per arch (covers trn1 fixes and new helpers)."""
    monkeypatch.setattr(utils, "get_platform_target", lambda: arch)
    assert utils.is_float8_e4m3fn_supported() is e4m3fn
    assert utils.is_float8_e5m2_supported() is e5m2
    assert utils.is_float8_e8m0fnu_supported() is e8m0fnu
    assert utils.is_float8_e4m3fnuz_supported() is False
    assert utils.is_float8_e5m2fnuz_supported() is False
    # _FP8_SUPPORT_CHECK_MAP reflects the patched arch because the helpers read the target lazily.
    assert utils._FP8_SUPPORT_CHECK_MAP[torch.float8_e4m3fn]() is e4m3fn
    assert utils._FP8_SUPPORT_CHECK_MAP[torch.float8_e5m2]() is e5m2
    assert utils._FP8_SUPPORT_CHECK_MAP[torch.float8_e8m0fnu]() is e8m0fnu


# ---- Device-free path coverage for get_fp8_support and _scaled_mm_decomp ----


@pytest.mark.parametrize(
    "arch, dtype, expected",
    [
        ("trn3", E5M2, True),
        ("trn3", E4M3, True),
        ("trn2", E4M3, False),
        ("trn3", torch.float8_e4m3fnuz, False),
        ("trn3", torch.bfloat16, None),
        ("trn3", torch.float32, None),
    ],
)
def test_get_fp8_support(monkeypatch, arch, dtype, expected):
    """Supported fp8 gives True, unsupported fp8 gives False, non-fp8 gives None."""
    monkeypatch.setattr(utils, "get_platform_target", lambda: arch)
    assert utils.get_fp8_support(dtype) is expected


def test_get_fp8_support_unlisted_fp8_is_unsupported(monkeypatch):
    """An fp8 dtype missing from the map (e.g. one added in a newer torch) gives False."""
    monkeypatch.delitem(utils._FP8_SUPPORT_CHECK_MAP, torch.float8_e8m0fnu)
    assert utils.get_fp8_support(torch.float8_e8m0fnu) is False


def _decomp_inputs(
    m=8,
    k=16,
    n=4,
    self_shape=None,
    mat2_shape=None,
    self_dtype=E5M2,
    mat2_dtype=E5M2,
    scale_a=None,
    scale_b=None,
    mat2_column_major=False,
    **kwargs,
):
    """Build (positional args, kwargs) for ``_scaled_mm_decomp``. Defaults to tensorwise."""
    mat1 = _fp8(self_shape or (m, k), self_dtype, 61)
    if mat2_column_major:
        mat2 = _fp8((n, k), mat2_dtype, 62).t()
    else:
        mat2 = _fp8(mat2_shape or (k, n), mat2_dtype, 62)
    if scale_a is None:
        scale_a = torch.tensor([[0.5]], dtype=torch.float32)
    if scale_b is None:
        scale_b = torch.tensor([[0.5]], dtype=torch.float32)
    return (mat1, mat2, scale_a, scale_b), kwargs


MX_BLOCK = 32
_MX = [int(ScalingType.BlockWise1x32)]
_NO_SWIZZLE = [int(SwizzleType.NO_SWIZZLE)]


def _e8m0(shape):
    return torch.ones(shape).to(torch.float8_e8m0fnu)


def _mx_decomp_inputs(
    m=128, k=256, n=128, fp8=E4M3, mat1=None, mat2=None, scale_a=None, scale_b=None, **kwargs
):
    """Build (positional args, kwargs) for an MXFP8 ``_scaled_mm_decomp`` call.

    The operands are a [M, K] mat1, a column-major [K, N] mat2, and e8m0 scales [M, K/32] and
    [N, K/32]. The data is small integers and the scales are powers of 2, so a float32 matmul of
    the dequantized operands is exact. An argument other than None replaces that operand.
    """
    gen = torch.Generator().manual_seed(71)

    def data(rows):
        return torch.randint(-4, 5, (rows, k), generator=gen).to(fp8)

    def scale(rows):
        exponents = torch.randint(-2, 3, (rows, k // MX_BLOCK), generator=gen)
        return (2.0**exponents).to(torch.float8_e8m0fnu)

    kwargs.setdefault("out_dtype", torch.bfloat16)
    operands = (
        data(m) if mat1 is None else mat1,
        data(n).t() if mat2 is None else mat2,
        scale(m) if scale_a is None else scale_a,
        scale(n) if scale_b is None else scale_b,
    )
    return operands, kwargs


def _mx_v2_inputs(
    recipe_a=_MX, swizzle_a=_NO_SWIZZLE, recipe_b=_MX, swizzle_b=_NO_SWIZZLE, scales_a=None,
    scales_b=None, bias=None, out_dtype=torch.bfloat16, **inputs,
):  # fmt: skip
    """Build (positional args, {}) for an MXFP8 ``_scaled_mm_v2_decomp`` call.

    ``inputs`` go to ``_mx_decomp_inputs``. ``scales_a`` or ``scales_b`` replaces a scale list.
    """
    (mat1, mat2, scale_a, scale_b), _ = _mx_decomp_inputs(**inputs)
    args = (
        mat1, mat2, scales_a or [scale_a], recipe_a, swizzle_a, scales_b or [scale_b], recipe_b,
        swizzle_b, bias, out_dtype, [],
    )  # fmt: skip
    return args, {}


_MX_INPUTS = {"_scaled_mm": _mx_decomp_inputs, "_scaled_mm_v2": _mx_v2_inputs}


@pytest.mark.parametrize(
    "self_dtype, mat2_dtype",
    [(torch.bfloat16, E5M2), (E5M2, torch.bfloat16)],
    ids=["self_bf16", "mat2_bf16"],
)
@pytest.mark.parametrize("arch", ["trn2", "trn3"])
def test_decomp_rejects_non_fp8_operand(expect_errors, arch, self_dtype, mat2_dtype):
    """Under torch.compile, PyTorch's meta function rejects a non-fp8 operand first."""
    args, kwargs = _decomp_inputs(self_dtype=self_dtype, mat2_dtype=mat2_dtype)
    expect_errors(
        args,
        kwargs,
        "mat1 and mat2 must be fp8",
        "Expected both inputs to be fp8 or fp4",
        arch=arch,
    )


@pytest.mark.parametrize(
    "arch, inputs",
    [
        ("trn3", {"self_dtype": torch.float8_e4m3fnuz}),
        ("trn3", {"self_dtype": torch.float8_e4m3fnuz, "mat2_dtype": torch.bfloat16}),
        ("trn2", {"self_dtype": E4M3}),
        ("trn3", {"mat2_dtype": torch.float8_e4m3fnuz}),
        ("trn3", {"out_dtype": torch.float8_e4m3fnuz}),
        ("trn2", {"out_dtype": E4M3}),
        ("trn3", {"self_dtype": torch.float8_e8m0fnu, "out_dtype": torch.bfloat16}),
        ("trn3", {"mat2_dtype": torch.float8_e8m0fnu}),
        ("trn3", {"out_dtype": torch.float8_e8m0fnu}),
        ("trn3", {"scale_a": torch.tensor([[0.5]], dtype=torch.bfloat16)}),
        ("trn3", {"scale_b": torch.tensor([[0.5]], dtype=torch.bfloat16)}),
        ("trn3", {"scale_a": torch.ones(8, 1, dtype=torch.float32)}),
        (
            "trn3",
            {
                "scale_a": torch.ones(8, 2, dtype=torch.float32),
                "scale_b": torch.ones(1, 4, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.ones(8, 1, 1, dtype=torch.float32),
                "scale_b": torch.ones(1, 4, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.ones(8, 1, dtype=torch.float32),
                "scale_b": torch.ones(1, 4, 1, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.ones(7, 1, dtype=torch.float32),
                "scale_b": torch.ones(1, 4, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.ones(8, 1, dtype=torch.float32),
                "scale_b": torch.ones(2, 4, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.ones(8, 1, dtype=torch.float32),
                "scale_b": torch.ones(1, 5, dtype=torch.float32),
            },
        ),
        (
            "trn3",
            {
                "scale_a": torch.tensor([[0.5]], dtype=torch.float32),
                "scale_b": torch.ones(1, 4, dtype=torch.float32),
            },
        ),
    ],
    ids=[
        "self_unsupported_fp8",
        "self_unsupported_fp8_short_circuits_mat2_check",
        "self_e4m3fn_on_trn2",
        "mat2_unsupported_fp8",
        "out_unsupported_fp8",
        "out_e4m3fn_on_trn2",
        "self_e8m0fnu",
        "mat2_e8m0fnu",
        "out_e8m0fnu",
        "scale_a_not_f32",
        "scale_b_not_f32",
        "rowwise_scale_a_with_tensorwise_scale_b",
        "scale_a_not_m_by_1",
        "rowwise_scale_a_not_2d",
        "rowwise_scale_b_not_2d",
        "rowwise_scale_a_wrong_m",
        "rowwise_scale_b_not_1_by_n",
        "rowwise_scale_b_wrong_n",
        "tensorwise_scale_a_with_rowwise_scale_b",
    ],
)
def test_decomp_declines(run_decomp, arch, inputs):
    """Configurations Neuron does not implement return NotImplemented (no exception)."""
    args, kwargs = _decomp_inputs(**inputs)
    assert run_decomp(args, kwargs, arch=arch) is NotImplemented


@pytest.fixture
def reset_fast_accum_warning(monkeypatch):
    """Clear the warn-once flag so the test sees the first use_fast_accum=True warning."""
    from torch_neuronx.neuron_dynamo_backend import decompositions

    monkeypatch.setattr(decompositions, "_warned_scaled_mm_fast_accum_ignored", False)


def _count_fast_accum_warnings(call):
    """Run ``call`` and return (its result, how many use_fast_accum warnings it emitted).

    Counts only our message: on a device run, unrelated one-time warnings may also appear.
    """
    from torch_neuronx.neuron_dynamo_backend import decompositions

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    count = sum(
        str(warning.message) == decompositions._SCALED_MM_FAST_ACCUM_IGNORED_MESSAGE
        and warning.category is UserWarning
        for warning in caught
    )
    return result, count


def test_decomp_use_fast_accum_warns_once(reset_fast_accum_warning, run_decomp):
    """use_fast_accum=True gives the same result as False, and warns only on the first call."""
    args, kwargs = _decomp_inputs(out_dtype=torch.bfloat16)
    fast_accum_kwargs = {**kwargs, "use_fast_accum": True}
    expected = run_decomp(args, kwargs)

    first, first_count = _count_fast_accum_warnings(lambda: run_decomp(args, fast_accum_kwargs))
    second, second_count = _count_fast_accum_warnings(lambda: run_decomp(args, fast_accum_kwargs))

    assert (first_count, second_count) == (1, 0)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)


def test_decomp_use_fast_accum_no_warning_on_unsupported_fp8_fallback(
    reset_fast_accum_warning, run_decomp
):
    """No warning when an unsupported dtype (e4m3fn on trn2) sends the call to the CPU fallback."""
    args, kwargs = _decomp_inputs(self_dtype=E4M3, use_fast_accum=True)
    result, count = _count_fast_accum_warnings(lambda: run_decomp(args, kwargs, arch="trn2"))
    assert result is NotImplemented
    assert count == 0


def test_decomp_use_fast_accum_warns_before_later_decline(reset_fast_accum_warning, run_decomp):
    """A non-f32 scale declines after the use_fast_accum check, so the call warns, then declines."""
    args, kwargs = _decomp_inputs(
        scale_a=torch.tensor([[0.5]], dtype=torch.bfloat16), use_fast_accum=True
    )
    result, count = _count_fast_accum_warnings(lambda: run_decomp(args, kwargs))
    assert result is NotImplemented
    assert count == 1


@pytest.mark.parametrize(
    "inputs, direct_message, compile_message",
    [
        ({"self_shape": (2, 8, 16)}, "mat1 must be a matrix", "Inputs must be 2D"),
        ({"mat2_shape": (16,)}, "mat2 must be a matrix", "Inputs must be 2D"),
        (
            {"mat2_shape": (8, 4)},
            "^mat1 and mat2 shapes cannot be multiplied$",
            "mat1 and mat2 shapes cannot be multiplied",
        ),
        (
            {"scale_result": torch.ones(2, dtype=torch.float32)},
            "scale_result must be a float",
            "scale_result must be a float",
        ),
        (
            {"scale_result": torch.tensor(1.0, dtype=torch.bfloat16)},
            "scale_result must be a float",
            "scale_result must be a float",
        ),
        (
            {"m": 4, "bias": torch.zeros(4, 1, dtype=torch.bfloat16)},
            "Bias must have shape",
            "Bias must have shape",
        ),
        (
            {"bias": torch.zeros(3, dtype=torch.bfloat16)},
            "Bias must have shape",
            "Bias must have shape",
        ),
        (
            {"bias": torch.zeros(1, 1, 4, dtype=torch.bfloat16)},
            "Bias must have shape",
            "Bias must have shape",
        ),
        (
            {"bias": torch.zeros(8, 4, dtype=torch.bfloat16)},
            "Bias must have shape",
            "Bias must have shape",
        ),
        (
            {"bias": torch.zeros(1, 5, dtype=torch.bfloat16)},
            "Bias must have shape",
            "Bias must have shape",
        ),
    ],
    ids=[
        "self_3d",
        "mat2_1d",
        "k_mismatch",
        "scale_result_two_elements",
        "scale_result_bf16",
        "bias_n_by_1",
        "bias_wrong_size",
        "bias_1x1xn",
        "bias_m_by_n",
        "bias_1_by_wrong_n",
    ],
)
@pytest.mark.parametrize("arch", ["trn2", "trn3"])
def test_decomp_validation_raises(expect_errors, arch, inputs, direct_message, compile_message):
    """Invalid shapes, scale_result, or bias raise RuntimeError, both called directly and under
    torch.compile. Under compile, PyTorch's meta function rejects a non-2-D operand first."""
    args, kwargs = _decomp_inputs(out_dtype=torch.bfloat16, **inputs)
    expect_errors(args, kwargs, direct_message, compile_message, arch=arch)


_TENSORWISE = [int(ScalingType.TensorWise)]
_SWIZZLE_32_4_4 = [int(SwizzleType.SWIZZLE_32_4_4)]
_BOTH_APIS = ("_scaled_mm", "_scaled_mm_v2")
_V2_RECIPE_MESSAGE = "TensorWise or RowWise with float32 scales"

# name -> (APIs, inputs, error, direct message, compile message or None for the direct message)
_MXFP8_ERROR_CASES = {
    "out_f16": (
        _BOTH_APIS, {"out_dtype": torch.float16}, NotImplementedError, r"out_dtype=torch\.float16",
        None,
    ),
    "out_none": (_BOTH_APIS, {"out_dtype": None}, NotImplementedError, "out_dtype=None", None),
    "out_fp8": (
        _BOTH_APIS, {"out_dtype": E4M3}, NotImplementedError, r"out_dtype=torch\.float8_e4m3fn",
        None,
    ),
    "mat1_bf16": (
        _BOTH_APIS, {"mat1": torch.zeros(128, 256, dtype=torch.bfloat16)}, RuntimeError,
        "same dtype", "same dtype|Expected both inputs to be fp8 or fp4",
    ),
    "mixed_fp8": (
        _BOTH_APIS, {"mat2": torch.zeros(256, 128).to(E5M2)}, RuntimeError, "same dtype", None
    ),
    "mat1_3d": (
        _BOTH_APIS, {"mat1": torch.zeros(1, 128, 256).to(E4M3), "scale_a": _e8m0((1, 128, 8))},
        RuntimeError, r"\[M, K\] self", "Inputs must be 2D",
    ),
    "k_mismatch": (
        _BOTH_APIS, {"mat2": torch.zeros(128, 128).to(E4M3)}, RuntimeError,
        r"\[M, K\] self and a \[K, N\] mat2",
        r"\[M, K\] self and a \[K, N\] mat2|mat_a and mat_b shapes cannot be multiplied",
    ),
    "k_not_multiple_of_32": (
        _BOTH_APIS, {"k": 144}, RuntimeError, "K divisible by 32", None
    ),
    "scales_swizzled_size": (
        _BOTH_APIS, {"scale_a": _e8m0(128 * 8), "scale_b": _e8m0(128 * 8)}, RuntimeError,
        "scale_a of shape", None,
    ),
    "scale_b_transposed": (
        _BOTH_APIS, {"scale_b": _e8m0((8, 128))}, RuntimeError, "scale_b of shape", None
    ),
    "bias_n_by_1": (
        _BOTH_APIS, {"bias": torch.zeros(128, 1, dtype=torch.bfloat16)}, RuntimeError,
        "Bias must have shape", None,
    ),
    "scale_result": (
        ("_scaled_mm",), {"scale_result": torch.ones(())}, NotImplementedError, "scale_result",
        None,
    ),
    "scale_a_f32": (
        ("_scaled_mm_v2",), {"scale_a": torch.ones(128, 8)}, RuntimeError,
        "float8_e8m0fnu scale_a", None,
    ),
    "tensorwise_recipe_e8m0_scales": (
        ("_scaled_mm_v2",), {"recipe_a": _TENSORWISE, "recipe_b": _TENSORWISE},
        NotImplementedError, _V2_RECIPE_MESSAGE, None,
    ),
    "mismatched_recipes": (
        ("_scaled_mm_v2",), {"recipe_b": _TENSORWISE}, NotImplementedError, _V2_RECIPE_MESSAGE,
        None,
    ),
    "two_scales_a": (
        ("_scaled_mm_v2",), {"scales_a": [_e8m0((128, 8))] * 2}, NotImplementedError,
        _V2_RECIPE_MESSAGE, None,
    ),
    "swizzled": (
        ("_scaled_mm_v2",),
        {"swizzle_a": _SWIZZLE_32_4_4, "swizzle_b": _SWIZZLE_32_4_4}, NotImplementedError,
        "NO_SWIZZLE", None,
    ),
    "no_swizzle_values": (
        ("_scaled_mm_v2",), {"swizzle_a": [], "swizzle_b": []}, ValueError,
        "swizzle_a must have 1 value, got 0", None,
    ),
    "no_swizzle_b_value": (
        ("_scaled_mm_v2",), {"swizzle_b": []}, ValueError, "swizzle_b must have 1 value, got 0",
        None,
    ),
    "two_swizzle_a_values": (
        ("_scaled_mm_v2",), {"swizzle_a": _NO_SWIZZLE * 2}, ValueError,
        "swizzle_a must have 1 value, got 2", None,
    ),
}  # fmt: skip


@pytest.mark.parametrize(
    "api, case_name",
    [
        pytest.param(api, name, id=f"{api}-{name}")
        for name, (apis, *_) in _MXFP8_ERROR_CASES.items()
        for api in apis
    ],
)
def test_mxfp8_validation_raises(expect_errors, api, case_name):
    """Invalid MXFP8 inputs raise on trn3, both called directly and under torch.compile.

    Off a trn3 machine, the direct call runs on CPU, so trn2 CI also runs these checks.
    """
    _, inputs, error, direct_message, compile_message = _MXFP8_ERROR_CASES[case_name]
    args, kwargs = _MX_INPUTS[api](**inputs)
    expect_errors(
        args, kwargs, direct_message, compile_message or direct_message, api=api, error=error
    )


@pytest.mark.parametrize("api", _BOTH_APIS)
@pytest.mark.parametrize("k", [1, 31, 33, 60, 127, 129, 200, 513, 799, 801])
def test_mxfp8_rejects_partial_k_blocks(expect_errors, api, k):
    """Reject a partial scale block before compiler execution."""
    scales = (k + MX_BLOCK - 1) // MX_BLOCK
    args, kwargs = _MX_INPUTS[api](k=k, scale_a=_e8m0((128, scales)), scale_b=_e8m0((128, scales)))
    message = rf"K divisible by 32, got {k}\. Pad the input K dimension"
    expect_errors(args, kwargs, message, message, api=api)


def _mx_dequantize(data, scale):
    return data.float() * scale.float().repeat_interleave(MX_BLOCK, dim=-1)


@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("api", _BOTH_APIS)
@pytest.mark.parametrize("k", [0, 256])
def test_mxfp8_expected_values(run_for_expected_value, api, out_dtype, bias, k):
    """MXFP8 gives the float32 matmul of the dequantized operands, plus the bias, cast once.

    Off a trn3 machine, this runs the CPU body of neuron::mxfp8_scaled_mm.
    """
    bias_tensor = torch.randn(128, generator=torch.Generator().manual_seed(72)).bfloat16()
    inputs = {"k": k, "out_dtype": out_dtype, "bias": bias_tensor if bias else None}
    (mat1, mat2, scale_a, scale_b), _ = _mx_decomp_inputs(**inputs)
    expected = _mx_dequantize(mat1, scale_a) @ _mx_dequantize(mat2.t(), scale_b).t()
    if bias:
        expected = expected + bias_tensor.float()

    out = run_for_expected_value(*_MX_INPUTS[api](**inputs), api=api)

    assert out.dtype == out_dtype
    torch.testing.assert_close(out, expected.to(out_dtype), rtol=0, atol=0)


# Exact inputs for the expected-value cases: every value and product is exact in fp8, f32, and
# the output dtypes, so each expected output is written out.
#   A = [[1, 2], [3, 4]], B = [[1, 0, 1], [0, 1, 1]], A @ B = [[1, 2, 3], [3, 4, 7]].
_EXACT_A = [[1.0, 2.0], [3.0, 4.0]]
_EXACT_B = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
# (A @ B) * 0.5 * 0.25, the default tensorwise scales.
_SCALED = [[0.125, 0.25, 0.375], [0.375, 0.5, 0.875]]

# fp8 operand/output dtypes each target arch supports (see the fp8 helpers in utils).
_SUPPORTED_FP8_BY_ARCH = {"trn2": (E5M2,), "trn3": (E5M2, E4M3)}

# name -> (inputs, expected, expected_dtype). Inputs may override self_dtype / mat2_dtype (default
# e5m2), mat1 / mat2 (default _EXACT_A / _EXACT_B), and mat2_column_major.
_EXPECTED_VALUE_CASES = {
    "tensorwise_0d": ({"scale_a": torch.tensor(0.5), "scale_b": torch.tensor(0.25)}, _SCALED, None),
    "tensorwise_1": (
        {"scale_a": torch.tensor([0.5]), "scale_b": torch.tensor([0.25])},
        _SCALED,
        None,
    ),
    "tensorwise_1x1": (
        {"scale_a": torch.tensor([[0.5]]), "scale_b": torch.tensor([[0.25]])},
        _SCALED,
        None,
    ),
    "tensorwise_1x1x1": (
        {"scale_a": torch.full((1, 1, 1), 0.5), "scale_b": torch.full((1, 1, 1), 0.25)},
        _SCALED,
        None,
    ),
    "rowwise": (
        {"scale_a": torch.tensor([[1.0], [2.0]]), "scale_b": torch.tensor([[1.0, 2.0, 4.0]])},
        [[1.0, 4.0, 12.0], [6.0, 16.0, 56.0]],
        None,
    ),
    "rowwise_broadcast_scales": (
        {
            "scale_a": torch.tensor([[2.0]]).expand(2, 1),
            "scale_b": torch.tensor([[0.5]]).expand(1, 3),
        },
        [[1.0, 2.0, 3.0], [3.0, 4.0, 7.0]],
        None,
    ),
    "e4m3fn_operands": ({"self_dtype": E4M3, "mat2_dtype": E4M3}, _SCALED, None),
    "mixed_operands": ({"self_dtype": E4M3, "mat2_dtype": E5M2}, _SCALED, None),
    "mat2_column_major": ({"mat2_column_major": True}, _SCALED, None),
    "out_f16": ({"out_dtype": torch.float16}, _SCALED, torch.float16),
    "out_f32": ({"out_dtype": torch.float32}, _SCALED, torch.float32),
    "out_e5m2": ({"out_dtype": E5M2}, _SCALED, E5M2),
    "out_e4m3fn": ({"out_dtype": E4M3}, _SCALED, E4M3),
    "out_dtype_none_defaults_to_input_dtype": ({"out_dtype": None}, _SCALED, E5M2),
    "bias": (
        {"bias": torch.tensor([10.0, 20.0, 30.0], dtype=torch.bfloat16)},
        [[10.125, 20.25, 30.375], [10.375, 20.5, 30.875]],
        None,
    ),
    "bias_1_by_n": (
        {"bias": torch.tensor([[10.0, 20.0, 30.0]], dtype=torch.bfloat16)},
        [[10.125, 20.25, 30.375], [10.375, 20.5, 30.875]],
        None,
    ),
    "bias_f32": (
        {"bias": torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)},
        [[10.125, 20.25, 30.375], [10.375, 20.5, 30.875]],
        None,
    ),
    "bias_f16": (
        {"bias": torch.tensor([10.0, 20.0, 30.0], dtype=torch.float16)},
        [[10.125, 20.25, 30.375], [10.375, 20.5, 30.875]],
        None,
    ),
    "scale_result_e5m2_out": (
        {"scale_result": torch.tensor(2.0), "out_dtype": E5M2},
        [[0.0625, 0.125, 0.1875], [0.1875, 0.25, 0.4375]],
        E5M2,
    ),
    "scale_result_e4m3fn_out": (
        {"scale_result": torch.tensor(2.0), "out_dtype": E4M3},
        [[0.0625, 0.125, 0.1875], [0.1875, 0.25, 0.4375]],
        E4M3,
    ),
    "scale_result_ignored_for_bf16_out": ({"scale_result": torch.tensor(2.0)}, _SCALED, None),
    "k_zero": (
        {"mat1": torch.zeros(2, 0), "mat2": torch.zeros(0, 3)},
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        None,
    ),
    "m_zero": ({"mat1": torch.zeros(0, 2)}, torch.zeros(0, 3), None),
}


def _fp8_dtypes_used(inputs):
    """The fp8 dtypes a case needs: its operands and an fp8 out_dtype."""
    used = {inputs.get("self_dtype", E5M2), inputs.get("mat2_dtype", E5M2)}
    out_dtype = inputs.get("out_dtype")
    if out_dtype is not None and "float8_" in str(out_dtype):
        used.add(out_dtype)
    return used


def _expected_value_params():
    """(arch, case name) for every target arch that supports all of the case's fp8 dtypes."""
    return [
        pytest.param(arch, name, id=f"{arch}-{name}")
        for name, (inputs, _, _) in _EXPECTED_VALUE_CASES.items()
        for arch, supported in _SUPPORTED_FP8_BY_ARCH.items()
        if _fp8_dtypes_used(inputs) <= set(supported)
    ]


@pytest.mark.parametrize("arch, case_name", _expected_value_params())
def test_decomp_expected_values(run_for_expected_value, arch, case_name):
    """Supported paths give the hardcoded result (A @ B, scaled, plus bias, requantized)."""
    inputs, expected, expected_dtype = _EXPECTED_VALUE_CASES[case_name]
    inputs = {"scale_a": torch.tensor(0.5), "scale_b": torch.tensor(0.25), **inputs}
    self_dtype = inputs.pop("self_dtype", E5M2)
    mat2_dtype = inputs.pop("mat2_dtype", E5M2)
    mat1 = inputs.pop("mat1", torch.tensor(_EXACT_A)).to(self_dtype)
    mat2_values = inputs.pop("mat2", torch.tensor(_EXACT_B))
    if inputs.pop("mat2_column_major", False):
        mat2_values = mat2_values.t().contiguous().t()
    mat2 = mat2_values.to(mat2_dtype)
    scale_a = inputs.pop("scale_a").to(torch.float32)
    scale_b = inputs.pop("scale_b").to(torch.float32)
    inputs.setdefault("out_dtype", torch.bfloat16)
    if inputs["out_dtype"] is None:
        del inputs["out_dtype"]

    out = run_for_expected_value((mat1, mat2, scale_a, scale_b), inputs, arch=arch)

    assert out.dtype == (expected_dtype or torch.bfloat16)
    torch.testing.assert_close(out.float(), torch.as_tensor(expected), rtol=0, atol=0)


# (arch, fp8 operand dtype) pairs to compare against CPU: every fp8 dtype each arch supports.
_PARITY_TARGETS = [
    pytest.param(arch, dtype, id=f"{arch}-{str(dtype).removeprefix('torch.float8_')}")
    for arch, supported in _SUPPORTED_FP8_BY_ARCH.items()
    for dtype in supported
]


@pytest.mark.parametrize("arch, fp8_dtype", _PARITY_TARGETS)
@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"scale_a": torch.rand(8, 1) + 0.5, "scale_b": torch.rand(1, 4) + 0.5},
        {"fp8_out": True, "scale_result": torch.tensor(2.0)},
        {"bias": torch.randn(4, dtype=torch.bfloat16)},
        {"mat2_column_major": True},
    ],
    ids=["tensorwise", "rowwise", "fp8_out_requantize", "bias", "mat2_column_major"],
)
def test_decomp_device_matches_cpu(monkeypatch, arch, fp8_dtype, inputs):
    """On the target device, torch.compile(torch._scaled_mm) matches CPU ``torch._scaled_mm``.

    Skipped off the target device: there it would only compare CPU with CPU.
    """
    if _target_device(monkeypatch, arch, "device-vs-CPU parity") != "neuron":
        pytest.skip(f"device-vs-CPU parity needs a {arch} Neuron device")
    inputs = dict(inputs)
    out_dtype = fp8_dtype if inputs.pop("fp8_out", False) else torch.bfloat16
    args, kwargs = _decomp_inputs(
        self_dtype=fp8_dtype, mat2_dtype=fp8_dtype, out_dtype=out_dtype, **inputs
    )

    out = _compiled_scaled_mm(args, kwargs)
    ref = torch._scaled_mm(*args, **kwargs)

    assert out.dtype == ref.dtype
    torch.testing.assert_close(out.float(), ref.float(), rtol=_RTOL, atol=_ATOL)


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("rowwise", [False, True], ids=["tensorwise", "rowwise"])
@pytest.mark.parametrize("swizzle", ["no_swizzle", "default"])
def test_scaled_mm_v2_tensorwise_rowwise(compile, rowwise, swizzle):
    """F.scaled_mm (aten::_scaled_mm_v2) runs the _scaled_mm decomposition on Neuron."""
    from torch.nn.functional import ScalingType, SwizzleType

    if not _supported_on_this_arch(E5M2):
        pytest.skip("e5m2 not supported on this arch")
    m, k, n = 8, 16, 4
    a = _fp8((m, k), E5M2, 11)
    b = _fp8((n, k), E5M2, 12).t()
    if rowwise:
        scale_a = torch.rand((m, 1), dtype=torch.float32) + 0.5
        scale_b = torch.rand((1, n), dtype=torch.float32) + 0.5
    else:
        scale_a = torch.tensor([0.5], dtype=torch.float32)
        scale_b = torch.tensor([0.25], dtype=torch.float32)
    recipe = ScalingType.RowWise if rowwise else ScalingType.TensorWise
    ref = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

    def fn(a, b, scale_a, scale_b):
        if swizzle == "default":
            return torch.nn.functional.scaled_mm(
                a, b, scale_a, recipe, scale_b, recipe, output_dtype=torch.bfloat16
            )
        return torch.nn.functional.scaled_mm(
            a, b, scale_a, recipe, scale_b, recipe,
            swizzle_a=SwizzleType.NO_SWIZZLE, swizzle_b=SwizzleType.NO_SWIZZLE,
            output_dtype=torch.bfloat16,
        )  # fmt: skip

    if compile:
        fn = torch.compile(fn, backend="neuron", fullgraph=True)
    with track_neuron_ops():
        out = fn(*_to_neuron(a, b, scale_a, scale_b))
        if compile:
            assert get_executed_op_list()["fallback"] == []
        else:
            assert_op_runs_on_neuron("aten::_scaled_mm_v2")

    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=_RTOL, atol=_ATOL)


def _mxfp8_e5m2_operands(m=64, k=256, n=128):
    """Return MXFP8 operands that trn2 can hold: e5m2 data and e8m0 scales."""
    a = _fp8((m, k), E5M2, 61)
    b = _fp8((n, k), E5M2, 62).t()
    scale_a = torch.ones(m, k // 32).to(torch.float8_e8m0fnu)
    scale_b = torch.ones(n, k // 32).to(torch.float8_e8m0fnu)
    return a, b, scale_a, scale_b


@pytest.mark.parametrize("api", ["_scaled_mm", "_scaled_mm_v2"])
def test_mxfp8_decomp_needs_trn3(monkeypatch, api):
    """Trn2 supports e5m2 data but not e8m0 scales, so the decomposition rejects MXFP8."""
    from torch.nn.functional import ScalingType, SwizzleType

    from torch_neuronx.neuron_dynamo_backend import decompositions

    monkeypatch.setattr(utils, "get_platform_target", lambda: "trn2")
    a, b, scale_a, scale_b = _mxfp8_e5m2_operands()
    mx, no_swizzle = [int(ScalingType.BlockWise1x32)], [int(SwizzleType.NO_SWIZZLE)]
    with pytest.raises(NotImplementedError, match="needs Trn3"):
        if api == "_scaled_mm":
            decompositions._scaled_mm_decomp(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
        else:
            decompositions._scaled_mm_v2_decomp(
                a, b, [scale_a], mx, no_swizzle, [scale_b], mx, no_swizzle, None, torch.bfloat16
            )


@pytest.mark.skipif(_REAL_PLATFORM_TARGET != "trn2", reason="Needs a Trn2 device.")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("api", ["_scaled_mm", "_scaled_mm_v2"])
def test_mxfp8_scaled_mm_needs_trn3_on_trn2(compile, api):
    from torch.nn.functional import ScalingType, SwizzleType

    mx, no_swizzle = ScalingType.BlockWise1x32, SwizzleType.NO_SWIZZLE

    def fn(a, b, scale_a, scale_b):
        if api == "_scaled_mm":
            return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
        return torch.nn.functional.scaled_mm(
            a, b, scale_a, mx, scale_b, mx, swizzle_a=no_swizzle, swizzle_b=no_swizzle,
            output_dtype=torch.bfloat16,
        )  # fmt: skip

    if compile:
        fn = torch.compile(fn, backend="neuron", fullgraph=True)
    # torch.compile can wrap the error in a backend exception.
    with pytest.raises(Exception if compile else NotImplementedError, match="needs Trn3"):
        fn(*_to_neuron(*_mxfp8_e5m2_operands()))

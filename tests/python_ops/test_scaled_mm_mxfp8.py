"""Test the MXFP8 aten::_scaled_mm_v2 (F.scaled_mm) and aten::_scaled_mm paths on Neuron.

Both ops lower MXFP8 through neuron::mxfp8_scaled_mm. The MXFP8 recipe is BlockWise1x32 with
unswizzled scales. aten::_scaled_mm infers MXFP8 from e8m0 scales and takes the same layout.
The tests quantize on CPU with a copy of the torchao emulated RCEIL cast. Then they compare the
Neuron result with a CPU matmul of the dequantized operands.
"""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch.nn.functional import ScalingType, SwizzleType

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    get_executed_op_list,
    track_neuron_ops,
)
from torch_neuronx.utils import get_platform_target

pytestmark = [
    pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available"),
    pytest.mark.skipif(
        not get_platform_target().startswith("trn3"), reason="MXFP8 matmul requires Trn3."
    ),
]

BLOCK = 32
MX = ScalingType.BlockWise1x32
NO_SWIZZLE = SwizzleType.NO_SWIZZLE
FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}


def _to_mx_rceil(x, elem_dtype):
    """Quantize along the last dim to MXFP8 with RCEIL scales.

    This is the torchao ``to_mx`` RCEIL path (``_to_mx_rceil``, ``_f32_to_e8m0_rceil``)
    for FP8 element types only. Returns (data, e8m0 scale [..., K/32]).
    """
    shape = x.shape
    blocks = x.reshape(*shape[:-1], shape[-1] // BLOCK, BLOCK).to(torch.float32)
    descale = blocks.abs().amax(-1, keepdim=True) / FP8_MAX[elem_dtype]
    bits = descale.view(torch.int32)
    exponent = torch.bitwise_right_shift(bits, 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = torch.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    # torchao uses isfinite(descale). Read the exponent instead: with isfinite, neuronx-cc
    # fails to compile this full cast. The isfinite and bitcast pair alone compiles
    # (test_view_dtype_bitcast_with_isfinite).
    scale = torch.where(exponent != 255, exponent + round_up.to(torch.int32), 255)
    scale = scale.to(torch.uint8)
    # torchao's pre-2.14 reciprocal builds the fp32 bits. Neuron cannot convert e8m0 to fp32.
    reciprocal = torch.bitwise_left_shift((254 - scale.to(torch.int32)) & 0xFF, 23)
    reciprocal = torch.where(scale == 254, 0x00400000, reciprocal)
    reciprocal = torch.where(scale == 255, 0x7F800001, reciprocal).view(torch.float32)
    data = (blocks * reciprocal).to(elem_dtype).reshape(shape)
    return data, scale.view(torch.float8_e8m0fnu).squeeze(-1)


def _dequantize(data, scale):
    return data.to(torch.float32) * scale.to(torch.float32).repeat_interleave(BLOCK, dim=-1)


def _make_operands(m, k, n, elem_dtype, b_layout="col_major"):
    """Return CPU (a, scale_a, b [K, N], scale_b [N, K/32], reference)."""
    a_hp = torch.randn(m, k, dtype=torch.bfloat16)
    w_hp = torch.randn(n, k, dtype=torch.bfloat16)
    a, scale_a = _to_mx_rceil(a_hp, elem_dtype)
    w, scale_b = _to_mx_rceil(w_hp, elem_dtype)
    # torchao passes the [N, K] weight as a transposed (column-major) [K, N] view.
    b = w.t() if b_layout == "col_major" else w.t().contiguous()
    ref = _dequantize(a, scale_a) @ _dequantize(w, scale_b).t()
    return a, scale_a, b, scale_b, ref


def _scaled_mm(a, scale_a, b, scale_b, bias=None, output_dtype=torch.bfloat16):
    return F.scaled_mm(
        a,
        b,
        scale_a,
        MX,
        scale_b,
        MX,
        swizzle_a=NO_SWIZZLE,
        swizzle_b=NO_SWIZZLE,
        bias=bias,
        output_dtype=output_dtype,
    )


def _quantize_then_scaled_mm(x, w):
    a, scale_a = _to_mx_rceil(x, torch.float8_e4m3fn)
    b, scale_b = _to_mx_rceil(w, torch.float8_e4m3fn)
    return _scaled_mm(a, scale_a, b.t(), scale_b)


def _scaled_mm_v1(a, scale_a, b, scale_b, bias=None, output_dtype=torch.bfloat16):
    return torch._scaled_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=output_dtype)


_APIS = {
    "scaled_mm_v2": (_scaled_mm, "aten::_scaled_mm_v2"),
    "_scaled_mm": (_scaled_mm_v1, "aten::_scaled_mm"),
}


def _to_neuron_list(*tensors):
    return [t.to("neuron") for t in tensors]


class TestScaledMMv2:
    def setup_method(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("b_layout", ["col_major", "row_major"])
    @pytest.mark.parametrize(
        "mkn", [(128, 256, 512), (64, 160, 128), (256, 1024, 128), (1, 128, 100)]
    )
    def test_eager(self, elem_dtype, output_dtype, b_layout, mkn):
        a, scale_a, b, scale_b, ref = _make_operands(*mkn, elem_dtype, b_layout)
        a_n, scale_a_n, scale_b_n = _to_neuron_list(a, scale_a, scale_b)
        # Move the [N, K] storage so a column-major b stays column-major on device.
        b_n = b.t().to("neuron").t() if b_layout == "col_major" else b.to("neuron")
        with track_neuron_ops():
            out = _scaled_mm(a_n, scale_a_n, b_n, scale_b_n, output_dtype=output_dtype)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::_scaled_mm_v2")
        assert out.dtype == output_dtype
        assert out.shape == (mkn[0], mkn[2])
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    @pytest.mark.parametrize("k", [64, 256])
    def test_eager_out(self, k):
        a, scale_a, b, scale_b, ref = _make_operands(128, k, 512, torch.float8_e4m3fn)
        a_n, b_n, scale_a_n, scale_b_n = _to_neuron_list(a, b, scale_a, scale_b)
        out = torch.empty(128, 512, dtype=torch.bfloat16, device="neuron")
        with track_neuron_ops():
            result = torch.ops.aten._scaled_mm_v2.out(
                a_n, b_n, [scale_a_n], [int(MX)], [int(NO_SWIZZLE)], [scale_b_n], [int(MX)],
                [int(NO_SWIZZLE)], None, torch.bfloat16, out=out,
            )  # fmt: skip
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::_scaled_mm_v2.out")
        assert result.data_ptr() == out.data_ptr()
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    def test_eager_output_dtype_per_call(self):
        """A second call with a new out_dtype and the same shapes keeps its own dtype."""
        a, scale_a, b, scale_b, _ = _make_operands(128, 256, 512, torch.float8_e4m3fn)
        args = _to_neuron_list(a, scale_a, b, scale_b)
        for output_dtype in (torch.float32, torch.bfloat16, torch.float32):
            assert _scaled_mm(*args, output_dtype=output_dtype).dtype == output_dtype

    @pytest.mark.parametrize("compile", [False, True])
    def test_identity_with_device_scales(self, compile):
        """The upstream test_blockwise_mxfp8_compile case with unswizzled scales made on device."""
        m = k = n = 128
        eye = torch.eye(m, dtype=torch.bfloat16, device="neuron")
        a = eye.to(torch.float8_e4m3fn)
        scale = torch.full((m, k // BLOCK), 1.0, dtype=torch.float8_e8m0fnu, device="neuron")
        fn = torch.compile(_scaled_mm, backend="neuron") if compile else _scaled_mm
        out = fn(a, scale, a.t(), scale)
        torch.testing.assert_close(out.cpu(), torch.eye(m, n, dtype=torch.bfloat16), atol=0, rtol=0)

    @pytest.mark.parametrize("compile", [False, True])
    def test_quantize_on_device_then_scaled_mm(self, compile):
        """Quantize on device with the emulated cast, then multiply."""
        x = torch.randn(128, 256, dtype=torch.bfloat16)
        w = torch.randn(512, 256, dtype=torch.bfloat16)
        a, scale_a = _to_mx_rceil(x, torch.float8_e4m3fn)
        q_w, scale_b = _to_mx_rceil(w, torch.float8_e4m3fn)
        ref = _dequantize(a, scale_a) @ _dequantize(q_w, scale_b).t()
        fn = _quantize_then_scaled_mm
        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out = fn(x.to("neuron"), w.to("neuron"))
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    def test_rejects_after_valid_call(self):
        """An invalid swizzle raises after a valid call with the same shapes and dtypes."""
        a, scale_a, b, scale_b, _ = _make_operands(128, 256, 512, torch.float8_e4m3fn)
        a_n, b_n, scale_a_n, scale_b_n = _to_neuron_list(a, b, scale_a, scale_b)
        _scaled_mm(a_n, scale_a_n, b_n, scale_b_n)
        swizzle = SwizzleType.SWIZZLE_32_4_4
        with pytest.raises(NotImplementedError, match="NO_SWIZZLE"):
            F.scaled_mm(
                a_n, b_n, scale_a_n, MX, scale_b_n, MX, swizzle_a=swizzle, swizzle_b=swizzle,
                output_dtype=torch.bfloat16,
            )  # fmt: skip

    @pytest.mark.parametrize("contraction_dim", [(1, 0), (-1, -2)])
    @pytest.mark.parametrize("compile", [False, True])
    def test_default_contraction_dim(self, contraction_dim, compile):
        """PyTorch treats these contraction_dim values as the default (K of a, K of b)."""
        a, scale_a, b, scale_b, ref = _make_operands(128, 256, 512, torch.float8_e4m3fn)

        def fn(a, b, scale_a, scale_b):
            return F.scaled_mm(
                a, b, scale_a, MX, scale_b, MX, swizzle_a=NO_SWIZZLE, swizzle_b=NO_SWIZZLE,
                output_dtype=torch.bfloat16, contraction_dim=contraction_dim,
            )  # fmt: skip

        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out = fn(*_to_neuron_list(a, b, scale_a, scale_b))
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)


class TestScaledMMModes:
    """Cover each API in eager and compile mode, with and without a bias."""

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("compile", [False, True])
    @pytest.mark.parametrize(
        "k", [0, 32, 64, 96, 128, 160, 224, 256, 384, 512, 544, 640, 672, 768, 800, 896, 1024]
    )
    @pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("b_layout", ["col_major", "row_major"])
    def test_k_padding(self, api, compile, k, elem_dtype, output_dtype, b_layout):
        fn, op_name = _APIS[api]
        a = torch.randint(-2, 3, (16, k)).to(elem_dtype)
        w = torch.randint(-2, 3, (24, k)).to(elem_dtype)
        scale_a = (2.0 ** torch.randint(-2, 3, (16, k // BLOCK))).to(torch.float8_e8m0fnu)
        scale_b = (2.0 ** torch.randint(-2, 3, (24, k // BLOCK))).to(torch.float8_e8m0fnu)
        # Integer data and power-of-two scales make the FP32 sum exact.
        ref = (_dequantize(a, scale_a) @ _dequantize(w, scale_b).t()).to(output_dtype)
        a_n, w_n, scale_a_n, scale_b_n = _to_neuron_list(a, w, scale_a, scale_b)
        b_n = w_n.t() if b_layout == "col_major" else w.t().contiguous().to("neuron")
        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        with track_neuron_ops():
            out = fn(a_n, scale_a_n, b_n, scale_b_n, output_dtype=output_dtype)
            torch.neuron.synchronize()
            if not compile:
                assert_op_runs_on_neuron(op_name)
            assert get_executed_op_list()["fallback"] == []
        torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("compile", [False, True])
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize("b_layout", ["col_major", "row_major"])
    @pytest.mark.parametrize("k", [0, 256])
    def test_mode_bias(self, api, compile, bias, b_layout, k):
        fn, op_name = _APIS[api]
        a, scale_a, b, scale_b, ref = _make_operands(128, k, 512, torch.float8_e4m3fn, b_layout)
        bias_cpu = torch.randn(512, dtype=torch.bfloat16) if bias else None
        a_n, scale_a_n, scale_b_n = _to_neuron_list(a, scale_a, scale_b)
        b_n = b.t().to("neuron").t() if b_layout == "col_major" else b.to("neuron")
        bias_n = bias_cpu.to("neuron") if bias else None
        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        with track_neuron_ops():
            out = fn(a_n, scale_a_n, b_n, scale_b_n, bias=bias_n)
            torch.neuron.synchronize()
            if compile:
                assert get_executed_op_list()["fallback"] == []
            else:
                assert_op_runs_on_neuron(op_name)
        expected = ref + bias_cpu.float() if bias else ref
        rtol, atol = (0, 0) if k == 0 else (1.6e-2, 5e-2)
        torch.testing.assert_close(out.cpu().float(), expected, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("compile", [False, True])
    def test_bias_rounds_once(self, api, compile):
        """The bias is added to the float32 product, so a bfloat16 result is rounded once."""
        fn, _ = _APIS[api]
        a, scale_a, b, scale_b, _ = _make_operands(128, 256, 512, torch.float8_e4m3fn)
        bias = torch.randn(512, dtype=torch.bfloat16).to("neuron")
        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        args = _to_neuron_list(a, scale_a, b, scale_b)
        product = fn(*args, output_dtype=torch.float32)
        out = fn(*args, bias=bias, output_dtype=torch.bfloat16)
        # A rounding of the product to bfloat16 before the bias add makes many elements differ.
        expected = (product + bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0, atol=0)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("compile", [False, True])
    def test_bias_1_by_n(self, api, compile):
        fn, _ = _APIS[api]
        a, scale_a, b, scale_b, ref = _make_operands(128, 256, 512, torch.float8_e4m3fn)
        bias = torch.randn(1, 512, dtype=torch.bfloat16)
        if compile:
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out = fn(*_to_neuron_list(a, scale_a, b, scale_b), bias=bias.to("neuron"))
        torch.testing.assert_close(out.cpu().float(), ref + bias.float(), rtol=1.6e-2, atol=5e-2)


# (M, K, N) of the forward, grad_input, and grad_weight GEMMs of torchao MXFP8 training.
_TORCHAO_MKN = [
    (1024, 1024, 2048),
    (1024, 2048, 1024),
    (2048, 1024, 1024),
    (2048, 1024, 2048),
    (2048, 2048, 1024),
    (4096, 1024, 2048),
    (4096, 2048, 1024),
    (2048, 4096, 1024),
    (256, 512, 1024),
    (256, 1024, 512),
    (1024, 256, 512),
]


class TestScaledMMLayouts:
    """Cover the operand layouts that torchao sends: a [M, K] and b [K, N] column-major."""

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("mkn", _TORCHAO_MKN)
    def test_torchao_shapes(self, api, mkn):
        fn, op_name = _APIS[api]
        a, scale_a, b, scale_b, ref = _make_operands(*mkn, torch.float8_e4m3fn)
        a_n, scale_a_n, scale_b_n = _to_neuron_list(a, scale_a, scale_b)
        with track_neuron_ops():
            out = fn(a_n, scale_a_n, b.t().to("neuron").t(), scale_b_n)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron(op_name)
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    @pytest.mark.parametrize("api", list(_APIS))
    @pytest.mark.parametrize("operand", ["scale_b_transposed", "a_sliced"])
    def test_strided_operands(self, api, operand):
        fn, _ = _APIS[api]
        m, k, n = 128, 256, 512
        a, scale_a, b, scale_b, ref = _make_operands(m, k, n, torch.float8_e4m3fn)
        a_n, scale_a_n, scale_b_n = _to_neuron_list(a, scale_a, scale_b)
        if operand == "scale_b_transposed":
            scale_b_n = scale_b.t().contiguous().to("neuron").t()
        else:
            padded = torch.zeros(m, 2 * k, dtype=torch.uint8)
            padded[:, :k] = a.view(torch.uint8)
            a_n = padded.view(a.dtype).to("neuron")[:, :k]
        assert not (scale_b_n if operand == "scale_b_transposed" else a_n).is_contiguous()
        out = fn(a_n, scale_a_n, b.t().to("neuron").t(), scale_b_n)
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)


class TestScaledMMv1:
    def setup_method(self):
        torch.manual_seed(0)

    @pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    @pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
    def test_eager_dtypes(self, elem_dtype, output_dtype):
        a, scale_a, b, scale_b, ref = _make_operands(128, 256, 512, elem_dtype)
        with track_neuron_ops():
            out = _scaled_mm_v1(*_to_neuron_list(a, scale_a, b, scale_b), output_dtype=output_dtype)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::_scaled_mm")
        assert out.dtype == output_dtype
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    @pytest.mark.parametrize("k", [64, 256])
    def test_eager_out(self, k):
        a, scale_a, b, scale_b, ref = _make_operands(128, k, 512, torch.float8_e4m3fn)
        a_n, scale_a_n, b_n, scale_b_n = _to_neuron_list(a, scale_a, b, scale_b)
        out = torch.empty(128, 512, dtype=torch.bfloat16, device="neuron")
        with track_neuron_ops():
            result = torch._scaled_mm(
                a_n, b_n, scale_a_n, scale_b_n, out_dtype=torch.bfloat16, out=out
            )
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::_scaled_mm.out")
        assert result.data_ptr() == out.data_ptr()
        torch.testing.assert_close(out.cpu().float(), ref, rtol=1.6e-2, atol=5e-2)

    def test_tensorwise_runs_on_neuron(self):
        """A float32 scale goes to the tensorwise decomposition, not to mxfp8_scaled_mm."""
        a = torch.randn(64, 128).to(torch.float8_e4m3fn)
        b = torch.randn(256, 128).to(torch.float8_e4m3fn).t()
        one = torch.ones(())
        expected = torch._scaled_mm(a, b, one, one, out_dtype=torch.bfloat16)
        with track_neuron_ops():
            out = torch._scaled_mm(*_to_neuron_list(a, b, one, one), out_dtype=torch.bfloat16)
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::_scaled_mm")
            assert get_executed_op_list()["fallback"] == []
        torch.testing.assert_close(out.cpu(), expected)

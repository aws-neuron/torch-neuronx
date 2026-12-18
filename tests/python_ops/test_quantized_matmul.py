"""Eager tests for the packed-weight quantized matmuls.

The weights come from the same quantization helpers the upstream test_linalg.py
tests use, so the tolerances track upstream (mean relative error < 0.05 against
the float matmul of the unquantized weight).
"""

import pytest
import torch
from torch.testing._internal.common_quantization import (
    _dynamically_quantize_per_channel,
    _group_quantize_tensor,
    _group_quantize_tensor_symmetric,
)

from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    force_cold_hlo_cache,
    track_neuron_ops,
)
from torch_neuronx import _quantized_matmul as quantized_matmul
from torch_neuronx.neuron_dynamo_backend import decompositions

Q_GROUP = 32
INNER_K_TILES = 2
MKN = [(32, 32, 48), (64, 64, 64), (1, 128, 256), (7, 64, 48)]


def _mean_rel_err(res, ref):
    return ((res.float() - ref.float()).abs() / ref.float().abs().clamp(min=1e-6)).mean().item()


def _int8_weight(n, k, dtype):
    b = torch.rand(n, k, dtype=dtype)
    w, scales, _ = _dynamically_quantize_per_channel(b, -128, 127, torch.int8)
    return b, w, scales


def _int4_weight(k, n, dtype):
    """Weight [K, N] -> (b, uint8 [N, K/2] nibbles, scales_and_zeros [K/Q, N, 2])."""
    b = torch.rand(k, n, dtype=dtype)
    q, sz = _group_quantize_tensor(b, n_bit=4, q_group_size=Q_GROUP)
    # The upstream helper packs only on a non-CPU device. Pack the same way here.
    packed = (q[:, ::2] << 4 | q[:, 1::2]).to(torch.uint8)
    return b, packed, sz


class TestWeightInt8PackMm:
    @pytest.mark.parametrize("m,k,n", MKN)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
    def test_matches_cpu_kernel(self, m, k, n, dtype):
        a = torch.rand(m, k, dtype=dtype)
        b, w, scales = _int8_weight(n, k, dtype)
        expected = torch._weight_int8pack_mm(a, w, scales)
        with track_neuron_ops():
            res = torch._weight_int8pack_mm(a.to("neuron"), w.to("neuron"), scales.to("neuron"))
            assert_op_runs_on_neuron("aten::_weight_int8pack_mm")
        assert res.dtype == dtype and res.shape == (m, n)
        torch.testing.assert_close(res.cpu(), expected, rtol=2e-2, atol=2e-2)
        assert _mean_rel_err(res.cpu(), torch.mm(a, b.t())) < 0.05

    def test_noncontiguous_activation(self):
        """LM-head pattern from upstream: the activation is a strided slice."""
        hidden = torch.rand(4, 32, 64, dtype=torch.bfloat16)
        _, w, scales = _int8_weight(48, 64, torch.bfloat16)
        a_dev = hidden.to("neuron")[:, -1:, :].view(-1, 64)
        assert not a_dev.is_contiguous()
        expected = torch._weight_int8pack_mm(hidden[:, -1:, :].reshape(-1, 64), w, scales)
        with track_neuron_ops():
            res = torch._weight_int8pack_mm(a_dev, w.to("neuron"), scales.to("neuron"))
            assert_op_runs_on_neuron("aten::_weight_int8pack_mm")
        torch.testing.assert_close(res.cpu(), expected, rtol=2e-2, atol=2e-2)


class TestWeightInt4PackMm:
    @pytest.mark.parametrize("m,k,n", MKN)
    def test_pack_shape_matches_meta(self, m, k, n):
        _, packed, _ = _int4_weight(k, n, torch.bfloat16)
        with track_neuron_ops():
            res = torch._convert_weight_to_int4pack(packed.to("neuron"), INNER_K_TILES)
            assert_op_runs_on_neuron("aten::_convert_weight_to_int4pack")
        meta = torch._convert_weight_to_int4pack(packed.to("meta"), INNER_K_TILES)
        assert res.shape == meta.shape and res.dtype == meta.dtype

    @pytest.mark.parametrize("m,k,n", MKN)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
    def test_pack_then_mm(self, m, k, n, dtype):
        a = torch.rand(m, k, dtype=dtype)
        b, packed, sz = _int4_weight(k, n, dtype)
        with track_neuron_ops():
            w_dev = torch._convert_weight_to_int4pack(packed.to("neuron"), INNER_K_TILES)
            res = torch._weight_int4pack_mm(a.to("neuron"), w_dev, Q_GROUP, sz.to("neuron"))
            assert_op_runs_on_neuron("aten::_weight_int4pack_mm")
        assert res.dtype == dtype and res.shape == (m, n)
        # The CPU int4 kernel takes the unpacked int32 nibbles. It dequantizes
        # the same way, so it is the exact oracle for the Neuron result.
        q = torch.stack([packed >> 4, packed & 0xF], dim=-1).reshape(n, k).to(torch.int32)
        w_cpu = torch._convert_weight_to_int4pack_for_cpu(q, INNER_K_TILES)
        expected = torch._weight_int4pack_mm_for_cpu(a, w_cpu, Q_GROUP, sz)
        torch.testing.assert_close(res.cpu(), expected, rtol=2e-2, atol=2e-2)
        assert _mean_rel_err(res.cpu(), torch.mm(a, b)) < 0.05


class TestDynQuantMatmul4Bit:
    @pytest.mark.parametrize("k,n", [(64, 32), (64, 128), (256, 48), (128, 4096)])
    @pytest.mark.parametrize("with_bias", [False, True])
    def test_pack_matches_cpu_kernel(self, k, n, with_bias):
        b = torch.rand(k, n)
        w, sz = _group_quantize_tensor_symmetric(b, n_bit=4, groupsize=Q_GROUP)
        sz = sz.to(torch.bfloat16)
        bias = torch.rand(n) if with_bias else None
        expected = torch._dyn_quant_pack_4bit_weight(w, sz, bias, Q_GROUP, k, n)
        dev = lambda t: None if t is None else t.to("neuron")  # noqa: E731
        with track_neuron_ops():
            res = torch._dyn_quant_pack_4bit_weight(dev(w), dev(sz), dev(bias), Q_GROUP, k, n)
            assert_op_runs_on_neuron("aten::_dyn_quant_pack_4bit_weight")
        assert res.shape == expected.shape and res.dtype == expected.dtype
        assert torch.equal(res.cpu(), expected)

    @pytest.mark.parametrize("m,k,n", [(1, 64, 4096), (32, 128, 4096), (7, 64, 48)])
    @pytest.mark.parametrize("with_bias", [False, True])
    def test_pack_then_matmul(self, m, k, n, with_bias):
        a = torch.rand(m, k)
        b = torch.rand(k, n)
        w, sz = _group_quantize_tensor_symmetric(b, n_bit=4, groupsize=Q_GROUP)
        sz = sz.to(torch.bfloat16)
        bias = torch.rand(n) if with_bias else None
        dev = lambda t: None if t is None else t.to("neuron")  # noqa: E731
        with track_neuron_ops():
            packed = torch._dyn_quant_pack_4bit_weight(dev(w), dev(sz), dev(bias), Q_GROUP, k, n)
            res = torch._dyn_quant_matmul_4bit(a.to("neuron"), packed, Q_GROUP, k, n)
            assert_op_runs_on_neuron("aten::_dyn_quant_matmul_4bit")
        assert res.dtype == a.dtype and res.shape == (m, n)
        ref = torch.mm(a, b) + (bias if with_bias else 0)
        assert _mean_rel_err(res.cpu(), ref) < 0.05
        rel = (res.cpu() - ref).abs() / ref.abs().clamp(min=torch.finfo(ref.dtype).eps)
        assert bool((rel < 0.06).all())

    def test_channelwise_bf16(self):
        """block_size == in_features permits a bf16 activation and float scales."""
        m, k, n = 8, 64, 96
        a = torch.rand(m, k, dtype=torch.bfloat16)
        b = torch.rand(k, n)
        w, sz = _group_quantize_tensor_symmetric(b, n_bit=4, groupsize=k)
        with track_neuron_ops():
            packed = torch._dyn_quant_pack_4bit_weight(
                w.to("neuron"), sz.to("neuron"), None, k, k, n
            )
            res = torch._dyn_quant_matmul_4bit(a.to("neuron"), packed, k, k, n)
            assert_op_runs_on_neuron("aten::_dyn_quant_matmul_4bit")
        assert res.dtype == torch.bfloat16
        assert _mean_rel_err(res.cpu(), torch.mm(a.float(), b)) < 0.05


def _rand_i8(*shape):
    return torch.randint(-8, 8, shape, dtype=torch.int8)


def _rand_u8(*shape):
    return torch.randint(0, 256, shape, dtype=torch.uint8)


def _dyn_packed(k=32, n=16, bias=False):
    w = _rand_u8(n * k // 2)
    sz = torch.rand(n, k // Q_GROUP)
    b = torch.rand(n) if bias else None
    return torch._dyn_quant_pack_4bit_weight(w, sz, b, Q_GROUP, k, n)


# (op, args builder, expected message regex). The messages follow the CPU kernels
# where CPU implements the op, otherwise torch/_meta_registrations.py. Without the
# checks, Neuron returned a plausible wrong result or raised a raw reshape error.
INVALID_INPUTS = {
    "int8mm_scales_wrong_size": (
        torch._weight_int8pack_mm,
        lambda: (torch.rand(4, 8), _rand_i8(6, 8), torch.rand(1)),
        r"expect scales to be 1d tensor with size 6",
    ),
    "int8mm_scales_2d": (
        torch._weight_int8pack_mm,
        lambda: (torch.rand(4, 8), _rand_i8(6, 8), torch.rand(6, 1)),
        r"expect scales to be 1d tensor with size 6",
    ),
    "int8mm_weight_not_int8": (
        torch._weight_int8pack_mm,
        lambda: (torch.rand(4, 8), torch.rand(6, 8), torch.rand(6)),
        r"expect B to be int8 tensor",
    ),
    "int8mm_k_mismatch": (
        torch._weight_int8pack_mm,
        lambda: (torch.rand(4, 8), _rand_i8(6, 16), torch.rand(6)),
        r"expect B\.size\(1\) == 8",
    ),
    "int8mm_x_not_2d": (
        torch._weight_int8pack_mm,
        lambda: (torch.rand(2, 4, 8), _rand_i8(6, 8), torch.rand(6)),
        r"expect A to be 2D tensor",
    ),
    "int8mm_x_not_float": (
        torch._weight_int8pack_mm,
        lambda: (torch.randint(0, 3, (4, 8), dtype=torch.int32), _rand_i8(6, 8), torch.rand(6)),
        r"expect A to be either 32-bit or 16-bit float tensor",
    ),
    "int4pack_weight_not_uint8": (
        torch._convert_weight_to_int4pack,
        lambda: (torch.randint(0, 9, (16, 32), dtype=torch.int32), INNER_K_TILES),
        r"expected w to be uint8, got torch\.int32",
    ),
    "int4pack_n_not_multiple_of_8": (
        torch._convert_weight_to_int4pack,
        lambda: (_rand_u8(12, 16), INNER_K_TILES),
        r"expect N = w\.size\(0\) to be a multiple of 8, got 12",
    ),
    "int4pack_bad_inner_k_tiles": (
        torch._convert_weight_to_int4pack,
        lambda: (_rand_u8(16, 16), 3),
        r"expect inner_k_tiles to be 2, 4, or 8, got 3",
    ),
    "int4mm_weight_not_4d": (
        torch._weight_int4pack_mm,
        lambda: (torch.rand(4, 32), _rand_u8(16, 16), Q_GROUP, torch.rand(1, 16, 2)),
        r"w must be a 4D tensor",
    ),
    "int4mm_scales_wrong_n": (
        torch._weight_int4pack_mm,
        lambda: (
            torch.rand(4, 32),
            torch.randint(0, 9, (2, 1, 32, 1), dtype=torch.int32),
            Q_GROUP,
            torch.rand(1, 8, 2),
        ),
        r"expect q_scale_and_zeros to have shape \[1, 16, 2\]",
    ),
    "dyn_pack_weight_not_uint8": (
        torch._dyn_quant_pack_4bit_weight,
        lambda: (torch.rand(256), torch.rand(16, 1), None, Q_GROUP, 32, 16),
        r"expect weight to be kByte",
    ),
    "dyn_pack_scales_wrong_size": (
        torch._dyn_quant_pack_4bit_weight,
        lambda: (_rand_u8(256), torch.rand(8, 1), None, Q_GROUP, 32, 16),
        r"expect scales_zeros to have .* 16 elements, got 8",
    ),
    "dyn_mm_input_f16": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32).half(), _dyn_packed(), Q_GROUP, 32, 16),
        r"expect input to be float32 or bfloat16 tensor",
    ),
    "dyn_mm_k_mismatch": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 16), _dyn_packed(), Q_GROUP, 32, 16),
        r"expect input\.size\(1\) == in_features = 32, got 16",
    ),
    "dyn_mm_block_size_zero": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32), _dyn_packed(), 0, 32, 16),
        r"expect in_features = 32 to be a multiple of block_size = 0",
    ),
    "dyn_mm_k_not_multiple_of_block_size": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32), _dyn_packed(), 24, 32, 16),
        r"expect in_features = 32 to be a multiple of block_size = 24",
    ),
    "dyn_mm_packed_wrong_size": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32), _dyn_packed()[:100], Q_GROUP, 32, 16),
        # With KleidiAI, the CPU pack in _dyn_packed has the KleidiAI layout.
        r"expect packed_weights to be 1D with 448 elements \(the KleidiAI layout\)"
        if torch.backends.kleidiai.is_available()
        else r"expect packed_weights to be 1D with 272 elements \(288 with bias\)",
    ),
    "dyn_mm_kleidiai_wrong_size": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32), _rand_u8(272), Q_GROUP, 32, 16),
        r"expect packed_weights to be 1D with 448 elements \(the KleidiAI layout\)",
    ),
    "dyn_mm_packed_int32": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 32), torch.zeros(448, dtype=torch.int32), Q_GROUP, 32, 16),
        r"expect packed_weights to be float32, or uint8 in the KleidiAI layout",
    ),
    "dyn_mm_kleidiai_block_size": (
        torch._dyn_quant_matmul_4bit,
        lambda: (torch.rand(4, 64), _rand_u8(512), 16, 64, 16),
        r"Group size should be multiple of 32, in_features \[64\]. Provided 16",
    ),
}

# (n, k, block_size, scale dtype, with bias). K = 4096 and block_size = 128 is a common
# LLM linear layer shape.
_KLEIDIAI_CASES = [
    (13, 96, 32, torch.bfloat16, True),
    (13, 40, 40, torch.float32, True),
    (13, 4096, 128, torch.bfloat16, False),
]


def _fixed_dyn_inputs(n, k, block_size, scale_dtype, with_bias):
    """Fixed dyn_quant pack inputs."""
    w = (torch.arange(n * k // 2) * 37 % 256).to(torch.uint8)
    sz = ((torch.arange(n * k // block_size) % 7 + 1) * 0.01).reshape(n, -1).to(scale_dtype)
    bias = torch.arange(n, dtype=torch.float32) * 0.5 - 2 if with_bias else None
    return w, sz, bias


def _dyn_reference_weight(w, sz, block_size, n, k):
    """The weight that a dyn_quant pack holds: (q - 8) * scale, even k in the low nibble."""
    q = torch.stack([w & 0xF, w >> 4], dim=-1).reshape(n, k).to(torch.float32) - 8
    return (q.reshape(n, -1, block_size) * sz.float().reshape(n, -1, 1)).reshape(n, k)


_DECOMPOSITIONS = {
    torch._weight_int8pack_mm: decompositions._weight_int8pack_mm_decomposition,
    torch._convert_weight_to_int4pack: decompositions._convert_weight_to_int4pack_decomposition,
    torch._weight_int4pack_mm: decompositions._weight_int4pack_mm_decomposition,
    torch._dyn_quant_pack_4bit_weight: decompositions._dyn_quant_pack_4bit_weight_decomposition,
    torch._dyn_quant_matmul_4bit: decompositions._dyn_quant_matmul_4bit_decomposition,
}


def _to_neuron(args):
    return tuple(a.to("neuron") if isinstance(a, torch.Tensor) else a for a in args)


class TestInputValidation:
    @pytest.mark.parametrize("case", list(INVALID_INPUTS))
    def test_eager_rejects_like_cpu(self, case):
        """Neuron raises where CPU (or the meta kernel) raises, instead of
        returning a wrong result."""
        op, make_args, msg = INVALID_INPUTS[case]
        with pytest.raises(RuntimeError, match=msg):
            op(*_to_neuron(make_args()))

    @pytest.mark.parametrize("case", list(INVALID_INPUTS))
    def test_decomposition_rejects(self, case):
        """The torch.compile decomposition runs the same checks."""
        op, make_args, msg = INVALID_INPUTS[case]
        with pytest.raises(RuntimeError, match=msg):
            _DECOMPOSITIONS[op](*make_args())


class TestKleidiAILayout:
    @pytest.mark.parametrize("n,k,block_size,scale_dtype,with_bias", _KLEIDIAI_CASES)
    def test_pack_matches_cpu_math(self, monkeypatch, n, k, block_size, scale_dtype, with_bias):
        """With KleidiAI, the Neuron pack gives the same bytes as the same math on CPU
        tensors, so the device runs the math as written. The test forces KleidiAI, so it
        runs on any host. test_pack_matches_cpu_kleidiai_kernel compares the bytes with the
        CPU kernel on a KleidiAI host."""
        force_cold_hlo_cache(monkeypatch)
        monkeypatch.setattr(torch.backends.kleidiai, "is_available", lambda: True)
        w, sz, bias = _fixed_dyn_inputs(n, k, block_size, scale_dtype, with_bias)
        dev = lambda t: None if t is None else t.to("neuron")  # noqa: E731
        with track_neuron_ops():
            packed = torch._dyn_quant_pack_4bit_weight(dev(w), dev(sz), dev(bias), block_size, k, n)
            assert_op_runs_on_neuron("aten::_dyn_quant_pack_4bit_weight")
        expected = quantized_matmul.dyn_quant_pack_4bit_weight(w, sz, bias, block_size, k, n)
        assert packed.dtype == expected.dtype == torch.uint8
        assert torch.equal(packed.cpu(), expected)
        a = torch.rand(5, k)
        res = torch._dyn_quant_matmul_4bit(a.to("neuron"), packed, block_size, k, n)
        ref = a @ _dyn_reference_weight(w, sz, block_size, n, k).t() + (0 if bias is None else bias)
        torch.testing.assert_close(res.cpu(), ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.skipif(
        not torch.backends.kleidiai.is_available(), reason="needs the CPU KleidiAI kernels"
    )
    @pytest.mark.parametrize("n,k,block_size,scale_dtype,with_bias", _KLEIDIAI_CASES)
    def test_pack_matches_cpu_kleidiai_kernel(self, n, k, block_size, scale_dtype, with_bias):
        """On a KleidiAI host, the Neuron pack gives the bytes of the CPU kernel."""
        w, sz, bias = _fixed_dyn_inputs(n, k, block_size, scale_dtype, with_bias)
        dev = lambda t: None if t is None else t.to("neuron")  # noqa: E731
        with track_neuron_ops():
            packed = torch._dyn_quant_pack_4bit_weight(dev(w), dev(sz), dev(bias), block_size, k, n)
            assert_op_runs_on_neuron("aten::_dyn_quant_pack_4bit_weight")
        expected = torch._dyn_quant_pack_4bit_weight(w, sz, bias, block_size, k, n)
        assert packed.dtype == expected.dtype == torch.uint8
        assert torch.equal(packed.cpu(), expected)

    def test_float64_channelwise_scales_use_float32_layout(self, monkeypatch):
        """Float64 channelwise scales select the float32 layout, as on CPU. Eager converts
        the scales to float32 before the lowering. The test forces KleidiAI, so it runs on
        any host."""
        force_cold_hlo_cache(monkeypatch)
        monkeypatch.setattr(torch.backends.kleidiai, "is_available", lambda: True)
        n, k = 13, 40
        w, sz, bias = _fixed_dyn_inputs(n, k, k, torch.float64, True)
        with track_neuron_ops():
            packed = torch._dyn_quant_pack_4bit_weight(
                w.to("neuron"), sz.to("neuron"), bias.to("neuron"), k, k, n
            )
            assert_op_runs_on_neuron("aten::_dyn_quant_pack_4bit_weight")
        expected = torch._dyn_quant_pack_4bit_weight(w, sz, bias, k, k, n)
        assert packed.dtype == expected.dtype == torch.float32
        assert torch.equal(packed.cpu(), expected)
        a = torch.rand(5, k)
        res = torch._dyn_quant_matmul_4bit(a.to("neuron"), packed, k, k, n)
        ref = a @ _dyn_reference_weight(w, sz, k, n, k).t() + bias
        torch.testing.assert_close(res.cpu(), ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("n,k,block_size,scale_dtype,with_bias", _KLEIDIAI_CASES)
    def test_cpu_pack_then_neuron_matmul(self, n, k, block_size, scale_dtype, with_bias):
        """A CPU pack works on Neuron: the KleidiAI layout on an aarch64 host, the
        float32 layout on other hosts."""
        w, sz, bias = _fixed_dyn_inputs(n, k, block_size, scale_dtype, with_bias)
        packed = torch._dyn_quant_pack_4bit_weight(w, sz, bias, block_size, k, n)
        a = torch.rand(5, k)
        with track_neuron_ops():
            res = torch._dyn_quant_matmul_4bit(
                a.to("neuron"), packed.to("neuron"), block_size, k, n
            )
            assert_op_runs_on_neuron("aten::_dyn_quant_matmul_4bit")
        ref = a @ _dyn_reference_weight(w, sz, block_size, n, k).t() + (0 if bias is None else bias)
        torch.testing.assert_close(res.cpu(), ref, rtol=2e-2, atol=2e-2)

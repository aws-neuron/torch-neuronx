import pytest
import torch
import torch.nn.functional as f

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops

UNARY_OPS_LIST = [
    torch.log,
    torch.log2,
    torch.log10,
    torch.log1p,
    torch.sigmoid,
    torch.sin,
    torch.cos,
    torch.exp,
    torch.abs,
    f.silu,
    torch.ceil,
    torch.floor,
    torch.trunc,
    torch.sqrt,
    torch.rsqrt,
    torch.logical_not,
    torch.erf,
    torch.erfinv,
]
UNARY_OPS_OUT_LIST = [
    torch.log,
    torch.log2,
    torch.log10,
    torch.log1p,
    torch.sigmoid,
    torch.sin,
    torch.cos,
    torch.exp,
    torch.abs,
    torch.ceil,
    torch.floor,
    torch.trunc,
    torch.sqrt,
    torch.rsqrt,
    torch.logical_not,
    torch.erf,
    torch.erfinv,
]
UNARY_INPLACE_OPS_LIST = [
    "log_",
    "log2_",
    "log10_",
    "log1p_",
    "sigmoid_",
    "sin_",
    "cos_",
    "exp_",
    "abs_",
    "ceil_",
    "floor_",
    "trunc_",
    "logical_not_",
]

# TODO;Find a better way to register xfail cases for individual operators
UNARY_ZERO_XFAIL_LIST = {
    torch.rsqrt: pytest.param(
        torch.rsqrt,
        marks=pytest.mark.xfail(reason="Neuron return nan while CPU returns inf"),
    ),
}
UNARY_SPECIAL_VALUE_XFAIL_LIST = {
    torch.ceil: pytest.param(
        torch.ceil,
        marks=pytest.mark.xfail(reason="-2.1475e+09 is returned when input is inf, -inf or nan"),
    ),
    torch.floor: pytest.param(
        torch.floor,
        marks=pytest.mark.xfail(reason="-2.1475e+09 is returned when input is inf, -inf or nan"),
    ),
    torch.trunc: pytest.param(
        torch.trunc,
        marks=pytest.mark.xfail(reason="-2.1475e+09 is returned when input is inf, -inf or nan"),
    ),
}
DTYPES = [torch.float32, torch.float16, torch.int32, torch.int64]
UNSUPPORTED_OP_DTYPE_LIST = [(f.silu, torch.int32), (f.silu, torch.int64)]

UNARY_DTYPE_LIST = {
    "default": [torch.float32, torch.float16],
    torch.logical_not: [torch.bool],  # logical_not returns bool unless specified otherwise
}

# Unary and activation pointwise ops enabled through the Torch-MLIR passthrough
# registrations. These need op-specific inputs, so they do not fit UNARY_OPS_LIST:
# logit needs a (0, 1) domain. The upstream OpInfo suite covers dtypes, out=, and
# non-contiguity. This list only guards that each op routes through the trace/lower
# path and does not fall back to CPU. The binary ops (rsub, ldexp) and the isposinf
# predicate live in their family test files (test_sub, test_ldexp, test_isposinf).
_unit = torch.rand(8) * 0.8 + 0.1  # (0, 1) domain for logit
POINTWISE_OPS = [
    ("aten::celu", lambda x: torch.ops.aten.celu(x), torch.randn(8)),
    ("aten::leaky_relu", lambda x: torch.ops.aten.leaky_relu(x), torch.randn(8)),
    ("aten::round", lambda x: torch.ops.aten.round(x), torch.randn(8)),
    ("aten::frac", lambda x: torch.ops.aten.frac(x), torch.randn(8)),
    ("aten::hardsigmoid", lambda x: torch.ops.aten.hardsigmoid(x), torch.randn(8)),
    ("aten::logit", lambda x: torch.ops.aten.logit(x), _unit),
    ("aten::exp2", lambda x: torch.ops.aten.exp2(x), torch.randn(8)),
    ("aten::special_i1e", lambda x: torch.ops.aten.special_i1e(x), torch.randn(8)),
    ("aten::elu", lambda x: torch.ops.aten.elu(x), torch.randn(8)),
    ("aten::hardtanh", lambda x: torch.ops.aten.hardtanh(x), torch.randn(8)),
    ("aten::hardshrink", lambda x: torch.ops.aten.hardshrink(x), torch.randn(8)),
    ("aten::hardswish", lambda x: torch.ops.aten.hardswish(x), torch.randn(8)),
    ("aten::mish", lambda x: torch.ops.aten.mish(x), torch.randn(8)),
]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestUnaryElementwiseOp:
    @pytest.fixture
    def device(self):
        """Get the neuron device."""
        return torch.device("neuron")

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    @pytest.mark.parametrize("variant", ["default", "out", "inplace"])
    def test_gelu_low_precision_opmath(self, dtype, approximate, variant, device):
        # CPU GELU uses float32 math before it rounds the low precision output.
        x = torch.arange(-2, 2.125, 0.125, dtype=torch.float32).to(dtype)
        expected = f.gelu(x, approximate=approximate)
        x_neuron = x.to(device)
        with track_neuron_ops():
            if variant == "out":
                out = torch.empty_like(x_neuron)
                result = torch.ops.aten.gelu.out(x_neuron, approximate=approximate, out=out)
                assert result is out
            elif variant == "inplace":
                result = torch.ops.aten.gelu_.default(x_neuron, approximate=approximate)
                assert result is x_neuron
            else:
                result = f.gelu(x_neuron, approximate=approximate)
            assert_op_runs_on_neuron("aten::gelu")
            assert not torch_neuronx.get_fallback_ops()
        assert result.dtype == dtype
        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    @staticmethod
    def _run_gelu_backward(grad, x, approximate, variant):
        if variant == "grad_input":
            out = torch.empty_like(x)
            result = torch.ops.aten.gelu_backward.grad_input(
                grad, x, approximate=approximate, grad_input=out
            )
            assert result is out
            return result
        if variant == "autograd":
            x = x.detach().requires_grad_()
            f.gelu(x, approximate=approximate).backward(grad)
            return x.grad
        return torch.ops.aten.gelu_backward(grad, x, approximate=approximate)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    @pytest.mark.parametrize("variant", ["default", "grad_input", "autograd"])
    def test_gelu_backward_opmath(self, dtype, approximate, variant, device):
        x = torch.cat([torch.linspace(-10, 10, 1601), torch.tensor([0.0, -0.0, 1e4, -1e4])])
        x = x.to(dtype)
        grad = torch.linspace(-2, 2, x.numel()).to(dtype)
        expected = torch.ops.aten.gelu_backward(grad, x, approximate=approximate)
        with track_neuron_ops():
            result = self._run_gelu_backward(grad.to(device), x.to(device), approximate, variant)
            assert_op_runs_on_neuron("aten::gelu_backward")
            assert not torch_neuronx.get_fallback_ops()
        assert result.dtype == dtype
        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize(
        "dtype,low,rtol,atol",
        [
            (torch.float32, -6.0, 1e-4, 0.0),
            (torch.bfloat16, -6.0, 1.6e-2, 0.0),
            # float16 holds these gradients as subnormals with a 6e-8 step.
            (torch.float16, -5.0, 2e-3, 6e-8),
        ],
    )
    @pytest.mark.parametrize("variant", ["default", "autograd"])
    def test_gelu_backward_tanh_negative_tail(self, dtype, low, rtol, atol, variant, device):
        # tanh(u) rounds to -1 here, so 1 + tanh(u) cancels without the sigmoid form.
        x = torch.linspace(low, -3, 769).to(dtype)
        grad = torch.ones_like(x)
        expected = torch.ops.aten.gelu_backward(grad.double(), x.double(), approximate="tanh")
        with track_neuron_ops():
            result = self._run_gelu_backward(grad.to(device), x.to(device), "tanh", variant)
            assert_op_runs_on_neuron("aten::gelu_backward")
        assert bool((result.cpu() != 0).all())
        torch.testing.assert_close(result.cpu(), expected.to(dtype), rtol=rtol, atol=atol)

    @pytest.mark.parametrize(
        "shape,transpose",
        [
            ((), False),
            ((0,), False),
            ((1,), False),
            ((7, 19), False),
            ((7, 19), True),
            ((2, 3, 4, 5), False),
            ((2, 3, 4, 5), True),
        ],
    )
    def test_gelu_backward_tanh_shapes(self, shape, transpose, device):
        x = torch.randn(shape) * 4
        grad = torch.randn(shape)
        if transpose:
            x, grad = x.transpose(0, 1), grad.transpose(0, 1)
        expected = torch.ops.aten.gelu_backward(grad, x, approximate="tanh")
        with track_neuron_ops():
            result = torch.ops.aten.gelu_backward(grad.to(device), x.to(device), approximate="tanh")
            if x.numel():
                assert_op_runs_on_neuron("aten::gelu_backward")
        assert result.shape == expected.shape
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_gelu_backward_tanh_edge_values(self, dtype, device):
        big = 6e4 if dtype == torch.float16 else 1e30
        x = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), 0.0, -0.0, big, -big], dtype=dtype
        )
        grad = torch.ones_like(x)
        expected = torch.ops.aten.gelu_backward(grad, x, approximate="tanh")
        with track_neuron_ops():
            result = torch.ops.aten.gelu_backward(grad.to(device), x.to(device), approximate="tanh")
            assert_op_runs_on_neuron("aten::gelu_backward")
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_runs_on_neuron(self, op, device):
        """Test unary operator runs on Neuron"""
        with track_neuron_ops():
            input_tensor = torch.tensor([0.0, 1.57, 3.14, -2.27, -4], device=device)
            result = op(input_tensor)
            assert result.device.type == "neuron"
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

    @pytest.mark.parametrize("op_name, fn, x", POINTWISE_OPS, ids=[o[0] for o in POINTWISE_OPS])
    def test_pointwise_runs_on_neuron(self, op_name, fn, x, device):
        """Test each passthrough pointwise op routes to Neuron, not CPU."""
        with track_neuron_ops():
            fn(x.to(device))
            torch.neuron.synchronize()
        assert_op_runs_on_neuron(op_name)

    @pytest.mark.parametrize("op_name", UNARY_INPLACE_OPS_LIST)
    def test_unary_inplace_runs_on_neuron(self, op_name, device):
        """Test unary inplace operator runs on Neuron"""
        with track_neuron_ops():
            input_tensor = torch.tensor([0.0, 1.57, 3.14, -2.27, -4], device=device)
            original_data_ptr = input_tensor.data_ptr()
            result = getattr(input_tensor, op_name)()
            assert result is input_tensor
            assert result.data_ptr() == original_data_ptr
            assert input_tensor.device.type == "neuron"
            # In-place ops are tracked as regular ops without underscore
            assert_op_runs_on_neuron(op_name.strip("_"))

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_basic(self, op):
        """Test unary operator with 1D tensor"""
        with track_neuron_ops():
            input_tensor = torch.tensor([2.0, 3.0, 4.0, 5.0])
            input_tensor_device = input_tensor.to("neuron")

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        torch.testing.assert_close(
            result.cpu(),
            expected,
            rtol=1e-4,
            atol=1e-3,
            equal_nan=True,
        )

    @pytest.mark.parametrize("op", UNARY_OPS_OUT_LIST)
    def test_unary_out(self, op):
        """Test unary operator with preallocated out"""
        with track_neuron_ops():
            input_tensor = torch.tensor([2.0, 3.0, 4.0, 5.0])
            expected = torch.empty_like(input_tensor)

            input_tensor_device = input_tensor.to("neuron")
            output = torch.empty_like(input_tensor_device)

            op(input_tensor, out=expected)
            op(input_tensor_device, out=output)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        torch.testing.assert_close(
            output.cpu(),
            expected,
            rtol=1e-4,
            atol=1e-3,
            equal_nan=True,
        )

    @pytest.mark.parametrize("op_name", UNARY_INPLACE_OPS_LIST)
    def test_unary_inplace(self, op_name):
        """Test unary inplace operator"""
        with track_neuron_ops():
            input_tensor = torch.tensor([2.0, 3.0, 4.0, 5.0])

            input_tensor_device = input_tensor.to("neuron")

            getattr(input_tensor, op_name)()
            getattr(input_tensor_device, op_name)()
            assert_op_runs_on_neuron(op_name.strip("_"))

        torch.testing.assert_close(
            input_tensor_device.cpu(),
            input_tensor,
            rtol=1e-4,
            atol=1e-3,
        )

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_2d(self, op):
        """Test unary operator with 2D tensor"""
        with track_neuron_ops():
            input_tensor = torch.randn(3, 3)
            input_tensor_device = input_tensor.to("neuron")

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        torch.testing.assert_close(
            result.cpu(),
            expected,
            rtol=1e-4,
            atol=1e-3,
            equal_nan=True,
        )

    @pytest.mark.parametrize(
        "op,dtype",
        [
            (op, dtype)
            for op in UNARY_OPS_LIST
            for dtype in DTYPES
            if (op, dtype) not in UNSUPPORTED_OP_DTYPE_LIST
        ],
    )
    def test_unary_different_dtypes(self, op, dtype, device):
        """Test unary operator with different data types."""
        dtypes = UNARY_DTYPE_LIST.get(op, UNARY_DTYPE_LIST["default"])
        for dtype in dtypes:
            input_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=dtype)
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        assert result.device.type == "neuron"
        assert result.dtype == expected.dtype
        torch.testing.assert_close(
            result.cpu(),
            expected,
            rtol=1e-4,
            atol=1e-3,
            equal_nan=True,
        )

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_large(self, op, device):
        """Test unary operator on larger tensor."""
        with track_neuron_ops():
            input_tensor = torch.randn(100, 100)
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-3, equal_nan=True)

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_empty(self, op, device):
        """Test unary operator on empty tensor."""
        with track_neuron_ops():
            input_tensor = torch.tensor([])
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize(
        "op", [UNARY_SPECIAL_VALUE_XFAIL_LIST.get(op, op) for op in UNARY_OPS_LIST]
    )
    def test_unary_special_values(self, op, device):
        """Test unary operator with special values."""
        with track_neuron_ops():
            input_tensor = torch.tensor([float("inf"), float("-inf"), float("nan")])
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            # Handle parametrized ops that might be wrapped in pytest.param
            op_name = op.__name__ if hasattr(op, "__name__") else op.values[0].__name__
            assert_op_runs_on_neuron(f"aten::{op_name}")

        # Check that the operation doesn't crash with special values
        # For specific behavior, we'd need to check each operation individually
        assert result.device.type == "neuron"

        # Check that NaN inputs produce NaN outputs
        # This is a common behavior for most operations
        if torch.isnan(expected[2]):
            assert torch.isnan(result.cpu()[2])

    @pytest.mark.parametrize("op", UNARY_OPS_LIST)
    def test_unary_nd(self, op, device):
        """Test unary operator on tensors with different dimensions."""
        test_shapes = [
            (10,),  # 1D
            (5, 5),  # 2D
            (3, 4, 5),  # 3D
            (2, 3, 4, 5),  # 4D
        ]

        with track_neuron_ops():
            for shape in test_shapes:
                input_tensor = torch.randn(shape)
                input_tensor_device = input_tensor.to(device)

                result = op(input_tensor_device)
                expected = op(input_tensor)

                assert result.device.type == "neuron"
                assert result.shape == shape
                torch.testing.assert_close(
                    result.cpu(), expected, rtol=1e-4, atol=1e-3, equal_nan=True
                )
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

    @pytest.mark.parametrize("op_name", UNARY_INPLACE_OPS_LIST)
    def test_unary_inplace_data_ptr(self, op_name, device):
        """Test that in-place operations preserve the data pointer."""
        with track_neuron_ops():
            input_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
            input_tensor_device = input_tensor.to(device)
            original_data_ptr = input_tensor_device.data_ptr()

            result = getattr(input_tensor_device, op_name)()
            assert_op_runs_on_neuron(op_name.strip("_"))

        # Check that operation was in-place
        assert result is input_tensor_device
        assert result.data_ptr() == original_data_ptr

    @pytest.mark.parametrize("op", [UNARY_ZERO_XFAIL_LIST.get(op, op) for op in UNARY_OPS_LIST])
    def test_unary_zero(self, op, device):
        """Test unary operator with zero input."""
        with track_neuron_ops():
            input_tensor = torch.tensor([0.0])
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-3, equal_nan=True)

    def test_floor_large_float_values(self, device):
        """Test floor with float32 values outside int32 range.

        Regression test for neuronx-cc stablehlo.floor bug where values
        outside int32 range get clamped to ±2.1475e+09. The workaround
        bypasses floor for |x| >= 2^23 (where floats are already integers).
        """
        with track_neuron_ops():
            input_cpu = torch.tensor([2.5e9, -2.5e9, 1e10, -1e10, 8388608.0, -8388608.0])
            input_neuron = input_cpu.to(device)

            result = torch.floor(input_neuron)
            assert_op_runs_on_neuron("aten::floor")

        expected = torch.floor(input_cpu)
        torch.testing.assert_close(result.cpu(), expected)

    # Specific tests for torch.exp
    def test_exp_specific(self, device):
        """Test specific properties of exponential function."""
        with track_neuron_ops():
            # Test e^0 = 1
            input_tensor = torch.tensor([0.0])
            input_tensor_device = input_tensor.to(device)
            result = torch.exp(input_tensor_device)
            assert abs(result.cpu().item() - 1.0) < 1e-3

            # Test e^1 ≈ 2.718281828459045
            input_tensor = torch.tensor([1.0])
            input_tensor_device = input_tensor.to(device)
            result = torch.exp(input_tensor_device)
            assert abs(result.cpu().item() - 2.718281828459045) < 1e-3

            # Test that exp is always positive for finite inputs
            input_tensor = torch.randn(10)
            input_tensor_device = input_tensor.to(device)
            result = torch.exp(input_tensor_device)
            assert torch.all(result.cpu() > 0)
            assert_op_runs_on_neuron("aten::exp")

    # Specific tests for torch.abs
    def test_abs_specific(self, device):
        """Test specific properties of absolute value function."""
        with track_neuron_ops():
            # Test abs(-x) = abs(x)
            input_tensor = torch.randn(10)
            input_tensor_device = input_tensor.to(device)
            result_pos = torch.abs(input_tensor_device)
            result_neg = torch.abs(-input_tensor_device)
            torch.testing.assert_close(result_pos.cpu(), result_neg.cpu(), rtol=1e-4, atol=1e-3)

            # Test abs clears the sign bit of zero: abs(-0.0) must be +0.0.
            # A plain `== 0.0` check can't detect this (-0.0 == 0.0 is True),
            # so assert on the sign bit directly.
            input_tensor = torch.tensor([0.0, -0.0])
            input_tensor_device = input_tensor.to(device)
            result = torch.abs(input_tensor_device).cpu()
            assert not torch.signbit(result).any(), result

            # Test abs with mixed positive and negative values
            input_tensor = torch.tensor([-5.0, -3.0, 0.0, 3.0, 5.0])
            input_tensor_device = input_tensor.to(device)
            result = torch.abs(input_tensor_device)
            expected = torch.tensor([5.0, 3.0, 0.0, 3.0, 5.0])
            torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-3)
            assert_op_runs_on_neuron("aten::abs")

    @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_abs_fp8_every_value(self, dtype, device):
        """Test that fp8 abs matches CPU for every finite fp8 value."""
        x = torch.arange(256, dtype=torch.int16).to(torch.uint8).view(dtype)
        x = x[torch.isfinite(x.float())]
        with track_neuron_ops():
            result = torch.abs(x.to(device))
            assert_op_runs_on_neuron("aten::abs")
        assert result.dtype == dtype
        assert torch.equal(result.cpu().float(), torch.abs(x).float())

    def test_silu_inplace_module(self, device):
        """Test torch.nn.functional.silu module with inplace=True."""
        with track_neuron_ops():
            input_tensor = torch.randn(4, 5)
            neuron_input = input_tensor.to(device)

            # Create inplace Silu module
            result = f.silu(neuron_input, inplace=True).to(device)

            # Apply module
            original_data_ptr = neuron_input.data_ptr()

            # Verify it was in-place
            assert result is neuron_input
            assert result.data_ptr() == original_data_ptr
            assert_op_runs_on_neuron("aten::silu")

        # Compare with non-in-place operation
        expected = f.silu(input_tensor)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-3)

    # Specific tests for torch.silu
    def test_silu_specific(self, device):
        """Test specific properties of SiLU function."""
        with track_neuron_ops():
            # Test silu(0) = 0
            input_tensor = torch.tensor([0.0])
            input_tensor_device = input_tensor.to(device)
            result = f.silu(input_tensor_device)
            assert result.cpu().item() == 0.0

            # Test silu is equivalent to x * sigmoid(x)
            input_tensor = torch.randn(10)
            input_tensor_device = input_tensor.to(device)
            result = f.silu(input_tensor_device)

            # Calculate x * sigmoid(x) manually
            sigmoid_x = torch.sigmoid(input_tensor_device)
            manual_silu = input_tensor_device * sigmoid_x

            # Both should give the same result
            torch.testing.assert_close(result.cpu(), manual_silu.cpu(), rtol=1e-4, atol=1e-3)

            # Test silu with f.silu
            result2 = f.silu(input_tensor_device)
            torch.testing.assert_close(result.cpu(), result2.cpu(), rtol=1e-4, atol=1e-3)
            assert_op_runs_on_neuron("aten::silu")

    @pytest.mark.parametrize("op", [torch.erf, torch.erfinv])
    @pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
    def test_erf_non_float_input(self, op, dtype, device):
        """Test erf/erfinv with non-float dtype inputs (should cast to float internally)."""
        with track_neuron_ops():
            if dtype == torch.bool:
                input_tensor = torch.tensor(
                    [[True, False, True], [False, True, False]], dtype=torch.bool
                )
            else:
                input_tensor = torch.tensor([0, 1, -1], dtype=dtype)
            input_tensor_device = input_tensor.to(device)

            result = op(input_tensor_device)
            expected = op(input_tensor)
            assert_op_runs_on_neuron(f"aten::{op.__name__}")

        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-4, atol=1e-3, equal_nan=True)

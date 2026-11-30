import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops

TEST_CONFIGS = [
    # Test bias
    pytest.param(
        {
            "in_channels": 3,
            "out_channels": 2,
            "kernel_size": 3,
            "stride": 1,
            "padding": 0,
            "bias": False,
        },
        (2, 3, 10),
        "convolution_backward",
        id="bias_False",
    ),
    pytest.param(
        {
            "in_channels": 3,
            "out_channels": 2,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "bias": True,
        },
        (2, 3, 10),
        "convolution_backward",
        id="bias_True",
    ),
    # Test different kernel sizes
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 1, "stride": 1, "padding": 0},
        (2, 3, 10),
        "convolution_backward",
        id="kernel_size_1",
    ),
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 5, "stride": 1, "padding": 2},
        (2, 3, 10),
        "convolution_backward",
        id="kernel_size_5",
    ),
    # Test different strides
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 3, "stride": 2, "padding": 1},
        (2, 3, 10),
        "convolution_backward",
        id="stride_2",
    ),
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 3, "stride": 3, "padding": 1},
        (2, 3, 15),
        "convolution_backward",
        id="stride_3",
    ),
    # Test different padding
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 3, "stride": 1, "padding": 0},
        (2, 3, 10),
        "convolution_backward",
        id="padding_0",
    ),
    pytest.param(
        {"in_channels": 3, "out_channels": 2, "kernel_size": 3, "stride": 1, "padding": 2},
        (2, 3, 10),
        "convolution_backward",
        id="padding_2",
    ),
    # Test different channel configurations
    pytest.param(
        {"in_channels": 1, "out_channels": 4, "kernel_size": 3, "stride": 1, "padding": 1},
        (2, 1, 10),
        "convolution_backward",
        id="channels_1_to_4",
    ),
    pytest.param(
        {"in_channels": 4, "out_channels": 1, "kernel_size": 3, "stride": 1, "padding": 1},
        (2, 4, 10),
        "convolution_backward",
        id="channels_4_to_1",
    ),
    # Test groups
    pytest.param(
        {
            "in_channels": 4,
            "out_channels": 4,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 2,
        },
        (2, 4, 10),
        "convolution_backward",
        id="groups_2",
    ),
    pytest.param(
        {
            "in_channels": 6,
            "out_channels": 6,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 3,
        },
        (2, 6, 10),
        "convolution_backward",
        id="groups_3",
    ),
    # Test dilation
    pytest.param(
        {
            "in_channels": 3,
            "out_channels": 2,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 2,
        },
        (2, 3, 12),
        "convolution_backward",
        id="dilation_2",
    ),
    pytest.param(
        {
            "in_channels": 3,
            "out_channels": 2,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 3,
        },
        (2, 3, 14),
        "convolution_backward",
        id="dilation_3",
    ),
]

DTYPE_TOLERANCE_CONFIGS = [
    pytest.param(torch.float32, 1e-5, 1e-5, id="float32"),
    pytest.param(torch.float16, 1e-2, 1e-2, id="float16"),
    pytest.param(torch.bfloat16, 1e-2, 1e-2, id="bfloat16"),
]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestConv1dBackwardRegistration:
    """Test cases for conv1d backward operation"""

    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        """Setup and teardown for each test"""
        yield
        torch_neuronx.clear_op_tracking()

    @pytest.mark.parametrize("config,input_shape,op_name", TEST_CONFIGS)
    def test_conv1d_run_on_neuron(self, config, input_shape, op_name):
        # Test if the op runs on neuron

        input = torch.randn(input_shape, dtype=torch.float32, requires_grad=True).to("neuron")
        kernel_size = config["kernel_size"]
        in_channels = config["in_channels"]
        out_channels = config["out_channels"]
        groups = config.get("groups", 1)
        weight = torch.randn(
            out_channels, in_channels // groups, kernel_size, dtype=torch.float32
        ).to("neuron")
        bias = (
            torch.randn(out_channels, dtype=torch.float32).to("neuron")
            if config.get("bias", True)
            else None
        )
        padding = config.get("padding", 0)
        stride = config.get("stride", 1)
        dilation = config.get("dilation", 1)

        # Calculate output shape and create grad_output
        l_out = ((input_shape[-1] + 2 * padding - dilation * (kernel_size - 1) - 1) // stride) + 1
        grad_output = torch.randn(input_shape[0], out_channels, l_out, dtype=torch.float32).to(
            "neuron"
        )

        with track_neuron_ops():
            grad_input, grad_weight, grad_bias = torch.ops.aten.convolution_backward(
                grad_output,
                input,
                weight,
                bias_sizes=bias.shape if bias is not None else None,
                stride=(stride,),
                padding=(padding,),
                dilation=(dilation,),
                transposed=False,
                output_padding=(0,),
                groups=groups,
                output_mask=[True, True, bias is not None],
            )

        assert_op_runs_on_neuron(op_name)

    def test_conv1d_fwd_bwd_basic(self):
        """Test forward-backward pass using loss.backward()"""

        input = torch.randn(2, 3, 10, dtype=torch.float32, requires_grad=True).to("neuron")
        input.retain_grad()
        conv = torch.nn.Conv1d(3, 2, 3, padding=1).to("neuron")
        target = torch.randn(2, 2, 10, dtype=torch.float32).to("neuron")

        with track_neuron_ops():
            output = conv(input)
            loss = torch.nn.functional.mse_loss(output, target)
            loss.backward()

        assert_op_runs_on_neuron("convolution_backward")
        assert input.grad is not None
        assert conv.weight.grad is not None
        assert conv.bias.grad is not None

    @pytest.mark.parametrize("config,input_shape,op_name", TEST_CONFIGS)
    @pytest.mark.parametrize("dtype,atol,rtol", DTYPE_TOLERANCE_CONFIGS)
    def test_conv1d_cpu_match(self, config, input_shape, op_name, dtype, atol, rtol):
        # Test if gradients match between cpu and neuron

        def run_conv1d_backward(device):
            torch.manual_seed(0)
            input = torch.randn(input_shape, dtype=dtype, requires_grad=True)
            kernel_size = config["kernel_size"]
            in_channels = config["in_channels"]
            out_channels = config["out_channels"]
            groups = config.get("groups", 1)
            weight = torch.randn(out_channels, in_channels // groups, kernel_size, dtype=dtype)
            bias = torch.randn(out_channels, dtype=dtype) if config.get("bias", True) else None
            padding = config.get("padding", 0)
            stride = config.get("stride", 1)
            dilation = config.get("dilation", 1)

            l_out = (
                (input_shape[-1] + 2 * padding - dilation * (kernel_size - 1) - 1) // stride
            ) + 1
            grad_output = torch.randn(input_shape[0], out_channels, l_out, dtype=dtype)

            if device == "neuron":
                input = input.to(device)
                weight = weight.to(device)
                grad_output = grad_output.to(device)
                if bias is not None:
                    bias = bias.to(device)

            grad_input, grad_weight, grad_bias = torch.ops.aten.convolution_backward(
                grad_output,
                input,
                weight,
                bias_sizes=bias.shape if bias is not None else None,
                stride=(stride,),
                padding=(padding,),
                dilation=(dilation,),
                transposed=False,
                output_padding=(0,),
                groups=groups,
                output_mask=[True, True, bias is not None],
            )

            return grad_input, grad_weight, grad_bias

        # Run on both devices
        with track_neuron_ops():
            neuron_grad_input, neuron_grad_weight, neuron_grad_bias = run_conv1d_backward("neuron")
            assert_op_runs_on_neuron("convolution_backward")
        neuron_grad_input, neuron_grad_weight, neuron_grad_bias = run_conv1d_backward("neuron")
        cpu_grad_input, cpu_grad_weight, cpu_grad_bias = run_conv1d_backward("cpu")

        # Compare results
        torch.testing.assert_close(neuron_grad_input.cpu(), cpu_grad_input, atol=atol, rtol=rtol)
        torch.testing.assert_close(neuron_grad_weight.cpu(), cpu_grad_weight, atol=atol, rtol=rtol)
        if neuron_grad_bias is not None:
            torch.testing.assert_close(neuron_grad_bias.cpu(), cpu_grad_bias, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "output_mask",
        [
            [True, True, True],
            [True, True, False],
            [True, False, True],
            [False, True, True],
            [True, False, False],
            [False, True, False],
            [False, False, True],
        ],
    )
    def test_conv1d_output_mask(self, output_mask):
        """Test convolution_backward with different output_mask combinations"""

        def run_with_mask(device):
            torch.manual_seed(0)
            input = torch.randn((2, 3, 10), dtype=torch.float32, requires_grad=True)
            weight = torch.randn(2, 3, 3, dtype=torch.float32)
            bias = torch.randn(2, dtype=torch.float32)
            grad_output = torch.randn(2, 2, 10, dtype=torch.float32)

            if device == "neuron":
                input = input.to(device)
                weight = weight.to(device)
                bias = bias.to(device)
                grad_output = grad_output.to(device)

            return torch.ops.aten.convolution_backward(
                grad_output,
                input,
                weight,
                bias_sizes=bias.shape,
                stride=(1,),
                padding=(1,),
                dilation=(1,),
                transposed=False,
                output_padding=(0,),
                groups=1,
                output_mask=output_mask,
            )

        # Run on both devices
        with track_neuron_ops():
            neuron_results = run_with_mask("neuron")
            assert_op_runs_on_neuron("convolution_backward")
        cpu_results = run_with_mask("cpu")

        # Compare results
        for i, (neuron_grad, cpu_grad) in enumerate(zip(neuron_results, cpu_results, strict=False)):
            if output_mask[i]:
                assert neuron_grad is not None and cpu_grad is not None
                torch.testing.assert_close(neuron_grad.cpu(), cpu_grad, atol=1e-5, rtol=1e-5)
            else:
                assert neuron_grad is None

    @pytest.mark.parametrize(
        "error_type,args,expected_error,match_pattern",
        [
            (
                "negative_padding",
                {
                    "grad_output": (2, 2, 10),
                    "input": (2, 3, 10),
                    "weight": (2, 3, 3),
                    "stride": (1,),
                    "padding": (-1,),
                    "dilation": (1,),
                    "groups": 1,
                    "transposed": False,
                },
                RuntimeError,
                "negative padding is not supported",
            ),
            (
                "non_positive_stride",
                {
                    "grad_output": (2, 2, 10),
                    "input": (2, 3, 10),
                    "weight": (2, 3, 3),
                    "stride": (0,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 1,
                    "transposed": False,
                },
                RuntimeError,
                "non-positive stride is not supported",
            ),
            (
                "wrong_w_dim",
                {
                    "grad_output": (2, 2, 10),
                    "input": (2, 3, 10),
                    "weight": (2, 3),
                    "stride": (1,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 1,
                    "transposed": False,
                },
                RuntimeError,
                "weight should have at least three dimensions",
            ),
            (
                "weight_groups_mismatch",
                {
                    "grad_output": (2, 1, 10),
                    "input": (2, 4, 10),
                    "weight": (1, 2, 3),
                    "stride": (1,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 2,
                    "transposed": False,
                },
                RuntimeError,
                "Given groups=2, expected weight to be at least 2.*but got weight of size.*1",
            ),
            (
                "weight_not_divisible_by_groups",
                {
                    "grad_output": (2, 3, 10),
                    "input": (2, 4, 10),
                    "weight": (3, 2, 3),
                    "stride": (1,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 2,
                    "transposed": False,
                },
                RuntimeError,
                "Given groups=2, expected weight to be divisible by 2.*but got weight of size.*3",
            ),
            (
                "grad_output_input_dimension_mismatch",
                {
                    "grad_output": (2, 2),
                    "input": (2, 3, 10),
                    "weight": (2, 3, 3),
                    "stride": (1,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 1,
                    "transposed": False,
                },
                RuntimeError,
                "Expected input and grad_output to have the same number of dimensions.*got.*3.*2",
            ),
            (
                "input_channels_mismatch",
                {
                    "grad_output": (2, 2, 10),
                    "input": (2, 5, 10),
                    "weight": (2, 2, 3),
                    "stride": (1,),
                    "padding": (0,),
                    "dilation": (1,),
                    "groups": 1,
                    "transposed": False,
                },
                RuntimeError,
                "Given groups=1.*expected input.*to have 2 channels.*but got 5 channels",
            ),
        ],
    )
    def test_conv1d_backward_validation_errors(
        self, error_type, args, expected_error, match_pattern
    ):
        """Test validation errors in convolution backward"""
        stride = args.get("stride", (1,))
        padding = args.get("padding", (0,))
        dilation = args.get("dilation", (1,))

        grad_output = torch.randn(args["grad_output"]).to("neuron")
        input = torch.randn(args["input"]).to("neuron")
        weight = torch.randn(args["weight"]).to("neuron")

        with pytest.raises(expected_error, match=match_pattern):
            torch.ops.aten.convolution_backward(
                grad_output,
                input,
                weight,
                None,
                stride,
                padding,
                dilation,
                args["transposed"],
                (0,),
                args["groups"],
                [True, True, False],
            )


DEPTHWISE_CONFIGS = [
    # (length, kernel_size, stride, padding): the multiply-reduce weight gradient
    # (K <= 16, L_out >= 128), and the grouped conv path with a stride above 1.
    pytest.param(300, 4, 1, 3, id="k4_stride1"),
    pytest.param(300, 4, 2, 3, id="k4_stride2"),
    pytest.param(300, 31, 2, 15, id="k31_stride2_grouped_conv"),
    pytest.param(250, 4, 2, 3, id="k4_stride2_lout127_grouped_conv"),
]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestConv1dBackwardDepthwise:
    """Depthwise conv1d (groups == channels) backward on Neuron against a float64 CPU result."""

    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        yield
        torch_neuronx.clear_op_tracking()

    @pytest.mark.parametrize("length,kernel_size,stride,padding", DEPTHWISE_CONFIGS)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
    def test_depthwise_cpu_match(self, length, kernel_size, stride, padding, dtype):
        torch.manual_seed(0)
        n, c = 2, 16
        x = torch.randn(n, c, length)
        w = torch.randn(c, 1, kernel_size)
        l_out = (length + 2 * padding - kernel_size) // stride + 1
        dy = torch.randn(n, c, l_out)

        def backward(dy, x, w):
            return torch.ops.aten.convolution_backward(
                dy,
                x,
                w,
                bias_sizes=None,
                stride=(stride,),
                padding=(padding,),
                dilation=(1,),
                transposed=False,
                output_padding=(0,),
                groups=c,
                output_mask=[True, True, False],
            )

        with track_neuron_ops():
            grad_input, grad_weight, _ = backward(
                dy.to(dtype).to("neuron"), x.to(dtype).to("neuron"), w.to(dtype).to("neuron")
            )
        assert_op_runs_on_neuron("convolution_backward")

        ref_input, ref_weight, _ = backward(dy.double(), x.double(), w.double())
        # A sum of N * L_out products: scale the tolerance to the result. bfloat16
        # rounds the inputs and the result (8 mantissa bits).
        scale = 1e-5 if dtype == torch.float32 else 3e-2
        for got, ref in ((grad_input, ref_input), (grad_weight, ref_weight)):
            assert got.dtype == dtype
            torch.testing.assert_close(
                got.cpu().double(), ref, rtol=scale, atol=scale * ref.abs().max().item()
            )

    @pytest.mark.parametrize("channels", [384, 576, 1792, 1024], ids=lambda c: f"c{c}")
    def test_mamba2_conv1d_backward_cpu_match(self, channels):
        """The Mamba2 causal conv1d of Nemotron-H and Falcon-H1, through autograd.

        The input is a column slice of an input projection, transposed, as in the Mamba2
        mixer. The output is cut to the sequence length, so the output gradient ends in
        K - 1 zero steps. Autograd asks for the input, weight and bias gradients together.
        With a zero-padded input copy in the weight gradient, these channel counts gave a
        NaN weight gradient on trn2 at 2048 steps.
        """
        torch.manual_seed(0)
        length, taps, offset = 2048, 4, 64
        width = offset + channels + 16
        proj = torch.randn(1, length, width)
        w = torch.randn(channels, 1, taps) * 0.5
        b = torch.randn(channels) * 0.1
        cotangent = torch.randn(1, length, channels)

        def run(device, dtype):
            p = proj.to(dtype).to(device).requires_grad_(True)
            weight = w.to(dtype).to(device).requires_grad_(True)
            bias = b.to(dtype).to(device).requires_grad_(True)
            x = p[..., offset : offset + channels].transpose(1, 2)
            y = torch.nn.functional.conv1d(x, weight, bias, padding=taps - 1, groups=channels)
            y = torch.nn.functional.silu(y[..., :length].transpose(1, 2))
            (y.float() * cotangent.to(device)).sum().backward()
            return [t.grad.cpu().double() for t in (p, weight, bias)]

        with track_neuron_ops():
            got = run("neuron", torch.bfloat16)
        assert_op_runs_on_neuron("convolution_backward")
        ref = run("cpu", torch.float64)
        for name, g, r in zip(("input", "weight", "bias"), got, ref, strict=True):
            assert torch.isfinite(g).all(), f"{name} gradient is not finite"
            # bfloat16 rounds the inputs and the result (8 mantissa bits).
            torch.testing.assert_close(g, r, rtol=3e-2, atol=3e-2 * r.abs().max().item())

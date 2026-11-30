import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops

# Shapes follow the OpInfo samples of nn.functional.conv_transpose{1,2,3}d.
# A stride above 1 together with a dilation above 1 puts lhs_dilate and
# rhs_dilate in one StableHLO convolution window, which neuronx-cc rejects.
TEST_CONFIGS = [
    pytest.param(
        (2, 2, 4),
        (2, 2, 4),
        {"stride": (3,), "padding": (1,), "output_padding": (2,), "groups": 2, "dilation": (4,)},
        id="1d_stride_3_dilation_4_groups_2",
    ),
    pytest.param(
        (1, 1, 4),
        (1, 1, 4),
        {"stride": 2, "padding": 1, "output_padding": 1, "dilation": (2,)},
        id="1d_stride_2_dilation_2",
    ),
    pytest.param(
        (2, 2, 4, 4),
        (2, 2, 4, 5),
        {
            "stride": (3, 2),
            "padding": (1, 2),
            "output_padding": (2, 3),
            "groups": 2,
            "dilation": (4, 4),
        },
        id="2d_stride_3_2_dilation_4_groups_2",
    ),
    pytest.param(
        (1, 1, 4, 5),
        (1, 1, 4, 3),
        {"stride": 2, "padding": 1, "output_padding": 1, "dilation": (2, 3)},
        id="2d_stride_2_dilation_2_3",
    ),
    pytest.param(
        (1, 1, 4, 5, 2),
        (1, 1, 4, 3, 1),
        {"stride": 2, "padding": 1, "output_padding": 1, "dilation": (2, 3, 2)},
        id="3d_stride_2_dilation_2_3_2",
    ),
    pytest.param(
        (1, 3, 4, 4),
        (3, 3, 3, 3),
        {"stride": (2, 2), "padding": 2, "output_padding": (1, 1)},
        id="2d_stride_2_no_dilation",
    ),
]

DTYPE_TOLERANCE_CONFIGS = [
    pytest.param(torch.float32, 1e-4, 1e-4, id="float32"),
    pytest.param(torch.bfloat16, 5e-2, 5e-2, id="bfloat16"),
]

# Channels-last inputs on the rewritten path. The output layout must still follow
# suggest_memory_format(input), as in test_convolution_output_layout.py.
CHANNELS_LAST_CONFIGS = [
    pytest.param(
        (2, 2, 4, 4),
        (2, 2, 4, 5),
        {
            "stride": (3, 2),
            "padding": (1, 2),
            "output_padding": (2, 3),
            "groups": 2,
            "dilation": (4, 4),
        },
        torch.channels_last,
        id="2d_stride_3_2_dilation_4_groups_2",
    ),
    pytest.param(
        (1, 2, 4, 5, 2),
        (2, 2, 4, 3, 1),
        {"stride": 2, "padding": 1, "output_padding": 1, "dilation": (2, 3, 2)},
        torch.channels_last_3d,
        id="3d_stride_2_dilation_2_3_2",
    ),
]

CONV_TRANSPOSE_FN = {3: F.conv_transpose1d, 4: F.conv_transpose2d, 5: F.conv_transpose3d}


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestConvTranspose:
    @pytest.mark.parametrize("input_shape,weight_shape,kwargs", TEST_CONFIGS)
    @pytest.mark.parametrize("dtype,atol,rtol", DTYPE_TOLERANCE_CONFIGS)
    def test_conv_transpose_cpu_match(self, input_shape, weight_shape, kwargs, dtype, atol, rtol):
        torch.manual_seed(0)
        conv_transpose = CONV_TRANSPOSE_FN[len(input_shape)]
        input = torch.randn(input_shape, dtype=dtype)
        weight = torch.randn(weight_shape, dtype=dtype)
        bias = torch.randn(weight_shape[1] * kwargs.get("groups", 1), dtype=dtype)

        expected = conv_transpose(input, weight, bias, **kwargs)
        input, weight, bias = input.to("neuron"), weight.to("neuron"), bias.to("neuron")
        with track_neuron_ops():
            output = conv_transpose(input, weight, bias, **kwargs)
            assert_op_runs_on_neuron("convolution")

        assert output.shape == expected.shape
        torch.testing.assert_close(output.cpu(), expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        "fn,input_shape,weight_shape,kwargs",
        [
            pytest.param(
                F.conv_transpose1d,
                (1, 1, 4),
                (1, 1, 4),
                {"stride": 2, "padding": 1, "output_padding": 1, "dilation": 2},
                id="1d",
            ),
            pytest.param(
                F.conv_transpose2d,
                (1, 1, 4, 4),
                (1, 1, 3, 3),
                {"stride": 2, "dilation": 2},
                id="2d",
            ),
        ],
    )
    def test_compiled_conv_transpose_matches_cpu(self, fn, input_shape, weight_shape, kwargs):
        """torch.compile takes the same rewrite as eager: the decomposition table is shared."""
        torch.manual_seed(0)
        input, weight = torch.randn(input_shape), torch.randn(weight_shape)
        compiled = torch.compile(lambda x, w: fn(x, w, None, **kwargs), backend="neuron")
        output = compiled(input.to("neuron"), weight.to("neuron"))
        torch.testing.assert_close(
            output.cpu(), fn(input, weight, None, **kwargs), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("input_shape,weight_shape,kwargs,memory_format", CHANNELS_LAST_CONFIGS)
    def test_conv_transpose_channels_last(self, input_shape, weight_shape, kwargs, memory_format):
        torch.manual_seed(0)
        conv_transpose = CONV_TRANSPOSE_FN[len(input_shape)]
        input = torch.randn(input_shape).contiguous(memory_format=memory_format)
        weight = torch.randn(weight_shape)

        expected = conv_transpose(input, weight, None, **kwargs)
        with track_neuron_ops():
            output = conv_transpose(input.to("neuron"), weight.to("neuron"), None, **kwargs)
            assert_op_runs_on_neuron("convolution")

        assert output.is_contiguous(memory_format=memory_format)
        torch.testing.assert_close(output.cpu(), expected, atol=1e-4, rtol=1e-4)


def _autograd_grads(conv, x, w, device, **kwargs):
    x = x.detach().to(device).requires_grad_()
    w = w.detach().to(device).requires_grad_()
    out = conv(x, w, **kwargs)
    # A dense grad_output. sum().backward() would hand the backward an expanded
    # (stride 0) one, which gives a wrong grad_input on Neuron even without the
    # rewrite.
    torch.manual_seed(1)
    out.backward(torch.randn(out.shape).to(device))
    return x.grad.cpu(), w.grad.cpu()


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestConvBackwardGradInput:
    @pytest.mark.parametrize(
        "length,kernel,stride,dilation", [(9, 3, 2, 2), (16, 4, 3, 4), (11, 3, 2, 3)]
    )
    def test_conv1d_grads_stride_with_dilation(self, length, kernel, stride, dilation):
        """1d grad_input rewrites the weight; grad_weight takes no rewrite."""
        torch.manual_seed(0)
        x, w = torch.randn(2, 3, length), torch.randn(4, 3, kernel)
        kwargs = {"stride": stride, "dilation": dilation}
        for got, expected in zip(
            _autograd_grads(F.conv1d, x, w, "neuron", **kwargs),
            _autograd_grads(F.conv1d, x, w, "cpu", **kwargs),
            strict=True,
        ):
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "size,channels,kernel,dilation",
        [
            pytest.param(64, 16, 3, 1, id="no_dilation"),
            pytest.param(64, 16, 3, 2, id="dilation_2"),
            pytest.param(65, 16, 3, 2, id="dilation_2_odd"),
        ],
    )
    def test_conv2d_grads_stride_2_at_size(self, size, channels, kernel, dilation):
        """Gradients at a realistic size, through autograd."""
        torch.manual_seed(0)
        x = torch.randn(1, channels, size, size)
        w = torch.randn(channels, channels, kernel, kernel)
        kwargs = {"stride": 2, "dilation": dilation}
        for got, expected in zip(
            _autograd_grads(F.conv2d, x, w, "neuron", **kwargs),
            _autograd_grads(F.conv2d, x, w, "cpu", **kwargs),
            strict=True,
        ):
            torch.testing.assert_close(got, expected, atol=1e-3, rtol=1e-4)

    def test_compiled_conv1d_backward_stride_with_dilation(self):
        torch.manual_seed(0)
        x, w = torch.randn(2, 3, 9), torch.randn(4, 3, 3)

        def loss(x, w):
            return F.conv1d(x, w, stride=2, dilation=2).sum()

        xn = x.to("neuron").requires_grad_()
        torch.compile(loss, backend="neuron")(xn, w.to("neuron")).backward()
        xc = x.clone().requires_grad_()
        loss(xc, w).backward()
        torch.testing.assert_close(xn.grad.cpu(), xc.grad, atol=1e-4, rtol=1e-4)

    def test_conv3d_grad_input_stride_with_dilation(self):
        """grad_input of a strided, dilated conv3d is a transposed conv on the rejected window.

        output_mask keeps grad_input only. grad_weight of a conv3d fails in
        neuronx-cc for another reason ([NCC_IDLO901]). The shapes give an
        internal output_padding of (2, 0, 1).
        """
        torch.manual_seed(0)
        input = torch.randn(2, 4, 8, 7, 6, dtype=torch.float64)
        weight = torch.randn(4, 2, 3, 3, 2, dtype=torch.float64)
        grad_output = torch.randn(2, 4, 2, 2, 2, dtype=torch.float64)
        kwargs = {
            "bias_sizes": None,
            "stride": (3, 2, 2),
            "padding": (1, 1, 0),
            "dilation": (2, 3, 2),
            "transposed": False,
            "output_padding": (0, 0, 0),
            "groups": 2,
            "output_mask": [True, False, False],
        }

        expected, _, _ = torch.ops.aten.convolution_backward(grad_output, input, weight, **kwargs)
        with track_neuron_ops():
            actual, _, _ = torch.ops.aten.convolution_backward(
                grad_output.float().to("neuron"),
                input.float().to("neuron"),
                weight.float().to("neuron"),
                **kwargs,
            )
            assert_op_runs_on_neuron("convolution_backward")

        torch.testing.assert_close(actual.cpu().double(), expected, atol=1e-4, rtol=1e-4)

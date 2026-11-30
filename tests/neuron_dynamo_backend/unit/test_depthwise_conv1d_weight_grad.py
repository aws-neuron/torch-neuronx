"""Unit tests for the depthwise conv1d weight gradient in the convolution_backward decomposition."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch.fx.experimental.proxy_tensor import make_fx

from torch_neuronx.neuron_dynamo_backend import decompositions


def _backward(n, c, length, taps, stride, padding, dilation, dtype):
    torch.manual_seed(0)
    x = torch.randn(n, c, length, dtype=dtype)
    w = torch.randn(c, 1, taps, dtype=dtype)
    y = F.conv1d(x, w, stride=stride, padding=padding, dilation=dilation, groups=c)
    dy = torch.randn_like(y)
    args = (dy, x, w, [c], [stride], [padding], [dilation], False, [0], c, [True, True, True])
    result = decompositions.torch_convolution_backward_overrideable(*args)
    expected = torch.ops.aten.convolution_backward(
        *[a.double() if torch.is_tensor(a) else a for a in args]
    )
    return result, expected


@pytest.mark.parametrize(
    ("n", "c", "length", "taps", "stride", "padding", "dilation"),
    [
        (1, 64, 8192, 4, 1, 3, 1),  # Mamba causal conv1d, channels reduced
        (2, 16, 300, 4, 1, 3, 1),
        (2, 16, 300, 5, 2, 2, 1),
        (2, 16, 300, 3, 1, 2, 2),
        (1, 16, 64, 4, 1, 3, 1),  # fewer than 128 output steps: grouped conv path
        (1, 16, 300, 31, 1, 15, 1),  # more than 16 taps: grouped conv path
        (2, 8, 300, 31, 2, 15, 1),  # grouped conv path, stride 2
        (1, 8, 250, 4, 2, 3, 1),  # 127 output steps: grouped conv path, stride 2
        (2, 8, 100, 5, 3, 4, 2),  # grouped conv path, stride 3 and dilation 2
        (1, 8, 200, 4, 1, 7, 1),  # padding wider than the taps: every tap starts in the padding
        (2, 4, 300, 16, 1, 15, 3),  # 16 taps, dilation 3
        (1, 4, 2, 4, 7, 600, 1),  # some taps read only padding and get a zero gradient
    ],
)
def test_matches_aten(n, c, length, taps, stride, padding, dilation):
    (gi, gw, gb), (ref_gi, ref_gw, ref_gb) = _backward(
        n, c, length, taps, stride, padding, dilation, torch.float32
    )
    assert gw.shape == (c, 1, taps) and gw.dtype == torch.float32
    # float32 sums over N * L_out terms: scale the tolerance to the result.
    for got, ref in ((gw, ref_gw), (gi, ref_gi), (gb, ref_gb)):
        torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-5 * ref.abs().max())


def test_bfloat16_keeps_dtype_and_accumulates_in_float32():
    (_, gw, _), (_, ref_gw, _) = _backward(1, 64, 8192, 4, 1, 3, 1, torch.bfloat16)
    assert gw.dtype == torch.bfloat16
    # A sum of 8192 products, rounded once to bfloat16 (8 mantissa bits).
    torch.testing.assert_close(gw.double(), ref_gw, rtol=8e-3, atol=8e-3 * ref_gw.abs().max())


def test_weight_grad_is_multiply_reduce():
    """The gated case traces to no convolution for the weight gradient."""
    x = torch.randn(1, 8, 256)
    w = torch.randn(8, 1, 4)
    dy = torch.randn(1, 8, 259)

    def weight_grad(dy, x, w):
        return decompositions.torch_convolution_backward_overrideable(
            dy, x, w, None, [1], [3], [1], False, [0], 8, [False, True, False]
        )[1]

    gm = make_fx(weight_grad)(dy, x, w)
    assert not any("convolution" in str(node.target) for node in gm.graph.nodes)


def test_weight_grad_does_not_pad_the_input():
    """The gated case reads the unpadded input, so no pad of the input reaches the device.

    A padded input copy gave NaN weight gradients on trn2 for the Mamba2 conv1d.
    """
    x = torch.randn(1, 8, 256)
    w = torch.randn(8, 1, 4)
    dy = torch.randn(1, 8, 259)

    def weight_grad(dy, x, w):
        return decompositions.torch_convolution_backward_overrideable(
            dy, x, w, None, [1], [3], [1], False, [0], 8, [False, True, False]
        )[1]

    gm = make_fx(weight_grad)(dy, x, w)
    assert not any("pad" in str(node.target) for node in gm.graph.nodes)


@pytest.mark.parametrize(
    ("spatial", "taps", "stride", "padding", "dilation"),
    [
        ((20, 20), 3, 2, 1, 1),
        ((20, 20), 3, 1, 2, 2),
        ((8, 8, 8), 3, 2, 1, 1),
    ],
)
def test_depthwise_2d_3d_grouped_conv_path(spatial, taps, stride, padding, dilation):
    """The 2-D and 3-D depthwise weight gradient, including a forward stride above 1."""
    torch.manual_seed(0)
    nd = len(spatial)
    conv = F.conv2d if nd == 2 else F.conv3d
    n, c = 2, 4
    x = torch.randn(n, c, *spatial, dtype=torch.float64)
    w = torch.randn(c, 1, *([taps] * nd), dtype=torch.float64)
    y = conv(x, w, stride=stride, padding=padding, dilation=dilation, groups=c)
    dy = torch.randn_like(y)
    args = (dy, x, w, [c], [stride] * nd, [padding] * nd, [dilation] * nd, False, [0] * nd, c)
    _, gw, _ = decompositions.torch_convolution_backward_overrideable(*args, [True, True, True])
    _, ref_gw, _ = torch.ops.aten.convolution_backward(*args, [True, True, True])
    torch.testing.assert_close(gw, ref_gw, rtol=1e-10, atol=1e-10)

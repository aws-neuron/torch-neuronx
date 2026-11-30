"""torch.compile end-to-end for aten.leaky_relu_backward.

aten.leaky_relu_backward decomposes (torch-mlir DecomposeAtenLeakyReluBackwardOp)
into where(self > 0, grad, grad * slope), the PyTorch formula. These tests check
that the compiled autograd backward matches CPU, including at exact zeros and for
in-place calls, where the backward gets the forward result as self.
"""

import contextlib
import glob
import os

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from tests.neuron_dynamo_backend.compile_only_utils import (
    COMPILE_ONLY_TARGET,
    compile_only_platform_env,
    requires_compiler,
)

HIDDEN = 3072


def _leaky_relu_backward_fn(grad_output, x):
    # Call the backward op directly so it appears in the graph without needing
    # autograd/device execution -- lets us assert its lowering compile-only.
    return torch.ops.aten.leaky_relu_backward(grad_output, x, 0.01, False)


def _dumped_stablehlo(debug_dir: str) -> str:
    """Concatenate dumped compile artifacts so we can grep the emitted IR."""
    blobs = []
    for path in glob.glob(os.path.join(debug_dir, "**", "*"), recursive=True):
        if os.path.isfile(path):
            with contextlib.suppress(OSError), open(path, errors="ignore") as fh:
                blobs.append(fh.read())
    return "\n".join(blobs)


@requires_compiler
def test_leaky_relu_backward_decomposes(tmp_path, monkeypatch):
    """aten.leaky_relu_backward is decomposed, NOT lowered to a custom-call.

    Regression guard: @AwsNeuronLeakyReluBackward treats self == 0 as positive,
    so its gradient differs from PyTorch at 0.
    """
    for k, v in compile_only_platform_env().items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", str(tmp_path))

    from torch_neuronx.compiler import CompileOptions, compile_only

    torch._dynamo.reset()
    with compile_only(CompileOptions(target=COMPILE_ONLY_TARGET)):
        g = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="neuron")
        x = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="neuron")
        with torch.no_grad():
            torch.compile(_leaky_relu_backward_fn, backend="neuron", fullgraph=True)(g, x)

    ir = _dumped_stablehlo(str(tmp_path))
    assert (
        "AwsNeuronLeakyReluBackward" not in ir
    ), "leaky_relu_backward must decompose, not lower to the custom-call"


def _inputs(dtype):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4, HIDDEN, dtype=dtype, generator=gen)
    # Exact zeros take the slope branch: PyTorch masks on self > 0.
    x[:, ::7] = 0.0
    x[:, 1::7] = -0.0
    g = torch.randn(4, HIDDEN, dtype=dtype, generator=gen)
    return x, g


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron device required")
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("slope", [0.01, 0.2, 0.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_leaky_relu_backward_correctness(dtype, slope, inplace):
    """The compiled autograd backward matches the CPU reference.

    In-place, the backward gets the forward result as self (self_is_result).
    With slope 0 that result is 0 for every input <= 0.
    """

    def fn(x):
        # x * 2 gives the in-place call a non-leaf input.
        return F.leaky_relu(x * 2, slope, inplace=inplace)

    x, g = _inputs(dtype)
    xc = x.clone().requires_grad_()
    xd = x.to("neuron").requires_grad_()

    torch._dynamo.reset()
    torch.compile(fn, backend="neuron", fullgraph=True)(xd).backward(g.to("neuron"))
    fn(xc).backward(g)

    assert xd.grad is not None, "no gradient propagated to the input"
    torch.testing.assert_close(xd.grad.cpu(), xc.grad)

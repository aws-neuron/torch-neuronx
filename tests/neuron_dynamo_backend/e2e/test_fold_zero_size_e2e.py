"""E2E tests for FoldZeroSizeTensors under torch.compile(backend="neuron").

The tests run the full backend pipeline. So they check the pass position, the
pass under the backend fake mode, and that torch-mlir and neuronx-cc accept the
empty_strided and full nodes. Results match CPU.
"""

import pytest
import torch


def _check(fn, *inputs):
    # Reset dynamo between cases. A changed dim on recompile becomes symbolic, and the
    # pass skips symbolic shapes.
    torch._dynamo.reset()
    with torch.no_grad():
        cpu_out = fn(*inputs)
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)
        neuron_out = compiled(*[t.to("neuron") for t in inputs])
    torch.testing.assert_close(
        torch.utils._pytree.tree_map(lambda t: t.cpu(), neuron_out), cpu_out, equal_nan=True
    )


class TestFoldZeroSizeE2E:
    # Without the pass, each case fails in torch-mlir, fails in neuronx-cc, or gives a
    # result that is not the PyTorch NaN.
    @pytest.mark.parametrize(
        "fn, shape",
        [
            pytest.param(
                lambda x: torch.nn.functional.pad(x, [1, 2], "reflect"), (0, 3, 3), id="pad_reflect"
            ),
            pytest.param(
                lambda x: torch.nn.functional.pixel_shuffle(x, 1), (1, 0, 1, 1), id="pixel_shuffle"
            ),
            pytest.param(torch.linalg.det, (0, 1, 1), id="det"),
            pytest.param(torch.digamma, (1, 0, 3), id="digamma"),
            pytest.param(torch.nn.functional.celu, (1, 0, 3), id="celu"),
            pytest.param(lambda x: torch.nn.functional.glu(x, 1), (0, 2), id="glu"),
            pytest.param(lambda x: torch.log_softmax(x, -1), (5, 0, 0), id="log_softmax"),
            pytest.param(lambda x: torch.std_mean(x, 0, unbiased=True), (0, 5), id="std_mean"),
            pytest.param(lambda x: torch.var_mean(x, 0, unbiased=True), (0, 5), id="var_mean"),
        ],
    )
    def test_fails_without_fold(self, fn, shape):
        _check(fn, torch.randn(shape))

    @pytest.mark.parametrize(
        "reduce",
        [
            pytest.param(lambda x: x.sum(0), id="sum"),
            pytest.param(lambda x: x.prod(0), id="prod"),
            pytest.param(lambda x: x.mean(0), id="mean"),
        ],
    )
    def test_reduction_over_empty_dim(self, reduce):
        _check(reduce, torch.randn(0, 5))

    def test_matmul_with_empty_inner_dim(self):
        _check(lambda a, b: a @ b, torch.randn(5, 0), torch.randn(0, 3))

    def test_empty_and_live_outputs(self):
        _check(lambda a, b: (a * 2, b + 1), torch.randn(0, 4), torch.randn(4))

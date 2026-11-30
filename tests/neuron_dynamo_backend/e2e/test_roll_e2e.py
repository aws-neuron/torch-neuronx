"""E2E tests for roll through torch.compile(backend='neuron')."""

import pytest
import torch

from tests.utils.neuron_test_utils import get_executed_op_list, track_neuron_ops


@pytest.mark.parametrize(
    "shifts,dims",
    [
        pytest.param(1, 0, id="small"),
        pytest.param(5, 1, id="larger-than-dim"),
        pytest.param(-6, 1, id="negative-larger-than-dim"),
        pytest.param(4, 0, id="full-turn"),
        pytest.param((3, 5), (0, 1), id="two-dims"),
    ],
)
def test_roll(shifts, dims):
    torch.manual_seed(0)
    x = torch.randn(4, 4)

    def fn(t):
        return torch.roll(t, shifts=shifts, dims=dims)

    neuron_out = torch.compile(fn, backend="neuron")(x.to("neuron"))
    torch.testing.assert_close(neuron_out.cpu(), fn(x))


class TestRollE2E:
    @pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
    def test_roll_length_one_axis(self, dtype):
        """torch.compile decomposes roll into cat(x[-1:], x[0:-1]); on a length-1 axis
        the second slice is empty and must not widen to the whole axis."""
        torch._dynamo.reset()
        try:
            fn = torch.compile(lambda t: torch.roll(t, 1, 0) * 2, backend="neuron")
            x = torch.tensor([16], dtype=dtype)
            with track_neuron_ops():
                out = fn(x.to("neuron"))
                torch.testing.assert_close(out.cpu(), torch.roll(x, 1, 0) * 2)
                # The compiled graph is tracked as one entry, not aten::roll, so assert
                # that nothing fell back to CPU instead.
                assert not get_executed_op_list()["fallback"], get_executed_op_list()
        finally:
            torch._dynamo.reset()

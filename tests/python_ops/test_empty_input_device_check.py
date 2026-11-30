"""An empty functional call with an input on another device raises, as ATen does.

Neuron computes nothing for an empty tensor, so the dispatcher builds the result without a kernel.
A 0-dim CPU tensor is a scalar operand and stays allowed.
"""

import pytest
import torch

_OPS = [torch.eq, torch.lt, torch.mul, torch.div, torch.remainder]


@pytest.mark.parametrize("op", _OPS, ids=lambda op: op.__name__)
def test_cpu_vector_input_raises(op):
    x = torch.empty(0, device="neuron")
    with pytest.raises(RuntimeError, match="same device"):
        op(x, torch.empty(0))


@pytest.mark.parametrize("op", _OPS, ids=lambda op: op.__name__)
def test_cpu_scalar_input_is_allowed(op):
    x = torch.empty(0, device="neuron")
    result = op(x, torch.tensor(2.0))
    assert result.device.type == "neuron"
    assert result.shape == (0,)


def test_foreach_packed_cpu_scalars_are_allowed():
    # A foreach op takes its packed scalars as a 1-dim CPU tensor: no same-device error.
    x = torch.empty(0, device="neuron")
    (result,) = torch.ops.aten._foreach_addcmul.Tensor([x], [x], [x], torch.tensor([1.0]))
    assert result.shape == (0,)

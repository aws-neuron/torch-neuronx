"""A __torch_function__-only tensor subclass input works on the first compiled call."""

import pytest
import torch


class _SigmoidToExp(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func == torch.Tensor.sigmoid:
            func = torch.Tensor.exp
        return super().__torch_function__(func, types, args, kwargs or {})


@pytest.mark.parametrize("device", ["cpu", "neuron"])
def test_function_only_subclass_input_first_call(device):
    torch._dynamo.reset()

    def fn(w, v):
        v.mul_(2)  # input mutation: the copy-back writes into the caller tensor
        return w.sigmoid() + 1

    compiled = torch.compile(fn, backend="neuron", fullgraph=True)
    w = torch.ones(2, 2, device=device).as_subclass(_SigmoidToExp)
    v = torch.ones(2, 2, device=device).as_subclass(_SigmoidToExp)

    out = compiled(w, v)  # first call: AOTAutograd's analysis mode is active

    assert type(out) is _SigmoidToExp
    torch.testing.assert_close(out.as_subclass(torch.Tensor).cpu(), torch.full((2, 2), torch.e + 1))
    torch.testing.assert_close(v.as_subclass(torch.Tensor).cpu(), torch.full((2, 2), 2.0))

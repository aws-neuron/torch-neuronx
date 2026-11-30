"""The executor works on plain tensor views of tensor-subclass inputs.

AOTAutograd runs the first call of a compiled graph under ``_AnalyzeCustomOpInputOutputMode``.
That mode returns ``NotImplemented`` for every tensor type that is not a plain tensor. A subclass
with only ``__torch_function__`` has no dispatch handler, so an executor op on it failed with
"Multiple dispatch failed for aten._to_copy". These tests use ``meta`` tensors and need no device.
"""

from unittest.mock import MagicMock

import pytest
import torch
from torch._functorch._aot_autograd.runtime_wrappers import _AnalyzeCustomOpInputOutputMode
from torch.testing._internal.two_tensor import TwoTensor

from torch_neuronx.neuron_dynamo_backend.executor import Executor, _as_plain_tensor
from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import FunctionIO, TensorSpec


class _FunctionOnlySubclass(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, args, kwargs or {})


def test_function_only_subclass_becomes_plain_view():
    base = torch.ones(2, 3)
    sub = base.as_subclass(_FunctionOnlySubclass)

    plain = _as_plain_tensor(sub)

    assert type(plain) is torch.Tensor
    assert plain.data_ptr() == sub.data_ptr()
    plain.add_(1)  # writes reach the caller tensor
    assert torch.equal(base, torch.full((2, 3), 2.0))


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(2),
        torch.nn.Parameter(torch.ones(2)),
        TwoTensor(torch.ones(2), torch.ones(2)),  # has its own __torch_dispatch__
        3,
        None,
        MagicMock(spec=torch.Tensor),  # passes isinstance(x, torch.Tensor), type is MagicMock
    ],
    ids=["plain", "parameter", "dispatch_subclass", "int", "none", "mock_tensor"],
)
def test_other_values_are_unchanged(value):
    assert _as_plain_tensor(value) is value


def test_prepare_inputs_fails_under_aot_analysis_mode_without_unwrap():
    ex = Executor(
        "g", "k", FunctionIO(inputs=[TensorSpec(dtype=torch.float32, shape=[4])], outputs=[]), []
    )
    inp = torch.empty(4, dtype=torch.float64, device="meta").as_subclass(_FunctionOnlySubclass)

    with (
        _AnalyzeCustomOpInputOutputMode(),
        pytest.raises(TypeError, match="Multiple dispatch failed"),
    ):
        ex._prepare_inputs([inp], 0)


def test_prepare_inputs_works_under_aot_analysis_mode_with_unwrap():
    ex = Executor(
        "g", "k", FunctionIO(inputs=[TensorSpec(dtype=torch.float32, shape=[4])], outputs=[]), []
    )
    inp = torch.empty(4, dtype=torch.float64, device="meta").as_subclass(_FunctionOnlySubclass)

    with _AnalyzeCustomOpInputOutputMode():
        (out,) = ex._prepare_inputs([_as_plain_tensor(inp)], 0)

    assert type(out) is torch.Tensor
    assert out.dtype == torch.float32

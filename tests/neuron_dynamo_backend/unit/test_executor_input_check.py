"""The C++ check that tells the executor which compiled-graph inputs need Python preparation.

Meta tensors stand in for device tensors: like a Neuron tensor, a meta tensor is not on the CPU."""

from unittest import mock

import pytest
import torch

import torch_neuronx
from torch_neuronx.neuron_dynamo_backend.executor import Executor
from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import FunctionIO, TensorSpec


def _meta(shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device="meta")


def _executor(num_inputs, wlo_transforms=None):
    io = FunctionIO(
        inputs=[TensorSpec(dtype="float32", shape=[1]) for _ in range(num_inputs)],
        outputs=[TensorSpec(dtype="float32", shape=[1])],
    )
    return Executor(
        "g", "k", io, [TensorSpec(dtype="float32", shape=[1])], wlo_transforms=wlo_transforms
    )


_DTYPES = sorted({d for d in vars(torch).values() if isinstance(d, torch.dtype)}, key=str)
_WLO_RULE = {"input_index": 1, "reshape": [4, 2, 3], "transpose": [0, 2, 1]}


class TestGraphInputsToPrepare:
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.int32, torch.int8, torch.bool]
    )
    def test_contiguous_device_tensor_goes_as_it_is(self, dtype):
        assert torch_neuronx._C._graph_inputs_to_prepare([_meta((4, 3), dtype)]) == []

    @pytest.mark.parametrize("dtype", [torch.int64, torch.uint64, torch.float64, torch.complex128])
    def test_wide_dtype_is_prepared(self, dtype):
        assert torch_neuronx._C._graph_inputs_to_prepare([_meta((4, 3), dtype)]) == [0]

    def test_non_contiguous_tensor_is_prepared(self):
        assert torch_neuronx._C._graph_inputs_to_prepare([_meta((4, 3)).t()]) == [0]

    def test_cpu_tensor_is_prepared(self):
        assert torch_neuronx._C._graph_inputs_to_prepare([torch.zeros(2)]) == [0]

    @pytest.mark.parametrize("value", [3, 2.5, True, None])
    def test_value_that_is_not_a_tensor_is_prepared(self, value):
        assert torch_neuronx._C._graph_inputs_to_prepare([value]) == [0]

    def test_indices_follow_the_input_order(self):
        inputs = [
            _meta((2,)),
            _meta((2,), torch.int64),
            _meta((2,), torch.bfloat16),
            7,
            _meta((3, 2)).t(),
            torch.zeros(1),
            _meta((1,), torch.int32),
        ]
        assert torch_neuronx._C._graph_inputs_to_prepare(inputs) == [1, 3, 4, 5]

    def test_parameter_counts_as_a_tensor(self):
        weight = torch.nn.Parameter(_meta((8, 8)), requires_grad=False)
        assert torch_neuronx._C._graph_inputs_to_prepare([weight]) == []

    def test_tensor_subclass_is_prepared_in_python(self):
        class Wrapped(torch.Tensor):
            pass

        assert torch_neuronx._C._graph_inputs_to_prepare([_meta((8,)).as_subclass(Wrapped)]) == [0]

    def test_object_that_claims_to_be_a_tensor_is_prepared_in_python(self):
        from unittest.mock import MagicMock

        assert torch_neuronx._C._graph_inputs_to_prepare([MagicMock(spec=torch.Tensor)]) == [0]


class TestPrepareInputsMatchesEveryInputPrepared:
    """Skipping the inputs the check passes gives what preparing every input gives."""

    def test_mixed_inputs(self):
        inputs = [
            _meta((4, 4)),
            _meta((4,), torch.int64),
            _meta((), torch.int64),
            _meta((4,), torch.uint64),
            _meta((4,), torch.float64),
            _meta((2,), torch.complex128),
            _meta((3, 2)).t(),
            _meta((3, 2), torch.int64).t(),
            _meta((5,), torch.bfloat16),
        ]
        ex = _executor(len(inputs))
        fast = ex._prepare_inputs(inputs, device_id=0)
        every = [ex._prepare_input(i, x, "neuron:0") for i, x in enumerate(inputs)]
        assert len(fast) == len(every)
        for got, want in zip(fast, every, strict=True):
            assert got.dtype == want.dtype
            assert got.shape == want.shape
            assert got.is_contiguous()

    def test_unchanged_inputs_are_the_caller_objects(self):
        weights = [_meta((16, 16), torch.bfloat16) for _ in range(32)]
        ex = _executor(len(weights))
        prepared = ex._prepare_inputs(weights, device_id=0)
        assert all(p is w for p, w in zip(prepared, weights, strict=True))

    @pytest.mark.parametrize("contiguous", [True, False], ids=["contiguous", "strided"])
    @pytest.mark.parametrize("dtype", _DTYPES, ids=str)
    def test_check_matches_prepare_input_for_every_dtype(self, dtype, contiguous):
        """The check selects an input exactly when _prepare_input would change it."""
        try:
            tensor = _meta((4, 3), dtype)
            if not contiguous:
                tensor = tensor.t()
            changed = _executor(1)._prepare_input(0, tensor, "neuron:0") is not tensor
        except (RuntimeError, TypeError, NotImplementedError) as e:
            pytest.skip(f"no meta tensor of {dtype} for this check: {e}")
        selected = torch_neuronx._C._graph_inputs_to_prepare([tensor]) == [0]
        assert selected == changed


class TestPrepareInputsWithWloRules:
    """An executor with WLO rules prepares the inputs that the check returns and the inputs that
    have a rule, in input order; every other input is the caller's object."""

    def test_an_unchanged_input_with_a_rule_is_relaid_out(self):
        inputs = [_meta((8,)), _meta((4, 6)), _meta((4,), torch.int64), _meta((5,))]
        prepared = _executor(len(inputs), [_WLO_RULE])._prepare_inputs(inputs, device_id=0)
        reference = _executor(len(inputs), [_WLO_RULE])
        want = reference._prepare_input(1, inputs[1], "neuron:0")
        want = reference._relayout_wlo_input(1, inputs[1], want, _WLO_RULE)
        assert prepared[0] is inputs[0] and prepared[3] is inputs[3]
        assert prepared[1] is not inputs[1]
        assert (prepared[1].shape, prepared[1].stride()) == (want.shape, want.stride())
        assert prepared[2].dtype == torch.int32

    def test_only_the_selected_inputs_and_the_inputs_with_a_rule_run_python(self):
        inputs = [_meta((8,)), _meta((4, 6)), _meta((4,), torch.int64), _meta((5,))]
        ex = _executor(len(inputs), [_WLO_RULE])
        with mock.patch.object(
            Executor, "_prepare_input", autospec=True, side_effect=Executor._prepare_input
        ) as prepare_input:
            ex._prepare_inputs(inputs, device_id=0)
        assert [c.args[1] for c in prepare_input.call_args_list] == [1, 2]

    def test_the_first_failing_input_raises(self):
        """Input 0 has a rule that does not match it, and input 1 is a CPU tensor with CPU
        autocopy off: the error is input 0's, as when every input was prepared in order."""
        rule = {"input_index": 0, "reshape": [5, 5], "transpose": [1, 0]}
        inputs = [_meta((4, 6)), torch.zeros(2)]
        ex = _executor(len(inputs), [rule])
        with (
            mock.patch.dict("os.environ", {"TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY": "1"}),
            pytest.raises(RuntimeError, match="WLO: transform for input 0"),
        ):
            ex._prepare_inputs(inputs, device_id=0)

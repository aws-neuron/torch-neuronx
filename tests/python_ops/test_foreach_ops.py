"""Test script for foreach binary operations."""

import re

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    assert_raises,
    track_neuron_ops,
)
from torch_neuronx.python_ops.torch_mlir.ops.foreach_ops import (
    _make_div_inplace_validator,
    _promote_sqrt_inputs,
)


@pytest.fixture(autouse=True)
def set_seed():
    torch.manual_seed(42)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
@pytest.mark.parametrize("num_tensors", [1, 3, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_scalar(op_name, num_tensors, dtype):
    """Test foreach operations with scalar"""

    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    tensors_cpu = [torch.randn(10, dtype=dtype) for _ in range(num_tensors)] + [
        torch.randn(256, dtype=dtype)
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, 2.5)
    with track_neuron_ops():
        result_neuron = op(tensors_neuron, 2.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # in-place
    tensors_cpu_copy = [t.clone() for t in tensors_cpu]
    tensors_neuron_copy = [t.clone() for t in tensors_neuron]
    op_(tensors_cpu_copy, 1.5)
    with track_neuron_ops():
        op_(tensors_neuron_copy, 1.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(tensors_cpu_copy, tensors_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["mul", "add", "sub", "div"])
@pytest.mark.parametrize(
    "tensor_dtype,other_dtype",
    [
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
    ],
)
def test_foreach_list(op_name, tensor_dtype, other_dtype):
    """Test foreach operations with tensor list"""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    tensors_cpu = [torch.randn(10, dtype=tensor_dtype), torch.randn(256, dtype=tensor_dtype)]
    other_cpu = [torch.randn(10, dtype=other_dtype), torch.randn(256, dtype=other_dtype)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]
    other_neuron = [t.clone().to("neuron") for t in other_cpu]
    # add/sub supports alpha, mul/div does not
    kwargs = {"alpha": 0.5} if op_name in ("add", "sub") else {}
    result_cpu = op(tensors_cpu, other_cpu, **kwargs)
    with track_neuron_ops():
        result_neuron = op(tensors_neuron, other_neuron, **kwargs)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # in-place
    tensors_cpu_copy = [t.clone() for t in tensors_cpu]
    other_cpu_copy = [t.clone() for t in other_cpu]
    tensors_neuron_copy = [t.clone() for t in tensors_neuron]
    other_neuron_copy = [t.clone() for t in other_neuron]
    op_(tensors_cpu_copy, other_cpu_copy, **kwargs)
    with track_neuron_ops():
        op_(tensors_neuron_copy, other_neuron_copy, **kwargs)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(tensors_cpu_copy, tensors_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-4)


def test_foreach_list_bool_division_by_zero():
    """Bool foreach division agrees with ordinary bool division."""
    tensor = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
    other = torch.tensor([False], dtype=torch.bool).expand_as(tensor)
    tensors_cpu = [tensor]
    other_cpu = [other]
    tensors_neuron = [t.to("neuron") for t in tensors_cpu]
    other_neuron = [
        torch.tensor([False], dtype=torch.bool, device="neuron").expand_as(tensors_neuron[0])
    ]

    actual = torch._foreach_div(tensors_neuron, other_neuron)
    expected = torch._foreach_div(tensors_cpu, other_cpu)

    torch.testing.assert_close(actual[0].cpu(), expected[0], equal_nan=True)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    "lhs_dtype,rhs_dtype",
    [
        (torch.bool, torch.float16),
        (torch.float16, torch.bool),
        (torch.bool, torch.bfloat16),
        (torch.bfloat16, torch.bool),
        (torch.int32, torch.float16),
        (torch.float16, torch.int32),
        (torch.int32, torch.bfloat16),
        (torch.bfloat16, torch.int32),
    ],
)
def test_foreach_list_div_mixed_integral_float_dtype(lhs_dtype, rhs_dtype, empty):
    """List division uses pairwise PyTorch promotion, including empty tensors."""

    def make_tensor(dtype, denominator=False):
        if empty:
            return torch.empty(0, dtype=dtype)
        if dtype == torch.bool:
            values = [True, True, True] if denominator else [False, True, False]
        else:
            values = [1, 2, 4]
        return torch.tensor(values, dtype=dtype)

    lhs = make_tensor(lhs_dtype)
    rhs = make_tensor(rhs_dtype, denominator=True)
    expected = torch._foreach_div([lhs], [rhs])[0]

    with track_neuron_ops():
        actual = torch._foreach_div([lhs.to("neuron")], [rhs.to("neuron")])[0]
        assert_op_runs_on_neuron("_foreach_div")

    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual.cpu(), expected, equal_nan=True, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("inplace", [False, True])
def test_foreach_list_bool_subtraction_raises(inplace):
    """Bool foreach subtraction rejects the same inputs as Tensor.sub."""
    tensors = [torch.tensor([False, True], dtype=torch.bool, device="neuron")]
    other = [torch.tensor([True, False], dtype=torch.bool, device="neuron")]
    op = torch._foreach_sub_ if inplace else torch._foreach_sub

    with pytest.raises(RuntimeError, match="Subtraction, the `-` operator"):
        op(tensors, other)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
@pytest.mark.parametrize("num_tensors", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_scalarlist(op_name, num_tensors, dtype):
    """Test foreach operations with scalar list"""

    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    tensors_cpu = [torch.randn(10, dtype=dtype) for _ in range(num_tensors)] + [
        torch.randn(256, dtype=dtype)
    ]
    scalars = [1.5 + i * 0.5 for i in range(num_tensors + 1)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, scalars)
    with track_neuron_ops():
        result_neuron = op(tensors_neuron, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # in-place
    tensors_cpu_copy = [t.clone() for t in tensors_cpu]
    tensors_neuron_copy = [t.clone() for t in tensors_neuron]
    op_(tensors_cpu_copy, scalars)
    with track_neuron_ops():
        op_(tensors_neuron_copy, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(tensors_cpu_copy, tensors_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
@pytest.mark.parametrize(
    "tensor_dtype,scalar_dtype",
    [
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
    ],
)
def test_foreach_tensor(op_name, tensor_dtype, scalar_dtype):
    """Test foreach operations with scalar tensor"""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    tensors_cpu = [torch.randn(10, 8, dtype=tensor_dtype), torch.randn(256, dtype=tensor_dtype)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    res_cpu = op(tensors_cpu, torch.tensor(0.5, dtype=scalar_dtype))
    with track_neuron_ops():
        res_neuron = op(tensors_neuron, torch.tensor(0.5, dtype=scalar_dtype, device="neuron"))
        assert_op_runs_on_neuron(f"_foreach_{op_name}")
    for r_cpu, r_neuron in zip(res_cpu, res_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # inplace
    tensors_cpu_copy = [t.clone() for t in tensors_cpu]
    tensors_neuron_copy = [t.clone() for t in tensors_neuron]
    op_(tensors_cpu_copy, torch.tensor(0.5, dtype=scalar_dtype))
    with track_neuron_ops():
        op_(tensors_neuron_copy, torch.tensor(0.5, dtype=scalar_dtype, device="neuron"))
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(tensors_cpu_copy, tensors_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@assert_raises(RuntimeError, match="Tensor list must have same number of elements as scalar list")
def test_foreach_add_scalarlist_mismatched_length():
    """Test foreach add with mismatched tensor and scalar list lengths"""

    tensors = [torch.randn(10).to("neuron") for _ in range(3)]
    scalars = [1.0, 2.0]

    torch._foreach_add(tensors, scalars)


@assert_raises(RuntimeError, match="Tensor lists must have the same number of tensors, got 3 and 2")
def test_foreach_add_list_mismatched_length():
    """Test foreach add with mismatched tensor list lengths"""

    tensors1 = [torch.randn(10).to("neuron") for _ in range(3)]
    tensors2 = [torch.randn(10).to("neuron") for _ in range(2)]

    torch._foreach_add(tensors1, tensors2)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_norm(ord, dtype):
    """Test foreach norm operation"""
    torch.manual_seed(42)
    tensors_cpu = [
        torch.randn(10, dtype=dtype),
        torch.randn(5, 3, dtype=dtype),
        torch.randn(256, dtype=dtype),
        torch.randn(16, 16, dtype=dtype),
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    with track_neuron_ops():
        result_neuron = torch._foreach_norm(tensors_neuron, ord)
        assert_op_runs_on_neuron("_foreach_norm")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        rtol, atol = (1e-2, 1e-2) if dtype == torch.float16 else (1e-4, 1e-4)
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=rtol, atol=atol)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_norm_dtype_conversion(ord, dtype):
    """Test foreach norm operation with dtype conversion"""

    tensors_cpu = [
        torch.randn(10, dtype=dtype),
        torch.randn(5, 3, dtype=dtype),
        torch.randn(256, dtype=dtype),
        torch.randn(16, 16, dtype=dtype),
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    # Test with dtype conversion
    output_dtype = torch.float32 if dtype == torch.float16 else torch.float64
    result_cpu_converted = torch._foreach_norm(tensors_cpu, ord, dtype=output_dtype)
    with track_neuron_ops():
        result_neuron_converted = torch._foreach_norm(tensors_neuron, ord, dtype=output_dtype)
        assert_op_runs_on_neuron("_foreach_norm")

    for r_cpu, r_neuron in zip(result_cpu_converted, result_neuron_converted, strict=False):
        assert r_neuron.dtype == output_dtype
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-5, atol=1e-5)


def test_nonzero_dim_tensor():
    """Test that foreach_add with non-scalar tensor raises the same exception
    on both CPU and neuron"""

    num_tensors = 8
    tensor_size = (500, 500)
    dtype = torch.float32

    tensors_list = [
        torch.randn(tensor_size, dtype=dtype, device="neuron") * (i + 1) for i in range(num_tensors)
    ]
    single_tensor = torch.randn(tensor_size, dtype=dtype, device="neuron") * 2.5

    tensors_list_cpu = [
        torch.randn(tensor_size, dtype=dtype, device="cpu") * (i + 1) for i in range(num_tensors)
    ]
    single_tensor_cpu = torch.randn(tensor_size, dtype=dtype, device="cpu") * 2.5
    neuron_error = None
    try:
        torch._foreach_add_(tensors_list, single_tensor, alpha=0.2)
    except Exception as e:
        neuron_error = str(e)

    cpu_error = None
    try:
        torch._foreach_add_(tensors_list_cpu, single_tensor_cpu, alpha=0.2)
    except Exception as e:
        cpu_error = str(e)

    # assert both raised errors and they are the same
    assert neuron_error is not None, "Neuron should have raised an error"
    assert (
        neuron_error == cpu_error
    ), f"Error messages differ: neuron='{neuron_error}', cpu='{cpu_error}'"


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_binary_empty(op_name):
    """Test foreach binary operations with empty tensors"""
    op_ = getattr(torch, f"_foreach_{op_name}_")

    size0_tensors = [torch.empty(0) for _ in range(3)]
    size0_tensors_neuron = [t.clone().to("neuron") for t in size0_tensors]

    op_(size0_tensors, size0_tensors)
    with track_neuron_ops():
        op_(size0_tensors_neuron, size0_tensors_neuron)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(size0_tensors, size0_tensors_neuron, strict=False):
        assert t_cpu.shape == t_neuron.shape
        assert t_cpu.numel() == 0 and t_neuron.numel() == 0


def test_foreach_norm_empty():
    """Test foreach norm with empty tensors"""
    size0_tensors = [torch.empty(0) for _ in range(3)]
    size0_tensors_neuron = [t.clone().to("neuron") for t in size0_tensors]

    result_cpu = torch._foreach_norm(size0_tensors)
    with track_neuron_ops():
        result_neuron = torch._foreach_norm(size0_tensors_neuron)
        assert_op_runs_on_neuron("_foreach_norm")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert r_cpu.item() == 0.0
        assert r_neuron.cpu().item() == 0.0


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_mixed_empty_nonempty(op_name):
    """Test foreach with mix of empty and non-empty tensors"""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    mixed_tensors = [torch.randn(5), torch.empty(0), torch.randn(3)]
    mixed_tensors_neuron = [t.clone().to("neuron") for t in mixed_tensors]

    # list
    result_cpu = op(mixed_tensors, mixed_tensors)
    with track_neuron_ops():
        result_neuron = op(mixed_tensors_neuron, mixed_tensors_neuron)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")
    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert r_cpu.shape == r_neuron.shape
        if r_cpu.numel() > 0:
            torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # list in place
    mixed_cpu_copy = [t.clone() for t in mixed_tensors]
    mixed_neuron_copy = [t.clone() for t in mixed_tensors_neuron]
    op_(mixed_cpu_copy, mixed_tensors)
    with track_neuron_ops():
        op_(mixed_neuron_copy, mixed_tensors_neuron)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(mixed_cpu_copy, mixed_neuron_copy, strict=False):
        assert t_cpu.shape == t_neuron.shape
        if t_cpu.numel() > 0:
            torch.testing.assert_close(t_neuron.cpu(), t_cpu)

    # scalar
    result_cpu = op(mixed_tensors, 2.5)
    with track_neuron_ops():
        result_neuron = op(mixed_tensors_neuron, 2.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")
    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert r_cpu.shape == r_neuron.shape
        if r_cpu.numel() > 0:
            torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # scalar inplace
    mixed_cpu_copy = [t.clone() for t in mixed_tensors]
    mixed_neuron_copy = [t.clone() for t in mixed_tensors_neuron]
    op_(mixed_cpu_copy, 2.5)
    with track_neuron_ops():
        op_(mixed_neuron_copy, 2.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(mixed_cpu_copy, mixed_neuron_copy, strict=False):
        assert t_cpu.shape == t_neuron.shape
        if t_cpu.numel() > 0:
            torch.testing.assert_close(t_neuron.cpu(), t_cpu)

    # scalarlist
    scalars = [1.0, 2.0, 3.0]
    result_cpu = op(mixed_tensors, scalars)
    with track_neuron_ops():
        result_neuron = op(mixed_tensors_neuron, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")
    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert r_cpu.shape == r_neuron.shape
        if r_cpu.numel() > 0:
            torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # scalarlist inplace
    mixed_cpu_copy = [t.clone() for t in mixed_tensors]
    mixed_neuron_copy = [t.clone() for t in mixed_tensors_neuron]
    op_(mixed_cpu_copy, scalars)
    with track_neuron_ops():
        op_(mixed_neuron_copy, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(mixed_cpu_copy, mixed_neuron_copy, strict=False):
        assert t_cpu.shape == t_neuron.shape
        if t_cpu.numel() > 0:
            torch.testing.assert_close(t_neuron.cpu(), t_cpu)

    # tensor
    scalar_tensor = torch.tensor(1.5)
    result_cpu = op(mixed_tensors, scalar_tensor)
    with track_neuron_ops():
        result_neuron = op(mixed_tensors_neuron, scalar_tensor.to("neuron"))
        assert_op_runs_on_neuron(f"_foreach_{op_name}")
    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert r_cpu.shape == r_neuron.shape
        if r_cpu.numel() > 0:
            torch.testing.assert_close(r_neuron.cpu(), r_cpu)

    # tensor inplace
    mixed_cpu_copy = [t.clone() for t in mixed_tensors]
    mixed_neuron_copy = [t.clone() for t in mixed_tensors_neuron]
    op_(mixed_cpu_copy, scalar_tensor)
    with track_neuron_ops():
        op_(mixed_neuron_copy, scalar_tensor.to("neuron"))
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")
    for t_cpu, t_neuron in zip(mixed_cpu_copy, mixed_neuron_copy, strict=False):
        assert t_cpu.shape == t_neuron.shape
        if t_cpu.numel() > 0:
            torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
@pytest.mark.parametrize(
    "second_arg_fn",
    [
        pytest.param(lambda t: t, id="list"),
        pytest.param(lambda t: 2, id="scalar"),
        pytest.param(lambda t: [2, 3], id="scalarlist"),
        pytest.param(lambda t: torch.tensor(2).to(t[0].device), id="tensor"),
    ],
)
def test_foreach_mixed_empty_dtype_promotion(op_name, second_arg_fn):
    """Test foreach with empty tensors that require dtype promotion (e.g., int div -> float)."""
    op = getattr(torch, f"_foreach_{op_name}")

    mixed_tensors = [torch.tensor([1, 2, 3], dtype=torch.int32), torch.empty(0, dtype=torch.int32)]
    mixed_tensors_neuron = [t.clone().to("neuron") for t in mixed_tensors]

    result_cpu = op(mixed_tensors, second_arg_fn(mixed_tensors))
    result_neuron = op(mixed_tensors_neuron, second_arg_fn(mixed_tensors_neuron))

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        assert (
            r_cpu.shape == r_neuron.shape
        ), f"shape mismatch: cpu={r_cpu.shape}, neuron={r_neuron.shape}"
        assert (
            r_cpu.dtype == r_neuron.dtype
        ), f"dtype mismatch: cpu={r_cpu.dtype}, neuron={r_neuron.dtype}"
        if r_cpu.numel() > 0:
            torch.testing.assert_close(r_neuron.cpu(), r_cpu)


@pytest.mark.parametrize(
    "second_arg_fn",
    [
        pytest.param(lambda t: 3, id="scalar"),
        pytest.param(lambda t: [3], id="scalarlist"),
        pytest.param(lambda t: [t[0].clone()], id="list"),
        pytest.param(lambda t: torch.tensor(3, device=t[0].device), id="tensor"),
    ],
)
@assert_raises(RuntimeError, match="can't be cast to the desired output type")
def test_foreach_div_inplace_int_raises(second_arg_fn):
    """Test that inplace foreach_div_ on integer tensors raises, matching CPU."""
    t = [torch.tensor([4, 6], dtype=torch.int32, device="neuron")]
    with track_neuron_ops():
        torch._foreach_div_(t, second_arg_fn(t))


def test_foreach_div_inplace_validation_preserves_scalarlist_length_error():
    """Structural validation precedes integral division errors."""
    validate = _make_div_inplace_validator("scalarlist")
    tensors = [torch.tensor([4, 6], dtype=torch.int32)]

    with pytest.raises(
        RuntimeError,
        match="Tensor list must have same number of elements as scalar list",
    ):
        validate(tensors, [])


def test_foreach_div_inplace_validation_preserves_list_length_error():
    validate = _make_div_inplace_validator("list")
    tensors = [torch.tensor([4, 6], dtype=torch.int32)]

    with pytest.raises(
        RuntimeError,
        match="Tensor lists must have the same number of tensors, got 1 and 2",
    ):
        validate(tensors, [torch.ones(1), torch.ones(1)])


def test_foreach_div_inplace_validation_preserves_broadcast_error():
    validate = _make_div_inplace_validator("list")
    tensors = [torch.zeros(10, 10, dtype=torch.int32)]
    other = [torch.ones(11, 11)]

    with pytest.raises(
        RuntimeError,
        match=(
            r"The size of tensor a \(10\) must match the size of tensor b \(11\) "
            r"at non-singleton dimension 1"
        ),
    ):
        validate(tensors, other)


def test_foreach_div_inplace_validation_preserves_empty_broadcast_error():
    validate = _make_div_inplace_validator("list")
    tensors = [torch.empty(0, 10, dtype=torch.int32)]
    other = [torch.empty(0, 11)]

    with pytest.raises(
        RuntimeError,
        match=(
            r"The size of tensor a \(10\) must match the size of tensor b \(11\) "
            r"at non-singleton dimension 1"
        ),
    ):
        validate(tensors, other)


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.int8, torch.int16, torch.int32, torch.int64],
)
def test_foreach_div_inplace_dispatch_preserves_scalarlist_length_error(dtype):
    tensors = [torch.ones(2, dtype=dtype, device="neuron")]

    with pytest.raises(
        RuntimeError,
        match="Tensor list must have same number of elements as scalar list",
    ):
        torch._foreach_div_(tensors, [])


def test_foreach_div_inplace_validation_checks_tensor_scalar_first():
    validate = _make_div_inplace_validator("tensor")
    tensors = [torch.tensor([4, 6], dtype=torch.int32)]

    with pytest.raises(RuntimeError, match="scalar tensor expected to be 0 dim"):
        validate(tensors, torch.ones(2))


def test_foreach_div_inplace_validation_does_not_mutate_inputs():
    validate = _make_div_inplace_validator("list")
    tensors = [torch.tensor([4, 6], dtype=torch.int32)]
    other = [torch.ones((), device="meta", dtype=torch.int32)]
    original = other[0]

    with pytest.raises(RuntimeError, match="can't be cast"):
        validate(tensors, other)

    assert other[0] is original


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64],
)
def test_foreach_div_inplace_validation_uses_backend_dtype_names(dtype):
    tensors = [torch.ones(2, dtype=dtype)]
    other = [torch.ones(2, dtype=dtype)]

    with pytest.raises(
        RuntimeError,
        match=(
            rf"result type {torch.get_default_dtype()} can't be cast to "
            rf"the desired output type {dtype}"
        ),
    ):
        _make_div_inplace_validator("list")(tensors, other)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_inplace_all_empty_after_nonempty(op_name):
    """Test inplace foreach with all-empty tensors after a non-empty call.

    The kernel is created on the first (non-empty) call and reused on subsequent
    calls. The empty case must not crash due to a stale cached torch_fn.
    """
    op_ = getattr(torch, f"_foreach_{op_name}_")

    # First call with non-empty tensors (creates the kernel)
    nonempty = [torch.randn(4, device="neuron") for _ in range(3)]
    nonempty_cpu = [t.clone().cpu() for t in nonempty]
    op_(nonempty, 2.0)
    op_(nonempty_cpu, 2.0)
    for t_cpu, t_neuron in zip(nonempty_cpu, nonempty, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)

    # Second call with all-empty tensors (reuses the kernel) — must not raise
    empty = [torch.empty(0, device="neuron") for _ in range(3)]
    op_(empty, 2.0)
    for t in empty:
        assert t.numel() == 0


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_inplace_nonempty_after_empty(op_name):
    """Test inplace foreach with non-empty tensors after an all-empty call.

    The empty case must not poison the cached kernel with a no-op torch_fn.
    A subsequent non-empty call must still compute correctly.
    """
    op_ = getattr(torch, f"_foreach_{op_name}_")

    # First call with all-empty tensors
    empty = [torch.empty(0, device="neuron") for _ in range(3)]
    op_(empty, 2.0)

    # Second call with non-empty tensors — must compute correctly
    nonempty = [torch.randn(4, device="neuron") for _ in range(3)]
    nonempty_cpu = [t.clone().cpu() for t in nonempty]
    op_(nonempty, 2.0)
    op_(nonempty_cpu, 2.0)
    for t_cpu, t_neuron in zip(nonempty_cpu, nonempty, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


def test_foreach_returns_new_objects():
    """Test that foreach operations return new objects, not input objects"""
    # Mixed empty and non-empty tensors
    mixed = [torch.randn(5), torch.empty(0), torch.randn(3)]
    mixed_neuron = [t.clone().to("neuron") for t in mixed]

    # Test out-of-place operation
    results = torch._foreach_add(mixed_neuron, 1.0)

    # Check that results are different objects from inputs
    for i, (inp, res) in enumerate(zip(mixed_neuron, results, strict=False)):
        assert inp is not res, f"Result[{i}] should be a new object, not the same as input"
        print(f"Input[{i}] id: {id(inp)}, Result[{i}] id: {id(res)}, Same: {inp is res}")


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_non_divisible_by_p_size(op_name):
    """Test foreach operations with tensor sizes not divisible by P_SIZE (128)."""
    op = getattr(torch, f"_foreach_{op_name}")

    # Sizes that require padding: 200 elements needs padding to 256 (128*2)
    tensors_cpu = [torch.randn(200), torch.randn(50, 5), torch.randn(10, 10, 3)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, 2.5)
    with track_neuron_ops():
        result_neuron = op(tensors_neuron, 2.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
def test_foreach_norm_non_divisible_by_p_size(ord):
    """Test foreach norm with tensor sizes not divisible by P_SIZE (128)."""
    # Sizes that require padding: 200 elements needs padding to 256 (128*2)
    tensors_cpu = [torch.randn(200), torch.randn(50, 5), torch.randn(10, 10, 3)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    with track_neuron_ops():
        result_neuron = torch._foreach_norm(tensors_neuron, ord)
        assert_op_runs_on_neuron("_foreach_norm")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        # Relaxed tolerance due to different reduction order in NKI vs CPU
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
def test_foreach_norm_non_contiguous(ord):
    """Test foreach norm with non-contiguous tensors (e.g., from transpose)."""
    torch.manual_seed(42)
    tensors_cpu = [
        torch.randn(16, 16).t(),  # transposed, non-contiguous, NKI path
        torch.randn(256, 2)[:, 0],  # sliced, non-contiguous, NKI path
        torch.randn(8, 20).t(),  # transposed, non-contiguous, NKI path
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    with track_neuron_ops():
        result_neuron = torch._foreach_norm(tensors_neuron, ord)
        assert_op_runs_on_neuron("_foreach_norm")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_scalar_boundary_sizes(op_name):
    """Test foreach scalar ops at P_SIZE boundary (127, 128, 129, 255, 256)."""
    torch.manual_seed(42)
    op = getattr(torch, f"_foreach_{op_name}")
    tensors_cpu = [torch.randn(n) for n in [127, 128, 129, 255, 256]]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, 3.0)
    with track_neuron_ops():
        result_neuron = op(tensors_neuron, 3.0)

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
def test_foreach_norm_boundary_sizes(ord):
    """Test foreach norm at P_SIZE boundary (127, 128, 129, 255, 256)."""
    torch.manual_seed(42)
    tensors_cpu = [torch.randn(n) for n in [127, 128, 129, 255, 256]]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    with track_neuron_ops():
        result_neuron = torch._foreach_norm(tensors_neuron, ord)

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("op_name", ["add", "mul", "sub", "div"])
def test_foreach_scalar_tensor_input(op_name):
    """Test foreach ops with 0-dim scalar tensor input (numel=1, ndim=0)."""
    op = getattr(torch, f"_foreach_{op_name}")
    tensors_cpu = [torch.tensor(3.0), torch.randn(256)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, 2.0)
    result_neuron = op(tensors_neuron, 2.0)

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu)


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_foreach_scalar_inplace_0dim_half_first(op_name, dtype):
    """In-place foreach ops accept a float scalar when the first tensor is 0-dim bf16 or f16."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    tensors_cpu = [torch.randn((), dtype=dtype), torch.randn(8, dtype=dtype)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    op_(tensors_cpu, 1.5)
    with track_neuron_ops():
        op_(tensors_neuron, 1.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(tensors_cpu, tensors_neuron, strict=True):
        assert t_neuron.dtype == dtype
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["add", "mul"])
@pytest.mark.parametrize(
    "dtype,scalar,out_name", [(torch.int32, 1.5, "Int"), (torch.bool, 1, "Bool")]
)
def test_foreach_scalar_inplace_0dim_first_rejects_cast(op_name, dtype, scalar, out_name):
    """The ops reject a scalar of a higher dtype category for a 0-dim first tensor, as on CPU."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    tensors = [torch.ones((), dtype=dtype), torch.ones(8, dtype=dtype)]
    match = f"can't be cast to the desired output type {out_name}"

    with pytest.raises(RuntimeError, match=match):
        op_(tensors, scalar)
    with pytest.raises(RuntimeError, match=match):
        op_([t.to("neuron") for t in tensors], scalar)


@pytest.mark.parametrize("op_name", ["add", "mul"])
@pytest.mark.parametrize(
    "first,second",
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float32)],
    ids=["f16_bf16", "bf16_f32"],
)
def test_foreach_scalar_inplace_0dim_first_mixed_float(op_name, first, second):
    """In-place ops keep the values and dtype of each tensor in a mixed float list, as on CPU."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    tensors_cpu = [torch.randn((), dtype=first), torch.randn(8, dtype=second) * 1e5]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    op_(tensors_cpu, 1.5)
    with track_neuron_ops():
        op_(tensors_neuron, 1.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(tensors_cpu, tensors_neuron, strict=True):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["add", "mul"])
def test_foreach_scalar_inplace_mixed_dtype_rejects_cast(op_name):
    """In-place ops check each tensor with the scalar, not only tensors[0], as on CPU."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    tensors = [torch.ones((), dtype=torch.bfloat16), torch.ones(8, dtype=torch.int32)]
    match = "can't be cast to the desired output type Int"

    with pytest.raises(RuntimeError, match=match):
        op_([t.clone() for t in tensors], 1.5)
    with pytest.raises(RuntimeError, match=match):
        op_([t.to("neuron") for t in tensors], 1.5)


@pytest.mark.parametrize("op_name", ["addcmul", "addcdiv"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_foreach_addcop_inplace_0dim_half_first(op_name, dtype):
    """In-place addcmul_ and addcdiv_ accept a float value when self[0] is 0-dim bf16 or f16."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    shapes = [(), (8,)]
    self_cpu = [torch.randn(s, dtype=dtype) for s in shapes]
    t1_cpu = [torch.randn(s, dtype=dtype) for s in shapes]
    t2_cpu = [torch.rand(s, dtype=dtype) + 1.0 for s in shapes]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    t1_neuron = [t.to("neuron") for t in t1_cpu]
    t2_neuron = [t.to("neuron") for t in t2_cpu]

    op_(self_cpu, t1_cpu, t2_cpu, value=0.5)
    with track_neuron_ops():
        op_(self_neuron, t1_neuron, t2_neuron, value=0.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(self_cpu, self_neuron, strict=True):
        assert t_neuron.dtype == dtype
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


@pytest.mark.parametrize("op_name", ["addcmul", "addcdiv"])
@pytest.mark.parametrize(
    "first,second",
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float32)],
    ids=["f16_bf16", "bf16_f32"],
)
def test_foreach_addcop_inplace_0dim_first_mixed_float(op_name, first, second):
    """In-place addcmul_ and addcdiv_ keep the values and dtype of each tensor of a mixed list."""
    op_ = getattr(torch, f"_foreach_{op_name}_")
    self_cpu = [torch.randn((), dtype=first), torch.randn(8, dtype=second) * 1e5]
    t1_cpu = [torch.randn(t.shape, dtype=t.dtype) for t in self_cpu]
    t2_cpu = [torch.rand(t.shape, dtype=t.dtype) + 1.0 for t in self_cpu]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    t1_neuron = [t.to("neuron") for t in t1_cpu]
    t2_neuron = [t.to("neuron") for t in t2_cpu]

    op_(self_cpu, t1_cpu, t2_cpu, value=0.5)
    with track_neuron_ops():
        op_(self_neuron, t1_neuron, t2_neuron, value=0.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(self_cpu, self_neuron, strict=True):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu)


def test_foreach_addcmul_inplace_mixed_dtype_rejects_float_value():
    """In-place addcmul_ rejects a float value for an int tensor after tensors[0].

    CPU casts the value to int and accepts the call. The Neuron wrapper computes in float, thus
    the op gives an error and not an incorrect value.
    """
    tensors = [torch.ones((), dtype=torch.bfloat16), torch.ones(8, dtype=torch.int32)]
    t1 = [torch.full(t.shape, 3, dtype=t.dtype).to("neuron") for t in tensors]
    t2 = [torch.ones(t.shape, dtype=t.dtype).to("neuron") for t in tensors]

    with pytest.raises(RuntimeError, match="can't be cast to the desired output type Int"):
        torch._foreach_addcmul_([t.to("neuron") for t in tensors], t1, t2, value=0.5)


def test_adamw_foreach_step_0dim_bf16_first_param():
    """A foreach AdamW step gives the same result as CPU when the first bf16 param is 0-dim."""
    params_cpu = [
        torch.nn.Parameter(torch.randn((), dtype=torch.bfloat16)),
        torch.nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16)),
    ]
    params_neuron = [torch.nn.Parameter(p.detach().to("neuron")) for p in params_cpu]
    for p_cpu, p_neuron in zip(params_cpu, params_neuron, strict=True):
        p_cpu.grad = torch.randn_like(p_cpu)
        p_neuron.grad = p_cpu.grad.to("neuron")

    torch.optim.AdamW(params_cpu, lr=0.1, foreach=True).step()
    with track_neuron_ops():
        torch.optim.AdamW(params_neuron, lr=0.1, foreach=True).step()
        assert_op_runs_on_neuron("_foreach_mul_")

    for p_cpu, p_neuron in zip(params_cpu, params_neuron, strict=True):
        torch.testing.assert_close(p_neuron.detach().cpu(), p_cpu.detach())


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
def test_foreach_norm_scalar_tensor_input(ord):
    """Test foreach norm with 0-dim scalar tensor input (numel=1, ndim=0)."""
    tensors_cpu = [torch.tensor(3.0), torch.randn(256)]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    result_neuron = torch._foreach_norm(tensors_neuron, ord)

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ord", [1, 2, float("inf")])
def test_foreach_norm_output_shape_all_tensor_types(ord):
    """Output shape must match CPU for every tensor type handled by foreach_norm_nki.

    Covers inputs:
      - 0-dim scalar (numel=1, ndim=0)  — scalar fast-path
      - 1-dim, size not divisible by P_SIZE=128  — NKI padding path
      - non-contiguous (transposed) tensor  — NKI contiguous copy path
      - tensor with size at P_SIZE boundary (128)  — NKI boundary path
      - multi-dim tensor  — standard NKI path

    Empty tensor (numel=0) is excluded — it has its own test (test_foreach_norm_empty)
    and inf norm on empty is undefined on CPU, which would complicate parametrization.

    Regression: before the fix, the scalar fast-path returned a 1-dim tensor
    instead of 0-dim, causing shape mismatches in downstream ops (e.g. FSDP
    gradient norm clipping).
    """
    tensors_cpu = [
        torch.tensor(-3.0),  # 0-dim scalar, negative value
        torch.randn(200),  # not divisible by P_SIZE=128
        torch.randn(16, 16).t(),  # non-contiguous (transposed)
        torch.randn(128),  # exactly P_SIZE boundary
        torch.randn(5, 3),  # normal multi-dim
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_norm(tensors_cpu, ord)
    result_neuron = torch._foreach_norm(tensors_neuron, ord)

    for i, (r_cpu, r_neuron) in enumerate(zip(result_cpu, result_neuron, strict=False)):
        r_neuron = r_neuron.cpu()
        assert (
            r_neuron.shape == r_cpu.shape
        ), f"tensor[{i}] shape mismatch: neuron={r_neuron.shape}, cpu={r_cpu.shape}"
        torch.testing.assert_close(r_neuron, r_cpu, rtol=1e-4, atol=1e-4)


# --- Tests for foreach_sqrt ---


@pytest.mark.parametrize("num_tensors", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_sqrt(num_tensors, dtype):
    """Test foreach sqrt operation."""
    tensors_cpu = [torch.rand(10, dtype=dtype) + 0.1 for _ in range(num_tensors)] + [
        torch.rand(256, dtype=dtype) + 0.1
    ]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_sqrt(tensors_cpu)
    with track_neuron_ops():
        result_neuron = torch._foreach_sqrt(tensors_neuron)
        assert_op_runs_on_neuron("_foreach_sqrt")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    tensors_cpu_copy = [t.clone() for t in tensors_cpu]
    tensors_neuron_copy = [t.clone() for t in tensors_neuron]
    torch._foreach_sqrt_(tensors_cpu_copy)
    with track_neuron_ops():
        torch._foreach_sqrt_(tensors_neuron_copy)
        assert_op_runs_on_neuron("_foreach_sqrt_")

    for t_cpu, t_neuron in zip(tensors_cpu_copy, tensors_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


def test_foreach_sqrt_boundary_sizes():
    """Test foreach sqrt at P_SIZE boundary."""
    tensors_cpu = [torch.rand(n) + 0.1 for n in [127, 128, 129, 255, 256]]
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    result_cpu = torch._foreach_sqrt(tensors_cpu)
    with track_neuron_ops():
        result_neuron = torch._foreach_sqrt(tensors_neuron)

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-4, atol=1e-4)


def test_foreach_sqrt_empty():
    """Test foreach sqrt with empty tensors."""
    empty = [torch.empty(0) for _ in range(3)]
    empty_neuron = [t.clone().to("neuron") for t in empty]

    torch._foreach_sqrt_(empty_neuron)
    for t in empty_neuron:
        assert t.numel() == 0


# --- Tests for foreach_addcdiv / foreach_addcmul ---


@pytest.mark.parametrize("op_name", ["addcdiv", "addcmul"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_addcop_scalar(op_name, dtype):
    """Test foreach addcdiv/addcmul with scalar value."""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    self_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    t1_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    t2_cpu = [torch.randn(10, dtype=dtype) + 1.0, torch.randn(256, dtype=dtype) + 1.0]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    t1_neuron = [t.clone().to("neuron") for t in t1_cpu]
    t2_neuron = [t.clone().to("neuron") for t in t2_cpu]

    result_cpu = op(self_cpu, t1_cpu, t2_cpu, value=0.5)
    with track_neuron_ops():
        result_neuron = op(self_neuron, t1_neuron, t2_neuron, value=0.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    op_(self_cpu_copy, t1_cpu, t2_cpu, value=0.5)
    with track_neuron_ops():
        op_(self_neuron_copy, t1_neuron, t2_neuron, value=0.5)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("op_name", ["addcdiv", "addcmul"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_addcop_scalarlist(op_name, dtype):
    """Test foreach addcdiv/addcmul with scalar list."""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    self_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    t1_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    t2_cpu = [torch.randn(10, dtype=dtype) + 1.0, torch.randn(256, dtype=dtype) + 1.0]
    scalars = [0.5, 1.5]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    t1_neuron = [t.clone().to("neuron") for t in t1_cpu]
    t2_neuron = [t.clone().to("neuron") for t in t2_cpu]

    result_cpu = op(self_cpu, t1_cpu, t2_cpu, scalars)
    with track_neuron_ops():
        result_neuron = op(self_neuron, t1_neuron, t2_neuron, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    op_(self_cpu_copy, t1_cpu, t2_cpu, scalars)
    with track_neuron_ops():
        op_(self_neuron_copy, t1_neuron, t2_neuron, scalars)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("op_name", ["addcdiv", "addcmul"])
def test_foreach_addcop_tensor(op_name):
    """Test foreach addcdiv/addcmul with scalar tensor."""
    op = getattr(torch, f"_foreach_{op_name}")
    op_ = getattr(torch, f"_foreach_{op_name}_")

    self_cpu = [torch.randn(10), torch.randn(256)]
    t1_cpu = [torch.randn(10), torch.randn(256)]
    t2_cpu = [torch.randn(10) + 1.0, torch.randn(256) + 1.0]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    t1_neuron = [t.clone().to("neuron") for t in t1_cpu]
    t2_neuron = [t.clone().to("neuron") for t in t2_cpu]

    scalar_tensor_cpu = torch.tensor([0.5, 0.3])
    scalar_tensor_neuron = scalar_tensor_cpu.clone().to("neuron")

    result_cpu = op(self_cpu, t1_cpu, t2_cpu, scalar_tensor_cpu)
    with track_neuron_ops():
        result_neuron = op(self_neuron, t1_neuron, t2_neuron, scalar_tensor_neuron)
        assert_op_runs_on_neuron(f"_foreach_{op_name}")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    op_(self_cpu_copy, t1_cpu, t2_cpu, scalar_tensor_cpu)
    with track_neuron_ops():
        op_(self_neuron_copy, t1_neuron, t2_neuron, scalar_tensor_neuron)
        assert_op_runs_on_neuron(f"_foreach_{op_name}_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("op_name", ["addcdiv", "addcmul"])
def test_foreach_addcop_empty(op_name):
    """Test foreach addcdiv/addcmul with empty tensors."""
    op_ = getattr(torch, f"_foreach_{op_name}_")

    empty = [torch.empty(0, device="neuron") for _ in range(3)]
    t1 = [torch.empty(0, device="neuron") for _ in range(3)]
    t2 = [torch.empty(0, device="neuron") for _ in range(3)]

    op_(empty, t1, t2, value=0.5)
    for t in empty:
        assert t.numel() == 0


# --- Tests for foreach_lerp ---


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_lerp_scalar(dtype):
    """Test foreach lerp with scalar weight."""
    self_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    end_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    end_neuron = [t.clone().to("neuron") for t in end_cpu]

    result_cpu = torch._foreach_lerp(self_cpu, end_cpu, 0.3)
    with track_neuron_ops():
        result_neuron = torch._foreach_lerp(self_neuron, end_neuron, 0.3)
        assert_op_runs_on_neuron("_foreach_lerp")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    torch._foreach_lerp_(self_cpu_copy, end_cpu, 0.3)
    with track_neuron_ops():
        torch._foreach_lerp_(self_neuron_copy, end_neuron, 0.3)
        assert_op_runs_on_neuron("_foreach_lerp_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_foreach_lerp_list(dtype):
    """Test foreach lerp with tensor list weights."""
    self_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    end_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    weights_cpu = [torch.randn(10, dtype=dtype), torch.randn(256, dtype=dtype)]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    end_neuron = [t.clone().to("neuron") for t in end_cpu]
    weights_neuron = [t.clone().to("neuron") for t in weights_cpu]

    result_cpu = torch._foreach_lerp(self_cpu, end_cpu, weights_cpu)
    with track_neuron_ops():
        result_neuron = torch._foreach_lerp(self_neuron, end_neuron, weights_neuron)
        assert_op_runs_on_neuron("_foreach_lerp")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    torch._foreach_lerp_(self_cpu_copy, end_cpu, weights_cpu)
    with track_neuron_ops():
        torch._foreach_lerp_(self_neuron_copy, end_neuron, weights_neuron)
        assert_op_runs_on_neuron("_foreach_lerp_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


def test_foreach_lerp_scalarlist():
    """Test foreach lerp with scalar list weights."""
    self_cpu = [torch.randn(10), torch.randn(256)]
    end_cpu = [torch.randn(10), torch.randn(256)]
    weights = [0.2, 0.8]
    self_neuron = [t.clone().to("neuron") for t in self_cpu]
    end_neuron = [t.clone().to("neuron") for t in end_cpu]

    result_cpu = torch._foreach_lerp(self_cpu, end_cpu, weights)
    with track_neuron_ops():
        result_neuron = torch._foreach_lerp(self_neuron, end_neuron, weights)
        assert_op_runs_on_neuron("_foreach_lerp")

    for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
        torch.testing.assert_close(r_neuron.cpu(), r_cpu, rtol=1e-3, atol=1e-3)

    # in-place
    self_cpu_copy = [t.clone() for t in self_cpu]
    self_neuron_copy = [t.clone() for t in self_neuron]
    torch._foreach_lerp_(self_cpu_copy, end_cpu, weights)
    with track_neuron_ops():
        torch._foreach_lerp_(self_neuron_copy, end_neuron, weights)
        assert_op_runs_on_neuron("_foreach_lerp_")

    for t_cpu, t_neuron in zip(self_cpu_copy, self_neuron_copy, strict=False):
        torch.testing.assert_close(t_neuron.cpu(), t_cpu, rtol=1e-3, atol=1e-3)


def test_foreach_lerp_empty():
    """Test foreach lerp with empty tensors."""
    empty = [torch.empty(0, device="neuron") for _ in range(3)]
    end = [torch.empty(0, device="neuron") for _ in range(3)]

    torch._foreach_lerp_(empty, end, 0.5)
    for t in empty:
        assert t.numel() == 0


@pytest.mark.parametrize(
    "op_name,scalar,input_dtype",
    [
        ("div", 2, torch.int32),
        ("div", 2, torch.int64),
    ],
)
@pytest.mark.parametrize("shape", [(4, 4), (0,)])
def test_foreach_scalar_output_dtype_matches_cpu(op_name, scalar, input_dtype, shape):
    """Verify foreach scalar ops produce correct output dtype matching CPU behavior."""
    op = getattr(torch, f"_foreach_{op_name}")
    tensors_cpu = [torch.ones(shape, dtype=input_dtype)]
    tensors_neuron = [t.to("neuron") for t in tensors_cpu]

    result_cpu = op(tensors_cpu, scalar)
    result_neuron = op(tensors_neuron, scalar)

    assert result_neuron[0].dtype == result_cpu[0].dtype, (
        f"_foreach_{op_name}(shape={shape}, dtype={input_dtype}) "
        f"dtype mismatch: neuron={result_neuron[0].dtype}, cpu={result_cpu[0].dtype}"
    )


# ════════════════════════════════════════════════════════════
# PR: foreach integer dtype fixes
# ════════════════════════════════════════════════════════════


@pytest.mark.parametrize("op_name", ["add", "sub", "mul"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8])
def test_foreach_scalar_inplace_integer_float_scalar(op_name, dtype):
    """int_tensor._foreach_op_(float_scalar) should raise RuntimeError matching
    CPU behavior — PyTorch rejects inplace int+float because the float result
    can't be safely cast back to the int output tensor.

    On CPU: `Tensor.add_(int8, 0.883)` raises "result type Float can't be cast
    to the desired output type Char". Foreach ops should match this behavior
    for consistency with PyTorch spec.
    """
    op_ = getattr(torch, f"_foreach_{op_name}_")

    t_neuron = torch.tensor([-3, -1, 0, 1, 5], dtype=dtype, device="neuron")

    with pytest.raises(RuntimeError, match="can't be cast"):
        op_([t_neuron], 0.883)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_foreach_add_outplace_int_tensor_int_scalar(dtype):
    """_foreach_add(int_tensor, int_scalar) preserves int dtype."""
    t_cpu = [torch.tensor([1, 2, 3], dtype=dtype)]
    t_neuron = [t.to("neuron") for t in t_cpu]

    r_cpu = torch._foreach_add(t_cpu, 5)
    r_neuron = torch._foreach_add(t_neuron, 5)

    assert r_neuron[0].dtype == r_cpu[0].dtype
    torch.testing.assert_close(r_neuron[0].cpu(), r_cpu[0])


def test_foreach_add_int64_tensor_tensor_alpha():
    """int64 + int64 * alpha preserves int64 (tests NKI int64 downcast+upcast roundtrip).

    NKI hardware doesn't support int64 natively, so internal computation downcasts
    to int32. The cast-back in foreach_list_nki ensures the user-visible output
    preserves int64.
    """
    t1_cpu = [torch.tensor([1, 2, 3], dtype=torch.int64)]
    t2_cpu = [torch.tensor([4, 5, 6], dtype=torch.int64)]
    t1_neuron = [t.to("neuron") for t in t1_cpu]
    t2_neuron = [t.to("neuron") for t in t2_cpu]

    r_cpu = torch._foreach_add(t1_cpu, t2_cpu, alpha=3)
    r_neuron = torch._foreach_add(t1_neuron, t2_neuron, alpha=3)

    assert r_neuron[0].dtype == torch.int64
    torch.testing.assert_close(r_neuron[0].cpu(), r_cpu[0])


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32])
def test_foreach_add_inplace_empty_tensor_float_scalar_raises(dtype):
    """_foreach_add_(int_tensors, float_scalar) raises when any tensor is empty,
    matching CPU behavior.

    CPU raises "result type Float can't be cast to desired output type X" for
    any integer tensor + float scalar inplace. Neuron's non-zero tensor path
    succeeds silently (kernel handles it), but zero-sized tensors go through
    a different path that raises. Our _check_empty_inplace_casting guard ensures
    _foreach_add_ consistently raises when any tensor is empty + float scalar,
    matching the ref's per-element Tensor.add_ behavior.
    """
    tensors = [
        torch.tensor([], dtype=dtype, device="neuron"),
        torch.tensor([1, 2, 3], dtype=dtype, device="neuron"),
    ]
    with pytest.raises(RuntimeError, match="can't be cast"):
        torch._foreach_add_(tensors, 0.447)


@pytest.mark.parametrize("op_name", ["add", "sub", "mul"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32])
def test_foreach_scalarlist_inplace_integer_float_scalar(op_name, dtype):
    """int_tensor._foreach_op_(float_scalarlist) should raise RuntimeError
    matching CPU per-element behavior — PyTorch rejects inplace int+float.
    """
    op_ = getattr(torch, f"_foreach_{op_name}_")

    scalars = [0.5, 0.883, 1.25]
    t_neuron = [torch.tensor([-3, -1, 5], dtype=dtype, device="neuron") for _ in range(3)]

    with pytest.raises(RuntimeError, match="can't be cast"):
        op_(t_neuron, scalars)


# --- Shape validation tests ---


def test_foreach_list_mismatched_shapes_raises():
    """_foreach_add with non-broadcastable shapes should raise RuntimeError."""
    t1 = [torch.zeros(10, 10, device="neuron", dtype=torch.int32) for _ in range(3)]
    t2 = [torch.ones(11, 11, device="neuron", dtype=torch.int32) for _ in range(3)]
    with pytest.raises(RuntimeError, match="size of tensor a"):
        torch._foreach_add(t1, t2)


def test_foreach_list_broadcastable_shapes_succeeds():
    """_foreach_add with broadcastable shapes should succeed via MLIR fallback."""
    t1 = [torch.ones(3, 4, device="neuron", dtype=torch.float32)]
    t2 = [torch.ones(1, 4, device="neuron", dtype=torch.float32) * 2]
    result = torch._foreach_add(t1, t2)
    assert result[0].shape == (3, 4)
    assert torch.allclose(result[0].cpu(), torch.full((3, 4), 3.0))


def test_foreach_addcdiv_mismatched_shapes_raises():
    """_foreach_addcdiv with non-broadcastable shapes should raise RuntimeError."""
    s = [torch.ones(10, 10, device="neuron", dtype=torch.float32)]
    t1 = [torch.ones(11, 11, device="neuron", dtype=torch.float32)]
    t2 = [torch.ones(10, 10, device="neuron", dtype=torch.float32)]
    with pytest.raises(RuntimeError, match="size of tensor a"):
        torch._foreach_addcdiv(s, t1, t2, value=1)


# --- addcmul/addcdiv bool dtype tests ---


def test_foreach_addcmul_inplace_bool_raises():
    """_foreach_addcmul_ on bool tensors should raise, matching CPU."""
    s = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t1 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t2 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    with pytest.raises(RuntimeError):
        torch._foreach_addcmul_(s, t1, t2, value=1)


def test_foreach_addcmul_outplace_bool_raises():
    """_foreach_addcmul on bool tensors should raise, matching CPU."""
    s = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t1 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t2 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    with pytest.raises(RuntimeError):
        torch._foreach_addcmul(s, t1, t2, value=1)


def test_foreach_addcdiv_bool_raises():
    """_foreach_addcdiv on bool tensors should raise, matching CPU."""
    s = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t1 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    t2 = [torch.ones(5, device="neuron", dtype=torch.bool)]
    with pytest.raises(RuntimeError):
        torch._foreach_addcdiv(s, t1, t2, value=1)


def test_addcmul_inplace_bool_raises():
    """Tensor.addcmul_ on bool should raise, matching CPU."""
    t = torch.ones(5, device="neuron", dtype=torch.bool)
    t1 = torch.ones(5, device="neuron", dtype=torch.bool)
    t2 = torch.ones(5, device="neuron", dtype=torch.bool)
    with pytest.raises(RuntimeError):
        t.addcmul_(t1, t2, value=1)


def test_addcdiv_inplace_int_raises():
    """Tensor.addcdiv_ on int should raise, matching CPU."""
    t = torch.ones(5, device="neuron", dtype=torch.int32)
    t1 = torch.ones(5, device="neuron", dtype=torch.int32)
    t2 = torch.ones(5, device="neuron", dtype=torch.int32)
    with pytest.raises(RuntimeError):
        t.addcdiv_(t1, t2, value=1)


def test_foreach_mul_promotes_0d_cpu_scalar():
    """0-d CPU scalars in the second list should be promoted to neuron, matching the
    upstream-optimizer pattern where minus_clr arrives on CPU under torch.compile."""
    grads = [torch.randn(5, device="neuron"), torch.randn(5, device="neuron")]
    minus_clr = [torch.tensor(-0.1), torch.tensor(-0.2)]  # 0-d CPU
    result = torch._foreach_mul(grads, minus_clr)
    expected = [g.cpu() * s for g, s in zip(grads, minus_clr, strict=True)]
    for r, e in zip(result, expected, strict=True):
        torch.testing.assert_close(r.cpu(), e)


# --- .out variant tests ---


@pytest.mark.parametrize(
    "op_name,variant,extra_args",
    [
        ("add", "Scalar_out", {"scalar": 1.0}),
        ("sub", "Scalar_out", {"scalar": 1.0}),
        ("mul", "Scalar_out", {"scalar": 2.0}),
        ("div", "Scalar_out", {"scalar": 2.0}),
        ("add", "ScalarList_out", {"scalars": [1.0, 2.0, 3.0]}),
        ("sub", "ScalarList_out", {"scalars": [1.0, 2.0, 3.0]}),
        ("mul", "ScalarList_out", {"scalars": [1.0, 2.0, 3.0]}),
        ("div", "ScalarList_out", {"scalars": [1.0, 2.0, 3.0]}),
        ("div", "List_out", {"tensors2": True}),
        ("div", "Tensor_out", {"scalar_tensor": 2.0}),
    ],
)
def test_foreach_out_variant(op_name, variant, extra_args):
    """Test foreach .out variants produce same results as functional variant."""
    tensors_cpu = [torch.randn(4, 8) for _ in range(3)]
    tensors = [t.to("neuron") for t in tensors_cpu]
    out = [torch.empty(4, 8, device="neuron") for _ in range(3)]

    op = getattr(torch.ops.aten, f"_foreach_{op_name}")
    overload = getattr(op, variant)
    functional = getattr(op, variant.replace("_out", ""))

    if "scalar" in extra_args:
        ref = functional(tensors, extra_args["scalar"])
        overload(tensors, extra_args["scalar"], out=out)
    elif "scalars" in extra_args:
        ref = functional(tensors, extra_args["scalars"])
        overload(tensors, extra_args["scalars"], out=out)
    elif "tensors2" in extra_args:
        tensors2 = [torch.randn(4, 8, device="neuron") + 1.0 for _ in range(3)]
        ref = functional(tensors, tensors2)
        overload(tensors, tensors2, out=out)
    elif "scalar_tensor" in extra_args:
        scalar_tensor = torch.tensor(extra_args["scalar_tensor"], device="neuron")
        ref = functional(tensors, scalar_tensor)
        overload(tensors, scalar_tensor, out=out)

    for i, t in enumerate(out):
        assert t.shape == (4, 8)
        torch.testing.assert_close(t.cpu(), ref[i].cpu())


@pytest.mark.parametrize("op_name", ["addcdiv", "addcmul"])
def test_foreach_addcop_scalarlist_out_variant(op_name):
    """Test _foreach_addcdiv/addcmul.ScalarList_out produces same results as functional."""
    self_tensors = [torch.randn(4, 8, device="neuron") for _ in range(3)]
    tensor1 = [torch.randn(4, 8, device="neuron") for _ in range(3)]
    tensor2 = [torch.randn(4, 8, device="neuron") + 1.0 for _ in range(3)]
    scalars = [0.1, 0.2, 0.3]
    out = [torch.empty(4, 8, device="neuron") for _ in range(3)]

    op = getattr(torch.ops.aten, f"_foreach_{op_name}")
    ref = op.ScalarList(self_tensors, tensor1, tensor2, scalars)
    op.ScalarList_out(self_tensors, tensor1, tensor2, scalars, out=out)

    for i, t in enumerate(out):
        assert t.shape == (4, 8)
        torch.testing.assert_close(t.cpu(), ref[i].cpu())


def test_foreach_lerp_scalarlist_out_variant():
    """Test _foreach_lerp.ScalarList_out produces same results as functional."""
    self_tensors = [torch.randn(4, 8, device="neuron") for _ in range(3)]
    end_tensors = [torch.randn(4, 8, device="neuron") for _ in range(3)]
    weights = [0.1, 0.5, 0.9]
    out = [torch.empty(4, 8, device="neuron") for _ in range(3)]

    ref = torch.ops.aten._foreach_lerp.ScalarList(self_tensors, end_tensors, weights)
    torch.ops.aten._foreach_lerp.ScalarList_out(self_tensors, end_tensors, weights, out=out)

    for i, t in enumerate(out):
        assert t.shape == (4, 8)
        torch.testing.assert_close(t.cpu(), ref[i].cpu())


# ── CPU-parity grid: foreach scalar/scalarlist ops x input dtype x scalar ────
#
# Asserts Neuron matches CPU in dtype AND values, on cache miss AND cache hit,
# for the scalar-driven dtype promotions on the C++ cached dispatch path:
#   - bool tensor x int scalar   -> promotes to int (int64 downcast to int32)
#   - int tensor  x float scalar -> promotes to float32
#   - div on any integer/bool    -> promotes to float32 (true division)
# with an interspersed empty tensor in every list, so the zero-size promotion
# convert (which the compiler rejects unless the empty is retyped up front) is
# also exercised.
#
# int32 is kept distinct from int8 on the dtype axis: int32 is the same width as
# float32, so a mismatched int->float promotion produces silently reinterpreted
# values with no size error, whereas int8 fails loudly. int64 additionally
# exercises the packed-int64 path.
_PARITY_DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.float32,
]
_PARITY_SCALARS = [3, 2.5]
_PARITY_SCALAR_OPS = ["mul", "add", "div"]


def _make_parity_list(dtype):
    """A foreach list of mixed shapes with an interspersed empty tensor."""
    shapes = [(20, 20), (0,), (19, 19), (4, 4)]
    if dtype == torch.bool:
        return [torch.ones(s, dtype=dtype) for s in shapes]
    if dtype.is_floating_point:
        return [torch.randn(s).to(dtype) for s in shapes]
    # Small positive ints keep values representable across every dtype/scalar pair.
    return [torch.arange(1, torch.tensor(s).prod().item() + 1).reshape(s).to(dtype) for s in shapes]


@pytest.mark.parametrize("op_name", _PARITY_SCALAR_OPS)
@pytest.mark.parametrize("dtype", _PARITY_DTYPES)
@pytest.mark.parametrize("scalar", _PARITY_SCALARS)
def test_foreach_scalar_cpu_parity(op_name, dtype, scalar):
    """Neuron == CPU (dtype + values) for the scalar variant, miss and hit."""
    op = getattr(torch, f"_foreach_{op_name}")
    tensors_cpu = _make_parity_list(dtype)
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    # CPU is the oracle. If CPU rejects the combination, Neuron must reject it
    # too — error parity is part of the contract.
    try:
        result_cpu = op(tensors_cpu, scalar)
    except Exception:
        with assert_raises(Exception):
            op(tensors_neuron, scalar)
        return

    # Run twice: the cache-hit path is where dropped-promotion bugs surface.
    for _ in range(2):
        result_neuron = op(tensors_neuron, scalar)
        for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
            assert (
                r_neuron.dtype == r_cpu.dtype
            ), f"{op_name} {dtype} x {scalar!r}: dtype {r_neuron.dtype} != CPU {r_cpu.dtype}"
            torch.testing.assert_close(r_neuron.cpu(), r_cpu, equal_nan=True)


@pytest.mark.parametrize("op_name", _PARITY_SCALAR_OPS)
@pytest.mark.parametrize("dtype", _PARITY_DTYPES)
@pytest.mark.parametrize("scalar_kind", _PARITY_SCALARS)
def test_foreach_scalarlist_cpu_parity(op_name, dtype, scalar_kind):
    """ScalarList variant — same promotion contract as the scalar variant, with
    the scalar supplied once per tensor. CPU is the oracle, miss and hit."""
    op = getattr(torch, f"_foreach_{op_name}")
    tensors_cpu = _make_parity_list(dtype)
    scalars = [scalar_kind] * len(tensors_cpu)
    tensors_neuron = [t.clone().to("neuron") for t in tensors_cpu]

    try:
        result_cpu = op(tensors_cpu, scalars)
    except Exception:
        with assert_raises(Exception):
            op(tensors_neuron, scalars)
        return

    for _ in range(2):
        result_neuron = op(tensors_neuron, scalars)
        for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
            assert (
                r_neuron.dtype == r_cpu.dtype
            ), f"{op_name} {dtype} scalarlist: dtype {r_neuron.dtype} != CPU {r_cpu.dtype}"
            torch.testing.assert_close(r_neuron.cpu(), r_cpu, equal_nan=True)


@pytest.mark.parametrize("op_name", ["mul", "add", "sub", "div"])
@pytest.mark.parametrize(
    "dtype_a,dtype_b",
    [
        (torch.int32, torch.float32),  # cross-dtype: promotion is traced natively
        (torch.int32, torch.int32),
        (torch.float16, torch.float32),
    ],
)
def test_foreach_list_cpu_parity(op_name, dtype_a, dtype_b):
    """`.List` variant: the second operand is a tensor list, so cross-dtype
    promotion is traced into the HLO natively and needs no scalar handling.
    CPU is the oracle for dtype and values, miss and hit."""
    op = getattr(torch, f"_foreach_{op_name}")
    a_cpu = [
        torch.arange(1, 101).reshape(10, 10).to(dtype_a),
        torch.arange(1, 17).reshape(4, 4).to(dtype_a),
    ]
    b_cpu = [
        torch.arange(1, 101).reshape(10, 10).to(dtype_b),
        torch.arange(1, 17).reshape(4, 4).to(dtype_b),
    ]
    a_neuron = [t.clone().to("neuron") for t in a_cpu]
    b_neuron = [t.clone().to("neuron") for t in b_cpu]

    try:
        result_cpu = op(a_cpu, b_cpu)
    except Exception:
        with assert_raises(Exception):
            op(a_neuron, b_neuron)
        return

    for _ in range(2):
        result_neuron = op(a_neuron, b_neuron)
        for r_cpu, r_neuron in zip(result_cpu, result_neuron, strict=False):
            assert (
                r_neuron.dtype == r_cpu.dtype
            ), f"{op_name} list {dtype_a}x{dtype_b}: dtype {r_neuron.dtype} != CPU {r_cpu.dtype}"
            torch.testing.assert_close(r_neuron.cpu(), r_cpu, equal_nan=True)


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (torch.complex64, torch.complex64),
        (torch.complex128, torch.complex128),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
        (torch.int64, torch.float32),
        (torch.bool, torch.float32),
    ],
)
@pytest.mark.parametrize("numel", [4, 0])
def test_promote_sqrt_inputs_dtype(dtype, expected, numel):
    """sqrt promotes an integral input to float32 and keeps any other input.

    The complex rows guard the predicate only. Neuron sends a complex foreach_sqrt
    to the CPU fallback, so a complex input does not reach this helper today.
    """
    t = torch.zeros(numel, dtype=dtype)
    assert _promote_sqrt_inputs([t])[0].dtype == expected


def _foreach_norm_lists(device):
    """Lists that pin the ATen error order. See foreach_tensor_norm_slow.

    Each list holds one non-empty tensor. A list of only empty tensors never
    reaches the Neuron op (see test_foreach_norm_all_empty_neg_inf).
    """
    i = torch.arange(1, 5, dtype=torch.int64, device=device)
    f = torch.arange(1.0, 5.0, device=device)
    empty_i = torch.empty(0, dtype=torch.int64, device=device)
    empty_f = torch.empty(0, device=device)
    return {
        # An integral tensor before an empty tensor: the dtype error wins.
        "int_then_empty_int": ([i, empty_i], float("inf")),
        "int_then_empty_float": ([i, empty_f], float("inf")),
        # An empty tensor first: the infinity-norm error wins.
        "empty_float_then_int": ([empty_f, i], float("inf")),
        "float_then_empty_float": ([f, empty_f], float("inf")),
        # vector_norm checks the dtype before it checks the -inf identity.
        "int_then_empty_int_neg_inf": ([i, empty_i], float("-inf")),
        "float_then_empty_float_neg_inf": ([f, empty_f], float("-inf")),
        # One tensor that is BOTH empty and integral pins the order inside a
        # tensor. The cases above only pin the order across tensors, because the
        # first tensor raises and the second one is never reached. The non-empty
        # float keeps the list out of the all-empty dispatcher short-circuit.
        "empty_int_then_float_pos_inf": ([empty_i, f], float("inf")),
        "empty_int_then_float_neg_inf": ([empty_i, f], float("-inf")),
    }


@pytest.mark.parametrize("case", list(_foreach_norm_lists("cpu")))
def test_foreach_norm_error_order_matches_cpu(case):
    """Neuron must raise the same foreach_norm error that CPU raises.

    ATen checks each tensor in list order. Inside one tensor the order is the
    +inf check, then the dtype check, then the -inf check.
    """
    tensors_cpu, ord_ = _foreach_norm_lists("cpu")[case]
    with pytest.raises(RuntimeError) as cpu_error:
        torch._foreach_norm(tensors_cpu, ord_)

    # assert_raises is a decorator, and the expected message is only known at run
    # time, so use pytest.raises and synchronize to propagate an async error.
    tensors_neuron, ord_ = _foreach_norm_lists("neuron")[case]
    expected = re.escape(str(cpu_error.value).split("\n")[0])
    with pytest.raises(RuntimeError, match=expected):
        torch._foreach_norm(tensors_neuron, ord_)
        torch.neuron.synchronize()


def _mixed_device_lists():
    """Lists whose element-wise pairs are each on one device: (neuron, neuron)
    and (cpu, cpu). The lists as a whole span two devices."""
    tensors1 = [torch.randn(4, device="neuron"), torch.randn(5)]
    tensors2 = [torch.randn(4, device="neuron"), torch.randn(5)]
    return tensors1, tensors2


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_foreach_list_mixed_device_lists_run_per_tensor(op_name):
    """A mixed-device list runs PyTorch's per-tensor slow path (the op's
    CompositeExplicitAutograd kernel), as CUDA does."""
    foreach_op = getattr(torch, f"_foreach_{op_name}")
    native_op = getattr(torch, op_name)
    tensors1, tensors2 = _mixed_device_lists()

    results = foreach_op(tensors1, tensors2)

    for result, t1, t2 in zip(results, tensors1, tensors2, strict=True):
        assert result.device == t1.device
        torch.testing.assert_close(result.cpu(), native_op(t1, t2).cpu())


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_foreach_list_inplace_mixed_device_lists_run_per_tensor(op_name):
    """The in-place variant updates each tensor on its own device."""
    tensors1, tensors2 = _mixed_device_lists()
    expected = [
        getattr(torch, op_name)(t1, t2).cpu() for t1, t2 in zip(tensors1, tensors2, strict=False)
    ]

    getattr(torch, f"_foreach_{op_name}_")(tensors1, tensors2)

    assert [t.device.type for t in tensors1] == ["neuron", "cpu"]
    for actual, exp in zip(tensors1, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), exp)


def test_foreach_addcmul_mixed_device_lists_run_per_tensor():
    tensors1, tensors2 = _mixed_device_lists()
    tensors3, _ = _mixed_device_lists()

    results = torch._foreach_addcmul(tensors1, tensors2, tensors3, value=0.5)

    for result, t1, t2, t3 in zip(results, tensors1, tensors2, tensors3, strict=True):
        torch.testing.assert_close(result.cpu(), torch.addcmul(t1, t2, t3, value=0.5).cpu())


@pytest.mark.parametrize("op_name", ["addcmul", "addcdiv"])
@pytest.mark.parametrize("inplace", [False, True])
def test_foreach_pointwise_tensor_scalars_mixed_device_lists(op_name, inplace):
    """scalars as a Tensor (_foreach_addcmul.Tensor / addcdiv.Tensor) holds one value
    per element, so each per-tensor call gets its own value."""
    self_list, tensors1 = _mixed_device_lists()
    tensors2 = [torch.rand(4, device="neuron") + 0.5, torch.rand(5) + 0.5]
    scalars = torch.tensor([0.5, 2.0])
    native = getattr(torch, op_name)
    expected = [
        native(s, t1, t2, value=v).cpu()
        for s, t1, t2, v in zip(self_list, tensors1, tensors2, scalars.tolist(), strict=True)
    ]
    if inplace:
        getattr(torch, f"_foreach_{op_name}_")(self_list, tensors1, tensors2, scalars)
        results = self_list
    else:
        results = getattr(torch, f"_foreach_{op_name}")(self_list, tensors1, tensors2, scalars)
    assert [r.device.type for r in results] == ["neuron", "cpu"]
    for got, exp in zip(results, expected, strict=True):
        torch.testing.assert_close(got.cpu(), exp)


def test_foreach_cross_device_pair_raises_same_device_error():
    """A pair that itself spans devices raises the error of the per-element op, as
    CUDA's per-tensor slow path does."""
    neuron_t, cpu_t = torch.randn(4, device="neuron"), torch.randn(4)
    with pytest.raises(RuntimeError) as native_error:
        torch.add(neuron_t, cpu_t)
    with pytest.raises(RuntimeError, match=re.escape(str(native_error.value).splitlines()[0])):
        torch._foreach_add([neuron_t], [cpu_t])


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(torch.cat, id="cat"),
        pytest.param(torch.stack, id="stack"),
    ],
)
def test_non_foreach_mixed_device_list_raises_device_error(op):
    """cat has no per-tensor slow path, and stack's composite kernel calls cat, so a
    mixed-device list raises the device error a cross-device native op raises."""
    neuron_t, cpu_t = torch.randn(4, device="neuron"), torch.randn(4)
    with pytest.raises(RuntimeError) as native_error:
        torch.add(neuron_t, cpu_t)
    with pytest.raises(RuntimeError, match=re.escape(str(native_error.value).splitlines()[0])):
        op([neuron_t, cpu_t])


def test_inplace_foreach_writes_a_cpu_0dim_element():
    """A CPU 0-dim tensor in a list the op writes is a destination, not a scalar
    operand: the slow path updates it on CPU, as on CUDA."""
    neuron_t, cpu_t = torch.ones(3, device="neuron"), torch.tensor(3.0)
    torch._foreach_mul_([neuron_t, cpu_t], 2.0)
    assert cpu_t.device.type == "cpu" and cpu_t.item() == 6.0
    torch.testing.assert_close(neuron_t.cpu(), torch.full((3,), 2.0))


def test_cpu_0dim_operands_keep_the_single_device_path():
    """CPU 0-dim tensors in a list the op only reads are scalar operands: the call
    stays on the single-device Neuron path."""
    tensors = [torch.randn(4, device="neuron"), torch.randn(5, device="neuron")]
    scalars = [torch.tensor(2.0), torch.tensor(3.0)]
    with track_neuron_ops():
        results = torch._foreach_add(tensors, scalars)
        assert_op_runs_on_neuron("_foreach_add")
    for result, t, c in zip(results, tensors, scalars, strict=True):
        assert result.device.type == "neuron"
        torch.testing.assert_close(result.cpu(), t.cpu() + c)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda n: torch._foreach_add([n, torch.tensor(1.0)], [n, torch.tensor(2.0)]),
            id="add-cpu-0dim-pair",
        ),
        pytest.param(lambda n: torch._foreach_mul([n, torch.tensor(3.0)], 2.0), id="mul-scalar"),
    ],
)
def test_functional_foreach_keeps_a_cpu_0dim_element_on_cpu(call):
    """A CPU 0-dim element whose partners are also on CPU (or that has none) is a CPU
    input, not a scalar operand: the call takes the slow path and that result stays on
    CPU, as on CPU/CUDA, like the in-place form of the same call."""
    neuron_t = torch.ones(3, device="neuron")
    expected = call(neuron_t.cpu())
    with track_neuron_ops():
        results = call(neuron_t)
        torch.neuron.synchronize()
        assert any("[mixed_device_slow_path]" in op for op in torch_neuronx.get_executed_ops())
    assert [r.device.type for r in results] == ["neuron", "cpu"]
    for result, ref in zip(results, expected, strict=True):
        torch.testing.assert_close(result.cpu(), ref)


def test_stack_with_a_cpu_0dim_element_raises_device_error():
    """In a list without partner lists, a CPU 0-dim tensor is a real input: stack raises
    the same device error as for a CPU element of any shape, instead of moving it."""
    with pytest.raises(RuntimeError) as nonscalar_error:
        torch.stack([torch.randn(4, device="neuron"), torch.randn(4)])
    message = re.escape(str(nonscalar_error.value).splitlines()[0])
    with pytest.raises(RuntimeError, match=message):
        torch.stack([torch.tensor(1.0, device="neuron"), torch.tensor(2.0)])


@pytest.mark.parametrize(
    "call,out_size,message",
    [
        pytest.param(
            lambda a, out: torch.ops.aten._foreach_add.List_out(a, a, out=out),
            4,
            "Expected all tensors to be on the same device, but the output tensor is on cpu",
            id="foreach-out",
        ),
        pytest.param(
            lambda a, out: torch.ops.aten.unsafe_split.Tensor_out(a[0], 2, 0, out=out),
            2,
            "Expected out tensor to have device neuron:0, but got cpu instead",
            id="unsafe_split-out",
        ),
    ],
)
def test_out_list_spanning_devices_raises(call, out_size, message):
    """An out= list that spans devices raises instead of taking the slow path, which
    would copy into each out tensor without a device check."""
    a = [torch.arange(4.0, device="neuron"), torch.arange(4.0, device="neuron")]
    out = [torch.empty(out_size, device="neuron"), torch.empty(out_size)]
    with pytest.raises(RuntimeError, match=re.escape(message)):
        call(a, out)


def test_fused_adam_mixed_device_lists_raise():
    """_fused_adam_ has no per-tensor slow path, and CUDA's fused kernel raises for a
    mixed-device list too (optimizers group tensors by device before calling it)."""
    params = [torch.randn(4, device="neuron"), torch.randn(4)]
    lists = [[p.clone() for p in params] for _ in range(3)]
    steps = [torch.tensor(1.0), torch.tensor(1.0)]
    with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
        torch._fused_adam_(
            params,
            lists[0],
            lists[1],
            [v.abs() for v in lists[2]],
            [],
            steps,
            lr=0.1,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.0,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )

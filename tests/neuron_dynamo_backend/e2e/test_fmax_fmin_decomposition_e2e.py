"""E2E tests for fmax and fmin under torch.compile.

The torch-mlir fmax and fmin lowering emits a NaN compare that does not broadcast.
"""

import pytest
import torch

OPS = pytest.mark.parametrize("fn", [torch.fmax, torch.fmin], ids=["fmax", "fmin"])
SPECIAL = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1.0]


def _compiled(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)


def _check(fn, a, b):
    got = _compiled(fn)(a.to("neuron"), b.to("neuron"))
    torch.testing.assert_close(got.cpu(), fn(a, b), equal_nan=True)


def _special_pairs(dtype):
    v = torch.tensor(SPECIAL, dtype=dtype)
    return v.repeat(len(v)), v.repeat_interleave(len(v))


@OPS
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_special_values(fn, dtype):
    # Each pair of NaN, +-inf, +-0, and 1, including NaN in both operands.
    _check(fn, *_special_pairs(dtype))


@OPS
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("other_shape", [(3,), (), (4, 1)], ids=["row", "rank0", "col"])
def test_broadcast_with_nan(fn, dtype, other_shape):
    g = torch.Generator().manual_seed(0)
    a = torch.randn(4, 3, dtype=dtype, generator=g)
    b = torch.randn(other_shape, dtype=dtype, generator=g)
    a[0, 0] = float("nan")
    b.view(-1)[0] = float("nan")
    _check(fn, a, b)
    _check(fn, b, a)


# The parametrize inputs are made at import time, so they use one seeded generator.
_PARAM_GEN = torch.Generator().manual_seed(0)


@OPS
@pytest.mark.parametrize(
    "a,b",
    [
        (
            torch.randn(4, 3, dtype=torch.bfloat16, generator=_PARAM_GEN),
            torch.randn(3, generator=_PARAM_GEN),
        ),
        (torch.randint(-9, 9, (4, 3), dtype=torch.int32, generator=_PARAM_GEN), torch.tensor(0.5)),
        (
            torch.randint(-9, 9, (4, 3), dtype=torch.int32, generator=_PARAM_GEN),
            torch.randint(-9, 9, (3,), generator=_PARAM_GEN).to(torch.int8),
        ),
    ],
    ids=["bf16_f32", "int_f32_rank0", "int32_int8"],
)
def test_type_promotion(fn, a, b):
    _check(fn, a, b)


@OPS
def test_backward_ties_and_nan(fn):
    # On a tie, the gradient goes to self. Where one operand is NaN, it goes to the other.
    a0 = torch.tensor([1.0, 2.0, float("nan"), 3.0, -1.0])
    b0 = torch.tensor([1.0, 0.5, 4.0, float("nan"), 5.0])

    def grads(f, device):
        a = a0.to(device).requires_grad_()
        b = b0.to(device).requires_grad_()
        f(a, b).sum().backward()
        return a.grad.cpu(), b.grad.cpu()

    for got, want in zip(grads(_compiled(fn), "neuron"), grads(fn, "cpu"), strict=False):
        torch.testing.assert_close(got, want)

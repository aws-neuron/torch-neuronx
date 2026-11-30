"""E2E tests for put and put_ with negative indices under torch.compile.

put accepts negative flat indices, but the scatter that implements it does not.
"""

import contextlib

import pytest
import torch


@pytest.fixture(autouse=True)
def _flush_async_errors():
    yield
    # The out-of-range test fails on the device. Flush the error so it does not fail the next test.
    with contextlib.suppress(RuntimeError):
        torch.neuron.synchronize()


def _compiled(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)


def _check(fn, *args):
    got = _compiled(fn)(*[a.to("neuron") for a in args])
    torch.testing.assert_close(got.cpu(), fn(*args))


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_negative_index(inplace, accumulate):
    def fn(x, i, v):
        if inplace:
            return x.clone().put_(i, v, accumulate=accumulate)
        return torch.put(x, i, v, accumulate=accumulate)

    _check(fn, torch.randn(2, 3), torch.tensor([-1, 0, -5, 3]), torch.randn(4))


def test_negative_and_positive_index_to_same_slot():
    # -1 and 5 are the same slot for 6 elements. accumulate=True adds both values.
    def fn(x, i, v):
        return torch.put(x, i, v, accumulate=True)

    _check(fn, torch.randn(2, 3), torch.tensor([5, -1, -6, 0]), torch.randn(4))


@pytest.mark.parametrize("accumulate", [False, True])
def test_inplace_on_noncontiguous_view(accumulate):
    # put_ indexes the view in row-major order of its own shape.
    def fn(x, i, v):
        y = x.clone()
        y.t().put_(i, v, accumulate=accumulate)
        return y

    _check(fn, torch.randn(3, 4), torch.tensor([-1, 1, -12, 6]), torch.randn(4))


def test_out_of_range_index_raises():
    def fn(x, i, v):
        return torch.put(x, i, v)

    args = (torch.zeros(2, 3), torch.tensor([6]), torch.ones(1))
    with pytest.raises(IndexError):
        fn(*args)
    with pytest.raises(RuntimeError):
        _compiled(fn)(*[a.to("neuron") for a in args]).cpu()

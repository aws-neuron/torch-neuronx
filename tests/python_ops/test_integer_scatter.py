"""Tests for integer scatters in eager and compile mode.

An f32 round trip changes each int32 or int64 value above 2^24 that f32 cannot hold. A row
write must keep all values of the table exact, also in the rows that it does not write.

A scatter that combines values (index_put_ with accumulate, index_add_, scatter_add_,
scatter_ with reduce, scatter_reduce_) keeps its i8, u8 or i16 type, and bool is upcast to f32.
These scatters must also match CPU exactly.
"""

import pytest
import torch

import torch_neuronx

# f32 cannot hold 2**24 + 1, 123456789 or -(2**25) - 3. All values fit in int32, because the
# device runs int64 as 32-bit.
WIDE_VALUES = [2**24 + 1, 123456789, -(2**25) - 3, 2**25 + 4]

DTYPES = [
    pytest.param(torch.int32, id="i32"),
    pytest.param(torch.int64, id="i64"),
    pytest.param(torch.uint8, id="u8"),
]

ROWS = torch.tensor([2, 5])


def _table(dtype):
    rows = torch.arange(8).unsqueeze(1)
    if dtype == torch.uint8:
        return ((rows * 4 + torch.arange(4)) * 7 % 256).to(dtype)
    return (torch.tensor(WIDE_VALUES) + rows).to(dtype)


def _update(dtype):
    if dtype == torch.uint8:
        return torch.tensor([[1, 2, 3, 250], [4, 5, 6, 7]], dtype=dtype)
    return torch.tensor([[2**24 + 1, 7, 123456789, 9], [11, 12, 13, 14]], dtype=dtype)


def _index_put(table, rows, update):
    table[rows] = update


def _index_copy(table, rows, update):
    table.index_copy_(0, rows, update)


def _scatter(table, rows, update):
    table.scatter_(0, rows.unsqueeze(1).expand(-1, table.shape[1]), update)


WRITES = [
    pytest.param(_index_put, id="index_put"),
    pytest.param(_index_copy, id="index_copy"),
    pytest.param(_scatter, id="scatter"),
]

# Row 2 occurs two times, so the scatter must add two updates to it.
DUP_ROWS = torch.tensor([2, 5, 2])

NARROW_DTYPES = [
    pytest.param(torch.int8, id="i8"),
    pytest.param(torch.uint8, id="u8"),
    pytest.param(torch.int16, id="i16"),
]


def _narrow_table(dtype):
    values = torch.arange(32).reshape(8, 4) * 7
    if dtype == torch.uint8:
        return (values % 200).to(dtype)
    if dtype == torch.int8:
        return (values % 100 - 50).to(dtype)
    return (values * 143 % 30000 - 15000).to(dtype)


def _narrow_update(dtype):
    if dtype == torch.bool:
        return torch.ones(3, 4, dtype=dtype)
    return (torch.arange(12).reshape(3, 4) % 9 + 1).to(dtype)


def _scatter_index(table, rows):
    return rows.unsqueeze(1).expand(-1, table.shape[1])


def _index_put_accumulate(table, rows, update):
    table.index_put_((rows,), update, accumulate=True)


def _index_add(table, rows, update):
    table.index_add_(0, rows, update)


def _scatter_add(table, rows, update):
    table.scatter_add_(0, _scatter_index(table, rows), update)


def _scatter_reduce_add(table, rows, update):
    table.scatter_(0, _scatter_index(table, rows), update, reduce="add")


def _scatter_reduce_sum(table, rows, update):
    table.scatter_reduce_(0, _scatter_index(table, rows), update, reduce="sum")


COMBINES = [
    pytest.param(_index_put_accumulate, id="index_put_accumulate"),
    pytest.param(_index_add, id="index_add"),
    pytest.param(_scatter_add, id="scatter_add"),
    pytest.param(_scatter_reduce_add, id="scatter_reduce_add"),
    pytest.param(_scatter_reduce_sum, id="scatter_reduce_sum"),
]

# neuronx-cc cannot compile a bool scatter that combines values without the f32 upcast.
BOOL_COMBINES = [
    pytest.param(_index_put_accumulate, id="index_put_accumulate"),
    pytest.param(_scatter_add, id="scatter_add"),
    pytest.param(_scatter_reduce_add, id="scatter_reduce_add"),
]


def _check_on_neuron(table, rows, update, op, compiled):
    expected = table.clone()
    op(expected, rows, update)

    neuron_table = table.to("neuron")
    fn = torch.compile(op, backend="neuron", fullgraph=True) if compiled else op
    fn(neuron_table, rows.to("neuron"), update.to("neuron"))

    torch.testing.assert_close(neuron_table.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestIntegerScatter:
    """Integer and bool scatters must match CPU exactly."""

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    @pytest.mark.parametrize("write", WRITES)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_row_write_is_exact(self, dtype, write, compiled):
        _check_on_neuron(_table(dtype), ROWS, _update(dtype), write, compiled)

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    @pytest.mark.parametrize("op", COMBINES)
    @pytest.mark.parametrize("dtype", NARROW_DTYPES)
    def test_narrow_combine_is_exact(self, dtype, op, compiled):
        _check_on_neuron(_narrow_table(dtype), DUP_ROWS, _narrow_update(dtype), op, compiled)

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    @pytest.mark.parametrize("op", BOOL_COMBINES)
    def test_bool_combine_is_exact(self, op, compiled):
        table = torch.arange(32).reshape(8, 4) % 3 == 0
        _check_on_neuron(table, DUP_ROWS, _narrow_update(torch.bool), op, compiled)

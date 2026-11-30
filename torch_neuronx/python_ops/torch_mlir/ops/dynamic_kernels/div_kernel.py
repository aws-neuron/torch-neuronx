"""div: output = input_a / other  (plan #38 ``div.out`` / ``div.Tensor``).

One kernel per divisor form, since they differ in what is DMA'd per tile: a full
[m_static, hidden] tensor, a [m_static, 1] column broadcast along the free dim (the plan's
``[512,4] / [512,1]``), or a scalar the host replicates into a [128, 1] fp32 column.

There is no divide ALU op here ("unsupported operator 'divide'"), so every form computes
``a * reciprocal(b)`` with the reciprocal in fp32 -- which is what the static lowering does.
A bf16 tensor divisor uses the faster Scalar Engine reciprocal and checks each result. If a
result is not exact, the kernel computes all rows again with the Vector Engine reciprocal.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .kernel_utils import (
    _DTYPE_BYTES,
    _TILE_M,
    free_dim_tiles,
    run_dynamic_m_loop,
    run_dynamic_m_sweep,
)


def _div_tensor(dst, in_tiles, aux, h_width):
    """The reciprocal tile stays fp32 (where nisa.reciprocal computes anyway): rounding it to
    the operand dtype first would put two roundings in the result instead of one."""
    recip = nl.ndarray((_TILE_M, h_width), nl.float32, nl.sbuf)
    nisa.reciprocal(recip, in_tiles[1])
    nisa.tensor_tensor(dst=dst, data1=in_tiles[0], data2=recip, op=nl.multiply)


def _div_tensor_fast(dst, in_tiles, aux, h_width):
    """bf16 with the Scalar Engine reciprocal. ``aux`` is ``(all_valid, neg_zero)``.

    ``recip = 1 / (2 * b)`` is exact for |b| in [2**-43, 2**40]. For +0.0 it is the largest
    finite value, so ``2 * recip`` is inf. ``neg_zero`` is a -0.0 bias: a +0.0 bias changes a
    -0.0 divisor to +0.0. ``all_valid`` becomes 0 for a partition with a result that is not exact.
    """
    recip = nl.ndarray((_TILE_M, h_width), nl.float32, nl.sbuf)
    nisa.activation(dst=recip, op=nl.reciprocal, data=in_tiles[1], bias=aux[1], scale=2.0)
    nisa.scalar_tensor_tensor(
        dst=dst, data=recip, op0=nl.multiply, operand0=2.0, op1=nl.multiply, operand1=in_tiles[0]
    )
    # An exact result gives 4 * b * recip + sign(recip - 2**127) = 1: 2 - 1 for an in-range
    # divisor, 0 + 1 for +0.0. Other divisors give about -1, or nan.
    signs = nl.ndarray((_TILE_M, h_width), nl.bfloat16, nl.sbuf)
    sign_sum = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.activation_reduce(
        dst=signs,
        op=nl.sign,
        data=recip,
        reduce_op=nl.add,
        reduce_res=sign_sum,
        bias=-(2.0**127),
    )
    # b is not used after this, so its tile takes the products.
    total = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=in_tiles[1],
        data=in_tiles[1],
        op0=nl.multiply,
        operand0=4.0,
        op1=nl.multiply,
        operand1=recip,
        reduce_res=total,
    )
    # A nan sum compares false, so its partition is not valid.
    valid = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.tensor_scalar(
        dst=valid,
        data=total,
        op0=nl.add,
        operand0=sign_sum,
        op1=nl.greater_equal,
        operand1=h_width - 1.0,
    )
    nisa.tensor_tensor(dst=aux[0], data1=aux[0], data2=valid, op=nl.minimum)


def _div_column(dst, in_tiles, aux, h_width):
    """tensor_scalar's operand0 is per-partition, so a [128, 1] tile broadcasts along the
    free dim."""
    recip = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.reciprocal(recip, in_tiles[1])
    nisa.tensor_scalar(dst, in_tiles[0], nl.multiply, recip)


def _div_baked_column(dst, in_tiles, aux, h_width):
    """``aux`` is the reciprocal computed once outside the loop: a scalar divisor never
    changes."""
    nisa.tensor_scalar(dst, in_tiles[0], nl.multiply, aux)


@nki.jit()
def div_tensor_kernel(input_a, input_b, ctrl):
    """Divide a tensor by a same-shaped tensor over dynamic rows.

    Args:
        input_a (tensor): Dividend with shape ``[m_static, hidden]``.
        input_b (tensor): Same-dtype divisor with shape ``[m_static, hidden]``.
        ctrl (tensor): Row controls from ``_ctrl_tensor``.

    Returns:
        tensor: Elementwise quotient with the dividend shape and dtype.

    Note:
        The kernel is traced at 128 rows and supports runtime row counts of at least 128.
    """
    m_static, hidden = input_a.shape
    h_starts, h_widths = free_dim_tiles(hidden, input_a.dtype)
    result = nl.ndarray((m_static, hidden), input_a.dtype, nl.shared_hbm)

    live_bytes = 3 * _DTYPE_BYTES.get(input_a.dtype, 2) + 4  # a, b, dst + fp32 reciprocal
    inputs = (input_a, input_b)
    if input_a.dtype != nl.bfloat16:
        run_dynamic_m_loop(
            ctrl, inputs, result, input_a.dtype, hidden, h_starts, h_widths, _div_tensor, live_bytes
        )
        return result

    all_valid = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.memset(all_valid, 1.0)
    neg_zero = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.memset(neg_zero, -0.0)
    run_dynamic_m_loop(
        ctrl,
        inputs,
        result,
        input_a.dtype,
        hidden,
        h_starts,
        h_widths,
        _div_tensor_fast,
        live_bytes,  # the bf16 signs fit in the SBUF above the trip budget
        aux=(all_valid, neg_zero),
    )
    # Compute all rows again with the exact reciprocal if a result is not exact.
    redo_rows = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.tensor_scalar(dst=redo_rows, data=all_valid, op0=nl.subtract, operand0=1.0, reverse0=True)
    redo = nl.ndarray((1, 1), nl.int32, nl.sbuf)
    nisa.tensor_partition_reduce(dst=redo, op=nl.maximum, data=redo_rows)
    run_dynamic_m_sweep(
        ctrl,
        nisa.scalar_load(redo),
        inputs,
        result,
        input_a.dtype,
        hidden,
        h_starts,
        h_widths,
        _div_tensor,
    )
    return result


@nki.jit()
def div_row_kernel(input_a, divisor, ctrl):
    """Divide each tensor row by a same-dtype column value.

    Args:
        input_a (tensor): Dividend with shape ``[m_static, hidden]``.
        divisor (tensor): Same-dtype ``[m_static, 1]`` column broadcast across hidden.
        ctrl (tensor): Row controls from ``_ctrl_tensor``.

    Returns:
        tensor: Elementwise quotient with the dividend shape and dtype.
    """
    m_static, hidden = input_a.shape
    h_starts, h_widths = free_dim_tiles(hidden, input_a.dtype)
    result = nl.ndarray((m_static, hidden), input_a.dtype, nl.shared_hbm)

    live_bytes = 2 * _DTYPE_BYTES.get(input_a.dtype, 2)  # the [128, 1] column is negligible
    run_dynamic_m_loop(
        ctrl,
        (input_a,),
        result,
        input_a.dtype,
        hidden,
        h_starts,
        h_widths,
        _div_column,
        live_bytes,
        column=divisor,
    )
    return result


@nki.jit()
def div_scalar_kernel(input_a, divisor, ctrl):
    """Divide a tensor by a host-replicated scalar.

    Args:
        input_a (tensor): Dividend with shape ``[m_static, hidden]``.
        divisor (tensor): Float32 ``[128, 1]`` replication of a Python scalar.
        ctrl (tensor): Row controls from ``_ctrl_tensor``.

    Returns:
        tensor: Elementwise quotient with the dividend shape and dtype.

    Note:
        The reciprocal is computed once in float32 for the whole kernel.
    """
    m_static, hidden = input_a.shape
    h_starts, h_widths = free_dim_tiles(hidden, input_a.dtype)
    result = nl.ndarray((m_static, hidden), input_a.dtype, nl.shared_hbm)

    div_tile = nl.ndarray((_TILE_M, 1), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=div_tile, src=divisor)
    recip = nl.ndarray((_TILE_M, 1), nl.float32, nl.sbuf)
    nisa.reciprocal(recip, div_tile)  # once for the whole kernel

    live_bytes = 2 * _DTYPE_BYTES.get(input_a.dtype, 2)
    run_dynamic_m_loop(
        ctrl,
        (input_a,),
        result,
        input_a.dtype,
        hidden,
        h_starts,
        h_widths,
        _div_baked_column,
        live_bytes,
        aux=recip,
    )
    return result

"""
Elementwise Add Kernel: output = input_a + input_b.

The full-row loop uses static 128-row tiles. One runtime-count tail handles the
remaining rows without host padding.
"""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit()
def add_kernel(input_a, input_b, num_rows):
    """Add two tensors over a runtime-dynamic row dimension.

    Args:
        input_a (tensor): First ``[m_static, hidden]`` HBM operand.
        input_b (tensor): Second HBM operand with the first operand's shape and dtype.
        num_rows (tensor): ``int32`` ``[1, 1]`` count of rows to process.

    Returns:
        tensor: Elementwise sum with the first operand shape and dtype in HBM.

    Note:
        Only the first ``num_rows`` rows are written;
        remaining rows in the static result are uninitialized.
    """
    m_static, hidden = input_a.shape

    tile_size_m = 128
    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)
    if hidden % num_programs == 0:
        h_span = hidden // num_programs
        h_base = program_id * h_span
    else:
        h_span = hidden
        h_base = 0
    # Free-dim tile width ~4 KB/partition (DMA saturation knee): bf16/fp16 -> 2048,
    # fp32 -> 1024. H compile-time constant -> resolved at trace time; tile_size_h-
    # wide tiles plus a final short tile of `hidden % tile_size_h` — arbitrary H.
    _dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(input_a.dtype), 2)
    tile_size_h = min(h_span, 4096 // _dtype_bytes)
    h_starts, h_widths = [], []
    _off = 0
    while _off < h_span:
        _w = min(tile_size_h, h_span - _off)
        h_starts.append(h_base + _off)
        h_widths.append(_w)
        _off += _w

    result = nl.ndarray((m_static, hidden), input_a.dtype, nl.shared_hbm)

    num_rows_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=num_rows_sbuf, src=num_rows[0])
    num_full_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=num_full_sbuf, data=num_rows_sbuf, op0=nl.add, operand0=-1)
    nisa.tensor_scalar(dst=num_full_sbuf, data=num_full_sbuf, op0=nl.right_shift, operand0=7)
    num_full_reg = nisa.register_alloc()
    nisa.register_load(dst=num_full_reg, src=num_full_sbuf)

    m_tile_start = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.memset(m_tile_start, 0.0)

    def body(_i):
        """Process one dynamic row-tile iteration.

        Args:
            _i (int): Loop iteration placeholder, which is not read directly.
        """
        for seg in range(len(h_starts)):
            h_start = h_starts[seg]
            h_width = h_widths[seg]
            a_tile = nl.ndarray((tile_size_m, h_width), input_a.dtype, nl.sbuf)
            nisa.dma_copy(
                dst=a_tile[0:tile_size_m, 0:h_width],
                src=input_a.ap(
                    pattern=[[hidden, tile_size_m], [1, h_width]],
                    offset=h_start,
                    scalar_offset=m_tile_start,
                    indirect_dim=0,
                ),
            )

            b_tile = nl.ndarray((tile_size_m, h_width), input_b.dtype, nl.sbuf)
            nisa.dma_copy(
                dst=b_tile[0:tile_size_m, 0:h_width],
                src=input_b.ap(
                    pattern=[[hidden, tile_size_m], [1, h_width]],
                    offset=h_start,
                    scalar_offset=m_tile_start,
                    indirect_dim=0,
                ),
            )

            out_tile = nl.ndarray((tile_size_m, h_width), input_a.dtype, nl.sbuf)
            nisa.tensor_tensor(
                dst=out_tile[0:tile_size_m, 0:h_width],
                data1=a_tile[0:tile_size_m, 0:h_width],
                data2=b_tile[0:tile_size_m, 0:h_width],
                op=nl.add,
            )

            nisa.dma_copy(
                dst=result.ap(
                    pattern=[[hidden, tile_size_m], [1, h_width]],
                    offset=h_start,
                    scalar_offset=m_tile_start,
                    indirect_dim=0,
                ),
                src=out_tile[0:tile_size_m, 0:h_width],
            )

        nisa.tensor_scalar(m_tile_start, m_tile_start, nl.add, tile_size_m)

    nl.fori_loop(0, num_full_reg, body)

    full_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=full_rows, data=num_full_sbuf, op0=nl.multiply, operand0=tile_size_m)
    tail_rows = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=tail_rows,
        data1=num_rows_sbuf,
        data2=full_rows,
        op=nl.subtract,
    )
    tail_rows_reg = nisa.register_alloc()
    nisa.register_load(dst=tail_rows_reg, src=tail_rows)

    for seg in range(len(h_starts)):
        h_start = h_starts[seg]
        h_width = h_widths[seg]
        a_tile = nl.ndarray((tile_size_m, h_width), input_a.dtype, nl.sbuf)
        b_tile = nl.ndarray((tile_size_m, h_width), input_b.dtype, nl.sbuf)
        nisa.memset(dst=a_tile, value=0.0)
        nisa.memset(dst=b_tile, value=0.0)
        nisa.dma_copy(
            dst=a_tile.ap(pattern=[[h_width, tail_rows_reg], [1, h_width]]),
            src=input_a.ap(
                pattern=[[hidden, tail_rows_reg], [1, h_width]],
                offset=h_start,
                scalar_offset=m_tile_start,
                indirect_dim=0,
            ),
        )
        nisa.dma_copy(
            dst=b_tile.ap(pattern=[[h_width, tail_rows_reg], [1, h_width]]),
            src=input_b.ap(
                pattern=[[hidden, tail_rows_reg], [1, h_width]],
                offset=h_start,
                scalar_offset=m_tile_start,
                indirect_dim=0,
            ),
        )
        out_tile = nl.ndarray((tile_size_m, h_width), input_a.dtype, nl.sbuf)
        nisa.tensor_tensor(dst=out_tile, data1=a_tile, data2=b_tile, op=nl.add)
        nisa.dma_copy(
            dst=result.ap(
                pattern=[[hidden, tail_rows_reg], [1, h_width]],
                offset=h_start,
                scalar_offset=m_tile_start,
                indirect_dim=0,
            ),
            src=out_tile.ap(pattern=[[h_width, tail_rows_reg], [1, h_width]]),
        )

    return result

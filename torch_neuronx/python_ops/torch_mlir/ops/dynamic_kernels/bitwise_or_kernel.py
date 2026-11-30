"""bitwise_or Kernel: output = input_a | input_b  (torch.bitwise_or.Tensor)

Elementwise bitwise OR. The target workload uses it to combine bool attention
masks (bool = 0/1, so bitwise OR == logical OR). A 1-byte (bool) tensor cannot be
DMA'd with the per-tile dynamic offset (only the offset-0 tile reads correctly),
so the adapter passes the operands as int16 views ([m, H//2], zero-copy) and
views the int16 output back to bool. Bitwise OR is bit-parallel, so OR-ing the
int16-packed pairs is exactly OR-ing the underlying bools — no unpacking needed.
Requires an even H (enforced in the adapter). Dynamic m-dim, block size = 128; the
(halved) free dim is baked and tiled at trace time.
"""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit()
def bitwise_or_kernel(input_a, input_b, num_rows):
    """Apply bitwise OR to int16-packed Boolean-mask operands.

    Args:
        input_a (tensor): Int16 view of the first ``bool[m_static, H]`` HBM operand.
        input_b (tensor): Int16 view of the second ``bool[m_static, H]`` HBM operand.
        num_rows (tensor): Int32 ``[1, 1]`` count of rows to process.

    Returns:
        tensor: Packed int16 result for the caller to view as Boolean values.

    Note:
        Packing is bit-exact for Boolean bytes and requires an even hidden width.
        Rows beyond ``num_rows`` remain unspecified in the static-capacity result.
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
    # Free-dim tile width ~4 KB/partition (DMA saturation knee), same rule as
    # add/sub/mul; the operands are int16 views, so the element size is fixed at 2.
    tile_size_h = min(h_span, 4096 // 2)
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
        """Apply packed bitwise OR for one interleaved row tile.

        Args:
            _i (int): Loop index required by ``fori_loop`` and otherwise unused.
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
                op=nl.bitwise_or,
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
        nisa.memset(dst=a_tile, value=0)
        nisa.memset(dst=b_tile, value=0)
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
        nisa.tensor_tensor(dst=out_tile, data1=a_tile, data2=b_tile, op=nl.bitwise_or)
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

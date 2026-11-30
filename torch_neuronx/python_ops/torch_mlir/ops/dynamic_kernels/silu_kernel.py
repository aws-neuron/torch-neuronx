"""
SiLU Activation Kernel: output = silu(input) = input * sigmoid(input)

Dynamic m-dim with single block size = 128.
Uses nisa.activation with op=nl.silu.
"""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit()
def silu_kernel(input_tensor, num_rows):
    """Apply SiLU over dynamic row tiles.

    Args:
        input_tensor (nki.language.ndarray): HBM input shaped ``[m_static, hidden]``.
        num_rows (nki.language.ndarray): ``[1, 1]`` int32 count of rows to process.

    Returns:
        nki.language.ndarray: Same-shape and same-dtype shared-HBM output whose processed
        rows contain ``input_tensor * sigmoid(input_tensor)``; later rows are unwritten.
    """
    m_static, hidden = input_tensor.shape

    tile_size_m = 128
    # Free-dim tile width targets ~4 KB/partition (the DMA-throughput saturation
    # knee): bf16/fp16 -> 2048, fp32 -> 1024. Enough per descriptor to saturate DMA
    # bandwidth while minimizing descriptor count. H is compile-time constant, so
    # this + the free-dim tiling below resolve at trace time: tile_size_h-wide tiles
    # plus a final short tile of width `hidden % tile_size_h` — arbitrary H, no
    # padding. M is runtime-dynamic via a full-tile loop and a short tail.
    _dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(input_tensor.dtype), 2)
    tile_size_h = min(hidden, 4096 // _dtype_bytes)
    h_starts, h_widths = [], []
    _off = 0
    while _off < hidden:
        _w = min(tile_size_h, hidden - _off)
        h_starts.append(_off)
        h_widths.append(_w)
        _off += _w

    result = nl.ndarray((m_static, hidden), input_tensor.dtype, nl.shared_hbm)

    num_rows_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=num_rows_sbuf, src=num_rows[0])

    # Leave one nonempty tail tile for the straight-line dynamic-count path.
    num_full_sbuf = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=num_full_sbuf, data=num_rows_sbuf, op0=nl.add, operand0=-1)
    nisa.tensor_scalar(
        dst=num_full_sbuf,
        data=num_full_sbuf,
        op0=nl.right_shift,
        operand0=7,
    )
    num_full_reg = nisa.register_alloc()
    nisa.register_load(dst=num_full_reg, src=num_full_sbuf)

    m_tile_start = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=m_tile_start, value=0.0)

    def body(_i):
        """Apply SiLU to one 128-row tile.

        Args:
            _i (int): Dynamic loop iteration index, accepted but unused.
        """
        for seg in range(len(h_starts)):
            h_start = h_starts[seg]
            h_width = h_widths[seg]
            in_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
            nisa.dma_copy(
                dst=in_tile[0:tile_size_m, 0:h_width],
                src=input_tensor.ap(
                    pattern=[[hidden, tile_size_m], [1, h_width]],
                    offset=h_start,
                    scalar_offset=m_tile_start,
                    indirect_dim=0,
                ),
            )

            out_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
            nisa.activation(
                dst=out_tile[0:tile_size_m, 0:h_width],
                data=in_tile[0:tile_size_m, 0:h_width],
                op=nl.silu,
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
    nisa.tensor_scalar(
        dst=full_rows,
        data=num_full_sbuf,
        op0=nl.multiply,
        operand0=tile_size_m,
    )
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
        in_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
        nisa.memset(dst=in_tile, value=0.0)
        nisa.dma_copy(
            dst=in_tile.ap(pattern=[[h_width, tail_rows_reg], [1, h_width]]),
            src=input_tensor.ap(
                pattern=[[hidden, tail_rows_reg], [1, h_width]],
                offset=h_start,
                scalar_offset=m_tile_start,
                indirect_dim=0,
            ),
        )
        out_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
        nisa.activation(
            dst=out_tile[0:tile_size_m, 0:h_width],
            data=in_tile[0:tile_size_m, 0:h_width],
            op=nl.silu,
        )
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

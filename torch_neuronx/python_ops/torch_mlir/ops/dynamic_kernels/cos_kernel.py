"""Cos Activation Kernel: output = cos(input)

Dynamic m-dim with single block size = 128.

NKI has no ``cos`` activation op, so we use ``cos(x) = sin(x + pi/2)``. As with
sin, the hardware ``nl.sin`` does NO argument range reduction and diverges for
large |x|, and NKI exposes no floor/round/mod op — but casting fp32 -> int32
rounds to nearest, giving range reduction into ``[-pi, pi]`` in fp32:

    a  = x + pi/2
    k  = round(a / (2*pi))                 # fp32 -> int32 (round-to-nearest) -> fp32
    ar = a - 2*pi * k                      # in [-pi, pi]
    y  = sin(ar)                           # == sin(x + pi/2) == cos(x)

fp32 compute (inputs/outputs stay in the caller dtype) keeps the reduction from
losing precision on small |x|.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_INV_TWO_PI = 1.0 / (2.0 * math.pi)


@nki.jit()
def cos_kernel(input_tensor, num_rows):
    """Compute cosine over a runtime-dynamic row dimension.

    Args:
        input_tensor (tensor): ``[m_static, hidden]`` HBM input.
        num_rows (tensor): Int32 ``[1, 1]`` count of rows to process.

    Returns:
        tensor: Cosine values with the input shape and dtype in HBM.

    Note:
        The kernel performs float32 range reduction and evaluates
        ``sin(x + pi / 2)`` because NKI has no cosine activation. Rows outside the
        selected tiles remain unspecified in the static-capacity result.
    """
    m_static, hidden = input_tensor.shape

    tile_size_m = 128
    tile_size_h = 512
    # H is a compile-time constant (baked into the NEFF), so the free-dim tiling
    # is resolved in Python at trace time. Cover the full width with 512-wide
    # tiles plus a final short tile of width `hidden % 512` — arbitrary H, no
    # padding. M is runtime-dynamic via a full-tile loop and a short tail.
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
            _i (int): Loop iteration index.
        """
        for seg in range(len(h_starts)):
            h_start = h_starts[seg]
            h_width = h_widths[seg]
            # Load input tile (compute the whole reduction in fp32)
            in_tile = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
            nisa.dma_copy(
                dst=in_tile[0:tile_size_m, 0:h_width],
                src=input_tensor.ap(
                    pattern=[[hidden, tile_size_m], [1, h_width]],
                    offset=h_start,
                    scalar_offset=m_tile_start,
                    indirect_dim=0,
                ),
            )

            # a = x + pi/2, and k = round(a / 2pi), fused into one tensor_scalar.
            scaled = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
            nisa.tensor_scalar(
                dst=scaled[0:tile_size_m, 0:h_width],
                data=in_tile[0:tile_size_m, 0:h_width],
                op0=nl.add,
                operand0=_HALF_PI,
                op1=nl.multiply,
                operand1=_INV_TWO_PI,
            )
            k_int = nl.ndarray((tile_size_m, h_width), nl.int32, nl.sbuf)
            nisa.tensor_copy(
                dst=k_int[0:tile_size_m, 0:h_width], src=scaled[0:tile_size_m, 0:h_width]
            )
            k_f = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
            nisa.tensor_copy(dst=k_f[0:tile_size_m, 0:h_width], src=k_int[0:tile_size_m, 0:h_width])
            # ar = (x + pi/2) - 2pi*k, computed as x - (2pi*k - pi/2)
            k2 = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
            nisa.tensor_scalar(
                dst=k2[0:tile_size_m, 0:h_width],
                data=k_f[0:tile_size_m, 0:h_width],
                op0=nl.multiply,
                operand0=_TWO_PI,
                op1=nl.subtract,
                operand1=_HALF_PI,
            )
            ar = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
            nisa.tensor_tensor(
                dst=ar[0:tile_size_m, 0:h_width],
                data1=in_tile[0:tile_size_m, 0:h_width],
                data2=k2[0:tile_size_m, 0:h_width],
                op=nl.subtract,
            )

            # sin(ar) == sin(x + pi/2) == cos(x)
            out_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
            nisa.activation(
                dst=out_tile[0:tile_size_m, 0:h_width],
                data=ar[0:tile_size_m, 0:h_width],
                op=nl.sin,
            )

            # Store result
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
        in_tile = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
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
        scaled = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
        nisa.tensor_scalar(
            dst=scaled,
            data=in_tile,
            op0=nl.add,
            operand0=_HALF_PI,
            op1=nl.multiply,
            operand1=_INV_TWO_PI,
        )
        k_int = nl.ndarray((tile_size_m, h_width), nl.int32, nl.sbuf)
        nisa.tensor_copy(dst=k_int, src=scaled)
        k_f = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
        nisa.tensor_copy(dst=k_f, src=k_int)
        k2 = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
        nisa.tensor_scalar(
            dst=k2,
            data=k_f,
            op0=nl.multiply,
            operand0=_TWO_PI,
            op1=nl.subtract,
            operand1=_HALF_PI,
        )
        ar = nl.ndarray((tile_size_m, h_width), nl.float32, nl.sbuf)
        nisa.tensor_tensor(dst=ar, data1=in_tile, data2=k2, op=nl.subtract)
        out_tile = nl.ndarray((tile_size_m, h_width), input_tensor.dtype, nl.sbuf)
        nisa.activation(dst=out_tile, data=ar, op=nl.sin)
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

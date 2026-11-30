"""NKI linear scan op: y[t] = a[t] * y[t - 1] + x[t] over dim -2.

This is the first-order recurrence of the Mamba-1 selective scan. torch.compile
unrolls a Python parallel scan (for example ``mambapy.pscan``) into hundreds of
scatters over the ``[B, D, T, N]`` state, and the compile of that graph is very
slow. ``linear_scan`` keeps the scan as one custom op, and each direction lowers
to one NKI kernel call.

``patch_mambapy_pscan()`` opts in to this op for ``mambapy.pscan``, so the Mamba
models of transformers with ``use_mambapy=True`` get it without a model change.

The kernel is the compiler-internal ``LinearScan`` kernel
(``neuronxcc/private_nkl/linear_scan.py``), with the row blocks split over the
logical cores.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.nn.functional as F  # noqa: N812

from torch_neuronx.nki_hop import nki_op, wrap_nki
from torch_neuronx.utils import get_logical_neuron_cores

# Elements per partition in one time tile (T_TILE * N). One tile set is the a and x
# tiles, the float32 y tile and, for a narrower dtype, a cast copy of y. In float32
# that is 3 * 32 KiB = 96 KiB, half of a 192 KiB trn2 SBUF partition, which leaves room
# for the next tile set. A smaller tile adds one sequential step, one DMA pair and one
# carry copy for each extra tile.
TILE_ELEMENTS = 8192


@nki.jit
def linear_scan_kernel(a, x, reverse):
    """Compute ``y[..., t, n] = a[..., t, n] * y[..., t - 1, n] + x[..., t, n]``.

    With ``reverse=1``, compute ``y[..., t, n] = a[..., t, n] * y[..., t + 1, n] + x[..., t, n]``.
    The state before the first step is 0. The reverse scan loads each time tile with a
    negative time stride, so no flip of the inputs or the output is necessary.

    Each (row, n) pair is independent. Rows go in blocks of ``nl.tile_size.pmax`` partitions,
    and the blocks are split over the programs of the launch grid. T goes in tiles of
    ``TILE_ELEMENTS // N`` steps. The scan and the carry between time tiles stay in
    float32. Only the store to HBM rounds to the input dtype.

    Args:
        a: HBM tensor ``[..., T, N]``. The per-step decay.
        x: HBM tensor ``[..., T, N]``. The per-step input. Same shape and dtype as ``a``.
        reverse: 0 for the forward scan, 1 for the reverse scan.

    Returns:
        HBM tensor ``[..., T, N]`` with the shape and dtype of ``x``.
    """
    p_max = nl.tile_size.pmax
    shape = x.shape
    num_t = shape[-2]
    num_n = shape[-1]
    rows = 1
    for d in shape[:-2]:
        rows *= d

    a_3d = a.reshape((rows, num_t, num_n))
    x_3d = x.reshape((rows, num_t, num_n))
    y = nl.ndarray(shape, dtype=x.dtype, buffer=nl.shared_hbm)
    y_3d = y.reshape((rows, num_t, num_n))

    t_tile = max(1, min(num_t, TILE_ELEMENTS // num_n))
    num_t_tiles = (num_t + t_tile - 1) // t_tile

    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    num_p_tiles = (rows + p_max - 1) // p_max
    tiles_per_prog = (num_p_tiles + num_progs - 1) // num_progs
    first_tile = prog_id * tiles_per_prog
    my_tiles = max(0, min(tiles_per_prog, num_p_tiles - first_tile))

    for i in range(my_tiles):
        p_start = (first_tile + i) * p_max
        p_size = min(p_max, rows - p_start)

        # The carry holds y at the last step of the previous time tile.
        carry_sb = nl.ndarray((p_max, num_n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=carry_sb, value=0.0)

        # The recurrence crosses time tiles, so this loop must be sequential.
        for t_idx in nl.sequential_range(num_t_tiles):
            if reverse:
                t_end = num_t - t_idx * t_tile
                t_start = max(0, t_end - t_tile)
            else:
                t_start = t_idx * t_tile
                t_end = min(t_start + t_tile, num_t)
            t_size = t_end - t_start

            a_sb = nl.ndarray((p_max, t_tile, num_n), dtype=a.dtype, buffer=nl.sbuf)
            x_sb = nl.ndarray((p_max, t_tile, num_n), dtype=x.dtype, buffer=nl.sbuf)
            # Keep the scan result in float32, so that the carry to the next time
            # tile is not rounded to a narrower x.dtype.
            y_sb = nl.ndarray((p_max, t_tile, num_n), dtype=nl.float32, buffer=nl.sbuf)
            if reverse:
                # Tile step j holds time t_end - 1 - j, so a forward scan over j is a
                # reverse scan over t.
                rev_offset = p_start * num_t * num_n + (t_end - 1) * num_n
                rev_pattern = [[num_t * num_n, p_size], [-num_n, t_size], [1, num_n]]
                nisa.dma_copy(
                    dst=a_sb[0:p_size, 0:t_size, 0:num_n],
                    src=a_3d.ap(pattern=rev_pattern, offset=rev_offset),
                )
                nisa.dma_copy(
                    dst=x_sb[0:p_size, 0:t_size, 0:num_n],
                    src=x_3d.ap(pattern=rev_pattern, offset=rev_offset),
                )
            else:
                nisa.dma_copy(
                    dst=a_sb[0:p_size, 0:t_size, 0:num_n],
                    src=a_3d[p_start : p_start + p_size, t_start:t_end, 0:num_n],
                )
                nisa.dma_copy(
                    dst=x_sb[0:p_size, 0:t_size, 0:num_n],
                    src=x_3d[p_start : p_start + p_size, t_start:t_end, 0:num_n],
                )

            # result[i] = a[i] * result[i - 1] + x[i], result[-1] = carry. Each state
            # column n is a strided view of the tile.
            for n in range(num_n):
                nisa.tensor_tensor_scan(
                    dst=y_sb[0:p_size, 0:t_size, n],
                    data0=a_sb[0:p_size, 0:t_size, n],
                    data1=x_sb[0:p_size, 0:t_size, n],
                    initial=carry_sb[0:p_size, n : n + 1],
                    op0=nl.multiply,
                    op1=nl.add,
                )

            out_sb = y_sb
            if x.dtype != nl.float32:
                out_sb = nl.ndarray((p_max, t_tile, num_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=out_sb[0:p_size, 0:t_size, 0:num_n], src=y_sb[0:p_size, 0:t_size, 0:num_n]
                )

            if reverse:
                nisa.dma_copy(
                    dst=y_3d.ap(pattern=rev_pattern, offset=rev_offset),
                    src=out_sb[0:p_size, 0:t_size, 0:num_n],
                )
            else:
                nisa.dma_copy(
                    dst=y_3d[p_start : p_start + p_size, t_start:t_end, 0:num_n],
                    src=out_sb[0:p_size, 0:t_size, 0:num_n],
                )

            if t_idx + 1 < num_t_tiles:
                last_t = t_size - 1
                nisa.tensor_copy(
                    dst=carry_sb[0:p_size, 0:num_n], src=y_sb[0:p_size, last_t, 0:num_n]
                )

    return y


_linear_scan_hop = wrap_nki(linear_scan_kernel)


def _fake_linear_scan(a: torch.Tensor, x: torch.Tensor, reverse: bool) -> torch.Tensor:
    return torch.empty_like(x)


@nki_op("nki_kernels::linear_scan", mutates_args={}, fake_fn=_fake_linear_scan)
def _linear_scan_op(a: torch.Tensor, x: torch.Tensor, reverse: bool) -> torch.Tensor:
    lnc = int(get_logical_neuron_cores())
    return _linear_scan_hop[(lnc,)](a.contiguous(), x.contiguous(), int(bool(reverse)))


@_linear_scan_op.register_kernel("cpu")
def _linear_scan_cpu(a: torch.Tensor, x: torch.Tensor, reverse: bool) -> torch.Tensor:
    """Reference recurrence, accumulated in float32 like the kernel."""
    out = torch.empty_like(x)
    acc_dtype = torch.promote_types(x.dtype, torch.float32)
    state = torch.zeros(x.shape[:-2] + x.shape[-1:], dtype=acc_dtype)
    steps = range(x.shape[-2] - 1, -1, -1) if reverse else range(x.shape[-2])
    for t in steps:
        state = a[..., t, :] * state + x[..., t, :]
        out[..., t, :] = state.to(x.dtype)
    return out


def _setup_context(ctx, inputs, output):
    a, _, reverse = inputs
    ctx.reverse = reverse
    ctx.save_for_backward(a, output)


def _backward(ctx, grad_y):
    """Backward of the scan, which is the scan in the other direction.

    For the forward scan, with ``g = dL/dx``:
        ``g[t] = grad_y[t] + a[t + 1] * g[t + 1]``, a reverse scan with ``a`` shifted by -1;
        ``dL/da[t] = g[t] * y[t - 1]``, with ``y[-1] = 0``.
    The reverse scan mirrors this with the shifts swapped.
    """
    a, y = ctx.saved_tensors
    grad_y = grad_y.contiguous()
    if ctx.reverse:
        a_shift = F.pad(a[..., :-1, :], (0, 0, 1, 0))
        y_prev = F.pad(y[..., 1:, :], (0, 0, 0, 1))
    else:
        a_shift = F.pad(a[..., 1:, :], (0, 0, 0, 1))
        y_prev = F.pad(y[..., :-1, :], (0, 0, 1, 0))
    grad_x = _linear_scan_op(a_shift, grad_y, not ctx.reverse)
    grad_a = grad_x * y_prev
    return grad_a, grad_x, None


_linear_scan_op.register_autograd(_backward, setup_context=_setup_context)


def linear_scan(a: torch.Tensor, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """First-order linear recurrence over dim -2, as one NKI kernel call.

    Computes ``y[..., t, :] = a[..., t, :] * y[..., t - 1, :] + x[..., t, :]`` with a zero
    initial state, or ``y[..., t, :] = a[..., t, :] * y[..., t + 1, :] + x[..., t, :]`` when
    ``reverse`` is true. Differentiable in ``a`` and ``x``. The backward is the scan in the
    other direction, so it is one kernel call as well.

    Args:
        a (torch.Tensor): Decay ``[..., T, N]``, rank >= 2.
        x (torch.Tensor): Input with the shape and dtype of ``a``.
        reverse (bool, optional): Scan from the last step to the first. Defaults to ``False``.

    Returns:
        torch.Tensor: The scan ``[..., T, N]``, with the shape and dtype of ``x``.
    """
    if a.dim() < 2 or a.shape != x.shape or a.dtype != x.dtype:
        raise ValueError(
            "linear_scan expects a and x of one shape and dtype with rank >= 2, got "
            f"a={tuple(a.shape)} {a.dtype} and x={tuple(x.shape)} {x.dtype}"
        )
    if x.shape[-1] > TILE_ELEMENTS:
        raise ValueError(
            f"linear_scan supports a last dim (N) of at most {TILE_ELEMENTS}, got N={x.shape[-1]}. "
            "Split N into chunks and call linear_scan on each chunk."
        )
    return _linear_scan_op(a, x, reverse)


def pscan(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:  # noqa: N803
    """Drop-in replacement for ``mambapy.pscan.pscan`` that calls ``linear_scan``.

    Args:
        A (torch.Tensor): Decay ``[B, T, D, N]``.
        X (torch.Tensor): Input with the shape and dtype of ``A``.

    Returns:
        torch.Tensor: The scan ``H[:, t] = A[:, t] * H[:, t - 1] + X[:, t]``, ``[B, T, D, N]``.
    """
    return linear_scan(A.transpose(1, 2), X.transpose(1, 2)).transpose(1, 2)


def patch_mambapy_pscan() -> None:
    """Make ``mambapy.pscan.pscan`` call ``linear_scan`` for neuron tensors.

    transformers Mamba with ``use_mambapy=True`` imports ``pscan`` from ``mambapy.pscan``
    on each call, so a patch of the module attribute takes effect without a model change.
    Tensors on other devices keep the original ``pscan``. A second call does nothing.

    Raises:
        ImportError: If ``mambapy`` is not installed.
    """
    import mambapy.pscan as mambapy_pscan

    original = mambapy_pscan.pscan
    if getattr(original, "_neuron_linear_scan", False):
        return

    def patched(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:  # noqa: N803
        if A.device.type == "neuron":
            return pscan(A, X)
        return original(A, X)

    patched._neuron_linear_scan = True
    mambapy_pscan.pscan = patched

"""NKI ops of the grouped_mm kernels in ``_grouped_mm_flat.py``."""

import torch

from torch_neuronx import nki_op, wrap_nki
from torch_neuronx.python_ops.nki_kernels._grouped_mm_flat import (
    grouped_mm_flat_2d_2d,
    grouped_mm_flat_2d_3d,
)
from torch_neuronx.python_ops.nki_kernels.grouped_mm_ragged import _grid


def grouped_mm_flat_2d_3d_nki(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    block: bool,
    ut: int,
    p_block: int,
    p_tile: int,
    split: bool,
    w_t: bool,
    k_block: int,
    k_tile: int,
    col_chunk: int,
    a_t: bool,
    x2: bool,
    u2_block: bool,
    u2_tile: bool,
    hw_rows: bool,
) -> torch.Tensor:
    """Run the flat-schedule 2D-by-3D grouped multiplication through NKI.

    Args:
        a (torch.Tensor): Token matrix with shape ``(R, D1)``.
        b (torch.Tensor): Expert matrices with shape ``(E, D1, D2)``, or ``(E, D2, D1)``
            if ``w_t``.
        offs (torch.Tensor): int32 cumulative expert end offsets.
        block (bool): Run experts with at least 512 rows as block items.
        ut (int): Tiles per tile item.
        p_block (int): Block items per core in one block-table row.
        p_tile (int): Tile items per core in one tile-table row.
        split (bool): Each core runs its own items over all ``D2`` columns.
        w_t (bool): ``b`` holds each expert as ``(D2, D1)``.
        k_block (int): Block-table rows to unroll.
        k_tile (int): Tile-table rows to unroll.
        col_chunk (int): Weight columns per chunk, or 0 to load each expert's weights whole.
        a_t (bool): Tile items load their token tiles by DMA transpose.
        x2 (bool): Run two table rows per loop iteration with a prefetched buffer set.
        u2_block (bool): Without ``x2``, run two full block-table rows per loop iteration.
        u2_tile (bool): Without ``x2``, run two full tile-table rows per loop iteration.
        hw_rows (bool): Read the schedule table rows with the hardware DGE.

    Returns:
        torch.Tensor: Result with shape ``(R, D2)``.
    """
    return wrap_nki(grouped_mm_flat_2d_3d)[_grid()](
        a,
        b,
        offs,
        use_block=block,
        ut=ut,
        p_block=p_block,
        p_tile=p_tile,
        split=split,
        w_t=w_t,
        k_block=k_block,
        k_tile=k_tile,
        col_chunk=col_chunk,
        a_t=a_t,
        x2=x2,
        u2_block=u2_block,
        u2_tile=u2_tile,
        hw_rows=hw_rows,
    )


def grouped_mm_flat_2d_2d_nki(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    p_group: int,
    k_group: int,
    row_chunk: int,
    col_chunk: int,
    store_rows: int,
) -> torch.Tensor:
    """Run the flat-schedule 2D-by-2D grouped multiplication through NKI.

    Args:
        a (torch.Tensor): Token rows with shape ``(T, D1)``.
        b (torch.Tensor): Token rows with shape ``(T, D2)``.
        offs (torch.Tensor): int32 cumulative expert end offsets.
        p_group (int): Groups in one group-table row.
        k_group (int): Rows of the first loop to unroll.
        row_chunk (int): Output rows per pass, or 0 for one pass over all rows.
        col_chunk (int): Output columns per pass, or 0 for one pass over all columns.
        store_rows (int): Output row tiles stored with one DMA, or 0 to store each 512-column
            tile on its own.

    Returns:
        torch.Tensor: Per-expert result with shape ``(E + 1, D1, D2)``. Slot ``E`` is scratch.
    """
    return wrap_nki(grouped_mm_flat_2d_2d)[_grid()](
        a,
        b,
        offs,
        p_group=p_group,
        k_group=k_group,
        row_chunk=row_chunk,
        col_chunk=col_chunk,
        store_rows=store_rows,
    )


@nki_op("nki_kernels::grouped_mm_flat_2d_3d")
def grouped_mm_flat_2d_3d_op(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    block: bool,
    ut: int,
    p_block: int,
    p_tile: int,
    split: bool,
    w_t: bool,
    k_block: int,
    k_tile: int,
    col_chunk: int,
    a_t: bool,
    x2: bool,
    u2_block: bool,
    u2_tile: bool,
    hw_rows: bool,
) -> torch.Tensor:
    """Expose the flat-schedule 2D-by-3D grouped multiplication as an NKI op.

    The arguments and the result are as in ``grouped_mm_flat_2d_3d_nki``.
    """
    return grouped_mm_flat_2d_3d_nki(
        a,
        b,
        offs,
        block,
        ut,
        p_block,
        p_tile,
        split,
        w_t,
        k_block,
        k_tile,
        col_chunk,
        a_t,
        x2,
        u2_block,
        u2_tile,
        hw_rows,
    )


@nki_op("nki_kernels::grouped_mm_flat_2d_2d")
def grouped_mm_flat_2d_2d_op(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    p_group: int,
    k_group: int,
    row_chunk: int,
    col_chunk: int,
    store_rows: int,
) -> torch.Tensor:
    """Expose the flat-schedule 2D-by-2D grouped multiplication as an NKI op.

    The arguments and the result are as in ``grouped_mm_flat_2d_2d_nki``.
    """
    return grouped_mm_flat_2d_2d_nki(a, b, offs, p_group, k_group, row_chunk, col_chunk, store_rows)

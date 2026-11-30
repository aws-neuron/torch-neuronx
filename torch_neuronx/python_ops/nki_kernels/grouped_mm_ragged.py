import torch

from torch_neuronx import nki_op, wrap_nki
from torch_neuronx.python_ops.nki_kernels._grouped_mm_ragged import (
    grouped_mm_ragged_2d_2d,
    grouped_mm_ragged_2d_3d,
)
from torch_neuronx.utils import get_logical_neuron_cores


# Not tunable: the kernels shard the moving operand's free dim by nl.num_programs, so
# the grid must match or programs write overlapping output.
def _grid():
    return (int(get_logical_neuron_cores()),)


def grouped_mm_ragged_2d_3d_nki(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Run ragged 2D-by-3D grouped matrix multiplication through NKI.

    Args:
        a (torch.Tensor): Token matrix with shape ``(R, D1)``.
        b (torch.Tensor): Expert matrices with shape ``(E, D1, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Result with shape ``(R, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the launch program count.

    Note:
        Offsets require no alignment or padding.
    """
    # Returns exactly (R, D2): the kernel's ragged tail tile writes its exact per-expert
    # remainder row count, so there are no spare rows and no caller-side slice.
    return wrap_nki(grouped_mm_ragged_2d_3d)[_grid()](a, b, offs)


def grouped_mm_ragged_2d_2d_nki(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Run ragged 2D-by-2D grouped matrix multiplication through NKI.

    Args:
        a (torch.Tensor): Left operand with shape ``(D1, T)``.
        b (torch.Tensor): Right operand with shape ``(T, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Per-expert result with shape ``(E, D1, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the launch program count.

    Note:
        Offsets require no alignment or padding.
    """
    return wrap_nki(grouped_mm_ragged_2d_2d)[_grid()](a, b, offs, transpose_a=True)


@nki_op("nki_kernels::grouped_mm_ragged_2d_3d")
def grouped_mm_ragged_2d_3d_op(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Expose ragged 2D-by-3D grouped multiplication as an NKI op.

    Args:
        a (torch.Tensor): Token matrix with shape ``(R, D1)``.
        b (torch.Tensor): Expert matrices with shape ``(E, D1, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Result with shape ``(R, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the launch program count.

    Note:
        Offsets require no alignment or padding.
    """
    return grouped_mm_ragged_2d_3d_nki(a, b, offs)


@nki_op("nki_kernels::grouped_mm_ragged_2d_2d")
def grouped_mm_ragged_2d_2d_op(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Expose ragged 2D-by-2D grouped multiplication as an NKI op.

    Args:
        a (torch.Tensor): Left operand with shape ``(D1, T)``.
        b (torch.Tensor): Right operand with shape ``(T, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Per-expert result with shape ``(E, D1, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the launch program count.

    Note:
        Offsets require no alignment or padding.
    """
    return grouped_mm_ragged_2d_2d_nki(a, b, offs)


def grouped_mm_ragged_2d_2d_at_nki(
    a_t: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Like ``grouped_mm_ragged_2d_2d_nki``, but with ``a`` passed transposed.

    Computes ``a_t_g^T @ b_g`` per expert. ``a_t`` is ``(T, D1)``, like ``b``, so the kernel
    reads both operands as-is, with no transpose.

    Args:
        a_t (torch.Tensor): Transposed left operand with shape ``(T, D1)``.
        b (torch.Tensor): Right operand with shape ``(T, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Per-expert result with shape ``(E, D1, D2)``.

    Raises:
        AssertionError: If ``D2`` is not divisible by the launch program count.
    """
    return wrap_nki(grouped_mm_ragged_2d_2d)[_grid()](a_t, b, offs, transpose_a=False)


@nki_op("nki_kernels::grouped_mm_ragged_2d_2d_at")
def grouped_mm_ragged_2d_2d_at_op(
    a_t: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Expose ``grouped_mm_ragged_2d_2d_at_nki`` (``a`` passed transposed) as an NKI op.

    Args:
        a_t (torch.Tensor): Transposed left operand with shape ``(T, D1)``.
        b (torch.Tensor): Right operand with shape ``(T, D2)``.
        offs (torch.Tensor): Arbitrary cumulative expert end offsets.

    Returns:
        torch.Tensor: Per-expert result with shape ``(E, D1, D2)``.

    Note:
        Offsets require no alignment or padding.
    """
    return grouped_mm_ragged_2d_2d_at_nki(a_t, b, offs)

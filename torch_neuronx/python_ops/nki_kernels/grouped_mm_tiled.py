import nki.language as nl
import torch
import torch.nn.functional as F  # noqa: N812

from torch_neuronx import nki_op, wrap_nki
from torch_neuronx.python_ops.nki_kernels._grouped_mm_tiled import (
    grouped_mm_tiled_2d_2d,
    grouped_mm_tiled_2d_3d,
)
from torch_neuronx.utils import get_logical_neuron_cores


# Not tunable: the kernels shard the moving operand's free dim by nl.num_programs, so
# the grid must match or programs write overlapping output.
def _grid():
    return (int(get_logical_neuron_cores()),)


def grouped_mm_tiled_2d_3d_nki(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Ragged grouped matmul: a (t, k), b (g, k, n), offs (g,) -> (t, n).

    ``offs`` may be arbitrary -- no alignment requirement.
    """
    # A tile that starts inside the last group reads and writes a full pmax rows, so
    # pad the token dim to keep every access in bounds, then slice the padding off.
    t = a.shape[0]
    a = F.pad(a, (0, 0, 0, nl.tile_size.pmax))
    out = wrap_nki(grouped_mm_tiled_2d_3d)[_grid()](a, b, offs)
    return out[:t]


def grouped_mm_tiled_2d_2d_nki(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """Ragged grouped matmul: a (d1, t), b (t, d2), offs (g,) -> (g, d1, d2).

    ``offs`` may be arbitrary -- no alignment requirement.
    """
    # Same reason as the 2Dx3D wrapper, applied to the shared contraction dim. The
    # output is indexed by group, so it needs no slice.
    pmax = nl.tile_size.pmax
    a = F.pad(a, (0, pmax))
    b = F.pad(b, (0, 0, 0, pmax))
    return wrap_nki(grouped_mm_tiled_2d_2d)[_grid()](a, b, offs)


@nki_op("nki_kernels::grouped_mm_tiled_2d_3d")
def grouped_mm_tiled_2d_3d_op(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return grouped_mm_tiled_2d_3d_nki(a, b, offs)


@nki_op("nki_kernels::grouped_mm_tiled_2d_2d")
def grouped_mm_tiled_2d_2d_op(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return grouped_mm_tiled_2d_2d_nki(a, b, offs)

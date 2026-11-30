"""NKI kernel wrapper for scatter_add operation"""

import inspect

import torch

from torch_neuronx.nki_hop import nki_op, wrap_nki
from torch_neuronx.utils import get_logical_neuron_cores

from .klir_scatter_add import scatter_add

try:
    from nkilib.experimental.misc.scatter_add import scatter_add as _nkilib_scatter_add

    _nkilib_scatter_add_fn = getattr(_nkilib_scatter_add, "func", _nkilib_scatter_add)
    # nkilib before 2.33 has no unique_indices argument.
    _has_nki_dedup_scatter_add = (
        "unique_indices" in inspect.signature(_nkilib_scatter_add_fn).parameters
    )
except ImportError:
    _has_nki_dedup_scatter_add = False


@nki_op("nki_kernels::scatter_add_kernel", mutates_args={})
def scatter_add_kernel(
    input: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    """Scatter source rows into an input tensor with the NKI kernel.

    Args:
        input (torch.Tensor): Two-dimensional destination tensor modified in place.
        dim (int): Scatter dimension, which must be ``0``.
        index (torch.Tensor): One-dimensional destination row indices.
        src (torch.Tensor): Two-dimensional source rows to add.

    Returns:
        torch.Tensor: The modified ``input`` tensor.

    Raises:
        AssertionError: If shapes, ``dim``, or logical-core sharding are unsupported.

    Note:
        Duplicate indices are accumulated, within and across 128-row source tiles.
    """
    logical_neuron_cores = int(get_logical_neuron_cores())
    grid = (logical_neuron_cores,)
    result = wrap_nki(scatter_add)[grid](input, dim, index, src)
    return result


@nki_op("nki_kernels::scatter_add_dedup_", mutates_args={"input"})
def scatter_add_dedup_(input: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> None:
    """Add source rows to input rows in place with the nkilib kernel for repeated indices.

    Args:
        input (torch.Tensor): Two-dimensional destination tensor modified in place.
        index (torch.Tensor): One-dimensional ``int32`` destination row indices.
        src (torch.Tensor): Two-dimensional source rows to add.

    Note:
        Repeated indices accumulate correctly. The kernel does not check index bounds.
    """
    grid = (int(get_logical_neuron_cores()),)
    wrap_nki(_nkilib_scatter_add)[grid](input, 0, index, src, unique_indices=False)

"""
Converts PyTorch's _c10d_functional collective operations
(all_reduce, all_gather, reduce_scatter, all_to_all, broadcast) to a format
compatible with StableHLO.
By re-writing "group name" argument from the process group identifier (e.g '1') to
explicit list of participating ranks (e.g '[[0, 1], [2, 3]]').

For SPMD compilation, all ranks must produce identical replica groups. This module
uses the mesh registry to derive full groups from DeviceMesh topology.
"""

import logging

import torch
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.distributed.mesh_registry import get_all_replica_groups
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import (
    NeuronFXPass,
)

logger = logging.getLogger(__name__)

# Maps collective op to the index of its "group" argument
# e.g:
#   all_reduce(tensor, reduce_op, group) -> 2
#   reduce_scatter_tensor(tensor, reduce_op, scatter_dim, group) -> 3
#   broadcast(tensor, src, group) -> 2
_COLLECTIVE_OPS_GROUP_INDEX = {
    "_c10d_functional.all_reduce.default": 2,
    "_c10d_functional.all_reduce_coalesced.default": 2,
    "_c10d_functional.all_gather_into_tensor.default": 2,
    "_c10d_functional.all_gather_into_tensor_coalesced.default": 2,
    "_c10d_functional.reduce_scatter_tensor.default": 3,
    "_c10d_functional.reduce_scatter_tensor_coalesced.default": 3,
    "_c10d_functional.all_to_all_single.default": 3,
    "_dtensor.shard_dim_alltoall.default": 3,
    "_c10d_functional.broadcast.default": 2,
}


def _get_process_group_ranks(group_name: str) -> list[list[int]]:
    """
    Get all replica groups for a process group (SPMD-compatible).

    For mesh-based PGs (registered from DeviceMesh topology) and raw
    dist.new_group PGs (captured at creation), returns the full replica groups.

    Args:
        group_name: Process group identifier (e.g., "0", "3", etc.)

    Returns:
        List of replica groups, each a list of rank IDs.

    Raises:
        RuntimeError: If the group cannot be resolved to complete replica groups.
            Compilation stops, because the world group gives wrong numerics.

    Example:
        # 2D mesh (4, 2) with FSDP outer, TP inner
        >>> _get_process_group_ranks("tp_pg")
        [[0, 1], [2, 3], [4, 5], [6, 7]]
        >>> _get_process_group_ranks("fsdp_pg")
        [[0, 2, 4, 6], [1, 3, 5, 7]]
    """
    groups = get_all_replica_groups(group_name)
    logger.debug(f"Process group '{group_name}' has replica groups: {groups}")
    return groups


def _is_replica_groups(group_arg) -> bool:
    """Whether ``group_arg`` is a legalized group: the string of a list of replica groups,
    for example '[[0, 1], [2, 3]]'."""
    return isinstance(group_arg, str) and group_arg.startswith("[[")


class CollectiveLegalization(NeuronFXPass):
    """Rewrite collective group names as explicit replica groups.

    Args:
        state (NeuronFXPassState | None, optional): Shared state used for pass
            artifact dumping. Defaults to ``None``.

    Note:
        Convert identifiers such as ``'0'`` to groups such as ``'[[0, 1]]'``
        for consistent SPMD compilation across ranks.
    """

    runs_on_region_bodies = True

    def call(self, gm: torch.fx.GraphModule) -> PassResult:
        """Rewrite supported collective nodes in an FX graph.

        Args:
            gm (torch.fx.GraphModule): FX graph module to legalize.

        Returns:
            PassResult: Graph module and whether any collective argument changed.
        """
        modified = False

        for node in gm.graph.nodes:
            if node.op == "call_function" and str(node.target) in _COLLECTIVE_OPS_GROUP_INDEX:
                args = list(node.args)
                group_index = _COLLECTIVE_OPS_GROUP_INDEX[str(node.target)]
                group_arg = args[group_index]
                if _is_replica_groups(group_arg):
                    # Legalized already. A replica group list is not a group name, so the
                    # lookup would raise.
                    continue
                replica_groups = _get_process_group_ranks(group_arg)
                logger.debug(f"Collective {node.target}: group ({group_arg}) -> ({replica_groups})")
                args[group_index] = str(replica_groups)
                node.args = tuple(args)
                modified = True

        if modified:
            gm.recompile()

        return PassResult(gm, modified=modified)

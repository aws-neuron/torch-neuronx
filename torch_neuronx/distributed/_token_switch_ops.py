"""Packed NKI operations for the Neuron TokenSwitch."""

from __future__ import annotations

import torch
import torch.distributed as dist

_LNC: int | None = None


def build_ep_replica_group_ranks(process_group: dist.ProcessGroup) -> list[list[int]]:
    """Resolve complete replica groups from a standard process group."""
    from torch_neuronx.distributed import mesh_registry

    _resolve_lnc_grid()
    pg_name = process_group.group_name
    ep_ranks = mesh_registry._get_registered_replica_groups(pg_name)
    if ep_ranks is None:
        local_ranks = dist.get_process_group_ranks(process_group)
        if local_ranks != list(range(dist.get_world_size())):
            raise ValueError(
                "The process group has no complete replica-group table. "
                "Create all sibling groups with new_group or DeviceMesh."
            )
        ep_ranks = [local_ranks]
    world_ranks = [rank for ranks in ep_ranks for rank in ranks]
    if sorted(world_ranks) != list(range(dist.get_world_size())):
        raise ValueError("The replica-group table must contain every world rank exactly once.")
    local_ranks = dist.get_process_group_ranks(process_group)
    if local_ranks not in ep_ranks or any(len(ranks) != len(local_ranks) for ranks in ep_ranks):
        raise ValueError("The replica-group table must contain equal-size sibling process groups.")
    _validate_packed_ep_ranks(ep_ranks)
    return ep_ranks


def _validate_packed_ep_ranks(ep_ranks: list[list[int]]) -> None:
    """Check the device groups required by packed A2AV on Trn3."""
    if not ep_ranks:
        raise ValueError("Packed A2AV requires at least one EP replica group.")
    for ranks in ep_ranks:
        ep_size = len(ranks)
        if ep_size not in (8, 16, 32, 64, 96, 128):
            raise ValueError(
                "Packed TokenSwitch requires EP in {8, 16, 32, 64, 96, 128}. "
                f"The replica group has {ep_size} ranks."
            )
        expected = list(range(ranks[0], ranks[0] + ep_size))
        if ranks != expected or ranks[0] % 4 != 0:
            raise ValueError(
                "Packed A2AV requires sequential, four-rank-aligned replica groups. "
                f"The ranks are {ranks}."
            )


def _resolve_lnc_grid() -> tuple[int]:
    def _resolve_lnc() -> int:
        """Cache the LNC configuration before graph capture."""
        global _LNC
        if _LNC is None:
            from torch_neuronx.utils import get_logical_neuron_cores

            _LNC = int(get_logical_neuron_cores())
        return _LNC

    logical_neuron_cores = _resolve_lnc()
    if logical_neuron_cores != 2:
        # TODO:(apoorvgu) - Remove this limitation once LNC=1 support is added to EP kernels
        raise RuntimeError(
            "Packed A2AV requires NEURON_LOGICAL_NC_CONFIG=2. "
            f"The configuration has {logical_neuron_cores} logical NeuronCore(s)."
        )
    return (logical_neuron_cores,)


def _permute_a2av_kernel(
    hidden_states,
    packed_source_indices,
    send_counts,
    recv_capacity,
    ep_ranks,
):
    """Dispatch packed rows into local-expert-major order.

    ``send_counts`` has shape ``[EP, NLE]``. Returns the receive buffer, the
    ``[EP, NLE]`` rows received from each source for each local expert, and
    the regroup indices that combine needs when NLE > 1.
    """
    from nki.collectives import ReplicaGroup
    from nkilib.experimental.collectives.a2av_train import permute_a2av

    from torch_neuronx.nki_hop import wrap_nki

    grid = _resolve_lnc_grid()
    received, _, recv_counts, regroup_indices, _ = wrap_nki(permute_a2av)[grid](
        hidden_states=hidden_states,
        send_counts=send_counts,
        recv_capacity=int(recv_capacity),
        replica_group=ReplicaGroup(ep_ranks),
        packed_source_indices=packed_source_indices,
    )
    return received, recv_counts, regroup_indices


def build_packed_source_indices(expert_ids, send_counts):
    """Build stable peer segments with the packed NKI routing kernel."""
    from nkilib.experimental.collectives.a2av_train.build_packed_routing import (
        build_packed_routing,
    )

    from torch_neuronx.nki_hop import wrap_nki

    grid = _resolve_lnc_grid()
    return wrap_nki(build_packed_routing)[grid](expert_ids.to(torch.int32), send_counts)


def _unpermute_a2av_kernel(
    output,
    packed_source_indices,
    send_counts,
    recv_counts,
    ep_ranks,
    regroup_indices,
    num_local_experts,
):
    """Combine local-expert-major rows into the original source order.

    ``send_counts`` and ``recv_counts`` are ``[1, EP]`` rank totals.
    """
    from nki.collectives import ReplicaGroup
    from nkilib.experimental.collectives.a2av_train import unpermute_a2av

    from torch_neuronx.nki_hop import wrap_nki

    grid = _resolve_lnc_grid()
    # Keep the kernel defaults for NLE=1 so that the single-expert kernel call does not change.
    regroup = (
        {}
        if num_local_experts == 1
        else {"regroup_indices": regroup_indices, "num_local_experts": num_local_experts}
    )
    return wrap_nki(unpermute_a2av)[grid](
        output=output,
        send_counts=send_counts,
        recv_counts=recv_counts,
        replica_group=ReplicaGroup(ep_ranks),
        packed_source_indices=packed_source_indices,
        **regroup,
    )

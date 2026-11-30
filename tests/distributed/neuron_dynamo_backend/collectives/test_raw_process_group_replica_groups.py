"""Distributed coverage for raw new_group replica-group reconstruction."""

import pytest
import torch.distributed as dist

from tests.distributed.collective_ops.base_collective_op import BaseCollectiveOpTest
from torch_neuronx.distributed.mesh_registry import (
    clear_mesh_registry,
    get_all_replica_groups,
)


def _get_member_groups(rank, groups):
    member_groups = None
    for ranks in groups:
        device_group = dist.new_group(ranks=ranks)
        cpu_group = dist.new_group(ranks=ranks, backend="gloo")
        if rank in ranks:
            member_groups = (device_group, cpu_group)
    assert member_groups is not None
    return member_groups


def run_raw_partition_test(rank, world_size, kwargs):
    """Every raw group name resolves to its complete sibling partition."""
    clear_mesh_registry()

    tp_groups = [[0, 1], [2, 3]]
    fsdp_groups = [[0, 2], [1, 3]]

    tp_member_groups = _get_member_groups(rank, tp_groups)
    fsdp_member_groups = _get_member_groups(rank, fsdp_groups)

    for group in tp_member_groups:
        assert get_all_replica_groups(group.group_name) == tp_groups
    for group in fsdp_member_groups:
        assert get_all_replica_groups(group.group_name) == fsdp_groups


def run_lone_group_test(rank, world_size, kwargs):
    """A lone raw group is completed with the sibling groups of the eager backend."""
    clear_mesh_registry()
    group = dist.new_group(ranks=[0, 1])

    if rank in [0, 1]:
        assert get_all_replica_groups(group.group_name) == [[0, 1], [2, 3]]


class TestRawProcessGroupReplicaGroups(BaseCollectiveOpTest):
    """Verify PTN's raw new_group capture on a four-rank partition."""

    @property
    def world_size(self):
        return 4

    @pytest.mark.multi_device
    def test_raw_partition_replica_groups(self):
        self.distributed_tester.run_test(run_raw_partition_test)

    @pytest.mark.multi_device
    def test_lone_group_completes_siblings(self):
        self.distributed_tester.run_test(run_lone_group_test)

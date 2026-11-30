"""Tests that the collective lowering rejects a group string without replica groups."""

import pytest
import torch

import torch_neuronx
from torch_neuronx.python_ops.torch_mlir.ops.collectives import get_all_reduce_kernel


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestCollectiveReplicaGroups:
    def test_valid_replica_groups_lower(self):
        x = torch.ones(4, device="neuron")
        get_all_reduce_kernel(coalesced=False).lower(x, reduce_op="sum", group_name="[[0, 1]]")

    @pytest.mark.parametrize("group_name", ["0", ""])
    def test_group_without_replica_groups_raises(self, group_name, monkeypatch):
        monkeypatch.setenv("WORLD_SIZE", "4")
        x = torch.ones(4, device="neuron")
        with pytest.raises(Exception, match="Collective has no replica groups"):
            get_all_reduce_kernel(coalesced=False).lower(x, reduce_op="sum", group_name=group_name)

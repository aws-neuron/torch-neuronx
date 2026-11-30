import os

import pytest
import torch
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import instantiate_parametrized_tests, parametrize
from torch.testing._internal.distributed._tensor.common_dtensor import with_comms

import torch_neuronx
from tests.distributed.dtensor.common_distributed import NeuronDistributedBase
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    get_pytest_worker_index,
    get_rank_core,
    track_neuron_ops,
)

pytestmark = pytest.mark.neuron_cores(2)


class DistGatherRowLookupTest(NeuronDistributedBase, MultiProcessTestCase):
    _world_size = 2

    @property
    def device_type(self):
        return "neuron"

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def destroy_pg(self, device_id=None) -> None:
        if device_id is None:
            device_id = torch_neuronx.current_device()
        torch.distributed.barrier(device_ids=[device_id])
        torch.distributed.destroy_process_group()

    @classmethod
    def _run(cls, rank, test_name, file_name, parent_pipe, **kwargs):
        process_index = get_pytest_worker_index()
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(get_rank_core(rank))
        rt_port = int(os.environ.get("NEURON_RT_PORT", "2025"))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"localhost:{rt_port + process_index}"
        super()._run(rank, test_name, file_name, parent_pipe, **kwargs)

    @with_comms
    @parametrize("index_placement", [Replicate(), Shard(0)])
    def test_rope_gather_row_lookup(self, index_placement):
        """A RoPE gather on DTensors takes the row path on each local tensor."""
        mesh = DeviceMesh(self.device_type, list(range(self.world_size)))
        g = torch.Generator().manual_seed(0)
        cache_cpu = torch.randn(64, 16, generator=g, requires_grad=True)
        positions = torch.randint(0, 64, (2, 32), generator=g)
        grad_out = torch.randn(2, 32, 1, 16, generator=g)

        def rope_gather(cache, pos):
            x = cache[None, :, None, :].expand(2, -1, -1, -1)
            return torch.gather(x, 1, pos.view(2, 32, 1, 1).expand(2, 32, 1, 16))

        expected = rope_gather(cache_cpu, positions)
        expected.backward(grad_out)

        cache = distribute_tensor(cache_cpu.detach().to(self.device_type), mesh, [Replicate()])
        cache.requires_grad_()
        pos = distribute_tensor(positions.to(self.device_type), mesh, [index_placement])
        with track_neuron_ops():
            out = rope_gather(cache, pos)
            out.backward(distribute_tensor(grad_out.to(self.device_type), mesh, out.placements))
            torch.neuron.synchronize()
            assert_op_runs_on_neuron("aten::index_select")

        self.assertEqual(out.full_tensor().cpu(), expected, atol=0, rtol=0)
        self.assertEqual(cache.grad.full_tensor().cpu(), cache_cpu.grad, atol=1e-5, rtol=1e-5)


instantiate_parametrized_tests(DistGatherRowLookupTest)

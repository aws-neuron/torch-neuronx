"""Tests for the DTensor any / all handler: a sharded input is reduced locally and all-reduced
instead of all-gathered, with the same values."""

import os

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, _random, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.placement_types import Partial, _StridedShard
from torch.testing._internal import common_distributed
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.distributed._tensor.common_dtensor import with_comms

import torch_neuronx
from tests.distributed.dtensor.common_distributed import NeuronDistributedBase
from tests.utils.neuron_test_utils import get_pytest_worker_index, get_rank_core
from torch_neuronx.distributed.tensor import bool_reduction

pytestmark = pytest.mark.neuron_cores(4)

for _name in (
    "test_any_all_values_match_full_tensor",
    "test_sharded_input_all_reduces_instead_of_all_gather",
    "test_partial_input_is_reduced_first",
    "test_trunc_normal_bitwise_to_upstream_path",
    "test_compiled_any_all_match_full_tensor",
):
    common_distributed.TIMEOUT_OVERRIDE[_name] = 300

aten = torch.ops.aten
REPLICATE = (Replicate(), Replicate())


def _use_handler(on):
    handlers = DTensor._op_dispatcher._custom_op_handlers
    for op in (aten.any.default, aten.all.default):
        if on:
            handlers[op] = bool_reduction.bool_full_reduction_handler
        else:
            handlers.pop(op, None)


def _gather_counts(comm):
    return {str(k): v for k, v in comm.get_comm_counts().items() if "all_gather" in str(k)}


class DTensorBoolReductionTest(NeuronDistributedBase, MultiProcessTestCase):
    _world_size = 4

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

    def _mesh(self):
        return init_device_mesh(self.device_type, (2, 2), mesh_dim_names=("dp", "tp"))

    @with_comms
    def test_any_all_values_match_full_tensor(self):
        """any / all match the full tensor in value, dtype and placement, incl. uneven shards."""
        mesh = self._mesh()
        cases = []
        for shape in ((8, 6), (7, 5), (3,)):
            n = 1
            for s in shape:
                n *= s
            zeros = torch.zeros(shape, dtype=torch.bool)
            one = zeros.clone().view(-1)
            one[n - 1] = True
            ones = torch.ones(shape, dtype=torch.bool)
            hole = ones.clone().view(-1)
            hole[n // 2] = False
            ramp = torch.arange(n).view(shape)
            cases += [zeros, one.view(shape), ones, hole.view(shape), ramp.float() - 2.0]
            cases.append((ramp % 3).to(torch.uint8))
        placements = [(Shard(0), Shard(0)), (Shard(0), Replicate()), (Replicate(), Shard(0))]
        for full in cases:
            extra = [(Shard(0), Shard(1))] if full.dim() == 2 else []
            if full.shape[0] % 4 == 0:
                extra.append((_StridedShard(0, split_factor=2), Shard(0)))
            for plc in placements + extra:
                dt = distribute_tensor(full.to(self.device_type), mesh, plc)
                for fn in (torch.any, torch.all):
                    out = fn(dt)
                    self.assertEqual(out.placements, REPLICATE)
                    self.assertEqual(out.full_tensor().cpu(), fn(full), msg=f"{fn} {plc}")

    @with_comms
    def test_sharded_input_all_reduces_instead_of_all_gather(self):
        """A sharded input stays local: one all-reduce per sharded mesh dim, no all-gather."""
        mesh = self._mesh()
        full = torch.zeros(16, 32, dtype=torch.bool)
        full[13, 7] = True
        dt = distribute_tensor(full.to(self.device_type), mesh, (Shard(0), Shard(1)))
        with CommDebugMode() as comm:
            out_any = dt.any()
            out_all = dt.all()
        self.assertEqual(_gather_counts(comm), {})
        self.assertEqual(comm.get_total_counts(), 4)
        self.assertEqual(out_any.placements, REPLICATE)
        self.assertTrue(bool(out_any))
        self.assertFalse(bool(out_all))
        self.assertTrue(bool(dt.logical_not().any()))

    @with_comms
    def test_compiled_any_all_match_full_tensor(self):
        """any / all under torch.compile match the full tensor for a sharded input."""
        mesh = self._mesh()
        compiled = torch.compile(lambda x: (x.any(), x.all()), backend="neuron", fullgraph=True)
        for full in (torch.zeros(16, 32, dtype=torch.bool), torch.ones(16, 32, dtype=torch.bool)):
            full = full.clone()
            full[13, 7] = ~full[13, 7]
            dt = distribute_tensor(full.to(self.device_type), mesh, (Shard(0), Shard(1)))
            for fn, out in zip((torch.any, torch.all), compiled(dt), strict=True):
                self.assertEqual(out.placements, REPLICATE)
                self.assertEqual(out.full_tensor().cpu(), fn(full))

    @with_comms
    def test_partial_input_is_reduced_first(self):
        """A Partial input is reduced before any / all; the local value alone gives True."""
        mesh = self._mesh()
        sign = 1.0 if mesh.get_local_rank("dp") == 0 else -1.0
        local = torch.full((4,), sign, device=self.device_type)
        partial = DTensor.from_local(local, mesh, (Partial(), Replicate()))
        self.assertTrue(bool(local.any()))
        self.assertEqual(partial.any().placements, REPLICATE)
        self.assertFalse(bool(partial.any()))
        self.assertFalse(bool(partial.all()))
        mixed = DTensor.from_local(local, mesh, (Partial(), Shard(0)))
        self.assertFalse(bool(mixed.any()))

    @with_comms
    def test_trunc_normal_bitwise_to_upstream_path(self):
        """trunc_normal_ on sharded DTensors gives the same bits with and without the handler."""
        mesh = self._mesh()
        shapes = (
            ((40, 24), (Shard(0), Shard(0))),
            ((2, 30, 12), (Shard(0), Shard(1))),
            ((10,), (Shard(0), Shard(0))),
        )
        results = []
        try:
            for on in (False, True):
                _use_handler(on)
                torch.manual_seed(42)
                _random._rng_tracker = None
                locs = []
                with CommDebugMode() as comm:
                    for shape, plc in shapes:
                        for std, a, b in ((0.02, -2.0, 2.0), (0.2, -0.4, 0.4), (1.0, -0.2, 0.2)):
                            dt = distribute_tensor(
                                torch.empty(shape, device=self.device_type), mesh, plc
                            )
                            nn.init.trunc_normal_(dt, std=std, a=a, b=b)
                            locs.append(dt.to_local().cpu())
                self.assertEqual(_gather_counts(comm) == {}, on)
                results.append(locs)
        finally:
            _use_handler(True)
        for ref, got in zip(*results, strict=True):
            self.assertEqual(got.view(torch.int32), ref.view(torch.int32), atol=0, rtol=0)

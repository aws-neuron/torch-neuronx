"""Collectives on DeviceMesh groups whose ranks are not sorted (torch 2.15 preserve_rank_order).

With ``preserve_rank_order=True`` torch keeps the mesh order inside each group, so group rank i
is the i-th rank of the mesh row, not the i-th smallest rank. Each rank sends
``global_rank * 100 + arange(n)``, so a wrong chunk order changes the values.

Run with enough visible cores for world_size=4:

    NEURON_RT_VISIBLE_CORES=0-3 ./tools/run-test \
        tests/distributed/neuron_dynamo_backend/collectives/test_preserve_rank_order.py -v
"""

import inspect

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.distributed.device_mesh import DeviceMesh

from tests.distributed.collective_ops.base_collective_op import BaseCollectiveOpTest
from torch_neuronx.neuron_dynamo_backend import set_model_name

pytestmark = [
    pytest.mark.neuron_cores(4),
    pytest.mark.skipif(
        "preserve_rank_order" not in inspect.signature(DeviceMesh.__init__).parameters,
        reason="DeviceMesh(preserve_rank_order=...) needs torch 2.15 or later",
    ),
]

# dim 1 of the 2-D mesh has groups [2, 0] and [3, 1]; the 1-D mesh is one permuted group.
MESHES = {"2d": ([[2, 0], [3, 1]], 1), "1d": ([3, 1, 2, 0], 0)}
OPS = ["all_gather", "reduce_scatter", "all_to_all", "broadcast", "all_reduce"]


@pytest.fixture(autouse=True)
def reset_dynamo():
    torch._dynamo.reset()


def _expected(ranks, rank, n):
    """CPU results for a group whose group rank i is global rank ranks[i]."""
    xs = {r: r * 100 + torch.arange(n, dtype=torch.float32) for r in ranks}
    c = n // len(ranks)
    j = ranks.index(rank)
    return {
        "all_gather": torch.cat([xs[r] for r in ranks]),
        "reduce_scatter": sum(xs[r][j * c : (j + 1) * c] for r in ranks),
        "all_to_all": torch.cat([xs[r][j * c : (j + 1) * c] for r in ranks]),
        "broadcast": xs[ranks[0]],
        "all_reduce": sum(xs[r] for r in ranks),
    }


def _c10d(name, x, pg, gs):
    n = x.numel()
    if name == "all_gather":
        out = torch.empty(n * gs, device=x.device)
        dist.all_gather_into_tensor(out, x, group=pg)
    elif name == "reduce_scatter":
        out = torch.empty(n // gs, device=x.device)
        dist.reduce_scatter_tensor(out, x.clone(), group=pg)
    elif name == "all_to_all":
        out = torch.empty(n, device=x.device)
        dist.all_to_all_single(out, x.clone(), group=pg)
    elif name == "broadcast":
        out = x.clone()
        dist.broadcast(out, group=pg, group_src=0)
    else:
        out = x.clone()
        dist.all_reduce(out, group=pg)
    return out


def _funcol(name, group):
    return {
        "all_gather": lambda t: funcol.all_gather_tensor(t, 0, group),
        "reduce_scatter": lambda t: funcol.reduce_scatter_tensor(t, "sum", 0, group),
        "all_to_all": lambda t: funcol.all_to_all_single(t, None, None, group),
        "broadcast": lambda t: funcol.broadcast(t, 0, group),
        "all_reduce": lambda t: funcol.all_reduce(t, "sum", group),
    }[name]


def run_preserve_rank_order(rank, world_size, kwargs):
    mesh_list, dim = MESHES[kwargs["mesh"]]
    mode = kwargs["mode"]
    device = torch.device(f"neuron:{rank}")
    mesh = DeviceMesh("neuron", torch.tensor(mesh_list), preserve_rank_order=True)
    pg = mesh.get_group(dim)
    ranks = dist.get_process_group_ranks(pg)
    rows = mesh_list if isinstance(mesh_list[0], list) else [mesh_list]
    assert ranks == next(row for row in rows if rank in row)

    gs = len(ranks)
    n = 4 * gs
    x = (rank * 100 + torch.arange(n, dtype=torch.float32)).to(device)
    exp = _expected(ranks, rank, n)

    got = {}
    for name in kwargs["ops"]:
        if mode == "c10d":
            got[name] = _c10d(name, x, pg, gs)
            continue
        fn = _funcol(name, (mesh, dim))
        if mode == "compile":
            torch._dynamo.reset()
            set_model_name(f"preserve_rank_order_{kwargs['mesh']}_{name}_rank{rank}")
            fn = torch.compile(fn, backend="neuron", fullgraph=True)
        out = fn(x.clone())
        got[name] = out.wait() if isinstance(out, funcol.AsyncCollectiveTensor) else out

    torch.neuron.synchronize()
    for name, value in got.items():
        torch.testing.assert_close(value.cpu(), exp[name], atol=0, rtol=0, msg=name)
    dist.barrier(device_ids=[rank])


class TestPreserveRankOrder(BaseCollectiveOpTest):
    @property
    def world_size(self):
        return 4

    @pytest.mark.multi_device
    @pytest.mark.parametrize("mode", ["c10d", "funcol", "compile"])
    @pytest.mark.parametrize("mesh", ["2d", "1d"])
    def test_collectives_follow_group_rank_order(self, mesh, mode):
        """Collective results follow the mesh order of an unsorted group."""
        ops = [op for op in OPS if not (mode == "compile" and op == "broadcast")]
        self.distributed_tester.run_test(run_preserve_rank_order, mesh=mesh, mode=mode, ops=ops)

    @pytest.mark.multi_device
    # Not strict: seen on trn3 only; trn2 was not run.
    @pytest.mark.xfail(
        strict=False,
        reason=(
            "Compiled funcol.broadcast: the StableHLO collective_broadcast has the right "
            "replica groups, but on trn3 the source is not the first rank of each group "
            "(groups [2, 0], [3, 1] get ranks 0 and 1; group [3, 1, 2, 0] gets rank 0). "
            "TorchToNeuron also drops src."
            " Tickets: P555316244, NCC-10264."
        ),
    )
    @pytest.mark.parametrize("mesh", ["2d", "1d"])
    def test_compiled_broadcast_follows_group_rank_order(self, mesh):
        """Compiled broadcast takes group rank 0 of an unsorted group as the source."""
        self.distributed_tester.run_test(
            run_preserve_rank_order, mesh=mesh, mode="compile", ops=["broadcast"]
        )

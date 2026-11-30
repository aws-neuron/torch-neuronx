import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from tests.distributed.collective_ops.base_collective_op import BaseCollectiveOpTest
from torch_neuronx.neuron_dynamo_backend import set_model_name


@pytest.fixture(autouse=True)
def reset_dynamo():
    """Reset dynamo compilation cache before each test"""
    torch._dynamo.reset()


# Define functional collective operations to test
COLLECTIVE_OPERATIONS = [
    ("all_reduce_sum", lambda x, mesh: funcol.all_reduce(x, reduceOp="sum", group=mesh)),
    ("all_reduce_avg", lambda x, mesh: funcol.all_reduce(x, reduceOp="avg", group=mesh)),
    ("all_reduce_min", lambda x, mesh: funcol.all_reduce(x, reduceOp="min", group=mesh)),
    ("all_reduce_max", lambda x, mesh: funcol.all_reduce(x, reduceOp="max", group=mesh)),
    ("all_gather_tensor", lambda x, mesh: funcol.all_gather_tensor(x, gather_dim=0, group=mesh)),
    (
        "reduce_scatter_tensor",
        lambda x, mesh: funcol.reduce_scatter_tensor(x, "sum", scatter_dim=0, group=mesh),
    ),
    (
        "all_reduce_coalesced",
        lambda x, mesh: funcol.all_reduce_coalesced([x], reduceOp="sum", group=mesh)[0],
    ),
    (
        "all_gather_into_tensor_coalesced",
        lambda x, mesh: funcol.all_gather_into_tensor_coalesced([x], group=mesh)[0],
    ),
    (
        "reduce_scatter_tensor_coalesced",
        lambda x, mesh: funcol.reduce_scatter_tensor_coalesced(
            [x], "sum", scatter_dim=[0], group=mesh
        )[0],
    ),
    # (
    #     "all_to_all",
    #     lambda x, mesh: funcol.all_to_all_single(
    #         x, output_split_sizes=None, input_split_sizes=None, group=mesh
    #     ),
    # ),
]


def _test_single_collective(
    collective_name, collective_fn, rank, world_size, process_group, device
):
    """Test a single collective operation"""
    set_model_name(f"{collective_name}_rank{rank}")

    x = torch.tensor([rank + 1.0, rank + 2.0, rank + 3.0, rank + 4.0] * world_size, device=device)

    eager_result = collective_fn(x.clone(), process_group)
    compiled_fn = torch.compile(lambda t: collective_fn(t, process_group), backend="neuron")
    compiled_result = compiled_fn(x.clone())

    torch.neuron.synchronize()

    torch.testing.assert_close(eager_result.cpu(), compiled_result.cpu(), atol=1e-5, rtol=1e-4)


def run_permute_tensor_test(rank, world_size, kwargs):
    """Test permute_tensor collective operation with torch.compile"""
    device = torch.neuron.current_device()
    process_group = dist.group.WORLD

    set_model_name(f"permute_tensor_rank{rank}")

    x = torch.tensor([rank + 1.0, rank + 2.0, rank + 3.0, rank + 4.0] * world_size, device=device)
    permutation = list(range(world_size))
    permutation.reverse()

    cpu_pg = dist.new_group(backend="gloo")
    eager_result = funcol.permute_tensor(x.cpu(), permutation, group=cpu_pg)
    compiled_fn = torch.compile(
        lambda t: funcol.permute_tensor(t, permutation, group=process_group), backend="neuron"
    )
    compiled_result = compiled_fn(x.clone())

    torch.neuron.synchronize()

    torch.testing.assert_close(eager_result, compiled_result.cpu(), atol=1e-5, rtol=0)


def run_functional_collectives_test(rank, world_size, kwargs):
    """Test all functional collective operations with torch.compile"""
    device = torch.device(f"neuron:{rank}")
    process_group = dist.group.WORLD

    for collective_name, collective_fn in COLLECTIVE_OPERATIONS:
        _test_single_collective(
            collective_name, collective_fn, rank, world_size, process_group, device
        )
        dist.barrier(device_ids=[rank])


def run_coalesced_subgroup_test(rank, world_size, kwargs):
    """Compiled coalesced collectives must reduce over the subgroup, not the world."""
    device = torch.device(f"neuron:{rank}")
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    pg = groups[rank // 2]
    subgroup_sum = sum(m + 1.0 for m in ([0, 1] if rank < 2 else [2, 3]))

    ops = {
        "all_reduce_coalesced": lambda a, b: funcol.all_reduce_coalesced([a, b], "sum", pg),
        "all_gather_into_tensor_coalesced": lambda a, b: funcol.all_gather_into_tensor_coalesced(
            [a, b], pg
        ),
        "reduce_scatter_tensor_coalesced": lambda a, b: funcol.reduce_scatter_tensor_coalesced(
            [a, b], "sum", [0, 0], pg
        ),
    }
    for name, fn in ops.items():
        torch._dynamo.reset()
        set_model_name(f"{name}_subgroup_rank{rank}")
        a = torch.full((4,), rank + 1.0, device=device)
        b = torch.full((8,), rank + 1.0, device=device)
        eager = fn(a.clone(), b.clone())
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)(a.clone(), b.clone())
        torch.neuron.synchronize()
        if name == "all_reduce_coalesced":
            assert eager[0].cpu()[0].item() == subgroup_sum
        for e, c in zip(eager, compiled, strict=True):
            torch.testing.assert_close(e.cpu(), c.cpu(), atol=1e-5, rtol=1e-4)
        dist.barrier(device_ids=[rank])


def run_subgroup_collectives_test(rank, world_size, kwargs):
    """Compiled single-tensor collectives must use the subgroup, not the world."""
    device = torch.device(f"neuron:{rank}")
    members = [[0, 1], [2, 3]]
    pg = [dist.new_group(m) for m in members][rank // 2]
    cpu_pg = [dist.new_group(m, backend="gloo") for m in members][rank // 2]
    x = torch.tensor([rank + 1.0, rank + 2.0, rank + 3.0, rank + 4.0] * 2, device=device)

    cases = {
        "all_gather_tensor": (
            lambda t: funcol.all_gather_tensor(t, 0, pg),
            lambda t: funcol.all_gather_tensor(t, 0, pg),
        ),
        "all_to_all_single": (
            lambda t: funcol.all_to_all_single(t, None, None, pg),
            lambda t: funcol.all_to_all_single(t, None, None, pg),
        ),
        "permute_tensor": (
            lambda t: funcol.permute_tensor(t, [1, 0], group=pg),
            lambda t: funcol.permute_tensor(t.cpu(), [1, 0], group=cpu_pg),
        ),
    }
    for name, (fn, reference_fn) in cases.items():
        torch._dynamo.reset()
        set_model_name(f"{name}_subgroup_rank{rank}")
        compiled = torch.compile(fn, backend="neuron", fullgraph=True)(x.clone())
        torch.neuron.synchronize()
        torch.testing.assert_close(reference_fn(x.clone()).cpu(), compiled.cpu(), atol=1e-5, rtol=0)
        dist.barrier(device_ids=[rank])


class TestFunctionalCollectives(BaseCollectiveOpTest):
    """Test class for functional collectives unit tests using DistributedTester."""

    @pytest.mark.multi_device
    def test_compile_functional_collectives(self, monkeypatch):
        """Test functional collective operations with torch.compile."""
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_functional_collectives_test)

    @pytest.mark.multi_device
    def test_compile_permute_tensor(self, monkeypatch):
        """Test permute_tensor collective operation with torch.compile."""
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_permute_tensor_test)


def _run_group_all_reduce(rank, pg, name):
    """Compare a compiled all_reduce on a group with the eager result."""
    x = torch.full((4,), rank + 1.0, device=torch.device(f"neuron:{rank}"))
    fn = lambda t: funcol.all_reduce(t, "sum", pg)  # noqa: E731
    set_model_name(f"{name}_rank{rank}")
    eager = fn(x.clone())
    compiled = torch.compile(fn, backend="neuron", fullgraph=True)(x.clone())
    torch.neuron.synchronize()
    torch.testing.assert_close(eager.cpu(), compiled.cpu(), atol=1e-5, rtol=1e-4)
    return eager.cpu()[0].item()


def run_lone_group_test(rank, world_size, kwargs):
    """A lone new_group has no registered partition. Compiled must match eager."""
    pg = dist.new_group([0, 1])
    if rank < 2:
        assert _run_group_all_reduce(rank, pg, "lone_group") == 3.0
    dist.barrier(device_ids=[rank])


def run_local_synchronization_group_test(rank, world_size, kwargs):
    """With use_local_synchronization each rank knows only its own group."""
    cell = [0, 1] if rank < 2 else [2, 3]
    pg = dist.new_group(cell, use_local_synchronization=True)
    expected = 3.0 if rank < 2 else 7.0
    assert _run_group_all_reduce(rank, pg, "local_sync_group") == expected
    dist.barrier(device_ids=[rank])


class TestSubgroupCollectives(BaseCollectiveOpTest):
    """Compiled collectives on a subgroup of a four-rank world."""

    @property
    def world_size(self):
        return 4

    @pytest.mark.multi_device
    def test_compile_coalesced_subgroup(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_coalesced_subgroup_test)

    @pytest.mark.multi_device
    def test_compile_subgroup_collectives(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_subgroup_collectives_test)

    @pytest.mark.multi_device
    def test_compile_lone_group(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_lone_group_test)

    @pytest.mark.multi_device
    def test_compile_local_synchronization_group(self, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_MLIR_ATEN_OPS", "1")
        self.distributed_tester.run_test(run_local_synchronization_group_test)

"""A collective dispatch on a cache hit compares environ with the environment copy one time."""

import pytest
import torch
import torch.distributed as dist

from torch_neuronx import _C

from .base_collective_op import BaseCollectiveOpTest

_DISPATCHES = 10


def run_environ_comparison_count_test(rank, world_size, kwargs):
    tensor = torch.ones(1024).to("neuron")
    gathered = torch.empty(1024 * world_size).to("neuron")
    collective = {
        "all_reduce": lambda: dist.all_reduce(tensor),
        "all_gather": lambda: dist.all_gather_into_tensor(gathered, tensor),
        "reduce_scatter": lambda: dist.reduce_scatter_tensor(tensor, gathered),
    }[kwargs["collective"]]
    collective()  # Lower and compile, so that the counted calls are cache hits.
    before = _C._environ_comparison_count()
    for _ in range(_DISPATCHES):
        collective()
    assert (_C._environ_comparison_count() - before) / _DISPATCHES == 1


class TestCollectiveEnvironmentReads(BaseCollectiveOpTest):
    @pytest.mark.parametrize("collective", ["all_reduce", "all_gather", "reduce_scatter"])
    def test_cache_hit_collective_compares_environ_one_time(self, collective):
        self.distributed_tester.run_test(run_environ_comparison_count_test, collective=collective)

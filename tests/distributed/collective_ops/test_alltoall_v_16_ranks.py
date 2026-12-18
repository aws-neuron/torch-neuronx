"""Uneven all-to-all on 16 ranks (4 trn2 chips).

The 16 ranks need more cores than a CI core window has, so CI runs this file with one
pytest worker on the full host.
"""

import os

import torch
import torch.distributed as dist

from . import test_alltoall_v as a2av
from .base_collective_op import BaseCollectiveOpTest


def run_one_rank_per_chip_groups_test(rank, world_size, kwargs):
    """Uneven all-to-all on groups with one rank on each chip, for example [0, 4, 8, 12]
    with 4 ranks on each chip. The trn2 runtime cannot run all_to_all_v on these groups, so
    they take the padded fallback.
    """
    ranks_per_chip = 8 // int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    groups = [list(range(start, world_size, ranks_per_chip)) for start in range(ranks_per_chip)]
    handles = [dist.new_group(g) for g in groups]
    mine = groups[rank % ranks_per_chip]
    input_t, output_t, in_sizes, out_sizes = a2av._build_uneven_alltoall_v_input(
        rank, mine, a2av._default_send_rows, 1, torch.float32
    )
    dist.all_to_all_single(
        output_t,
        input_t,
        output_split_sizes=out_sizes,
        input_split_sizes=in_sizes,
        group=handles[rank % ranks_per_chip],
    )
    a2av.verify_alltoall_v_results(rank, output_t, out_sizes, mine, world_size)
    dist.barrier()


class TestAllToAllV16Ranks(BaseCollectiveOpTest):
    """all_to_all_v groups on 4 trn2 chips: the topology rules of NkiAllToAllVSupportsGroup."""

    @property
    def world_size(self) -> int:
        return 16

    def test_full_group_on_four_chips(self):
        """A 16-rank group on 4 trn2 chips takes the padded fallback."""
        self.distributed_tester.run_test(a2av.run_uneven_split_test)

    def test_one_rank_per_chip_groups(self):
        """4-rank groups with one rank on each of 4 chips take the padded fallback."""
        self.distributed_tester.run_test(run_one_rank_per_chip_groups_test)

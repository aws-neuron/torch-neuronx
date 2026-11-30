"""Shared harness for the pipeline-parallelism / RDMA P2P hardware tests.

These tests exercise the NeuronBackend RDMA path through torch.distributed
P2P primitives: send/recv, isend/irecv and batch_isend_irecv.

Whole-schedule e2e correctness, schedule IR lowering, _batch_p2p dispatch policy
(mocked), microbatch split/merge, stage backward, tracer/unflatten are covered by
the PyTorch upstream tests under tests/pytorch_tests_native/test/distributed/pipelining/,
which do run on Neuron -- see README.md for why.
"""

import os

import pytest
import torch

from ..utils import DistributedTester

# Run with streams off (wait() blocks the CPU) and on (P2P stream, wait() enqueues an
# event_wait). The spawned ranks inherit the environment that the marker seeds.
both_stream_modes = pytest.mark.parametrize(
    "streams_enabled",
    [
        pytest.param(
            enabled,
            marks=pytest.mark.nrt_stream_config(host_cc_enabled=False, streams_enabled=enabled),
            id=f"streams{int(enabled)}",
        )
        for enabled in (False, True)
    ],
)


def neuron_device(rank: int) -> torch.device:
    return torch.device("neuron", rank)


def payload(src_rank: int, tag: int, numel: int, dtype: torch.dtype, salt: int = 0) -> torch.Tensor:
    """CPU bytes for a transfer identified by (src_rank, tag, salt)."""
    base = float((src_rank * 1000 + tag * 7 + salt * 131) % 251)
    return (torch.arange(numel, dtype=torch.float32) + base).to(dtype)


def assert_tensor_eq(received: torch.Tensor, expected_cpu: torch.Tensor, msg: str = "") -> None:
    """Compare a received tensor against its CPU reference, exactly.

    No tolerance (rtol=atol=0): payload() builds both
    sides from the same bytes and P2P only moves them, so any difference
    means transport corrupted or misrouted data.
    """
    torch.testing.assert_close(received.cpu(), expected_cpu, rtol=0, atol=0, msg=msg or None)


class BaseP2PTest:
    """Base P2P test class with fixed world size."""

    world_size = 2
    pg_timeout = None

    @pytest.fixture(autouse=True)
    def process_index(self, worker_id):
        return int(worker_id[2:]) if worker_id != "master" else 0

    @pytest.fixture(autouse=True)
    def distributed_tester(self, process_index):
        rt_port = int(os.environ.get("NEURON_RT_PORT", "2025"))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"localhost:{rt_port + process_index}"
        self.distributed_tester = DistributedTester(
            world_size=self.world_size, process_index=process_index, timeout=self.pg_timeout
        )
        return self.distributed_tester

"""A waited send must release the sent tensor.

Torch pipeline schedules wait on a forward send and then expect the sent
activation to be freed. The backend must not keep the sent tensor after
wait() and the transfer. Each test drops the sent tensor and its work right
after wait(), with no device synchronize, and checks that the tensor storage is
freed.
"""

import time
import weakref
from typing import Any

import torch
import torch.distributed as dist

from .base_collective_op import BaseCollectiveOpTest

_NUMEL = 1024
_RELEASE_TIMEOUT_S = 30.0


def _wait_released(storage: weakref.ref) -> bool:
    # The batch holds the sent tensor until the write lands. Then wait() or the watchdog
    # releases it. With streams, wait() returns before the write lands, so poll.
    deadline = time.monotonic() + _RELEASE_TIMEOUT_S
    while storage() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    return storage() is None


def _payload(rank: int) -> torch.Tensor:
    return torch.arange(_NUMEL, dtype=torch.float32) + 1000 * (rank + 1)


def run_isend_release_test(rank: int, world_size: int, kwargs: dict[str, Any]):
    if rank == 0:
        sent = _payload(rank).to("neuron")
        storage = weakref.ref(sent.untyped_storage())
        work = dist.isend(sent, dst=1)
        work.wait()
        # A send has no output tensor.
        assert work.result() == []
        del sent, work
        assert _wait_released(storage), "The sent tensor is alive after its send was waited."
    else:
        received = torch.zeros(_NUMEL, device="neuron")
        dist.irecv(received, src=0).wait()
        torch.testing.assert_close(received.cpu(), _payload(0), rtol=0, atol=0)


def run_batch_isend_irecv_release_test(rank: int, world_size: int, kwargs: dict[str, Any]):
    peer = 1 - rank
    sent = _payload(rank).to("neuron")
    received = torch.zeros(_NUMEL, device="neuron")
    storage = weakref.ref(sent.untyped_storage())
    ops = [dist.P2POp(dist.isend, sent, peer), dist.P2POp(dist.irecv, received, peer)]
    works = dist.batch_isend_irecv(ops)
    for work in works:
        work.wait()
    # Only the received tensor is an output of the batch.
    outputs = [tensor for work in works for tensor in work.result()]
    assert [tensor.data_ptr() for tensor in outputs] == [received.data_ptr()]
    del sent, ops, works, work, outputs
    assert _wait_released(storage), "The sent tensor is alive after its batch was waited."
    torch.testing.assert_close(received.cpu(), _payload(peer), rtol=0, atol=0)


class TestSendStorageRelease(BaseCollectiveOpTest):
    @property
    def world_size(self):
        return 2

    def test_isend_wait_releases_sent_tensor(self):
        self.distributed_tester.run_test(run_isend_release_test)

    def test_batch_isend_irecv_wait_releases_sent_tensor(self):
        self.distributed_tester.run_test(run_batch_isend_irecv_release_test)

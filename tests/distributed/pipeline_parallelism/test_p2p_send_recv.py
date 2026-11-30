"""Test dist.send/recv + isend/irecv over the Neuron RDMA backend."""

import time

import pytest
import torch
import torch.distributed as dist

from tests.utils.neuron_test_utils import assert_raises

from .base import (
    BaseP2PTest,
    assert_tensor_eq,
    both_stream_modes,
    neuron_device,
    payload,
)

DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int32, torch.int64, torch.int8]
DTYPE_IDS = ["fp32", "bf16", "fp16", "int32", "int64", "int8"]


def run_send_recv(rank, world_size, kwargs):
    """One transfer rank 0 -> 1. async_op picks isend/irecv (caller waits on the
    returned Work) over send/recv (torch waits internally)."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    async_op = kwargs.get("async_op", False)
    mode = "isend/irecv" if async_op else "send/recv"
    dev = neuron_device(rank)
    if rank == 0:
        t = payload(0, tag, numel, dtype).to(dev)
        if async_op:
            dist.isend(t, dst=1, tag=tag).wait()
        else:
            dist.send(t, dst=1, tag=tag)
    elif rank == 1:
        r = torch.empty(numel, dtype=dtype, device=dev)
        if async_op:
            dist.irecv(r, src=0, tag=tag).wait()
        else:
            dist.recv(r, src=0, tag=tag)
        assert_tensor_eq(r, payload(0, tag, numel, dtype), f"{mode} payload mismatch")


def run_synchronize_waits_for_unwaited_recv(rank, world_size, kwargs):
    """torch.neuron.synchronize() must wait for an irecv that no wait() covers. The sender
    starts late, so a sync that returns early reads the buffer before the data lands."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    dev = neuron_device(rank)
    if rank == 0:
        time.sleep(1)
        dist.send(payload(0, tag, numel, dtype).to(dev), dst=1, tag=tag)
    elif rank == 1:
        r = torch.zeros(numel, dtype=dtype, device=dev)
        work = dist.irecv(r, src=0, tag=tag)
        torch.neuron.synchronize()
        assert work.is_completed()
        assert_tensor_eq(r, payload(0, tag, numel, dtype), "synchronize returned before the recv")


def run_multiple_tags(rank, world_size, kwargs):
    """Validate channel keys don't alias and each channel's imm-token block
    is independent. K separate transfers on distinct tags, K distinct channels
    between the same pair."""
    dtype, numel, tags = kwargs["dtype"], kwargs["numel"], kwargs["tags"]
    dev = neuron_device(rank)
    if rank == 0:
        for tag in tags:
            dist.send(payload(0, tag, numel, dtype).to(dev), dst=1, tag=tag)
    elif rank == 1:
        for tag in tags:
            r = torch.empty(numel, dtype=dtype, device=dev)
            dist.recv(r, src=0, tag=tag)
            assert_tensor_eq(r, payload(0, tag, numel, dtype), f"tag {tag} mismatch")


def run_repeated(rank, world_size, kwargs):
    """Many transfers on one (peer,tag) channel. Iteration i uses ring slot
    (i % ring_depth); the receiver-stamped seq+1 generation guard must accept
    each and the seq counters on both ranks must stay locked. A single-slot
    aliasing or a seq desync corrupts some iteration's payload."""
    dtype, numel, tag, iters = kwargs["dtype"], kwargs["numel"], kwargs["tag"], kwargs["iters"]
    dev = neuron_device(rank)
    for i in range(iters):
        if rank == 0:
            dist.send(payload(0, tag, numel, dtype, salt=i).to(dev), dst=1, tag=tag)
        elif rank == 1:
            r = torch.empty(numel, dtype=dtype, device=dev)
            dist.recv(r, src=0, tag=tag)
            assert_tensor_eq(r, payload(0, tag, numel, dtype, salt=i), f"iter {i} mismatch")


def run_bidirectional(rank, world_size, kwargs):
    """Each rank both sends to and receives from its peer on the same tag in one
    non-blocking pair. Exercises the shared channel's inbox (peer writes our recv
    descriptors) vs outbox (we stage our recv descriptors) halves and the
    direction-separated (src,dst) seq streams. A shared/aliased seq stream would
    read the wrong descriptor."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    dev = neuron_device(rank)
    peer = 1 - rank
    send_t = payload(rank, tag, numel, dtype).to(dev)
    recv_t = torch.empty(numel, dtype=dtype, device=dev)
    reqs = [dist.isend(send_t, dst=peer, tag=tag), dist.irecv(recv_t, src=peer, tag=tag)]
    for req in reqs:
        req.wait()
    assert_tensor_eq(recv_t, payload(peer, tag, numel, dtype), "bidirectional mismatch")


def run_zero_then_real(rank, world_size, kwargs):
    """A zero-size transfer completes locally (no fabric/mailbox) but still bumps
    NextSeq. The following real transfer on the same (peer,tag) must
    line up on the incremented seq."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    dev = neuron_device(rank)
    if rank == 0:
        dist.send(torch.empty(0, dtype=dtype, device=dev), dst=1, tag=tag)
        dist.send(payload(0, tag, numel, dtype, salt=99).to(dev), dst=1, tag=tag)
    elif rank == 1:
        dist.recv(torch.empty(0, dtype=dtype, device=dev), src=0, tag=tag)
        r = torch.empty(numel, dtype=dtype, device=dev)
        dist.recv(r, src=0, tag=tag)
        assert_tensor_eq(r, payload(0, tag, numel, dtype, salt=99), "post-zero mismatch")


def run_chain(rank, world_size, kwargs):
    """Linear pipeline 0->1->2->...  Each edge is an independent (peer,tag)
    channel; recv-before-send keeps the chain deadlock-free. Verifies routing to
    the correct global peer on a >2-rank world."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    dev = neuron_device(rank)
    if rank > 0:
        r = torch.empty(numel, dtype=dtype, device=dev)
        dist.recv(r, src=rank - 1, tag=tag)
        assert_tensor_eq(r, payload(rank - 1, tag, numel, dtype), f"chain edge {rank - 1}->{rank}")
    if rank < world_size - 1:
        dist.send(payload(rank, tag, numel, dtype).to(dev), dst=rank + 1, tag=tag)


def run_noncontiguous(rank, world_size, kwargs):
    """Both ranks attempt a non-contiguous transfer; the backend rejects each
    synchronously (before any handshake), so neither hangs."""
    dev = neuron_device(rank)
    noncontig = torch.arange(16, dtype=torch.float32, device=dev).reshape(4, 4).t()
    assert not noncontig.is_contiguous()
    if rank == 0:
        dist.send(noncontig, dst=1, tag=0)
    elif rank == 1:
        dist.recv(noncontig, src=0, tag=0)


def run_bad_tag(rank, world_size, kwargs):
    """A tag of 2**20 or a negative tag does not fit in NextSeq's 20-bit field. send and
    recv reject it on the user thread on both ranks, before any Work exists, so no stream
    fails and no rank waits for its peer.
    """
    bad_tag = kwargs["tag"]
    numel = 8
    dtype = torch.float32
    dev = neuron_device(rank)
    if rank == 0:
        dist.send(payload(0, 0, numel, dtype).to(dev), dst=1, tag=bad_tag)
    elif rank == 1:
        dist.recv(torch.empty(numel, dtype=dtype, device=dev), src=0, tag=bad_tag)


class TestP2PSendRecv(BaseP2PTest):
    world_size = 2

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    def test_send_recv_dtypes(self, dtype):
        self.distributed_tester.run_test(run_send_recv, dtype=dtype, numel=64, tag=0)

    @pytest.mark.parametrize("numel", [1, 7, 1024, 4099], ids=["one", "seven", "1k", "4099"])
    def test_send_recv_sizes(self, numel):
        self.distributed_tester.run_test(run_send_recv, dtype=torch.float32, numel=numel, tag=3)

    @both_stream_modes
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_isend_irecv(self, dtype, streams_enabled):
        self.distributed_tester.run_test(
            run_send_recv, dtype=dtype, numel=128, tag=1, async_op=True
        )

    def test_multiple_tags(self):
        """Several concurrent channels between one pair -> several TagChannels."""
        self.distributed_tester.run_test(
            run_multiple_tags, dtype=torch.float32, numel=32, tags=[0, 1, 2, 5, 17]
        )

    @both_stream_modes
    @pytest.mark.parametrize("iters", [4, 16], ids=["4x", "16x"])
    def test_repeated_same_channel(self, iters, streams_enabled):
        """iters >> ring_depth (floor 2) forces ring-slot wraparound + reuse."""
        self.distributed_tester.run_test(
            run_repeated, dtype=torch.float32, numel=48, tag=7, iters=iters
        )

    @both_stream_modes
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_bidirectional_same_tag(self, dtype, streams_enabled):
        self.distributed_tester.run_test(run_bidirectional, dtype=dtype, numel=64, tag=0)

    @both_stream_modes
    def test_synchronize_waits_for_unwaited_recv(self, streams_enabled):
        self.distributed_tester.run_test(
            run_synchronize_waits_for_unwaited_recv, dtype=torch.float32, numel=64, tag=2
        )

    def test_zero_size_then_real(self):
        self.distributed_tester.run_test(run_zero_then_real, dtype=torch.float32, numel=32, tag=4)

    def test_large_tensor(self):
        """4M float32 (~16 MB): data path is separate from the mailbox descriptor."""
        self.distributed_tester.run_test(
            run_send_recv, dtype=torch.float32, numel=4 * 1024 * 1024, tag=9
        )

    @assert_raises(RuntimeError, match=r"requires a contiguous tensor")
    def test_noncontiguous_rejected(self):
        self.distributed_tester.run_test(run_noncontiguous)

    @pytest.mark.parametrize("tag", [1 << 20, -1], ids=["overflow", "negative"])
    @assert_raises(RuntimeError, match=r"does not fit in the 20-bit field")
    def test_tag_outside_rdma_field_rejected(self, tag):
        self.distributed_tester.run_test(run_bad_tag, tag=tag)


class TestP2PChain(BaseP2PTest):
    world_size = 4

    @both_stream_modes
    def test_forward_chain(self, streams_enabled):
        self.distributed_tester.run_test(run_chain, dtype=torch.float32, numel=64, tag=0)

"""Test dist.batch_isend_irecv over the Neuron RDMA backend."""

import os
import time
from datetime import timedelta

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


def _run_batch(ops):
    for work in dist.batch_isend_irecv(ops):
        work.wait()


def run_batch_bidirectional(rank, world_size, kwargs):
    """One mixed (send+recv) coalesced batch per rank; the peer issues the
    reciprocal ops. Exercises the coalesced kP2P op with both directions."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    dev = neuron_device(rank)
    peer = 1 - rank
    send_t = payload(rank, 0, numel, dtype).to(dev)
    recv_t = torch.empty(numel, dtype=dtype, device=dev)
    _run_batch(
        [
            dist.P2POp(dist.isend, send_t, peer, tag=0),
            dist.P2POp(dist.irecv, recv_t, peer, tag=0),
        ]
    )
    assert_tensor_eq(recv_t, payload(peer, 0, numel, dtype), "batch bidirectional")


def run_batch_homogeneous(rank, world_size, kwargs):
    """All-send batch on one rank, all-recv batch on the peer, several distinct
    tags. The coalesced group carries K entries in one kP2P op."""
    dtype, numel, tags = kwargs["dtype"], kwargs["numel"], kwargs["tags"]
    dev = neuron_device(rank)
    if rank == 0:
        _run_batch(
            [dist.P2POp(dist.isend, payload(0, t, numel, dtype).to(dev), 1, tag=t) for t in tags]
        )
    elif rank == 1:
        bufs = {t: torch.empty(numel, dtype=dtype, device=dev) for t in tags}
        _run_batch([dist.P2POp(dist.irecv, bufs[t], 0, tag=t) for t in tags])
        for t in tags:
            assert_tensor_eq(bufs[t], payload(0, t, numel, dtype), f"homogeneous tag {t}")


def run_batch_many_on_one_channel(rank, world_size, kwargs):
    """N transfers on one (peer,tag) in a single batch. Above the ring depth, they go
    through the ring in windows. Entry-order seq pairs send[i] with recv[i]. If two
    slots aliased, some buffer would get the wrong payload."""
    dtype, numel, tag, count = kwargs["dtype"], kwargs["numel"], kwargs["tag"], kwargs["count"]
    dev = neuron_device(rank)
    if rank == 0:
        ops = [
            dist.P2POp(dist.isend, payload(0, tag, numel, dtype, salt=i).to(dev), 1, tag=tag)
            for i in range(count)
        ]
        _run_batch(ops)
    elif rank == 1:
        bufs = [torch.empty(numel, dtype=dtype, device=dev) for _ in range(count)]
        _run_batch([dist.P2POp(dist.irecv, bufs[i], 0, tag=tag) for i in range(count)])
        for i in range(count):
            assert_tensor_eq(bufs[i], payload(0, tag, numel, dtype, salt=i), f"slot {i}")


def run_shallow_deep_shallow_recvs_posted_early(rank, world_size, kwargs):
    """Rank 1 posts a shallow, a deep, and a shallow recv batch on one (peer,tag) before
    rank 0 sends. The batches overlap on one ring, so a later batch must not take an
    earlier batch's slot. A deep batch above the ring depth also goes through it in
    windows."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    counts = [1, kwargs["deep"], 1]
    dev = neuron_device(rank)
    if rank == 0:
        # Give rank 1 time to post every recv first.
        time.sleep(1)
        salt = 0
        for count in counts:
            ops = []
            for _ in range(count):
                send_t = payload(0, tag, numel, dtype, salt=salt).to(dev)
                ops.append(dist.P2POp(dist.isend, send_t, 1, tag=tag))
                salt += 1
            _run_batch(ops)
    elif rank == 1:
        works, bufs = [], []
        for count in counts:
            batch = [torch.empty(numel, dtype=dtype, device=dev) for _ in range(count)]
            works += dist.batch_isend_irecv([dist.P2POp(dist.irecv, b, 0, tag=tag) for b in batch])
            bufs += batch
        for work in works:
            work.wait()
        for i, buf in enumerate(bufs):
            assert_tensor_eq(buf, payload(0, tag, numel, dtype, salt=i), f"recv {i}")


def run_batch_asymmetric(rank, world_size, kwargs):
    """Same (peer,tag), unequal send/recv counts (2 sends + 1 recv on rank 0,
    the mirror on rank 1), as in a ZBV batch. Each direction has its own seq
    stream on the shared ring."""
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs["tag"]
    dev = neuron_device(rank)
    if rank == 0:
        a0 = payload(0, tag, numel, dtype, salt=0).to(dev)
        a1 = payload(0, tag, numel, dtype, salt=1).to(dev)
        b = torch.empty(numel, dtype=dtype, device=dev)
        _run_batch(
            [
                dist.P2POp(dist.isend, a0, 1, tag=tag),
                dist.P2POp(dist.isend, a1, 1, tag=tag),
                dist.P2POp(dist.irecv, b, 1, tag=tag),
            ]
        )
        assert_tensor_eq(b, payload(1, tag, numel, dtype, salt=5), "asym recv on rank0")
    elif rank == 1:
        a0r = torch.empty(numel, dtype=dtype, device=dev)
        a1r = torch.empty(numel, dtype=dtype, device=dev)
        br = payload(1, tag, numel, dtype, salt=5).to(dev)
        _run_batch(
            [
                dist.P2POp(dist.irecv, a0r, 0, tag=tag),
                dist.P2POp(dist.irecv, a1r, 0, tag=tag),
                dist.P2POp(dist.isend, br, 0, tag=tag),
            ]
        )
        assert_tensor_eq(a0r, payload(0, tag, numel, dtype, salt=0), "asym recv0 on rank1")
        assert_tensor_eq(a1r, payload(0, tag, numel, dtype, salt=1), "asym recv1 on rank1")


def run_cross_batch_channel_dependency(rank, world_size, kwargs):
    """Any group in which a send must complete before a recv's channel can be resolved
    must not deadlock.

    two_batch_rank does recv(tag T), then send(tag U) in the next batch. The
    peer does one batch of [irecv(tag U), isend(tag T)]. Its tag-U recv is
    unresolvable until the two-batch rank's 2nd batch, which is gated on
    this batch's tag-T send."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    tag_t, tag_u = kwargs["tag_t"], kwargs["tag_u"]
    dev = neuron_device(rank)
    peer = 1 - rank

    if rank == kwargs["two_batch_rank"]:
        # Batch 1: resolvable immediately. The peer publishes the tag-T inbox from
        # the isend in its single batch.
        r = torch.empty(numel, dtype=dtype, device=dev)
        dist.recv(r, src=peer, tag=tag_t)
        assert_tensor_eq(r, payload(peer, tag_t, numel, dtype), f"tag-{tag_t} recv")
        # Batch 2: only now is the tag-U channel published, unblocking the
        # peer's deferred recv.
        dist.send(payload(rank, tag_u, numel, dtype).to(dev), dst=peer, tag=tag_u)
    else:
        # A batch is split by kind and progresses phase 1 (all recvs)
        # before phase 2 (all sends), so the unresolvable tag-U recv is always
        # reached before the tag-T send that breaks the cycle.
        ru = torch.empty(numel, dtype=dtype, device=dev)
        _run_batch(
            [
                dist.P2POp(dist.irecv, ru, peer, tag=tag_u),
                dist.P2POp(dist.isend, payload(rank, tag_t, numel, dtype).to(dev), peer, tag=tag_t),
            ]
        )
        assert_tensor_eq(ru, payload(peer, tag_u, numel, dtype), f"tag-{tag_u} recv")


def run_deferred_recv_with_many_sends(rank, world_size, kwargs):
    """Same cycle, but the batch holding the unresolvable recv also holds several
    sends on distinct tags - all of which must still publish while the one recv
    defers, so one stalled entry cannot stall the batch's other channels."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    send_tags, tag_u = kwargs["send_tags"], kwargs["tag_u"]
    dev = neuron_device(rank)
    peer = 1 - rank

    if rank == 0:
        bufs = {t: torch.empty(numel, dtype=dtype, device=dev) for t in send_tags}
        _run_batch([dist.P2POp(dist.irecv, bufs[t], peer, tag=t) for t in send_tags])
        for t in send_tags:
            assert_tensor_eq(bufs[t], payload(peer, t, numel, dtype), f"recv tag {t}")
        # Published only after every tag in send_tags has drained.
        dist.send(payload(rank, tag_u, numel, dtype).to(dev), dst=peer, tag=tag_u)
    else:
        ru = torch.empty(numel, dtype=dtype, device=dev)
        ops = [dist.P2POp(dist.irecv, ru, peer, tag=tag_u)]
        ops += [
            dist.P2POp(dist.isend, payload(rank, t, numel, dtype).to(dev), peer, tag=t)
            for t in send_tags
        ]
        _run_batch(ops)
        assert_tensor_eq(ru, payload(peer, tag_u, numel, dtype), f"tag-{tag_u} recv")


def run_interleaved_cross_batch(rank, world_size, kwargs):
    """The cycle repeated over rounds on the same (peer,tag) channels. Round k's
    deferred recv resolves against a channel created in round k-1, so this also
    pins that a channel which went through defer/resolve stays usable - seq
    keeps advancing in lockstep and the generation guard holds every round."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    tag_t, tag_u, rounds = kwargs["tag_t"], kwargs["tag_u"], kwargs["rounds"]
    dev = neuron_device(rank)
    peer = 1 - rank

    for k in range(rounds):
        if rank == 0:
            r = torch.empty(numel, dtype=dtype, device=dev)
            dist.recv(r, src=peer, tag=tag_t)
            assert_tensor_eq(r, payload(peer, tag_t, numel, dtype, salt=k), f"round {k} tag-T")
            dist.send(payload(rank, tag_u, numel, dtype, salt=k).to(dev), dst=peer, tag=tag_u)
        else:
            ru = torch.empty(numel, dtype=dtype, device=dev)
            _run_batch(
                [
                    dist.P2POp(dist.irecv, ru, peer, tag=tag_u),
                    dist.P2POp(
                        dist.isend,
                        payload(rank, tag_t, numel, dtype, salt=k).to(dev),
                        peer,
                        tag=tag_t,
                    ),
                ]
            )
            assert_tensor_eq(ru, payload(peer, tag_u, numel, dtype, salt=k), f"round {k} tag-U")


def run_batch_ring_multipeer(rank, world_size, kwargs):
    """Each rank sends to the next and receives from the previous in one mixed
    batch -> a coalesced op spanning two peers / two channels per rank."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    dev = neuron_device(rank)
    nxt = (rank + 1) % world_size
    prv = (rank - 1) % world_size
    send_t = payload(rank, 0, numel, dtype).to(dev)
    recv_t = torch.empty(numel, dtype=dtype, device=dev)
    _run_batch(
        [
            dist.P2POp(dist.isend, send_t, nxt, tag=0),
            dist.P2POp(dist.irecv, recv_t, prv, tag=0),
        ]
    )
    assert_tensor_eq(recv_t, payload(prv, 0, numel, dtype), f"ring recv from {prv}")


def run_batch_selfpair(rank, world_size, kwargs):
    """A same-rank send/recv pair (peer == self) in one batch. The pair is a local copy, so
    any tag is valid, also one that does not fit in the 20-bit RDMA field.
    """
    dtype, numel, tag = kwargs["dtype"], kwargs["numel"], kwargs.get("tag", 0)
    dev = neuron_device(rank)
    src = payload(rank, 0, numel, dtype).to(dev)
    dst = torch.empty(numel, dtype=dtype, device=dev)
    _run_batch(
        [
            dist.P2POp(dist.isend, src, rank, tag=tag),
            dist.P2POp(dist.irecv, dst, rank, tag=tag),
        ]
    )
    assert_tensor_eq(dst, payload(rank, 0, numel, dtype), "self-pair copy")


def run_batch_selfpair_multitag(rank, world_size, kwargs):
    """Two same-rank pairs on distinct tags in one batch. This is the correct
    way to have multiple same-rank handoffs - distinct tags pair cleanly where
    two tag-0 sends would collide."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    dev = neuron_device(rank)
    s0 = payload(rank, 0, numel, dtype, salt=0).to(dev)
    s1 = payload(rank, 1, numel, dtype, salt=1).to(dev)
    d0 = torch.empty(numel, dtype=dtype, device=dev)
    d1 = torch.empty(numel, dtype=dtype, device=dev)
    _run_batch(
        [
            dist.P2POp(dist.isend, s0, rank, tag=0),
            dist.P2POp(dist.irecv, d0, rank, tag=0),
            dist.P2POp(dist.isend, s1, rank, tag=1),
            dist.P2POp(dist.irecv, d1, rank, tag=1),
        ]
    )
    assert_tensor_eq(d0, payload(rank, 0, numel, dtype, salt=0), "self-pair tag0")
    assert_tensor_eq(d1, payload(rank, 1, numel, dtype, salt=1), "self-pair tag1")


def run_batch_mixed_self_remote(rank, world_size, kwargs):
    """One batch containing both a local same-rank pair and a remote transfer.
    endCoalescing partitions local pairs (copy_) from remote entries (kP2P)."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    dev = neuron_device(rank)
    peer = 1 - rank
    self_src = payload(rank, 0, numel, dtype, salt=7).to(dev)
    self_dst = torch.empty(numel, dtype=dtype, device=dev)
    ops = [
        dist.P2POp(dist.isend, self_src, rank, tag=0),
        dist.P2POp(dist.irecv, self_dst, rank, tag=0),
    ]
    if rank == 0:
        ops.append(dist.P2POp(dist.isend, payload(0, 1, numel, dtype).to(dev), peer, tag=1))
    else:
        remote_dst = torch.empty(numel, dtype=dtype, device=dev)
        ops.append(dist.P2POp(dist.irecv, remote_dst, peer, tag=1))
    _run_batch(ops)
    assert_tensor_eq(self_dst, payload(rank, 0, numel, dtype, salt=7), "mixed self-pair")
    if rank == 1:
        assert_tensor_eq(remote_dst, payload(0, 1, numel, dtype), "mixed remote recv")


def run_batch_zero_mixed(rank, world_size, kwargs):
    """A zero-size entry coalesced with a real one. The zero-size entry
    completes locally (no mailbox slot); the real one goes over the fabric."""
    dtype, numel = kwargs["dtype"], kwargs["numel"]
    dev = neuron_device(rank)
    if rank == 0:
        _run_batch(
            [
                dist.P2POp(dist.isend, torch.empty(0, dtype=dtype, device=dev), 1, tag=0),
                dist.P2POp(dist.isend, payload(0, 1, numel, dtype).to(dev), 1, tag=1),
            ]
        )
    elif rank == 1:
        real = torch.empty(numel, dtype=dtype, device=dev)
        _run_batch(
            [
                dist.P2POp(dist.irecv, torch.empty(0, dtype=dtype, device=dev), 0, tag=0),
                dist.P2POp(dist.irecv, real, 0, tag=1),
            ]
        )
        assert_tensor_eq(real, payload(0, 1, numel, dtype), "zero-mixed real recv")


def run_batch_dup_self_send(rank, world_size, kwargs):
    """Two same-rank sends sharing tag 0 -> endCoalescing duplicate-tag guard."""
    dev = neuron_device(rank)
    a = payload(rank, 0, 8, torch.float32, salt=0).to(dev)
    b = payload(rank, 0, 8, torch.float32, salt=1).to(dev)
    _run_batch([dist.P2POp(dist.isend, a, rank, tag=0), dist.P2POp(dist.isend, b, rank, tag=0)])


def run_batch_unmatched_self_recv(rank, world_size, kwargs):
    """A same-rank recv with no matching same-rank send -> endCoalescing guard."""
    dev = neuron_device(rank)
    r = torch.empty(8, dtype=torch.float32, device=dev)
    _run_batch([dist.P2POp(dist.irecv, r, rank, tag=0)])


def run_isend_to_self_direct(rank, world_size, kwargs):
    """isend to self outside a batch bypasses torch's self-rank guard (only
    send/recv have it) and reaches the backend's direct-path rejection."""
    dev = neuron_device(rank)
    t = payload(rank, 0, 8, torch.float32).to(dev)
    dist.isend(t, dst=rank, tag=0).wait()


def run_irecv_from_self_direct(rank, world_size, kwargs):
    dev = neuron_device(rank)
    t = torch.empty(8, dtype=torch.float32, device=dev)
    dist.irecv(t, src=rank, tag=0).wait()


# Each rank posts a recv that its peer never matches. The stall timeout limits the batch
# deadline, so the batch fails after this many seconds. The stall timeout applies to the
# whole rank process, including PG init, so keep it above the skew between rank starts.
_FAILED_BATCH_STALL_TIMEOUT = "30"
_P2P_TIMEOUT = r"RDMA P2P timeout"


def run_failed_batch_reports(rank, world_size, kwargs):
    """A waited failed batch raises at wait() or at the next sync.

    With streams, the failed end event fails the stream that waits on it, and the failure
    stays. Without streams, wait() raises and the stream stays usable.
    """
    dev = neuron_device(rank)
    buf = torch.empty(8, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match=_P2P_TIMEOUT):
        dist.irecv(buf, src=1 - rank, tag=0).wait()
        torch.neuron.synchronize()

    if not kwargs["streams_enabled"]:
        torch.neuron.synchronize()
        return
    with pytest.raises(RuntimeError, match=_P2P_TIMEOUT):
        torch.neuron.synchronize()
    # The harness syncs after the test function, and the failed stream raises there too.
    os._exit(0)


def run_unwaited_failed_batch_reports_on_synchronize(rank, world_size, kwargs):
    """A failed batch that no wait() covers must fail torch.neuron.synchronize() once."""
    dev = neuron_device(rank)
    buf = torch.empty(8, dtype=torch.float32, device=dev)
    work = dist.irecv(buf, src=1 - rank, tag=0)
    with pytest.raises(RuntimeError, match=_P2P_TIMEOUT):
        torch.neuron.synchronize()

    # synchronize() reported the failure, so the next sync returns.
    torch.neuron.synchronize()
    assert work.is_completed()


class TestBatchP2P(BaseP2PTest):
    world_size = 2
    pg_timeout = timedelta(seconds=120)

    @both_stream_modes
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_batch_bidirectional(self, dtype, streams_enabled):
        self.distributed_tester.run_test(run_batch_bidirectional, dtype=dtype, numel=64)

    def test_batch_homogeneous(self):
        self.distributed_tester.run_test(
            run_batch_homogeneous, dtype=torch.float32, numel=32, tags=[0, 1, 4, 9]
        )

    @both_stream_modes
    @pytest.mark.parametrize("count", [2, 3, 8, 70], ids=["2", "3", "8", "70"])
    def test_many_transfers_on_one_channel(self, count, streams_enabled):
        self.distributed_tester.run_test(
            run_batch_many_on_one_channel, dtype=torch.float32, numel=48, tag=0, count=count
        )

    # deep=70 is above the ring depth, so that batch also goes through the ring in windows.
    @both_stream_modes
    @pytest.mark.parametrize("deep", [3, 70], ids=["deep3", "deep70"])
    def test_shallow_deep_shallow_recvs_posted_early(self, deep, streams_enabled):
        self.distributed_tester.run_test(
            run_shallow_deep_shallow_recvs_posted_early,
            dtype=torch.float32,
            numel=48,
            tag=6,
            deep=deep,
        )

    def test_asymmetric_channel_counts(self):
        self.distributed_tester.run_test(run_batch_asymmetric, dtype=torch.float32, numel=40, tag=0)

    @both_stream_modes
    @pytest.mark.parametrize("two_batch_rank", [0, 1], ids=["two_batch_rank0", "two_batch_rank1"])
    def test_cross_batch_channel_dependency(self, two_batch_rank, streams_enabled):
        self.distributed_tester.run_test(
            run_cross_batch_channel_dependency,
            dtype=torch.float32,
            numel=64,
            tag_t=3,
            tag_u=7,
            two_batch_rank=two_batch_rank,
        )

    @both_stream_modes
    def test_deferred_recv_does_not_stall_sibling_sends(self, streams_enabled):
        self.distributed_tester.run_test(
            run_deferred_recv_with_many_sends,
            dtype=torch.float32,
            numel=48,
            send_tags=[1, 2, 5],
            tag_u=11,
        )

    @both_stream_modes
    def test_interleaved_cross_batch_rounds(self, streams_enabled):
        self.distributed_tester.run_test(
            run_interleaved_cross_batch, dtype=torch.float32, numel=32, tag_t=3, tag_u=7, rounds=4
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.int32], ids=["fp32", "int32"])
    def test_selfpair(self, dtype):
        self.distributed_tester.run_test(run_batch_selfpair, dtype=dtype, numel=64)

    @pytest.mark.parametrize("tag", [1 << 20, -1], ids=["overflow", "negative"])
    def test_selfpair_tag_outside_rdma_field(self, tag):
        self.distributed_tester.run_test(run_batch_selfpair, dtype=torch.float32, numel=64, tag=tag)

    def test_selfpair_multitag(self):
        self.distributed_tester.run_test(run_batch_selfpair_multitag, dtype=torch.float32, numel=32)

    def test_mixed_self_and_remote(self):
        self.distributed_tester.run_test(run_batch_mixed_self_remote, dtype=torch.float32, numel=48)

    def test_zero_size_mixed_with_real(self):
        self.distributed_tester.run_test(run_batch_zero_mixed, dtype=torch.float32, numel=32)

    @assert_raises(RuntimeError, match=r"duplicate same-rank send tag")
    def test_duplicate_selfsend_tag_rejected(self):
        self.distributed_tester.run_test(run_batch_dup_self_send)

    @assert_raises(RuntimeError, match=r"no matching same-rank send")
    def test_unmatched_selfrecv_rejected(self):
        self.distributed_tester.run_test(run_batch_unmatched_self_recv)

    @assert_raises(RuntimeError, match=r"send to self is not supported outside batch_isend_irecv")
    def test_isend_to_self_direct_rejected(self):
        self.distributed_tester.run_test(run_isend_to_self_direct)

    @assert_raises(RuntimeError, match=r"recv from self is not supported outside batch_isend_irecv")
    def test_irecv_from_self_direct_rejected(self):
        self.distributed_tester.run_test(run_irecv_from_self_direct)

    @both_stream_modes
    def test_failed_batch_reports(self, streams_enabled, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_STALL_TIMEOUT", _FAILED_BATCH_STALL_TIMEOUT)
        self.distributed_tester.run_test(run_failed_batch_reports, streams_enabled=streams_enabled)

    @both_stream_modes
    def test_unwaited_failed_batch_reports_on_synchronize(self, streams_enabled, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_STALL_TIMEOUT", _FAILED_BATCH_STALL_TIMEOUT)
        self.distributed_tester.run_test(run_unwaited_failed_batch_reports_on_synchronize)


class TestBatchP2PRing(BaseP2PTest):
    world_size = 4

    @both_stream_modes
    def test_ring_multipeer(self, streams_enabled):
        self.distributed_tester.run_test(run_batch_ring_multipeer, dtype=torch.float32, numel=64)

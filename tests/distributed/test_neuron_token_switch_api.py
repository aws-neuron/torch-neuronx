"""Run the complete Neuron TokenSwitch API and compilation test suite.

Run on Neuron hardware with LNC2. The distributed harness starts eight workers by default.
TOKEN_SWITCH_NEURON_WORLD_SIZE overrides the EP size.
"""

import os
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from torch_neuronx.utils import get_platform_target  # isort: skip
from torch.testing._internal.common_utils import TestCase

from .collective_ops.base_collective_op import BaseCollectiveOpTest

# The trn2 PR job also collects tests/distributed; packed A2AV kernels need Trn3.
requires_trn3 = pytest.mark.skipif(
    get_platform_target() != "trn3", reason="Packed TokenSwitch kernels require Trn3."
)
pytestmark = [
    requires_trn3,
    pytest.mark.neuron_cores(int(os.environ.get("TOKEN_SWITCH_NEURON_WORLD_SIZE", "8"))),
]

NUM_TOKENS = 16
TOP_K = 1
NUM_MULTI_ROUND_DISPATCH_COMBINE = 3


def _generate_topk(rank, world_size, num_tokens, top_k, device):
    remote_expert = (rank + 1) % world_size
    topk_idx = torch.full((num_tokens, top_k), remote_expert, dtype=torch.int64, device=device)
    topk_weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    return topk_idx, topk_weights


class TokenSwitchNeuronTest(TestCase):
    """Keep the API assertions for execution inside distributed workers."""

    __test__ = False
    hidden = 128
    timeout = timedelta(minutes=30)
    _cached_token_switch = None

    @classmethod
    def backend_str(cls):
        return "neuron"

    @classmethod
    def device_type(cls):
        return "neuron"

    @classmethod
    def _get_world_size(cls, device_type):
        world_size = int(os.environ.get("TOKEN_SWITCH_NEURON_WORLD_SIZE", "8"))
        if world_size not in (8, 16, 32, 64, 96, 128):
            raise ValueError("Packed Neuron EP requires 8, 16, 32, 64, 96, or 128 workers.")
        return world_size

    @property
    def device(self):
        return torch.device("neuron")

    @property
    def recv_capacity(self):
        return self.world_size * NUM_TOKENS

    @classmethod
    def get_token_switch(cls):
        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        if cls._cached_token_switch is None:
            pg = dist.distributed_c10d._get_default_group()
            world_size = dist.get_world_size(pg)
            dist.barrier(pg)
            cls._cached_token_switch = TokenSwitchNeuron(
                pg, world_size, NUM_TOKENS, world_size * NUM_TOKENS, 128 * 2
            )
        return cls._cached_token_switch

    def _init(self):
        self.token_switch = self.get_token_switch()
        dist.barrier()

    def _routing(self, device, counts=None):
        ids, weights = _generate_topk(self.rank, self.world_size, NUM_TOKENS, TOP_K, device)
        return self.token_switch.create_routing(ids, counts), weights

    def _tokens(self, device, *, value=None, num_tokens=NUM_TOKENS, requires_grad=False):
        return torch.full(
            (num_tokens, self.hidden),
            float(self.rank + 1) if value is None else value,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=requires_grad,
        )

    def _receive_buffers(self, device, top_k=TOP_K):
        return (
            torch.zeros(self.recv_capacity, self.hidden, dtype=torch.bfloat16, device=device),
            torch.zeros(self.recv_capacity, top_k, dtype=torch.float32, device=device),
            torch.zeros(self.recv_capacity, top_k, dtype=torch.int64, device=device),
        )

    def _gradient(self, rank, num_tokens=NUM_TOKENS):
        rows = torch.arange(num_tokens).unsqueeze(1)
        columns = torch.arange(self.hidden).unsqueeze(0)
        return ((rank + 3 * rows + columns) % 13 + 1).to(torch.bfloat16)

    def test_create_routing(self):
        self._init()
        device = self.device
        counts = torch.full((1,), -7, dtype=torch.int32, device=device)
        with self.assertRaisesRegex(ValueError, "T >= 1 and K >= 1"):
            self.token_switch.create_routing(
                torch.empty((0, TOP_K), dtype=torch.int64, device=device), counts
            )
        self.assertEqual(counts.cpu(), torch.tensor([-7], dtype=torch.int32))
        routing, topk_weights = self._routing(device, counts)
        self.assertEqual(routing.topk_idx.shape, (NUM_TOKENS, TOP_K))
        self.assertEqual(routing.topk_idx.dtype, torch.int64)
        self.assertEqual(counts.dtype, torch.int32)
        self.assertEqual(counts.numel(), 1)
        self.assertEqual(counts.cpu(), torch.tensor([-7], dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "before dispatch"):
            routing.handle.get_num_recv_tokens()
        self.token_switch.dispatch(
            routing,
            self._tokens(device),
            topk_weights,
            out=self._receive_buffers(device),
        )
        self.assertEqual(counts.cpu(), torch.tensor([NUM_TOKENS], dtype=torch.int32))
        self.assertEqual(routing.handle.get_num_recv_tokens(), NUM_TOKENS)

    def test_dispatch(self):
        self._init()
        device = self.device
        routing, topk_weights = self._routing(device)
        out = self._receive_buffers(device)
        received, weights, ids = self.token_switch.dispatch(
            routing, self._tokens(device), topk_weights, out=out
        )
        self.assertIs(received, out[0])
        self.assertIs(weights, out[1])
        self.assertIs(ids, out[2])
        self.assertEqual(routing.handle.get_num_recv_tokens(), NUM_TOKENS)
        source_rank = (self.rank - 1) % self.world_size
        self.assertEqual(
            received[:NUM_TOKENS].cpu(),
            self._tokens("cpu", value=float(source_rank + 1)),
        )
        self.assertEqual(weights[:NUM_TOKENS].cpu(), torch.ones(NUM_TOKENS, TOP_K))
        self.assertEqual(
            ids[:NUM_TOKENS].cpu(),
            torch.zeros(NUM_TOKENS, TOP_K, dtype=torch.int64),
        )
        self.assertEqual(received[NUM_TOKENS:].cpu(), torch.zeros_like(received[NUM_TOKENS:]).cpu())
        self.assertEqual(ids[NUM_TOKENS:].cpu(), torch.full_like(ids[NUM_TOKENS:], -1).cpu())
        self.assertEqual(weights[NUM_TOKENS:].cpu(), torch.zeros_like(weights[NUM_TOKENS:]).cpu())

    def test_dispatch_combine_roundtrip(self):
        self._init()
        device = self.device
        routing, topk_weights = self._routing(device)
        tokens = self._tokens(device)
        received, _, _ = self.token_switch.dispatch(
            routing, tokens, topk_weights, out=self._receive_buffers(device)
        )
        num_recv = routing.handle.get_num_recv_tokens()
        self.assertEqual(num_recv, NUM_TOKENS)
        out = torch.zeros_like(tokens)
        combined = self.token_switch.combine(routing, received[:num_recv].contiguous(), out=out)
        self.assertIs(combined, out)
        self.assertEqual(combined.cpu(), tokens.cpu())

    def test_dispatch_autograd_backward(self):
        self._init()
        device = self.device
        routing, topk_weights = self._routing(device)
        tokens = self._tokens(device, requires_grad=True)
        received, _, _ = self.token_switch.dispatch(
            routing, tokens, topk_weights, self.recv_capacity
        )
        received.sum().backward()
        self.assertIsNotNone(tokens.grad)
        self.assertEqual(tokens.grad.cpu(), torch.ones_like(tokens).cpu())

    def test_combine_autograd_backward(self):
        self._init()
        device = self.device
        routing, topk_weights = self._routing(device)
        received, _, _ = self.token_switch.dispatch(
            routing,
            self._tokens(device),
            topk_weights,
            out=self._receive_buffers(device),
        )
        num_recv = routing.handle.get_num_recv_tokens()
        self.assertEqual(num_recv, NUM_TOKENS)
        expert_tokens = received[:num_recv].contiguous().detach().requires_grad_(True)
        combined = self.token_switch.combine(routing, expert_tokens)
        combined.sum().backward()
        self.assertIsNotNone(expert_tokens.grad)
        self.assertEqual(expert_tokens.grad.cpu(), torch.ones_like(expert_tokens).cpu())

    def test_dispatch_combine_autograd_roundtrip(self):
        self._init()
        device = self.device
        routing, topk_weights = self._routing(device)
        tokens = self._tokens(device, requires_grad=True)
        received, _, _ = self.token_switch.dispatch(
            routing, tokens, topk_weights, self.recv_capacity
        )
        num_recv = routing.handle.get_num_recv_tokens()
        self.assertEqual(num_recv, NUM_TOKENS)
        combined = self.token_switch.combine(routing, received[:num_recv].contiguous())
        self.assertEqual(combined.cpu(), tokens.detach().cpu())
        combined.sum().backward()
        self.assertIsNotNone(tokens.grad)
        self.assertEqual(tokens.grad.cpu(), torch.ones_like(tokens).cpu())

    def test_dispatch_combine_multiple_rounds(self):
        self._init()
        device = self.device
        counts = torch.zeros(1, dtype=torch.int32, device=device)
        routing, topk_weights = self._routing(device, counts)
        handle = routing.handle
        received, weights, ids = self._receive_buffers(device)
        combined = torch.zeros_like(self._tokens(device))
        for round_index in range(NUM_MULTI_ROUND_DISPATCH_COMBINE):
            tokens = self._tokens(device, value=float(self.rank + 1 + round_index))
            topk_weights.fill_(float(round_index + 1))
            self.token_switch.dispatch(routing, tokens, topk_weights, out=(received, weights, ids))
            num_recv = handle.get_num_recv_tokens()
            self.assertEqual(num_recv, NUM_TOKENS)
            source_rank = (self.rank - 1) % self.world_size
            self.assertEqual(
                received[:num_recv].cpu(),
                self._tokens("cpu", value=float(source_rank + 1 + round_index)),
            )
            self.assertEqual(
                weights[:num_recv].cpu(),
                torch.full((num_recv, TOP_K), float(round_index + 1)),
            )
            self.assertEqual(ids[:num_recv].cpu(), torch.zeros(num_recv, TOP_K, dtype=torch.int64))
            self.token_switch.combine(routing, received[:num_recv].contiguous(), out=combined)
            self.assertEqual(combined.cpu(), tokens.cpu())
            self.assertIs(routing.handle, handle)
            self.assertEqual(counts.cpu(), torch.tensor([NUM_TOKENS], dtype=torch.int32))

    def test_multiple_local_experts_roundtrip(self):
        self._init()
        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        pg = dist.distributed_c10d._get_default_group()
        with self.assertRaisesRegex(ValueError, "1 to 128 local experts per rank"):
            TokenSwitchNeuron(pg, 2 * self.world_size + 1, NUM_TOKENS, self.recv_capacity, 256)
        switch = TokenSwitchNeuron(pg, 2 * self.world_size, NUM_TOKENS, self.recv_capacity, 256)
        device = self.device
        rows = torch.arange(NUM_TOKENS)

        def destination(source, row):
            return (source + 1 + row // (NUM_TOKENS // 2)) % self.world_size

        # Send the first half to the next rank and the second half to the rank after it.
        # Two sources per receiver make the regroup a real reorder. Even rows go to
        # local expert 0 and odd rows to local expert 1.
        topk_idx = (2 * destination(self.rank, rows) + rows % 2).view(-1, 1).to(device)
        counts = torch.zeros(2, dtype=torch.int32, device=device)
        routing = switch.create_routing(topk_idx, counts)
        tokens = torch.cat(
            (
                torch.full((NUM_TOKENS, 1), float(self.rank + 1)),
                (rows + 1).view(-1, 1).expand(-1, self.hidden - 1).float(),
            ),
            dim=1,
        )
        tokens = tokens.to(device, torch.bfloat16).requires_grad_()
        received, _, ids = switch.dispatch(
            routing, tokens, torch.ones(NUM_TOKENS, 1, device=device), self.recv_capacity
        )
        self.assertEqual(routing.handle.get_num_recv_tokens(), NUM_TOKENS)
        self.assertEqual(counts.cpu(), torch.tensor([NUM_TOKENS // 2] * 2, dtype=torch.int32))
        # Received rows are local-expert-major, with sources in rank order inside each expert.
        expected = [
            (source, row)
            for local in range(2)
            for source in range(self.world_size)
            for row in range(NUM_TOKENS)
            if row % 2 == local and destination(source, row) == self.rank
        ]
        self.assertEqual(
            received[:NUM_TOKENS, :2].cpu(),
            torch.tensor([[source + 1, row + 1] for source, row in expected], dtype=torch.bfloat16),
        )
        self.assertEqual(ids[:NUM_TOKENS, 0].cpu(), torch.tensor([row % 2 for _, row in expected]))
        # Scale each row by its local expert + 1 so that combine must restore the row order.
        scale = ids[:NUM_TOKENS, :1].to(torch.bfloat16) + 1
        combined = switch.combine(routing, (received[:NUM_TOKENS] * scale).contiguous())
        expected_scale = (rows % 2 + 1).view(-1, 1).to(torch.bfloat16)
        self.assertEqual(combined.cpu(), tokens.detach().cpu() * expected_scale)
        combined.sum().backward()
        self.assertEqual(tokens.grad.cpu(), expected_scale.expand(-1, self.hidden))

    def test_fullgraph_multiple_local_experts(self):
        self._init()
        from torch._dynamo.testing import CompileCounterWithBackend

        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        pg = dist.distributed_c10d._get_default_group()
        capacity = self.recv_capacity
        switch = TokenSwitchNeuron(pg, 2 * self.world_size, NUM_TOKENS, capacity, 256)

        def forward(tokens, topk_idx, topk_weights):
            routing = switch.create_routing(topk_idx)
            received, weights, ids = switch.dispatch(
                routing,
                tokens,
                topk_weights,
                out=(
                    tokens.new_zeros((capacity, tokens.shape[1])),
                    topk_weights.new_zeros((capacity, topk_idx.shape[1])),
                    topk_idx.new_zeros((capacity, topk_idx.shape[1])),
                ),
            )
            combined = torch.zeros_like(tokens)
            switch.combine(
                routing,
                (received * weights[:, :1].to(tokens.dtype)).contiguous(),
                out=combined,
            )
            return combined, ids

        counter = CompileCounterWithBackend("neuron")
        compiled = torch.compile(forward, backend=counter, fullgraph=True, dynamic=False)
        device = self.device
        rows = torch.arange(NUM_TOKENS)
        ranks = torch.tensor([(self.rank + 1) % self.world_size, (self.rank + 2) % self.world_size])
        tokens = self._tokens(device)
        weights = torch.full((NUM_TOKENS, 2), 0.5, device=device)
        for step in range(2):
            # Column k goes to rank + k + 1. Rows alternate local experts, and step 1 swaps them.
            local = (rows[:, None] + torch.arange(2) + step) % 2
            combined, ids = compiled(tokens, (2 * ranks + local).to(device), weights)
            self.assertEqual(counter.frame_count, 1)
            self.assertEqual(combined.cpu(), tokens.cpu())
            self.assertEqual(
                ids[: 2 * NUM_TOKENS, 0].cpu(), torch.tensor([0, 1]).repeat_interleave(NUM_TOKENS)
            )
            self.assertEqual(
                ids[2 * NUM_TOKENS :].cpu(), torch.full_like(ids[2 * NUM_TOKENS :], -1).cpu()
            )

    def test_dense_topk_weighted_roundtrip(self):
        self._init()
        device = self.device
        topk_idx = (
            torch.tensor(
                [(self.rank + 1) % self.world_size, (self.rank + 2) % self.world_size],
                dtype=torch.int64,
            )
            .repeat(NUM_TOKENS, 1)
            .to(device)
        )
        row_gate = torch.arange(1, NUM_TOKENS + 1, dtype=torch.float32) / 64
        topk_weights = torch.stack((row_gate, 1 - row_gate), dim=1).to(device)
        counts = torch.zeros(1, dtype=torch.int32, device=device)
        routing = self.token_switch.create_routing(topk_idx, counts)
        num_recv = 2 * NUM_TOKENS
        token_value = float(self.rank + 1)
        tokens = torch.cat(
            (
                torch.full((NUM_TOKENS, 1), token_value, dtype=torch.bfloat16, device=device),
                torch.arange(1, NUM_TOKENS + 1, dtype=torch.bfloat16, device=device)[:, None],
                torch.full(
                    (NUM_TOKENS, self.hidden - 2),
                    token_value,
                    dtype=torch.bfloat16,
                    device=device,
                ),
            ),
            dim=1,
        ).requires_grad_()
        received, weights, ids = self.token_switch.dispatch(
            routing, tokens, topk_weights, self.recv_capacity
        )
        self.assertEqual(counts.cpu(), torch.tensor([num_recv], dtype=torch.int32))
        self.assertEqual(routing.handle.get_num_recv_tokens(), num_recv)
        self.assertEqual(
            ids[:num_recv].cpu(),
            torch.tensor([0, -1], dtype=torch.int64).repeat(num_recv, 1),
        )
        self.assertEqual(weights[:num_recv, 1].cpu(), torch.zeros(num_recv))
        source_first = (self.rank - 1) % self.world_size
        source_second = (self.rank - 2) % self.world_size
        expected_rows = sorted(
            (source_rank + 1, row + 1, float(gate))
            for source_rank, column in ((source_first, 0), (source_second, 1))
            for row, gate in enumerate(topk_weights.cpu()[:, column])
        )
        actual_rows = sorted(
            (int(token[0]), int(token[1]), float(weight))
            for token, weight in zip(
                received[:num_recv, :2].detach().cpu(),
                weights[:num_recv, 0].detach().cpu(),
                strict=False,
            )
        )
        self.assertEqual(actual_rows, expected_rows)
        weighted = received[:num_recv] * weights[:num_recv, :1].to(received.dtype)
        combined = self.token_switch.combine(routing, weighted.contiguous())
        torch.testing.assert_close(combined.cpu(), tokens.detach().cpu(), rtol=0.02, atol=0.5)
        gradient = self._gradient(self.rank)
        combined.backward(gradient.to(device))
        self.assertIsNotNone(tokens.grad)
        torch.testing.assert_close(tokens.grad.cpu(), gradient, rtol=0.02, atol=0.5)

    def test_skewed_topk_weighted_roundtrip(self):
        self._init()
        device = self.device
        first_destination = (self.rank + 1) % self.world_size
        hot_destination = 0 if first_destination != 0 else 1
        topk_idx = (
            torch.tensor((first_destination, hot_destination), dtype=torch.int64)
            .repeat(NUM_TOKENS, 1)
            .to(device)
        )
        row_gate = torch.arange(1, NUM_TOKENS + 1, dtype=torch.float32) / 32
        topk_weights = torch.stack((row_gate, 1 - row_gate), dim=1).to(device)
        tokens = torch.cat(
            (
                torch.full(
                    (NUM_TOKENS, 1),
                    float(self.rank + 1),
                    dtype=torch.bfloat16,
                    device=device,
                ),
                (8 * torch.arange(1, NUM_TOKENS + 1, dtype=torch.bfloat16, device=device))[:, None],
                torch.full(
                    (NUM_TOKENS, self.hidden - 2),
                    float(self.rank + 1),
                    dtype=torch.bfloat16,
                    device=device,
                ),
            ),
            dim=1,
        )
        routing = self.token_switch.create_routing(topk_idx)
        received, weights, ids = self.token_switch.dispatch(
            routing, tokens, topk_weights, out=self._receive_buffers(device, top_k=2)
        )

        def destinations(source_rank):
            first = (source_rank + 1) % self.world_size
            return first, (0 if first != 0 else 1)

        topk_weights_cpu = topk_weights.cpu()
        expected_rows = sorted(
            (source_rank + 1, 8 * (row + 1), float(topk_weights_cpu[row, column]))
            for source_rank in range(self.world_size)
            for column, destination in enumerate(destinations(source_rank))
            if destination == self.rank
            for row in range(NUM_TOKENS)
        )
        num_recv = len(expected_rows)
        expected_recv = (
            self.recv_capacity if self.rank == 0 else (2 if self.rank == 1 else 1) * NUM_TOKENS
        )
        self.assertEqual(num_recv, expected_recv)
        self.assertEqual(routing.handle.get_num_recv_tokens(), num_recv)
        actual_rows = sorted(
            (int(token[0]), int(token[1]), float(weight))
            for token, weight in zip(
                received[:num_recv, :2].cpu(), weights[:num_recv, 0].cpu(), strict=False
            )
        )
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual(weights[:num_recv, 1].cpu(), torch.zeros(num_recv))
        self.assertEqual(
            ids[:num_recv].cpu(),
            torch.tensor([0, -1], dtype=torch.int64).repeat(num_recv, 1),
        )
        self.assertEqual(ids[num_recv:].cpu(), torch.full_like(ids[num_recv:], -1).cpu())
        self.assertEqual(weights[num_recv:].cpu(), torch.zeros_like(weights[num_recv:]).cpu())
        combined = self.token_switch.combine(
            routing,
            (received * weights[:, :1].to(received.dtype)).contiguous(),
        )
        torch.testing.assert_close(combined.cpu(), tokens.cpu(), rtol=0.02, atol=0.5)

    def test_compiled_dummy_model_changed_receive_count(self):
        self._init()
        from torch_neuronx.nki_hop import nki_kernel_wrapper

        class DummyModel(torch.nn.Module):
            def __init__(self, token_switch, capacity):
                super().__init__()
                self.token_switch = token_switch
                self.capacity = capacity

            def forward(self, tokens, topk_idx, topk_weights):
                routing = self.token_switch.create_routing(topk_idx)
                capacity = self.capacity
                out_tokens = tokens.new_zeros(capacity, tokens.shape[1])
                out_weights = topk_weights.new_zeros(capacity, topk_idx.shape[1])
                out_ids = topk_idx.new_zeros(capacity, topk_idx.shape[1])
                received, weights, _ = self.token_switch.dispatch(
                    routing,
                    tokens,
                    topk_weights,
                    out=(out_tokens, out_weights, out_ids),
                )
                combined = torch.zeros_like(tokens)
                self.token_switch.combine(
                    routing,
                    (received * weights[:, :1].to(tokens.dtype)).contiguous(),
                    out=combined,
                )
                return combined, received

        device = self.device
        tokens = self._tokens(device)
        weights = torch.full((NUM_TOKENS, 2), 0.5, device=device)
        first_destinations = (
            (self.rank + 1) % self.world_size,
            (self.rank + 2) % self.world_size,
        )
        second_destinations = (0, 2) if self.rank == 0 else first_destinations
        first_ids = (
            torch.tensor(first_destinations, dtype=torch.int64).repeat(NUM_TOKENS, 1).to(device)
        )
        second_ids = (
            torch.tensor(second_destinations, dtype=torch.int64).repeat(NUM_TOKENS, 1).to(device)
        )
        executed_kernel_args = []

        def backend(graph, _example_inputs):
            kernel_args = [
                set(node.kwargs["arg_names"])
                for node in graph.graph.nodes
                if node.op == "call_function" and node.target is nki_kernel_wrapper
            ]

            def run(*args, **kwargs):
                executed_kernel_args.extend(kernel_args)
                return graph.forward(*args, **kwargs)

            return run

        model = DummyModel(self.token_switch, self.recv_capacity)
        # Check compiled execution across receive counts, not full-graph capture.
        compiled = torch.compile(model, backend=backend, fullgraph=False, dynamic=False)
        for step, ids in enumerate((first_ids, second_ids)):
            executed_kernel_args.clear()
            combined, received = compiled(tokens, ids, weights)
            # A graph of only allocations or the model's multiply is insufficient:
            # each call must execute captured routing, dispatch, and combine NKI calls.
            self.assertTrue(any({"ids", "counts"} <= names for names in executed_kernel_args))
            self.assertTrue(any("hidden_states" in names for names in executed_kernel_args))
            self.assertTrue(
                any("output" in names and "recv_counts" in names for names in executed_kernel_args)
            )
            self.assertEqual(combined.cpu(), tokens.cpu())
            expected_recv = 2 * NUM_TOKENS
            if step:
                if self.rank == 0:
                    expected_recv += NUM_TOKENS
                elif self.rank == 1:
                    expected_recv -= NUM_TOKENS
            self.assertEqual(int(received[:, 0].count_nonzero().cpu()), expected_recv)
            expected_sources = sorted(
                source_rank + 1
                for source_rank in range(self.world_size)
                for destination in (
                    (0, 2)
                    if step and source_rank == 0
                    else (
                        (source_rank + 1) % self.world_size,
                        (source_rank + 2) % self.world_size,
                    )
                )
                if destination == self.rank
                for _ in range(NUM_TOKENS)
            )
            self.assertEqual(
                received[:expected_recv, 0].cpu().sort().values,
                torch.tensor(expected_sources, dtype=torch.bfloat16),
            )

    def test_fullgraph_neuron_token_switch(self):
        self._init()
        from torch._dynamo.testing import CompileCounterWithBackend

        device = self.device
        first_ids = (
            torch.tensor(
                ((self.rank + 1) % self.world_size, (self.rank + 2) % self.world_size),
                dtype=torch.int64,
            )
            .repeat(NUM_TOKENS, 1)
            .to(device)
        )
        second_destinations = (
            (0, 2)
            if self.rank == 0
            else ((self.rank + 1) % self.world_size, (self.rank + 2) % self.world_size)
        )
        second_ids = (
            torch.tensor(second_destinations, dtype=torch.int64).repeat(NUM_TOKENS, 1).to(device)
        )
        switch = self.token_switch
        capacity = self.recv_capacity

        def forward(tokens, topk_idx, topk_weights):
            routing = switch.create_routing(topk_idx)
            received, weights, _ = switch.dispatch(
                routing,
                tokens,
                topk_weights,
                out=(
                    tokens.new_zeros((capacity, tokens.shape[1])),
                    topk_weights.new_zeros((capacity, topk_idx.shape[1])),
                    topk_idx.new_zeros((capacity, topk_idx.shape[1])),
                ),
            )
            combined = torch.zeros_like(tokens)
            switch.combine(
                routing,
                (received * weights[:, :1].to(tokens.dtype)).contiguous(),
                out=combined,
            )
            return combined, received

        compile_counter = CompileCounterWithBackend("neuron")
        compiled = torch.compile(forward, backend=compile_counter, fullgraph=True, dynamic=False)
        for step, ids in enumerate((first_ids, second_ids, first_ids.clone())):
            # New input tensors with fixed metadata must use the same graph.
            tokens = self._tokens(device, value=float(self.rank + step + 1))
            first_weight = (0.5, 0.25, 0.75)[step]
            topk_weights = (
                torch.tensor((first_weight, 1 - first_weight), dtype=torch.float32)
                .repeat(NUM_TOKENS, 1)
                .to(device)
            )
            combined, received = compiled(tokens, ids, topk_weights)
            self.assertEqual(compile_counter.frame_count, 1)
            self.assertEqual(combined.cpu(), tokens.cpu())
            expected_recv = 2 * NUM_TOKENS
            if step == 1:
                if self.rank == 0:
                    expected_recv += NUM_TOKENS
                elif self.rank == 1:
                    expected_recv -= NUM_TOKENS
            self.assertEqual(int(received[:, 0].count_nonzero().cpu()), expected_recv)

        def check_graph_count(tokens, ids, weights, expected_graphs):
            combined, received = compiled(tokens, ids, weights)
            self.assertEqual(compile_counter.frame_count, expected_graphs)
            self.assertEqual(combined.cpu(), tokens.cpu())
            self.assertEqual(int(received[:, 0].count_nonzero().cpu()), 2 * tokens.shape[0])

        small_count = NUM_TOKENS // 2
        small_tokens = self._tokens(device, num_tokens=small_count)
        small_ids = first_ids[:small_count].contiguous()
        small_weights = torch.full((small_count, 2), 0.5, device=device)
        check_graph_count(small_tokens, small_ids, small_weights, 2)

        full_tokens = self._tokens(device)
        full_weights = torch.full((NUM_TOKENS, 2), 0.5, device=device)
        check_graph_count(full_tokens, first_ids, full_weights, 2)

        fp16_tokens = full_tokens.to(torch.float16)
        check_graph_count(fp16_tokens, first_ids, full_weights, 3)

        int32_ids = first_ids.to(torch.int32)
        check_graph_count(fp16_tokens, int32_ids, full_weights, 4)

        fp16_weights = full_weights.to(torch.float16)
        check_graph_count(fp16_tokens, int32_ids, fp16_weights, 5)

        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        pg = dist.distributed_c10d._get_default_group()
        switch = TokenSwitchNeuron(pg, self.world_size, NUM_TOKENS, capacity, 128 * 2)
        check_graph_count(fp16_tokens, int32_ids, fp16_weights, 5)

        capacity = 2 * self.recv_capacity
        switch = TokenSwitchNeuron(pg, self.world_size, NUM_TOKENS, capacity, 128 * 2)
        check_graph_count(fp16_tokens, int32_ids, fp16_weights, 6)

    def test_fullgraph_training_skewed_topk(self):
        self._init()
        from torch._dynamo.testing import CompileCounterWithBackend

        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        pg = dist.distributed_c10d._get_default_group()
        switch = TokenSwitchNeuron(
            pg, self.world_size, NUM_TOKENS, self.recv_capacity, self.hidden * 4
        )

        class ExpertModel(torch.nn.Module):
            def __init__(self, expert_scale, capacity):
                super().__init__()
                self.expert_scale = torch.nn.Parameter(expert_scale)
                self.capacity = capacity

            def forward(self, tokens, topk_idx, topk_weights):
                routing = switch.create_routing(topk_idx)
                received, weights, _ = switch.dispatch(routing, tokens, topk_weights, self.capacity)
                expert_tokens = received * self.expert_scale * weights[:, :1]
                return switch.combine(routing, expert_tokens.contiguous())

        rows = torch.arange(NUM_TOKENS).unsqueeze(1)
        columns = torch.arange(self.hidden).unsqueeze(0)
        expert_scales = [
            ((torch.arange(self.hidden) + rank) % 7 + 1).float() / 8
            for rank in range(self.world_size)
        ]
        model = ExpertModel(expert_scales[self.rank].to(self.device), self.recv_capacity)
        counter = CompileCounterWithBackend("neuron")
        compiled = torch.compile(model, backend=counter, fullgraph=True, dynamic=False)
        for step in range(2):
            model.zero_grad(set_to_none=True)
            all_tokens = [
                ((3 * rows + columns + rank + step) % 17 + 1).float() / 16
                for rank in range(self.world_size)
            ]
            gradients = [
                ((rank + 2 * rows + columns + step) % 11 + 1).float() / 8
                for rank in range(self.world_size)
            ]
            first_weight = (torch.arange(NUM_TOKENS).float() + step + 1) / 64
            weights_cpu = torch.stack((first_weight, 1 - first_weight), dim=1)
            hot_rank = 2 * step
            all_ids = []
            for rank in range(self.world_size):
                first = (rank + step + 1) % self.world_size
                second = hot_rank if first != hot_rank else (hot_rank + 1) % self.world_size
                all_ids.append(
                    torch.tensor((first, second), dtype=torch.int64).repeat(NUM_TOKENS, 1)
                )

            reference_tokens = [tokens.clone().requires_grad_() for tokens in all_tokens]
            reference_scales = [scale.clone().requires_grad_() for scale in expert_scales]
            reference_weights = [weights_cpu.clone().requires_grad_() for _ in all_ids]
            reference_outputs = []
            for rank in range(self.world_size):
                first, second = all_ids[rank][0].tolist()
                scale = (
                    reference_scales[first] * reference_weights[rank][:, :1]
                    + reference_scales[second] * reference_weights[rank][:, 1:]
                )
                reference_outputs.append(reference_tokens[rank] * scale)
            reference_loss = sum(
                (output * gradient).sum()
                for output, gradient in zip(reference_outputs, gradients, strict=False)
            )
            reference_loss.backward()

            tokens = all_tokens[self.rank].to(self.device).requires_grad_()
            ids = all_ids[self.rank].to(self.device)
            weights = weights_cpu.to(self.device).requires_grad_()
            combined = compiled(tokens, ids, weights)
            combined.backward(gradients[self.rank].to(self.device))

            self.assertEqual(counter.frame_count, 1)
            self.assertEqual(
                combined.detach().cpu(),
                reference_outputs[self.rank].detach(),
                rtol=1e-5,
                atol=1e-5,
            )
            self.assertEqual(
                tokens.grad.cpu(),
                reference_tokens[self.rank].grad,
                rtol=1e-5,
                atol=1e-5,
            )
            self.assertEqual(
                weights.grad.cpu(),
                reference_weights[self.rank].grad,
                rtol=1e-5,
                atol=1e-4,
            )
            expected_expert_grad = reference_scales[self.rank].grad
            if expected_expert_grad is None:
                expected_expert_grad = torch.zeros_like(expert_scales[self.rank])
            self.assertEqual(
                model.expert_scale.grad.cpu(),
                expected_expert_grad,
                rtol=1e-5,
                atol=1e-5,
            )

    def test_sliced_combine_backward_nonuniform(self):
        self._init()
        device = self.device
        num_tokens = NUM_TOKENS
        source_rank = (self.rank - 1) % self.world_size
        num_recv = NUM_TOKENS
        topk_idx, topk_weights = _generate_topk(
            self.rank, self.world_size, num_tokens, TOP_K, device
        )
        counts = torch.zeros(1, dtype=torch.int32, device=device)
        routing = self.token_switch.create_routing(topk_idx, counts)
        tokens = self._tokens(device, num_tokens=num_tokens)
        received, _, _ = self.token_switch.dispatch(
            routing, tokens, topk_weights, out=self._receive_buffers(device)
        )
        self.assertEqual(counts.cpu(), torch.tensor([num_recv], dtype=torch.int32))
        self.assertEqual(routing.handle.get_num_recv_tokens(), num_recv)
        expert_tokens = received[:num_recv].contiguous().detach().requires_grad_(True)
        combined = self.token_switch.combine(routing, expert_tokens)
        self.assertEqual(combined.cpu(), tokens.cpu())
        combined.backward(self._gradient(self.rank, num_tokens).to(device))
        self.assertIsNotNone(expert_tokens.grad)
        self.assertEqual(expert_tokens.grad.shape, (num_recv, self.hidden))
        self.assertEqual(expert_tokens.grad.cpu(), self._gradient(source_rank, num_recv))

    def test_process_group_ep8_siblings(self):
        self._init()
        device = self.device
        from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

        group_size = 8
        if self.world_size % group_size:
            self.skipTest("EP8 sibling groups require a world size divisible by eight.")
        pg = None
        for start in range(0, self.world_size, group_size):
            group = dist.new_group(
                ranks=list(range(start, start + group_size)),
                backend=self.backend_str(),
                timeout=self.timeout,
            )
            if start <= self.rank < start + group_size:
                pg = group
        self.assertIsNotNone(pg)
        try:
            group_rank = dist.get_rank(pg)
            self.assertEqual(dist.get_world_size(pg), group_size)
            self.assertEqual(group_rank, self.rank % group_size)
            capacity = group_size * NUM_TOKENS
            ts = TokenSwitchNeuron(pg, group_size, NUM_TOKENS, capacity, 128 * 2)
            topk_idx, topk_weights = _generate_topk(
                group_rank, group_size, NUM_TOKENS, TOP_K, device
            )
            counts = torch.zeros(1, dtype=torch.int32, device=device)
            routing = ts.create_routing(topk_idx, counts)
            tokens = self._tokens(device)
            received, weights, ids = ts.dispatch(routing, tokens, topk_weights, capacity)
            self.assertEqual(counts.cpu(), torch.tensor([NUM_TOKENS], dtype=torch.int32))
            num_recv = routing.handle.get_num_recv_tokens()
            self.assertEqual(num_recv, NUM_TOKENS)
            self.assertEqual(received.shape, (capacity, self.hidden))
            group_start = self.rank // group_size * group_size
            source_rank = group_start + (group_rank - 1) % group_size
            self.assertEqual(
                received[:num_recv].cpu(),
                self._tokens("cpu", value=float(source_rank + 1)),
            )
            self.assertEqual(weights[:num_recv].cpu(), torch.ones(num_recv, TOP_K))
            self.assertEqual(ids[:num_recv].cpu(), torch.zeros(num_recv, TOP_K, dtype=torch.int64))
            combined = ts.combine(routing, received[:num_recv].contiguous())
            self.assertEqual(combined.cpu(), tokens.cpu())
            dist.barrier()
        finally:
            dist.destroy_process_group(pg)


def run_token_switch_api(rank, world_size, kwargs):
    case = TokenSwitchNeuronTest(kwargs["test_name"])
    case.rank = rank
    case.world_size = world_size
    getattr(case, kwargs["test_name"])()


class TestNeuronTokenSwitchAPI(BaseCollectiveOpTest):
    @property
    def world_size(self):
        return TokenSwitchNeuronTest._get_world_size("neuron")

    @pytest.mark.parametrize(
        "test_name",
        [
            "test_create_routing",
            "test_dispatch",
            "test_dispatch_combine_roundtrip",
            "test_dispatch_autograd_backward",
            "test_combine_autograd_backward",
            "test_dispatch_combine_autograd_roundtrip",
            "test_dispatch_combine_multiple_rounds",
            "test_multiple_local_experts_roundtrip",
            "test_fullgraph_multiple_local_experts",
            "test_dense_topk_weighted_roundtrip",
            "test_skewed_topk_weighted_roundtrip",
            "test_compiled_dummy_model_changed_receive_count",
            "test_fullgraph_neuron_token_switch",
            "test_fullgraph_training_skewed_topk",
            "test_sliced_combine_backward_nonuniform",
            "test_process_group_ep8_siblings",
        ],
    )
    def test_api(self, test_name):
        self.distributed_tester.run_test(run_token_switch_api, test_name=test_name)


class TokenSwitchNeuronConfigurationTest(TestCase):
    def test_default_ep_size(self):
        with patch.dict(os.environ):
            os.environ.pop("TOKEN_SWITCH_NEURON_WORLD_SIZE", None)
            self.assertEqual(TokenSwitchNeuronTest._get_world_size("neuron"), 8)

    def test_reject_unsupported_ep_size_before_spawning(self):
        for world_size in (4, 12, 20, 24):
            with (
                self.subTest(world_size=world_size),
                patch.dict(os.environ, {"TOKEN_SWITCH_NEURON_WORLD_SIZE": str(world_size)}),
                self.assertRaisesRegex(ValueError, "Packed Neuron EP requires"),
            ):
                TokenSwitchNeuronTest._get_world_size("neuron")

    def test_accept_supported_ep_sizes(self):
        for world_size in (8, 16, 32, 64, 96, 128):
            with (
                self.subTest(world_size=world_size),
                patch.dict(os.environ, {"TOKEN_SWITCH_NEURON_WORLD_SIZE": str(world_size)}),
            ):
                self.assertEqual(TokenSwitchNeuronTest._get_world_size("neuron"), world_size)

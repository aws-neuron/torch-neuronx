"""Check Neuron TokenSwitch accuracy with real distributed kernels."""

import os

import pytest
import torch
import torch.distributed as dist

from torch_neuronx.distributed.token_switch import TokenSwitchNeuron
from torch_neuronx.utils import get_platform_target

from .collective_ops.base_collective_op import BaseCollectiveOpTest

# The trn2 PR job also collects tests/distributed; packed A2AV kernels need Trn3.
pytestmark = [
    pytest.mark.skipif(
        get_platform_target() != "trn3", reason="Packed TokenSwitch kernels require Trn3."
    ),
    pytest.mark.neuron_cores(int(os.environ.get("TOKEN_SWITCH_NEURON_WORLD_SIZE", "8"))),
]

_NUM_TOKENS = 16
_HIDDEN = 128


def run_dispatch_combine_accuracy(rank, world_size, kwargs):
    """Compare dispatch, weighted combine, and gradients with CPU references."""
    nle = kwargs["num_local_experts"]
    k = kwargs.get("top_k", 2)
    pg = dist.distributed_c10d._get_default_group()
    capacity = kwargs.get("capacity", world_size * _NUM_TOKENS)
    switch = TokenSwitchNeuron(pg, world_size * nle, _NUM_TOKENS, capacity, _HIDDEN * 4)
    rows = torch.arange(_NUM_TOKENS)
    columns = torch.arange(_HIDDEN)
    scales = ((torch.arange(world_size * nle)[:, None] + columns) % 7 + 1).float() / 8
    expert_scale = torch.nn.Parameter(scales[rank * nle : (rank + 1) * nle].to("neuron"))

    for step in range(2):
        expert_scale.grad = None
        all_ids = []
        all_tokens = []
        all_gradients = []
        first_weight = (rows.float() + step + 1) / 64
        gates = torch.stack((first_weight, 1 - first_weight), dim=1)[:, :k].contiguous()
        for source_rank in range(world_size):
            first = (source_rank + rows + step + 1) % world_size
            if kwargs["routing_pattern"] == "dense":
                second = (first + 1) % world_size
            elif kwargs["routing_pattern"] == "same_rank":
                second = first
            else:
                hot_rank = 2 * step
                second = torch.where(first == hot_rank, hot_rank + 1, hot_rank)
            # The two columns pick different local experts, so same_rank IDs stay distinct.
            local = (rows[:, None] + torch.arange(2)) % nle
            all_ids.append((torch.stack((first, second), dim=1) * nle + local)[:, :k].contiguous())
            source_tokens = ((rows[:, None] + columns + source_rank + step) % 17 + 1).float()
            source_tokens[:, 0] = source_rank + 1
            source_tokens[:, 1] = rows
            all_tokens.append(source_tokens)
            all_gradients.append(
                ((2 * rows[:, None] + columns + source_rank + step) % 11 + 1).float() / 8
            )

        ids_cpu = all_ids[rank]
        tokens = all_tokens[rank].to("neuron").requires_grad_()
        counts = torch.zeros(nle, dtype=torch.int32, device="neuron")
        routing = switch.create_routing(ids_cpu.to("neuron"), counts)
        gates_device = gates.to("neuron").requires_grad_()
        received, weights, ids = switch.dispatch(routing, tokens, gates_device, capacity)
        # Sort by (source, row, local expert), the same key as the received rows below.
        expected_rows = sorted(
            (source_rank, row, int(all_ids[source_rank][row, column]) % nle, column)
            for source_rank in range(world_size)
            for row in range(_NUM_TOKENS)
            for column in range(k)
            if int(all_ids[source_rank][row, column]) // nle == rank
        )
        num_recv = len(expected_rows)
        expected_locals = torch.tensor([local for _, _, local, _ in expected_rows])
        assert routing.handle.get_num_recv_tokens() == num_recv
        torch.testing.assert_close(
            counts.cpu(), torch.bincount(expected_locals, minlength=nle).to(torch.int32)
        )
        received_cpu = received.detach().cpu()
        weights_cpu = weights.detach().cpu()
        ids_received_cpu = ids.cpu()
        received_locals = ids_received_cpu[:num_recv, 0]
        # Received rows are local-expert-major.
        torch.testing.assert_close(received_locals, received_locals.sort().values)
        order = torch.argsort(
            (received_cpu[:num_recv, 0] * _NUM_TOKENS + received_cpu[:num_recv, 1]) * nle
            + received_locals
        )
        expected_tokens = torch.stack(
            [all_tokens[source_rank][row] for source_rank, row, _, _ in expected_rows]
        )
        expected_weights = torch.stack([gates[row, column] for _, row, _, column in expected_rows])
        torch.testing.assert_close(received_cpu[:num_recv][order], expected_tokens, rtol=0, atol=0)
        torch.testing.assert_close(
            weights_cpu[:num_recv, 0][order], expected_weights, rtol=0, atol=0
        )
        torch.testing.assert_close(weights_cpu[:, 1:], torch.zeros(capacity, k - 1), rtol=0, atol=0)
        torch.testing.assert_close(received_locals[order], expected_locals)
        torch.testing.assert_close(
            ids_received_cpu[:num_recv, 1:], torch.full((num_recv, k - 1), -1, dtype=ids.dtype)
        )
        torch.testing.assert_close(
            ids_received_cpu[num_recv:], torch.full_like(ids_received_cpu[num_recv:], -1)
        )
        torch.testing.assert_close(
            received_cpu[num_recv:], torch.zeros_like(received_cpu[num_recv:]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            weights_cpu[num_recv:], torch.zeros_like(weights_cpu[num_recv:]), rtol=0, atol=0
        )

        expert_tokens = received * expert_scale[ids[:, 0].clamp(min=0)] * weights[:, :1]
        combined = switch.combine(routing, expert_tokens.contiguous())
        expected_scale = (scales[ids_cpu] * gates[:, :, None]).sum(dim=1)
        torch.testing.assert_close(
            combined.detach().cpu(), all_tokens[rank] * expected_scale, rtol=1e-5, atol=1e-5
        )
        combined.backward(all_gradients[rank].to("neuron"))
        torch.testing.assert_close(
            tokens.grad.cpu(), all_gradients[rank] * expected_scale, rtol=1e-5, atol=1e-5
        )
        expected_expert_grad = torch.zeros(nle, _HIDDEN)
        for source_rank, row, local, column in expected_rows:
            expected_expert_grad[local] += (
                all_tokens[source_rank][row] * all_gradients[source_rank][row] * gates[row, column]
            )
        torch.testing.assert_close(
            expert_scale.grad.cpu(), expected_expert_grad, rtol=1e-5, atol=1e-5
        )
        # The gate of a (token, expert) pair scales that expert's output row.
        expected_gate_grad = (
            (all_gradients[rank] * all_tokens[rank])[:, None, :] * scales[ids_cpu]
        ).sum(dim=2)
        torch.testing.assert_close(
            gates_device.grad.cpu(), expected_gate_grad, rtol=1e-5, atol=1e-4
        )


class TestNeuronTokenSwitchHardware(BaseCollectiveOpTest):
    @property
    def world_size(self):
        return int(os.environ.get("TOKEN_SWITCH_NEURON_WORLD_SIZE", "8"))

    @pytest.mark.parametrize(
        ("routing_pattern", "num_local_experts"),
        [("dense", 1), ("skewed", 1), ("dense", 2), ("skewed", 2), ("same_rank", 2)],
    )
    def test_dispatch_combine_accuracy(self, routing_pattern, num_local_experts):
        self.distributed_tester.run_test(
            run_dispatch_combine_accuracy,
            routing_pattern=routing_pattern,
            num_local_experts=num_local_experts,
        )

    def test_top1_capacity_not_a_multiple_of_128(self):
        # A capacity of 136 rows has a partial 128-row tile. The weights have K=1 columns.
        self.distributed_tester.run_test(
            run_dispatch_combine_accuracy,
            routing_pattern="dense",
            num_local_experts=2,
            top_k=1,
            capacity=136,
        )

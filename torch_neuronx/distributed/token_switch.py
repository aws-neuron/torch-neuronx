"""PyTorch TokenSwitch with packed Neuron expert-parallel kernels."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed._token_switch import Routing, TokenSwitch

from ._token_switch_ops import (
    _permute_a2av_kernel,
    _unpermute_a2av_kernel,
    build_ep_replica_group_ranks,
    build_packed_source_indices,
)

__all__ = ["TokenSwitchNeuron"]


@dataclass(frozen=True)
class _SourceRouting:
    token_rows: torch.Tensor
    packed_source_indices: torch.Tensor
    send_counts: torch.Tensor


@dataclass(frozen=True)
class _ReceiveRouting:
    recv_counts: torch.Tensor
    regroup_indices: torch.Tensor


@dataclass
class _NeuronRouting:
    owner: object
    count_buffer: torch.Tensor | None
    source: _SourceRouting | None = None
    receive: _ReceiveRouting | None = None

    def get_num_recv_tokens(self) -> int:
        """Return the number of received rows from the latest successful dispatch."""
        if self.receive is None:
            raise RuntimeError("Receive count is unavailable before dispatch.")
        return int(self.receive.recv_counts.sum().item())


class TokenSwitchNeuron(TokenSwitch):
    """Use packed Neuron kernels with the PyTorch TokenSwitch interface.

    - This path supports the flat layout. Each rank holds NLE = num_experts / EP
      local experts, from 1 to 128. Rank r holds the experts [r * NLE, (r + 1) * NLE).
    - Every rank must pass the same nonzero token count and top-k size.
    - The caller must pass distinct expert IDs in [0, num_experts) that fit int32.
    - The caller must set max_recv_tokens_per_rank high enough for all incoming rows.
    - Dispatch output capacity must equal max_recv_tokens_per_rank, whether
      supplied through out= buffers or max_recv_tokens. Other capacities are
      rejected before routing or communication.
    - The token width must be even when max_recv_tokens_per_rank is not a multiple of 128.
    - Received rows are local-expert-major. Column 0 of the received IDs holds
      the local expert, and the count buffer receives one count per local expert.
    - Unused receive rows have zero tokens and weights, because permute_a2av zeroes them.
      Their expert IDs are -1.
    - Routing casts IDs to int32 before Neuron operations.
    - Empty routes and inactive (negative) expert IDs are not supported.
    - create_routing retains topk_idx by reference. Create a new routing for
      each mapping, and keep its IDs fixed while forward or backward uses it.
    - Each dispatch refreshes the handle's source and receive metadata and
      fills the optional count buffer. Combine uses that dispatch's metadata.
    - The caller must keep the count buffer and all out= buffers disjoint from
      inputs and from one another; overlapping storage is not supported.
    - Call dispatch before combine or get_num_recv_tokens(). The count query
      returns a Python integer and is intended for eager use only.
    - dispatch keeps the TokenSwitch signature. Its autograd path gives topk_weights a
      gradient. Pass topk_weights with the same requires_grad on every rank, or the
      backward hangs. Pass topk_weights.detach() if the caller does not use the received
      weights, which skips the extra backward collective.
    - The inherited combine provides combine and its autograd.
    """

    def __init__(
        self,
        process_group: dist.ProcessGroup,
        num_experts: int,
        max_dispatch_tokens_per_rank: int,
        max_recv_tokens_per_rank: int,
        max_token_bytes: int,
    ) -> None:
        ep_size = dist.get_world_size(process_group)
        num_local_experts, remainder = divmod(num_experts, ep_size)
        if remainder or not 1 <= num_local_experts <= 128:
            raise ValueError(
                "Packed TokenSwitchNeuron requires 1 to 128 local experts per rank. "
                f"Set num_experts={num_experts} to a multiple of the EP size {ep_size} "
                f"from {ep_size} to {128 * ep_size}."
            )
        if min(max_dispatch_tokens_per_rank, max_recv_tokens_per_rank, max_token_bytes) < 1:
            raise ValueError("TokenSwitch capacity limits must be positive.")
        self._ep_ranks = build_ep_replica_group_ranks(process_group)
        self._ep_size = ep_size
        self._num_local_experts = num_local_experts
        self._max_dispatch_tokens_per_rank = max_dispatch_tokens_per_rank
        self._max_recv_tokens_per_rank = max_recv_tokens_per_rank
        self._max_token_bytes = max_token_bytes
        self._routing_owner = object()

    @property
    def max_recv_tokens_per_rank(self) -> int:
        return self._max_recv_tokens_per_rank

    @torch.no_grad()
    def create_routing(
        self,
        topk_idx: torch.Tensor,
        per_expert_token_counts: torch.Tensor | None = None,
        *,
        layout: str = "flat",
    ) -> Routing:
        """Retain IDs for dispatch. Dispatch fills the optional count buffer."""
        if layout != "flat":
            raise ValueError("TokenSwitchNeuron requires layout='flat'.")
        if topk_idx.ndim != 2 or topk_idx.shape[0] < 1 or topk_idx.shape[1] < 1:
            raise ValueError("topk_idx must have shape [T,K] with T >= 1 and K >= 1.")
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("topk_idx must have int32 or int64 dtype.")
        if topk_idx.shape[0] > self._max_dispatch_tokens_per_rank:
            raise ValueError("Source token count exceeds max_dispatch_tokens_per_rank.")
        if not topk_idx.is_contiguous():
            raise ValueError("topk_idx must be contiguous.")
        if per_expert_token_counts is not None and (
            per_expert_token_counts.ndim != 1
            or per_expert_token_counts.numel() < self._num_local_experts
            or per_expert_token_counts.dtype != torch.int32
            or per_expert_token_counts.device != topk_idx.device
        ):
            raise ValueError("The count buffer must be int32 and hold all local expert counts.")
        # MoE top-k IDs normally change each iteration. Create a new routing
        # for that iteration; the switch and fixed-shape compiled graph can be reused.
        return Routing(
            handle=_NeuronRouting(self._routing_owner, per_expert_token_counts),
            topk_idx=topk_idx,
        )

    def _prepare_source(self, topk_idx: torch.Tensor) -> _SourceRouting:
        ids = topk_idx.to(torch.int32)
        k = ids.shape[1]
        token_rows = torch.arange(ids.numel(), device=ids.device) // k
        destinations = ids.reshape(-1)
        nle = self._num_local_experts

        # Scatter through a flat view. A view of another tensor cannot be saved for a
        # compiled backward, so send_counts must stay a base tensor.
        send_counts = torch.zeros((self._ep_size, nle), dtype=torch.int32, device=ids.device)
        send_counts.view(1, -1).scatter_add_(
            1,
            destinations.to(torch.int64).view(1, -1),
            torch.ones((1, destinations.numel()), dtype=torch.int32, device=ids.device),
        )
        if nle == 1:
            packed_indices = build_packed_source_indices(destinations, send_counts.view(1, -1))
        else:
            # Sort by local expert, then stably by rank. The routing kernel accepts
            # at most 128 peers, so one sort on global expert IDs fails when EP * NLE > 128.
            by_expert = build_packed_source_indices(
                destinations % nle, send_counts.sum(0, keepdim=True, dtype=torch.int32)
            )
            by_rank = build_packed_source_indices(
                (destinations // nle)[by_expert.long()],
                send_counts.sum(1, dtype=torch.int32).view(1, -1),
            )
            packed_indices = by_expert[by_rank.long()]
        return _SourceRouting(
            token_rows=token_rows,
            packed_source_indices=packed_indices,
            send_counts=send_counts,
        )

    def _state(self, routing: Routing) -> _NeuronRouting:
        if getattr(routing, "layout", "flat") != "flat":
            raise ValueError("TokenSwitchNeuron requires layout='flat'.")
        if not isinstance(routing.handle, _NeuronRouting):
            raise ValueError("TokenSwitchNeuron requires its own routing handle.")
        if routing.handle.owner is not self._routing_owner:
            raise ValueError("The routing handle belongs to a different TokenSwitchNeuron.")
        return routing.handle

    def _check_tokens(self, tokens: torch.Tensor) -> None:
        if tokens.ndim != 2 or tokens.shape[1] < 1 or not tokens.is_contiguous():
            raise ValueError("Token tensors must have contiguous shape [T,H] with H >= 1.")
        if tokens.shape[1] * tokens.element_size() > self._max_token_bytes:
            raise ValueError("Token size exceeds max_token_bytes.")
        if tokens.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.int32):
            raise ValueError("Packed token payloads require bfloat16, float16, float32, or int32.")

    def _alloc_dispatch_outputs(
        self,
        routing: Routing,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        max_recv_tokens: int,
        H: int,  # noqa: N803 - Match the upstream hook signature.
        K: int,  # noqa: N803 - Match the upstream hook signature.
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            tokens.new_zeros((max_recv_tokens, H)),
            topk_weights.new_zeros((max_recv_tokens, K)),
            routing.topk_idx.new_zeros((max_recv_tokens, K)),
        )

    @torch.no_grad()
    def _dispatch(
        self,
        routing: Routing,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        out_tokens: torch.Tensor,
        out_topk_weights: torch.Tensor | None,
        out_topk_idx: torch.Tensor | None,
    ) -> None:
        state = self._state(routing)
        self._check_tokens(tokens)
        if (
            tokens.shape[0] != routing.topk_idx.shape[0]
            or topk_weights.shape != routing.topk_idx.shape
        ):
            raise ValueError(
                "Tokens and weights must match the routing token count and top-k shape."
            )
        if tokens.device != routing.topk_idx.device or topk_weights.device != tokens.device:
            raise ValueError("Tokens, weights, and routing must use the same device.")
        if not topk_weights.is_contiguous() or topk_weights.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise ValueError("topk_weights must be contiguous bfloat16, float16, or float32.")
        capacity = out_tokens.shape[0]
        expected = (
            (out_tokens, tokens, (capacity, tokens.shape[1])),
            (out_topk_weights, topk_weights, (capacity, routing.topk_idx.shape[1])),
            (out_topk_idx, routing.topk_idx, (capacity, routing.topk_idx.shape[1])),
        )
        if capacity != self._max_recv_tokens_per_rank:
            raise ValueError("Dispatch output capacity must equal max_recv_tokens_per_rank.")
        for output, source, shape in expected:
            if (
                output is None
                or output.shape != shape
                or output.dtype != source.dtype
                or output.device != source.device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "Dispatch output buffers must match the input dtype, device, and shape."
                )
        source = self._prepare_source(routing.topk_idx)
        k = routing.topk_idx.shape[1]
        assignment_tokens = tokens if k == 1 else tokens.repeat_interleave(k, dim=0)
        # Only column 0 holds a weight. Send one zero column with it, because the A2AV
        # kernels need an even width when the capacity is not a multiple of 128.
        assignment_weights = torch.cat(
            (
                topk_weights.reshape(-1, 1),
                topk_weights.new_zeros((source.token_rows.numel(), 1)),
            ),
            dim=1,
        ).contiguous()
        received, recv_counts, regroup_indices = _permute_a2av_kernel(
            assignment_tokens,
            source.packed_source_indices,
            source.send_counts,
            self._max_recv_tokens_per_rank,
            self._ep_ranks,
        )
        recv_counts = recv_counts.to(torch.int32)
        receive = _ReceiveRouting(recv_counts, regroup_indices)
        received_weights, _, _ = _permute_a2av_kernel(
            assignment_weights,
            source.packed_source_indices,
            source.send_counts,
            self._max_recv_tokens_per_rank,
            self._ep_ranks,
        )
        rows = torch.arange(capacity, device=tokens.device, dtype=torch.int32)
        live_rows = (rows < receive.recv_counts.sum()).unsqueeze(1)
        # permute_a2av returns zero tail rows, so only the IDs need a mask.
        out_tokens.copy_(received)
        out_topk_weights.zero_()
        out_topk_weights[:, :1].copy_(received_weights[:, :1])
        local_counts = recv_counts.sum(0, dtype=torch.int32)
        # A row's local expert is the number of expert segments that end at or before it.
        # The masked sum replaces cumsum, which the Neuron compile pipeline marks illegal.
        experts = torch.arange(self._num_local_experts, device=tokens.device)
        segment_ends = (local_counts * (experts.unsqueeze(1) >= experts)).sum(1, dtype=torch.int32)
        local_experts = (rows.unsqueeze(1) >= segment_ends).sum(1, keepdim=True)
        local_ids = torch.cat(
            (
                local_experts.to(routing.topk_idx.dtype),
                torch.full(
                    (capacity, routing.topk_idx.shape[1] - 1),
                    -1,
                    dtype=routing.topk_idx.dtype,
                    device=tokens.device,
                ),
            ),
            dim=1,
        )
        out_topk_idx.copy_(torch.where(live_rows, local_ids, -1))
        if state.count_buffer is not None:
            state.count_buffer[: self._num_local_experts].copy_(local_counts)
        if state.source is None:
            state.source, state.receive = source, receive
        else:
            # Autograd backward can update tensors, but cannot replace the saved handle's fields.
            state.source.token_rows.copy_(source.token_rows)
            state.source.packed_source_indices.copy_(source.packed_source_indices)
            state.source.send_counts.copy_(source.send_counts)
            state.receive.recv_counts.copy_(recv_counts)
            state.receive.regroup_indices.copy_(regroup_indices)

    @torch.no_grad()
    def _combine(
        self,
        routing: Routing,
        expert_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        state = self._state(routing)
        self._check_tokens(expert_tokens)
        if state.source is None or state.receive is None:
            raise RuntimeError("Dispatch this routing before combine.")
        source = state.source
        if expert_tokens.shape[0] > self._max_recv_tokens_per_rank:
            raise ValueError("Expert output capacity exceeds max_recv_tokens_per_rank.")
        if (
            out_tokens.shape != (routing.topk_idx.shape[0], expert_tokens.shape[1])
            or out_tokens.dtype != expert_tokens.dtype
            or out_tokens.device != expert_tokens.device
            or expert_tokens.device != routing.topk_idx.device
            or not out_tokens.is_contiguous()
        ):
            raise ValueError("Combine output must match the routing shape, dtype, and device.")
        # unpermute_a2av sends only the received rows, so a full-capacity input needs no padding.
        transport = expert_tokens
        if expert_tokens.shape[0] < self._max_recv_tokens_per_rank:
            transport = expert_tokens.new_zeros(
                (self._max_recv_tokens_per_rank, expert_tokens.shape[1])
            )
            transport[: expert_tokens.shape[0]].copy_(expert_tokens)
        returned = self._unpermute_rows(state, transport)
        if routing.topk_idx.shape[1] == 1:
            # With top-k 1, each token has one routed row, and token_rows is arange(T).
            out_tokens.copy_(returned)
        else:
            out_tokens.zero_()
            out_tokens.index_add_(0, source.token_rows, returned[: source.token_rows.numel()])

    def _unpermute_rows(self, state: _NeuronRouting, transport: torch.Tensor) -> torch.Tensor:
        """Return the received rows to their source rows, in the order of the routed rows."""
        return _unpermute_a2av_kernel(
            transport,
            state.source.packed_source_indices,
            state.source.send_counts.sum(1, dtype=torch.int32).view(1, -1),
            state.receive.recv_counts.sum(1, dtype=torch.int32).view(1, -1),
            self._ep_ranks,
            state.receive.regroup_indices,
            self._num_local_experts,
        )

    @torch.no_grad()
    def _dispatch_weights_backward(
        self, routing: Routing, grad_out_topk_weights: torch.Tensor
    ) -> torch.Tensor:
        """Return the [T, K] topk_weights gradient from the received weight gradient.

        Column 0 of a received row carries the weight of its (token, expert) pair. The other
        columns are zero padding, so their gradient is dropped.
        """
        num_tokens, k = routing.topk_idx.shape
        # Send one zero column with the gradient, because the A2AV kernels need an even
        # width when the capacity is not a multiple of 128.
        grad = grad_out_topk_weights[:, :1]
        returned = self._unpermute_rows(
            self._state(routing), torch.cat((grad, torch.zeros_like(grad)), dim=1)
        )
        return returned[: num_tokens * k, 0].reshape(num_tokens, k)

    def dispatch(
        self,
        routing: Routing,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        max_recv_tokens: int | None = None,
        *,
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``TokenSwitch.dispatch``. The autograd path also gives topk_weights a gradient."""
        if out is not None or max_recv_tokens is None:
            return super().dispatch(routing, tokens, topk_weights, max_recv_tokens, out=out)
        return _NeuronDispatch.apply(self, routing, tokens, topk_weights, max_recv_tokens)


class _NeuronDispatch(torch.autograd.Function):
    """The torch 2.14 TokenSwitch dispatch, with a topk_weights gradient (pytorch#201470).

    Remove this class when the pinned torch has the upstream fix (pytorch#201642).
    """

    @staticmethod
    def forward(ctx, switch, routing, tokens, topk_weights, max_recv_tokens):
        k = topk_weights.shape[1]
        out = (
            tokens.new_zeros(max_recv_tokens, tokens.shape[1]),
            topk_weights.new_zeros(max_recv_tokens, k),
            routing.topk_idx.new_zeros(max_recv_tokens, k),
        )
        switch._dispatch(routing, tokens, topk_weights, *out)
        ctx.switch, ctx.routing, ctx.tokens_shape = switch, routing, tokens.shape
        return out

    @staticmethod
    def backward(ctx, grad_tokens, grad_topk_weights, _grad_topk_idx):
        grad_in = grad_tokens.new_zeros(ctx.tokens_shape)
        ctx.switch._combine(ctx.routing, grad_tokens.contiguous(), grad_in)
        grad_weights = None
        if ctx.needs_input_grad[3]:
            grad_weights = ctx.switch._dispatch_weights_backward(ctx.routing, grad_topk_weights)
        return None, None, grad_in, grad_weights, None

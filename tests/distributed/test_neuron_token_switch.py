"""Test TokenSwitchNeuron and upstream autograd with CPU raw-kernel models.

The transport returns every peer segment to this process. The oracle uses
expert % NLE for local expert IDs. This model does not simulate
a distributed receiver. Keep the production routing adapter under test.
"""

import inspect
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from torch.distributed._token_switch import Routing, TokenSwitch, TokenSwitchNCCL

from torch_neuronx.distributed import _token_switch_ops as api
from torch_neuronx.distributed import mesh_registry, token_switch
from torch_neuronx.distributed.token_switch import TokenSwitchNeuron

_EP_SIZE = 8
_CAPACITY = 32
_HIDDEN = 3
_RANKS = [list(range(_EP_SIZE))]


def _packed_indices(ids, counts):
    if counts.shape[0] != 1 or not 1 < counts.shape[1] <= 128:
        raise ValueError("The raw builder requires [1, P] counts with 2 <= P <= 128.")
    peers = ids.reshape(-1).long()
    if peers.numel() == 0 or bool(((peers < 0) | (peers >= counts.numel())).any()):
        raise ValueError("The raw builder requires nonempty valid peer IDs.")
    histogram = torch.bincount(peers, minlength=counts.numel())
    if not torch.equal(histogram, counts.reshape(-1).long()):
        raise ValueError("Counts must equal the complete peer histogram.")
    return torch.argsort(peers, stable=True).to(torch.int32)


def _validate_permutation(indices, counts):
    n = indices.numel()
    if n == 0 or int(counts.sum()) != n:
        raise ValueError("Counts must partition all routed rows.")
    if not torch.equal(torch.sort(indices.long()).values, torch.arange(n)):
        raise ValueError("Indices must be a complete source-row permutation.")


def _permute(tokens, indices, counts, capacity, _ranks):
    _validate_permutation(indices, counts)
    if counts.shape[0] != _EP_SIZE or indices.numel() != tokens.shape[0]:
        raise ValueError("The raw dispatch requires [EP, NLE] counts for all rows.")
    if capacity < indices.numel():
        raise ValueError("The modeled receive capacity is too small.")
    source_major = tokens.new_zeros(capacity, tokens.shape[1])
    source_major[: indices.numel()] = tokens.index_select(0, indices.long())
    # Loopback: each rank receives the [EP, NLE] counts it sent, as uint32.
    # The kernel moves each (source, local expert) segment into local-expert-major order.
    nle = counts.shape[1]
    if nle == 1:
        return source_major, counts.to(torch.uint32), torch.zeros(1, dtype=torch.int32)
    starts = (counts.reshape(-1).cumsum(0) - counts.reshape(-1)).view(counts.shape)
    regroup = torch.cat(
        [
            torch.arange(int(starts[peer, local]), int(starts[peer, local] + counts[peer, local]))
            for local in range(nle)
            for peer in range(_EP_SIZE)
        ]
        + [torch.arange(indices.numel(), capacity)]
    ).to(torch.int32)
    return source_major[regroup.long()], counts.to(torch.uint32), regroup


def _unpermute(expert_tokens, indices, send_counts, recv_counts, _ranks, regroup, nle):
    _validate_permutation(indices, send_counts)
    if send_counts.shape != (1, _EP_SIZE) or not torch.equal(send_counts, recv_counts):
        raise ValueError("The loopback model requires equal [1, EP] send and receive counts.")
    if expert_tokens.shape[0] < indices.numel():
        raise ValueError("The reverse input has too few rows.")
    if nle > 1:
        if regroup.shape != (expert_tokens.shape[0],):
            raise ValueError("The regroup indices must cover the full capacity.")
        source_major = torch.empty_like(expert_tokens)
        source_major[regroup.long()] = expert_tokens
        expert_tokens = source_major
    return expert_tokens.new_zeros(indices.numel(), expert_tokens.shape[1]).index_copy(
        0, indices.long(), expert_tokens[: indices.numel()]
    )


def _matrix(rows, offset=0, hidden=_HIDDEN, dtype=torch.float32):
    return torch.arange(rows * hidden, dtype=dtype).reshape(rows, hidden) + offset


def _rank_rows(ids, nle=1):
    # Python buckets form an oracle independent of the adapter's tensor operations.
    # Loopback order is local expert, then destination rank, then token.
    return [
        (token, peer * nle + local)
        for local in range(nle)
        for peer in range(_EP_SIZE)
        for token, experts in enumerate(ids.tolist())
        if peer * nle + local in experts
    ]


def _metadata_reference(ids, gates, rows, nle=1):
    indices = torch.full((len(rows), ids.shape[1]), -1, dtype=ids.dtype)
    weights = torch.zeros((len(rows), ids.shape[1]), dtype=gates.dtype)
    for slot, (token, expert) in enumerate(rows):
        source_column = ids[token].tolist().index(expert)
        indices[slot, 0] = expert % nle
        weights[slot, 0] = gates[token, source_column]
    return weights, indices


def _restore_reference(expert_tokens, rows, num_tokens):
    result = expert_tokens.new_zeros(num_tokens, expert_tokens.shape[1])
    for slot, (token, _peer) in enumerate(rows):
        result[token] = result[token] + expert_tokens[slot]
    return result


class _DummyTokenSwitchModel(torch.nn.Module):
    """Exercise routing, dispatch, and combine within one model forward."""

    def __init__(self, switch):
        super().__init__()
        self.switch = switch

    def forward(self, tokens, topk_idx, topk_weights):
        routing = self.switch.create_routing(topk_idx)
        capacity = self.switch._max_recv_tokens_per_rank
        received = tokens.new_zeros((capacity, tokens.shape[1]))
        received_weights = topk_weights.new_zeros((capacity, topk_idx.shape[1]))
        received_ids = topk_idx.new_zeros((capacity, topk_idx.shape[1]))
        self.switch.dispatch(
            routing,
            tokens,
            topk_weights,
            out=(received, received_weights, received_ids),
        )
        weighted = received * received_weights[:, :1]
        combined = torch.zeros_like(tokens)
        self.switch.combine(routing, weighted, out=combined)
        return combined, received, received_weights


class TestTokenSwitchNeuron(unittest.TestCase):
    def setUp(self):
        self.pg = MagicMock()
        self.pg.group_name = "token_switch_cpu"
        for patcher in (
            patch.object(token_switch, "build_packed_source_indices", _packed_indices),
            patch.object(token_switch, "_permute_a2av_kernel", _permute),
            patch.object(token_switch, "_unpermute_a2av_kernel", _unpermute),
            patch.object(api, "_resolve_lnc_grid", return_value=(2,)),
            patch.object(dist, "get_world_size", return_value=_EP_SIZE),
            patch.object(dist, "get_process_group_ranks", return_value=list(range(_EP_SIZE))),
            patch.dict(mesh_registry._MESH_REGISTRY, {self.pg.group_name: _RANKS}, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.switch = self._switch()

    def _switch(self, max_source=8, capacity=_CAPACITY, max_bytes=128):
        return TokenSwitchNeuron(self.pg, _EP_SIZE, max_source, capacity, max_bytes)

    def test_signature_parity_and_public_autograd(self):
        for method in ("__init__", "create_routing", "dispatch", "combine"):
            with self.subTest(method=method):
                actual = inspect.signature(getattr(TokenSwitchNeuron, method))
                expected = inspect.signature(getattr(TokenSwitchNCCL, method))
                expected_parameters = [
                    (p.name, p.kind, p.default)
                    for p in expected.parameters.values()
                    if method != "create_routing" or p.name != "layout"
                ]
                if method == "create_routing":
                    expected_parameters.append(("layout", inspect.Parameter.KEYWORD_ONLY, "flat"))
                self.assertEqual(
                    [(p.name, p.kind, p.default) for p in actual.parameters.values()],
                    expected_parameters,
                )
        self.assertIsNot(TokenSwitchNeuron.dispatch, TokenSwitch.dispatch)
        self.assertIs(TokenSwitchNeuron.combine, TokenSwitch.combine)
        self.assertIsInstance(self.switch, TokenSwitch)
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        self.assertIsInstance(routing, Routing)
        self.assertIs(routing.topk_idx, ids)
        tokens = _matrix(1, 2).requires_grad_()
        received, _, _ = self.switch.dispatch(routing, tokens, torch.ones(1, 2), _CAPACITY)
        self.assertEqual(type(received.grad_fn).__name__, "_NeuronDispatchBackward")
        combined = self.switch.combine(routing, received[:2])
        self.assertEqual(type(combined.grad_fn).__name__, "_CombineAutogradBackward")

    def test_create_routing_defers_kernels_and_counts_until_dispatch(self):
        ids = torch.tensor([[1, 2, 0], [1, 3, 4], [5, 0, 6]], dtype=torch.int64)
        counts = torch.full((5,), -77, dtype=torch.int32)
        with (
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as raw,
            patch.object(
                token_switch, "build_packed_source_indices", wraps=_packed_indices
            ) as build,
        ):
            routing = self.switch.create_routing(ids, counts)
            raw.assert_not_called()
            build.assert_not_called()
        self.assertIs(routing.topk_idx, ids)
        torch.testing.assert_close(counts, torch.full((5,), -77, dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "before dispatch"):
            routing.handle.get_num_recv_tokens()
        self.switch.dispatch(routing, _matrix(3), torch.ones(3, 3), _CAPACITY)
        torch.testing.assert_close(counts, torch.tensor([9, -77, -77, -77, -77], dtype=torch.int32))
        self.assertEqual(routing.handle.get_num_recv_tokens(), 9)
        self.assertEqual(int(counts[:1].sum()), 9)
        self.assertEqual(routing.handle.receive.recv_counts.dtype, torch.int32)

    def test_create_routing_fixed_shape_values_reuse_compiled_graph(self):
        graphs = []

        def backend(graph, _example_inputs):
            graphs.append(graph)
            return graph.forward

        def retain_ids(topk_idx):
            return self.switch.create_routing(topk_idx).topk_idx + 1

        compiled = torch.compile(retain_ids, backend=backend, fullgraph=True, dynamic=False)
        first = torch.tensor([[1, 0], [2, 3]], dtype=torch.int64)
        second = torch.tensor([[5, 4], [6, 7]], dtype=torch.int64)
        torch.testing.assert_close(compiled(first), first + 1)
        torch.testing.assert_close(compiled(second), second + 1)
        self.assertEqual(len(graphs), 1)

    def test_dummy_model_same_receive_shape_reuses_compiled_segments(self):
        model = _DummyTokenSwitchModel(self.switch)
        tokens = _matrix(2, 1)
        weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
        first = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        second = torch.tensor([[5, 0], [3, 1]], dtype=torch.int64)

        def check_outputs(result, ids):
            combined, received, received_weights = result
            rows = _rank_rows(ids)
            expected_weights, _ = _metadata_reference(ids, weights, rows)
            torch.testing.assert_close(combined, tokens)
            torch.testing.assert_close(
                received[: len(rows)], torch.stack([tokens[token] for token, _peer in rows])
            )
            torch.testing.assert_close(received_weights[: len(rows)], expected_weights)

        for ids in (first, second):
            check_outputs(model(tokens, ids, weights), ids)

        graphs = []

        def backend(graph, _example_inputs):
            graphs.append(graph)
            return graph.forward

        compiled = torch.compile(model, backend=backend, fullgraph=False, dynamic=False)
        check_outputs(compiled(tokens, first, weights), first)
        first_graph_count = len(graphs)
        self.assertGreater(first_graph_count, 0)
        check_outputs(compiled(tokens, second, weights), second)
        self.assertEqual(len(graphs), first_graph_count)

    def test_local_metadata_selects_matching_weights(self):
        ids = torch.tensor([[5, 3, 4], [1, 2, 0], [7, 0, 6]], dtype=torch.int64)
        gates = torch.tensor([[0.2, 0.3, 0.5], [0.7, 9.0, 0.1], [6.0, 0.0, 5.0]])
        rows = _rank_rows(ids)
        routing = self.switch.create_routing(ids)
        tokens = _matrix(3, 1)
        received, weights, indices = self.switch.dispatch(routing, tokens, gates, _CAPACITY)
        expected_weights, expected_indices = _metadata_reference(ids, gates, rows)
        torch.testing.assert_close(
            received[: len(rows)], torch.stack([tokens[token] for token, _peer in rows])
        )
        torch.testing.assert_close(indices[: len(rows)], expected_indices)
        torch.testing.assert_close(weights[: len(rows)], expected_weights, rtol=0, atol=0)
        self.assertEqual(received.shape, (_CAPACITY, _HIDDEN))
        self.assertEqual(weights.shape, (_CAPACITY, 3))
        self.assertEqual(indices.shape, (_CAPACITY, 3))
        self.assertEqual(indices.dtype, ids.dtype)
        self.assertEqual(routing.handle.get_num_recv_tokens(), 9)

    def test_dispatch_padding_has_no_valid_expert_ids(self):
        for index_dtype in (torch.int32, torch.int64):
            for k in (1, 2, 3, 4):
                with self.subTest(index_dtype=index_dtype, k=k):
                    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=index_dtype)[:, :k]
                    ids = ids.contiguous()
                    tokens = _matrix(2, 1)
                    gates = torch.full((2, k), 1.0 / k)
                    routing = self.switch.create_routing(ids)
                    with patch.object(
                        token_switch, "_permute_a2av_kernel", wraps=_permute
                    ) as permute:
                        received, weights, indices = self.switch.dispatch(
                            routing, tokens, gates, _CAPACITY
                        )
                    # The A2AV kernels need an even weight width for any K.
                    self.assertEqual(permute.call_args_list[1].args[0].shape[1], 2)
                    rows = _rank_rows(ids)
                    expected_weights, expected_indices = _metadata_reference(ids, gates, rows)
                    num_recv = len(rows)
                    torch.testing.assert_close(indices[:num_recv], expected_indices)
                    torch.testing.assert_close(weights[:num_recv], expected_weights)
                    torch.testing.assert_close(
                        indices[num_recv:], torch.full_like(indices[num_recv:], -1)
                    )
                    torch.testing.assert_close(
                        weights[num_recv:], torch.zeros_like(weights[num_recv:])
                    )
                    torch.testing.assert_close(
                        received[num_recv:], torch.zeros_like(received[num_recv:])
                    )
                    self.assertEqual(int((indices >= 0).sum()), num_recv)
                    combined = self.switch.combine(routing, received * weights[:, :1])
                    torch.testing.assert_close(combined, tokens)

    def test_empty_routing_fails_before_routing_or_communication(self):
        counts = torch.full((1,), -77, dtype=torch.int32)
        with (
            patch.object(
                token_switch, "build_packed_source_indices", wraps=_packed_indices
            ) as build,
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as dispatch,
            patch.object(token_switch, "_unpermute_a2av_kernel", wraps=_unpermute) as combine,
        ):
            for index_dtype in (torch.int32, torch.int64):
                for k in (1, 2):
                    with (
                        self.subTest(index_dtype=index_dtype, k=k),
                        self.assertRaisesRegex(ValueError, "T >= 1 and K >= 1"),
                    ):
                        self.switch.create_routing(torch.empty((0, k), dtype=index_dtype), counts)
            build.assert_not_called()
            dispatch.assert_not_called()
            combine.assert_not_called()
        torch.testing.assert_close(counts, torch.tensor([-77], dtype=torch.int32))

    def test_topk_dispatch_nonuniform_gradients(self):
        ids = torch.tensor([[5, 3, 4], [0, 1, 6], [7, 2, 5]], dtype=torch.int64)
        rows = _rank_rows(ids)
        routing = self.switch.create_routing(ids)
        tokens = _matrix(3, 2).requires_grad_()
        received, _, _ = self.switch.dispatch(
            routing, tokens, torch.ones_like(ids, dtype=torch.float32), _CAPACITY
        )
        self.assertEqual(routing.handle.get_num_recv_tokens(), len(rows))
        grad = _matrix(_CAPACITY, 7)
        # Gates that do not require grad add no weight-gradient collective to the backward.
        with patch.object(token_switch, "_unpermute_a2av_kernel", wraps=_unpermute) as raw:
            received.backward(grad)
        raw.assert_called_once()
        torch.testing.assert_close(tokens.grad, _restore_reference(grad, rows, 3), rtol=0, atol=0)

    def test_dense_routing_is_a_full_permutation_with_exact_peer_counts(self):
        ids = torch.tensor([[5, 3, 4], [0, 1, 6], [7, 2, 5]], dtype=torch.int64)
        rows = _rank_rows(ids)
        routing = self.switch.create_routing(ids)
        self.switch.dispatch(routing, _matrix(3), torch.ones(3, 3), _CAPACITY)
        state = routing.handle
        source = state.source
        self.assertEqual(source.token_rows.numel(), len(rows))
        torch.testing.assert_close(
            torch.sort(source.packed_source_indices.long()).values, torch.arange(len(rows))
        )
        packed_tokens = source.token_rows[source.packed_source_indices.long()]
        torch.testing.assert_close(packed_tokens, torch.tensor([token for token, _peer in rows]))
        expected_counts = torch.tensor(
            [
                [
                    sum(peer == destination for _token, peer in rows)
                    for destination in range(_EP_SIZE)
                ]
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(source.send_counts, expected_counts.view(_EP_SIZE, 1))
        torch.testing.assert_close(state.receive.recv_counts, expected_counts.view(_EP_SIZE, 1))

    def test_local_weighted_expert_reduction_preserves_token_gradient_contract(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
        gates = torch.tensor([[0.25, 0.75], [1.0, 0.0]], requires_grad=True)
        tokens = _matrix(2, 1).requires_grad_()
        routing = self.switch.create_routing(ids)
        received, weights, _ = self.switch.dispatch(routing, tokens, gates, _CAPACITY)
        rows = _rank_rows(ids)
        expert_factors = torch.tensor([peer + 2 for _, peer in rows]).unsqueeze(1)
        scales = weights[: len(rows), :].sum(1, keepdim=True) * expert_factors
        combined = self.switch.combine(routing, received[: len(rows)] * scales)
        expected_scales = torch.tensor([[2.25], [2.0]])
        torch.testing.assert_close(combined, tokens.detach() * expected_scales)
        grad = _matrix(2, 5)
        combined.backward(grad)
        torch.testing.assert_close(tokens.grad, grad * expected_scales)
        # A gate scales its expert's row by the expert factor (expert ID + 2 with NLE=1).
        token_dots = (grad * tokens.detach()).sum(1, keepdim=True)
        torch.testing.assert_close(gates.grad, token_dots * (ids + 2))

    def test_combine_values_and_nonuniform_gradients_for_slices_and_capacity(self):
        ids = torch.tensor([[5, 3, 4], [1, 0, 7], [6, 7, 2]], dtype=torch.int64)
        rows = _rank_rows(ids)
        routing = self.switch.create_routing(ids)
        self.switch.dispatch(routing, _matrix(3), torch.ones(3, 3), _CAPACITY)
        for size in (len(rows), _CAPACITY):
            with self.subTest(size=size):
                expert = _matrix(size, 17).requires_grad_()
                combined = self.switch.combine(routing, expert)
                torch.testing.assert_close(
                    combined, _restore_reference(expert.detach(), rows, 3), rtol=0, atol=0
                )
                grad = _matrix(3, 4)
                combined.backward(grad)
                expected = torch.zeros_like(expert)
                for slot, (token, _peer) in enumerate(rows):
                    expected[slot] = grad[token]
                torch.testing.assert_close(expert.grad, expected, rtol=0, atol=0)

    def test_weight_gradient_payload_has_even_width_for_every_top_k(self):
        for k in (1, 2, 3, 4):
            with self.subTest(k=k):
                ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])[:, :k].contiguous()
                gates = (torch.arange(2 * k, dtype=torch.float32).view(2, k) + 1).requires_grad_()
                routing = self.switch.create_routing(ids)
                _, weights, _ = self.switch.dispatch(routing, _matrix(2), gates, _CAPACITY)
                with patch.object(token_switch, "_unpermute_a2av_kernel", wraps=_unpermute) as raw:
                    weights.square().sum().backward()
                # The A2AV kernels need an even weight width for any K.
                self.assertEqual(raw.call_args_list[-1].args[0].shape[1], 2)
                torch.testing.assert_close(gates.grad, 2 * gates.detach())

    def test_gate_weights_receive_gradient_only_from_received_weights(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        for metadata_only in (False, True):
            with self.subTest(metadata_only=metadata_only):
                tokens = _matrix(2, 1).requires_grad_()
                gates = torch.tensor([[0.25, 0.75], [1.0, 4.0]], requires_grad=True)
                received, weights, _ = self.switch.dispatch(routing, tokens, gates, _CAPACITY)
                loss = weights.square().sum()
                if not metadata_only:
                    loss = loss + received.sum()
                loss.backward()
                # Each gate is received once, in column 0 of its row.
                torch.testing.assert_close(gates.grad, 2 * gates.detach())
                expected = (
                    torch.zeros_like(tokens)
                    if metadata_only
                    else _restore_reference(torch.ones_like(received), _rank_rows(ids), 2)
                )
                torch.testing.assert_close(tokens.grad, expected)

    def test_weight_precision_and_public_index_dtype(self):
        for index_dtype in (torch.int32, torch.int64):
            with self.subTest(index_dtype=index_dtype):
                ids = torch.tensor([[1, 0]], dtype=index_dtype)
                gates = torch.tensor([[0.1234567, 0.7654321]], dtype=torch.float32)
                routing = self.switch.create_routing(ids)
                received, weights, indices = self.switch.dispatch(
                    routing, _matrix(1, 1, dtype=torch.bfloat16), gates, _CAPACITY
                )
                self.assertEqual(received.dtype, torch.bfloat16)
                self.assertEqual(weights.dtype, torch.float32)
                self.assertEqual(indices.dtype, index_dtype)
                torch.testing.assert_close(weights[:2, 0], gates[0].flip(0), rtol=0, atol=0)
                torch.testing.assert_close(weights[:2, 1], torch.zeros(2), rtol=0, atol=0)
                torch.testing.assert_close(
                    indices[:2], torch.tensor([[0, -1], [0, -1]], dtype=index_dtype)
                )

    def test_repeated_dispatch_refreshes_metadata_and_preserves_reverse_backward(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
        counts = torch.full((4,), -91, dtype=torch.int32)
        routing = self.switch.create_routing(ids, counts)
        torch.testing.assert_close(counts, torch.full((4,), -91, dtype=torch.int32))
        rows = _rank_rows(ids)
        forwards = []
        for round_index in range(3):
            previous_source = routing.handle.source
            previous_receive = routing.handle.receive
            counts[:1].fill_(-91)
            tokens = _matrix(2, round_index + 1).requires_grad_()
            gates = torch.tensor([[0.25, 0.75], [1.0, 9.0]]) + round_index
            received, weights, _ = self.switch.dispatch(routing, tokens, gates, _CAPACITY)
            if previous_source is not None:
                self.assertIs(routing.handle.source, previous_source)
                self.assertIs(routing.handle.receive, previous_receive)
            self.assertEqual(int(counts[0]), len(rows))
            expected_weights, _ = _metadata_reference(ids, gates, rows)
            torch.testing.assert_close(weights[: len(rows)], expected_weights)
            expert = received[: len(rows)] * _matrix(len(rows), round_index + 2)
            forwards.append((tokens, self.switch.combine(routing, expert), round_index))
        snapshot = counts.clone()
        recv_snapshot = routing.handle.receive.recv_counts.clone()
        grad = _matrix(2, 5)
        for tokens, combined, round_index in reversed(forwards):
            combined.backward(grad)
            expected_grad = _restore_reference(
                torch.stack(
                    [
                        grad[token] * _matrix(len(rows), round_index + 2)[slot]
                        for slot, (token, _peer) in enumerate(rows)
                    ]
                ),
                rows,
                2,
            )
            torch.testing.assert_close(tokens.grad, expected_grad, rtol=0, atol=0)
            torch.testing.assert_close(routing.handle.receive.recv_counts, recv_snapshot)
            torch.testing.assert_close(counts, snapshot)

    def test_failed_redispatch_keeps_previous_metadata(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
        counts = torch.zeros(1, dtype=torch.int32)
        routing = self.switch.create_routing(ids, counts)
        tokens = _matrix(2)
        gates = torch.ones(2, 2)
        self.switch.dispatch(routing, tokens, gates, _CAPACITY)
        source = routing.handle.source
        receive = routing.handle.receive
        source_snapshot = (
            source.token_rows.clone(),
            source.packed_source_indices.clone(),
            source.send_counts.clone(),
        )
        receive_snapshot = receive.recv_counts.clone()
        counts[:1].fill_(-1)
        calls = 0

        def fail_second_kernel(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("weight transport failed")
            return _permute(*args)

        with (
            patch.object(token_switch, "_permute_a2av_kernel", side_effect=fail_second_kernel),
            self.assertRaisesRegex(RuntimeError, "weight transport failed"),
        ):
            self.switch.dispatch(routing, tokens, gates, _CAPACITY)
        self.assertIs(routing.handle.source, source)
        self.assertIs(routing.handle.receive, receive)
        for actual, expected in zip(
            (source.token_rows, source.packed_source_indices, source.send_counts),
            source_snapshot,
            strict=False,
        ):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(receive.recv_counts, receive_snapshot)
        self.assertEqual(counts.item(), -1)

    def test_two_outstanding_routings_have_independent_metadata(self):
        forwards = []
        patterns = ([[1, 0], [0, 2]], [[1, 3], [2, 4]])
        for index, pattern in enumerate(patterns):
            ids = torch.tensor(pattern, dtype=torch.int64)
            counts = torch.full((2,), -1, dtype=torch.int32)
            routing = self.switch.create_routing(ids, counts)
            tokens = _matrix(2, index + 2).requires_grad_()
            received, _, _ = self.switch.dispatch(routing, tokens, torch.ones(2, 2), _CAPACITY)
            combined = self.switch.combine(routing, received * _matrix(_CAPACITY, 3))
            forwards.append((routing, counts, counts.clone(), tokens, combined, _rank_rows(ids)))
        self.assertIsNot(forwards[0][0].handle, forwards[1][0].handle)
        self.assertIsNot(
            forwards[0][0].handle.receive.recv_counts,
            forwards[1][0].handle.receive.recv_counts,
        )
        for routing, counts, snapshot, tokens, combined, rows in reversed(forwards):
            grad = _matrix(2, 5)
            packed_grad = torch.zeros(_CAPACITY, _HIDDEN)
            for slot, (token, _peer) in enumerate(rows):
                packed_grad[slot] = grad[token] * _matrix(_CAPACITY, 3)[slot]
            combined.backward(grad)
            torch.testing.assert_close(tokens.grad, _restore_reference(packed_grad, rows, 2))
            self.assertEqual(routing.handle.get_num_recv_tokens(), len(rows))
            torch.testing.assert_close(counts, snapshot)

    def test_source_capacity_counts_tokens_not_rank_assignments(self):
        switch = self._switch(max_source=2)
        ids = torch.tensor([[0, 2, 7], [1, 3, 6]], dtype=torch.int64)
        routing = switch.create_routing(ids)
        tokens = _matrix(2, 1)
        received, _, _ = switch.dispatch(routing, tokens, torch.ones(2, 3), _CAPACITY)
        torch.testing.assert_close(switch.combine(routing, received), tokens * 3)
        with self.assertRaises(ValueError):
            switch.create_routing(torch.tensor([[0], [1], [2]], dtype=torch.int64))

    def test_supported_token_and_gate_dtypes_preserve_payloads(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        for token_dtype in (torch.bfloat16, torch.float16, torch.float32, torch.int32):
            for gate_dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(token_dtype=token_dtype, gate_dtype=gate_dtype):
                    tokens = _matrix(1, 1, dtype=token_dtype)
                    gates = torch.tensor([[0.25, 0.75]], dtype=gate_dtype)
                    received, weights, _ = self.switch.dispatch(routing, tokens, gates, _CAPACITY)
                    self.assertEqual(received.dtype, token_dtype)
                    self.assertEqual(weights.dtype, gate_dtype)
                    torch.testing.assert_close(received[:2], tokens.expand(2, -1), rtol=0, atol=0)
                    torch.testing.assert_close(weights[:2, 0], gates[0].flip(0), rtol=0, atol=0)
                    torch.testing.assert_close(
                        weights[:2, 1], torch.zeros(2, dtype=gate_dtype), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        self.switch.combine(routing, received), tokens * 2, rtol=0, atol=0
                    )

    def test_unsupported_payload_dtypes_fail_before_communication(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        with (
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as dispatch,
            patch.object(token_switch, "_unpermute_a2av_kernel", wraps=_unpermute) as combine,
        ):
            for dtype in (torch.int64, torch.float64, torch.bool, torch.uint8):
                with self.subTest(token_dtype=dtype):
                    with self.assertRaisesRegex(ValueError, "Packed token payloads require"):
                        self.switch.dispatch(
                            routing, _matrix(1).to(dtype), torch.ones(1, 2), _CAPACITY
                        )
                    with self.assertRaisesRegex(ValueError, "Packed token payloads require"):
                        self.switch.combine(routing, _matrix(_CAPACITY).to(dtype))
            for dtype in (torch.float64, torch.int32):
                with (
                    self.subTest(gate_dtype=dtype),
                    self.assertRaisesRegex(ValueError, "topk_weights must be contiguous"),
                ):
                    self.switch.dispatch(
                        routing, _matrix(1), torch.ones(1, 2, dtype=dtype), _CAPACITY
                    )
            dispatch.assert_not_called()
            combine.assert_not_called()

    def test_out_buffers_preserve_identity_without_autograd(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        tokens = _matrix(2, 2).requires_grad_()
        out = (
            torch.full((_CAPACITY, _HIDDEN), -99.0),
            torch.full((_CAPACITY, 2), -99.0),
            torch.full((_CAPACITY, 2), -99, dtype=torch.int64),
        )
        self.assertIs(self.switch.dispatch(routing, tokens, torch.ones(2, 2), out=out), out)
        for buffer in out:
            self.assertIsNone(buffer.grad_fn)
            self.assertFalse(buffer.requires_grad)
        expert = _matrix(4, 9).requires_grad_()
        combined = torch.full((2, _HIDDEN), -99.0)
        self.assertIs(self.switch.combine(routing, expert, out=combined), combined)
        self.assertIsNone(combined.grad_fn)
        torch.testing.assert_close(
            combined, _restore_reference(expert.detach(), _rank_rows(ids), 2)
        )
        with self.assertRaisesRegex(ValueError, "max_recv_tokens"):
            self.switch.dispatch(routing, tokens, torch.ones(2, 2))

    def test_payload_capacity_and_shape_errors_precede_raw_dispatch(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        with patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as raw:
            for tokens, gates, capacity in (
                (_matrix(2), torch.ones(1, 2), _CAPACITY),
                (_matrix(1), torch.ones(1, 1), _CAPACITY),
                (_matrix(1, hidden=33), torch.ones(1, 2), _CAPACITY),
                (_matrix(1), torch.ones(1, 2), 0),
            ):
                with self.subTest(shape=tokens.shape), self.assertRaises(ValueError):
                    self.switch.dispatch(routing, tokens, gates, capacity)
            raw.assert_not_called()
        self.switch.dispatch(routing, _matrix(1), torch.ones(1, 2), _CAPACITY)

    def test_noncontiguous_layouts_fail_before_communication(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        strided_ids = torch.tensor([[1, 9, 0, 9]], dtype=torch.int64)[:, ::2]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.switch.create_routing(strided_ids)
        routing = self.switch.create_routing(ids)
        strided_tokens = torch.arange(6, dtype=torch.float32).reshape(1, 6)[:, ::2]
        strided_weights = torch.ones(1, 4)[:, ::2]
        with patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as raw:
            for tokens, weights in (
                (strided_tokens, torch.ones(1, 2)),
                (_matrix(1), strided_weights),
            ):
                with (
                    self.subTest(shape=tokens.shape),
                    self.assertRaisesRegex(ValueError, "contiguous"),
                ):
                    self.switch.dispatch(routing, tokens, weights, _CAPACITY)
            raw.assert_not_called()

    def test_dispatch_rejects_other_capacities_before_routing_or_communication(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        counts = torch.full((1,), -77, dtype=torch.int32)
        routing = self.switch.create_routing(ids, counts)
        tokens = _matrix(1).requires_grad_()
        weights = torch.ones(1, 2)
        with (
            patch.object(
                token_switch, "build_packed_source_indices", wraps=_packed_indices
            ) as build,
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as dispatch,
            patch.object(token_switch, "_unpermute_a2av_kernel", wraps=_unpermute) as combine,
        ):
            for capacity in (0, 1, _CAPACITY - 1, _CAPACITY + 1):
                with (
                    self.subTest(capacity=capacity, out=False),
                    self.assertRaisesRegex(ValueError, "must equal max_recv_tokens_per_rank"),
                ):
                    self.switch.dispatch(routing, tokens, weights, capacity)
                out = (
                    tokens.new_full((capacity, _HIDDEN), -99),
                    weights.new_full((capacity, 2), -99),
                    ids.new_full((capacity, 2), -99),
                )
                with self.subTest(capacity=capacity, out=True):
                    with self.assertRaisesRegex(ValueError, "must equal max_recv_tokens_per_rank"):
                        self.switch.dispatch(routing, tokens, weights, out=out)
                    for buffer in out:
                        torch.testing.assert_close(buffer, torch.full_like(buffer, -99))
            build.assert_not_called()
            dispatch.assert_not_called()
            combine.assert_not_called()
        self.assertIsNone(routing.handle.source)
        self.assertIsNone(routing.handle.receive)
        torch.testing.assert_close(counts, torch.tensor([-77], dtype=torch.int32))
        received, _, _ = self.switch.dispatch(routing, tokens, weights, _CAPACITY)
        self.assertEqual(received.shape, (_CAPACITY, _HIDDEN))

    def test_invalid_routing_count_buffers_and_foreign_owners_fail(self):
        with self.assertRaises(ValueError):
            self.switch.create_routing(torch.tensor([0], dtype=torch.int64))
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        for counts in (
            torch.empty(0, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(1, 2, dtype=torch.int32),
        ):
            with self.subTest(shape=counts.shape), self.assertRaises(ValueError):
                self.switch.create_routing(ids, counts)
        for routing in (
            Routing(handle=object(), topk_idx=ids),
            self._switch().create_routing(ids),
        ):
            with self.assertRaises(ValueError):
                self.switch.dispatch(routing, _matrix(1), torch.ones(1, 2), _CAPACITY)
            with self.assertRaises(ValueError):
                self.switch.combine(routing, _matrix(_CAPACITY))

    def test_flat_layout_and_capacity_contract(self):
        self.assertEqual(self.switch.max_recv_tokens_per_rank, _CAPACITY)
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        with (
            patch.object(
                token_switch, "build_packed_source_indices", wraps=_packed_indices
            ) as build,
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as dispatch,
        ):
            with self.assertRaisesRegex(ValueError, "layout='flat'"):
                self.switch.create_routing(ids, layout="expert_major")
            build.assert_not_called()
            dispatch.assert_not_called()
        routing = self.switch.create_routing(ids, layout="flat")
        self.assertEqual(getattr(routing, "layout", "flat"), "flat")
        if "layout" in inspect.signature(Routing).parameters:
            invalid = Routing(handle=routing.handle, topk_idx=ids, layout="expert_major")
            with self.assertRaisesRegex(ValueError, "layout='flat'"):
                self.switch.dispatch(invalid, _matrix(1), torch.ones(1, 2), _CAPACITY)

    def test_dispatch_requires_metadata_output_buffers(self):
        ids = torch.tensor([[1, 0]], dtype=torch.int64)
        routing = self.switch.create_routing(ids)
        out = torch.full((_CAPACITY, _HIDDEN), -99.0)
        with (
            patch.object(token_switch, "_permute_a2av_kernel", wraps=_permute) as dispatch,
            self.assertRaisesRegex(ValueError, "Dispatch output buffers"),
        ):
            self.switch.dispatch(routing, _matrix(1), torch.ones(1, 2), out=(out, None, None))
        dispatch.assert_not_called()
        torch.testing.assert_close(out, torch.full_like(out, -99.0))

    def test_alloc_dispatch_outputs_match_flat_dispatch_contract(self):
        ids = torch.tensor([[1, 0], [0, 2]], dtype=torch.int32)
        routing = self.switch.create_routing(ids)
        tokens = _matrix(2, dtype=torch.bfloat16)
        gates = torch.ones(2, 2, dtype=torch.float16)
        out = self.switch._alloc_dispatch_outputs(routing, tokens, gates, _CAPACITY, _HIDDEN, 2)
        for buffer, dtype, width in (
            (out[0], torch.bfloat16, _HIDDEN),
            (out[1], torch.float16, 2),
            (out[2], torch.int32, 2),
        ):
            self.assertEqual(buffer.shape, (_CAPACITY, width))
            self.assertEqual(buffer.dtype, dtype)
            self.assertTrue(buffer.is_contiguous())
            self.assertFalse(buffer.any())
        self.assertIs(self.switch.dispatch(routing, tokens, gates, out=out), out)

    def test_multiple_local_experts_dispatch_and_combine(self):
        generator = torch.Generator().manual_seed(0)
        # NLE=32 gives EP * NLE = 256 global experts, above the 128-peer routing limit.
        for nle in (2, 4, 32):
            with self.subTest(nle=nle):
                switch = TokenSwitchNeuron(self.pg, _EP_SIZE * nle, 8, _CAPACITY, 128)
                ids = torch.stack(
                    [torch.randperm(_EP_SIZE * nle, generator=generator)[:3] for _ in range(6)]
                )
                gates = torch.rand(6, 3, generator=generator)
                counts = torch.full((nle + 1,), -5, dtype=torch.int32)
                routing = switch.create_routing(ids, counts)
                tokens = _matrix(6, 1).requires_grad_()
                received, weights, indices = switch.dispatch(routing, tokens, gates, _CAPACITY)
                rows = _rank_rows(ids, nle)
                num_recv = len(rows)
                expected_weights, expected_indices = _metadata_reference(ids, gates, rows, nle)
                torch.testing.assert_close(
                    received[:num_recv], torch.stack([tokens[token] for token, _ in rows])
                )
                torch.testing.assert_close(weights[:num_recv], expected_weights)
                torch.testing.assert_close(indices[:num_recv], expected_indices)
                torch.testing.assert_close(
                    indices[num_recv:], torch.full_like(indices[num_recv:], -1)
                )
                expected_counts = [sum(e % nle == local for _, e in rows) for local in range(nle)]
                torch.testing.assert_close(
                    counts, torch.tensor([*expected_counts, -5], dtype=torch.int32)
                )
                self.assertEqual(routing.handle.get_num_recv_tokens(), num_recv)

                grad = _matrix(_CAPACITY, 7)
                received.backward(grad)
                torch.testing.assert_close(tokens.grad, _restore_reference(grad, rows, 6))
                expert = _matrix(num_recv, 17).requires_grad_()
                combined = switch.combine(routing, expert)
                torch.testing.assert_close(
                    combined, _restore_reference(expert.detach(), rows, 6), rtol=0, atol=0
                )
                combine_grad = _matrix(6, 4)
                combined.backward(combine_grad)
                torch.testing.assert_close(
                    expert.grad, torch.stack([combine_grad[token] for token, _ in rows])
                )

    def test_local_expert_count_must_divide_and_fit(self):
        for num_experts in (0, _EP_SIZE - 1, _EP_SIZE + 1, 129 * _EP_SIZE):
            with (
                self.subTest(num_experts=num_experts),
                self.assertRaisesRegex(ValueError, "1 to 128 local experts per rank"),
            ):
                TokenSwitchNeuron(self.pg, num_experts, 8, _CAPACITY, 128)
        TokenSwitchNeuron(self.pg, 128 * _EP_SIZE, 8, _CAPACITY, 128)
        switch = TokenSwitchNeuron(self.pg, 2 * _EP_SIZE, 8, _CAPACITY, 128)
        with self.assertRaisesRegex(ValueError, "count buffer"):
            switch.create_routing(
                torch.tensor([[1, 0]], dtype=torch.int64), torch.zeros(1, dtype=torch.int32)
            )


class TestPackedA2AVLNCContract(unittest.TestCase):
    def test_lnc2_grid(self):
        with patch.object(api, "_LNC", 2):
            self.assertEqual(api._resolve_lnc_grid(), (2,))
        with (
            patch.object(api, "_LNC", 1),
            self.assertRaisesRegex(RuntimeError, "NEURON_LOGICAL_NC_CONFIG=2"),
        ):
            api._resolve_lnc_grid()

    def test_replica_groups_require_complete_aligned_devices(self):
        api._validate_packed_ep_ranks([list(range(8)), list(range(8, 16))])
        for invalid in (
            [],
            [list(range(4))],
            [list(range(10))],
            [list(range(12))],
            [list(range(132))],
            [list(range(2, 10))],
            [[0, 1, 2, 3, 5, 6, 7, 8]],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                api._validate_packed_ep_ranks(invalid)

    def test_default_process_group_requires_no_mesh(self):
        pg = MagicMock()
        pg.group_name = "default_cpu"
        with (
            patch.object(api, "_resolve_lnc_grid", return_value=(2,)),
            patch.object(dist, "get_world_size", return_value=8),
            patch.object(dist, "get_process_group_ranks", return_value=list(range(8))),
            patch.dict(mesh_registry._MESH_REGISTRY, {}, clear=True),
        ):
            self.assertEqual(api.build_ep_replica_group_ranks(pg), [list(range(8))])

    def test_registered_groups_require_a_complete_world_partition(self):
        pg = MagicMock()
        pg.group_name = "subgroup_cpu"
        complete = [list(range(8)), list(range(8, 16))]
        with (
            patch.object(api, "_resolve_lnc_grid", return_value=(2,)),
            patch.object(dist, "get_world_size", return_value=16),
            patch.object(dist, "get_process_group_ranks", return_value=list(range(8))),
            patch.dict(mesh_registry._MESH_REGISTRY, {pg.group_name: complete}, clear=True),
        ):
            self.assertEqual(api.build_ep_replica_group_ranks(pg), complete)
            mesh_registry._MESH_REGISTRY[pg.group_name] = complete[:1]
            with self.assertRaisesRegex(ValueError, "every world rank"):
                api.build_ep_replica_group_ranks(pg)
            mesh_registry._MESH_REGISTRY.clear()
            with self.assertRaisesRegex(ValueError, "complete replica-group table"):
                api.build_ep_replica_group_ranks(pg)


if __name__ == "__main__":
    unittest.main()

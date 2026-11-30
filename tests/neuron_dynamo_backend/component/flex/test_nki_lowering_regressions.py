"""Regression tests that flex_attention keeps reaching the NKI kernel.

The ATen fallback returns the same forward numbers, so a numbers-only test stays
green through a lowering regression. It does not return the same gradients: the
pass legalizes the forward and the backward separately, so a forward-only
fallback pairs an NKI backward with an ATen forward. Assert the lowering.

A mask or score that captures a tensor goes to FlexAttentionLegalization, because the
NKI kernel does not take captured tensors. TestCapturedTensorDecomposition asserts that.
"""

import contextlib
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention, noop_mask

from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_legalization import (
    FlexAttentionLegalization,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_nki_lowering import (
    FlexAttentionNKILowering,
)

pytestmark = pytest.mark.usefixtures("disable_flex_attention_device_check")

_BATCH = 1
_HEADS = 4
_HEAD_DIM = 64
_PAD = 64


@contextlib.contextmanager
def nki_lowering(method="_legalize_flex_forward", pass_cls=FlexAttentionNKILowering):
    """Record what the named lowering of pass_cls returned for each flex_attention node."""
    results = []
    original = getattr(pass_cls, method)

    def record(self, graph, gm, node):
        lowered = original(self, graph, gm, node)
        results.append(lowered)
        return lowered

    with patch.object(pass_cls, method, record):
        yield results


@contextlib.contextmanager
def decomposition_and_nki(backward=False):
    """Record the forward, or the backward, results of the decomposition and the NKI pass."""
    method = "_legalize_flex_backward" if backward else "_legalize_flex_forward"
    with (
        nki_lowering(method, FlexAttentionLegalization) as decomposed,
        nki_lowering(method) as nki,
    ):
        yield decomposed, nki


# assert_close is per-element, so near-zero elements fall back to atol alone. The
# kernel matmuls in bfloat16 whatever the input dtype, putting the error near 8e-3.
_FWD_TOL = {"rtol": 2e-2, "atol": 1e-2}
_GRAD_TOL = {"rtol": 2e-2, "atol": 2e-2}


@contextlib.contextmanager
def static_tiles():
    """Record whether each flex_attention node got a tile classification for the NKI kernel."""
    results = []
    original = FlexAttentionNKILowering._maybe_build_tile_info

    def record(self, *args, **kwargs):
        tile_info = original(self, *args, **kwargs)
        results.append(tile_info is not None)
        return tile_info

    with patch.object(FlexAttentionNKILowering, "_maybe_build_tile_info", record):
        yield results


def assert_lowered_to_nki(results, what="forward"):
    assert results, f"the NKI {what} lowering never ran"
    assert all(results), f"NKI {what} lowering fell back to the ATen path: {results}"


def assert_decomposed(decomposed, nki, what="forward"):
    assert not any(nki), f"the NKI {what} lowering took a captured tensor: {nki}"
    assert decomposed, f"the {what} decomposition never ran"
    assert all(decomposed), f"the {what} decomposition did not take the call: {decomposed}"


def causal(b, h, q_idx, kv_idx):
    return kv_idx <= q_idx


def make_causal_left_padding(valid):
    """Causal, and the first _PAD key positions are padding. Captures a bool tensor."""

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & valid[b, kv_idx]

    return mask_mod


def batch_window(b, h, q_idx, kv_idx):
    """Causal for batch 0, a causal 64-key window for the other batches."""
    return (kv_idx <= q_idx) & ((b == 0) | (q_idx - kv_idx < 64))


def head_window(b, h, q_idx, kv_idx):
    """Causal for heads 0 and 1, a causal 64-key window for the other heads."""
    return (kv_idx <= q_idx) & ((h < 2) | (q_idx - kv_idx < 64))


def _reference(query, key, value, mask):
    """Dense attention in float32. flex_attention on CPU has no backward."""
    scores = query.float() @ key.float().transpose(-1, -2) / (query.shape[-1] ** 0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1).nan_to_num() @ value.float()


def _dense_mask(mask_mod, q_len, kv_len, device, q_start=0):
    """Evaluate mask_mod over the whole index grid for batch 0, head 0."""
    zero = torch.zeros((), dtype=torch.long, device=device)
    q_idx = torch.arange(q_start, q_start + q_len, device=device).view(q_len, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, kv_len)
    return mask_mod(zero, zero, q_idx, kv_idx)


def _dense_mask_per_batch_and_head(mask_mod, batch, heads, seq_len):
    """Evaluate mask_mod over the whole (b, h, q_idx, kv_idx) grid."""
    b = torch.arange(batch).view(batch, 1, 1, 1)
    h = torch.arange(heads).view(1, heads, 1, 1)
    q_idx = torch.arange(seq_len).view(1, 1, seq_len, 1)
    kv_idx = torch.arange(seq_len).view(1, 1, 1, seq_len)
    return mask_mod(b, h, q_idx, kv_idx).expand(batch, heads, seq_len, seq_len)


def _reference_in_q_blocks(query, key, value, mask_mod, q_block=1024):
    """_reference over blocks of query rows. A whole float32 score matrix is too large."""
    kv_len = key.shape[-2]
    blocks = []
    for q_start in range(0, query.shape[-2], q_block):
        q_rows = query[:, :, q_start : q_start + q_block]
        mask = _dense_mask(mask_mod, q_rows.shape[-2], kv_len, query.device, q_start)
        blocks.append(_reference(q_rows, key, value, mask))
    return torch.cat(blocks, dim=-2)


def _block_mask(mask_mod, seq_len, kv_block, device, heads=_HEADS):
    return create_block_mask(
        mask_mod,
        B=_BATCH,
        H=heads,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        BLOCK_SIZE=(128, kv_block),
        device=device,
    )


class TestNKILoweringRegressions:
    @pytest.mark.parametrize("kv_block", [128, 512])
    @pytest.mark.parametrize("seq_len", [512, 640, 768])
    def test_seq_len_not_multiple_of_large_tile_reaches_nki(self, seq_len, kv_block):
        """The forward must reach NKI whatever the seq_len to large-tile ratio.

        A large tile holds 4 * kv_block keys. (512, 128) divides evenly and is the
        control; the rest leave a partial last large tile.
        """
        torch.manual_seed(42)
        query = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
        key = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
        value = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)

        @torch.compile(backend="neuron")
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        with nki_lowering() as lowered, torch.no_grad():
            neuron_output = flex_attn_neuron(
                query.to("neuron"),
                key.to("neuron"),
                value.to("neuron"),
                _block_mask(causal, seq_len, kv_block, "neuron"),
            )

        assert_lowered_to_nki(lowered)
        expected = _reference(query, key, value, _dense_mask(causal, seq_len, seq_len, "cpu"))
        torch.testing.assert_close(neuron_output.cpu().float(), expected, **_FWD_TOL)

    def test_multi_section_seq_len_reaches_nki(self):
        """The forward must reach NKI when the kernel splits the keys into sections.

        Above _FLASH_ATTENTION_THRESHOLD the kernel cuts the keys into 8192-element
        sections. The short final section still iterates a whole section of k-tiles. The
        QK loop therefore needs the seqlen_k bound, not only the tile-index bound. One
        head keeps the dense block mask and the reference small.
        """
        seq_len = 12288
        heads = 1
        torch.manual_seed(42)
        query = torch.randn(_BATCH, heads, seq_len, _HEAD_DIM)
        key = torch.randn(_BATCH, heads, seq_len, _HEAD_DIM)
        value = torch.randn(_BATCH, heads, seq_len, _HEAD_DIM)

        @torch.compile(backend="neuron")
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        with nki_lowering() as lowered, torch.no_grad():
            neuron_output = flex_attn_neuron(
                query.to("neuron"),
                key.to("neuron"),
                value.to("neuron"),
                _block_mask(causal, seq_len, 512, "neuron", heads),
            )

        assert_lowered_to_nki(lowered)
        expected = _reference_in_q_blocks(query, key, value, causal)
        torch.testing.assert_close(neuron_output.cpu().float(), expected, **_FWD_TOL)

    def test_seq_len_not_multiple_of_large_tile_backward_matches_reference(self):
        """Gradients must be right at a seq_len the forward used to bail on."""
        seq_len = 640
        torch.manual_seed(42)
        inputs = [
            torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM, requires_grad=True) for _ in range(3)
        ]
        grad_out = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)

        expected = _reference(*inputs, _dense_mask(causal, seq_len, seq_len, "cpu"))
        expected.backward(grad_out)

        neuron_inputs = [t.detach().clone().to("neuron").requires_grad_(True) for t in inputs]

        @torch.compile(backend="neuron")
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        with (
            nki_lowering() as lowered_fwd,
            nki_lowering("_legalize_flex_backward") as lowered_bwd,
        ):
            neuron_output = flex_attn_neuron(
                *neuron_inputs, _block_mask(causal, seq_len, 128, "neuron")
            )
            neuron_output.backward(grad_out.to("neuron"))

        assert_lowered_to_nki(lowered_fwd)
        assert_lowered_to_nki(lowered_bwd, "backward")
        torch.testing.assert_close(
            neuron_output.detach().cpu().float(), expected.detach(), **_FWD_TOL
        )
        for neuron_t, cpu_t, name in zip(neuron_inputs, inputs, "qkv", strict=True):
            torch.testing.assert_close(
                neuron_t.grad.cpu().float(),
                cpu_t.grad.float(),
                **_GRAD_TOL,
                msg=lambda m, name=name: f"grad {name} mismatch\n{m}",
            )


class TestCapturedTensorDecomposition:
    @pytest.mark.parametrize("seq_len", [512, 640])
    def test_bool_capturing_mask_decomposes(self, seq_len):
        """A mask that captures a bool tensor goes to the decomposition and matches the reference.

        640 is not a multiple of the 128-key tile.
        """
        torch.manual_seed(42)
        query = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
        key = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
        value = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)

        def valid_for(device):
            valid = torch.ones(_BATCH, seq_len, dtype=torch.bool, device=device)
            valid[:, :_PAD] = False
            return valid

        @torch.compile(backend="neuron")
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        with decomposition_and_nki() as (decomposed, nki), torch.no_grad():
            neuron_output = flex_attn_neuron(
                query.to("neuron"),
                key.to("neuron"),
                value.to("neuron"),
                _block_mask(make_causal_left_padding(valid_for("neuron")), seq_len, 128, "neuron"),
            )

        assert_decomposed(decomposed, nki)

        neuron_output = neuron_output.cpu().float()
        expected = _reference(
            query,
            key,
            value,
            _dense_mask(make_causal_left_padding(valid_for("cpu")), seq_len, seq_len, "cpu"),
        )
        # Rows below _PAD attend to nothing, so only their finiteness is defined.
        assert torch.isfinite(neuron_output[:, :, :_PAD, :]).all()
        torch.testing.assert_close(
            neuron_output[:, :, _PAD:, :], expected[:, :, _PAD:, :], **_FWD_TOL
        )

    @staticmethod
    def _run_captured_document_mask(ids, backward):
        """Run a causal document mask over ``ids`` on Neuron. Returns the output and, with
        ``backward``, the q/k/v gradients, and the forward and backward lowering results.

        Each lowering result is a (decomposition results, NKI results) pair."""
        torch.manual_seed(42)
        seq_len = ids.shape[-1]
        inputs = [
            torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM).to("neuron").requires_grad_(backward)
            for _ in range(3)
        ]
        grad_out = torch.randn(_BATCH, _HEADS, seq_len, _HEAD_DIM)
        neuron_ids = ids.to("neuron")

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (neuron_ids[b, kv_idx] >= neuron_ids[b, q_idx] - 1)

        @torch.compile(backend="neuron", dynamic=False)
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        with (
            decomposition_and_nki() as lowered_fwd,
            decomposition_and_nki(backward=True) as lowered_bwd,
            torch.set_grad_enabled(backward),
        ):
            output = flex_attn_neuron(*inputs, _block_mask(mask_mod, seq_len, 128, "neuron"))
            if backward:
                output.backward(grad_out.to("neuron"))

        results = [output.detach().cpu()] + ([t.grad.cpu() for t in inputs] if backward else [])
        return results, lowered_fwd, lowered_bwd

    @pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
    def test_int64_capture_decomposes_and_matches_int32_capture(self, backward):
        """A mask_mod capture of int64 document ids goes to the decomposition, forward and backward.

        Index tensors from arange or cumsum are int64. The same ids captured as int32 give
        the same mask, so the results must match exactly.
        """
        document_ids = (torch.arange(1024) * 3 // 1024).expand(_BATCH, -1).contiguous()
        assert document_ids.dtype == torch.int64

        runs = {}
        for ids in (document_ids.int(), document_ids):
            results, lowered_fwd, lowered_bwd = self._run_captured_document_mask(ids, backward)
            assert_decomposed(*lowered_fwd)
            if backward:
                assert_decomposed(*lowered_bwd, "backward")
            runs[ids.dtype] = results
        names = ["out", "dq", "dk", "dv"][: len(runs[torch.int64])]
        for name, a, e in zip(names, runs[torch.int64], runs[torch.int32], strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0, msg=lambda m, n=name: f"{n}: {m}")


class TestBatchOrHeadDependentMask:
    @pytest.mark.parametrize(
        "mask_mod, batch, heads, kv_block, path",
        [
            (batch_window, 2, _HEADS, 128, "decomposition"),
            (batch_window, 2, _HEADS, 512, "decomposition"),
            (head_window, 2, _HEADS, 128, "decomposition"),
            (batch_window, 2, _HEADS, 128, "error"),
            (head_window, 2, _HEADS, 128, "error"),
            (head_window, 2, _HEADS, 128, "error_backward"),
            (batch_window, 1, _HEADS, 128, "static_tiles"),
            (head_window, 2, 1, 128, "static_tiles"),
            (noop_mask, 2, _HEADS, 128, "static_tiles"),
        ],
        ids=[
            "batch",
            "batch_kv512",
            "head",
            "batch_no_decomposition",
            "head_no_decomposition",
            "head_no_backward_decomposition",
            "batch_size_1",
            "one_head",
            "noop",
        ],
    )
    def test_batch_or_head_dependent_mask_matches_reference(
        self, mask_mod, batch, heads, kv_block, path
    ):
        """A mask that differs between (b, h) pairs must not use the b = h = 0 tile types.

        The NKI kernel applies the tile types of b = h = 0 to every pair, so such a mask goes
        to the decomposition, or raises when the decomposition cannot take it. One batch or
        one head leaves a single pair, so the NKI kernel stays exact there.
        """
        seq_len = 512
        torch.manual_seed(42)
        inputs = [
            torch.randn(batch, heads, seq_len, _HEAD_DIM, requires_grad=True) for _ in range(3)
        ]
        grad_out = torch.randn(batch, heads, seq_len, _HEAD_DIM)

        mask = _dense_mask_per_batch_and_head(mask_mod, batch, heads, seq_len)
        expected = _reference(*inputs, mask)
        expected.backward(grad_out)

        neuron_inputs = [t.detach().clone().to("neuron").requires_grad_(True) for t in inputs]
        block_mask = create_block_mask(
            mask_mod,
            B=batch,
            H=heads,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            BLOCK_SIZE=(128, kv_block),
            device="neuron",
        )

        @torch.compile(backend="neuron", fullgraph=True, dynamic=False)
        def flex_attn_neuron(q, k, v, mask):
            return flex_attention(q, k, v, block_mask=mask)

        if path.startswith("error"):

            def unsupported(node, backward, has_score_mod):
                if backward or path == "error":
                    return "the test removes the decomposition"
                return None

            with (
                patch(
                    f"{FlexAttentionNKILowering.__module__}.decomposition_unsupported_reason",
                    side_effect=unsupported,
                ),
                pytest.raises(Exception) as raised,
            ):
                flex_attn_neuron(*neuron_inputs, block_mask).backward(grad_out.to("neuron"))
            error = raised.value
            while error is not None and not isinstance(error, NotImplementedError):
                # Dynamo raises BackendCompilerFailed from None, with the error in inner_exception.
                error = getattr(error, "inner_exception", None) or error.__cause__
            assert error is not None and "reads its batch or head index" in str(error), raised.value
            assert ("backward" in str(error)) is (path == "error_backward"), error
            return

        with (
            static_tiles() as tiles,
            decomposition_and_nki() as lowered_fwd,
            decomposition_and_nki(backward=True) as lowered_bwd,
        ):
            neuron_output = flex_attn_neuron(*neuron_inputs, block_mask)
            neuron_output.backward(grad_out.to("neuron"))

        torch.testing.assert_close(
            neuron_output.detach().cpu().float(), expected.detach(), **_FWD_TOL
        )
        for neuron_t, cpu_t, name in zip(neuron_inputs, inputs, "qkv", strict=True):
            torch.testing.assert_close(
                neuron_t.grad.cpu().float(),
                cpu_t.grad.float(),
                **_GRAD_TOL,
                msg=lambda m, name=name: f"grad {name} mismatch\n{m}",
            )
        if path == "decomposition":
            assert_decomposed(*lowered_fwd)
            assert_decomposed(*lowered_bwd, "backward")
            assert tiles and not any(tiles), tiles
        else:
            assert_lowered_to_nki(lowered_fwd[1])
            assert_lowered_to_nki(lowered_bwd[1], "backward")
            assert tiles and all(tiles), tiles

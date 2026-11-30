"""Tests ensuring transpose-based contiguous path is used when applicable."""

import pytest
import torch

import torch_neuronx
import torch_neuronx._C as _C
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    track_neuron_ops,
)
from torch_neuronx.utils import use_dynamic_nki_kernels


@pytest.mark.usefixtures("enable_metrics_for_class")
class TestContiguousTranspose:
    """Test class for contiguous transpose operations"""

    # ── New tests: work with both Python and C++ dispatch paths ──

    def test_contiguous_transpose_runs_on_neuron(self):
        """Transpose contiguous should run on Neuron, not CPU fallback."""
        with track_neuron_ops():
            x = torch.randn(128, 256, device="neuron")
            y_view = x.transpose(0, 1)
            y = y_view.contiguous()

            assert y.is_contiguous()
            assert y.shape == (256, 128)
            assert torch.allclose(y, y_view)
            assert_op_runs_on_neuron("aten::contiguous")

    @pytest.mark.xfail(
        reason="stride-2 slices use contiguous_generic_kernel (CPU fallback) — not a Neuron op",
    )
    def test_contiguous_non_permutation_runs_on_neuron(self):
        """Non-permutation contiguous should run on Neuron, not CPU fallback."""
        with track_neuron_ops():
            x_cpu = torch.arange(24, dtype=torch.float32).reshape(4, 6)
            x = x_cpu.to("neuron")
            y = x[:, ::2]
            assert not y.is_contiguous()

            z = y.contiguous()
            assert z.is_contiguous()
            assert torch.allclose(z, y)
            assert_op_runs_on_neuron("aten::contiguous")

    def test_different_permutations_produce_correct_results(self):
        """Different permutations should each produce correct results."""
        with track_neuron_ops():
            base_tensor = torch.arange(
                1 * 64 * 32 * 128, dtype=torch.bfloat16, device="neuron"
            ).reshape(1, 64, 32, 128)

            view_1 = base_tensor.permute(0, 2, 3, 1)
            result_1 = view_1.contiguous()
            expected_1 = base_tensor.cpu().permute(0, 2, 3, 1).contiguous()
            assert torch.allclose(result_1.cpu(), expected_1)

            view_2 = base_tensor.permute(0, 2, 1, 3)
            result_2 = view_2.contiguous()
            expected_2 = base_tensor.cpu().permute(0, 2, 1, 3).contiguous()
            assert torch.allclose(result_2.cpu(), expected_2)

            assert_op_runs_on_neuron("aten::contiguous")

    def test_contiguous_transpose_2d_and_autograd(self):
        """2D transpose path should preserve values and gradients."""
        x = torch.randn(128, 256, device="neuron")
        y_view = x.transpose(0, 1)
        y = y_view.contiguous()

        assert y.is_contiguous()
        assert y.shape == y_view.shape
        assert torch.allclose(y, y_view)

        xg = torch.randn(128, 256, device="neuron", requires_grad=True)
        t_view = xg.transpose(0, 1)
        yg = t_view.contiguous()

        yg.retain_grad()
        yg.sum().backward()

        assert xg.grad is not None and torch.allclose(xg.grad, torch.ones_like(xg))
        assert yg.grad is not None and torch.allclose(yg.grad, torch.ones_like(yg))

    def test_contiguous_transpose_3d_permute_201(self):
        """3D permutation (2,0,1) uses transpose path; values preserved."""
        x = torch.randn(4, 5, 6, device="neuron")
        y_view = x.permute(2, 0, 1)
        y = y_view.contiguous()

        assert y.is_contiguous()
        assert y.shape == y_view.shape
        assert torch.allclose(y, y_view)

    @pytest.mark.parametrize(
        "rank,shape",
        [
            (4, (2, 3, 4, 5)),
            (5, (2, 3, 4, 5, 2)),
            (6, (2, 3, 4, 5, 2, 3)),
        ],
    )
    def test_contiguous_transpose_random_perms_rank_4_to_6(self, rank, shape):
        """Random non-identity perms on ranks 4-6 preserve values; gradients flow."""
        import random

        rng = random.Random(0)

        # Try a few random permutations per rank
        for _ in range(3):
            perm = list(range(rank))
            rng.shuffle(perm)
            if perm == list(range(rank)):
                rng.shuffle(perm)

            x = torch.randn(*shape, device="neuron")
            y_view = x.permute(*perm)
            y = y_view.contiguous()

            assert y.is_contiguous()
            assert y.shape == y_view.shape
            assert torch.allclose(y.cpu(), y_view.cpu())

        # Deterministic autograd check: rotate axes by 1
        perm0 = tuple(range(rank))
        perm0 = perm0[1:] + perm0[:1]
        xg = torch.randn(*shape, device="neuron", requires_grad=True)
        yg = xg.permute(*perm0).contiguous()
        yg.sum().backward()
        assert xg.grad is not None and torch.allclose(xg.grad.cpu(), torch.ones_like(xg).cpu())


def _cache_keys():
    return {e["cache_key"] for e in _C._get_compilation_cache_entries()}


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestContiguousOffsetView:
    """contiguous() of a transposed view at a nonzero storage offset.

    Each view reads its block from its own offset, so views that differ only in
    offset share one NEFF.
    """

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.bfloat16,
            torch.float16,
            torch.int32,
            pytest.param(
                torch.int8,
                marks=pytest.mark.xfail(
                    not use_dynamic_nki_kernels(),
                    strict=True,
                    reason="narrow-int transposes take the CPU round trip, so no NEFF is built",
                ),
            ),
            torch.int64,
        ],
    )
    @pytest.mark.parametrize("shape", [(5, 24, 40), (4, 128, 96)])
    def test_transposed_slices_share_one_neff(self, shape, dtype):
        w_cpu = (torch.randn(shape) * 20).clamp(-100, 100).to(dtype)
        w = w_cpu.to("neuron")
        new_keys = []
        for e in range(shape[0]):
            before = _cache_keys()
            out = w.transpose(-2, -1)[e].contiguous()
            assert out.is_contiguous()
            torch.testing.assert_close(out.cpu(), w_cpu.transpose(-2, -1)[e], rtol=0, atol=0)
            new_keys.append(sorted(_cache_keys() - before))
        if not use_dynamic_nki_kernels():
            assert any("TRANSPOSE" in k for k in new_keys[0]), new_keys
        assert all(not k for k in new_keys[1:]), new_keys

    @pytest.mark.parametrize("cols,anchored", [(65535, True), (65536, False), (65537, False)])
    def test_view_bytes_at_4gb_limit(self, cols, anchored):
        """bf16 views just below, at and above 4 GB, at offset 0 and two nonzero offsets of a
        larger storage. Below the limit, offset 0 compiles one offset-free TRANSPOSE NEFF and the
        nonzero offsets reuse it. At and above the limit, each nonzero offset compiles a NEFF
        keyed by its storage offset. The values match CPU."""
        rows, pad = 32768, 128
        numel = rows * cols
        base_cpu = torch.randint(0, 256, (numel + 2 * pad,), dtype=torch.uint8).to(torch.bfloat16)
        base = base_cpu.to("neuron")
        new_keys = []
        for offset in (0, pad, 2 * pad):
            before = _cache_keys()
            got = base[offset : offset + numel].view(rows, cols).t().contiguous().cpu()
            new_keys.append(sorted(_cache_keys() - before))
            assert torch.equal(got, base_cpu[offset : offset + numel].view(rows, cols).t())
            del got
        if anchored:
            assert len(new_keys[0]) == 1 and "TRANSPOSE" in new_keys[0][0], new_keys
            assert ":so=" not in new_keys[0][0] and new_keys[1:] == [[], []], new_keys
        else:
            assert new_keys[0] and all(":so=" not in x for x in new_keys[0]), new_keys
            assert all(k and all(":so=" in x for x in k) for k in new_keys[1:]), new_keys

    def test_permuted_view_at_offset(self):
        """A 3-D permutation of an interior block. Every block shares one NEFF."""
        base_cpu = torch.randn(3, 4, 6, 8)
        base = base_cpu.to("neuron")
        new_keys = []
        for i in range(3):
            before = _cache_keys()
            got = base[i].permute(2, 0, 1).contiguous().cpu()
            new_keys.append(sorted(_cache_keys() - before))
            torch.testing.assert_close(got, base_cpu[i].permute(2, 0, 1), rtol=0, atol=0)
        if not use_dynamic_nki_kernels():
            assert any("TRANSPOSE" in k for k in new_keys[0]), new_keys
        assert new_keys[1:] == [[], []], new_keys

    @pytest.mark.parametrize(
        "view",
        [lambda w, e: w.transpose(-2, -1)[e][:, ::2], lambda w, e: w[e, :, :20].t()],
        ids=["strided_columns", "partial_rows"],
    )
    def test_non_dense_view_keeps_offset_key(self, view):
        """A non-dense view at an offset is not anchored. On the default lowering each offset
        compiles its own NEFF. The values match CPU."""
        w_cpu = torch.randn(4, 24, 40)
        w = w_cpu.to("neuron")
        new_keys = []
        for e in range(1, 4):
            before = _cache_keys()
            got = view(w, e).contiguous().cpu()
            new_keys.append(_cache_keys() - before)
            torch.testing.assert_close(got, view(w_cpu, e).contiguous(), rtol=0, atol=0)
        if not use_dynamic_nki_kernels():
            assert all(k for k in new_keys), new_keys

    def test_offset_view_inside_larger_op(self):
        """The anchored view feeds a matmul, as in a per-expert loop."""
        w_cpu = torch.randn(4, 64, 32)
        x_cpu = torch.randn(16, 32)
        w, x = w_cpu.to("neuron"), x_cpu.to("neuron")
        for e in range(4):
            out = x @ w.transpose(-2, -1)[e].contiguous()
            torch.testing.assert_close(out.cpu(), x_cpu @ w_cpu[e].t())

    def test_empty_offset_view(self):
        """An empty transposed view at an offset returns an empty contiguous tensor."""
        w = torch.zeros(4, 0, 6, device="neuron")
        out = w.transpose(-2, -1)[1].contiguous()
        assert out.is_contiguous() and out.shape == (6, 0)

    def test_offset_views_in_other_ops(self):
        """Offset transposed views of one storage, the same view twice included, as inputs of
        one non-contiguous op."""
        w_cpu = torch.randn(4, 24, 40)
        w = w_cpu.to("neuron")
        for a, b in [(0, 1), (1, 2), (2, 2), (3, 3)]:
            got = w.transpose(-2, -1)[a] + w.transpose(-2, -1)[b]
            expected = w_cpu.transpose(-2, -1)[a] + w_cpu.transpose(-2, -1)[b]
            torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

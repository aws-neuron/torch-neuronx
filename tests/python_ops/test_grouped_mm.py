from math import prod, sqrt

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops
from torch_neuronx.dtype_utils import torch_dtype_to_scalar_type
from torch_neuronx.python_ops.grouped_mm import _grouped_mm_options
from torch_neuronx.python_ops.nki_kernels import _grouped_mm_flat_plan as fp

try:
    from torch_neuronx.python_ops.nki_kernels._grouped_mm_ragged import grouped_mm_ragged_2d_2d

    _HAS_NKI_GROUPED_MM = True
except ImportError:
    _HAS_NKI_GROUPED_MM = False

ALIGN_GMM = 128

# Format: (t=contraction, d1=rows-of-a, d2=cols-of-b, g=num-groups, offs_list).
# offs_list=None means "generate random aligned offsets from (t, g)".
TEST_CASES_2D_2D = [
    (128, 128, 1024, 1, None),
    (128, 128, 1024, 10, None),
    (512, 128, 1024, 1, None),
    (1024, 112, 1024, 11, None),
    (1024, 112, 1232, 11, None),
    (1024, 128, 3072, 32, None),
    (1024, 512, 1232, 11, None),
    (1024, 2944, 1024, 32, None),
    (1024, 2944, 3072, 32, None),
    (4352, 384, 4096, 2, None),
    (12288, 16, 16, 32, None),
    (12288, 128, 1024, 32, None),
    (12288, 512, 1024, 32, None),
    (12288, 2880, 2880, 32, None),
    (12288, 2880, 5760, 32, None),
    (12288, 2944, 3072, 32, None),
    (12288, 5760, 2880, 32, None),
    (12288, 5760, 3072, 32, None),
    (20480, 128, 1024, 2, None),
    (20480, 2880, 2880, 32, None),
    (20480, 5760, 2880, 32, None),
    (32, 128, 256, 3, None),
    (96, 512, 1024, 4, None),
    (1024, 128, 32768, 4, None),
    (2048, 128, 512, 64, None),
    (32768, 128, 2048, 16, None),
    (4096, 2880, 5760, 32, None),
    (64, 128, 256, 3, [16, 40, 64]),
    (512, 128, 256, 3, [128, 256, 512]),
    (384, 128, 256, 3, [128, 256, 384]),
    (512, 128, 256, 3, [100, 300, 512]),
    (512, 128, 256, 4, [50, 200, 350, 512]),
    (1024, 256, 512, 3, [256, 512, 1024]),
    (32, 128, 256, 2, [10, 32]),
    (96, 128, 256, 2, [40, 96]),
    (512, 128, 256, 3, [0, 256, 512]),
    (512, 128, 256, 3, [128, 128, 512]),
    (512, 128, 256, 3, [128, 512, 512]),
    (512, 128, 256, 1, [512]),
    (640, 128, 256, 8, [80, 160, 240, 320, 400, 480, 560, 640]),
    (512, 256, 1024, 3, [128, 384, 512]),
    (512, 128, 256, 3, [100, 200, 300]),
    (512, 128, 256, 4, [256, 256, 256, 512]),
    (4096, 512, 32768, 4, [1024, 2048, 3072, 4096]),
    (4096, 2880, 5760, 5, [512, 1024, 2048, 3072, 4096]),
    (16, 8, 8, 2, [3, 8]),
    (16, 8, 8, 2, [8, 16]),
    # Down-wgrad geometry: d1 > d2, small d2.
    (1024, 2048, 192, 8, None),
    (512, 2048, 192, 4, [128, 256, 384, 512]),
]

TEST_CASES_2D_3D = [
    (128, 128, 1024, 1, None),
    (128, 128, 1024, 10, None),
    (512, 128, 1024, 1, None),
    (1024, 112, 1024, 11, None),
    (1024, 112, 1232, 11, None),
    (1024, 128, 3072, 32, None),
    (1024, 512, 1232, 11, None),
    (1024, 2944, 1024, 32, None),
    (1024, 2944, 3072, 32, None),
    (4352, 384, 4096, 2, None),
    (12288, 16, 16, 32, None),
    (12288, 128, 1024, 32, None),
    (12288, 512, 1024, 32, None),
    (12288, 2880, 2880, 32, None),
    (12288, 2880, 5760, 32, None),
    (12288, 2944, 3072, 32, None),
    (12288, 5760, 2880, 32, None),
    (12288, 5760, 3072, 32, None),
    (20480, 128, 1024, 2, None),
    (20480, 2880, 2880, 32, None),
    (20480, 5760, 2880, 32, None),
    (32, 128, 256, 3, None),
    (96, 512, 1024, 4, None),
    (1024, 128, 32768, 4, None),
    (2048, 128, 512, 64, None),
    (32768, 128, 2048, 16, None),
    (4096, 2880, 5760, 32, None),
    (64, 2880, 2880, 8, None),
    (1, 128, 256, 1, None),
    (127, 128, 512, 8, None),
    (100, 256, 512, 4, None),
    (513, 128, 256, 8, None),
    (64, 128, 256, 3, [16, 40, 64]),
    (512, 128, 256, 4, [128, 256, 384, 512]),
    (512, 128, 256, 3, [128, 384, 512]),
    (512, 128, 256, 4, [100, 300, 400, 512]),
    (512, 128, 256, 3, [50, 200, 512]),
    (1024, 128, 512, 4, [256, 512, 768, 1024]),
    (512, 352, 256, 3, [128, 384, 512]),
    (32, 128, 256, 3, [10, 20, 32]),
    (96, 128, 256, 3, [30, 60, 96]),
    (512, 128, 256, 3, [0, 256, 512]),
    (512, 128, 256, 3, [128, 128, 512]),
    (512, 128, 256, 3, [128, 512, 512]),
    (512, 128, 256, 1, [512]),
    (640, 128, 256, 8, [80, 160, 240, 320, 400, 480, 560, 640]),
    (512, 8, 256, 3, [128, 384, 512]),
    (200, 128, 256, 3, [80, 160, 200]),
    (300, 128, 256, 3, [64, 200, 300]),
    (512, 1024, 128, 3, [128, 384, 512]),
    (1, 128, 256, 1, [1]),
    (127, 256, 512, 4, [30, 60, 100, 127]),
    (513, 128, 256, 4, [128, 256, 400, 513]),
    (512, 128, 256, 4, [50, 150, 250, 350]),
    (512, 128, 256, 3, [0, 0, 0]),
    (512, 128, 256, 4, [256, 256, 256, 512]),
    (1024, 128, 32768, 4, [200, 500, 800, 1024]),
    (4096, 2880, 5760, 32, list(range(128, 4097, 128))),
]


def get_inputs_2d_2d(t, d1, d2, g, dtype, seed=0, offs_list=None):
    """Generate inputs for 2D x 2D grouped matmul.

    ``offs_list`` overrides the random-aligned offsets when provided.
    """
    torch.manual_seed(seed)
    scale = 1 / sqrt(t)
    a = torch.randn((d1, t), dtype=dtype) * scale
    b = torch.randn((t, d2), dtype=dtype) * scale
    if offs_list is not None:
        offs = torch.tensor(offs_list, dtype=torch.int32)
    else:
        offs = torch.randint(0, t // ALIGN_GMM + 1, (g - 1,))
        offs = torch.sort(offs).values * ALIGN_GMM
        offs = torch.cat((offs, torch.tensor([t]))).to(torch.int32)
    return a, b, offs


def router_offs(t, g, kind, seed=0):
    """Group boundaries as an MoE router produces them, plus ATen-contract corner cases.

    ``imbalanced`` and ``random`` are router patterns. ``unassigned`` leaves
    ``offs[-1] < t`` so the trailing rows carry no expert. ``middle_empty`` puts every
    middle group at zero tokens so only groups 0 and g-1 fire.
    """
    if kind == "imbalanced":
        counts = [1] * g
        for i in (1, g // 2, g - 2):
            counts[i] = (t - g) // 3
        counts[-1] = 0
        offs = torch.tensor(counts).cumsum(0)
        offs[-1] = t
    elif kind == "unassigned":
        half = t // 2
        step = max(half // g, 1)
        offs = torch.arange(step, step * (g + 1), step)[:g]
        offs = torch.clamp(offs, max=half)
    elif kind == "middle_empty":
        offs = torch.full((g,), t // 2, dtype=torch.long)
        offs[-1] = t
    else:
        gen = torch.Generator().manual_seed(seed)
        cuts = torch.sort(torch.randint(0, t + 1, (g - 1,), generator=gen)).values
        offs = torch.cat((cuts, torch.tensor([t])))
    return offs.to(torch.int32)


def get_inputs_2d_3d(t, d1, d2, g, dtype, seed=0, offs_list=None):
    """Generate inputs for 2D x 3D grouped matmul.

    ``offs_list`` overrides the random-aligned offsets when provided.
    """
    torch.manual_seed(seed)
    scale = 1 / sqrt(d1)
    a = torch.randn((t, d1), dtype=dtype) * scale
    b = torch.randn((g, d1, d2), dtype=dtype) * scale
    if offs_list is not None:
        offs = torch.tensor(offs_list, dtype=torch.int32)
    else:
        offs = torch.randint(0, t // ALIGN_GMM + 1, (g - 1,))
        offs = torch.sort(offs).values * ALIGN_GMM
        offs = torch.cat((offs, torch.tensor([t]))).to(torch.int32)
    return a, b, offs


def _nonfinite_groups(t):
    """Experts (dim 0 of ``t``) that hold a non-finite value."""
    return set((~torch.isfinite(t.float()).flatten(1).all(1)).nonzero().flatten().tolist())


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestRaggedWeightGradNonFinite:
    """NaN or Inf in a token row of the ragged 2Dx2D kernel reaches only the row's own expert."""

    # Experts with fewer than 128 rows share a 128-row chunk with their neighbours. The 600-row
    # expert runs 4 full chunks in the unrolled loop, then a last chunk that reads the first rows
    # of the next expert. Rows from 3000 on are past offs[-1].
    COUNTS = (0, 1, 600, 127, 128, 129, 300, 255, 1, 0, 64, 200, 33, 77, 5, 0)
    T, LIMIT, POISON = 4096, 3000, 3

    @pytest.fixture(autouse=True)
    def _dynamic_kernels(self, monkeypatch):
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.utils import use_dynamic_nki_kernels

        if not use_dynamic_nki_kernels():
            pytest.skip("the ragged kernels serve _grouped_mm only when dynamic kernels are on")
        # The calls here test the per-expert ragged kernel.
        monkeypatch.setattr(gm, "_flat_variant", lambda *a: None)
        monkeypatch.setattr(gm, "_RAGGED_KERNELS", {})

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    @pytest.mark.parametrize("operand", ["a", "b", "both"])
    @pytest.mark.parametrize("site", ["expert", "past_offs"])
    @pytest.mark.parametrize("layout", ["contiguous", "natural"])
    @pytest.mark.parametrize(
        "d1, d2, dtype",
        [
            (256, 512, torch.bfloat16),
            (2048, 192, torch.bfloat16),
            (192, 2048, torch.bfloat16),
            (256, 512, torch.float32),
        ],
    )
    def test_ragged_2d2d_nonfinite_stays_in_its_expert(
        self, d1, d2, dtype, layout, site, operand, value
    ):
        """Each case checks a poison site: the first row of an expert whose rows lie in its
        neighbours' chunks, or every row past ``offs[-1]``, for both layouts of ``a`` that the
        kernel reads. For a contiguous ``a``, the direct kernel call and the dispatched call must
        give the same bits, so the dispatch ran this kernel."""
        from torch_neuronx.python_ops.nki_kernels.grouped_mm_ragged import (
            grouped_mm_ragged_2d_2d_at_op,
            grouped_mm_ragged_2d_2d_op,
        )

        torch.manual_seed(0)
        t, lim, e = self.T, self.LIMIT, self.POISON
        counts = list(self.COUNTS)
        counts[-1] += lim - sum(counts)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        rows = slice(int(offs[e - 1]), int(offs[e - 1]) + 1) if site == "expert" else slice(lim, t)
        a = torch.randn(t, d1, dtype=dtype) / sqrt(t)
        b = torch.randn(t, d2, dtype=dtype) / sqrt(t)
        if operand != "b":
            a[rows] = value
        if operand != "a":
            b[rows] = value
        b_n, offs_n = b.to("neuron"), offs.to("neuron")
        if layout == "natural":
            # The kernel reads a as (t, d1), with no on-chip transpose.
            result = grouped_mm_ragged_2d_2d_at_op(a.to("neuron"), b_n, offs_n).cpu()
        else:
            # With the flat kernels off, a contiguous (d1, t) operand runs the ragged kernel.
            a_n = a.mT.contiguous().to("neuron")
            result = grouped_mm_ragged_2d_2d_op(a_n, b_n, offs_n).cpu()
            with track_neuron_ops():
                dispatched = torch._grouped_mm(a_n, b_n, offs_n).cpu()
                assert_op_runs_on_neuron("aten::_grouped_mm")
            bits = torch.int16 if dtype.itemsize == 2 else torch.int32
            assert torch.equal(result.view(bits), dispatched.view(bits))

        expected = torch._grouped_mm(a[:lim].float().mT, b[:lim].float(), offs)
        poisoned = {e} if site == "expert" else set()
        assert _nonfinite_groups(result) == _nonfinite_groups(expected) == poisoned
        clean = torch.tensor([i not in poisoned for i in range(len(counts))])
        torch.testing.assert_close(result[clean], expected[clean].to(dtype))

    @pytest.mark.parametrize("t", [8192 - 128, 8192, 8192 + 128])
    def test_ragged_2d2d_partial_chunk_loop_at_its_threshold(self, t, monkeypatch):
        """The kernel masks only the partial chunk, in a third loop, when t >= 512 * E.
        Below, at and above that size, the expected loop structure runs, NaN stays in its
        expert, and the dispatched call gives the bits of the direct call."""
        from torch_neuronx.python_ops.nki_kernels import _grouped_mm_ragged as kernels
        from torch_neuronx.python_ops.nki_kernels.grouped_mm_ragged import (
            grouped_mm_ragged_2d_2d_op,
        )

        # A trace-cache hit skips the trace, and with it the spy.
        monkeypatch.setenv("NKI_DISABLE_TRACE_CACHE", "1")
        seen = []
        choose = kernels._mask_only_partial_chunk
        monkeypatch.setattr(
            kernels, "_mask_only_partial_chunk", lambda *a: seen.append(choose(*a)) or seen[-1]
        )
        torch.manual_seed(0)
        g, e, lim = 16, 3, t - 100
        counts = [(t // g) + (37, -37, -101, 0)[i % 4] for i in range(g - 1)]
        counts.append(lim - sum(counts))
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        a = torch.randn(t, 256, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, 512, dtype=torch.bfloat16) / sqrt(t)
        a[int(offs[e - 1])] = float("nan")
        a[lim:] = float("nan")
        b[lim:] = float("nan")
        a_n, b_n, offs_n = a.mT.contiguous().to("neuron"), b.to("neuron"), offs.to("neuron")

        result = grouped_mm_ragged_2d_2d_op(a_n, b_n, offs_n).cpu()
        with track_neuron_ops():
            dispatched = torch._grouped_mm(a_n, b_n, offs_n).cpu()
            assert_op_runs_on_neuron("aten::_grouped_mm")
        assert seen and set(seen) == {t >= 512 * g}
        assert torch.equal(result.view(torch.int16), dispatched.view(torch.int16))

        expected = torch._grouped_mm(a[:lim].float().mT, b[:lim].float(), offs)
        assert _nonfinite_groups(result) == _nonfinite_groups(expected) == {e}
        clean = torch.arange(g) != e
        torch.testing.assert_close(result[clean], expected[clean].to(torch.bfloat16))


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestGroupedMM:
    """Test class for aten::_grouped_mm operation."""

    @pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
    @pytest.mark.parametrize("t, d1, d2, g, offs_list", TEST_CASES_2D_2D)
    def test_grouped_mm_2d_2d(self, t, d1, d2, g, offs_list):
        """Test 2D x 2D grouped matmul: a (d1, t), b (t, d2) -> (g, d1, d2)"""
        dtype = torch.bfloat16
        a, b, offs = get_inputs_2d_2d(t, d1, d2, g, dtype, offs_list=offs_list)

        result_cpu = torch._grouped_mm(a, b, offs)

        a_neuron = a.to("neuron")
        b_neuron = b.to("neuron")
        offs_neuron = offs.to("neuron")

        with track_neuron_ops():
            result_neuron = torch._grouped_mm(a_neuron, b_neuron, offs_neuron)
            assert_op_runs_on_neuron("aten::_grouped_mm")

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("t, d1, d2, g, offs_list", TEST_CASES_2D_3D)
    def test_grouped_mm_2d_3d(self, t, d1, d2, g, offs_list):
        """Test 2D x 3D grouped matmul: a (t, d1), b (g, d1, d2) -> (t, d2)"""
        dtype = torch.bfloat16
        a, b, offs = get_inputs_2d_3d(t, d1, d2, g, dtype, offs_list=offs_list)

        result_cpu = torch._grouped_mm(a, b, offs)

        a_neuron = a.to("neuron")
        b_neuron = b.to("neuron")
        offs_neuron = offs.to("neuron")

        with track_neuron_ops():
            result_neuron = torch._grouped_mm(a_neuron, b_neuron, offs_neuron)
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result_neuron.shape == result_cpu.shape
        # ATen leaves output rows past ``offs[-1]`` uninitialized, so only compare assigned rows.
        limit = int(offs[-1])
        torch.testing.assert_close(result_neuron.cpu()[:limit], result_cpu[:limit])

    @pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
    @pytest.mark.parametrize("t, d1, d2, g, offs_list", TEST_CASES_2D_2D)
    def test_grouped_mm_2d_2d_compile(self, t, d1, d2, g, offs_list):
        """Test 2D x 2D grouped matmul decomposition with torch.compile"""
        dtype = torch.bfloat16
        a, b, offs = get_inputs_2d_2d(t, d1, d2, g, dtype, offs_list=offs_list)

        result_cpu = torch._grouped_mm(a, b, offs)

        compiled_fn = torch.compile(torch._grouped_mm, backend="neuron", dynamic=False)
        result = compiled_fn(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        torch.testing.assert_close(result.cpu(), result_cpu)

    @pytest.mark.parametrize("t, d1, d2, g, offs_list", TEST_CASES_2D_3D)
    def test_grouped_mm_2d_3d_compile(self, t, d1, d2, g, offs_list):
        """Test 2D x 3D grouped matmul decomposition with torch.compile"""
        dtype = torch.bfloat16
        a, b, offs = get_inputs_2d_3d(t, d1, d2, g, dtype, offs_list=offs_list)

        result_cpu = torch._grouped_mm(a, b, offs)

        compiled_fn = torch.compile(torch._grouped_mm, backend="neuron", dynamic=False)
        result = compiled_fn(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert result.shape == result_cpu.shape
        # ATen leaves output rows past ``offs[-1]`` uninitialized, so only compare assigned rows.
        limit = int(offs[-1])
        torch.testing.assert_close(result.cpu()[:limit], result_cpu[:limit])

    @pytest.mark.parametrize("kind", ["imbalanced", "random", "unassigned", "middle_empty"])
    @pytest.mark.parametrize("t, d1, d2, g", [(2048, 2048, 3584, 32), (1024, 512, 1232, 11)])
    def test_grouped_mm_2d_3d_router_offs(self, t, d1, d2, g, kind):
        """Unaligned offs must run on the default path. The first shape is both expert
        projections of a 32-expert top-4 layer over 512 padded tokens (t = 512 * 4)."""
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((t, d1), dtype=dtype) / sqrt(d1)
        b = torch.randn((g, d1, d2), dtype=dtype) / sqrt(d1)
        offs = router_offs(t, g, kind)

        result_cpu = torch._grouped_mm(a, b, offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.shape == result_cpu.shape
        # ATen leaves output rows past ``offs[-1]`` uninitialized, so only compare assigned rows.
        limit = int(offs[-1])
        torch.testing.assert_close(result.cpu()[:limit], result_cpu[:limit])

    @pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
    @pytest.mark.parametrize("kind", ["imbalanced", "random", "unassigned", "middle_empty"])
    @pytest.mark.parametrize(
        "t, d1, d2, g",
        [
            (1024, 128, 1024, 8),
            (4096, 512, 2048, 16),
        ],
    )
    def test_grouped_mm_2d_2d_router_offs(self, t, d1, d2, g, kind):
        """The weight-gradient form takes the same routing, so it carries the same offs."""
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((d1, t), dtype=dtype) / sqrt(t)
        b = torch.randn((t, d2), dtype=dtype) / sqrt(t)
        offs = router_offs(t, g, kind)

        result_cpu = torch._grouped_mm(a, b, offs)

        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.shape == (g, d1, d2)
        torch.testing.assert_close(result.cpu(), result_cpu)

    @staticmethod
    def _wgrad_a(layout, t, d1, dtype):
        """``a`` of shape ``(d1, t)`` in a given memory layout."""
        if layout == "view":  # autograd's transposed view of a (t, d1) gradient
            return torch.randn((t, d1), dtype=dtype).t() / sqrt(t)
        if layout == "contiguous":
            return torch.randn((d1, t), dtype=dtype) / sqrt(t)
        return torch.randn((t, 2 * d1), dtype=dtype)[:, ::2].t() / sqrt(t)  # strided

    @pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
    @pytest.mark.parametrize("layout", ["view", "contiguous", "strided"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("d1, d2", [(128, 512), (512, 128)])
    def test_grouped_mm_2d_2d_layouts(self, layout, dtype, d1, d2):
        """Each layout of ``a``, in both orientations, matches the CPU reference."""
        t, g = 1024, 8
        torch.manual_seed(0)
        a = self._wgrad_a(layout, t, d1, dtype)
        b = torch.randn((t, d2), dtype=dtype) / sqrt(t)
        offs = router_offs(t, g, "imbalanced")

        result_cpu = torch._grouped_mm(a, b, offs)
        with track_neuron_ops():
            result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert result.shape == (g, d1, d2)
        tol = {} if dtype == torch.bfloat16 else {"rtol": 2e-3, "atol": 2e-3}
        torch.testing.assert_close(result.cpu(), result_cpu, **tol)

    @pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
    def test_grouped_mm_2d_2d_layouts_never_share_a_neff(self):
        """Layouts of ``a`` with the same shapes run different kernels, so they must not share
        a cache entry: interleaving them must never serve the wrong NEFF."""
        import torch_neuronx._C as _C
        from torch_neuronx.utils import use_dynamic_nki_kernels

        t, d1, d2, g = 1024, 512, 128, 8
        torch.manual_seed(0)
        base = torch.randn((t, d1), dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn((t, d2), dtype=torch.bfloat16) / sqrt(t)
        offs = router_offs(t, g, "imbalanced")
        result_cpu = torch._grouped_mm(base.t(), b, offs)
        b_n, offs_n = b.to("neuron"), offs.to("neuron")
        layouts = {
            "view": base.to("neuron").t(),
            "contiguous": base.t().contiguous().to("neuron"),
        }
        for layout in ["view", "contiguous", "view", "contiguous"]:
            result = torch._grouped_mm(layouts[layout], b_n, offs_n)
            torch.testing.assert_close(result.cpu(), result_cpu, msg=f"layout={layout}")

        if use_dynamic_nki_kernels():
            keys = [e["cache_key"] for e in _C._get_compilation_cache_entries()]
            a_frag = f"_[{d1},{t}]:BFloat16:S("
            view_keys = {k for k in keys if f"{a_frag}1,{d1})_[{t},{d2}]" in k}
            contig_keys = {k for k in keys if f"{a_frag}C)_[{t},{d2}]" in k}
            assert view_keys and contig_keys, "each layout must have its own cache entry"
            assert view_keys.isdisjoint(contig_keys)

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_ragged_2d2d_plan_follows_layout(self, lnc):
        """The plan follows ``a``'s layout, and the swap only happens when the new column
        dim divides by lnc."""
        from torch_neuronx.python_ops.grouped_mm import _ragged_2d2d_plan

        meta = {"dtype": torch.bfloat16, "device": "meta"}
        t = 1024
        b192, b2048 = torch.empty((t, 192), **meta), torch.empty((t, 2048), **meta)
        view = lambda d1: torch.empty((t, d1), **meta).t()  # noqa: E731
        contig = lambda d1: torch.empty((d1, t), **meta)  # noqa: E731

        def plan(a, b):
            p = _ragged_2d2d_plan(a, b, lnc)
            return (p.transpose_a, p.swap)

        assert plan(view(192), b2048) == (False, False)  # gate/up wgrad
        assert plan(view(2048), b192) == (False, True)  # down wgrad
        assert plan(contig(192), b2048) == (True, False)
        assert plan(contig(2048), b192) == (True, False)  # transpose_a never swaps
        strided = torch.empty((t, 4096), **meta)[:, ::2].t()
        assert plan(strided, b192) == (False, True)
        # An odd d1 can't be split across 2 cores, so it isn't swapped at lnc=2.
        assert plan(view(2049), b192) == (False, lnc == 1)

    def test_grouped_mm_2d_3d_router_offs_compile(self):
        """torch.compile reaches the kernels through grouped_mm_decomposition, so it needs
        its own case: an aligned-only decomposition returns finite wrong numbers here."""
        t, d1, d2, g = 1024, 512, 1232, 11
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((t, d1), dtype=dtype) / sqrt(d1)
        b = torch.randn((g, d1, d2), dtype=dtype) / sqrt(d1)
        offs = router_offs(t, g, "imbalanced")

        result_cpu = torch._grouped_mm(a, b, offs)

        compiled_fn = torch.compile(torch._grouped_mm, backend="neuron", dynamic=False)
        result = compiled_fn(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert result.shape == result_cpu.shape
        # ATen leaves output rows past ``offs[-1]`` uninitialized, so only compare assigned rows.
        limit = int(offs[-1])
        torch.testing.assert_close(result.cpu()[:limit], result_cpu[:limit])

    def test_grouped_mm_2d_3d_expert_parallel_tail_compile(self):
        """Expert parallelism sorts the tokens of remote experts after offs[-1]. The caller
        then masks those rows, so the output must keep all a.shape[0] rows."""
        t, d1, d2, g = 512, 128, 256, 4
        dtype = torch.bfloat16
        torch.manual_seed(0)
        a = torch.randn((t, d1), dtype=dtype) / sqrt(d1)
        b = torch.randn((g, d1, d2), dtype=dtype) / sqrt(d1)
        offs = torch.tensor([2, 5, 8, 8], dtype=torch.int32)
        sentinel_mask = (torch.arange(t) >= offs[-1]).unsqueeze(-1)

        def fn(a, b, offs, sentinel_mask):
            return torch._grouped_mm(a, b, offs=offs).masked_fill(sentinel_mask, 0.0)

        result_cpu = fn(a, b, offs, sentinel_mask)
        compiled_fn = torch.compile(fn, backend="neuron", dynamic=False)
        result = compiled_fn(*(x.to("neuron") for x in (a, b, offs, sentinel_mask)))

        torch.testing.assert_close(result.cpu(), result_cpu)

    def test_ragged_gate_ignores_offs_values(self):
        """Dispatch is cached on shapes, dtypes and strides only, so a gate that
        accepted a call based on offs values would be reused for a routing that fails it."""
        from torch_neuronx.python_ops.grouped_mm import ragged_grouped_mm_supported

        t, d1, d2, g = 1024, 512, 1232, 11
        offs = router_offs(t, g, "imbalanced")
        meta = {"dtype": torch.bfloat16, "device": "meta"}

        a_2d3d = torch.empty((t, d1), **meta)
        b_2d3d = torch.empty((g, d1, d2), **meta)
        assert ragged_grouped_mm_supported(a_2d3d, b_2d3d, offs)

        a_2d2d = torch.empty((d1, t), **meta)
        b_2d2d = torch.empty((t, d2), **meta)
        assert ragged_grouped_mm_supported(a_2d2d, b_2d2d, offs)

    def test_ragged_gate_serves_wide_per_expert_weights(self, monkeypatch):
        """The kernels stream one contraction chunk at a time, so an expert's weights no
        longer have to fit one SBUF access pattern. These shapes are the ones the earlier
        all-chunks-resident schedule had to decline."""
        from torch_neuronx.utils import get_logical_neuron_cores

        if int(get_logical_neuron_cores()) < 4:
            pytest.skip(
                "wide 2Dx3D shape's chunks*(d2/lnc) exceeds _FREE_MAX at lnc<4; "
                "gate is a resource-fit predicate, not a refactor bug"
            )
        monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1")
        from torch_neuronx.python_ops.grouped_mm import ragged_grouped_mm_supported

        meta = {"dtype": torch.bfloat16, "device": "meta"}
        offs = torch.empty(32, dtype=torch.int32)

        wide_2d3d = (torch.empty((12288, 2880), **meta), torch.empty((32, 2880, 2880), **meta))
        wide_2d2d = (torch.empty((2944, 1024), **meta), torch.empty((1024, 3072), **meta))
        assert ragged_grouped_mm_supported(*wide_2d3d, offs)
        assert ragged_grouped_mm_supported(*wide_2d2d, offs)

        narrow_2d3d = (torch.empty((12288, 512), **meta), torch.empty((32, 512, 1024), **meta))
        narrow_2d2d = (torch.empty((512, 12288), **meta), torch.empty((12288, 1024), **meta))
        assert ragged_grouped_mm_supported(*narrow_2d3d, offs)
        assert ragged_grouped_mm_supported(*narrow_2d2d, offs)

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_ragged_gate_declines_over_budget_shapes(self, lnc, monkeypatch):
        """Shapes that overflow per-core SBUF must be declined (fall back), not accepted.
        The gate must count the kernel's real residency (U_SAFE/U_WG buffer slots), and the
        decision can differ by lnc (the work is split across cores)."""
        from torch_neuronx.python_ops.grouped_mm import ragged_grouped_mm_supported

        monkeypatch.setattr(
            "torch_neuronx.python_ops.grouped_mm.get_logical_neuron_cores", lambda: lnc
        )
        meta = {"dtype": torch.bfloat16, "device": "meta"}

        def gate(a_shape, b_shape, g):
            return ragged_grouped_mm_supported(
                torch.empty(a_shape, **meta),
                torch.empty(b_shape, **meta),
                torch.empty(g, dtype=torch.int32),
            )

        # Fits per core at both lnc -> runs on the ragged kernel.
        assert gate((2048, 2048), (8, 2048, 192), 8)  # 2Dx3D narrow weights
        assert gate((192, 4096), (4096, 2048), 8)  # 2Dx2D D1=192

        monkeypatch.setattr("torch_neuronx.python_ops.grouped_mm._flat_variant", lambda *a: None)
        # Over SBUF at lnc=1; the 2Dx2D case fits at lnc=2, where each core takes half of d1.
        assert gate((512, 16384), (4, 16384, 256), 4) is False  # 2Dx3D: over at both lnc
        assert gate((16384, 2048), (2048, 64), 8) is (lnc == 2)  # 2Dx2D: over@lnc1, fits@lnc2

    _ROUTINGS = (
        "random",
        "imbalanced",
        "unassigned",
        "middle_empty",
        "one_expert",
    )

    @staticmethod
    def _routing_offs(t, g, kind, seed=0):
        if kind == "one_expert":
            offs = torch.full((g,), t, dtype=torch.int32)
            offs[: g // 2] = 0
            return offs
        return router_offs(t, g, kind, seed=seed)

    @staticmethod
    def _aligned_inputs(geometry, t, d1, d2, g):
        dtype = torch.bfloat16
        torch.manual_seed(0)
        if geometry == "2d3d":
            a = torch.randn((t, d1), dtype=dtype) / sqrt(d1)
            b = torch.randn((g, d1, d2), dtype=dtype) / sqrt(d1)
        elif geometry == "3d2d":
            a = torch.randn((g, d1, d2), dtype=dtype) / sqrt(d2)
            b = torch.randn((d2, t), dtype=dtype) / sqrt(d2)
        else:
            a = torch.randn((d1, t), dtype=dtype) / sqrt(t)
            b = torch.randn((t, d2), dtype=dtype) / sqrt(t)
        return a, b

    @pytest.mark.parametrize("geometry", ["2d3d", "2d2d", "3d2d"])
    def test_aligned_kernel_shapes_fixed_across_routings(self, geometry, monkeypatch):
        """Every traced graph must see the same input shapes whatever offs holds, or the
        aligned path compiles a new NEFF for each routing."""
        from torch_neuronx.python_ops import grouped_mm

        t, d1, d2, g = 1024, 256, 512, 8
        a, b = self._aligned_inputs(geometry, t, d1, d2, g)
        a_n, b_n = a.to("neuron"), b.to("neuron")

        calls = []
        run = grouped_mm._run

        def record(fn, *args):
            calls.append((fn.__name__, tuple((tuple(x.shape), x.dtype) for x in args)))
            return run(fn, *args)

        monkeypatch.setattr(grouped_mm, "_run", record)

        signatures = {}
        for kind in self._ROUTINGS:
            offs = self._routing_offs(t, g, kind)
            calls.clear()
            result = grouped_mm.torch_grouped_mm(a_n, b_n, offs.to("neuron"))
            signatures[kind] = tuple(calls)

            expected = torch._grouped_mm(a, b, offs)
            assert result.shape == expected.shape
            if geometry == "2d3d":
                limit = int(offs[-1])
                torch.testing.assert_close(result.cpu()[:limit], expected[:limit])
            elif geometry == "3d2d":
                limit = int(offs[-1])
                torch.testing.assert_close(result.cpu()[:, :limit], expected[:, :limit])
            else:
                torch.testing.assert_close(result.cpu(), expected)

        first = signatures[self._ROUTINGS[0]]
        assert first, "the aligned path must run through grouped_mm._run"
        padded = grouped_mm._padded_rows(t, g)
        assert any(padded in shape for _, shapes in first for shape, _ in shapes)
        for kind, signature in signatures.items():
            assert signature == first, f"routing {kind!r} changed a kernel's input shapes"

    @pytest.mark.parametrize("geometry", ["2d3d", "2d2d", "3d2d"])
    def test_aligned_no_recompile_across_routings(self, geometry):
        """Routing is data, not shape: after the first call, a new offs at the same shapes
        must not add a compilation-cache entry."""
        import torch_neuronx._C as _C
        from torch_neuronx.python_ops.grouped_mm import torch_grouped_mm

        t, d1, d2, g = 2048, 256, 512, 16
        a, b = self._aligned_inputs(geometry, t, d1, d2, g)
        a_n, b_n = a.to("neuron"), b.to("neuron")

        def entries():
            torch_neuronx.synchronize()
            return {e["cache_key"] for e in _C._get_compilation_cache_entries()}

        torch_grouped_mm(a_n, b_n, self._routing_offs(t, g, "random", seed=1).to("neuron"))
        baseline = entries()
        for seed, kind in enumerate(self._ROUTINGS, start=2):
            offs = self._routing_offs(t, g, kind, seed=seed)
            torch_grouped_mm(a_n, b_n, offs.to("neuron"))
        added = entries() - baseline
        assert not added, f"a routing change recompiled: {sorted(added)}"

    def test_aligned_gate_declines_what_it_cannot_compute(self):
        """The padded lowering adds no bias and returns the input dtype. It must decline other
        calls, so they do not reach torch_grouped_mm."""
        from torch_neuronx.python_ops.grouped_mm import GroupedMMAlignedImpl

        t, d1, d2, g = 1024, 512, 256, 8
        dev = {"dtype": torch.bfloat16, "device": "neuron"}
        a, b = torch.empty((t, d1), **dev), torch.empty((g, d1, d2), **dev)
        offs = router_offs(t, g, "imbalanced").to("neuron")
        impl = GroupedMMAlignedImpl()
        assert impl.can_handle(a, b, offs)
        assert impl.can_handle(a, b, offs, out_dtype=torch.bfloat16)
        assert not impl.can_handle(a, b, offs, out_dtype=torch.float32)
        assert not impl.can_handle(a, b, offs, bias=torch.empty((g, d2), **dev))
        assert not impl.can_handle(a, b.unsqueeze(0), offs)

    def test_tiled_gate_ignores_offs_values(self):
        """Dispatch is cached on shapes, dtypes and strides only, so an implementation that
        accepted a call based on offs values would be reused for a routing that fails it."""
        from torch_neuronx.python_ops.grouped_mm import GroupedMMTiledImpl

        t, d1, d2, g = 1024, 512, 1232, 11
        offs = router_offs(t, g, "imbalanced")
        meta = {"dtype": torch.bfloat16, "device": "meta"}

        a_2d3d = torch.empty((t, d1), **meta)
        b_2d3d = torch.empty((g, d1, d2), **meta)
        assert GroupedMMTiledImpl().can_handle(a_2d3d, b_2d3d, offs)

        a_2d2d = torch.empty((d1, t), **meta)
        b_2d2d = torch.empty((t, d2), **meta)
        assert GroupedMMTiledImpl().can_handle(a_2d2d, b_2d2d, offs)

    def test_tiled_gate_serves_wide_per_expert_weights(self):
        """The tiled kernels stream one contraction chunk at a time, so an expert's weights
        do not have to fit one SBUF access pattern."""
        from torch_neuronx.python_ops.grouped_mm import tiled_grouped_mm_supported

        meta = {"dtype": torch.bfloat16, "device": "meta"}
        offs = torch.empty(32, dtype=torch.int32)

        wide_2d3d = (torch.empty((12288, 2880), **meta), torch.empty((32, 2880, 2880), **meta))
        wide_2d2d = (torch.empty((2944, 1024), **meta), torch.empty((1024, 3072), **meta))
        assert tiled_grouped_mm_supported(*wide_2d3d, offs)
        assert tiled_grouped_mm_supported(*wide_2d2d, offs)

        narrow_2d3d = (torch.empty((12288, 512), **meta), torch.empty((32, 512, 1024), **meta))
        narrow_2d2d = (torch.empty((512, 12288), **meta), torch.empty((12288, 1024), **meta))
        assert tiled_grouped_mm_supported(*narrow_2d3d, offs)
        assert tiled_grouped_mm_supported(*narrow_2d2d, offs)

    @pytest.mark.parametrize("options", [{}, {"out_dtype": torch.bfloat16}])
    def test_tiled_decomposition_lowers_wide_per_expert_weights(self, options):
        """torch.compile must reach the tiled kernel for the reduced-contract MoE shape
        and return a real tensor rather than ``NotImplemented``."""
        from torch_neuronx.neuron_dynamo_backend.decompositions import grouped_mm_decomposition
        from torch_neuronx.python_ops.grouped_mm import tiled_2d_3d_supported

        t, d1, d2, g = 12288, 2880, 2880, 32
        meta = {"dtype": torch.bfloat16, "device": "meta"}
        a = torch.empty((t, d1), **meta)
        b = torch.empty((g, d1, d2), **meta)
        offs = torch.arange(1, g + 1, dtype=torch.int32, device="meta") * (t // g)

        assert tiled_2d_3d_supported(a, b, offs)

        out = grouped_mm_decomposition(a, b, offs, **options)

        assert out is not NotImplemented
        assert out.shape == (t, d2)

    @pytest.mark.parametrize("geometry", ["2d3d", "2d2d"])
    def test_tiled_explicit_output_dtype(self, geometry):
        from torch_neuronx.utils import use_dynamic_nki_kernels, use_tiled_grouped_mm_kernels

        if use_dynamic_nki_kernels() or not use_tiled_grouped_mm_kernels():
            pytest.skip("This test requires the tiled grouped-MM implementation.")

        a, b = self._aligned_inputs(geometry, 512, 128, 256, 4)
        a, b = a.to("neuron"), b.to("neuron")
        offs = torch.tensor([128, 256, 384, 512], dtype=torch.int32, device="neuron")
        expected = torch._grouped_mm(a, b, offs).cpu()
        actual = torch._grouped_mm(a, b, offs, out_dtype=a.dtype).cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("case", ["odd_columns", "batched_default", "batched_keywords", "3d2d"])
    def test_aligned_rank_layout_autograd(self, case):
        from torch_neuronx.utils import (
            get_logical_neuron_cores,
            use_dynamic_nki_kernels,
            use_tiled_grouped_mm_kernels,
        )

        if use_dynamic_nki_kernels() or use_tiled_grouped_mm_kernels():
            pytest.skip("the aligned path serves _grouped_mm only when both kernel flags are off")
        if case == "odd_columns" and 17 % int(get_logical_neuron_cores()) == 0:
            pytest.skip("17 output columns need no padding at this logical core count")

        def on_neuron(value):
            result = torch.empty_strided(
                value.shape, value.stride(), dtype=value.dtype, device="neuron"
            )
            return result.copy_(value).requires_grad_()

        dtype = torch.bfloat16
        batched = case.startswith("batched")
        a_shape = (8, 24) if case == "odd_columns" else (3, 8, 24)
        b_shape = (3, 24, 24) if batched else (24, 24)
        a_ref = ((torch.arange(prod(a_shape)).reshape(a_shape) % 7 - 3) / 8).to(dtype)
        b_ref = ((torch.arange(prod(b_shape)).reshape(b_shape) % 7 - 3) / 8).to(dtype)[..., :17]
        a, b = on_neuron(a_ref), on_neuron(b_ref)
        a_ref.requires_grad_()
        b_ref.requires_grad_()
        assert b.stride() == b_ref.stride()
        with track_neuron_ops():
            if case == "batched_default":
                result = torch._grouped_mm(a, b)
            elif case == "batched_keywords":
                result = torch._grouped_mm(a, b, offs=None, out_dtype=dtype)
            elif case == "3d2d":
                offs = torch.tensor([7, 7, 17], dtype=torch.int32, device="neuron")
                result = torch._grouped_mm(a, b, offs=offs)
            else:
                offs = torch.tensor([7, 7, 24], dtype=torch.int32, device="neuron")
                result = torch._grouped_mm(a, b, offs=offs)
            assert_op_runs_on_neuron("aten::_grouped_mm")
        if batched:
            reference = torch.stack(
                [left @ right for left, right in zip(a_ref, b_ref, strict=True)]
            )
        elif case == "3d2d":
            reference = torch.cat(
                [
                    a_ref[g] @ b_ref[:, start:end]
                    for g, (start, end) in enumerate([(0, 7), (7, 7), (7, 17)])
                ],
                dim=-1,
            )
        else:
            reference = torch.stack(
                [a_ref[:, start:end] @ b_ref[start:end] for start, end in [(0, 7), (7, 7), (7, 24)]]
            )
        assert result.shape == reference.shape
        assert result.dtype == dtype and result.device == a.device
        torch.testing.assert_close(result.cpu(), reference)
        torch.testing.assert_close((result + 1).cpu(), reference + 1)
        grad = torch.ones((*reference.shape[:-1], 24), dtype=dtype)[..., :17]
        with track_neuron_ops():
            result.backward(on_neuron(grad).detach())
            assert_op_runs_on_neuron("aten::_grouped_mm")
        reference.backward(grad)
        torch.testing.assert_close(a.grad.cpu(), a_ref.grad)
        torch.testing.assert_close(b.grad.cpu(), b_ref.grad)

    @pytest.mark.parametrize(
        "a_dtype,b_dtype",
        [
            (torch.float64, torch.float64),
            (torch.float32, torch.float64),
            (torch.float32, torch.bfloat16),
            (torch.int32, torch.int32),
        ],
        ids=["float64", "mixed_float64", "mixed_bfloat16", "integer"],
    )
    def test_aligned_rejects_unsupported_dtype(self, a_dtype, b_dtype):
        from torch_neuronx.utils import use_dynamic_nki_kernels, use_tiled_grouped_mm_kernels

        if use_dynamic_nki_kernels() or use_tiled_grouped_mm_kernels():
            pytest.skip("the aligned path serves _grouped_mm only when both kernel flags are off")
        a = torch.ones((2, 8, 8), dtype=a_dtype, device="neuron")
        b = torch.ones((2, 8, 8), dtype=b_dtype, device="neuron")
        expected = (
            "requires operands with the same dtype"
            if a_dtype != b_dtype
            else "requires float16, bfloat16 or float32 operands"
        )
        with pytest.raises(RuntimeError, match=expected):
            torch._grouped_mm(a, b)

    @pytest.mark.parametrize(
        "case",
        [
            "int64",
            "strided",
            "wrong_length_2d3d",
            "wrong_length_3d2d",
            "missing_2d3d",
            "given_3d3d",
        ],
    )
    def test_aligned_rejects_invalid_offsets(self, case):
        from torch_neuronx.utils import use_dynamic_nki_kernels, use_tiled_grouped_mm_kernels

        if use_dynamic_nki_kernels() or use_tiled_grouped_mm_kernels():
            pytest.skip("the aligned path serves _grouped_mm only when both kernel flags are off")
        a = torch.ones((16, 8), device="neuron")
        b = torch.ones((2, 8, 8), device="neuron")
        offs = torch.tensor([8, 16], dtype=torch.int32, device="neuron")
        expected = "requires contiguous 1D int32 offsets"
        if case == "int64":
            offs = offs.long()
        elif case == "strided":
            offs = torch.tensor([8, 0, 16, 0], dtype=torch.int32, device="neuron")[::2]
            assert offs.stride() == (2,)
        elif case == "wrong_length_2d3d":
            offs = torch.tensor([8, 12, 16], dtype=torch.int32, device="neuron")
            expected = "batch dimensions must match offsets"
        elif case == "wrong_length_3d2d":
            a = torch.ones((2, 8, 8), device="neuron")
            b = torch.ones((8, 16), device="neuron")
            offs = torch.tensor([4, 8, 16], dtype=torch.int32, device="neuron")
            expected = "batch dimensions must match offsets"
        elif case == "missing_2d3d":
            offs = None
            expected = "requires offsets exactly when an operand is 2D"
        else:
            a = torch.ones((2, 8, 8), device="neuron")
            expected = "requires offsets exactly when an operand is 2D"
        with pytest.raises(RuntimeError, match=expected):
            torch._grouped_mm(a, b, offs)


def flat_counts(t, g, kind):
    """Per-expert row counts that put rows on every boundary of the flat schedule."""
    if kind == "ones":
        counts = [1] * (g - 1) + [t - (g - 1)]
    elif kind == "first_takes_all":
        counts = [t] + [0] * (g - 1)
    elif kind == "last_takes_all":
        counts = [0] * (g - 1) + [t]
    elif kind == "tiny_and_empty":
        counts = [(0, 1, 0, 127, 2, 0, 128, 3)[i % 8] for i in range(g)]
    elif kind == "near_block_edges":
        counts = [(1, 511, 512, 513, 1023, 1024, 1025, 129)[i % 8] for i in range(g)]
    else:
        gen = torch.Generator().manual_seed(7)
        p = torch.softmax(2.5 * torch.randn(g, generator=gen), 0)
        counts = torch.bincount(torch.multinomial(p, t, True, generator=gen), minlength=g).tolist()
    counts[-1] += t - sum(counts)
    assert min(counts) >= 0
    return counts


def _nonfinite_experts(t, expert=None):
    """Experts with a non-finite value: dim 0 of ``t``, or the row owners in ``expert``."""
    bad = ~torch.isfinite(t.float()).flatten(1).all(1)
    owner = torch.arange(t.shape[0]) if expert is None else expert
    return set(owner[bad].tolist())


_FLAT_KINDS = [
    "ones",
    "first_takes_all",
    "last_takes_all",
    "tiny_and_empty",
    "near_block_edges",
    "skew",
]


# CPU reference of the schedule tables that the kernels build on device (``schedule_2d3d`` and
# ``schedule_2d2d`` in ``_grouped_mm_flat.py``). ``TestFlatScheduleOnDevice`` checks them.
def _ref_slots(counts, slots):
    """Map each of ``slots`` work slots to its group and its index in that group.

    Group ``g`` owns ``counts[g]`` consecutive slots. Returns ``(group, index, total)``.
    Slots past ``total`` get the last group and are never run.
    """
    g = counts.shape[0]
    ids = torch.arange(g, dtype=counts.dtype, device=counts.device)
    ends = torch.where(ids[None, :] <= ids[:, None], counts[None, :], 0).sum(1)
    slot = torch.arange(slots, dtype=counts.dtype, device=counts.device)
    group = (ends[None, :] <= slot[:, None]).sum(1).to(counts.dtype).clamp(max=g - 1)
    return group, slot - (ends - counts)[group], ends[-1:]


def _ref_bounds(offs):
    """Return the int32 start and row count of each expert."""
    ends = offs.to(torch.int32)
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    return starts, ends - starts


def _ref_schedule_2d3d(offs, r, block, rb=2, ut=fp._FLAT_U):
    """Schedule tables of the 2Dx3D flat kernel, built on device from ``offs``.

    A block item is ``rb`` runs of ``fp._FLAT_RUN`` rows. Experts with at least ``fp._FLAT_RUN``
    rows run as blocks when ``block`` is set. The other experts with at least one tile run
    as tile items of ``ut`` tiles. Smaller experts run with exact-count DMAs. A run or a
    tile never passes its expert's last row: the last one moves back to end there, and
    unused tile slots repeat it. Returns the tables and their live item counts.
    """
    g = offs.shape[0]
    run = fp._FLAT_RUN
    starts, counts = _ref_bounds(offs)
    zero = torch.zeros_like(counts)
    big = (counts >= run) if block else torch.zeros_like(counts, dtype=torch.bool)
    tiled = (counts >= fp._TILE) & ~big

    item_rows = rb * run
    blocks_per_expert = torch.where(big, (counts + item_rows - 1) // item_rows, zero)
    e, j, n_blocks = _ref_slots(blocks_per_expert, -(-r // item_rows) + min(g, r // run))
    first = j * item_rows
    last = counts[e] - run
    base = [starts[e] + torch.minimum(first + h * run, last) for h in range(rb)]
    blocks = torch.stack([*base, e], 1)

    tiles_per_expert = torch.where(tiled, (counts + fp._TILE - 1) // fp._TILE, zero)
    rows_per_expert = (tiles_per_expert + ut - 1) // ut
    e, j, n_tiles = _ref_slots(rows_per_expert, -(-r // (ut * fp._TILE)) + g + -(-g // ut))
    t = j[:, None] * ut + torch.arange(ut, dtype=j.dtype, device=j.device)
    rows = starts[e, None] + torch.minimum(t * fp._TILE, counts[e, None] - fp._TILE)
    tiles = torch.cat([rows, e[:, None]], 1)

    e, _, n_small = _ref_slots(((counts > 0) & (counts < fp._TILE)).to(counts.dtype), g)
    small = torch.stack([starts[e], counts[e], e], 1)
    return blocks, tiles, small, torch.cat([n_blocks, n_tiles, n_small]).reshape(1, 3)


def _ref_pack(table, n, per):
    """Pack ``per`` items of ``table`` into each row, and return the rows and the row count.

    Slots past the ``n`` live items repeat the last live item. A repeated item writes the
    same values to the same rows.
    """
    rows, width = table.shape
    padded = -(-rows // per) * per
    idx = torch.arange(padded, dtype=n.dtype, device=n.device)
    idx = torch.minimum(idx, n - 1).clamp(min=0)
    return table[idx].reshape(padded // per, per * width), (n + per - 1) // per


def _ref_pack_groups(groups, n, g, per):
    """Pack ``per`` groups into each row of the 2Dx2D table, and return it and the trip count.

    A slot past the live groups counts no rows, so it adds zero, and it stores to the
    scratch slot ``g``.
    """
    rows, width = groups.shape
    padded = -(-rows // per) * per
    live = n.sum()
    idx = torch.arange(padded, dtype=live.dtype, device=live.device)
    pick = groups[idx.clamp(max=rows - 1)]
    zero = torch.zeros_like(pick[:, 0])
    filler = torch.stack([zero + g, pick[:, 1], zero + 1, zero, zero], 1)
    table = torch.where((idx < live)[:, None], pick, filler)
    return table.reshape(padded // per, per * width), (n + per - 1) // per


def _ref_schedule_2d2d(offs, t):
    """Group table of the 2Dx2D flat kernel, built on device from ``offs``.

    Each expert gets ``ceil(count / fp._FLAT_ROWS)`` groups, so an empty expert gets none. The
    last group of an expert stores its sum. The other groups store to the scratch slot ``g``. A
    group window never passes ``offs[-1]`` once ``offs[-1] >= fp._FLAT_ROWS``. Otherwise it
    starts at row 0 and reads rows past ``offs[-1]``, which the kernel masks.
    """
    g = offs.shape[0]
    starts, counts = _ref_bounds(offs)
    groups_per_expert = (counts + fp._FLAT_ROWS - 1) // fp._FLAT_ROWS
    e, j, n_groups = _ref_slots(groups_per_expert, -(-t // fp._FLAT_ROWS) + g)
    base = starts[e] + j * fp._FLAT_ROWS
    window = torch.minimum(base, offs[-1:].to(torch.int32) - fp._FLAT_ROWS).clamp(min=0)
    lo = base - window
    hi = lo + (counts[e] - j * fp._FLAT_ROWS).clamp(min=0, max=fp._FLAT_ROWS)
    store = torch.where(j == groups_per_expert[e] - 1, e, g)
    groups = torch.stack([store, window, (j > 0).to(e.dtype), lo, hi], 1)
    return groups, n_groups.reshape(1, 1)


def _ref_empty_experts(offs):
    """Return int32 ``(g + 1, 1)``: the number of experts with no rows, then their ids."""
    _, counts = _ref_bounds(offs)
    e, _, n = _ref_slots((counts == 0).to(counts.dtype), offs.shape[0])
    return torch.cat([n, e]).reshape(-1, 1)


class TestFlatSchedule:
    """Meta and CPU checks of the flat plan, of the ragged gate for flat calls, and of the table
    properties that let the flat kernels write without a store order."""

    def test_ragged_gate_accepts_flat_wgrad_past_per_expert_tables(self, monkeypatch):
        """The flat 2Dx2D kernel keeps its schedule in HBM, so t does not bound it. The per-expert
        kernel keeps ceil(t / 128)-wide tables in SBUF, so it declines a long enough t."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: 2)
        meta = {"dtype": torch.bfloat16, "device": "meta"}
        offs = torch.empty(32, dtype=torch.int32)

        def call(t):
            return torch.empty((t, 2880), **meta).mT, torch.empty((t, 1440), **meta), offs

        # GPT-OSS wg_gu at t = 341,632, and a t past the per-expert kernel's SBUF tables.
        t, long_t = 341504 + 128, 4 * (341504 + 128)
        for n in (t, long_t):
            assert gm.ragged_grouped_mm_supported(*call(n))
            assert fp._flat_plan(*call(n)) == "2d2d_flat"
        monkeypatch.setattr(gm, "_flat_variant", lambda *args: None)
        assert not gm.ragged_grouped_mm_supported(*call(long_t))

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_ragged_gate_accepts_chunked_flat_shapes(self, lnc, monkeypatch):
        """The flat kernels load these shapes in chunks."""
        from torch_neuronx.python_ops.grouped_mm import ragged_grouped_mm_supported

        monkeypatch.setattr(
            "torch_neuronx.python_ops.grouped_mm.get_logical_neuron_cores", lambda: lnc
        )
        meta = {"dtype": torch.bfloat16, "device": "meta"}

        def gate(a_shape, b_shape, g):
            return ragged_grouped_mm_supported(
                torch.empty(a_shape, **meta),
                torch.empty(b_shape, **meta),
                torch.empty(g, dtype=torch.int32),
            )

        assert gate((512, 16384), (4, 16384, 256), 4)
        assert gate((16384, 2048), (2048, 64), 8)

    @staticmethod
    def _offs(counts):
        return torch.tensor(counts).cumsum(0).to(torch.int32)

    @pytest.mark.parametrize("block", [True, False])
    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    def test_2d3d_writes_stay_in_own_expert(self, kind, block):
        from torch_neuronx.python_ops import grouped_mm as gm

        t, g = 20000, 24
        counts = flat_counts(t, g, kind)
        offs = self._offs(counts)
        blocks, tiles, small, n = _ref_schedule_2d3d(offs, t, block)
        n_blocks, n_tiles, n_small = n[0].tolist()
        starts = [int(offs[e]) - counts[e] for e in range(g)]
        owner = torch.full((t,), -1)
        writes = []
        half = fp._FLAT_ROWS // 2
        for b0, b1, e in blocks[:n_blocks].tolist():
            writes += [(b0, half, e), (b1, half, e)]
        for row in tiles[:n_tiles].tolist():
            writes += [(r, gm._TILE, row[-1]) for r in row[:-1]]
        for base, count, e in small[:n_small].tolist():
            writes.append((base, count, e))
        for base, count, e in writes:
            assert starts[e] <= base and base + count <= starts[e] + counts[e], (base, count, e)
            owner[base : base + count] = e
        expected = torch.repeat_interleave(torch.arange(g), torch.tensor(counts))
        assert torch.equal(owner, expected)

    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    def test_2d2d_groups_cover_each_expert_once(self, kind):
        t, g = 20000, 24
        counts = flat_counts(t, g, kind)
        offs = self._offs(counts)
        groups, n = _ref_schedule_2d2d(offs, t)
        segments, pending = [], []
        assert n.shape == (1, 1)
        for store, window, keep, lo, hi in groups[: int(n)].tolist():
            assert window >= 0 and window + fp._FLAT_ROWS <= t
            assert 0 <= lo <= hi <= fp._FLAT_ROWS
            assert keep == (len(pending) > 0)
            pending += range(window + lo, window + hi)
            if store < g:
                segments.append((store, pending))
                pending = []
            else:
                assert store == g
        assert not pending
        assert [e for e, _ in segments] == [e for e in range(g) if counts[e]]
        for e, rows in segments:
            start = int(offs[e]) - counts[e]
            assert sorted(rows) == list(range(start, start + counts[e]))
        empty = _ref_empty_experts(offs).flatten().tolist()
        assert empty[1 : 1 + empty[0]] == [e for e in range(g) if not counts[e]]

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_2d2d_plan_declines_odd_widths(self, lnc, monkeypatch):
        """The flat 2Dx2D kernel masks rows in 32-bit words, so a call with an odd width
        per core must keep the ragged kernel."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: lnc)
        t, g = 4096, 16
        offs = torch.empty(g, dtype=torch.int32)

        def call(d1, d2):
            a = torch.empty(t, d1, dtype=torch.bfloat16, device="meta").mT
            b = torch.empty(t, d2, dtype=torch.bfloat16, device="meta")
            return a, b, offs

        assert fp._flat_plan(*call(256, 512)) == "2d2d_flat"
        for d1, d2 in [(255, 512), (256, 255 * lnc)]:
            assert fp._flat_plan(*call(d1, d2)) is None
            assert gm.ragged_grouped_mm_supported(*call(d1, d2))
            assert gm._ragged_variant(*call(d1, d2)) == "2d2d"

    @pytest.mark.parametrize("per", [1, 2, 3, 8])
    @pytest.mark.parametrize("rb, ut", [(1, 4), (2, 4), (2, 8)])
    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    def test_2d3d_packed_items_run_once(self, kind, rb, ut, per):
        """Each live item runs, and a padding slot repeats a live item."""

        t, g = 20000, 24
        offs = self._offs(flat_counts(t, g, kind))
        blocks, tiles, _, n = _ref_schedule_2d3d(offs, t, True, rb, ut)
        for table, live in ((blocks, n[0, :1]), (tiles, n[0, 1:2])):
            packed, rows = _ref_pack(table, live, per)
            width = table.shape[1]
            assert packed.shape[1] == per * width
            ran = {tuple(r) for r in packed[: int(rows)].reshape(-1, width).tolist()}
            assert ran == {tuple(r) for r in table[: int(live)].tolist()}

    @pytest.mark.parametrize("per", [1, 2, 3, 4])
    @pytest.mark.parametrize("limit", [None, 900])
    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    def test_2d2d_packed_groups_sum_each_expert_once(self, kind, limit, per):
        """Run the packed table as the kernel does: each expert stores the sum of its rows."""

        # The windows of a short input (offs[-1] < 1024) read rows past offs[-1].
        t, g = 20000, 2 if limit else 24
        counts = flat_counts(limit or t, g, kind)
        offs = self._offs(counts)
        groups, n = _ref_schedule_2d2d(offs, t)
        table, trips = _ref_pack_groups(groups, n, g, per)
        stored, acc = {}, set()
        for row in table[: int(trips)].tolist():
            for store, window, keep, lo, hi in zip(*[iter(row)] * 5, strict=False):
                assert window >= 0 and window + fp._FLAT_ROWS <= t
                acc = (acc if keep else set()) | set(range(window + lo, window + hi))
                if store < g:
                    assert store not in stored
                    stored[store] = acc
        for e in range(g):
            start = int(offs[e]) - counts[e]
            assert stored.get(e, set()) == set(range(start, start + counts[e]))
            assert (e in stored) == (counts[e] > 0)

    @pytest.mark.parametrize(
        "d, d2, expected",
        [
            # Token split up to 1024 output columns, if one 8-tile item fits in SBUF.
            (2048, 192, (2, 4, 4, True)),
            (2304, 1024, (1, 2, 4, True)),
            (1592, 1028, (2, 2, 8, False)),
            (3072, 1024, (1, 1, 8, True)),
            (3080, 1024, (1, 2, 4, False)),
            # Items per iteration and item size at the SBUF limit.
            (2312, 1024, (1, 1, 8, True)),
            (1600, 1028, (1, 3, 4, False)),
            (768, 2048, (3, 3, 8, False)),
            (776, 2048, (2, 4, 4, False)),
            # The register limit, not SBUF, sets the split tile items of a narrow call.
            (256, 512, (4, 6, 4, True)),
        ],
    )
    def test_2d3d_config(self, d, d2, expected):
        assert fp._flat_2d3d_config(d, d2, 2, 2) == expected

    @pytest.mark.parametrize(
        "d1, d2, expected", [(192, 2048, 4), (256, 4376, 2), (256, 4384, 1), (1440, 2880, 2)]
    )
    def test_2d2d_groups_per_iteration(self, d1, d2, expected):
        assert fp._flat_2d2d_groups(d1, d2, 2, 2) == expected

    @pytest.mark.parametrize(
        "d1, d2, expected",
        [
            # Whole row tiles up to the 8 PSUM banks: 2 of 2, 3 of 3, and 2 of 6 (3 column tiles).
            (192, 2048, 2),
            (352, 2048, 3),
            (720, 2880, 2),
            (1440, 2880, 2),
            (384, 3072, 2),
            (384, 6144, 1),
            # More than 8 column tiles per core.
            (256, 9216, 0),
            # The down-projection wgrad in its own order: 8 row tiles of 192 columns per core.
            (2048, 192, 8),
        ],
    )
    def test_2d2d_store_rows(self, d1, d2, expected, monkeypatch):
        monkeypatch.setattr("torch_neuronx.utils.get_platform_target", lambda: "trn2")
        assert fp._flat_2d2d_store_rows(d1, d2, 2) == expected

    @pytest.mark.parametrize(
        "d1, d2, lnc, expected",
        [
            (2048, 192, 2, True),
            (2048, 352, 2, True),
            (512, 256, 2, True),
            (2880, 720, 2, False),
            (384, 128, 2, False),
            (2048, 192, 1, False),
        ],
    )
    def test_2d2d_keeps_order(self, d1, d2, lnc, expected, monkeypatch):
        """A call keeps its operand order if the wider width splits over the cores in whole row
        tiles: 2048 and 512 do over two cores, 2880 and 384 do not."""
        monkeypatch.setattr("torch_neuronx.utils.get_platform_target", lambda: "trn2")
        assert fp._flat_2d2d_keeps_order(d1, d2, lnc, 2) == expected

    @pytest.mark.parametrize("target, on", [("trn1", True), ("trn2", True), ("trn3", False)])
    def test_2d2d_row_stores_and_order_gate(self, target, on, monkeypatch):
        """Whole-row-tile stores and the kept operand order run only before trn3."""
        monkeypatch.setattr("torch_neuronx.utils.get_platform_target", lambda: target)
        assert fp._flat_2d2d_store_rows(192, 2048, 2) == (2 if on else 0)
        assert fp._flat_2d2d_keeps_order(2048, 192, 2, 2) is on

    @pytest.mark.parametrize(
        "r, g, block, ut, s, p_block, p_tile, d, cols, expected",
        [
            # Model shapes: Qwen3 fwd gate/up (tile, split: not unrolled), fwd down (block),
            # GPT-OSS dgrad gate/up, and GPT-OSS fwd gate/up, whose rows are too large.
            (131072, 128, False, 4, 2, 2, 4, 2048, 192, (0, 0)),
            (131072, 128, True, 8, 1, 4, 3, 192, 1024, (16, 0)),
            (65536, 32, False, 4, 1, 1, 2, 1440, 1440, (0, 21)),
            (65536, 32, False, 8, 1, 1, 1, 2880, 720, (0, 0)),
            # The row size limit: 512 PE instructions, and 544.
            (131072, 128, False, 4, 1, 1, 4, 2048, 512, (0, 16)),
            (131072, 128, False, 4, 1, 1, 4, 2049, 512, (0, 0)),
            # One row needs this many rows in the experts that run as tiles or blocks.
            (8 * 127 + 4 * 512, 8, False, 4, 1, 2, 4, 2048, 192, (0, 1)),
            (8 * 127 + 4 * 512 - 1, 8, False, 4, 1, 2, 4, 2048, 192, (0, 0)),
            (8 * 511 + 8 * 1024, 8, True, 8, 2, 4, 6, 256, 512, (1, 0)),
            (8 * 511 + 8 * 1024 - 1, 8, True, 8, 2, 4, 6, 256, 512, (0, 0)),
            # The PE instruction cap, then the row cap.
            (10**7, 8, True, 8, 1, 4, 3, 192, 1024, (42, 0)),
            (10**7, 8, True, 8, 1, 4, 3, 128, 512, (64, 0)),
        ],
    )
    def test_2d3d_unrolled_rows(self, r, g, block, ut, s, p_block, p_tile, d, cols, expected):
        assert fp._flat_unroll_2d3d(r, g, block, ut, s, p_block, p_tile, d, cols) == expected

    @pytest.mark.parametrize(
        "t, p, d1, d2, expected",
        [
            # Qwen3 wgrad, GPT-OSS wgrad down (capped by the PE budget), and GPT-OSS gate/up.
            (131072, 4, 192, 2048, 32),
            (65536, 3, 720, 2880, 18),
            (65536, 2, 1440, 2880, 0),
            # One row needs p groups of 1024 rows.
            (4 * 1024, 4, 256, 256, 1),
            (4 * 1024 - 1, 4, 256, 256, 0),
        ],
    )
    def test_2d2d_unrolled_rows(self, t, p, d1, d2, expected):
        assert fp._flat_unroll_2d2d(t, p, d1, d2, 2) == expected

    @staticmethod
    def _meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    @pytest.mark.parametrize("lnc", [1, 2])
    def test_plan_gates_at_their_thresholds(self, lnc, monkeypatch):
        """Each gate of ``_flat_plan`` at and past its threshold: dtype, expert count, the
        2Dx2D row minimum, the row bound, the 2Dx3D block run (rows and contraction width), and
        the SBUF budget of whole 8-tile items. int64 offsets are taken too. The plans past the
        budget have their own tests."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: lnc)
        m, rows, half = self._meta, fp._FLAT_ROWS, fp._FLAT_ROWS // 2
        offs = torch.empty(16, dtype=torch.int32)

        for dt, want in [(torch.bfloat16, "2d3d_block"), (torch.float16, "2d3d_block")]:
            assert fp._flat_plan(m(4096, 256, dtype=dt), m(16, 256, 512, dtype=dt), offs) == want
        f32 = torch.float32
        assert fp._flat_plan(m(4096, 256, dtype=f32), m(16, 256, 512, dtype=f32), offs) == (
            "2d3d_block"
        )
        assert fp._flat_plan(m(4096, 256, dtype=f32).mT, m(4096, 512, dtype=f32), offs) is None

        for g, want in [(fp._FLAT_MAX_EXPERTS, "2d3d_block"), (fp._FLAT_MAX_EXPERTS + 1, None)]:
            assert (
                fp._flat_plan(m(4096, 256), m(g, 256, 512), torch.empty(g, dtype=torch.int32))
                == want
            )
        assert fp._flat_plan(m(4096, 256), m(16, 256, 512), offs.long()) == "2d3d_block"
        big = fp._FLAT_MAX_ROWS
        for r, want in [(big - 1, "2d3d_block"), (big, None)]:
            assert fp._flat_plan(m(r, 256), m(16, 256, 512), offs) == want
        for t, want in [(big - 1, "2d2d_flat"), (big, None)]:
            assert fp._flat_plan(m(t, 256).mT, m(t, 512), offs) == want
        no_groups = torch.empty(0, dtype=torch.int32)
        assert fp._flat_plan(m(4096, 256), m(0, 256, 512), no_groups) is None
        assert fp._flat_plan(m(4096, 256).mT, m(4096, 512), no_groups) is None

        for t, want in [(rows - 1, None), (rows, "2d2d_flat")]:
            assert fp._flat_plan(m(t, 256).mT, m(t, 512), offs) == want
        assert fp._flat_plan(m(256, rows), m(rows, 512), offs) == "2d2d_flat"

        for r, want in [(half - 1, "2d3d_tile"), (half, "2d3d_block")]:
            assert fp._flat_plan(m(r, 256), m(16, 256, 512), offs) == want
        d = fp._FLAT_BLOCK_MAX_D
        for k, want in [(d, "2d3d_block"), (d + 8, "2d3d_tile")]:
            assert fp._flat_plan(m(4096, k), m(16, k, 512), offs) == want

        def first_over(nbytes, step):
            n = step
            while nbytes(n) <= fp._SBUF_BUDGET:
                n += step
            return n

        step = 256 * lnc
        n2 = first_over(lambda n: fp._flat_2d3d_bytes(2048, n, lnc, 2), step)
        assert fp._flat_plan(m(4096, 2048), m(16, 2048, n2 - step), offs) == "2d3d_tile"
        n2 = first_over(lambda n: fp._flat_2d2d_bytes(256, n, lnc, 2), step)
        assert fp._flat_plan(m(4096, 256).mT, m(4096, n2 - step), offs) == "2d2d_flat"

        # Past the budget with no chunk that fits: the token tile spans more than a free dim,
        # and an odd column count per core.
        for k in (32768, 40000):
            assert fp._flat_plan(m(4096, k), m(16, k, 512), offs) is None
            assert not gm.ragged_grouped_mm_supported(m(4096, k), m(16, k, 512), offs)
        if lnc == 2:
            assert fp._flat_plan(m(4096, 8320).mT, m(4096, 4098), offs) is None

        # One group: the per-expert kernels cannot take it, so a call the flat plan declines
        # is declined.
        one = torch.empty(1, dtype=torch.int32)
        assert gm.ragged_grouped_mm_supported(m(4096, 256).mT, m(4096, 512), one)
        assert not gm.ragged_grouped_mm_supported(
            m(4096, 256, dtype=f32).mT, m(4096, 512, dtype=f32), one
        )

    def test_flat_2d2d_past_its_gate_keeps_the_ragged_gate(self, monkeypatch):
        """A 2Dx2D call that the flat plan takes but ``fits_2d2d`` declines runs the per-expert
        kernel when that kernel fits, as without the flat kernels."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: 1)
        t, d1, d2 = 4096, 2880, 1024
        a, b = self._meta(t, d1).mT, self._meta(t, d2)
        chunks = (t + gm._TILE - 1) // gm._TILE
        for g in (416, 417):
            offs = torch.empty(g, dtype=torch.int32)
            flat = fp.fits_2d2d(a, b, offs, 1)
            ragged = gm._ragged_2d2d_fits(gm._ragged_2d2d_plan(a, b, 1), d1, d2, chunks, g, 1, 2)
            assert fp._flat_plan(a, b, offs) == "2d2d_flat"
            assert flat is (g == 416)
            assert gm._ragged_variant(a, b, offs) == ("2d2d_flat" if flat else "2d2d")
            assert gm.ragged_grouped_mm_supported(a, b, offs) is (flat or ragged)


if _HAS_NKI_GROUPED_MM:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from torch_neuronx.python_ops.nki_kernels import _grouped_mm_flat as fx

    def _copy_out(t):
        out = nl.ndarray(t.shape, nl.int32, nl.shared_hbm)
        nisa.dma_copy(out, t)
        return out

    def _store_counts(*values):
        sb = nl.ndarray((1, len(values)), nl.int32, nl.sbuf)
        nisa.memset(sb, 0)
        for i, v in enumerate(values):
            if v is not None:
                nisa.scalar_store(sb.ap([[len(values), 1], [1, 1]], i), v)
        out = nl.ndarray((1, len(values)), nl.int32, nl.shared_hbm)
        nisa.dma_copy(out, sb)
        return out

    @nki.jit()
    def _schedule_2d3d_tables(offs, r, use_block, ut, per_b, per_t, k_b, k_t):
        blocks, tiles, small, bd = fx.schedule_2d3d(offs, r, use_block, ut, per_b, per_t, k_b, k_t)
        outs = [_copy_out(t) for t in (blocks, tiles, small) if t is not None]
        keys = ("n_blocks", "n_tiles", "n_small", "flag_block", "lo_block", "flag_tile", "lo_tile")
        return (*outs, _store_counts(*(bd.get(k) for k in keys)))

    @nki.jit()
    def _schedule_2d2d_tables(offs, t, per, k):
        groups, empty, bd = fx.schedule_2d2d(offs, t, per, k)
        keys = ("n_groups", "flag", "lo", "n_empty")
        return _copy_out(groups), _copy_out(empty), _store_counts(*(bd.get(k) for k in keys))


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
class TestFlatScheduleOnDevice:
    """The kernels' on-device schedule build gives the CPU reference tables, packing and
    unroll bounds included, on every row that the kernels run. The cases cross one and
    several blocks of 128 experts and of 128 table rows, up to the plan's expert limit."""

    @staticmethod
    def _offs(kind, r, g):
        """Offsets up to ``r`` rows. The fixed patterns run past ``r`` and are cut there."""
        if kind == "partial":
            counts = flat_counts(r // 3, g, "skew")
        elif kind in ("tiny_and_empty", "near_block_edges"):
            counts = flat_counts(1 << 22, g, kind)
        else:
            counts = flat_counts(r, g, kind)
        return torch.tensor(counts).cumsum(0).clamp(max=r).to(torch.int32)

    @pytest.mark.parametrize(
        "g, r",
        [
            (1, 4096),
            (16, 300),
            (32, 65536),
            (128, 20000),
            (129, 20000),
            (512, 131149),
            (768, 196611),
            (1024, 262147),
        ],
    )
    @pytest.mark.parametrize(
        "kind", ["first_takes_all", "tiny_and_empty", "near_block_edges", "skew", "partial"]
    )
    @pytest.mark.parametrize(
        "ut, per_b, per_t, k_b, k_t", [(8, 1, 1, 0, 0), (4, 2, 3, 2, 0), (8, 4, 8, 0, 5)]
    )
    def test_2d3d_tables_match_reference(self, g, r, kind, ut, per_b, per_t, k_b, k_t):
        from torch_neuronx import wrap_nki

        offs = self._offs(kind, r, g)
        for block in (True, False):
            blocks, tiles, small, n = _ref_schedule_2d3d(offs, r, block, 2, ut)
            n_b, n_t, n_s = (int(x) for x in n[0])
            blocks, rows_b = _ref_pack(blocks, n[0, :1], per_b)
            tiles, rows_t = _ref_pack(tiles, n[0, 1:2], per_t)
            got = [
                x.cpu()
                for x in wrap_nki(_schedule_2d3d_tables)(
                    offs.to("neuron"),
                    r=r,
                    use_block=block,
                    ut=ut,
                    per_b=per_b,
                    per_t=per_t,
                    k_b=k_b,
                    k_t=k_t,
                )
            ]
            k_b_run = k_b if block else 0
            want = [int(rows_b) if block else 0, int(rows_t), n_s]
            for k, rows in ((k_b_run, int(rows_b)), (k_t, int(rows_t))):
                flag = int(rows >= k) if k else 0
                want += [flag, flag * k]
            assert got[-1][0].tolist() == want
            tables = got[:-1] if block else [None, *got[:-1]]
            if block and n_b:
                assert torch.equal(tables[0], blocks.to(torch.int32))
            if n_t:
                assert torch.equal(tables[1], tiles.to(torch.int32))
            assert torch.equal(tables[2][:n_s], small[:n_s].to(torch.int32))

    @pytest.mark.parametrize(
        "g, r", [(1, 4096), (16, 1200), (32, 65536), (129, 20000), (512, 131149)]
    )
    @pytest.mark.parametrize(
        "kind", ["first_takes_all", "tiny_and_empty", "near_block_edges", "skew", "partial"]
    )
    @pytest.mark.parametrize("per, k", [(1, 0), (3, 64), (4, 1)])
    def test_2d2d_tables_match_reference(self, g, r, kind, per, k):
        from torch_neuronx import wrap_nki

        offs = self._offs(kind, r, g)
        groups, n = _ref_schedule_2d2d(offs, r)
        table, rows = _ref_pack_groups(groups, n, g, per)
        empty = _ref_empty_experts(offs).flatten()
        got_g, got_e, got_n = (
            x.cpu() for x in wrap_nki(_schedule_2d2d_tables)(offs.to("neuron"), t=r, per=per, k=k)
        )
        flag = int(int(rows) >= k) if k else 0
        assert got_n[0].tolist() == [int(rows), flag, flag * k, int(empty[0])]
        assert torch.equal(got_e[: int(empty[0]), 0], empty[1 : 1 + int(empty[0])].to(torch.int32))
        if int(n):
            # A slot past the live groups adds nothing, whatever its window.
            got_g, table = got_g.reshape(-1, 5), table.reshape(-1, 5).to(torch.int32)
            assert torch.equal(got_g[:, [0, 2, 3, 4]], table[:, [0, 2, 3, 4]])
            live = int(n)
            assert torch.equal(got_g[:live], table[:live])


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.skipif(not _HAS_NKI_GROUPED_MM, reason="NKI grouped_mm not available")
class TestFlatGroupedMM:
    """Flat-schedule kernels through ``torch._grouped_mm``, against the CPU in fp32."""

    T, G = 12288, 16

    @pytest.fixture(autouse=True)
    def _dynamic_kernels(self):
        from torch_neuronx.utils import use_dynamic_nki_kernels

        if not use_dynamic_nki_kernels():
            pytest.skip("the flat kernels serve _grouped_mm only when dynamic kernels are on")

    @pytest.fixture
    def seen(self, monkeypatch):
        """Variants that the dispatcher lowering selects."""
        from torch_neuronx.python_ops import grouped_mm as gm

        seen, select = [], gm._ragged_variant
        monkeypatch.setattr(gm, "_ragged_variant", lambda *a: seen.append(select(*a)) or seen[-1])
        return seen

    @pytest.mark.parametrize(
        "d1, variant", [(256, "2d3d_block"), (1152, "2d3d_tile"), (None, "2d2d_flat")]
    )
    def test_flat_kernel_is_dispatched(self, d1, variant, seen):
        """The dispatcher lowering, not only ``_flat_plan``, selects the flat kernel."""
        from torch_neuronx.python_ops import grouped_mm as gm

        # A row count no other test uses, so the call misses the dispatch cache.
        t = self.T + 3 * gm._TILE
        offs = torch.tensor(flat_counts(t, self.G, "skew")).cumsum(0).to(torch.int32)
        if d1 is None:
            a = torch.randn(t, 256, dtype=torch.bfloat16).to("neuron").mT
            b = torch.randn(t, 512, dtype=torch.bfloat16).to("neuron")
        else:
            a = torch.randn(t, d1, dtype=torch.bfloat16).to("neuron")
            b = torch.randn(self.G, d1, 256, dtype=torch.bfloat16).to("neuron")

        with track_neuron_ops():
            torch._grouped_mm(a, b, offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")
        assert seen == [variant]

    @staticmethod
    def _spy_op(monkeypatch, name):
        """Record the arguments of each call of a flat kernel op, and return them and the op."""
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.python_ops.nki_kernels import grouped_mm_flat as ops

        seen, op = [], getattr(ops, name)
        monkeypatch.setattr(ops, name, lambda *args: seen.append(args) or op(*args))
        monkeypatch.setattr(gm, "_RAGGED_KERNELS", {})
        return seen, op

    @staticmethod
    def _stationary_width(d1, d2):
        """Width of the 2Dx2D kernel's stationary operand for ``a`` of ``d1`` rows and ``b`` of
        ``d2`` columns: the narrower one, unless the call keeps its operand order."""
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        return d1 if d1 <= d2 or fp._flat_2d2d_keeps_order(d1, d2, lnc, 2) else d2

    @staticmethod
    def _need_before_trn3():
        if fp._trn3_or_later():
            pytest.skip("the 2Dx2D kernel stores whole output row tiles only before trn3")

    @staticmethod
    def _need_lnc2():
        from torch_neuronx.utils import get_logical_neuron_cores

        if int(get_logical_neuron_cores()) != 2:
            pytest.skip("the thresholds below are set for two logical cores")

    @pytest.mark.parametrize(
        "k, n, config",
        [
            # Token split at and past 1024 output columns, and at the SBUF limit of a split.
            (2304, 1024, (1, 2, 4, True)),
            (1592, 1028, (2, 2, 8, False)),
            (3072, 1024, (1, 1, 8, True)),
            (3080, 1024, (1, 2, 4, False)),
            # Tile items per iteration and tile item size at the SBUF limit.
            (2312, 1024, (1, 1, 8, True)),
            (1600, 1028, (1, 3, 4, False)),
            # Block items per iteration at the SBUF limit, and a split block call with tile
            # items at the register limit.
            (768, 2048, (3, 3, 8, False)),
            (776, 2048, (2, 4, 4, False)),
            (256, 512, (4, 6, 4, True)),
        ],
    )
    def test_flat_2d3d_items_per_iteration(self, k, n, config, monkeypatch):
        """Each item count, item size and core split runs, and it gives the same values as
        one 8-tile item per iteration with the columns split across the cores."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 8192
        counts = [127, 128, 511, 512, 1, 0, 1023, 0]
        counts[-1] += r - sum(counts)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        variant = fp._flat_plan(a_n, b_n, offs_n)
        assert variant == ("2d3d_block" if k <= fp._FLAT_BLOCK_MAX_D else "2d3d_tile")

        result = torch._grouped_mm(a_n, b_n, offs_n).cpu()

        assert seen, "the flat 2Dx3D kernel did not run"
        p_block, p_tile, ut, split = config
        _, _, _, _, ut_seen, *ran = seen[0]
        assert ut_seen == ut and tuple(ran[:3]) == (p_block, p_tile, split)
        monkeypatch.setattr(fp, "_flat_2d3d_config", lambda *args: (1, 1, fp._FLAT_U, False))
        assert torch.equal(result, gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu())
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "d1, d2, groups, swap",
        [
            (256, 4376, 2, False),
            (256, 4384, 1, False),
            # The wider width keeps its order if it splits over the cores in whole row tiles.
            (512, 256, 4, False),
            (2880, 720, 3, True),
            (256, 256, 4, False),
        ],
    )
    def test_flat_2d2d_groups_per_iteration(self, d1, d2, groups, swap, monkeypatch):
        """Each group count runs, a swap puts the narrower width on the stationary side, and both
        give the same values as one group per iteration without the swap."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, op = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        torch.manual_seed(0)
        # A row count no other test uses, so the call misses the dispatch cache.
        t = self.T + 15 * gm._TILE
        tokens = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        offs = torch.tensor(flat_counts(t, self.G, "near_block_edges")).cumsum(0).to(torch.int32)
        tokens_n, b_n, offs_n = tokens.to("neuron"), b.to("neuron"), offs.to("neuron")

        result = torch._grouped_mm(tokens_n.mT, b_n, offs_n).cpu()

        assert seen, "the flat 2Dx2D kernel did not run"
        stationary, _, _, p, *_ = seen[0]
        assert p == groups
        # From trn3 on, every call with d1 > d2 swaps.
        swap = swap or (d1 > d2 and fp._trn3_or_later())
        assert stationary.shape[1] == (d2 if swap else d1)
        one = op(tokens_n, b_n, offs_n, 1, 0, 0, 0, 0)[:-1].cpu()
        assert torch.equal(result, one)
        expected = torch._grouped_mm(tokens.float().mT, b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "k, n, counts",
        [
            # Tile calls: full 128-element chunks, a 64-element last chunk, and a split call.
            (2880, 1440, None),
            (2048, 192, None),
            # Block calls whose experts of 128 to 511 rows run as tile items, with full chunks
            # and with a 72-element last chunk.
            (256, 512, [127, 128, 511, 512, 1, 0, 1023, 300]),
            (200, 512, [127, 128, 511, 512, 1, 0, 1023, 300]),
        ],
    )
    def test_flat_2d3d_tokens_by_dma_transpose(self, k, n, counts, monkeypatch):
        """Token tiles loaded by DMA transpose straight into the matmul layout give the same
        bits as the PE transpose path."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 8192
        counts = counts or flat_counts(r, 8, "near_block_edges")
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        variant = fp._flat_plan(a_n, b_n, offs_n)
        assert variant in ("2d3d_block", "2d3d_tile")

        # Call the lowering directly: the dispatcher caches a traced call by shape.
        monkeypatch.setattr(fp, "_flat_a_t", lambda a: True)
        result = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()

        assert seen and seen[-1][12] is True
        monkeypatch.setattr(fp, "_flat_a_t", lambda a: False)
        pe = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()
        assert seen[-1][12] is False
        assert torch.equal(result[:lim].view(torch.int16), pe[:lim].view(torch.int16))
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result[:lim], expected[:lim])

    @pytest.mark.parametrize(
        "k, n, counts",
        [
            # Tile loop (k > 1024): 0 rows, 1 row, an odd row count, and 2 rows of one item per
            # core split into two half-tile sets.
            (1152, 256, [100, 27, 1, 0, 0, 0, 0, 127]),
            (1152, 256, [512, 0, 0, 0, 0, 0, 0, 0]),
            (1152, 256, [512] * 6 + [0, 300]),
            (2880, 1440, [1024, 0, 0, 0, 0, 0, 0, 1024]),
            # Block loop (k <= 1024): 0 rows (only tile and small experts), 1 row, an odd row
            # count.
            (256, 512, [300, 200, 1, 0, 0, 0, 0, 127]),
            (256, 512, [1024, 0, 0, 0, 0, 0, 0, 0]),
            (256, 512, [1024] * 5 + [0, 0, 17]),
            # Empty tables with offs[-1] below one block run or one tile: the read-ahead row
            # must stay inside ``a``.
            (256, 512, [300, 100, 0, 0, 0, 0, 0, 0]),
            (1152, 256, [50, 0, 0, 0, 0, 0, 0, 0]),
        ],
    )
    def test_flat_2d3d_two_rows_per_iteration(self, k, n, counts, monkeypatch):
        """With two table rows per iteration and a prefetched buffer set, and a loop of 0 or 1
        iterations for a last odd row, every row count, including none and one, gives the bits
        of one row per iteration and the CPU values."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 8192
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        variant = fp._flat_plan(a_n, b_n, offs_n)
        assert variant == ("2d3d_block" if k <= fp._FLAT_BLOCK_MAX_D else "2d3d_tile")

        # Call the lowering directly: the dispatcher caches a traced call by shape.
        monkeypatch.setattr(fp, "_flat_x2", lambda: True)
        result = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()

        assert seen and seen[-1][13] is True
        _, _, _, _, ut, p_block, p_tile, *_, col_chunk, _, _, _, _, _ = seen[-1]
        if variant == "2d3d_block":
            assert p_block >= 2
        else:
            assert (p_tile >= 2 or ut >= 2) and not col_chunk
        monkeypatch.setattr(fp, "_flat_x2", lambda: False)
        one = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()
        assert seen[-1][13] is False
        assert torch.equal(result[:lim].view(torch.int16), one[:lim].view(torch.int16))
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result[:lim], expected[:lim])

    @pytest.mark.parametrize(
        "k, n, counts",
        [
            # Tile loop (k > 1024): 0 rows, 1 row (also with split items), 2 rows and 3 rows.
            (1152, 256, [100, 27, 1, 0, 0, 0, 0, 127]),
            (1152, 256, [512, 0, 0, 0, 0, 0, 0, 0]),
            (1152, 256, [512] * 6 + [0, 300]),
            (2880, 1440, [1024, 0, 0, 0, 0, 0, 0, 1024]),
            (2048, 192, [1024] * 3 + [0, 700, 0, 0, 129]),
            (2880, 1440, [1024] * 3 + [0] * 5),
            # Block loop (k <= 1024): 0 rows (only tile and small experts) and 1 row of 4 items,
            # then 3 and 4 rows of 3 items with 1 row unrolled: the loop runs 2 rows, and 2 rows
            # plus a last odd row.
            (256, 512, [300, 200, 1, 0, 0, 0, 0, 127]),
            (256, 512, [1024, 0, 0, 0, 0, 0, 0, 0]),
            (256, 512, [1024] * 5 + [0, 0, 17]),
            (640, 2048, [1100] * 4 + [0] * 4),
            (640, 2048, [1100] * 6 + [0, 0]),
            # Empty tables with offs[-1] below one block run or one tile.
            (256, 512, [300, 100, 0, 0, 0, 0, 0, 0]),
            (1152, 256, [50, 0, 0, 0, 0, 0, 0, 0]),
        ],
    )
    def test_flat_2d3d_two_full_rows_per_iteration(self, k, n, counts, monkeypatch):
        """Run two full table rows per iteration, with the hardware DGE for the table rows. A
        loop of 0 or 1 iterations runs a last odd row. Every row count, including none and one,
        gives the bits of one row per iteration and the CPU values."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 8192
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        variant = fp._flat_plan(a_n, b_n, offs_n)
        assert variant == ("2d3d_block" if k <= fp._FLAT_BLOCK_MAX_D else "2d3d_tile")

        # Call the lowering directly: the dispatcher caches a traced call by shape.
        monkeypatch.setattr(fp, "_trn3_or_later", lambda: False)
        result = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()

        block = variant == "2d3d_block"
        assert seen and seen[-1][13:] == (False, block, True, True)
        monkeypatch.setattr(fp, "_flat_u2", lambda block, p_block: (False, False))
        monkeypatch.setattr(fp, "_flat_hw_rows", lambda: False)
        one = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()
        assert seen[-1][13:] == (False, False, False, False)
        assert torch.equal(result[:lim].view(torch.int16), one[:lim].view(torch.int16))
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result[:lim], expected[:lim])

    @pytest.mark.parametrize(
        "k, n, p_block, on",
        [
            # Block items per row above, at and below _FLAT_U2_BLOCKS: 4, 3 and 2.
            (256, 512, 4, True),
            (640, 2048, 3, True),
            (1024, 2048, 2, False),
        ],
    )
    def test_flat_2d3d_two_full_block_rows_threshold(self, k, n, p_block, on, monkeypatch):
        """On trn2 a block call runs two full rows per iteration only with _FLAT_U2_BLOCKS or
        more items per block row. Both sides of the threshold give the CPU values."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        monkeypatch.setattr(fp, "_trn3_or_later", lambda: False)
        torch.manual_seed(0)
        r = 8192
        offs = torch.tensor([1024] * 5 + [0, 600, 17]).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d3d_block"

        result = gm._ragged_fn("2d3d_block")(a_n, b_n, offs_n).cpu()

        assert seen[-1][5] == p_block and seen[-1][14:17] == (on, on, True)
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result[:lim], expected[:lim])

    @pytest.mark.parametrize("target, on", [("trn1", True), ("trn2", True), ("trn3", False)])
    def test_flat_2d3d_two_full_rows_gate(self, target, on, monkeypatch):
        """Two full rows per iteration and the hardware DGE for the table rows run only before
        trn3, and a block call needs _FLAT_U2_BLOCKS items per block row."""
        monkeypatch.setattr("torch_neuronx.utils.get_platform_target", lambda: target)
        assert fp._flat_u2(False, 1) == (False, on)
        assert fp._flat_u2(True, fp._FLAT_U2_BLOCKS) == (on, on)
        assert fp._flat_u2(True, fp._FLAT_U2_BLOCKS - 1) == (False, False)
        assert fp._flat_hw_rows() is on

    @pytest.mark.parametrize("target, on", [("trn1", False), ("trn2", False), ("trn3", True)])
    def test_flat_2d3d_tokens_by_dma_transpose_gate(self, target, on, monkeypatch):
        """Only 2-byte tokens load by DMA transpose, only from trn3 on, and not when HostCC runs
        DMA transposes on the PE. Two rows per iteration also run only from trn3 on."""
        import torch_neuronx.utils as tu

        monkeypatch.setattr(tu, "get_platform_target", lambda: target)
        monkeypatch.delenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", raising=False)
        for dtype, want in [(torch.bfloat16, on), (torch.float16, on), (torch.float32, False)]:
            assert fp._flat_a_t(torch.empty(256, 2048, dtype=dtype, device="meta")) is want
        monkeypatch.setenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "true")
        assert fp._flat_a_t(torch.empty(256, 2048, dtype=torch.bfloat16, device="meta")) is False
        assert fp._flat_x2() is on

    @pytest.mark.parametrize(
        "k, n, layout, w_t",
        [
            # A transposed view with n a multiple of 16 rows per core loads W by DMA transpose.
            (2048, 192, "mT", True),
            (256, 512, "mT", True),
            # Past the row alignment, or a contiguous b: the copy path.
            (2048, 200, "mT", False),
            (2048, 192, "contiguous", False),
        ],
    )
    def test_flat_2d3d_transposed_weight(self, k, n, layout, w_t, monkeypatch):
        """A forward call with ``b = W.mT`` reads W in its stored layout, and it gives the
        same values as the call with a contiguous copy of ``b``."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 8192
        offs = torch.tensor(flat_counts(r, 8, "near_block_edges")).cumsum(0).to(torch.int32)
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        w = torch.randn(8, n, k, dtype=torch.bfloat16) / sqrt(k)
        a_n, w_n, offs_n = a.to("neuron"), w.to("neuron"), offs.to("neuron")
        b_n = w_n.mT if layout == "mT" else w_n.mT.contiguous()
        variant = fp._flat_plan(a_n, b_n, offs_n)

        # Call the lowering directly: the dispatcher caches a traced call by shape.
        result = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()

        assert seen, "the flat 2Dx3D kernel did not run"
        _, b_seen, *_, seen_w_t, _, _, _, _, _, _, _, _ = seen[0]
        assert seen_w_t == w_t
        assert tuple(b_seen.shape) == ((8, n, k) if w_t else (8, k, n))
        assert torch.equal(result, torch._grouped_mm(a_n, b_n, offs_n).cpu())
        copied = gm._ragged_fn(variant)(a_n, w_n.mT.contiguous(), offs_n).cpu()
        assert torch.equal(result, copied)
        expected = torch._grouped_mm(a.float(), w.float().mT, offs).to(torch.bfloat16)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "k, n, counts, unrolled",
        [
            # Tile table, 3 unrolled rows of 4 items of 4 tiles: 4 rows, exactly 3, and 2.
            (1152, 1152, [1024] * 8, 1),
            (1152, 1152, [1024] * 6 + [0] * 2, 1),
            (1152, 1152, [1024] * 4 + [0] * 4, 0),
            # Block table, 3 unrolled rows of 8 blocks: 4 rows, exactly 3, and 2.
            (256, 512, [4096] * 8, 1),
            (256, 512, [3072] * 8, 1),
            (256, 512, [2048] * 8, 0),
        ],
    )
    def test_flat_2d3d_unrolled_rows(self, k, n, counts, unrolled, monkeypatch):
        """The unrolled rows run only if the table has that many rows, and both paths give
        the same values as the loop alone."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        r = 32768 if k <= fp._FLAT_BLOCK_MAX_D else 8192
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        a = torch.randn(r, k, dtype=torch.bfloat16) / sqrt(k)
        b = torch.randn(8, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        variant = fp._flat_plan(a_n, b_n, offs_n)

        result = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()[:lim]

        assert seen, "the flat 2Dx3D kernel did not run"
        _, _, _, block, ut, p_block, p_tile, split, _, k_block, k_tile, *_ = seen[0]
        assert (k_block, k_tile) == ((3, 0) if block else (0, 3))
        # The kernel runs the unrolled rows if its table has at least 3 rows.
        n_items = _ref_schedule_2d3d(offs, r, block, 2, ut)[3][0]
        per = (2 if split else 1) * (p_block if block else p_tile)
        assert int(-(-int(n_items[0 if block else 1]) // per) >= 3) == unrolled
        monkeypatch.setattr(fp, "_FLAT_UNROLL_ROWS", 0)
        loop = gm._ragged_fn(variant)(a_n, b_n, offs_n).cpu()[:lim]
        assert seen[-1][9:11] == (0, 0)
        assert torch.equal(result, loop)
        assert torch.equal(result, torch._grouped_mm(a_n, b_n, offs_n).cpu()[:lim])
        expected = torch._grouped_mm(a.float(), b.float(), offs)[:lim].to(torch.bfloat16)
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        "counts, unrolled",
        # 3 unrolled rows of 4 groups: 6 rows, exactly 3 rows (12 groups), and 2 rows.
        [(None, 1), ([1024] * 12, 1), ([1024] * 8, 0)],
    )
    def test_flat_2d2d_unrolled_rows(self, counts, unrolled, monkeypatch):
        """The unrolled rows of the first loop run only if it has that many rows, and both
        paths give the same values as the loop alone."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        torch.manual_seed(0)
        t = self.T + 9 * gm._TILE
        counts = counts or flat_counts(t, self.G, "near_block_edges")
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        tokens = torch.randn(t, 256, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, 256, dtype=torch.bfloat16) / sqrt(t)
        tokens[lim:] = float("nan")
        tokens_n, b_n, offs_n = tokens.to("neuron"), b.to("neuron"), offs.to("neuron")

        result = gm._ragged_fn("2d2d_flat")(tokens_n.mT, b_n, offs_n).cpu()

        assert seen, "the flat 2Dx2D kernel did not run"
        *_, p, k, _, _, _ = seen[0]
        assert (p, k) == (4, 3)
        # The kernel runs the unrolled rows if its table has at least 3 rows of 4 groups.
        _, n_groups = _ref_schedule_2d2d(offs, t)
        assert int(-(-int(n_groups) // p) >= k) == unrolled
        monkeypatch.setattr(fp, "_FLAT_UNROLL_ROWS", 0)
        loop = gm._ragged_fn("2d2d_flat")(tokens_n.mT, b_n, offs_n).cpu()
        assert seen[-1][-3] == 0
        assert torch.equal(result, loop)
        monkeypatch.undo()
        assert torch.equal(result, torch._grouped_mm(tokens_n.mT, b_n, offs_n).cpu())
        ref = torch._grouped_mm(tokens[:lim].float().mT, b[:lim].float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result, ref)

    @pytest.mark.parametrize("kind", ["tiny_and_empty", "near_block_edges"])
    def test_ragged_2d3d_kernel_when_flat_declines(self, kind, monkeypatch):
        """Keep the per-expert kernel covered in bf16: the flat plan takes most calls."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "_flat_variant", lambda *a: None)
        t = self.T + 5 * gm._TILE
        a = torch.randn(t, 256, dtype=torch.bfloat16) / sqrt(256)
        b = torch.randn(self.G, 256, 512, dtype=torch.bfloat16) / sqrt(256)
        offs = torch.tensor(flat_counts(t, self.G, kind)).cumsum(0).to(torch.int32)

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    @pytest.mark.parametrize("d1, d2", [(256, 512), (1152, 256)])
    def test_flat_2d3d(self, kind, d1, d2):
        torch.manual_seed(0)
        a = torch.randn(self.T, d1, dtype=torch.bfloat16) / sqrt(d1)
        b = torch.randn(self.G, d1, d2, dtype=torch.bfloat16) / sqrt(d1)
        offs = torch.tensor(flat_counts(self.T, self.G, kind)).cumsum(0).to(torch.int32)
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == ("2d3d_block" if d1 <= 1024 else "2d3d_tile")

        result = torch._grouped_mm(a_n, b_n, offs_n)

        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("kind", _FLAT_KINDS)
    def test_flat_2d2d(self, kind):
        torch.manual_seed(0)
        tokens = torch.randn(self.T, 256, dtype=torch.bfloat16) / sqrt(self.T)
        b = torch.randn(self.T, 512, dtype=torch.bfloat16) / sqrt(self.T)
        offs = torch.tensor(flat_counts(self.T, self.G, kind)).cumsum(0).to(torch.int32)
        a_n, b_n, offs_n = tokens.to("neuron").mT, b.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d2d_flat"

        result = torch._grouped_mm(a_n, b_n, offs_n)

        expected = torch._grouped_mm(tokens.float().mT, b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize(
        "kind, limit",
        [(kind, None) for kind in _FLAT_KINDS]
        + [("skew", 700), ("skew", 3000), ("ones", 1024)]
        + [("empty_ends", None), ("empty_ends", 700)],
    )
    @pytest.mark.parametrize("d1, d2", [(256, 512), (512, 256)])
    def test_flat_2d2d_exact_per_expert(self, d1, d2, kind, limit, chunked, monkeypatch):
        """With operands in {-1, 0, 1}, each expert's sum is an exact integer, so one row
        added to the wrong expert changes the result. A tolerance can miss that row. Empty
        experts sit first, last, and in the middle. ``chunked`` runs the output in passes."""
        from torch_neuronx.python_ops import grouped_mm as gm

        gen = torch.Generator().manual_seed(0)

        def ternary(rows, cols):
            v = torch.randint(0, 8, (rows, cols), generator=gen)
            return ((v == 1).int() - (v == 0).int()).to(torch.bfloat16)

        t, g = self.T, self.G
        if kind == "empty_ends":
            live = [i for i in range(2, g - 2) if i % 3]
            counts = [0] * g
            for i in live:
                counts[i] = (limit or t) // len(live)
            counts[live[0]] += (limit or t) - sum(counts)
        else:
            counts = flat_counts(limit or t, g, kind)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        tokens, b = ternary(t, d1), ternary(t, d2)
        expected = torch._grouped_mm(tokens.float().mT, b.float(), offs)
        # bf16 holds each integer up to 256 exactly, and fp32 holds each partial sum.
        assert expected.abs().max() <= 256
        a_n, b_n, offs_n = tokens.to("neuron").mT, b.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d2d_flat"
        if chunked:
            self._need_lnc2()
            seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
            monkeypatch.setattr(fp, "_flat_2d2d_bytes", lambda *args: gm._SBUF_BUDGET + 1)
            monkeypatch.setattr(fp, "_flat_2d2d_chunks", lambda *args: (128, 256))
            result = gm._ragged_fn("2d2d_flat")(a_n, b_n, offs_n).cpu().float()
            assert seen[0][-3:-1] == (128, 256)
        else:
            result = torch._grouped_mm(a_n, b_n, offs_n).cpu().float()

        wrong = (result != expected).flatten(1).any(1).nonzero().flatten().tolist()
        assert not wrong, f"experts {wrong} differ from the exact sum of their rows"

    @pytest.mark.parametrize("kind", ["skew", "near_block_edges"])
    @pytest.mark.parametrize(
        "d1, d2, store_rows",
        [
            (192, 2048, 2),
            (352, 2048, 3),
            (1440, 2880, 2),
            (384, 6144, 1),
            (128, 9216, 0),
            (2048, 192, 8),
        ],
    )
    def test_flat_2d2d_stores_whole_row_tiles(self, d1, d2, store_rows, kind, monkeypatch):
        """The kernel stores ``store_rows`` whole output row tiles with one DMA, as many as the
        8 PSUM banks hold: 1 of 3 at 6 column tiles per core and none at 9. Each expert's sum is
        exact, and the same as with 512-column stores."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        self._need_before_trn3()
        gen = torch.Generator().manual_seed(0)

        def ternary(rows, cols):
            v = torch.randint(0, 8, (rows, cols), generator=gen)
            return ((v == 1).int() - (v == 0).int()).to(torch.bfloat16)

        t = self.T
        offs = torch.tensor(flat_counts(t, self.G, kind)).cumsum(0).to(torch.int32)
        tokens, b = ternary(t, d1), ternary(t, d2)
        expected = torch._grouped_mm(tokens.float().mT, b.float(), offs)
        assert expected.abs().max() <= 256
        a_n, b_n, offs_n = tokens.to("neuron").mT, b.to("neuron"), offs.to("neuron")

        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        result = gm._ragged_fn("2d2d_flat")(a_n, b_n, offs_n).cpu()
        assert seen[0][-1] == store_rows
        wrong = (result.float() != expected).flatten(1).any(1).nonzero().flatten().tolist()
        assert not wrong, f"experts {wrong} differ from the exact sum of their rows"
        if store_rows:
            monkeypatch.setattr(fp, "_flat_2d2d_store_rows", lambda *args: 0)
            seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
            tiles = gm._ragged_fn("2d2d_flat")(a_n, b_n, offs_n).cpu()
            assert seen[0][-1] == 0
            assert torch.equal(result.view(torch.int16), tiles.view(torch.int16))

    def test_flat_2d2d_row_stores_at_the_expert_limit(self, monkeypatch):
        """At the expert limit and at the SBUF budget (the GPT-OSS gate/up widths, 2 groups per
        iteration), the bf16 copy of 2 output row tiles fits in the headroom next to the schedule
        build. Experts across the routing match the CPU."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        self._need_before_trn3()
        torch.manual_seed(0)
        g, t, d1, d2 = fp._FLAT_MAX_EXPERTS, 4096 + 3 * gm._TILE, 1440, 2880
        assert fp._flat_2d2d_groups(d1, d2, 2, 2) == 2
        assert fp._flat_2d2d_groups(d1 + 128, d2, 2, 2) == 1
        counts = flat_counts(t, g, "skew")
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")

        result = gm._ragged_fn("2d2d_flat")(a.to("neuron").mT, b.to("neuron"), offs.to("neuron"))

        assert seen[0][3] == 2 and seen[0][-1] == 2
        ends = offs.tolist()
        live = [e for e in range(g) if counts[e]]
        for e in sorted({0, g - 1, *live[:: len(live) // 8], live[-1]}):
            lo, hi = (ends[e - 1] if e else 0), ends[e]
            expected = (a[lo:hi].float().mT @ b[lo:hi].float()).to(torch.bfloat16)
            torch.testing.assert_close(result[e].cpu(), expected)

    @pytest.mark.parametrize("offs_dtype", [torch.int32, torch.int64])
    @pytest.mark.parametrize("empty", [(6,), (0,), (15,), (0, 6, 15)])
    @pytest.mark.parametrize("swap", [True, False])
    def test_flat_2d2d_empty_expert_slot_is_zero(self, swap, empty, offs_dtype):
        """An empty expert's weight gradient is exactly zero, on a NaN-filled output block.

        The shape class of the GPT-OSS down-projection wgrad: ``a = x.mT`` with stride
        ``(1, K)``, ``offs[-1] == R``, and with ``swap`` the wider side first, so the kernel
        computes the transposed result. Rows of each operand are random, so a slot left
        unwritten shows NaN or garbage.
        """
        torch.manual_seed(0)
        t, g, k, n = 8192, self.G, 2880, 720
        counts = [0 if e in empty else 1 for e in range(g)]
        live = sum(counts)
        counts = [c * (t // live) for c in counts]
        counts[next(e for e in range(g) if e not in empty)] += t - sum(counts)
        offs = torch.tensor(counts).cumsum(0).to(offs_dtype)
        x = torch.randn(t, k, dtype=torch.bfloat16) / sqrt(t)
        grad = torch.randn(t, n, dtype=torch.bfloat16) / sqrt(t)
        x_n, grad_n, offs_n = x.to("neuron"), grad.to("neuron"), offs.to("neuron")
        a_n, b_n = (x_n.mT, grad_n) if swap else (grad_n.mT, x_n)
        a, b = (x.float().mT, grad.float()) if swap else (grad.float().mT, x.float())
        expected = torch._grouped_mm(a, b, offs.to(torch.int32))
        d1, d2 = a.shape[0], b.shape[1]
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d2d_flat"

        for _ in range(2):
            for shape in ((g + 1, d1, d2), (g + 1, d2, d1), (g, d1, d2)):
                junk = torch.full(shape, float("nan"), dtype=torch.bfloat16, device="neuron")
                torch_neuronx.synchronize()
                del junk
            result = torch._grouped_mm(a_n, b_n, offs_n).cpu()
            for e in empty:
                assert (result[e] == 0).all(), f"empty expert {e} has a nonzero weight gradient"
            assert not result.isnan().any()
            torch.testing.assert_close(result, expected.to(torch.bfloat16))

    @pytest.mark.parametrize("kind", ["2d3d", "2d2d"])
    def test_flat_many_experts_at_the_sbuf_budget(self, kind, seen):
        """At the expert limit, with the widest call that the SBUF gate admits, the flat
        kernel runs: the schedule build fits in the headroom over the budget."""
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        torch.manual_seed(0)
        g, t = fp._FLAT_MAX_EXPERTS, 4096 + 3 * gm._TILE
        offs = torch.tensor(flat_counts(t, g, "skew")).cumsum(0).to(torch.int32)
        if kind == "2d3d":
            d, d2 = 128, 256
            while fp._flat_2d3d_bytes(d + 128, d2, lnc, 2) <= fp._SBUF_BUDGET:
                d += 128
            a = torch.randn(t, d, dtype=torch.bfloat16) / sqrt(d)
            b = torch.randn(g, d, d2, dtype=torch.bfloat16) / sqrt(d)
            a_n, ref_a, want = a.to("neuron"), a.float(), "2d3d_tile"
        else:
            d1, d2 = 256, 256 * lnc
            while fp._flat_2d2d_bytes(d1, d2 + 256 * lnc, lnc, 2) <= fp._SBUF_BUDGET:
                d2 += 256 * lnc
            a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
            b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
            a_n, ref_a, want = a.to("neuron").mT, a.float().mT, "2d2d_flat"

        result = torch._grouped_mm(a_n, b.to("neuron"), offs.to("neuron"))

        assert seen == [want]
        expected = torch._grouped_mm(ref_a, b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    def test_flat_past_the_sbuf_budget_keeps_ragged(self, seen):
        """One step past the widest 2Dx3D call that the SBUF gate admits, the flat kernels
        decline the call and the result still matches the CPU."""
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        torch.manual_seed(0)
        g, t = 64, 4096 + 3 * gm._TILE
        offs = torch.tensor(flat_counts(t, g, "skew")).cumsum(0).to(torch.int32)
        d, d2 = 128, 256
        while fp._flat_2d3d_bytes(d, d2, lnc, 2) <= fp._SBUF_BUDGET:
            d += 128
        a = torch.randn(t, d, dtype=torch.bfloat16) / sqrt(d)
        b = torch.randn(g, d, d2, dtype=torch.bfloat16) / sqrt(d)
        assert fp._flat_plan(a.to("neuron"), b.to("neuron"), offs.to("neuron")) is None

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert not any(str(v).startswith("2d3d_") for v in seen)
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    def test_flat_2d2d_past_the_sbuf_budget_runs_in_passes(self, monkeypatch):
        """One step past the widest 2Dx2D call that fits in one pass, the flat kernel computes
        the output in passes and the result matches the CPU."""
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        variants = []
        select = gm._ragged_variant
        monkeypatch.setattr(
            gm, "_ragged_variant", lambda *a: variants.append(select(*a)) or variants[-1]
        )
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        torch.manual_seed(0)
        g, t = 64, 4096 + 3 * gm._TILE
        offs = torch.tensor(flat_counts(t, g, "skew")).cumsum(0).to(torch.int32)
        d1, d2 = 256, 256 * lnc
        while fp._flat_2d2d_bytes(d1, d2, lnc, 2) <= fp._SBUF_BUDGET:
            d2 += 256 * lnc
        a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)

        result = torch._grouped_mm(a.to("neuron").mT, b.to("neuron"), offs.to("neuron"))

        assert variants == ["2d2d_flat"]
        assert seen[0][-3:-1] == fp._flat_2d2d_chunks(d1, d2, lnc, 2)
        expected = torch._grouped_mm(a.float().mT, b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("kind", ["2d3d", "2d2d"])
    def test_flat_past_the_expert_limit_keeps_ragged(self, kind):
        """One expert past the limit, the dispatcher selects the per-expert kernel. The call
        does not run here: the per-expert compile at 1025 experts takes 15 to 40 minutes."""
        from torch_neuronx.python_ops import grouped_mm as gm

        g, t = fp._FLAT_MAX_EXPERTS + 1, 4096
        offs = torch.tensor(flat_counts(t, g, "skew")).cumsum(0).to(torch.int32).to("neuron")
        if kind == "2d3d":
            a = torch.randn(t, 128, dtype=torch.bfloat16).to("neuron")
            b = torch.randn(g, 128, 256, dtype=torch.bfloat16).to("neuron")
        else:
            a = torch.randn(t, 128, dtype=torch.bfloat16).to("neuron").mT
            b = torch.randn(t, 256, dtype=torch.bfloat16).to("neuron")

        assert gm.ragged_grouped_mm_supported(a, b, offs)
        assert gm._ragged_variant(a, b, offs) == kind

    def test_flat_at_the_row_limit_keeps_ragged(self, seen):
        """At the row limit of the float32 schedule build, the flat kernels decline the call
        and the result still matches the CPU."""
        from torch_neuronx.python_ops import grouped_mm as gm

        torch.manual_seed(0)
        t = fp._FLAT_MAX_ROWS
        offs = torch.tensor(flat_counts(t, self.G, "skew")).cumsum(0).to(torch.int32)
        a = torch.randn(t, 128, dtype=torch.bfloat16) / sqrt(128)
        b = torch.randn(self.G, 128, 256, dtype=torch.bfloat16) / sqrt(128)

        result = torch._grouped_mm(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert seen == ["2d3d"]
        expected = torch._grouped_mm(a.float(), b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("rows", [0, 1, 3])
    @pytest.mark.parametrize("g", [32, 64, 128, 768, 1024])
    def test_flat_middle_expert_with_few_rows(self, g, rows):
        """Expert ``g // 2`` with 0, 1 or 3 rows among skewed experts: the forward and the
        weight gradient match the CPU in fp32."""
        torch.manual_seed(0)
        t, d1, d2 = self.T, 256, 512
        counts = flat_counts(t - rows, g - 1, "skew")
        counts.insert(g // 2, rows)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        x = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(d1)
        w = torch.randn(g, d1, d2, dtype=torch.bfloat16) / sqrt(d1)
        grad = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        x_n, offs_n = x.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(x_n.mT, grad.to("neuron"), offs_n) == "2d2d_flat"

        out = torch._grouped_mm(x_n, w.to("neuron"), offs_n).cpu()
        wgrad = torch._grouped_mm(x_n.mT, grad.to("neuron"), offs_n).cpu()

        expected = torch._grouped_mm(x.float(), w.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(out, expected)
        expected = torch._grouped_mm(x.float().mT, grad.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(wgrad[g // 2], expected[g // 2])
        torch.testing.assert_close(wgrad, expected)

    def test_flat_2d2d_odd_width_runs_ragged(self):
        """A width the flat 2Dx2D kernel declines still runs on the ragged kernel."""
        from torch_neuronx.python_ops import grouped_mm as gm
        from torch_neuronx.utils import get_logical_neuron_cores

        lnc = int(get_logical_neuron_cores())
        d2 = 255 * lnc
        torch.manual_seed(0)
        tokens = torch.randn(self.T, 256, dtype=torch.bfloat16) / sqrt(self.T)
        b_wide = torch.randn(self.T, 256 * lnc, dtype=torch.bfloat16) / sqrt(self.T)
        offs = torch.tensor(flat_counts(self.T, self.G, "near_block_edges")).cumsum(0)
        offs = offs.to(torch.int32)
        a_n, offs_n = tokens.to("neuron").mT, offs.to("neuron")
        # _grouped_mm needs 16-byte strides, so the odd width is a column slice.
        b_n = b_wide.to("neuron")[:, :d2]
        assert fp._flat_plan(a_n, b_n, offs_n) is None
        assert gm._ragged_variant(a_n, b_n, offs_n) == "2d2d"

        with track_neuron_ops():
            result = torch._grouped_mm(a_n, b_n, offs_n)
            assert_op_runs_on_neuron("aten::_grouped_mm")

        expected = torch._grouped_mm(tokens.float().mT, b_wide.float(), offs)[..., :d2]
        torch.testing.assert_close(result.cpu(), expected.to(torch.bfloat16))

    @pytest.mark.parametrize("limit", [0, 100, 700, 1023, 1024, 3000, T - 1500])
    def test_flat_ignores_rows_past_offs(self, limit):
        """Rows past ``offs[-1]`` hold other ranks' tokens under expert parallelism; NaN
        there must not reach any assigned output row or any expert's weight gradient."""
        torch.manual_seed(0)
        t, g, d1, d2 = self.T, self.G, 256, 512
        counts = flat_counts(limit, g, "skew") if limit else [0] * g
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(d1)
        w = torch.randn(g, d1, d2, dtype=torch.bfloat16) / sqrt(d1)
        grad = torch.randn(t, d2, dtype=torch.bfloat16)
        a[limit:] = 0
        grad[limit:] = 0
        a_n, grad_n = a.to("neuron"), grad.to("neuron")
        a_n[limit:] = float("nan")
        grad_n[limit:] = float("nan")
        w_n, offs_n = w.to("neuron"), offs.to("neuron")

        out = torch._grouped_mm(a_n, w_n, offs_n).cpu()[:limit]
        wgrad = torch._grouped_mm(a_n.mT, grad_n, offs_n).cpu()

        expected = torch._grouped_mm(a.float(), w.float(), offs)[:limit]
        torch.testing.assert_close(out, expected.to(torch.bfloat16))
        expected = torch._grouped_mm(a.float().mT, grad.float(), offs)
        torch.testing.assert_close(wgrad, expected.to(torch.bfloat16))

    @staticmethod
    def _poison_expert(counts):
        """A non-empty expert whose rows lie in an earlier expert's 1024-row window."""
        return next(e for e in range(len(counts) - 1, 0, -1) if counts[e] and counts[e - 1])

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    @pytest.mark.parametrize("operand", ["a", "b", "both"])
    @pytest.mark.parametrize("limit", [None, 1024, 1023])
    @pytest.mark.parametrize("d1, d2", [(256, 512), (512, 256), (2880, 720)])
    def test_flat_2d2d_poison_stays_in_its_expert(self, d1, d2, limit, operand, value, monkeypatch):
        """NaN or Inf in one expert's rows of either operand reaches only that expert's
        result, with and without the operand swap (512 keeps its order, 2880 swaps), and with
        ``offs[-1]`` at, above and below the 1024-row window. Rows past ``offs[-1]`` hold NaN."""
        from torch_neuronx.python_ops import grouped_mm as gm

        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        torch.manual_seed(0)
        t, g = self.T, self.G
        counts = flat_counts(limit, g, "skew") if limit else flat_counts(t, g, "near_block_edges")
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        lim = int(offs[-1])
        e = self._poison_expert(counts)
        rows = slice(int(offs[e]) - counts[e], int(offs[e]))
        a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        if operand != "b":
            a[rows] = value
        if operand != "a":
            b[rows] = value
        a_n, b_n, offs_n = a.to("neuron"), b.to("neuron"), offs.to("neuron")
        a_n[lim:] = float("nan")
        b_n[lim:] = float("nan")

        result = gm._ragged_fn("2d2d_flat")(a_n.mT, b_n, offs_n).cpu()

        assert seen, "the flat 2Dx2D kernel did not run"
        stationary, *_ = seen[0]
        assert stationary.shape[1] == self._stationary_width(d1, d2)
        groups, n_groups = _ref_schedule_2d2d(offs, t)
        assert int(n_groups) > 0
        windows = groups[: int(n_groups), 1]
        if lim < fp._FLAT_ROWS:
            assert int(windows.max()) == 0
        else:
            assert int(windows.max()) + fp._FLAT_ROWS <= lim
        dispatched = torch._grouped_mm(a_n.mT, b_n, offs_n).cpu()
        assert torch.equal(result.view(torch.int16), dispatched.view(torch.int16))
        expected = torch._grouped_mm(a[:lim].float().mT, b[:lim].float(), offs)
        assert _nonfinite_experts(result) == _nonfinite_experts(expected) == {e}
        clean = torch.arange(g) != e
        torch.testing.assert_close(result[clean], expected[clean].to(torch.bfloat16))

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    @pytest.mark.parametrize("operand", ["x", "grad", "both"])
    @pytest.mark.parametrize(
        "k, n, fwd_block, dgrad_block",
        [
            (512, 256, True, True),
            (256, 512, True, True),
            (1152, 384, False, True),
            (384, 1152, True, False),
        ],
    )
    def test_flat_poison_stays_in_its_expert(
        self, k, n, fwd_block, dgrad_block, operand, value, monkeypatch
    ):
        """NaN or Inf in one expert's rows of the activation, the output gradient or both
        reaches only that expert in the forward, input-gradient and weight-gradient calls.

        The routing has block, tile and small items. The weight gradient swaps its operands
        when ``n > k``, unless it keeps their order.
        """
        from torch_neuronx.python_ops import grouped_mm as gm

        seen3, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        seen2, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        torch.manual_seed(0)
        t, g = self.T, self.G
        counts = flat_counts(t, g, "near_block_edges")
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        e = self._poison_expert(counts)
        rows = slice(int(offs[e]) - counts[e], int(offs[e]))
        x = torch.randn(t, k, dtype=torch.bfloat16) / sqrt(k)
        w = torch.randn(g, n, k, dtype=torch.bfloat16) / sqrt(k)
        grad = torch.randn(t, n, dtype=torch.bfloat16)
        if operand != "grad":
            x[rows] = value
        if operand != "x":
            grad[rows] = value
        x_n, w_n, grad_n = (v.to("neuron") for v in (x, w, grad))
        offs_n = offs.to("neuron")

        fwd_v, dgrad_v = fp._flat_plan(x_n, w_n.mT, offs_n), fp._flat_plan(grad_n, w_n, offs_n)
        out = gm._ragged_fn(fwd_v)(x_n, w_n.mT, offs_n).cpu()
        dx = gm._ragged_fn(dgrad_v)(grad_n, w_n, offs_n).cpu()
        dw = gm._ragged_fn("2d2d_flat")(grad_n.mT, x_n, offs_n).cpu()

        assert (fwd_v, dgrad_v) == tuple(
            "2d3d_block" if f else "2d3d_tile" for f in (fwd_block, dgrad_block)
        )
        assert len(seen3) == 2 and len(seen2) == 1
        for call, block in zip(seen3, (fwd_block, dgrad_block), strict=True):
            n_items = _ref_schedule_2d3d(offs, t, block, 2, call[4])[3][0].tolist()
            assert call[3] == block
            assert [c > 0 for c in n_items] == [block, True, True]
        assert seen2[0][0].shape[1] == self._stationary_width(n, k)
        x_a = x_n.clone().requires_grad_()
        w_a = w_n.clone().requires_grad_()
        out_a = torch._grouped_mm(x_a, w_a.mT, offs_n)
        out_a.backward(grad_n)
        for dev, ref in ((out_a, out), (x_a.grad, dx), (w_a.grad, dw)):
            assert torch.equal(dev.detach().cpu().view(torch.int16), ref.view(torch.int16))

        x_f = x.float().requires_grad_()
        w_f = w.float().requires_grad_()
        out_f = torch._grouped_mm(x_f, w_f.mT, offs)
        out_f.backward(grad.float())
        expert = torch.repeat_interleave(torch.arange(g), torch.tensor(counts))
        for dev, ref in ((out, out_f.detach()), (dx, x_f.grad)):
            assert _nonfinite_experts(dev, expert) == _nonfinite_experts(ref, expert)
            ok = expert != e
            torch.testing.assert_close(dev[ok], ref[ok].to(torch.bfloat16))
        assert _nonfinite_experts(dw) == _nonfinite_experts(w_f.grad) == {e}
        clean = torch.arange(g) != e
        torch.testing.assert_close(dw[clean], w_f.grad[clean].to(torch.bfloat16))

    @pytest.mark.parametrize(
        "kind, rows, k, dtype, variant",
        [
            ("2d2d", fp._FLAT_ROWS - 1, 264, torch.bfloat16, "2d2d"),
            ("2d2d", fp._FLAT_ROWS, 264, torch.bfloat16, "2d2d_flat"),
            ("2d2d", 2056, 264, torch.float16, "2d2d_flat"),
            ("2d3d", fp._FLAT_ROWS // 2 - 1, 264, torch.bfloat16, "2d3d_tile"),
            ("2d3d", fp._FLAT_ROWS // 2, 264, torch.bfloat16, "2d3d_block"),
            ("2d3d", 2048, fp._FLAT_BLOCK_MAX_D, torch.bfloat16, "2d3d_block"),
            ("2d3d", 2048, fp._FLAT_BLOCK_MAX_D + 8, torch.bfloat16, "2d3d_tile"),
            ("2d3d", 2056, 264, torch.float16, "2d3d_block"),
            ("2d3d", 2056, 264, torch.float32, "2d3d_block"),
        ],
    )
    def test_flat_routing_at_thresholds(self, kind, rows, k, dtype, variant, seen):
        """At and past each shape gate of the flat plan, the dispatched call runs the expected
        kernel and matches the CPU. Each case has shapes no other test uses, so it misses the
        dispatch cache and the lowering runs."""
        from torch_neuronx.python_ops import grouped_mm as gm

        torch.manual_seed(0)
        g = self.G
        offs = torch.tensor(flat_counts(rows, g, "skew")).cumsum(0).to(torch.int32)
        if kind == "2d2d":
            a = torch.randn(rows, k, dtype=dtype) / sqrt(rows)
            b = torch.randn(rows, 520, dtype=dtype) / sqrt(rows)
            a_n, ref_a = a.to("neuron").mT, a.float().mT
        else:
            a = torch.randn(rows, k, dtype=dtype) / sqrt(k)
            b = torch.randn(g, k, 520, dtype=dtype) / sqrt(k)
            a_n, ref_a = a.to("neuron"), a.float()

        with track_neuron_ops():
            result = torch._grouped_mm(a_n, b.to("neuron"), offs.to("neuron"))
            assert_op_runs_on_neuron("aten::_grouped_mm")

        assert seen == [variant]
        expected = torch._grouped_mm(ref_a, b.float(), offs).to(dtype)
        tol = {"rtol": 1e-2, "atol": 1e-2} if dtype == torch.float32 else {}
        torch.testing.assert_close(result.cpu(), expected, **tol)

    def test_flat_autograd(self):
        """The forward, input-gradient and weight-gradient calls of one MoE projection."""
        torch.manual_seed(0)
        t, g, d1, d2 = self.T, self.G, 1152, 384
        offs = torch.tensor(flat_counts(t, g, "near_block_edges")).cumsum(0).to(torch.int32)
        x = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(d1)
        w = torch.randn(g, d2, d1, dtype=torch.bfloat16) / sqrt(d1)
        grad = torch.randn(t, d2, dtype=torch.bfloat16)

        x_n = x.to("neuron").requires_grad_()
        w_n = w.to("neuron").requires_grad_()
        torch._grouped_mm(x_n, w_n.mT, offs.to("neuron")).backward(grad.to("neuron"))

        x_f = x.float().requires_grad_()
        w_f = w.float().requires_grad_()
        torch._grouped_mm(x_f, w_f.mT, offs).backward(grad.float())
        torch.testing.assert_close(x_n.grad.cpu(), x_f.grad.to(torch.bfloat16))
        torch.testing.assert_close(w_n.grad.cpu(), w_f.grad.to(torch.bfloat16))

    @staticmethod
    def _flat_case(kind, d1, d2, t, g, counts):
        """Inputs, offs and the CPU fp32 result of a flat call: ``kind`` 2d3d, 2d3d_wt or 2d2d."""
        torch.manual_seed(0)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        if kind == "2d2d":
            x = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
            y = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
            lim = int(offs[-1])
            expected = torch._grouped_mm(x[:lim].float().mT, y[:lim].float(), offs)
            return x, y, offs, expected
        a = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(d1)
        w = torch.randn(g, d2, d1, dtype=torch.bfloat16) / sqrt(d1)
        b = w.mT if kind == "2d3d_wt" else w.mT.contiguous()
        return a, b, offs, torch._grouped_mm(a.float(), b.float(), offs)

    @staticmethod
    def _to_neuron(kind, a, b):
        if kind == "2d2d":
            return a.to("neuron").mT, b.to("neuron")
        if kind == "2d3d_wt":
            return a.to("neuron"), b.mT.to("neuron").mT
        return a.to("neuron"), b.to("neuron")

    _MEM_CASES = (
        ("2d3d", 256, 512, "near_block_edges"),
        ("2d3d", 1152, 384, "tiny_and_empty"),
        ("2d3d", 256, 2048, "near_block_edges"),
        ("2d3d_wt", 2048, 192, "tiny_and_empty"),
        ("2d2d", 256, 512, "near_block_edges"),
        ("2d2d", 512, 256, "tiny_and_empty"),
    )

    @pytest.mark.parametrize("kind, d1, d2, routing", _MEM_CASES)
    def test_flat_prefilled_output_keeps_rows_past_offs(self, kind, d1, d2, routing):
        """The output gets a block that holds NaN. Each valid row must be written, and the
        2Dx3D kernels must not write rows past ``offs[-1]``, which keep the NaN."""
        t, g = self.T, self.G
        lim = t - 1500
        counts = flat_counts(lim, g, routing)
        a, b, offs, expected = self._flat_case(kind, d1, d2, t, g, counts)
        a_n, b_n = self._to_neuron(kind, a, b)
        offs_n = offs.to("neuron")
        out = torch._grouped_mm(a_n, b_n, offs_n)
        shape, dtype = out.shape, out.dtype
        del out
        torch_neuronx.synchronize()

        for _ in range(3):
            fill = torch.full(shape, float("nan"), dtype=dtype, device="neuron")
            ptr = fill.data_ptr()
            del fill
            # The allocator keeps a freed block until the queue passes the free.
            torch_neuronx.synchronize()
            with track_neuron_ops():
                out = torch._grouped_mm(a_n, b_n, offs_n)
                assert_op_runs_on_neuron("aten::_grouped_mm")
            hit = out.data_ptr() == ptr
            if hit:
                break
            out = None
            torch_neuronx.synchronize()
        assert hit, "the output did not reuse the NaN-filled block"
        result = out.cpu()
        if kind == "2d2d":
            assert not result.isnan().any()
            torch.testing.assert_close(result, expected.to(torch.bfloat16))
        else:
            assert not result[:lim].isnan().any()
            assert result[lim:].isnan().all()
            torch.testing.assert_close(result[:lim], expected[:lim].to(torch.bfloat16))

    @staticmethod
    def _padded_view(x, layout):
        """A device view of ``x`` inside a NaN-filled storage, and that storage."""
        pad = 4096
        if layout == "offset":
            storage = torch.full((pad + x.numel() + pad,), float("nan"), dtype=x.dtype)
            storage[pad : pad + x.numel()] = x.reshape(-1)
            storage = storage.to("neuron")
            return storage[pad : pad + x.numel()].view(x.shape), storage
        if layout == "columns":
            wide = torch.full((*x.shape[:-1], x.shape[-1] + 16), float("nan"), dtype=x.dtype)
            wide[..., : x.shape[-1]] = x
            wide = wide.to("neuron")
            return wide[..., : x.shape[-1]], wide
        wide = torch.full((2 * x.shape[0], *x.shape[1:]), float("nan"), dtype=x.dtype)
        wide[::2] = x
        wide = wide.to("neuron")
        return wide[::2], wide

    @pytest.mark.parametrize("kind, d1, d2, routing", _MEM_CASES)
    @pytest.mark.parametrize("layout", ["offset", "columns", "experts"])
    def test_flat_operands_inside_nan_padded_storage(self, kind, d1, d2, routing, layout):
        """Operands are views into storages that hold NaN around or between their values. A read
        outside an operand puts NaN in the result. The kernels must not write the operands."""
        if kind == "2d2d" and layout == "experts":
            pytest.skip("a 2Dx2D operand has no expert dim")
        t, g = self.T + 7 * 128, self.G
        a, b, offs, expected = self._flat_case(kind, d1, d2, t, g, flat_counts(t, g, routing))
        offs_n = offs.to("neuron")
        want = torch._grouped_mm(*self._to_neuron(kind, a, b), offs_n).cpu()
        if kind == "2d2d":
            # The flat 2Dx2D kernel needs a as a transposed view of contiguous token rows.
            x, x_store = self._padded_view(a, "offset")
            b_v, b_store = self._padded_view(b, layout)
            a_v = x.mT
        else:
            a_v, x_store = self._padded_view(a, "offset" if layout == "experts" else layout)
            b_v, b_store = self._padded_view(b.contiguous(), layout)
        before = [x_store.cpu(), b_store.cpu()]

        result = torch._grouped_mm(a_v, b_v, offs_n).cpu()

        assert torch.equal(result.view(torch.int16), want.view(torch.int16))
        for old, new in zip(before, (x_store.cpu(), b_store.cpu()), strict=True):
            assert torch.equal(old.view(torch.int16), new.view(torch.int16))
        torch.testing.assert_close(result, expected.to(torch.bfloat16))

    @pytest.mark.parametrize(
        "kind, d1, d2", [("2d3d", 256, 512), ("2d3d_wt", 2048, 192), ("2d2d", 512, 256)]
    )
    def test_flat_offs_rewritten_between_calls(self, kind, d1, d2):
        """Calls that share one ``offs`` tensor, rewritten in place between them with no sync,
        each see their own routing."""
        t, g = self.T + 9 * 128, self.G
        kinds = ["near_block_edges", "tiny_and_empty", "ones", "skew", "last_takes_all"]
        a, b, _, _ = self._flat_case(kind, d1, d2, t, g, flat_counts(t, g, "skew"))
        a_n, b_n = self._to_neuron(kind, a, b)
        offs = [
            torch.tensor(flat_counts(t - 300 * i, g, k)).cumsum(0).to(torch.int32)
            for i, k in enumerate(kinds)
        ]
        want = [torch._grouped_mm(a_n, b_n, o.to("neuron")).cpu() for o in offs]
        shared = offs[0].to("neuron")
        outs = []
        for o in offs:
            shared.copy_(o.to("neuron"))
            outs.append(torch._grouped_mm(a_n, b_n, shared))
        for o, out, ref in zip(offs, outs, want, strict=True):
            rows = slice(None) if kind == "2d2d" else slice(0, int(o[-1]))
            assert torch.equal(out.cpu()[rows].view(torch.int16), ref[rows].view(torch.int16))

    @pytest.mark.parametrize("t", [25600, 25600 + 128])
    def test_flat_2d2d_runs_past_the_ragged_t_limit(self, t):
        """The ragged gate budgets per-row schedule tables that only the per-expert kernel keeps
        in SBUF. At these widths the per-expert kernel stops at t = 25600, and the flat kernel
        must still take the call one tile above it."""
        self._need_lnc2()
        torch.manual_seed(0)
        d1, d2, g = 2880, 2240, self.G
        tokens = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        offs = torch.tensor(flat_counts(t, g, "skew")).cumsum(0).to(torch.int32)
        a_n, b_n, offs_n = tokens.to("neuron").mT, b.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d2d_flat"

        with track_neuron_ops():
            result = torch._grouped_mm(a_n, b_n, offs_n)
            assert_op_runs_on_neuron("aten::_grouped_mm")

        expected = torch._grouped_mm(tokens.float().mT, b.float(), offs).to(torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected)

    def test_flat_2d3d_skips_dma_transpose_when_it_runs_on_pe(self, monkeypatch):
        """HostCC sets NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE=true. The kernel's DMA transpose of the
        weights then does not compile, so the plan must not read the weights in their stored
        layout. The result must equal the plain layout's bits."""

        self._need_lnc2()
        meta = torch.empty(self.G, 192, 2048, dtype=torch.bfloat16, device="meta")
        monkeypatch.delenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", raising=False)
        assert fp._flat_w_t(meta.mT, 2) is not None
        monkeypatch.setenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "true")
        assert fp._flat_w_t(meta.mT, 2) is None

        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        torch.manual_seed(0)
        t, g = self.T + 13 * 128, self.G
        lim = t - 300
        offs = torch.tensor(flat_counts(lim, g, "near_block_edges")).cumsum(0).to(torch.int32)
        x = torch.randn(t, 2048, dtype=torch.bfloat16) / sqrt(2048)
        w = torch.randn(g, 192, 2048, dtype=torch.bfloat16) / sqrt(2048)
        x_n, w_n, offs_n = x.to("neuron"), w.to("neuron"), offs.to("neuron")

        result = torch._grouped_mm(x_n, w_n.mT, offs_n).cpu()
        assert seen and all(args[8] is False and args[12] is False for args in seen)
        plain = torch._grouped_mm(x_n, w_n.mT.contiguous(), offs_n).cpu()
        assert torch.equal(result[:lim].view(torch.int16), plain[:lim].view(torch.int16))
        expected = torch._grouped_mm(x.float(), w.float().mT, offs)
        torch.testing.assert_close(result[:lim], expected[:lim].to(torch.bfloat16))

    @staticmethod
    def _meta_call(a_shape, b_shape, g, dtype=torch.bfloat16, a_t=False):
        a = torch.empty(a_shape[::-1] if a_t else a_shape, dtype=dtype, device="meta")
        b = torch.empty(b_shape, dtype=dtype, device="meta")
        return (a.mT if a_t else a), b, torch.empty(g, dtype=torch.int32)

    def _run_on_neuron(self, a_n, b_n, offs_n):
        with track_neuron_ops():
            result = torch._grouped_mm(a_n, b_n, offs_n)
            assert_op_runs_on_neuron("aten::_grouped_mm")
        return result.cpu()

    @pytest.mark.parametrize("kind", ["2d3d", "2d2d"])
    def test_flat_takes_one_group(self, kind):
        """The flat kernels build each group's start on device, so one group runs on Neuron."""
        torch.manual_seed(0)
        t = self.T + 5 * 128
        lim = t - 300
        offs = torch.tensor([lim], dtype=torch.int32)
        x = torch.randn(t, 256, dtype=torch.bfloat16) / 16
        if kind == "2d3d":
            w = torch.randn(1, 256, 256, dtype=torch.bfloat16) / 16
            a_n, b_n = x.to("neuron"), w.to("neuron")
            expected = torch._grouped_mm(x.float(), w.float(), offs)[:lim]
        else:
            y = torch.randn(t, 512, dtype=torch.bfloat16) / sqrt(t)
            a_n, b_n = x.to("neuron").mT, y.to("neuron")
            expected = torch._grouped_mm(x.float().mT, y.float(), offs)
        offs_n = offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) is not None
        result = self._run_on_neuron(a_n, b_n, offs_n)
        result = result[:lim] if kind == "2d3d" else result
        torch.testing.assert_close(result, expected.to(torch.bfloat16))

    def test_one_group_declines_below_one_tile(self):
        """Below 128 rows the gate declines 2Dx3D calls, so one group falls back there."""
        from torch_neuronx.python_ops import grouped_mm as gm

        assert not gm.ragged_grouped_mm_supported(*self._meta_call((64, 256), (1, 256, 256), 1))
        assert gm.ragged_grouped_mm_supported(*self._meta_call((4096, 256), (1, 256, 256), 1))

    @pytest.mark.parametrize("stored", [False, True])
    def test_flat_2d3d_takes_fp32(self, stored):
        """fp32 runs on the flat 2Dx3D kernel and matches the CPU. Weights stored as
        (E, N, K) take the graph transpose: the kernel's DMA transpose moves 2-byte elements."""

        torch.manual_seed(0)
        t = self.T + 7 * 128
        offs = torch.tensor(flat_counts(t, self.G, "skew")).cumsum(0).to(torch.int32)
        x = torch.randn(t, 256) / 16
        w = torch.randn(self.G, 512, 256) / 16 if stored else torch.randn(self.G, 256, 512) / 16
        a_n, offs_n = x.to("neuron"), offs.to("neuron")
        b_n = w.to("neuron").mT if stored else w.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) is not None
        assert fp._flat_w_t(b_n, 2) is None
        result = self._run_on_neuron(a_n, b_n, offs_n)
        expected = torch._grouped_mm(x, w.mT if stored else w, offs)
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_flat_2d2d_declines_fp32(self):
        """The flat 2Dx2D kernel masks 16-bit pairs, so fp32 keeps the per-expert kernel."""

        call = self._meta_call((256, 4096), (4096, 512), self.G, torch.float32, a_t=True)
        assert fp._flat_plan(*call) is None
        call16 = self._meta_call((256, 4096), (4096, 512), self.G, a_t=True)
        assert fp._flat_plan(*call16) == "2d2d_flat"

    def test_flat_2d2d_takes_contiguous_a(self):
        """A contiguous ``a`` takes the flat 2Dx2D kernel, bitwise equal to the transposed view."""
        torch.manual_seed(0)
        t = self.T + 9 * 128
        offs = torch.tensor(flat_counts(t, self.G, "near_block_edges")).cumsum(0).to(torch.int32)
        x = torch.randn(t, 256, dtype=torch.bfloat16) / sqrt(t)
        y = torch.randn(t, 512, dtype=torch.bfloat16) / sqrt(t)
        offs_n, y_n = offs.to("neuron"), y.to("neuron")
        a_n = x.mT.contiguous().to("neuron")
        assert a_n.is_contiguous()
        assert fp._flat_plan(a_n, y_n, offs_n) == "2d2d_flat"
        result = self._run_on_neuron(a_n, y_n, offs_n)
        view = torch._grouped_mm(x.to("neuron").mT, y_n, offs_n).cpu()
        assert torch.equal(result.view(torch.int16), view.view(torch.int16))
        expected = torch._grouped_mm(x.float().mT, y.float(), offs)
        torch.testing.assert_close(result, expected.to(torch.bfloat16))

    @pytest.mark.parametrize(
        "k, n, plan",
        [
            # One 8-tile item fits.
            (2304, 2048, "2d3d_tile"),
            # Over the 8-tile item, and the per-expert kernel fits: keep it.
            (2552, 2880, None),
            # Over both: 4-tile items.
            (3200, 2880, "2d3d_tile"),
            (2880, 2880, "2d3d_tile"),
        ],
    )
    def test_2d3d_plan_uses_four_tile_items_past_the_per_expert_budget(
        self, k, n, plan, monkeypatch
    ):
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: 2)
        call = self._meta_call((8192, k), (self.G, k, n), self.G)
        assert fp._flat_plan(*call) == plan
        assert gm.ragged_grouped_mm_supported(*call)
        if plan is not None and fp._flat_2d3d_bytes(k, n, 2, 2) > gm._SBUF_BUDGET:
            assert fp._flat_2d3d_config(k, n, 2, 2)[2] == fp._FLAT_U // 2

    @pytest.mark.parametrize(
        "k, n, lnc, chunks",
        [
            (8192, 8192, 2, (4, 128)),
            (8192, 4096, 2, (4, 128)),
            (4096, 8192, 2, (8, 256)),
            (2880, 5760, 2, (8, 480)),
            (2880, 5760, 1, (8, 480)),
        ],
    )
    def test_2d3d_plan_chunks_weights_past_four_tile_items(self, k, n, lnc, chunks, monkeypatch):
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: lnc)
        call = self._meta_call((8192, k), (self.G, k, n), self.G)
        assert fp._flat_plan(*call) == "2d3d_chunked"
        assert fp._flat_2d3d_chunks(k, n, lnc, 2) == chunks
        assert gm.ragged_grouped_mm_supported(*call)

    @pytest.mark.parametrize(
        "d1, d2, lnc, chunks",
        [
            (8192, 4096, 2, (1408, 2048)),
            (2880, 5760, 2, (1024, 2880)),
            (1440, 2880, 1, (768, 2880)),
        ],
    )
    def test_2d2d_plan_chunks_output_past_the_budget(self, d1, d2, lnc, chunks, monkeypatch):
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "get_logical_neuron_cores", lambda: lnc)
        call = self._meta_call((d1, 8192), (8192, d2), self.G, a_t=True)
        narrow, wide = sorted((d1, d2))
        assert fp._flat_2d2d_bytes(narrow, wide, lnc, 2) > gm._SBUF_BUDGET
        assert fp._flat_plan(*call) == "2d2d_flat"
        assert fp._flat_2d2d_chunks(d1, d2, lnc, 2) == chunks
        assert gm.ragged_grouped_mm_supported(*call)

    def test_flat_2d3d_four_tile_items_run(self):
        """A call over the per-expert kernel's budget runs on 4-tile flat items."""
        self._need_lnc2()
        torch.manual_seed(0)
        t, k, n = 8192, 3200, 2880
        lim = t - 300
        offs = torch.tensor(flat_counts(lim, self.G, "skew")).cumsum(0).to(torch.int32)
        x = torch.randn(t, k, dtype=torch.bfloat16) / sqrt(k)
        w = torch.randn(self.G, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = x.to("neuron"), w.to("neuron"), offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d3d_tile"
        result = self._run_on_neuron(a_n, b_n, offs_n)
        expected = torch._grouped_mm(x.float(), w.float(), offs)
        torch.testing.assert_close(result[:lim], expected[:lim].to(torch.bfloat16))

    @pytest.mark.parametrize(
        "k, n, variant",
        [
            (6144, 2048, "2d3d_chunked"),
            (4096, 2048, "2d3d_tile"),
            (2048, 5120, "2d3d_tile"),
            (1024, 16384, "2d3d_chunked"),
            (1024, 24576, "2d3d_chunked"),
        ],
    )
    def test_flat_2d3d_weight_tile_past_the_free_dim_limit(self, k, n, variant, seen, monkeypatch):
        """Weight tiles below, at, and past 32767 elements per partition run. The kernel reads
        them with a multi-dimension access pattern, so _FREE_MAX does not bound them."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        monkeypatch.setattr(gm, "_RAGGED_KERNELS", {})
        torch.manual_seed(0)
        t = 8192
        offs = torch.tensor(flat_counts(t, self.G, "skew")).cumsum(0).to(torch.int32)
        x = torch.randn(t, k, dtype=torch.bfloat16) / sqrt(k)
        w = torch.randn(self.G, k, n, dtype=torch.bfloat16) / sqrt(k)
        a_n, b_n, offs_n = x.to("neuron"), w.to("neuron"), offs.to("neuron")
        cols = fp._flat_2d3d_chunks(k, n, 2, 2)[1] if variant == "2d3d_chunked" else n // 2
        width = -(-k // gm._TILE) * cols
        assert (width > gm._FREE_MAX) is ((k, n) != (6144, 2048))
        result = self._run_on_neuron(a_n, b_n, offs_n)
        assert seen == [variant]
        expected = torch._grouped_mm(x.float(), w.float(), offs)
        torch.testing.assert_close(result, expected.to(torch.bfloat16))

    @pytest.mark.parametrize("layout", ["contiguous", "mT"])
    def test_flat_2d3d_weight_chunks_match_whole_weights(self, layout, monkeypatch):
        """Weights loaded in column chunks give the bits of whole weights, on tile items and
        on experts with fewer than 128 rows."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        torch.manual_seed(0)
        t, k, n = 8192, 512, 1024
        offs = torch.tensor(flat_counts(t, self.G, "tiny_and_empty")).cumsum(0).to(torch.int32)
        x = torch.randn(t, k, dtype=torch.bfloat16) / sqrt(k)
        w = torch.randn(self.G, n, k, dtype=torch.bfloat16) / sqrt(k)
        a_n, offs_n = x.to("neuron"), offs.to("neuron")
        b_n = w.to("neuron").mT
        if layout == "contiguous":
            b_n = b_n.contiguous()
        assert fp._flat_plan(a_n, b_n, offs_n) == "2d3d_block"
        whole = gm._ragged_fn("2d3d_tile")(a_n, b_n, offs_n).cpu()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_3d_op")
        monkeypatch.setattr(fp, "_flat_2d3d_chunks", lambda *args: (4, 128))

        chunked = gm._ragged_fn("2d3d_chunked")(a_n, b_n, offs_n).cpu()

        assert seen[0][11] == 128
        lim = int(offs[-1])
        assert torch.equal(chunked[:lim], whole[:lim])
        expected = torch._grouped_mm(x.float(), w.float().mT, offs)[:lim].to(torch.bfloat16)
        torch.testing.assert_close(chunked[:lim], expected)

    @pytest.mark.parametrize("limit", [None, 700])
    @pytest.mark.parametrize("d1, d2", [(256, 1024), (2048, 512), (2880, 720)])
    def test_flat_2d2d_output_chunks_match_one_pass(self, d1, d2, limit, monkeypatch):
        """Output chunks give the bits of one pass, with and without the operand swap (2880
        does not split over two cores, so one pass swaps) and with ``offs[-1] < 1024``."""
        from torch_neuronx.python_ops import grouped_mm as gm

        self._need_lnc2()
        torch.manual_seed(0)
        t, g = self.T, self.G
        offs = torch.tensor(flat_counts(limit or t, g, "skew")).cumsum(0).to(torch.int32)
        tokens = torch.randn(t, d1, dtype=torch.bfloat16) / sqrt(t)
        b = torch.randn(t, d2, dtype=torch.bfloat16) / sqrt(t)
        a_n, b_n, offs_n = tokens.to("neuron").mT, b.to("neuron"), offs.to("neuron")
        one = gm._ragged_fn("2d2d_flat")(a_n, b_n, offs_n).cpu()
        seen, _ = self._spy_op(monkeypatch, "grouped_mm_flat_2d_2d_op")
        monkeypatch.setattr(fp, "_flat_2d2d_bytes", lambda *args: gm._SBUF_BUDGET + 1)
        monkeypatch.setattr(fp, "_flat_2d2d_chunks", lambda *args: (128, 256))

        chunked = gm._ragged_fn("2d2d_flat")(a_n, b_n, offs_n).cpu()

        assert seen[0][-3:-1] == (128, 256)
        assert torch.equal(chunked, one)

    @pytest.mark.parametrize("routing", ["skew", "uniform"])
    @pytest.mark.parametrize("kind", ["2d3d", "2d2d"])
    def test_flat_runs_at_the_expert_limit(self, kind, routing):
        """1024 experts, with every expert non-empty in the uniform routing."""
        torch.manual_seed(0)
        g = fp._FLAT_MAX_EXPERTS
        counts = flat_counts(16384, g, "skew") if routing == "skew" else [128] * g
        t = sum(counts)
        offs = torch.tensor(counts).cumsum(0).to(torch.int32)
        x = torch.randn(t, 256, dtype=torch.bfloat16) / 16
        if kind == "2d3d":
            w = torch.randn(g, 256, 256, dtype=torch.bfloat16) / 16
            a_n, b_n = x.to("neuron"), w.to("neuron")
            expected = torch._grouped_mm(x.float(), w.float(), offs)
        else:
            y = torch.randn(t, 512, dtype=torch.bfloat16) / sqrt(t)
            a_n, b_n = x.to("neuron").mT, y.to("neuron")
            expected = torch._grouped_mm(x.float().mT, y.float(), offs)
        offs_n = offs.to("neuron")
        assert fp._flat_plan(a_n, b_n, offs_n) is not None
        result = self._run_on_neuron(a_n, b_n, offs_n)
        torch.testing.assert_close(result, expected.to(torch.bfloat16))


class TestGroupedMMOutDtype:
    """Test an explicit ``out_dtype`` for aten::_grouped_mm.

    The C++ dispatcher passes ``out_dtype`` to Python as a ``ScalarType`` integer.
    Torch 2.15 ``F.grouped_mm`` always passes it.
    """

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_options_decode_the_scalar_type_ordinal(self, dtype):
        a = torch.empty(1, 1, dtype=dtype)
        ordinal = torch_dtype_to_scalar_type(dtype)
        assert _grouped_mm_options(a, a, None, None, ordinal) == (None, dtype)
        assert _grouped_mm_options(a, a, offs=None, out_dtype=ordinal) == (None, dtype)
        assert _grouped_mm_options(a, a, offs=None, out_dtype=dtype) == (None, dtype)
        assert _grouped_mm_options(a, a) == (None, None)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_grouped_mm_2d_2d_explicit_out_dtype(self, dtype):
        t, d1, d2, g, offs_list = TEST_CASES_2D_2D[0]
        a, b, offs = get_inputs_2d_2d(t, d1, d2, g, dtype, offs_list=offs_list)
        result_cpu = torch._grouped_mm(a, b, offs, out_dtype=dtype)

        with track_neuron_ops():
            result_neuron = torch._grouped_mm(
                a.to("neuron"), b.to("neuron"), offs.to("neuron"), out_dtype=dtype
            )
            assert_op_runs_on_neuron("aten::_grouped_mm")

        torch.testing.assert_close(result_neuron.cpu(), result_cpu)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_grouped_mm_2d_3d_explicit_out_dtype(self, dtype):
        t, d1, d2, g, offs_list = TEST_CASES_2D_3D[0]
        a, b, offs = get_inputs_2d_3d(t, d1, d2, g, dtype, offs_list=offs_list)
        result_cpu = torch._grouped_mm(a, b, offs, out_dtype=dtype)

        with track_neuron_ops():
            result_neuron = torch._grouped_mm(
                a.to("neuron"), b.to("neuron"), offs.to("neuron"), out_dtype=dtype
            )
            assert_op_runs_on_neuron("aten::_grouped_mm")

        limit = int(offs[-1])
        torch.testing.assert_close(result_neuron.cpu()[:limit], result_cpu[:limit])

    @pytest.mark.parametrize(
        "in_dtype, out_dtype",
        [(torch.bfloat16, torch.float32), (torch.float16, torch.float32)],
    )
    def test_grouped_mm_out_dtype_differs_from_input_dtype(self, in_dtype, out_dtype):
        """PyTorch rejects an ``out_dtype`` that differs from the input dtype. Neuron must too."""
        t, d1, d2, g, offs_list = TEST_CASES_2D_3D[0]
        a, b, offs = get_inputs_2d_3d(t, d1, d2, g, in_dtype, offs_list=offs_list)

        with pytest.raises(RuntimeError):
            torch._grouped_mm(a, b, offs, out_dtype=out_dtype)
        with pytest.raises(RuntimeError):
            torch._grouped_mm(
                a.to("neuron"), b.to("neuron"), offs.to("neuron"), out_dtype=out_dtype
            )

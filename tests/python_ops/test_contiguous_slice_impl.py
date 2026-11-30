"""Tests ensuring slice-based contiguous path is used when applicable."""

import random
import re

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    track_neuron_ops,
)


@pytest.mark.usefixtures("enable_metrics_for_class")
class TestContiguousSlice:
    """Test class for contiguous slice operations"""

    # ── New tests: work with both Python and C++ dispatch paths ──

    def test_contiguous_slice_runs_on_neuron(self):
        """Single-axis slice contiguous should run on Neuron, not CPU fallback."""
        with track_neuron_ops():
            x = torch.randn(2, 4, 8, 64, device="neuron", dtype=torch.float32)
            sliced_view = x[..., :32]
            assert not sliced_view.is_contiguous()

            y = sliced_view.contiguous()

            assert y.is_contiguous()
            assert y.shape == (2, 4, 8, 32)
            assert torch.allclose(y.cpu(), sliced_view.cpu())
            assert_op_runs_on_neuron("aten::contiguous")

    def test_multiple_dimensions_sliced_produces_correct_result(self):
        """Multi-dimension slice contiguous produces correct results regardless of path."""
        x = torch.randn(8, 16, 32, device="neuron")
        y = x[2:6, 4:12]

        if not y.is_contiguous():
            z = y.contiguous()
            assert z.is_contiguous()
            expected = x.cpu()[2:6, 4:12].contiguous()
            assert torch.allclose(z.cpu(), expected)

    def test_different_slice_patterns_produce_correct_results(self):
        """Different slice patterns each produce correct results."""
        with track_neuron_ops():
            # Slice last dimension
            x1 = torch.randn(4, 8, 64, device="neuron", dtype=torch.float32)
            sliced_1 = x1[..., :32]
            if not sliced_1.is_contiguous():
                result_1 = sliced_1.contiguous()
                assert result_1.is_contiguous()
                assert torch.allclose(result_1.cpu(), sliced_1.cpu())

            # Different axis
            x2 = torch.randn(8, 64, 32, device="neuron", dtype=torch.float32)
            sliced_2 = x2[:4, ...]
            if not sliced_2.is_contiguous():
                result_2 = sliced_2.contiguous()
                assert result_2.is_contiguous()
                assert torch.allclose(result_2.cpu(), sliced_2.cpu())

            assert_op_runs_on_neuron("aten::contiguous")

    def test_contiguous_slice_autograd(self):
        """slice path should preserve gradients."""
        x_grad = torch.randn(2, 4, 8, 64, device="neuron", requires_grad=True)
        sliced_grad = x_grad[..., :32]
        yg = sliced_grad.contiguous()
        yg.retain_grad()
        yg.sum().backward()

        x_grad_cpu = x_grad.detach().cpu().requires_grad_(True)
        sliced_grad_cpu = x_grad_cpu[..., :32]
        yg_cpu = sliced_grad_cpu.contiguous()
        yg_cpu.retain_grad()
        yg_cpu.sum().backward()

        assert torch.allclose(
            x_grad.grad.cpu(), x_grad_cpu.grad, atol=1e-5
        ), "Neuron and CPU gradients should match"

    @pytest.mark.parametrize(
        "slice_spec,expected_shape",
        [
            # Start slice
            ((..., slice(None, 32)), (2, 4, 8, 32)),
            # Middle slice
            ((..., slice(16, 48)), (2, 4, 8, 32)),
            # End slice
            ((..., slice(32, None)), (2, 4, 8, 32)),
        ],
    )
    def test_contiguous_slice_various_positions(self, slice_spec, expected_shape):
        """Various slice positions preserve values."""
        x = torch.randn(2, 4, 8, 64, device="cpu", dtype=torch.float32)
        x_neuron = x.to("neuron")
        sliced_view = x_neuron[slice_spec]
        assert not sliced_view.is_contiguous()

        y_neuron = sliced_view.contiguous()

        assert y_neuron.is_contiguous()
        assert y_neuron.shape == expected_shape

        y_cpu = x[slice_spec].contiguous()
        assert torch.allclose(
            y_neuron.cpu(), y_cpu
        ), f"slice spec: {slice_spec} with expected_shape: {expected_shape} failed"

    @pytest.mark.parametrize(
        "shape,axis,slice_spec",
        [
            # Different dimensions
            ((16, 32), 0, slice(4, 12)),
            ((8, 16, 32), 1, slice(4, 12)),
            ((4, 8, 16, 32), 2, slice(4, 12)),
            ((4, 8, 16, 32), 3, slice(8, 24)),
        ],
    )
    def test_contiguous_slice_different_dimensions(self, shape, axis, slice_spec):
        """slice works on different dimensions."""
        x = torch.randn(*shape, device="neuron", dtype=torch.float32)
        slices = [slice(None)] * len(shape)
        slices[axis] = slice_spec
        sliced_view = x[tuple(slices)]

        if not sliced_view.is_contiguous():
            y = sliced_view.contiguous()
            assert y.is_contiguous()
            assert torch.allclose(y.cpu(), sliced_view.cpu())

    def test_multiaxis_slice_zero_(self):
        """Regression test: zero_() on a multi-axis narrow view must not corrupt data.

        Before the fix, DetectSlicePattern would accept a tensor sliced on two axes
        (e.g. narrow(0,2,1).narrow(2,3,1)) and compute a wrong start_offset, causing
        zero_() to zero out the wrong elements.
        """
        s = 5
        t = torch.ones(s, s, s, dtype=torch.int16, device="neuron")
        view = t.narrow(0, 2, 1).narrow(2, 3, 1)
        # shape (1,5,1), strides (25,5,1), offset=53 — multi-axis slice
        assert view.storage_offset() == 53
        assert not view.is_contiguous()

        view.zero_()

        assert (view == 0).all(), "Zeroed view should be all zeros"
        # Only the sliced region should be zeroed; the rest must remain 1
        expected = torch.ones(s, s, s, dtype=torch.int16)
        expected[2, :, 3] = 0
        assert torch.equal(t.cpu(), expected), "Only narrow(0,2).narrow(2,3) region should be zero"


_COALESCE_DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.int32]


def _coalesce_base(shape, dtype):
    if dtype.is_floating_point:
        return torch.randn(shape).to(dtype)
    return torch.randint(-1000, 1000, shape, dtype=dtype)


def _check_coalesced(base, view_fn):
    ref = view_fn(base).contiguous()
    v = view_fn(base.to("neuron"))
    assert not v.is_contiguous()
    with track_neuron_ops():
        got = v.contiguous()
        assert_op_runs_on_neuron("aten::contiguous")
    assert got.is_contiguous() and got.shape == ref.shape and got.dtype == ref.dtype
    assert not got._is_view()
    assert torch.equal(got.cpu(), ref)


@pytest.mark.usefixtures("enable_metrics_for_class")
class TestContiguousCoalesce:
    """fp32/bf16/fp16/int32 views with 65-128 byte rows run at their merged rank and match CPU."""

    @pytest.mark.parametrize("dtype", _COALESCE_DTYPES, ids=str)
    @pytest.mark.parametrize("part", [1, 2])
    def test_coalesce_fused_qkv_split_views(self, dtype, part):
        qkv = _coalesce_base((2, 512, 2, 10, 64), dtype)
        _check_coalesced(
            qkv, lambda t: torch.split(t, [8, 1, 1], dim=-2)[part].reshape(2, 512, -1, 64)
        )

    @pytest.mark.parametrize("dtype", _COALESCE_DTYPES, ids=str)
    @pytest.mark.parametrize(
        "view",
        [
            lambda t: t[:, :, 1, :, :32],
            lambda t: t[:, 3:7, :, 2, :],
            lambda t: t[1:, :, :, 4:5, 8:40],
            lambda t: t[..., ::2],
            lambda t: t.select(3, 6)[:, :100],
        ],
        ids=[
            "mid_select_half_row",
            "range_select",
            "offset_ranges",
            "step2_last",
            "select_then_slice",
        ],
    )
    def test_coalesce_slice_views(self, dtype, view):
        _check_coalesced(_coalesce_base((3, 128, 2, 10, 64), dtype), view)

    @pytest.mark.parametrize("dtype", _COALESCE_DTYPES, ids=str)
    def test_coalesce_broadcast_and_transpose_views(self, dtype):
        _check_coalesced(_coalesce_base((1, 1, 64), dtype), lambda t: t.expand(4, 32, 64))
        _check_coalesced(_coalesce_base((16, 1, 1, 64), dtype), lambda t: t.expand(16, 3, 5, 64))
        _check_coalesced(_coalesce_base((4, 16, 256, 64), dtype), lambda t: t.transpose(1, 2))
        _check_coalesced(
            _coalesce_base((4, 16, 256, 64), dtype), lambda t: t.transpose(1, 2)[:, :, :, :32]
        )

    @pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.bool, torch.int16], ids=str)
    def test_coalesce_declined_dtypes_match_cpu(self, dtype):
        width = 64 if dtype == torch.int16 else 128
        base = torch.randint(0, 2 if dtype == torch.bool else 100, (2, 64, 2, 10, width)).to(dtype)
        ref = base[:, :, :, 5].contiguous()
        got = base.to("neuron")[:, :, :, 5].contiguous()
        assert torch.equal(got.cpu(), ref)

    def test_coalesce_size_one_dims_and_autograd(self):
        x = torch.randn(4, 1, 256, 1, 64, requires_grad=True)
        xd = x.detach().to("neuron").requires_grad_(True)
        y = xd[:, :, :, :, :32].contiguous()
        assert torch.equal(y.detach().cpu(), x[:, :, :, :, :32].detach().contiguous())
        y.sum().backward()
        ref = torch.zeros_like(x)
        ref[..., :32] = 1
        assert torch.equal(xd.grad.cpu(), ref)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
    def test_coalesce_offset_transposed_views(self, dtype):
        """Transposed views at different storage offsets merge to rank 3 and each match CPU."""
        width = 128 // dtype.itemsize
        base = _coalesce_base((3, 4, 8, 16, width), dtype)
        base_neuron = base.to("neuron")
        for i in range(base.shape[0]):
            v = base_neuron[i].permute(2, 0, 1, 3)
            assert v.storage_offset() == i * v.numel()
            got = v.contiguous()
            assert torch.equal(got.cpu(), base[i].permute(2, 0, 1, 3).contiguous())

    @pytest.mark.parametrize(
        "dtype,width,view,coalesced",
        [
            (torch.bfloat16, 64, "select", True),
            (torch.float16, 33, "select", True),
            (torch.float32, 17, "select", True),
            (torch.float32, 32, "select", True),
            (torch.int32, 32, "select", True),
            (torch.bfloat16, 64, "rank3", True),
            (torch.bfloat16, 32, "select", False),
            (torch.bfloat16, 65, "select", False),
            (torch.float32, 16, "select", False),
            (torch.float32, 33, "select", False),
            (torch.int16, 64, "select", False),
            (torch.int8, 128, "select", False),
            (torch.bfloat16, 64, "transpose", False),
            (torch.bfloat16, 128, "step2", False),
        ],
        ids=[
            "bf16_128B",
            "fp16_66B",
            "fp32_68B",
            "fp32_128B",
            "int32_128B",
            "bf16_rank3",
            "bf16_64B",
            "bf16_130B",
            "fp32_64B",
            "fp32_132B",
            "int16_128B",
            "int8_128B",
            "bf16_outer_transposed",
            "bf16_last_stride2",
        ],
    )
    def test_coalesced_rank_in_compiled_graph(
        self, monkeypatch, tmp_path, dtype, width, view, coalesced
    ):
        """In the gate the compiled contiguous graph has a rank-2 input; outside it, rank 3 or 4."""
        # contiguous is not on the dynamic-NKI allowlist, so this keeps it on the static path.
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", "1")
        monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", str(tmp_path))
        monkeypatch.setenv("TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "1")
        # A fresh leading dim, so the graph compiles in this process and is dumped.
        rows = random.randrange(1 << 12, 1 << 14)
        base = torch.zeros(2, rows, 2, 10, width, dtype=dtype, device="neuron")
        views = {
            "select": lambda t: t[:, :, :, 5],
            "rank3": lambda t: t[0, :, :, 5],
            "transpose": lambda t: t[:, :, :, 5].transpose(0, 1),
            "step2": lambda t: t[:, :, :, 5, ::2],
        }
        v = views[view](base)
        got = v.contiguous()
        assert got.shape == v.shape and torch.equal(got.cpu(), v.cpu())
        ranks = []
        for meta in tmp_path.glob("neuronx-cc/*/metadata.txt"):
            if "aten::contiguous" in meta.read_text():
                mlir = (meta.parent / "module.mlir").read_text()
                arg = re.search(r"%arg0: tensor<([0-9x]+)x[a-z]", mlir)
                ranks.append(arg.group(1).count("x") + 1)
        if dtype not in (torch.int8, torch.int16):
            assert ranks, "no contiguous graph was compiled"
        assert (2 in ranks) == coalesced, ranks

"""End-to-end tests for the grid_sampler decompositions under torch.compile.

Checks numerics (the compiled graph agrees with CPU, forward and backward) and
routing (the grid_sampler decompositions are in the Neuron table). AOTAutograd
derives the backward from the traced forward decomposition, so a differentiable
grid_sample compiles end-to-end once the forward decomposition uses lowered
primitives.
"""

import itertools

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import torch_neuronx

aten = torch.ops.aten

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)

MODES_2D = ["bilinear", "nearest", "bicubic"]
MODES_3D = ["bilinear", "nearest"]  # bicubic is not defined for 3D by aten
PADDING = ["zeros", "border", "reflection"]


def _compiled(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="neuron", fullgraph=True)


# --- routing ---
class TestDecompositionRouting:
    @pytest.mark.parametrize(
        "op",
        [
            aten.grid_sampler_2d.default,
            aten.grid_sampler_2d_backward.default,
            aten.grid_sampler_3d.default,
            aten.grid_sampler_3d_backward.default,
        ],
        ids=str,
    )
    def test_registered_in_the_neuron_table(self, op):
        from torch_neuronx.compiler.api import get_neuron_decompositions

        assert op in get_neuron_decompositions(), f"{op} missing from the Neuron table"


# --- forward numerics ---
class TestForward:
    @pytest.mark.parametrize("mode,padding", list(itertools.product(MODES_2D, PADDING)))
    @pytest.mark.parametrize("align", [False, True])
    def test_2d(self, mode, padding, align):
        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=align)

        x = torch.randn(2, 3, 5, 6)
        g = torch.rand(2, 7, 8, 2) * 4 - 2
        expected = fn(x, g)
        got = _compiled(fn)(x.to("neuron"), g.to("neuron"))
        torch.testing.assert_close(got.cpu(), expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("mode,padding", list(itertools.product(MODES_3D, PADDING)))
    @pytest.mark.parametrize("align", [False, True])
    def test_3d(self, mode, padding, align):
        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=align)

        x = torch.randn(2, 3, 4, 5, 6)
        g = torch.rand(2, 3, 4, 5, 3) * 4 - 2
        expected = fn(x, g)
        got = _compiled(fn)(x.to("neuron"), g.to("neuron"))
        torch.testing.assert_close(got.cpu(), expected, atol=1e-4, rtol=1e-4)


# --- backward numerics ---
class TestBackward:
    """AOTAutograd generates the backward from the traced forward."""

    @pytest.mark.parametrize("mode", MODES_2D)
    @pytest.mark.parametrize("padding", PADDING)
    def test_2d_backward(self, mode, padding):
        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=False)

        x_cpu = torch.randn(2, 3, 5, 6, requires_grad=True)
        g_cpu = (torch.rand(2, 7, 8, 2) * 4 - 2).requires_grad_(True)
        x_n = x_cpu.detach().clone().to("neuron").requires_grad_(True)
        g_n = g_cpu.detach().clone().to("neuron").requires_grad_(True)

        out_cpu = fn(x_cpu, g_cpu)
        grad = torch.randn_like(out_cpu)
        out_cpu.backward(grad)

        out_n = _compiled(fn)(x_n, g_n)
        out_n.backward(grad.to("neuron"))

        torch.testing.assert_close(out_n.detach().cpu(), out_cpu.detach(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_n.grad.cpu(), x_cpu.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(g_n.grad.cpu(), g_cpu.grad, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize("mode", MODES_3D)
    @pytest.mark.parametrize("padding", PADDING)
    def test_3d_backward(self, mode, padding):
        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=False)

        x_cpu = torch.randn(2, 3, 4, 5, 6, requires_grad=True)
        g_cpu = (torch.rand(2, 3, 4, 5, 3) * 4 - 2).requires_grad_(True)
        x_n = x_cpu.detach().clone().to("neuron").requires_grad_(True)
        g_n = g_cpu.detach().clone().to("neuron").requires_grad_(True)

        out_cpu = fn(x_cpu, g_cpu)
        grad = torch.randn_like(out_cpu)
        out_cpu.backward(grad)

        out_n = _compiled(fn)(x_n, g_n)
        out_n.backward(grad.to("neuron"))

        torch.testing.assert_close(out_n.detach().cpu(), out_cpu.detach(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_n.grad.cpu(), x_cpu.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(g_n.grad.cpu(), g_cpu.grad, atol=1e-3, rtol=1e-3)


# --- grid_sampler_2d: the single gather's layouts and nkilib's kernel ---
def _close_to_float64(got, x, g, mode, padding, align):
    """``got`` against ATen in float64 on the values the call saw, at the call dtype's precision."""
    ref = F.grid_sample(
        x.double(), g.double(), mode=mode, padding_mode=padding, align_corners=align
    )
    eps = {torch.float32: 1e-5, torch.bfloat16: 2**-7, torch.float16: 2**-10}[x.dtype]
    scale = max(1.0, ref.abs().max().item())
    torch.testing.assert_close(got.cpu().double(), ref, atol=4 * eps * scale, rtol=0)


def _kernel_expected():
    """Whether grid_sampler_2d calls here can run nkilib's kernel: trn2, and an nkilib with it."""
    from torch_neuronx.python_ops.nki_kernels import grid_sample as nki_grid_sample
    from torch_neuronx.utils import get_platform_target

    try:
        return nki_grid_sample._has_nki_grid_sample and get_platform_target() == "trn2"
    except RuntimeError:
        return False


@pytest.fixture
def grid_sampler_2d_calls(monkeypatch):
    """Count the grid_sampler_2d forwards that nkilib's kernel and the single gather run, and
    the backward decompositions.

    A kernel call counts only when it returns. A failed kernel call falls back to the single
    gather, which then counts. The counts are of traces: eager lowering is forced to trace
    again (its HLO caches would skip the decompositions), and each test compiles after
    ``torch._dynamo.reset``.
    """
    from tests.utils.neuron_test_utils import force_cold_hlo_cache
    from torch_neuronx.neuron_dynamo_backend import decompositions
    from torch_neuronx.python_ops.nki_kernels import grid_sample as nki_grid_sample

    force_cold_hlo_cache(monkeypatch)
    calls = {"kernel": 0, "single_gather": 0, "backward": 0}
    kernel = nki_grid_sample._wrapped_grid_sample

    class CountingKernel:
        def __getitem__(self, launch_grid):
            launch = kernel[launch_grid]

            def counting_launch(*args):
                out = launch(*args)
                calls["kernel"] += 1
                return out

            return counting_launch

    monkeypatch.setattr(nki_grid_sample, "_wrapped_grid_sample", CountingKernel())
    single_gather = decompositions._grid_sampler_2d_single_gather

    def counting_single_gather(*args):
        calls["single_gather"] += 1
        return single_gather(*args)

    monkeypatch.setattr(decompositions, "_grid_sampler_2d_single_gather", counting_single_gather)
    # the backward decomposition's body (the compile table is a copy taken at backend creation)
    backward = decompositions._grid_sampler_2d_backward_impl

    def counting_backward(*args, **kwargs):
        calls["backward"] += 1
        return backward(*args, **kwargs)

    monkeypatch.setattr(decompositions, "_grid_sampler_2d_backward_impl", counting_backward)
    return calls


class TestSingleGatherLayouts:
    """Forward calls that take each layout of the single gather (nkilib's kernel turned off)."""

    @pytest.mark.parametrize(
        "shape,mode",
        [
            ((1, 3, 33, 47, 33, 47), "bilinear"),  # quad: narrow rows, odd width
            ((2, 4, 16, 20, 16, 20), "bilinear"),  # quad: narrow rows, even width
            ((1, 3, 300, 400, 10, 12), "bilinear"),  # plain: a large input for few samples
            ((1, 288, 8, 10, 6, 7), "bilinear"),  # plain: rows past 512 bytes, even width
            ((1, 288, 8, 9, 6, 7), "bilinear"),  # quad: rows past 512 bytes, odd width
            ((2, 3, 5, 6, 7, 8), "nearest"),  # one row of C per sample
            ((1, 288, 8, 9, 6, 7), "nearest"),  # the quad's first C: rows past 512 bytes, odd width
        ],
    )
    @pytest.mark.parametrize("padding", PADDING)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_forward(self, monkeypatch, shape, mode, padding, dtype):
        from torch_neuronx.neuron_dynamo_backend import decompositions

        monkeypatch.setattr(decompositions, "grid_sample_nki_eligible", lambda *args: False)

        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=False)

        n, c, h, w, oh, ow = shape
        torch.manual_seed(0)
        x = torch.randn(n, c, h, w).to(dtype)
        g = (torch.rand(n, oh, ow, 2) * 2.4 - 1.2).to(dtype)
        _close_to_float64(_compiled(fn)(x.to("neuron"), g.to("neuron")), x, g, mode, padding, False)


# (shape, mode, padding, align_corners) of the fast path's forward and training checks
_FAST_PATH_CASES = [
    ((1, 3, 48, 64, 48, 64), "bilinear", "border", True),
    ((2, 16, 32, 40, 24, 30), "bilinear", "zeros", False),
    ((1, 8, 33, 47, 20, 25), "nearest", "reflection", False),
]


@pytest.mark.skipif(
    not _kernel_expected(), reason="needs trn2 and an nkilib with grid_sample_supported"
)
class TestNkiFastPath:
    """On trn2 the forward runs nkilib's grid_sample kernel; the backward stays on the
    grid_sampler_2d_backward decomposition (autograd records it above the forward decomposition)."""

    @pytest.mark.parametrize(
        "shape,dtype,taken",
        [
            ((1, 3, 720, 1280, 720, 1280), torch.float32, True),
            ((2, 16, 32, 40, 24, 30), torch.bfloat16, True),
            ((1, 8, 33, 47, 20, 25), torch.float16, True),
            ((1, 511, 8, 8, 8, 8), torch.float32, True),  # 2044-byte rows
            ((1, 512, 8, 8, 8, 8), torch.float32, False),  # 2048-byte rows: the single gather
            ((1, 3, 8, 8, 8, 8), torch.float64, False),  # float64: the single gather
        ],
    )
    def test_routing(self, shape, dtype, taken):
        from torch_neuronx.python_ops.nki_kernels.grid_sample import grid_sample_nki_eligible

        n, c, h, w, oh, ow = shape
        x = torch.empty(n, c, h, w, dtype=dtype, device="neuron")
        g = torch.empty(n, oh, ow, 2, dtype=dtype, device="neuron")
        assert grid_sample_nki_eligible(x, g, 0, 0) is taken
        assert grid_sample_nki_eligible(x, g, 2, 0) is False  # bicubic

    @pytest.mark.parametrize("shape,mode,padding,align", _FAST_PATH_CASES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_forward(self, grid_sampler_2d_calls, shape, mode, padding, align, dtype):
        def fn(x, g):
            return F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=align)

        n, c, h, w, oh, ow = shape
        torch.manual_seed(0)
        x = torch.randn(n, c, h, w).to(dtype)
        g = (torch.rand(n, oh, ow, 2) * 2.2 - 1.1).to(dtype)
        _close_to_float64(_compiled(fn)(x.to("neuron"), g.to("neuron")), x, g, mode, padding, align)
        assert grid_sampler_2d_calls["kernel"] >= 1
        assert grid_sampler_2d_calls["single_gather"] == 0

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
    @pytest.mark.parametrize("shape,mode,padding,align", _FAST_PATH_CASES)
    def test_training(self, grid_sampler_2d_calls, compiled, shape, mode, padding, align):
        def loss_fn(x, g, weight):
            out = F.grid_sample(x, g, mode=mode, padding_mode=padding, align_corners=align)
            return (out * weight).sum()

        n, c, h, w, oh, ow = shape
        torch.manual_seed(0)
        x = torch.randn(n, c, h, w, dtype=torch.float64)
        g = torch.rand(n, oh, ow, 2, dtype=torch.float64) * 2.2 - 1.1
        weight = torch.randn(n, c, oh, ow, dtype=torch.float64)
        x_ref = x.clone().requires_grad_(True)
        g_ref = g.clone().requires_grad_(True)
        loss_fn(x_ref, g_ref, weight).backward()

        x_n = x.float().to("neuron").requires_grad_(True)
        g_n = g.float().to("neuron").requires_grad_(True)
        fn = _compiled(loss_fn) if compiled else loss_fn
        fn(x_n, g_n, weight.float().to("neuron")).backward()

        for got, ref in ((x_n.grad, x_ref.grad), (g_n.grad, g_ref.grad)):
            atol = 1e-4 * max(1.0, ref.abs().max().item())
            torch.testing.assert_close(got.cpu().double(), ref, atol=atol, rtol=1e-4)
        assert grid_sampler_2d_calls["kernel"] >= 1
        assert grid_sampler_2d_calls["single_gather"] == 0
        assert grid_sampler_2d_calls["backward"] >= 1

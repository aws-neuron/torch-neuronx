"""
E2E tests for the static-N cumsum lowering (torch.compile / neuron backend).
"""

import logging

import pytest
import torch

logger = logging.getLogger(__name__)


CUMSUM_1D_CASES = [
    pytest.param(128, True, id="128-numerics"),
    pytest.param(32768, False, id="32768-crosses-4gb"),
    pytest.param(49152, False, id="49152-production-regression"),
]


class TestCumsumStaticNRegression:
    """Regression for the static-N cumsum tril lowering (TorchToStablehlo).

    The static branch of ``ConvertAtenOp<AtenCumsumOp>`` used to build the
    [N, N] triangular ones matrix as a dense constant. For the Qwen3-VL /
    HiDream-O1-Image ``mask.flatten().to(f32).cumsum(0) - 1`` path (N=49152),
    the [N, N] f32 tril intermediate is 49152 * 49152 * 4 = 9.66 GB, well
    past the compiler input parse limit and the per-core HBM budget.
    The fix builds the tril via ``iota + compare + convert``, so the
    compiler can fuse the tril-@-matmul and never materialize a physical
    [N, N] intermediate.

    The regression signal is end-to-end run on device, not compile-only:
    the intermediate must be fused away at runtime for the graph to survive.
    """

    @pytest.mark.parametrize("n,checks_numerics", CUMSUM_1D_CASES)
    def test_cumsum_1d_static_shape(self, n, checks_numerics):
        """Static 1-D cumsum across three N.

        N=128 is a small-shape numerics sanity check against CPU. N=32768 is
        the smallest 1-D shape whose f32 tril intermediate crosses 4 GB
        (32768**2 * 4 = 4.29 GB). N=49152 matches the exact Qwen3-VL /
        HiDream-O1-Image failure shape (9.66 GB intermediate). For the large
        N, running to completion is the assertion; a 49152-element CPU
        compare is slow and adds no regression signal beyond survival.
        """

        def fn(x):
            return torch.cumsum(x, dim=0)

        x_cpu = torch.randn(n, dtype=torch.float32)
        with torch.no_grad():
            compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
            neuron_out = compiled_fn(x_cpu.to("neuron"))

        assert neuron_out.shape == (n,)
        assert neuron_out.dtype == torch.float32
        if checks_numerics:
            cpu_out = fn(x_cpu)
            torch.testing.assert_close(neuron_out.cpu(), cpu_out, rtol=1e-5, atol=1e-5)

    def test_cumsum_masked_scatter_index_pattern(self):
        """The Qwen3-VL / HiDream-O1-Image ``get_placeholder_mask`` fragment.

        ``mask.flatten().to(f32).cumsum(0) - 1`` computes scatter indices
        from a boolean mask. This is the exact graph that hit exit 70;
        the compiled graph must run end-to-end on device.
        """

        def fn(mask):
            return mask.flatten().to(torch.float32).cumsum(0) - 1.0

        torch.manual_seed(0)
        mask_cpu = torch.rand(1, 96, 512) > 0.5
        with torch.no_grad():
            cpu_out = fn(mask_cpu)
            compiled_fn = torch.compile(fn, backend="neuron", fullgraph=True)
            neuron_out = compiled_fn(mask_cpu.to("neuron"))

        torch.testing.assert_close(neuron_out.cpu(), cpu_out, rtol=1e-3, atol=1e-3)


# (length, number of _int_cumsum calls): one block up to 128, a block-total scan above it,
# and a second level above 128 * 128.
_INT_CUMSUM_LENGTHS = [
    (2, 1),
    (127, 1),
    (128, 1),
    (129, 2),
    (256, 2),
    (257, 2),
    (16384, 2),
    (16385, 3),
]


def _count_int_cumsum_calls(monkeypatch):
    from torch_neuronx.python_ops.torch_mlir.ops import reduction

    calls = []
    real = reduction._int_cumsum

    def counted(x, dim):
        calls.append(x.size(dim))
        return real(x, dim)

    monkeypatch.setattr(reduction, "_int_cumsum", counted)
    return calls


class TestIntegerCumsumCompile:
    """A compiled integer cumsum uses the integer-add scan of eager ``cumsum``.

    The matmul lowering clamps integer inputs to [0, 255] above 128 elements that are not
    a multiple of 128, and in row batches. Its sums above 2**24 have fp32 precision.
    """

    @pytest.mark.parametrize(
        "n,calls", _INT_CUMSUM_LENGTHS, ids=[str(n) for n, _ in _INT_CUMSUM_LENGTHS]
    )
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
    def test_values_above_255_and_2_16(self, monkeypatch, dtype, n, calls):
        g = torch.Generator().manual_seed(n)
        x = torch.randint(-70000, 70000, (n,), generator=g).to(dtype)
        x[0] = 1000
        seen = _count_int_cumsum_calls(monkeypatch)
        torch._dynamo.reset()
        got = torch.compile(
            lambda t: torch.cumsum(t, 0), backend="neuron", fullgraph=True, dynamic=False
        )(x.to("neuron"))
        assert len(seen) == calls
        torch.testing.assert_close(got.cpu(), x.cumsum(0), rtol=0, atol=0)

    @pytest.mark.parametrize("n", [128, 129, 16385])
    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
    def test_sums_above_2_24(self, dtype, n):
        total = (1 << 31) - 1
        x = torch.full((n,), total // n, dtype=dtype)
        x[-1] += total - int(x.sum())
        torch._dynamo.reset()
        got = torch.compile(
            lambda t: torch.cumsum(t, 0), backend="neuron", fullgraph=True, dynamic=False
        )(x.to("neuron"))
        torch.testing.assert_close(got.cpu(), x.cumsum(0), rtol=0, atol=0)
        assert got[-1].item() == total

    @pytest.mark.parametrize(
        "shape,dim", [((4, 257), -1), ((129, 3), 0), ((2, 300, 3), 1)], ids=["rows", "dim0", "3d"]
    )
    @pytest.mark.parametrize("mode", ["eager", "compile"])
    def test_dims(self, mode, shape, dim):
        g = torch.Generator().manual_seed(0)
        x = torch.randint(-70000, 70000, shape, generator=g)
        torch._dynamo.reset()
        fn = lambda t: torch.cumsum(t, dim)  # noqa: E731
        run = (
            torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            if mode == "compile"
            else fn
        )
        torch.testing.assert_close(run(x.to("neuron")).cpu(), fn(x), rtol=0, atol=0)

    @pytest.mark.parametrize(
        "in_dtype,dtype",
        [
            (torch.int64, torch.int32),
            (torch.bool, None),
            (torch.int64, torch.int16),
            (torch.int64, torch.int8),
            (torch.int32, torch.uint8),
        ],
        ids=[
            "int64_to_int32",
            "bool",
            "int64_to_int16_wraps",
            "int64_to_int8_wraps",
            "uint8_wraps",
        ],
    )
    @pytest.mark.parametrize("mode", ["eager", "compile"])
    def test_result_dtype(self, mode, in_dtype, dtype):
        g = torch.Generator().manual_seed(0)
        x = torch.randint(-300, 300, (129,), generator=g).to(in_dtype)
        if in_dtype == torch.int64 and dtype == torch.int16:
            x = x.abs() * 10
        fn = lambda t: torch.cumsum(t, 0, dtype=dtype)  # noqa: E731
        torch._dynamo.reset()
        run = (
            torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            if mode == "compile"
            else fn
        )
        got = run(x.to("neuron")).cpu()
        assert got.dtype == fn(x).dtype
        torch.testing.assert_close(got, fn(x), rtol=0, atol=0)

    @pytest.mark.parametrize("experts,total", [(32, 65536), (129, 40000)])
    @pytest.mark.parametrize("mode", ["eager", "compile"])
    def test_repeat_interleave_with_output_size(self, monkeypatch, mode, experts, total):
        """MoE expert bias rows: ``b.repeat_interleave(counts, 0, output_size=R)``."""
        g = torch.Generator().manual_seed(experts)
        counts = torch.multinomial(torch.ones(experts), total, replacement=True, generator=g)
        counts = counts.bincount(minlength=experts)
        b = torch.randn(experts, 8, generator=g).to(torch.bfloat16)

        def fn(bias, c):
            return bias.repeat_interleave(c, dim=0, output_size=total)

        seen = _count_int_cumsum_calls(monkeypatch)
        torch._dynamo.reset()
        run = (
            torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
            if mode == "compile"
            else fn
        )
        got = run(b.to("neuron"), counts.to("neuron")).cpu()
        if mode == "compile":
            assert seen
        torch.testing.assert_close(got, fn(b, counts), rtol=0, atol=0)

    def test_out_and_inplace(self, monkeypatch):
        def fn(t):
            out = torch.empty_like(t)
            torch.cumsum(t, 0, out=out)
            return out, t.clone().cumsum_(0)

        x = torch.full((129,), 1000, dtype=torch.int32)
        seen = _count_int_cumsum_calls(monkeypatch)
        torch._dynamo.reset()
        got = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)(x.to("neuron"))
        assert seen
        for g in got:
            torch.testing.assert_close(g.cpu(), x.cumsum(0, dtype=torch.int32), rtol=0, atol=0)

    @pytest.mark.parametrize(
        "batch,seq",
        [(4, 16384), (4, 16512), (2, 32768), (8, 16384)],
        ids=["4x16384", "4x16512", "2x32768", "8x16384"],
    )
    def test_flag_count_with_a_sum_of_the_flags(self, monkeypatch, batch, seq):
        """Document starts from per-token document ends, counted with cumsum and summed."""
        gen = torch.Generator().manual_seed(batch * seq)
        end = torch.empty(batch, seq, dtype=torch.int32)
        for i in range(batch):
            s = 0
            while s < seq:
                n = min(seq - s, int(torch.randint(1, max(2, seq // 3), (1,), generator=gen)))
                end[i, s : s + n] = s + n - 1
                s += n

        def fn(e):
            last = torch.cat(
                [e[:, 1:] != e[:, :-1], torch.ones_like(e[:, :1], dtype=torch.bool)], 1
            )
            new = torch.cat([torch.ones_like(last[:, :1]), last[:, :-1]], 1).reshape(-1)
            return torch.cumsum(new, 0, dtype=torch.int32), new.sum()

        seen = _count_int_cumsum_calls(monkeypatch)
        torch._dynamo.reset()
        got = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)(end.to("neuron"))
        assert seen and seen[0] == batch * seq
        for out, want in zip(got, fn(end), strict=True):
            torch.testing.assert_close(out.cpu(), want, rtol=0, atol=0)

    def test_float_cumsum_keeps_the_matmul_lowering(self, monkeypatch):
        seen = _count_int_cumsum_calls(monkeypatch)
        x = torch.randn(129)
        torch._dynamo.reset()
        got = torch.compile(
            lambda t: torch.cumsum(t, 0), backend="neuron", fullgraph=True, dynamic=False
        )(x.to("neuron"))
        assert not seen
        torch.testing.assert_close(got.cpu(), x.cumsum(0), rtol=1e-5, atol=1e-4)


_CUMMAXMIN_SCENARIOS = [
    pytest.param(lambda: torch.randn(3, 5), id="random"),
    pytest.param(lambda: torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0]]), id="ties"),
    pytest.param(lambda: torch.tensor([[1.0, float("nan"), 2.0, 0.5, 3.0]]), id="nan"),
]


class TestCummaxCumminCompile:
    """cummax/cummin on the compile path decompose to the Hillis-Steele scan."""

    @pytest.mark.parametrize("fn", [torch.cummax, torch.cummin], ids=["cummax", "cummin"])
    @pytest.mark.parametrize("make_x", _CUMMAXMIN_SCENARIOS)
    def test_compile(self, fn, make_x):
        def g(t):
            v, idx = fn(t, 1)
            return v + 1.0, idx

        x = make_x()
        cpu_v, cpu_i = g(x)
        torch._dynamo.reset()
        neuron_v, neuron_i = torch.compile(g, backend="neuron", fullgraph=True)(x.to("neuron"))
        torch.testing.assert_close(neuron_v.cpu(), cpu_v, equal_nan=True)
        torch.testing.assert_close(neuron_i.cpu(), cpu_i)

    @pytest.mark.parametrize("fn", [torch.cummax, torch.cummin], ids=["cummax", "cummin"])
    def test_compile_out(self, fn):
        # Only cummax.default/cummin.default register a decomposition, so the .out
        # overload must be functionalized to .default to hit it. This pins that
        # behavior; a regression would give the backend an unregistered .out.
        def g(t):
            v = torch.empty_like(t)
            i = torch.empty(t.shape, dtype=torch.int64, device=t.device)
            fn(t, 1, out=(v, i))
            return v, i

        x = torch.randn(3, 5)
        cpu_v, cpu_i = g(x)
        torch._dynamo.reset()
        neuron_v, neuron_i = torch.compile(g, backend="neuron", fullgraph=True)(x.to("neuron"))
        torch.testing.assert_close(neuron_v.cpu(), cpu_v)
        torch.testing.assert_close(neuron_i.cpu(), cpu_i)

    @pytest.mark.parametrize("fn", [torch.cummax, torch.cummin], ids=["cummax", "cummin"])
    def test_compile_backward(self, fn):
        def g(t):
            v, _ = fn(t, 1)
            return v

        x = torch.randn(3, 5, requires_grad=True)
        grad = torch.randn(3, 5)
        (g(x) * grad).sum().backward()
        cpu_grad = x.grad.clone()

        torch._dynamo.reset()
        xn = x.detach().to("neuron").requires_grad_(True)
        compiled = torch.compile(g, backend="neuron", fullgraph=True)
        (compiled(xn) * grad.to("neuron")).sum().backward()
        torch.testing.assert_close(xn.grad.cpu(), cpu_grad)

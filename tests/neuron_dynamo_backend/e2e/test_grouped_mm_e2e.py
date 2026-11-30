# ruff: noqa: N803, N806
"""
E2E tests for grouped_mm decomposition (aten._grouped_mm.default)

Tests both the 2Dx2D and 2Dx3D variants with aligned and non-aligned offsets. The classes
that derive from ``_InGraphCase`` test the in-graph ragged NKI lowering, which needs
the dynamic NKI kernels on at import (the default).
"""

import math
import re
from math import sqrt

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch._dynamo.utils import counters

assert torch.neuron.device_count() > 0, "No neuron devices were discovered."

# 2D x 2D configs: (D1, T, D2, offsets, dtype)
GMM_2D_2D_CONFIGS = [
    pytest.param(128, 64, 256, [16, 40, 64], torch.bfloat16, id="2dx2d-t64-nonaligned-bf16"),
    pytest.param(128, 512, 256, [128, 256, 512], torch.bfloat16, id="2dx2d-aligned-bf16"),
    pytest.param(128, 384, 256, [128, 256, 384], torch.bfloat16, id="2dx2d-aligned-3groups-bf16"),
    pytest.param(128, 512, 256, [100, 300, 512], torch.bfloat16, id="2dx2d-nonaligned-bf16"),
    pytest.param(
        128, 512, 256, [50, 200, 350, 512], torch.bfloat16, id="2dx2d-nonaligned-4groups-bf16"
    ),
    pytest.param(256, 1024, 512, [256, 512, 1024], torch.bfloat16, id="2dx2d-large-aligned-bf16"),
    pytest.param(128, 32, 256, [10, 32], torch.bfloat16, id="2dx2d-t32-nonaligned-bf16"),
    pytest.param(128, 96, 256, [40, 96], torch.bfloat16, id="2dx2d-t96-nonaligned-bf16"),
    pytest.param(128, 512, 256, [0, 256, 512], torch.bfloat16, id="2dx2d-empty-first-bf16"),
    pytest.param(128, 512, 256, [128, 128, 512], torch.bfloat16, id="2dx2d-empty-middle-bf16"),
    pytest.param(128, 512, 256, [128, 512, 512], torch.bfloat16, id="2dx2d-empty-last-bf16"),
    pytest.param(128, 512, 256, [512], torch.bfloat16, id="2dx2d-single-group-bf16"),
    pytest.param(
        128,
        640,
        256,
        [80, 160, 240, 320, 400, 480, 560, 640],
        torch.bfloat16,
        id="2dx2d-8groups-bf16",
    ),
    pytest.param(256, 512, 1024, [128, 384, 512], torch.bfloat16, id="2dx2d-wide-d2-bf16"),
    pytest.param(128, 512, 256, [100, 200, 300], torch.bfloat16, id="2dx2d-unassigned-tail-bf16"),
    pytest.param(128, 512, 256, [256, 256, 256, 512], torch.bfloat16, id="2dx2d-middle-empty-bf16"),
    pytest.param(
        512, 4096, 32768, [1024, 2048, 3072, 4096], torch.bfloat16, id="2dx2d-wide-d2-32k-bf16"
    ),
    pytest.param(
        2880, 4096, 5760, [512, 1024, 2048, 3072, 4096], torch.bfloat16, id="2dx2d-stress-bf16"
    ),
    pytest.param(8, 16, 8, [3, 8], torch.bfloat16, id="2dx2d-tiny-narrow-diag-bf16"),
    pytest.param(8, 16, 8, [8, 16], torch.bfloat16, id="2dx2d-tiny-aligned-diag-bf16"),
]

# 2D x 3D configs: (T, K, N, G, offsets, dtype)
GMM_2D_3D_CONFIGS = [
    pytest.param(64, 128, 256, 3, [16, 40, 64], torch.bfloat16, id="2dx3d-t64-nonaligned-bf16"),
    pytest.param(512, 128, 256, 4, [128, 256, 384, 512], torch.bfloat16, id="2dx3d-aligned-bf16"),
    pytest.param(
        512, 128, 256, 3, [128, 384, 512], torch.bfloat16, id="2dx3d-aligned-3groups-bf16"
    ),
    pytest.param(
        512, 128, 256, 4, [100, 300, 400, 512], torch.bfloat16, id="2dx3d-nonaligned-bf16"
    ),
    pytest.param(
        512, 128, 256, 3, [50, 200, 512], torch.bfloat16, id="2dx3d-nonaligned-3groups-bf16"
    ),
    pytest.param(
        1024, 128, 512, 4, [256, 512, 768, 1024], torch.bfloat16, id="2dx3d-large-aligned-bf16"
    ),
    pytest.param(512, 352, 256, 3, [128, 384, 512], torch.bfloat16, id="2dx3d-nonaligned-K-bf16"),
    pytest.param(32, 128, 256, 3, [10, 20, 32], torch.bfloat16, id="2dx3d-t32-nonaligned-bf16"),
    pytest.param(96, 128, 256, 3, [30, 60, 96], torch.bfloat16, id="2dx3d-t96-nonaligned-bf16"),
    pytest.param(512, 128, 256, 3, [0, 256, 512], torch.bfloat16, id="2dx3d-empty-first-bf16"),
    pytest.param(512, 128, 256, 3, [128, 128, 512], torch.bfloat16, id="2dx3d-empty-middle-bf16"),
    pytest.param(512, 128, 256, 3, [128, 512, 512], torch.bfloat16, id="2dx3d-empty-last-bf16"),
    pytest.param(512, 128, 256, 1, [512], torch.bfloat16, id="2dx3d-single-group-bf16"),
    pytest.param(
        640,
        128,
        256,
        8,
        [80, 160, 240, 320, 400, 480, 560, 640],
        torch.bfloat16,
        id="2dx3d-8groups-bf16",
    ),
    pytest.param(512, 8, 256, 3, [128, 384, 512], torch.bfloat16, id="2dx3d-k8-thin-bf16"),
    pytest.param(200, 128, 256, 3, [80, 160, 200], torch.bfloat16, id="2dx3d-r200-nonaligned-bf16"),
    pytest.param(300, 128, 256, 3, [64, 200, 300], torch.bfloat16, id="2dx3d-r300-nonaligned-bf16"),
    pytest.param(512, 1024, 128, 3, [128, 384, 512], torch.bfloat16, id="2dx3d-k1024-wide-bf16"),
    pytest.param(1, 128, 256, 1, [1], torch.bfloat16, id="2dx3d-t1-single-token-bf16"),
    pytest.param(
        127, 256, 512, 4, [30, 60, 100, 127], torch.bfloat16, id="2dx3d-t127-nonaligned-bf16"
    ),
    pytest.param(
        513, 128, 256, 4, [128, 256, 400, 513], torch.bfloat16, id="2dx3d-t513-nonaligned-bf16"
    ),
    pytest.param(
        512, 128, 256, 4, [50, 150, 250, 350], torch.bfloat16, id="2dx3d-unassigned-tail-bf16"
    ),
    pytest.param(
        512, 128, 256, 4, [256, 256, 256, 512], torch.bfloat16, id="2dx3d-middle-empty-bf16"
    ),
    pytest.param(512, 128, 256, 3, [0, 0, 0], torch.bfloat16, id="2dx3d-no-rows-assigned-bf16"),
    pytest.param(
        1024, 128, 32768, 4, [200, 500, 800, 1024], torch.bfloat16, id="2dx3d-wide-n-32k-bf16"
    ),
    pytest.param(
        4096, 2880, 5760, 32, list(range(128, 4097, 128)), torch.bfloat16, id="2dx3d-stress-bf16"
    ),
]


class TestGroupedMmE2E:
    """E2E tests verifying grouped_mm decompositions match ATen's CPU torch._grouped_mm."""

    @pytest.mark.parametrize("D1,T,D2,offsets,dtype", GMM_2D_2D_CONFIGS)
    def test_grouped_mm_2d_2d(self, D1, T, D2, offsets, dtype):
        torch.manual_seed(0)
        scale = 1.0 / math.sqrt(T)
        a = (torch.randn(D1, T) * scale).to(dtype)
        b = (torch.randn(T, D2) * scale).to(dtype)
        offs = torch.tensor(offsets, dtype=torch.int32)

        def fn(a, b, offs):
            return torch._grouped_mm(a, b, offs=offs)

        with torch.no_grad():
            ref_out = torch._grouped_mm(a, b, offs)
            compiled_fn = torch.compile(fn, backend="neuron")
            neuron_out = compiled_fn(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        torch.testing.assert_close(neuron_out.cpu(), ref_out)

    @pytest.mark.parametrize("T,K,N,G,offsets,dtype", GMM_2D_3D_CONFIGS)
    def test_grouped_mm_2d_3d(self, T, K, N, G, offsets, dtype):
        torch.manual_seed(0)
        scale = 1.0 / math.sqrt(K)
        a = (torch.randn(T, K) * scale).to(dtype)
        b = (torch.randn(G, K, N) * scale).to(dtype)
        offs = torch.tensor(offsets, dtype=torch.int32)

        def fn(a, b, offs):
            return torch._grouped_mm(a, b, offs=offs)

        with torch.no_grad():
            ref_out = torch._grouped_mm(a, b, offs)
            compiled_fn = torch.compile(fn, backend="neuron")
            neuron_out = compiled_fn(a.to("neuron"), b.to("neuron"), offs.to("neuron"))

        assert neuron_out.shape == ref_out.shape
        # ATen leaves output rows past ``offs[-1]`` uninitialized, so only compare assigned rows.
        limit = int(offs[-1])
        torch.testing.assert_close(neuron_out.cpu()[:limit], ref_out[:limit])


R, G = 4096, 8


class _InGraphCase:
    """The in-graph lowering needs dynamic NKI kernels at import; the thresholds are for LNC=2."""

    @pytest.fixture(autouse=True)
    def _dynamic_kernels(self):
        from torch_neuronx.utils import get_logical_neuron_cores, use_dynamic_nki_kernels

        if not use_dynamic_nki_kernels():
            pytest.skip("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0 turns the decomposition off")
        if int(get_logical_neuron_cores()) != 2:
            pytest.skip("the thresholds below are set for two logical cores")
        counters.clear()


def _counts(kind, rows, groups):
    if kind == "balanced":
        counts = [rows // groups] * groups
    elif kind == "skewed":
        counts = [rows * 3 // 4] + [rows // (4 * (groups - 1))] * (groups - 1)
    elif kind == "empty":
        counts = [0, rows // 2, 0, 0] + [rows // (2 * (groups - 4))] * (groups - 4)
    else:
        counts = [(rows - 200) // groups] * groups
        counts[0] += 37
    if kind != "tail":
        counts[-1] += rows - sum(counts)
    return counts


def _offs(kind, rows=R, groups=G):
    return torch.tensor(_counts(kind, rows, groups)).cumsum(0).to(torch.int32)


def _compile(fn, fullgraph=True):
    return torch.compile(fn, backend="neuron", fullgraph=fullgraph, dynamic=False)


def _graph_stats():
    return counters["stats"]["unique_graphs"], sum(counters["graph_break"].values())


# Rows past offs[-1] of a 2Dx3D output are not defined, in ATen and in the kernels.
OFFS_KINDS = ("balanced", "skewed", "empty", "tail")


_DEF = re.compile(r"^\s*(%[\w.#-]+)(?::\d+)?\s*=\s*(.*)$")


_TRANSPOSE = re.compile(r"stablehlo\.transpose\W+(%[\w.#-]+).*dims = \[0, 2, 1\]")


_CUSTOM_CALL = re.compile(r"stablehlo\.custom_call @AwsNeuronCustomNativeKernel\(([^)]*)\)")


def _scan(text):
    """Count NKI calls, and kernel operands that an odd number of transposes give."""
    calls = transposed = 0
    source = {}
    for line in text.splitlines():
        if "func.func" in line:
            source = {}
        m = _DEF.match(line)
        if not m:
            continue
        t = _TRANSPOSE.search(m.group(2))
        if t:
            source[m.group(1)] = t.group(1)
            continue
        c = _CUSTOM_CALL.search(m.group(2))
        if not c:
            continue
        calls += 1
        for operand in (o.strip() for o in c.group(1).split(",")):
            count = 0
            while operand in source:
                operand, count = source[operand], count + 1
            transposed += count % 2
    return calls, transposed


@pytest.fixture
def lowered(monkeypatch):
    """Record what the decomposition traced: the kernels, the weight load of each flat
    2Dx3D call, and for each lowered graph its NKI calls and transposed kernel operands."""
    from torch_neuronx.neuron_dynamo_backend import backend
    from torch_neuronx.python_ops import grouped_mm as gm
    from torch_neuronx.python_ops.nki_kernels import grouped_mm_flat as flat_ops
    from torch_neuronx.python_ops.nki_kernels import grouped_mm_ragged as ops

    rec = {"traced": 0, "graphs": [], "flat_2d3d": [], "kernels": []}
    inside = []
    traced = gm.grouped_mm_traced

    def spy_traced(*args):
        rec["traced"] += 1
        inside.append(True)
        try:
            return traced(*args)
        finally:
            inside.pop()

    def spy_kernel(name, fn):
        def run(*args):
            if inside:
                rec["kernels"].append(name)
                if name == "grouped_mm_flat_2d_3d_nki":
                    rec["flat_2d3d"].append((tuple(args[1].shape), args[8]))
            return fn(*args)

        return run

    lower = backend._compile_fx_to_stablehlo

    def spy_lower(gm_, *args, **kwargs):
        out = lower(gm_, *args, **kwargs)
        if rec["traced"]:
            rec["graphs"].append(_scan(str(out[0])))
        return out

    for name in (
        "grouped_mm_flat_2d_3d_nki",
        "grouped_mm_flat_2d_2d_nki",
        "grouped_mm_ragged_2d_3d_nki",
        "grouped_mm_ragged_2d_2d_nki",
    ):
        module = flat_ops if name.startswith("grouped_mm_flat_") else ops
        monkeypatch.setattr(module, name, spy_kernel(name, getattr(module, name)))
    monkeypatch.setattr(gm, "grouped_mm_traced", spy_traced)
    monkeypatch.setattr(backend, "_compile_fx_to_stablehlo", spy_lower)
    return rec


def _assert_close_to_cpu(result, expected):
    atol = expected.abs().max().item() * 2**-7
    torch.testing.assert_close(result.float(), expected, atol=atol, rtol=0)


def _run_2d3d(fn, x, w, offs, gy, train):
    """Run ``fn`` on Neuron; return the output and, for ``train``, the grads of x and w."""
    x = x.to("neuron").requires_grad_(train)
    w = w.to("neuron").requires_grad_(train)
    y = fn(x, w, offs.to("neuron"))
    if not train:
        return [y.detach().cpu()]
    y.backward(gy.to("neuron"))
    return [y.detach().cpu(), x.grad.cpu(), w.grad.cpu()]


def _assert_equal_defined(got, want, rows, kind=""):
    for c, e in zip(got, want, strict=True):
        if c.shape[0] == R:
            c, e = c[:rows], e[:rows]
        assert torch.equal(c, e), kind


class TestGraphBreakGate(_InGraphCase):
    """The Dynamo check breaks each call the graph cannot hold. Eager runs it."""

    @staticmethod
    def _supported(*args, **kwargs):
        from torch_neuronx.neuron_dynamo_backend.graph_break_ops import _grouped_mm_supported

        return _grouped_mm_supported(*args, **kwargs)

    @staticmethod
    def _meta(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    @pytest.mark.parametrize("groups", [1, 2])
    def test_group_count(self, groups, monkeypatch):
        """One group gives a zero-length copy of ``offs`` in the per-expert kernels."""
        from torch_neuronx.python_ops import grouped_mm as gm

        monkeypatch.setattr(gm, "_flat_variant", lambda *args: None)
        offs = torch.empty(groups, dtype=torch.int32, device="meta")
        assert self._supported(self._meta(R, 512), self._meta(groups, 512, 1024), offs) == (
            groups == 2
        )

    @pytest.mark.parametrize("rows", [127, 128])
    def test_row_count(self, rows):
        offs = torch.empty(G, dtype=torch.int32, device="meta")
        assert self._supported(self._meta(rows, 512), self._meta(G, 512, 1024), offs) == (
            rows == 128
        )

    def test_symbolic_shapes(self):
        """The NKI frontend needs static shapes."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        mode = FakeTensorMode(shape_env=ShapeEnv())

        def fake(shape, dtype, dynamic_dim0=False):
            dims = [
                DimDynamic.DYNAMIC if dynamic_dim0 and i == 0 else DimDynamic.STATIC
                for i in range(len(shape))
            ]
            context = StatelessSymbolicContext(dynamic_sizes=dims)
            return mode.from_tensor(torch.empty(shape, dtype=dtype), symbolic_context=context)

        w = fake((G, 512, 1024), torch.bfloat16)
        offs = fake((G,), torch.int32)
        x = fake((R, 512), torch.bfloat16, dynamic_dim0=True)
        assert isinstance(x.shape[0], torch.SymInt)
        assert all(isinstance(d, int) for d in (*w.shape, *offs.shape))
        assert not self._supported(x, w, offs)

    @pytest.mark.parametrize("layout", ["2d3d_transposed", "2d3d_stored", "2d2d_transposed"])
    def test_backward_calls_match_autograd(self, layout):
        """The check models the backward calls that the core autograd formula adds."""
        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_neuronx.python_ops.grouped_mm import _graph_calls

        r, k, n, g = 256, 128, 64, 4
        offs = torch.tensor([64, 128, 192, 256], dtype=torch.int32)
        if layout == "2d3d_transposed":
            a, b = torch.randn(r, k), torch.randn(g, n, k).mT
        elif layout == "2d3d_stored":
            a, b = torch.randn(r, k), torch.randn(g, k, n)
        else:
            a, b = torch.randn(r, k).mT, torch.randn(r, n)
        a.requires_grad_()
        b.requires_grad_()

        def fn(a, b, offs):
            y = torch._grouped_mm(a, b, offs=offs)
            return torch.autograd.grad(y, (a, b), torch.ones_like(y))

        def shape(node):
            return tuple(node.meta["val"].shape)

        graph = make_fx(fn)(a, b, offs).graph
        traced = sorted(
            (shape(node.args[0]), shape(node.args[1]))
            for node in graph.nodes
            if node.target is torch.ops.aten._grouped_mm.default
        )
        modeled = sorted((tuple(x.shape), tuple(y.shape)) for x, y, _ in _graph_calls(a, b, offs))
        assert traced == modeled

    def test_unchecked_backend_name_raises(self):
        """A backend with another name skips the graph-break check. The decomposition then
        raises a clear error for a call that it cannot lower."""
        x = (torch.randn(R, 512) / sqrt(512)).bfloat16().to("neuron")
        w = (torch.randn(G, 1024, 512) / sqrt(512)).bfloat16().to("neuron")
        offs = _offs("balanced").to("neuron")

        def other_name(gm, example_inputs):
            return torch._dynamo.lookup_backend("neuron")(gm, example_inputs)

        def fn(x, w, offs):
            return torch._grouped_mm(x, w.mT, offs=offs)

        compiled = torch.compile(fn, backend=other_name, dynamic=True)
        with pytest.raises(Exception, match="runs only for a backend named 'neuron'"):
            compiled(x, w, offs)

    def test_fp32_breaks(self, lowered):
        """The torch fake kernel takes 16-bit inputs only, so an fp32 call runs in eager."""
        torch.manual_seed(0)
        x = (torch.randn(R, 512) / sqrt(512)).to("neuron")
        w = (torch.randn(G, 512, 1024) / sqrt(512)).to("neuron")
        offs = _offs("balanced").to("neuron")

        def fn(x, w, offs):
            return torch._grouped_mm(x, w, offs=offs) * 2

        got = _compile(fn, fullgraph=False)(x, w, offs).cpu()
        assert _graph_stats()[1] == 1 and lowered["traced"] == 0
        assert torch.equal(got, fn(x, w, offs).cpu())

    def test_options(self, monkeypatch):
        x, w = self._meta(R, 512), self._meta(G, 1024, 512)
        offs = torch.empty(G, dtype=torch.int32, device="meta")
        assert self._supported(x, w.mT, offs=offs)
        assert self._supported(x, w.mT, offs, out_dtype=torch.bfloat16)
        assert not self._supported(x, w.mT, offs, out_dtype=torch.float32)
        assert not self._supported(x, w.mT, offs, self._meta(G, 1024))
        assert not self._supported(x, w.mT, None)
        assert not self._supported(x, w.mT, offs.float())
        fp32 = (
            self._meta(R, 512, dtype=torch.float32),
            self._meta(G, 512, 1024, dtype=torch.float32),
        )
        assert not self._supported(*fp32, offs)
        monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "0")
        assert not self._supported(x, w.mT, offs=offs)

    def test_dma_transpose_as_pe_transpose_breaks(self, monkeypatch):
        """With HostCC DMA transposes on PE, ``w.mT`` needs an in-graph transpose."""
        x, w = self._meta(R, 512), self._meta(G, 1024, 512)
        offs = torch.empty(G, dtype=torch.int32, device="meta")
        assert self._supported(x, w.mT, offs)
        monkeypatch.setenv("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "true")
        assert not self._supported(x, w.mT, offs)
        assert self._supported(x, w.mT.contiguous(), offs)

    def test_contiguous_2d2d_input_grad(self):
        """For a contiguous ``a`` the grad of ``a`` is a 3Dx2D call, which no kernel takes."""
        offs = torch.empty(G, dtype=torch.int32, device="meta")
        b = self._meta(R, 512)
        assert not self._supported(self._meta(256, R).requires_grad_(), b, offs)
        assert self._supported(self._meta(R, 256).mT.requires_grad_(), b, offs)
        assert self._supported(self._meta(256, R), b, offs)

    def test_one_group(self):
        """The flat kernels build their group starts on device, so they take one group."""
        offs = torch.empty(1, dtype=torch.int32, device="meta")
        assert self._supported(self._meta(R, 512), self._meta(1, 512, 1024), offs)


class TestCompiledGroupedMM(_InGraphCase):
    """One graph, no break, several ``offs`` on that graph; results against eager and CPU fp32."""

    @pytest.mark.parametrize("train", [False, True], ids=["fwd", "fwd_bwd"])
    @pytest.mark.parametrize("k, n", [(512, 1024), (1152, 512)], ids=["block", "tile"])
    def test_2d3d(self, k, n, train, lowered):
        """``x @ w.mT`` per group, as the MoE experts call it, in bf16."""
        torch.manual_seed(0)
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w = (torch.randn(G, n, k) / sqrt(k)).bfloat16()
        gy = torch.randn(R, n).bfloat16()

        def fn(x, w, offs):
            return torch._grouped_mm(x, w.mT, offs=offs)

        compiled = _compile(fn)
        for kind in OFFS_KINDS:
            offs = _offs(kind)
            rows = int(offs[-1])
            got = _run_2d3d(compiled, x, w, offs, gy, train)
            _assert_equal_defined(got, _run_2d3d(fn, x, w, offs, gy, train), rows, kind)
            xf, wf = x.float().requires_grad_(), w.float().requires_grad_()
            ref = fn(xf, wf, offs)
            _assert_close_to_cpu(got[0][:rows], ref[:rows])
            if train:
                ref.backward(gy.float())
                _assert_close_to_cpu(got[1][:rows], xf.grad[:rows])
                _assert_close_to_cpu(got[2], wf.grad)
        assert _graph_stats() == (1, 0)
        assert lowered["graphs"] and all(t == 0 for _, t in lowered["graphs"])
        assert lowered["kernels"].count("grouped_mm_flat_2d_3d_nki") == (2 if train else 1)
        assert lowered["kernels"].count("grouped_mm_flat_2d_2d_nki") == (1 if train else 0)

    @pytest.mark.parametrize(
        "a_transposed, train, kernel",
        [
            (True, False, "grouped_mm_flat_2d_2d_nki"),
            (True, True, "grouped_mm_flat_2d_2d_nki"),
            (False, False, "grouped_mm_flat_2d_2d_nki"),
        ],
        ids=["flat-fwd", "flat-fwd_bwd", "contiguous-fwd"],
    )
    def test_2d2d(self, a_transposed, train, kernel, lowered):
        """``a (d1, t) @ b (t, d2)`` per group, as the expert weight grads call it. The flat
        kernel runs for ``a`` given as a transposed view and for a contiguous ``a``."""
        torch.manual_seed(0)
        d1, d2, t = 256, 512, R
        tokens = (torch.randn(t, d1) / sqrt(t)).bfloat16()
        b = (torch.randn(t, d2) / sqrt(t)).bfloat16()
        gy = torch.randn(G, d1, d2).bfloat16()

        def make_a(tok):
            return tok.mT if a_transposed else tok.mT.contiguous()

        def run(fn, offs, dev="neuron"):
            tok = tokens.to(dev).requires_grad_(train)
            b_n = b.to(dev).requires_grad_(train)
            y = fn(make_a(tok), b_n, offs.to(dev))
            if not train:
                return [y.detach().cpu()]
            y.backward(gy.to(dev))
            return [y.detach().cpu(), b_n.grad.cpu(), tok.grad.cpu()]

        def fn(a, b, offs):
            return torch._grouped_mm(a, b, offs=offs)

        compiled = _compile(fn)
        for kind in OFFS_KINDS:
            offs = _offs(kind)
            rows = int(offs[-1])
            got = run(compiled, offs)
            _assert_equal_defined(got, run(fn, offs), rows, kind)
            tok_f = tokens.float().requires_grad_(train)
            b_f = b.float().requires_grad_(train)
            ref = fn(make_a(tok_f), b_f, offs)
            _assert_close_to_cpu(got[0], ref)
            if train:
                ref.backward(gy.float())
                _assert_close_to_cpu(got[1][:rows], b_f.grad[:rows])
                _assert_close_to_cpu(got[2][:rows], tok_f.grad[:rows])
        assert _graph_stats() == (1, 0)
        assert kernel in lowered["kernels"]
        if a_transposed:
            # A contiguous ``a`` reaches the kernels as a transposed activation.
            assert all(t == 0 for _, t in lowered["graphs"])

    def test_functional_form(self, lowered):
        """``F.grouped_mm`` stays in the graph too."""
        torch.manual_seed(0)
        x = (torch.randn(R, 512) / sqrt(512)).bfloat16().to("neuron")
        w = (torch.randn(G, 1024, 512) / sqrt(512)).bfloat16().to("neuron")
        offs = _offs("skewed").to("neuron")

        def fn(x, w, offs):
            return F.grouped_mm(x, w.mT, offs=offs)

        got = _compile(fn)(x, w, offs).cpu()
        assert _graph_stats() == (1, 0)
        assert lowered["traced"] == 1
        assert torch.equal(got, fn(x, w, offs).cpu())

    @pytest.mark.parametrize("grad_mode", ["no_grad", "inference_mode"])
    def test_experts_without_grad(self, grad_mode, lowered):
        """An MoE experts block compiled with ``fullgraph=True`` runs with grad mode off, as an
        evaluation step does, in one graph."""
        torch.manual_seed(0)
        k, n = 512, 1024
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w1 = (torch.randn(G, 2 * n, k) / sqrt(k)).bfloat16()
        w2 = (torch.randn(G, k, n) / sqrt(n)).bfloat16()

        def fn(x, w1, w2, offs):
            gate, up = torch._grouped_mm(x, w1.mT, offs=offs).chunk(2, dim=-1)
            return torch._grouped_mm(F.silu(gate) * up, w2.mT, offs=offs)

        compiled = _compile(fn)
        context = torch.no_grad if grad_mode == "no_grad" else torch.inference_mode
        for kind in OFFS_KINDS:
            offs = _offs(kind)
            rows = int(offs[-1])
            with context():
                got = compiled(x.to("neuron"), w1.to("neuron"), w2.to("neuron"), offs.to("neuron"))
            ref = fn(x.float(), w1.float(), w2.float(), offs)
            _assert_close_to_cpu(got.cpu()[:rows], ref[:rows])
        assert _graph_stats() == (1, 0)
        assert lowered["traced"] == 2


class TestStoredLayoutGate(_InGraphCase):
    """The flat 2Dx3D kernel reads a transposed weight in its stored layout by the
    transposing load, which needs ``D2`` in whole groups of 16 rows on each of 2 cores."""

    @pytest.mark.parametrize("n, in_graph", [(1008, False), (1024, True), (1056, True)])
    def test_forward_weight(self, n, in_graph, lowered):
        """``b = w.mT``: below the next multiple of 32 the forward would need an in-graph
        weight transpose, so the call breaks and runs in eager. At and past it the forward
        reads ``w`` by the transposing load, and the input grad reads ``w`` as stored."""
        torch.manual_seed(0)
        k = 1024
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w = (torch.randn(G, n, k) / sqrt(k)).bfloat16()
        gy = torch.randn(R, n).bfloat16()
        offs = _offs("skewed")

        def fn(x, w, offs):
            return torch._grouped_mm(x, w.mT, offs=offs)

        got = _run_2d3d(_compile(fn, fullgraph=False), x, w, offs, gy, True)
        _assert_equal_defined(got, _run_2d3d(fn, x, w, offs, gy, True), R)
        graphs, breaks = _graph_stats()
        if not in_graph:
            assert breaks == 1 and lowered["traced"] == 0
            return
        assert (graphs, breaks) == (1, 0)
        assert sorted(lowered["flat_2d3d"]) == [((G, n, k), False), ((G, n, k), True)]
        assert all(t == 0 for _, t in lowered["graphs"])

    @pytest.mark.parametrize("k, in_graph", [(1008, False), (1024, True), (1056, True)])
    def test_input_grad_of_a_stored_weight(self, k, in_graph, lowered):
        """``b = w`` stored ``(G, k, n)``: the input-grad call needs ``w.mT``, so it takes the
        transposing load with ``D2 = k``."""
        torch.manual_seed(0)
        n = 512
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w = (torch.randn(G, k, n) / sqrt(k)).bfloat16()
        gy = torch.randn(R, n).bfloat16()
        offs = _offs("balanced")

        def fn(x, w, offs):
            return torch._grouped_mm(x, w, offs=offs)

        got = _run_2d3d(_compile(fn, fullgraph=False), x, w, offs, gy, True)
        _assert_equal_defined(got, _run_2d3d(fn, x, w, offs, gy, True), R)
        graphs, breaks = _graph_stats()
        if not in_graph:
            assert breaks == 1 and lowered["traced"] == 0
            return
        assert (graphs, breaks) == (1, 0)
        assert sorted(lowered["flat_2d3d"]) == [((G, k, n), False), ((G, k, n), True)]
        assert all(t == 0 for _, t in lowered["graphs"])


class TestSavedWeight(_InGraphCase):
    """The backward reads the weight itself, for both AOT partitions."""

    @pytest.mark.parametrize("checkpoint", [False, True], ids=["saved", "recomputed"])
    @pytest.mark.parametrize("k, n", [(1024, 2048), (720, 2880)], ids=["k1024", "k720"])
    def test_two_calls(self, k, n, checkpoint, lowered):
        """Two calls that share ``x``. With no activation checkpoint the partitioner saves
        the weight for the backward, with one it recomputes it. At ``k = 720`` (the GPT-OSS
        mlp2 input grad) ``D2`` is past the transposing-load gate, and the input-grad call
        reads ``w`` as stored."""
        torch.manual_seed(0)
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        ws = [(torch.randn(G, n, k) / sqrt(k)).bfloat16() for _ in range(2)]
        gy = torch.randn(R, n).bfloat16()
        offs = _offs("skewed")

        def block(x, offs, w1, w2):
            return torch._grouped_mm(x, w1.mT, offs=offs) + torch._grouped_mm(x, w2.mT, offs=offs)

        def fn(x, offs, w1, w2):
            if checkpoint:
                return torch.utils.checkpoint.checkpoint(
                    block, x, offs, w1, w2, use_reentrant=False
                )
            return block(x, offs, w1, w2)

        def run(f):
            x_n = x.to("neuron").requires_grad_(True)
            w_n = [w.to("neuron").requires_grad_(True) for w in ws]
            y = f(x_n, offs.to("neuron"), *w_n)
            y.backward(gy.to("neuron"))
            return [y.detach().cpu(), x_n.grad.cpu(), *[w.grad.cpu() for w in w_n]]

        got = run(_compile(fn))
        for c, e in zip(got, run(fn), strict=True):
            assert torch.equal(c, e)
        assert _graph_stats() == (1, 0)
        assert lowered["graphs"] and all(t == 0 for _, t in lowered["graphs"])
        assert all(shape == (G, n, k) for shape, _ in lowered["flat_2d3d"])


class TestTransposedWeightInput(_InGraphCase):
    """A transposed weight ``w.mT`` that comes into the graph as an input goes to the NEFF as
    ``w``, with no copy, when the flat kernel reads it by the transposing load."""

    @pytest.fixture
    def neff_inputs(self, monkeypatch):
        from torch_neuronx.neuron_dynamo_backend.executor import Executor

        seen = []
        prepare = Executor._prepare_inputs

        def spy(self, inputs, device_id):
            seen.extend(
                (tuple(t.shape), t.is_contiguous()) for t in inputs if isinstance(t, torch.Tensor)
            )
            return prepare(self, inputs, device_id)

        monkeypatch.setattr(Executor, "_prepare_inputs", spy)
        return seen

    @pytest.mark.parametrize("train", [False, True], ids=["fwd", "fwd_bwd"])
    @pytest.mark.parametrize("n, stored", [(1024, True), (1008, False)])
    def test_weight_input(self, n, stored, train, lowered, neff_inputs):
        """At ``n = 1008`` the transposing load does not apply, and the call breaks."""
        torch.manual_seed(0)
        k = 512
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w = (torch.randn(G, n, k) / sqrt(k)).bfloat16()
        gy = torch.randn(R, n).bfloat16()
        offs = _offs("tail")
        rows = int(offs[-1])

        def fn(x, b, offs):
            return torch._grouped_mm(x, b, offs=offs)

        def run(f):
            x_n = x.to("neuron").requires_grad_(train)
            w_n = w.to("neuron").requires_grad_(train)
            y = f(x_n, w_n.mT, offs.to("neuron"))
            if not train:
                return [y.detach().cpu()]
            y.backward(gy.to("neuron"))
            return [y.detach().cpu(), x_n.grad.cpu(), w_n.grad.cpu()]

        got = run(_compile(fn, fullgraph=False))
        _assert_equal_defined(got, run(fn), rows)
        if not stored:
            assert _graph_stats()[1] == 1 and lowered["traced"] == 0
            return
        assert _graph_stats() == (1, 0)
        assert neff_inputs and all(contiguous for _, contiguous in neff_inputs)
        assert ((G, n, k), True) in neff_inputs
        assert ((G, n, k), True) in lowered["flat_2d3d"]
        assert all(t == 0 for _, t in lowered["graphs"])

    def test_weight_layout_change(self):
        """A second call with another weight layout recompiles with symbolic strides. That
        call breaks, and eager runs it."""
        torch.manual_seed(0)
        k, n = 512, 1024
        x = (torch.randn(R, k) / sqrt(k)).bfloat16()
        w = (torch.randn(G, n, k) / sqrt(k)).bfloat16()
        gy = torch.randn(R, n).bfloat16()
        offs = _offs("skewed")

        def fn(x, b, offs):
            return torch._grouped_mm(x, b, offs=offs)

        compiled = torch.compile(fn, backend="neuron")
        for layout in (lambda t: t.mT, lambda t: t.mT.contiguous()):
            got, want = [], []
            for f, out in ((compiled, got), (fn, want)):
                x_n = x.to("neuron").requires_grad_()
                w_n = w.to("neuron").requires_grad_()
                y = f(x_n, layout(w_n), offs.to("neuron"))
                y.backward(gy.to("neuron"))
                out += [y.detach().cpu(), x_n.grad.cpu(), w_n.grad.cpu()]
            _assert_equal_defined(got, want, R)

    def test_second_shape_recompiles_dynamic(self):
        """One compiled function at a second shape recompiles with symbolic sizes under the
        default ``dynamic=None``. That call breaks, and eager runs it."""
        torch.manual_seed(0)
        offs = _offs("skewed")

        def fn(x, b, offs):
            return torch._grouped_mm(x, b, offs=offs)

        compiled = torch.compile(fn, backend="neuron")
        for k, n in ((512, 1024), (1024, 512)):
            x = (torch.randn(R, k) / sqrt(k)).bfloat16()
            w = (torch.randn(G, n, k) / sqrt(k)).bfloat16()
            gy = torch.randn(R, n).bfloat16()
            got, want = [], []
            for f, out in ((compiled, got), (fn, want)):
                x_n = x.to("neuron").requires_grad_()
                w_n = w.to("neuron").requires_grad_()
                y = f(x_n, w_n.mT, offs.to("neuron"))
                y.backward(gy.to("neuron"))
                out += [y.detach().cpu(), x_n.grad.cpu(), w_n.grad.cpu()]
            _assert_equal_defined(got, want, R)

    @pytest.mark.parametrize(
        "d1, d2", [(256, 512), (512, 256), (2880, 720)], ids=["narrow_a", "wide_a", "swap"]
    )
    def test_token_rows_input(self, d1, d2, lowered, neff_inputs):
        """``a = tokens.mT`` of a 2Dx2D weight-gradient call goes to the NEFF as ``tokens``."""
        torch.manual_seed(0)
        tokens = (torch.randn(R, d1) / sqrt(R)).bfloat16().to("neuron")
        b = (torch.randn(R, d2) / sqrt(R)).bfloat16().to("neuron")
        offs = _offs("tail").to("neuron")

        def fn(a, b, offs):
            return torch._grouped_mm(a, b, offs=offs)

        got = _compile(fn)(tokens.mT, b, offs).cpu()
        assert torch.equal(got, fn(tokens.mT, b, offs).cpu())
        assert _graph_stats() == (1, 0)
        assert "grouped_mm_flat_2d_2d_nki" in lowered["kernels"]
        assert ((R, d1), True) in neff_inputs
        assert all(contiguous for _, contiguous in neff_inputs)

    def test_weight_input_with_other_use(self, lowered):
        """A weight input that another op also reads keeps its layout."""
        torch.manual_seed(0)
        k, n = 512, 1024
        x = (torch.randn(R, k) / sqrt(k)).bfloat16().to("neuron")
        w = (torch.randn(G, n, k) / sqrt(k)).bfloat16().to("neuron")
        offs = _offs("skewed").to("neuron")

        def fn(x, b, offs):
            return torch._grouped_mm(x, b, offs=offs), b * 2

        got = _compile(fn)(x, w.mT, offs)
        want = fn(x, w.mT, offs)
        assert _graph_stats() == (1, 0)
        assert all(torch.equal(c.cpu(), e.cpu()) for c, e in zip(got, want, strict=True))

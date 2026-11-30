"""Unit tests for the grid_sampler_2d decomposition.

The single gather is checked against ATen in float64 on CPU, in every layout it picks; the
gate of nkilib's grid_sample kernel is checked on meta tensors with the platform patched.
"""

import pytest
import torch

import torch_neuronx.utils
from torch_neuronx.neuron_dynamo_backend import decompositions
from torch_neuronx.python_ops.nki_kernels import grid_sample as nki_grid_sample
from torch_neuronx.python_ops.nki_kernels.grid_sample import grid_sample_nki_eligible

MODES = {0: "bilinear", 1: "nearest", 2: "bicubic"}
PADDING = {0: "zeros", 1: "border", 2: "reflection"}
# (N, C, H, W, oH, oW): odd and even widths, one-pixel and one-row inputs, more batches
SHAPES = [
    (2, 3, 7, 9, 5, 6),
    (1, 1, 1, 1, 3, 3),
    (1, 2, 1, 5, 4, 4),
    (3, 4, 6, 1, 2, 8),
    (2, 16, 20, 30, 10, 15),
]
_EPS = {torch.float32: 2e-6, torch.float64: 1e-12, torch.bfloat16: 2**-7, torch.float16: 2**-10}


def _grids(n, h, w, oh, ow, align):
    """Grids in range, far outside, at -1 and 1, and at whole and half source pixels."""
    grids = {
        "uniform": torch.rand(n, oh, ow, 2, dtype=torch.float64) * 2.2 - 1.1,
        "far": torch.rand(n, oh, ow, 2, dtype=torch.float64) * 100 - 50,
        "corners": torch.randint(0, 2, (n, oh, ow, 2)).double() * 2 - 1,
    }
    for name, frac in (("whole", 0.0), ("half", 0.5)):
        px = torch.randint(-2, w + 2, (n, oh, ow)).double() + frac
        py = torch.randint(-2, h + 2, (n, oh, ow)).double() + frac
        if align:
            gx, gy = px * 2 / max(w - 1, 1) - 1, py * 2 / max(h - 1, 1) - 1
        else:
            gx, gy = (px * 2 + 1) / w - 1, (py * 2 + 1) / h - 1
        grids[name] = torch.stack([gx, gy], -1)
    return grids


def _check(got, x, g, mode, padding, align):
    """``got`` is within twice the error of PyTorch's built-in decomposition against ATen in
    float64 on the same values, or within the dtype's rounding of the output."""
    ref = torch.grid_sampler_2d(x.double(), g.double(), mode, padding, align)
    builtin = decompositions._BUILTIN_GRID_SAMPLER_2D(x, g, mode, padding, align)
    builtin_err = (builtin.double() - ref).abs().max().item()
    limit = max(2 * builtin_err, _EPS[x.dtype] * max(1.0, ref.abs().max().item()))
    assert got.dtype == x.dtype and got.shape == ref.shape
    err = (got.double() - ref).abs().max().item()
    assert err <= limit, f"error {err:.3g} past {limit:.3g} (built-in: {builtin_err:.3g})"


def _sweep(dtypes, modes, padding, align):
    """Check the decomposition over SHAPES, every grid kind, ``dtypes`` and ``modes``."""
    torch.manual_seed(0)
    for n, c, h, w, oh, ow in SHAPES:
        x64 = torch.randn(n, c, h, w, dtype=torch.float64)
        for g in _grids(n, h, w, oh, ow, align).values():
            for dtype in dtypes:
                x, gd = x64.to(dtype), g.to(dtype)
                for mode in modes:
                    got = decompositions.grid_sampler_2d_decomp(x, gd, mode, padding, align)
                    _check(got, x, gd, mode, padding, align)


@pytest.mark.parametrize("mode", [0, 1, 2], ids=MODES.get)
@pytest.mark.parametrize("padding", [0, 1, 2], ids=PADDING.get)
@pytest.mark.parametrize("align", [False, True])
def test_single_gather_matches_aten(mode, padding, align):
    _sweep((torch.float32, torch.float64), (mode,), padding, align)


@pytest.mark.parametrize("layout", ["quad", "plain"])
@pytest.mark.parametrize("padding", [0, 1, 2], ids=PADDING.get)
@pytest.mark.parametrize("align", [False, True])
def test_bilinear_layouts(monkeypatch, layout, padding, align):
    """Both bilinear layouts, forced through the quad thresholds, in every dtype."""
    limit = float("inf") if layout == "quad" else -1
    monkeypatch.setattr(decompositions, "_GRID_QUAD_ENTRIES_PER_SAMPLE", limit)
    monkeypatch.setattr(decompositions, "_GRID_QUAD_MAX_ROW_BYTES", limit)
    _sweep((torch.float32, torch.float64, torch.bfloat16, torch.float16), (0,), padding, align)


@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("padding", [0, 1, 2], ids=PADDING.get)
@pytest.mark.parametrize("align", [False, True])
def test_nearest_tables(monkeypatch, quad, padding, align):
    """Nearest from rows of C, and from the quad's first C (odd widths past the row cap)."""
    if quad:
        monkeypatch.setattr(decompositions, "_GRID_QUAD_MAX_ROW_BYTES", -1)
    _sweep((torch.float32, torch.float64, torch.bfloat16, torch.float16), (1,), padding, align)


def test_out_variant():
    x = torch.randn(2, 3, 5, 6)
    g = torch.rand(2, 7, 8, 2) * 4 - 2
    out = torch.empty(2, 3, 7, 8)
    assert decompositions.grid_sampler_2d_out_decomp(x, g, 0, 1, False, out=out) is out
    torch.testing.assert_close(out, torch.grid_sampler_2d(x, g, 0, 1, False))


@pytest.mark.parametrize(
    "shape,builtin",
    [
        ((1, 3, 2048, 2048), False),
        ((1, 3, 2048, 2049), True),
        ((4, 3, 1024, 1024), False),
        ((2, 3, 1024, 2049), True),
    ],
)
def test_large_inputs_take_the_built_in_decomposition(monkeypatch, shape, builtin):
    """Inputs past 2^22 pixels per call keep PyTorch's decomposition (it compiles faster)."""
    taken = []
    monkeypatch.setattr(decompositions, "grid_sample_nki_eligible", lambda *args: False)
    monkeypatch.setattr(
        decompositions, "_BUILTIN_GRID_SAMPLER_2D", lambda *args: taken.append("built-in")
    )
    monkeypatch.setattr(
        decompositions, "_grid_sampler_2d_single_gather", lambda *args: taken.append("single")
    )
    x, g = _meta(*shape, 4, 4)
    decompositions.grid_sampler_2d_decomp(x, g, 0, 0, False)
    assert taken == ["built-in" if builtin else "single"]


# --- the gate of nkilib's grid_sample kernel ---
@pytest.fixture
def nki_gate(monkeypatch):
    """trn2 at one logical core, with a recording stand-in for nkilib's grid_sample_supported."""
    calls = []

    def grid_sample_supported(*args):
        calls.append(args)
        return True

    monkeypatch.setattr(nki_grid_sample, "_has_nki_grid_sample", True)
    monkeypatch.setattr(
        nki_grid_sample, "grid_sample_supported", grid_sample_supported, raising=False
    )
    monkeypatch.setattr(nki_grid_sample, "get_logical_neuron_cores", lambda: 1)
    monkeypatch.setattr(torch_neuronx.utils, "get_platform_target", lambda: "trn2")
    return calls


def _meta(n, c, h, w, oh, ow, dtype=torch.float32, grid_dtype=None):
    """Meta input and grid of the given sizes."""
    x = torch.empty(n, c, h, w, dtype=dtype, device="meta")
    return x, torch.empty(n, oh, ow, 2, dtype=grid_dtype or dtype, device="meta")


def test_nki_gate_asks_nkilib(nki_gate):
    x, g = _meta(2, 3, 16, 20, 8, 9, torch.bfloat16)
    assert grid_sample_nki_eligible(x, g, 1, 2)
    args = ((2, 3, 16, 20), (2, 8, 9, 2), "bfloat16", "nearest", "reflection", "trn2", "bfloat16")
    assert nki_gate == [args]
    x, g = _meta(1, 3, 4, 4, 2, 2, torch.float16, torch.float32)
    assert grid_sample_nki_eligible(x, g, 0, 0)
    args = ((1, 3, 4, 4), (1, 2, 2, 2), "float16", "bilinear", "zeros", "trn2", "float32")
    assert nki_gate[-1] == args


@pytest.mark.parametrize(
    "channels,dtype,taken",
    [
        (1, torch.float32, True),
        (511, torch.float32, True),
        (512, torch.float32, False),
        (1023, torch.bfloat16, True),
        (1024, torch.bfloat16, False),
    ],
)
def test_nki_gate_keeps_wide_rows_on_the_single_gather(nki_gate, channels, dtype, taken):
    assert grid_sample_nki_eligible(*_meta(1, channels, 8, 8, 8, 8, dtype), 0, 0) is taken


def test_nki_gate_rejects_without_asking_nkilib(nki_gate, monkeypatch):
    x, g = _meta(1, 3, 8, 8, 8, 8)
    assert not grid_sample_nki_eligible(x, g, 2, 0)  # bicubic
    assert not grid_sample_nki_eligible(torch.empty(1, 3, 8, 8), torch.empty(1, 8, 8, 2), 0, 0)
    assert not grid_sample_nki_eligible(torch.empty(1, 3, 2, 8, 8, device="meta"), g, 0, 0)
    monkeypatch.setattr(nki_grid_sample, "get_logical_neuron_cores", lambda: 4)
    assert not grid_sample_nki_eligible(x, g, 0, 0)
    monkeypatch.setattr(nki_grid_sample, "get_logical_neuron_cores", lambda: 1)

    def no_runtime():
        raise RuntimeError("no instance information")

    monkeypatch.setattr(torch_neuronx.utils, "get_platform_target", no_runtime)
    assert not grid_sample_nki_eligible(x, g, 0, 0)
    monkeypatch.setattr(nki_grid_sample, "_has_nki_grid_sample", False)
    assert not grid_sample_nki_eligible(x, g, 0, 0)
    assert nki_gate == []


def test_nki_gate_follows_nkilib(nki_gate, monkeypatch):
    monkeypatch.setattr(nki_grid_sample, "grid_sample_supported", lambda *args: False)
    assert not grid_sample_nki_eligible(*_meta(1, 3, 8, 8, 8, 8), 0, 0)


def test_cpu_inputs_take_the_single_gather(nki_gate):
    x = torch.randn(1, 3, 8, 8)
    g = torch.rand(1, 5, 5, 2) * 2 - 1
    got = decompositions.grid_sampler_2d_decomp(x, g, 0, 0, False)
    torch.testing.assert_close(got, torch.grid_sampler_2d(x, g, 0, 0, False))
    assert nki_gate == []


@pytest.mark.skipif(
    not nki_grid_sample._has_nki_grid_sample, reason="nkilib without grid_sample_supported"
)
def test_nki_gate_with_nkilib(monkeypatch):
    """The installed nkilib's own limits: trn2 only, fewer than 2^31 output pixels per batch."""
    monkeypatch.setattr(nki_grid_sample, "get_logical_neuron_cores", lambda: 1)
    monkeypatch.setattr(torch_neuronx.utils, "get_platform_target", lambda: "trn2")
    assert grid_sample_nki_eligible(*_meta(1, 3, 720, 1280, 720, 1280), 0, 0)
    assert not grid_sample_nki_eligible(*_meta(1, 1, 4, 4, 1 << 16, 1 << 15), 0, 0)
    monkeypatch.setattr(torch_neuronx.utils, "get_platform_target", lambda: "trn3")
    assert not grid_sample_nki_eligible(*_meta(1, 3, 720, 1280, 720, 1280), 0, 0)

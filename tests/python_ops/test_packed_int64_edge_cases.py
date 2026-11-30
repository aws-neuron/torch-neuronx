"""Regression tests for packed-int64 edge cases fixed in the fuse_packed_int64 work.

Each test compares a Neuron result against CPU (shape, dtype, values). They guard:

  * 0-dim scalar int64 CPU->Neuron upload (cast_policy.copy_cpu_to_neuron used
    tmp.view(torch.int32), which raises on a 0-dim tensor) and the scalar packed
    physical layout (() -> (2,), not (1,2)).
  * Empty (size-0) int64 gather (packed_gather_nki invoked the NKI kernel with a
    0-sized shape -> "shape must be a tuple of positive integers").
  * Non-contiguous int64 on the Python-op path (convert_for_neuron / masked_fill
    bound only the low-word view -> NRT "input tensor too small").
  * Broadcast int64 operands (a dim of size > 1 with stride 0). For an op that uses the
    packed int64 view, the dispatcher binds the base of that input to the NEFF, and the
    traced graph broadcasts the low words of the base. These tests check the values and
    the path that the lowering took.
"""

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import force_cold_hlo_cache
from torch_neuronx.int64_policy import use_packed_int64_view_for_op
from torch_neuronx.python_ops.torch_mlir import kernel

DEV = "neuron"

pytestmark = pytest.mark.skipif(
    torch_neuronx.device_count() == 0, reason="No Neuron devices available"
)


class TestPackedInt64EdgeCases:
    @pytest.fixture
    def device(self):
        return torch.device("neuron")

    @pytest.mark.parametrize("value", [7, -5, 0, 123456])
    def test_scalar_int64_roundtrip(self, device, value):
        """0-dim int64 CPU->Neuron->CPU round-trip (scalar upload + layout)."""
        n = torch.tensor(value, dtype=torch.int64, device=device)
        assert n.device.type == "neuron"
        assert tuple(n.shape) == ()
        assert n.dtype == torch.int64
        assert n.cpu().item() == value

    def test_scalar_int64_arithmetic(self, device):
        """0-dim int64 arithmetic keeps scalar shape () and int64 dtype."""
        a = torch.tensor(7, dtype=torch.int64, device=device)
        b = torch.tensor(3, dtype=torch.int64, device=device)
        for name, neu, cpu in [
            ("add", a + 1, a.cpu() + 1),
            ("mod", a % 3, a.cpu() % 3),
            ("floordiv", a // 3, a.cpu() // 3),
            ("sub", a - b, a.cpu() - b.cpu()),
        ]:
            assert tuple(neu.shape) == tuple(cpu.shape) == (), name
            assert neu.dtype == cpu.dtype == torch.int64, name
            torch.testing.assert_close(neu.cpu(), cpu)

    def test_empty_int64_cat(self, device):
        """cat with a size-0 int64 operand (empty packed gather guard)."""
        empty = torch.empty(0, dtype=torch.int64, device=device)
        rest = torch.arange(3, dtype=torch.int64, device=device)
        neu = torch.cat([empty, rest])
        cpu = torch.cat([empty.cpu(), rest.cpu()])
        assert neu.dtype == cpu.dtype == torch.int64
        torch.testing.assert_close(neu.cpu(), cpu)

    def test_empty_int64_unary(self, device):
        """Op on a size-0 int64 slice must not crash the NKI gather."""
        x = torch.arange(6, dtype=torch.int64, device=device)[:0]  # size-0
        neu = x + 1
        cpu = x.cpu() + 1
        assert tuple(neu.shape) == tuple(cpu.shape) == (0,)
        assert neu.dtype == cpu.dtype == torch.int64
        torch.testing.assert_close(neu.cpu(), cpu)

    def test_noncontiguous_int64_masked_fill(self, device):
        """masked_fill_ on a non-contiguous int64 (the argwhere/log repro)."""
        big = torch.arange(2 * 64, dtype=torch.int64, device=device)
        nc = big[::2]  # non-contiguous, stride 2, shape (64,)
        big_cpu = torch.arange(2 * 64, dtype=torch.int64)
        nc_cpu = big_cpu[::2]

        nc.masked_fill_(nc > 20, 1)
        nc_cpu.masked_fill_(nc_cpu > 20, 1)

        assert nc.dtype == torch.int64
        torch.testing.assert_close(nc.cpu(), nc_cpu)

    def test_noncontiguous_int64_binary(self, device):
        """Binary op on a non-contiguous int64 operand."""
        big = torch.arange(2 * 32, dtype=torch.int64, device=device)
        nc = big[::2]
        big_cpu = torch.arange(2 * 32, dtype=torch.int64)
        nc_cpu = big_cpu[::2]

        neu = nc + 5
        cpu = nc_cpu + 5
        assert tuple(neu.shape) == tuple(cpu.shape) == (32,)
        assert neu.dtype == cpu.dtype == torch.int64
        torch.testing.assert_close(neu.cpu(), cpu)


class TestPackedInt64OutContract:
    """out= contracts for packed int64 outputs.

    Regression for the AllocateExecutionOutputs Step 2a bug: the user's out=
    was resized to the *physical* packed spec shape (scalar [] -> [2], tensor
    [N] -> [N, 2]) even when it was not used as the exec buffer, reallocating
    its storage and emitting a spurious resize warning that is undone by the
    copy-back. The fix binds the out='s zero-copy packed physical_view as the
    exec buffer instead, so:
      * no resize warning is emitted (empty-out= contract), and
      * the out='s storage is reused (data_ptr preserved).
    """

    @pytest.fixture
    def device(self):
        return torch.device("neuron")

    def _resize_warnings(self, rec):
        return [str(w.message) for w in rec if "was resized" in str(w.message)]

    @pytest.mark.parametrize(
        "shape",
        [(), (0,), (4,), (2, 3)],
    )
    def test_bitwise_or_int64_out_no_resize_warning(self, device, shape):
        """Packed-int64 out= must not raise a resize warning and must be correct."""
        import warnings

        a = torch.randint(0, 100, shape, dtype=torch.int64, device=device)
        b = torch.randint(0, 100, shape, dtype=torch.int64, device=device)
        out = torch.empty(shape, dtype=torch.int64, device=device)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = torch.bitwise_or(a, b, out=out)
        rw = self._resize_warnings(rec)
        assert rw == [], f"unexpected resize warning(s): {rw}"
        assert res.dtype == torch.int64
        assert tuple(res.shape) == tuple(shape)
        torch.testing.assert_close(res.cpu(), torch.bitwise_or(a.cpu(), b.cpu()))

    def test_bitwise_or_int64_out_storage_reused(self, device):
        """Correctly-shaped packed-int64 out= reuses its storage (data_ptr stable)."""
        a = torch.arange(1, 9, dtype=torch.int64, device=device)
        b = torch.arange(8, 16, dtype=torch.int64, device=device)
        out = torch.empty(8, dtype=torch.int64, device=device)
        ptr = out.data_ptr()
        torch.bitwise_or(a, b, out=out)
        assert out.data_ptr() == ptr, "packed-int64 out= storage was not reused"
        torch.testing.assert_close(out.cpu(), torch.bitwise_or(a.cpu(), b.cpu()))

    def test_nonzero_out_storage_reused(self, device):
        """nonzero(out=) with a correctly-shaped out= reuses storage (no realloc)."""
        import warnings

        torch.manual_seed(0)
        tensor = torch.randint(2, (4, 4), device=device)
        dst1 = tensor.nonzero(as_tuple=False)
        dst = torch.empty_like(dst1)
        ptr = dst.data_ptr()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.nonzero(tensor, out=dst)
        rw = self._resize_warnings(rec)
        assert dst.data_ptr() == ptr, "nonzero out= storage was not reused"
        assert rw == [], f"unexpected resize warning(s): {rw}"
        torch.testing.assert_close(dst.cpu(), dst1.cpu())


# The C++ dispatch cache is shared across int64 modes, so each mode uses its own shapes.
MODES = [
    pytest.param("native", 0, marks=pytest.mark.int64_mode("native"), id="native"),
    pytest.param("packed", 1, marks=pytest.mark.int64_mode("packed"), id="packed"),
]


@pytest.fixture
def base_hits(monkeypatch):
    """Record the base shapes that the lowering traces, and force a cold HLO capture."""
    force_cold_hlo_cache(monkeypatch)
    hits = []
    original = kernel._broadcast_int64_base_shape

    def spy(t):
        shape = original(t)
        if shape is not None:
            hits.append(shape)
        return shape

    monkeypatch.setattr(kernel, "_broadcast_int64_base_shape", spy)
    return hits


def _run(fn):
    torch_neuronx.clear_op_tracking()
    out = fn()
    torch_neuronx.synchronize()
    return out, set(torch_neuronx.get_executed_ops()), set(torch_neuronx.get_fallback_ops())


@pytest.mark.parametrize("w", [1, 64, 512, 4096])
@pytest.mark.parametrize("mode,off", MODES)
def test_gather_backward_broadcast_index(base_hits, mode, off, w):
    """The gather backward is scatter_add with the same broadcast index."""
    b, s = 4, 4096 + 2 * w % 7 + off
    g = torch.Generator().manual_seed(w)
    cache_c = torch.randn(s, w, generator=g)
    pos_c = torch.randint(0, s, (b, s), generator=g, dtype=torch.int64)
    gout_c = torch.randint(-3, 4, (b, s, 1, w), generator=g).float()
    ref = cache_c.clone().requires_grad_(True)
    torch.gather(
        ref[None, :, None, :].expand(b, s, 1, w), 1, pos_c[:, :, None, None].expand(b, s, 1, w)
    ).backward(gout_c)

    cache = cache_c.to(DEV).requires_grad_(True)
    idx = pos_c.to(DEV)[:, :, None, None].expand(b, s, 1, w)
    y = torch.gather(cache[None, :, None, :].expand(b, s, 1, w), 1, idx)
    _, executed, fallback = _run(lambda: y.backward(gout_c.to(DEV)))
    assert torch.equal(cache.grad.cpu(), ref.grad)
    assert not fallback
    if w == 1:
        assert idx.is_contiguous() and base_hits == []
    else:
        assert (b, s, 1, 1) in base_hits
        assert "aten::contiguous" not in executed


@pytest.mark.parametrize("mode,off", MODES)
def test_gather_index_broadcast_over_batch(base_hits, mode, off):
    """A top-k style gather on the last dim, with the index broadcast over the batch."""
    b, s, v, k = 3, 517 + off, 64, 6
    x_c = torch.randn(b, s, v)
    idx0 = torch.randint(0, v, (1, s, k), dtype=torch.int64)
    out, executed, _ = _run(lambda: torch.gather(x_c.to(DEV), 2, idx0.to(DEV).expand(b, s, k)))
    assert torch.equal(out.cpu(), torch.gather(x_c, 2, idx0.expand(b, s, k)))
    assert (1, s, k) in base_hits
    assert "aten::contiguous" not in executed


@pytest.mark.parametrize("mode,off", MODES)
def test_gather_strided_base(base_hits, mode, off):
    """A transposed base is made contiguous at the base shape, then broadcast in the graph."""
    b, s, w = 4, 1031 + off, 96
    x_c = torch.randn(b, s, w)
    pos_t = torch.randint(0, s, (s, b), dtype=torch.int64)
    idx = pos_t.to(DEV).t()[:, :, None].expand(b, s, w)
    assert idx.stride() == (1, b, 0)
    out, _, fallback = _run(lambda: torch.gather(x_c.to(DEV), 1, idx))
    assert torch.equal(out.cpu(), torch.gather(x_c, 1, pos_t.t()[:, :, None].expand(b, s, w)))
    assert (b, s, 1) in base_hits and not fallback


def test_gather_out_broadcast_index(base_hits):
    b, s, v, k = 2, 1039, 40, 5
    x_c = torch.randn(b, s, v)
    idx0 = torch.randint(0, v, (1, s, k), dtype=torch.int64)
    out = torch.empty(b, s, k, device=DEV)
    _run(lambda: torch.gather(x_c.to(DEV), 2, idx0.to(DEV).expand(b, s, k), out=out))
    assert torch.equal(out.cpu(), torch.gather(x_c, 2, idx0.expand(b, s, k)))
    assert (1, s, k) in base_hits


def test_dense_index_control(base_hits):
    b, s, v, k = 3, 523, 64, 6
    x_c = torch.randn(b, s, v)
    idx_c = torch.randint(0, v, (1, s, k), dtype=torch.int64).expand(b, s, k).contiguous()
    out, _, _ = _run(lambda: torch.gather(x_c.to(DEV), 2, idx_c.to(DEV)))
    assert torch.equal(out.cpu(), torch.gather(x_c, 2, idx_c))
    assert base_hits == []


def test_stride_zero_on_size_one_dim(base_hits):
    """A stride-0 dim of size 1 is not a broadcast."""
    pos = torch.randint(0, 50, (8, 9), dtype=torch.int64)
    idx = pos.to(DEV).as_strided((8, 1, 9), (9, 0, 1))
    assert idx.is_contiguous()
    x_c = torch.randn(8, 1, 50)
    out, _, _ = _run(lambda: torch.gather(x_c.to(DEV), 2, idx))
    assert torch.equal(out.cpu(), torch.gather(x_c, 2, pos[:, None, :]))
    assert base_hits == []


@pytest.mark.parametrize("kind", ["in_range", "wrap"])
@pytest.mark.parametrize("mode,off", MODES)
def test_flip_values_match_dense_path(base_hits, mode, off, kind):
    """Negative and out-of-int32-range values match the dense path: the sign-extended low word."""
    rows = (37 if kind == "in_range" else 41) + 2 * off
    g = torch.Generator().manual_seed(7)
    hi = 2**31 if kind == "in_range" else 2**62
    base_c = torch.randint(-hi, hi, (rows, 1), generator=g, dtype=torch.int64)
    if kind == "wrap":
        base_c[0, 0], base_c[1, 0] = -(2**63), 2**31
    b = base_c.to(DEV).expand(rows, 11)
    out, _, _ = _run(lambda: torch.flip(b, (0,)))
    assert (rows, 1) in base_hits
    assert torch.equal(out.cpu(), torch.flip(b.contiguous(), (0,)).cpu())
    low = base_c.to(torch.int32).to(torch.int64).expand(rows, 11)
    assert torch.equal(out.cpu(), torch.flip(low, (0,)))


@pytest.mark.parametrize("mode,off", MODES)
def test_native_op_gate(base_hits, mode, off):
    """An op that keeps S64 (a native op in native mode) keeps the full input."""
    n = 29 + off
    base_c = torch.randint(-1000, 1000, (n, 1), dtype=torch.int64)
    other_c = torch.randint(-1000, 1000, (n, 13), dtype=torch.int64)
    out, _, _ = _run(lambda: torch.add(base_c.to(DEV).expand(n, 13), other_c.to(DEV)))
    assert torch.equal(out.cpu(), base_c.expand(n, 13) + other_c)
    assert ((n, 1) in base_hits) == use_packed_int64_view_for_op("aten::add")


@pytest.mark.parametrize("mode,off", MODES)
def test_index_select_broadcast_index(base_hits, mode, off):
    """A preprocessing op lowers with the full index."""
    n = 57 + off
    x_c = torch.randn(40, 24)
    idx_c = torch.tensor([3], dtype=torch.int64).expand(n)
    out, _, _ = _run(lambda: torch.index_select(x_c.to(DEV), 0, idx_c.to(DEV).expand(n)))
    assert torch.equal(out.cpu(), torch.index_select(x_c, 0, idx_c))
    assert base_hits == []


@pytest.mark.parametrize("mode,off", MODES)
def test_index_put_accumulate_broadcast_index(base_hits, mode, off):
    """A broadcast index in a Tensor?[] list."""
    k = 6 + off
    x_c = torch.zeros(19, 5)
    rows_c = torch.tensor([[4], [11]], dtype=torch.int64)
    v_c = torch.arange(10 * k, dtype=torch.float32).reshape(2, k, 5)
    x = x_c.to(DEV)
    _run(lambda: x.index_put_((rows_c.to(DEV).expand(2, k),), v_c.to(DEV), accumulate=True))
    assert torch.equal(x.cpu(), x_c.index_put((rows_c.expand(2, k),), v_c, accumulate=True))


def test_scatter_add_broadcast_index(base_hits):
    b, v, k = 6, 33, 8
    idx0 = torch.randint(0, v, (b, 1), dtype=torch.int64)
    src_c = torch.randint(-4, 4, (b, k)).float()
    dst_c = torch.zeros(b, v)
    out, _, _ = _run(lambda: dst_c.to(DEV).scatter_add(1, idx0.to(DEV).expand(b, k), src_c.to(DEV)))
    assert torch.equal(out.cpu(), dst_c.scatter_add(1, idx0.expand(b, k), src_c))
    assert (b, 1) in base_hits


@pytest.mark.parametrize("width", [7, 33])
def test_scatter_add_row_index_keeps_kernel_choice(base_hits, width):
    """A row-broadcast index on dim 0 with repeated rows, as in a gather backward."""
    n, d = 50 + width, 33
    idx0 = torch.randint(0, 9, (n, 1), dtype=torch.int64)
    src_c = torch.randint(-4, 4, (n, width)).float()
    dst_c = torch.zeros(20, d)
    out, _, fallback = _run(
        lambda: dst_c.to(DEV).scatter_add(0, idx0.to(DEV).expand(n, width), src_c.to(DEV))
    )
    assert torch.equal(out.cpu(), dst_c.scatter_add(0, idx0.expand(n, width), src_c))
    assert not fallback


def test_empty_broadcast_index(base_hits):
    x_c = torch.randn(4, 9)
    idx = torch.zeros(4, 1, dtype=torch.int64, device=DEV).expand(4, 0)
    out, _, _ = _run(lambda: torch.gather(x_c.to(DEV), 1, idx))
    assert out.shape == (4, 0)


def test_cache_separates_broadcast_and_dense(base_hits):
    """One logical shape, two layouts: each call binds its own layout."""
    b, s, v, k = 3, 531, 48, 4
    x_c = torch.randn(b, s, v)
    idx0 = torch.randint(0, v, (1, s, k), dtype=torch.int64)
    x = x_c.to(DEV)
    idx = idx0.to(DEV).expand(b, s, k)
    ref = torch.gather(x_c, 2, idx0.expand(b, s, k))
    for i in (idx, idx.contiguous(), idx, idx.contiguous()):
        assert torch.equal(torch.gather(x, 2, i).cpu(), ref)


@pytest.mark.parametrize("prologue,expected", [("1", [1]), ("0", [])])
def test_positions_follow_prologue(monkeypatch, prologue, expected):
    """With the prologue off, the dispatcher binds every input contiguous, so no base."""
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_PROLOGUE", prologue)
    x = torch.zeros(3, 4, device=DEV)
    idx = torch.zeros(3, 1, dtype=torch.int64, device=DEV).expand(3, 4)
    assert kernel._broadcast_int64_positions((x, 1, idx)) == expected

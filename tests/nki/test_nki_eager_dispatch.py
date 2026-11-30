"""Tests for NKI eager dispatch bypass (_C._nki_dispatch_eager).

Verifies that the C++ fast path produces identical results to the
HOP path and handles edge cases correctly.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import pytest
import torch

from torch_neuronx import wrap_nki


@pytest.fixture
def device():
    return torch.device("neuron:0")


class TestNkiEagerDispatch:
    """Test the _C._nki_dispatch_eager fast path."""

    def test_basic_kernel(self, device):
        """Basic kernel produces correct results via eager bypass."""

        @nki.jit
        def add_kernel(a, b):
            sa = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sa, src=a)
            sb = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sb, src=b)
            sc = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=sa, data2=sb, op=nl.add)
            out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=sc)
            return out

        wrapped = wrap_nki(add_kernel)
        a = torch.randn(1, 128, device=device)
        b = torch.randn(1, 128, device=device)

        result = wrapped(a, b)
        expected = a + b
        assert torch.allclose(result.cpu(), expected.cpu(), atol=1e-5)

    def test_kernel_with_scalar_arg(self, device):
        """Kernel with non-tensor (scalar) constant arg works via eager bypass."""

        @nki.jit
        def scale_kernel(x, scale):
            x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sbuf, src=x)
            y_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=y_sbuf, data=x_sbuf, op0=nl.multiply, operand0=scale)
            out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=y_sbuf)
            return out

        wrapped = wrap_nki(scale_kernel)
        x = torch.randn(1, 128, device=device)

        result = wrapped(x, 2.5)
        expected = x * 2.5
        assert torch.allclose(result.cpu(), expected.cpu(), atol=1e-5)

    def test_cache_hit_consistency(self, device):
        """Multiple calls with same shapes produce consistent results (cache hit path)."""

        @nki.jit
        def add_kernel(a, b):
            sa = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sa, src=a)
            sb = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sb, src=b)
            sc = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=sa, data2=sb, op=nl.add)
            out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=sc)
            return out

        wrapped = wrap_nki(add_kernel)
        a = torch.randn(1, 128, device=device)
        b = torch.randn(1, 128, device=device)

        # First call (cache miss)
        result1 = wrapped(a, b)
        # Second call (cache hit — exercises the has_nki_config path)
        result2 = wrapped(a, b)

        assert torch.allclose(result1.cpu(), result2.cpu())
        assert torch.allclose(result1.cpu(), (a + b).cpu(), atol=1e-5)

    def test_direct_c_api(self, device):
        """_C._nki_dispatch_eager can be called directly."""
        import torch_neuronx._C as _C
        from torch_neuronx.nki_hop import get_dconfig_and_tensor_args

        @nki.jit
        def add_kernel(a, b):
            sa = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sa, src=a)
            sb = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sb, src=b)
            sc = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=sa, data2=sb, op=nl.add)
            out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=sc)
            return out

        wrapped = wrap_nki(add_kernel)
        a = torch.randn(1, 128, device=device)
        b = torch.randn(1, 128, device=device)

        # Warmup via normal path to populate cache
        wrapped(a, b)

        # Call C++ directly
        kernel_idx = wrapped.kernel_idx
        arg_names = wrapped.kernel_arg_names
        dconfig, tensor_args, _, cak = get_dconfig_and_tensor_args(
            kernel_idx, [], (a, b), arg_names, -1
        )
        results = _C._nki_dispatch_eager(
            list(tensor_args),
            kernel_idx,
            str(cak),
            [],
            str(dconfig.operand_output_aliases),
            False,
        )
        assert isinstance(results, list | tuple | torch.Tensor)

    def test_parameter_arg_uses_eager_bypass(self, device):
        """nn.Parameter args take the eager bypass and keep unwritten entries of a mutated input."""
        from unittest.mock import patch

        import torch_neuronx._C as _C

        @nki.jit
        def write_left_half(w, out):
            sw = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sw, src=w)
            nisa.dma_copy(dst=out[:, 0:64], src=sw[:, 0:64])
            return out

        w_cpu = torch.randn(128, 128)
        out = torch.full((128, 128), -7.0, device=device)
        with patch.object(_C, "_nki_dispatch_eager", wraps=_C._nki_dispatch_eager) as eager:
            result = wrap_nki(write_left_half)(torch.nn.Parameter(w_cpu.to(device)), out)
        assert eager.call_count == 1

        expected = torch.full((128, 128), -7.0)
        expected[:, :64] = w_cpu[:, :64]
        assert torch.equal(result.cpu(), expected)
        assert torch.equal(out.cpu(), expected)

    @pytest.mark.parametrize("make_weight", [lambda t: t, torch.nn.Parameter])
    def test_hop_path_honors_mutated_input(self, device, monkeypatch, make_weight):
        """HOP path keeps unwritten entries of a mutated input and commits the kernel's writes."""
        monkeypatch.setenv("TORCH_NEURONX_NKI_EAGER_DISPATCH", "0")

        @nki.jit
        def write_left_half(w, out):
            sw = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sw, src=w)
            nisa.dma_copy(dst=out[:, 0:64], src=sw[:, 0:64])
            return out

        w_cpu = torch.randn(128, 128)
        out = torch.full((128, 128), -7.0, device=device)
        result = wrap_nki(write_left_half)(make_weight(w_cpu.to(device)), out)

        expected = torch.full((128, 128), -7.0)
        expected[:, :64] = w_cpu[:, :64]
        assert torch.equal(result.cpu(), expected)
        assert torch.equal(out.cpu(), expected)
        assert result.data_ptr() != out.data_ptr()

    def test_eager_bypass_not_used_for_compile(self, device):
        """torch.compile path still uses HOP dispatch, not eager bypass."""
        from torch_neuronx import nki_op

        @nki.jit
        def add_kernel(a, b):
            sa = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sa, src=a)
            sb = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=sb, src=b)
            sc = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=sa, data2=sb, op=nl.add)
            out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=sc)
            return out

        @nki_op("test::eager_bypass_add")
        def nki_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return add_kernel(a, b)

        a = torch.randn(1, 128, device=device)
        b = torch.randn(1, 128, device=device)

        compiled = torch.compile(lambda x, y: nki_add(x, y), backend="neuron", fullgraph=True)
        result = compiled(a, b)
        expected = a + b
        assert torch.allclose(result.cpu(), expected.cpu(), atol=1e-5)

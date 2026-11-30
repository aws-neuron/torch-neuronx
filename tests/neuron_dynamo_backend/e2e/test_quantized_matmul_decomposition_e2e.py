"""E2E tests for the packed-weight quantized matmul decompositions under torch.compile.

Mirrors the upstream test_linalg.py compile tests (test__int8_mm, test_compile_int4_mm,
test_compile_dyn_quant_matmul_4bit): the pack op and the matmul run in one graph.
"""

import pytest
import torch
from torch.testing._internal.common_quantization import (
    _dynamically_quantize_per_channel,
    _group_quantize_tensor,
    _group_quantize_tensor_symmetric,
)

from torch_neuronx.neuron_dynamo_backend.decompositions import get_decomposition_table

Q_GROUP = 32
INNER_K_TILES = 2
QUANT_OPS = [
    torch.ops.aten._weight_int8pack_mm.default,
    torch.ops.aten._convert_weight_to_int4pack.default,
    torch.ops.aten._weight_int4pack_mm.default,
    torch.ops.aten._dyn_quant_pack_4bit_weight.default,
    torch.ops.aten._dyn_quant_matmul_4bit.default,
]


def _compile(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True)


def _mean_rel_err(res, ref):
    return ((res.float() - ref.float()).abs() / ref.float().abs().clamp(min=1e-6)).mean().item()


class TestQuantizedMatmulDecompositionE2E:
    @pytest.mark.parametrize("op", QUANT_OPS, ids=lambda op: op.__name__)
    def test_decomposition_routing(self, op):
        """The base Neuron decomposition table owns the op, so torch.compile lowers it."""
        assert op in get_decomposition_table()

    @pytest.mark.parametrize("m,k,n", [(32, 32, 48), (64, 64, 64)])
    @pytest.mark.parametrize("sliced", [False, True])
    def test_int8_mm(self, m, k, n, sliced):
        torch.manual_seed(1)
        if sliced:
            a = torch.rand(4, m, k, dtype=torch.bfloat16)[:, -1:, :]
            a = a.view(-1, k)
        else:
            a = torch.rand(m, k, dtype=torch.bfloat16)
        b = torch.rand(n, k, dtype=torch.bfloat16)
        w, scales, _ = _dynamically_quantize_per_channel(b, -128, 127, torch.int8)

        def fn(a, w, scales):
            return torch._weight_int8pack_mm(a, w, scales)

        with torch.no_grad():
            res = _compile(fn)(a.to("neuron"), w.to("neuron"), scales.to("neuron"))
        torch.testing.assert_close(res.cpu(), fn(a, w, scales), rtol=2e-2, atol=2e-2)
        assert _mean_rel_err(res.cpu(), torch.mm(a, b.t())) < 0.05

    @pytest.mark.parametrize("m,k,n", [(32, 32, 48), (64, 64, 64)])
    def test_int4_mm(self, m, k, n):
        torch.manual_seed(1)
        a = torch.rand(m, k, dtype=torch.bfloat16)
        b = torch.rand(k, n, dtype=torch.bfloat16)
        q, sz = _group_quantize_tensor(b, n_bit=4, q_group_size=Q_GROUP)
        packed = (q[:, ::2] << 4 | q[:, 1::2]).to(torch.uint8)

        def fn(a, packed, sz):
            w = torch._convert_weight_to_int4pack(packed, INNER_K_TILES)
            return torch._weight_int4pack_mm(a, w, Q_GROUP, sz)

        with torch.no_grad():
            res = _compile(fn)(a.to("neuron"), packed.to("neuron"), sz.to("neuron"))
        assert res.dtype == a.dtype and res.shape == (m, n)
        w_cpu = torch._convert_weight_to_int4pack_for_cpu(q, INNER_K_TILES)
        expected = torch._weight_int4pack_mm_for_cpu(a, w_cpu, Q_GROUP, sz)
        torch.testing.assert_close(res.cpu(), expected, rtol=2e-2, atol=2e-2)
        assert _mean_rel_err(res.cpu(), torch.mm(a, b)) < 0.05

    @pytest.mark.parametrize("m,k,n", [(1, 64, 4096), (32, 128, 4096)])
    def test_dyn_quant_matmul_4bit(self, m, k, n):
        torch.manual_seed(1)
        a = torch.rand(m, k)
        b = torch.rand(k, n)
        w, sz = _group_quantize_tensor_symmetric(b, n_bit=4, groupsize=Q_GROUP)
        sz = sz.to(torch.bfloat16)

        def fn(a, w, sz):
            packed = torch._dyn_quant_pack_4bit_weight(w, sz, None, Q_GROUP, k, n)
            return torch._dyn_quant_matmul_4bit(a, packed, Q_GROUP, k, n)

        with torch.no_grad():
            res = _compile(fn)(a.to("neuron"), w.to("neuron"), sz.to("neuron"))
        ref = torch.mm(a, b)
        assert _mean_rel_err(res.cpu(), ref) < 0.05
        rel = (res.cpu() - ref).abs() / ref.abs().clamp(min=torch.finfo(ref.dtype).eps)
        assert bool((rel < 0.06).all())

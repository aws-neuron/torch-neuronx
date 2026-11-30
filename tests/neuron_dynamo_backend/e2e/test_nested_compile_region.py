"""torch.compiler.nested_compile_region (invoke_subgraph HOP) on the Neuron backend.

By default, the region body is one private function in the StableHLO, and each call
site is a func.call. With TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH=1, the body is imported
at each call site.
"""

import contextlib
import copy
import glob
import os

import pytest
import torch
import torch.nn as nn

from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import INLINE_INVOKE_SUBGRAPH_ENV_VAR
from torch_neuronx.neuron_dynamo_backend.fx.passes.inline_invoke_subgraph import (
    InlineInvokeSubgraph,
    _is_call_site,
)

N_BLOCKS = 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.register_buffer("scale", torch.full((64,), 0.5))

    @torch.compiler.nested_compile_region
    def forward(self, x):
        return torch.relu(self.linear(x)) * self.scale + x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.fixture
def call_sites(monkeypatch):
    """The number of region call sites in each graph that reaches the FX passes."""
    counts = []
    call = InlineInvokeSubgraph.call

    def counting_call(self, gm):
        counts.append(sum(_is_call_site(n) for n in gm.graph.nodes))
        return call(self, gm)

    monkeypatch.setattr(InlineInvokeSubgraph, "call", counting_call)
    return counts


def _dumped_stablehlo(debug_dir: str) -> str:
    blobs = []
    for path in glob.glob(os.path.join(debug_dir, "**", "*.stablehlo.mlir"), recursive=True):
        with contextlib.suppress(OSError), open(path, errors="ignore") as fh:
            blobs.append(fh.read())
    return "\n".join(blobs)


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron device required")
@pytest.mark.parametrize("outline", [False, True], ids=["inline", "outline"])
def test_nested_compile_region_matches_cpu(tmp_path, monkeypatch, outline, call_sites):
    monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", str(tmp_path))
    if outline:
        monkeypatch.delenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")
    monkeypatch.setenv("TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "1")
    torch._dynamo.reset()

    gen = torch.Generator().manual_seed(0)
    ref_model = Model()
    model = copy.deepcopy(ref_model).to("neuron")
    xc = torch.randn(8, 64, generator=gen).requires_grad_()
    x = xc.detach().to("neuron").requires_grad_()

    out = torch.compile(model, backend="neuron", fullgraph=True)(x)
    ref = ref_model(xc)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)

    out.pow(2).sum().backward()
    ref.pow(2).sum().backward()
    torch.testing.assert_close(x.grad.cpu(), xc.grad, rtol=1e-3, atol=1e-3)
    for block, ref_block in zip(model.blocks, ref_model.blocks, strict=True):
        torch.testing.assert_close(
            block.linear.weight.grad.cpu(), ref_block.linear.weight.grad, rtol=1e-3, atol=1e-3
        )

    # Positive control: the forward and the backward graph each have N_BLOCKS call sites.
    assert call_sites == [N_BLOCKS, N_BLOCKS]
    ir = _dumped_stablehlo(str(tmp_path))
    if outline:
        # One forward and one backward graph. Each has one callee and N_BLOCKS call sites.
        assert ir.count("func.func private @invoke_subgraph_") == 2
        assert ir.count("call @invoke_subgraph_") == 2 * N_BLOCKS
    else:
        assert "invoke_subgraph_" not in ir
        # Each inlined body has the hierarchy of its own call site.
        for i in range(N_BLOCKS):
            assert f'"Block[{i}][0]/Linear[linear][0]"' in ir


class MutatingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 64)

    @torch.compiler.nested_compile_region
    def forward(self, x, cache):
        # For example a KV cache update.
        cache.add_(x.mean(0))
        return torch.relu(self.linear(x)) + cache


class MutatingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([MutatingBlock() for _ in range(N_BLOCKS)])

    def forward(self, x, cache):
        for block in self.blocks:
            x = block(x, cache)
        return x


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron device required")
@pytest.mark.parametrize("outline", [False, True], ids=["inline", "outline"])
def test_region_input_mutation_matches_cpu(monkeypatch, outline, call_sites):
    # In inference, the call sites are auto_functionalized_v2(invoke_subgraph, ...).
    monkeypatch.setenv("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")
    if outline:
        monkeypatch.delenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(INLINE_INVOKE_SUBGRAPH_ENV_VAR, "1")
    torch._dynamo.reset()

    gen = torch.Generator().manual_seed(0)
    ref_model = MutatingModel()
    model = copy.deepcopy(ref_model).to("neuron")
    xc = torch.randn(8, 64, generator=gen)
    cache_c = torch.randn(64, generator=gen)
    x, cache = xc.to("neuron"), cache_c.to("neuron")

    with torch.no_grad():
        out = torch.compile(model, backend="neuron", fullgraph=True)(x, cache)
        ref = ref_model(xc, cache_c)
    assert call_sites == [N_BLOCKS]
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cache.cpu(), cache_c, rtol=1e-4, atol=1e-4)

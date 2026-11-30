"""End-to-end tests for the aten::_embedding_bag decomposition on Neuron."""

import pytest
import torch

import torch_neuronx

_CONFIGS = [
    pytest.param(0, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="sum"),
    pytest.param(
        0, True, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="sum-psw"
    ),
    pytest.param(1, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="mean"),
    pytest.param(2, False, False, 50, 8, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 3, 6], -1, id="max"),
    pytest.param(0, False, True, 20, 4, [0, 1, 2, 3], [0, 2, 4], -1, id="sum-include_last_offset"),
    pytest.param(0, True, False, 30, 4, [1, 2, 3, 1, 4, 5], [0, 3], 1, id="sum-psw-padding_idx"),
    pytest.param(2, False, False, 30, 4, [1, 2, 3, 1, 4, 5], [0, 3], 1, id="max-padding_idx"),
    pytest.param(2, False, False, 20, 4, [1, 2, 3], [0, 0, 3], -1, id="max-empty-bag"),
    pytest.param(2, False, False, 20, 4, [1, 1, 3], [0, 2], 1, id="max-all-padded-bag"),
]


class TestEmbeddingBagDecompositionE2E:
    @pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
    @pytest.mark.parametrize(
        "mode,use_psw,include_last_offset,num_weights,embed_dim,indices,offsets,padding_idx",
        _CONFIGS,
    )
    def test_compile_matches_cpu(
        self,
        mode,
        use_psw,
        include_last_offset,
        num_weights,
        embed_dim,
        indices,
        offsets,
        padding_idx,
    ):
        g = torch.Generator().manual_seed(mode + int(use_psw) + int(include_last_offset))
        w_cpu = torch.randn(num_weights, embed_dim, generator=g, requires_grad=True)
        idx = torch.tensor(indices, dtype=torch.long)
        off = torch.tensor(offsets, dtype=torch.long)
        psw = torch.rand(idx.numel(), generator=g) if use_psw else None

        def run(weight, indices_, offsets_, per_sample_weights):
            out, *_ = torch.ops.aten._embedding_bag(
                weight, indices_, offsets_, False, mode, False,
                per_sample_weights, include_last_offset, padding_idx,
            )  # fmt: skip
            return out

        cpu_out = run(w_cpu, idx, off, psw)
        cpu_out.sum().backward()
        cpu_grad = w_cpu.grad.detach().clone()

        w_neu = w_cpu.detach().clone().to("neuron").requires_grad_(True)
        psw_neu = psw.to("neuron") if psw is not None else None
        torch._dynamo.reset()
        compiled = torch.compile(run, backend="neuron", fullgraph=True)
        neu_out = compiled(w_neu, idx.to("neuron"), off.to("neuron"), psw_neu)
        neu_out.sum().backward()

        torch.testing.assert_close(neu_out.cpu(), cpu_out.detach(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(w_neu.grad.cpu(), cpu_grad, atol=1e-4, rtol=1e-4)

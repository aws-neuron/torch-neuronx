"""The eager flex_attention registration and the FlexAttentionSinks match.

The FlexAttentionSinks match tests trace the TorchTitan GPT-OSS form with Dynamo on the CPU and run
only the match.
"""

import pytest
import torch
from torch._C import DispatchKey
from torch._higher_order_ops.flex_attention import flex_attention as flex_attention_op
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention

from torch_neuronx.neuron_dynamo_backend.fx.passes import flex_attention_sinks as fs
from torch_neuronx.python_ops import flex_attention_eager


def _without_neuron_kernels(monkeypatch):
    ops = (flex_attention_op, flex_attention_backward)
    for op in ops:
        kernels = {k: v for k, v in op.py_kernels.items() if k != DispatchKey.PrivateUse1}
        monkeypatch.setattr(op, "py_kernels", kernels)
        monkeypatch.setattr(op, "non_fallthrough_keys", op.non_fallthrough_keys)
        monkeypatch.setattr(op, "_dispatch_cache", {})
    return ops


def test_eager_registers_the_neuron_kernels(monkeypatch):
    ops = _without_neuron_kernels(monkeypatch)
    flex_attention_eager.register()
    assert all(DispatchKey.PrivateUse1 in op.py_kernels for op in ops)


def test_eager_warns_without_the_default_kernels(monkeypatch):
    ops = _without_neuron_kernels(monkeypatch)
    for op in ops:
        kernels = {
            k: v for k, v in op.py_kernels.items() if k != DispatchKey.CompositeExplicitAutograd
        }
        monkeypatch.setattr(op, "py_kernels", kernels)
    warnings = []
    monkeypatch.setattr(flex_attention_eager.logger, "warning", warnings.append)
    flex_attention_eager.register()
    assert not any(DispatchKey.PrivateUse1 in op.py_kernels for op in ops)
    assert len(warnings) == 1 and "CompositeExplicitAutograd" in warnings[0]


_SB, _ST, _SHQ, _SHKV, _SD = 1, 256, 4, 2, 64


def _sinks_matches(fn):
    found = []

    def backend(gm, example_inputs):
        for m in gm.modules():
            if isinstance(m, torch.fx.GraphModule):
                nodes = m.graph.find_nodes(
                    op="call_function", target=torch.ops.higher_order.flex_attention
                )
                found.extend(fs._match(n) is not None for n in nodes)
        return gm.forward

    torch._dynamo.reset()
    q, k, v = (torch.randn(_SB, _ST, h, _SD, dtype=torch.bfloat16) for h in (_SHQ, _SHKV, _SHKV))
    sinks = torch.zeros(_SHQ, dtype=torch.bfloat16)
    torch.compile(fn, backend=backend, fullgraph=True)(q, k, v, sinks)
    return found


def _sinks_flex(q, k, v, lse=True, lse_dims=(1, 2)):
    bm = create_block_mask(lambda b, h, q, kv: q >= kv, _SB, None, _ST, _ST, device="cpu")
    out, aux = flex_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        block_mask=bm,
        scale=_SD**-0.5,
        enable_gqa=True,
        return_aux=AuxRequest(lse=lse),
    )
    return out.transpose(1, 2), aux.lse.transpose(*lse_dims) if lse else None


def _sinks_torchtitan(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v)
    sinks = sinks.view(*([1] * (lse.ndim - 1)), -1)
    return out * torch.sigmoid(lse - sinks).unsqueeze(-1).to(out.dtype)


def _lse_transposed_with_a_negative_dim(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v, lse_dims=(1, -1))
    return out * torch.sigmoid(lse - sinks.view(1, 1, -1)).unsqueeze(-1).to(out.dtype)


def _lse_also_returned(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v)
    return out * torch.sigmoid(lse - sinks.view(1, 1, -1)).unsqueeze(-1).to(out.dtype), lse


def _sinks_added(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v)
    return out * torch.sigmoid(lse + sinks.view(1, 1, -1)).unsqueeze(-1).to(out.dtype)


def _other_scale(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v)
    return out * torch.exp(lse - sinks.view(1, 1, -1)).unsqueeze(-1).to(out.dtype)


def _out_used_twice(q, k, v, sinks):
    out, lse = _sinks_flex(q, k, v)
    return out * torch.sigmoid(lse - sinks.view(1, 1, -1)).unsqueeze(-1).to(out.dtype) + out


def _no_sinks(q, k, v, sinks):
    return _sinks_flex(q, k, v, lse=False)[0]


@pytest.mark.parametrize(
    "fn, expected",
    [
        (_sinks_torchtitan, [True]),
        (_lse_transposed_with_a_negative_dim, [True]),
        (_lse_also_returned, [False]),
        (_sinks_added, [False]),
        (_other_scale, [False]),
        (_out_used_twice, [False]),
        (_no_sinks, [False]),
    ],
)
def test_sinks_match(fn, expected):
    assert _sinks_matches(fn) == expected

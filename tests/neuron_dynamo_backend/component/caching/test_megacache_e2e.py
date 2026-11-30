"""Cross-session MegaCache tests on real models.

Session 1 compiles a model, saves the MegaCache blob, the weights, the inputs, and the
reference outputs. Session 2 is a fresh interpreter with empty NEFF, HLO, and Inductor cache
directories. It loads the blob, runs the same model, and must not compile a torch.compile graph.

TestMegaCacheCrossSession in test_megacache.py covers one Linear layer. These tests cover a
transformer, training, graph breaks, nested_compile_region, and two static batch sizes.
"""

import json
import os

import pytest
import torch

from tests.neuron_dynamo_backend.compile_only_utils import run_in_subprocess

pytestmark = [
    pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron device required"),
    pytest.mark.skipif(
        os.environ.get("NEURON_LAUNCH_BLOCKING") == "1",
        reason="Async pipeline persistent caching test",
    ),
]

_CHILD = """
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_neuronx
from torch_neuronx.neuron_dynamo_backend.cache_artifact import ArtifactType
from torch_neuronx.neuron_dynamo_backend.compile import (
    clear_compiled_cache_keys,
    get_compiled_cache_keys,
)

torch_neuronx._C._neuron_set_metrics_enabled(True)
CASE, PHASE, DIR = os.environ["MC_CASE"], os.environ["MC_PHASE"], os.environ["MC_DIR"]
DIM, HEADS, SEQ, N_BLOCKS = 64, 4, 32, 4


def block_forward(self, x):
    b, s, _ = x.shape
    q, k, v = self.qkv(self.norm1(x)).view(b, s, 3, HEADS, DIM // HEADS).unbind(2)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + self.proj(attn.transpose(1, 2).reshape(b, s, DIM))
    return x + self.down(F.silu(self.up(self.norm2(x))))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.proj = nn.Linear(DIM, DIM, bias=False)
        self.norm2 = nn.RMSNorm(DIM)
        self.up = nn.Linear(DIM, 4 * DIM, bias=False)
        self.down = nn.Linear(4 * DIM, DIM, bias=False)

    forward = block_forward


class RegionBlock(Block):
    forward = torch.compiler.nested_compile_region(block_forward)


class Transformer(nn.Module):
    def __init__(self, block=Block):
        super().__init__()
        self.blocks = nn.ModuleList([block() for _ in range(N_BLOCKS)])
        self.head = nn.Linear(DIM, DIM)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


class BrokenTransformer(Transformer):
    def forward(self, x):
        x = self.blocks[0](x)
        torch._dynamo.graph_break()
        x = self.blocks[2](self.blocks[1](x))
        torch._dynamo.graph_break()
        return self.head(self.blocks[3](x))


class LossModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Transformer()

    def forward(self, x, y):
        return F.mse_loss(self.net(x), y)


def build():
    torch.manual_seed(0)
    if CASE == "infer":
        return Transformer().to(torch.bfloat16)
    if CASE == "train":
        return LossModel()
    if CASE == "graph_break":
        return BrokenTransformer()
    if CASE == "region":
        return Transformer(block=RegionBlock)
    return Transformer()


def make_inputs():
    torch.manual_seed(1)
    if CASE == "infer":
        return {"x": torch.randn(2, SEQ, DIM, dtype=torch.bfloat16)}
    if CASE == "train":
        return {"x": torch.randn(2, SEQ, DIM), "y": torch.randn(2, SEQ, DIM)}
    if CASE == "batch":
        return {"x2": torch.randn(2, SEQ, DIM), "x4": torch.randn(4, SEQ, DIM)}
    return {"x": torch.randn(2, SEQ, DIM)}


def run(model, inputs):
    compiled = torch.compile(model, backend="neuron", dynamic=False)
    if CASE == "train":
        loss = compiled(inputs["x"], inputs["y"])
        loss.backward()
        grads = {"grad." + n: p.grad for n, p in model.named_parameters()}
        return {"loss": loss.detach(), **grads}
    with torch.no_grad():
        return {"out" + name[1:]: compiled(x) for name, x in inputs.items()}


def path(name):
    return os.path.join(DIR, name)


def cpu(tensors):
    return {k: v.detach().cpu() for k, v in tensors.items()}


model = build()
if PHASE == "save":
    inputs = make_inputs()
    model.to("neuron")
    outs = run(model, {k: v.to("neuron") for k, v in inputs.items()})
    artifacts, info = torch.compiler.save_cache_artifacts()
    neff_keys = sorted(info.artifacts.get("neuron_neff", []))
    open(path("megacache.bin"), "wb").write(artifacts)
    torch.save(cpu(model.state_dict()), path("weights.pt"))
    torch.save(inputs, path("inputs.pt"))
    torch.save(cpu(outs), path("ref.pt"))
    json.dump(neff_keys, open(path("neff_keys.json"), "w"))
    result = {"neff": len(neff_keys), "types": sorted(info.artifacts)}
else:
    torch.compiler.load_cache_artifacts(open(path("megacache.bin"), "rb").read())
    model.load_state_dict(torch.load(path("weights.pt")))
    model.to("neuron")
    inputs = {k: v.to("neuron") for k, v in torch.load(path("inputs.pt")).items()}
    if CASE == "train":
        # loss.backward() seeds the gradient with an eager ones_like. That op is not a
        # torch.compile graph, so the blob does not hold it. Compile it before the measured window.
        torch.ones_like(torch.zeros((), device="neuron"))
    # Settle the eager ops that moving the weights and the inputs triggers.
    torch.neuron.synchronize()
    clear_compiled_cache_keys()
    before = torch_neuronx._C._get_compilation_cache_stats()
    outs = run(model, inputs)
    torch.neuron.synchronize()
    after = torch_neuronx._C._get_compilation_cache_stats()
    submitted = get_compiled_cache_keys(ArtifactType.NEURON_NEFF)
    persistent = {(torch_neuronx._C.get_neff_info(k) or ("",))[0] for k in submitted}
    saved = set(json.load(open(path("neff_keys.json"))))
    ref, outs = torch.load(path("ref.pt")), cpu(outs)
    result = {
        "compiles": after["total_compilations"] - before["total_compilations"],
        "hits": after["persistent_hits"] - before["persistent_hits"],
        "submitted": len(submitted),
        "unsaved": sorted(persistent - saved),
        "names": sorted(outs) == sorted(ref),
        "differ": {
            k: (ref[k].float() - outs[k].float()).abs().max().item()
            for k in ref
            if k in outs and not torch.equal(ref[k], outs[k])
        },
    }
print("RESULT:" + json.dumps(result))
"""


def _result(proc, label):
    assert proc.returncode == 0, f"{label} failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT:"):
            return json.loads(line.split("RESULT:", 1)[1])
    raise AssertionError(f"{label} printed no RESULT line:\n{proc.stdout[-4000:]}")


def _save_then_load(tmp_path, case):
    """Run session 1 and session 2 for a case. Return the two RESULT payloads."""

    def env_for(phase):
        return {
            "MC_CASE": case,
            "MC_PHASE": phase,
            "MC_DIR": str(tmp_path),
            "TORCH_NEURONX_METRICS_ENABLED": "1",
            "TORCH_NEURONX_NEFF_CACHE_DIR": str(tmp_path / phase / "neff"),
            "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": str(tmp_path / phase / "neff_local"),
            "TORCH_NEURONX_HLO_CACHE_DIR": str(tmp_path / phase / "hlo"),
            "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / phase / "inductor"),
        }

    saved = _result(run_in_subprocess(_CHILD, env_overrides=env_for("save")), "session 1")
    loaded = _result(run_in_subprocess(_CHILD, env_overrides=env_for("load")), "session 2")
    return saved, loaded


@pytest.mark.parametrize(
    "case, graphs",
    [
        pytest.param("infer", 1, id="transformer_inference_bf16"),
        pytest.param("train", 2, id="transformer_forward_backward"),
        pytest.param("graph_break", 3, id="graph_breaks"),
        pytest.param("region", 1, id="nested_compile_region"),
        pytest.param("batch", 2, id="two_static_batch_sizes"),
    ],
)
def test_session_2_restores_all_graphs(tmp_path, case, graphs):
    """Session 2 must serve every graph from the restored NEFFs and match session 1 bitwise.

    The NEFFs are identical and the inputs are identical, so the outputs must be identical.
    """
    saved, loaded = _save_then_load(tmp_path, case)

    assert "neuron_neff" in saved["types"], f"no neuron_neff artifact: {saved}"
    assert saved["neff"] >= graphs, f"expected {graphs} NEFF artifacts or more: {saved}"

    assert loaded["compiles"] == 0, f"session 2 recompiled after a MegaCache load: {loaded}"
    assert loaded["hits"] >= graphs, f"session 2 did not read the restored NEFFs: {loaded}"
    assert not loaded["unsaved"], f"session 2 used NEFF keys that are not in the blob: {loaded}"
    assert loaded["names"], f"session 2 produced a different set of outputs: {loaded}"
    assert not loaded["differ"], f"session 2 outputs differ from session 1: {loaded['differ']}"

"""The Hilo HierarchySplitter must partition a model with torch.compiler.nested_compile_region
by layer, as it partitions the same model without the region.

By default, all layers call one region function. The ops in the function have the module
hierarchy of the first call site, and each call site has its own hierarchy. neuronx-cc
gives each inlined copy the hierarchy of its call site, so the splitter
finds one partition for each layer. With an older neuronx-cc, every layer has the
hierarchy of layer 0 and the partitions collapse.
"""

import glob
import mmap
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import INLINE_INVOKE_SUBGRAPH_ENV_VAR

N_LAYERS = 8
# Large enough that neuronx-cc partitions the graph (more than 2e11 MACs).
HIDDEN, HEADS, FFN, SEQ, VOCAB = 2048, 16, 5632, 1024, 32000


def _compiler_propagates_call_site_hierarchy() -> bool:
    try:
        import neuronxcc
    except ImportError:
        return False
    binary = Path(neuronxcc.__file__).parent / "starfish" / "bin" / "hlo2penguin"
    if not binary.is_file():
        return False
    with open(binary, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return data.find(b"propagate-call-site-hierarchy") >= 0


pytestmark = [
    pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron device required"),
    pytest.mark.skipif(
        not _compiler_propagates_call_site_hierarchy(),
        reason="neuronx-cc does not propagate the call-site hierarchy",
    ),
]


# These tests run on the device. Replace the conftest.py fixture, which sets the compile-only
# target trn2, so that the NEFF matches the device.
@pytest.fixture(autouse=True)
def _compile_only_platform_env():
    yield


def _model(region: bool) -> nn.Module:
    def maybe_region(fn):
        return torch.compiler.nested_compile_region(fn) if region else fn

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(HIDDEN))

        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
                x.dtype
            ) * self.weight

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.wqkv = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
            self.wo = nn.Linear(HIDDEN, HIDDEN, bias=False)

        def forward(self, x):
            b, s, d = x.shape
            q, k, v = self.wqkv(x).view(b, s, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.wo(o.transpose(1, 2).reshape(b, s, d))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(HIDDEN, FFN, bias=False)
            self.w3 = nn.Linear(HIDDEN, FFN, bias=False)
            self.w2 = nn.Linear(FFN, HIDDEN, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = RMSNorm()
            self.attn = Attention()
            self.mlp_norm = RMSNorm()
            self.mlp = MLP()

        @maybe_region
        def forward(self, x):
            x = x + self.attn(self.attn_norm(x))
            return x + self.mlp(self.mlp_norm(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(VOCAB, HIDDEN)
            self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
            self.norm = RMSNorm()
            self.head = nn.Linear(HIDDEN, VOCAB, bias=False)

        def forward(self, tok):
            x = self.embed(tok)
            for block in self.blocks:
                x = block(x)
            return self.head(self.norm(x))

    return Model()


def _train_step(region: bool) -> None:
    torch.manual_seed(0)
    model = _model(region).to(torch.bfloat16).to("neuron")
    tok = torch.randint(0, VOCAB, (1, SEQ + 1), generator=torch.Generator().manual_seed(1))
    tok = tok.to("neuron")
    logits = torch.compile(model, backend="neuron", fullgraph=True)(tok[:, :-1])
    F.cross_entropy(logits.float().flatten(0, 1), tok[:, 1:].flatten()).backward()
    torch.neuron.synchronize()


def _compile_and_train(tmp_path: Path, region: bool) -> Path:
    """Run one training step in a new process with fresh caches. Returns the debug directory.

    The NEFF cache reads its environment once per process, so the step runs in a
    subprocess: each arm must run neuronx-cc, so that its log has the partitions.
    """
    debug_dir = tmp_path / ("region" if region else "no_region")
    env = dict(os.environ)
    env.pop(INLINE_INVOKE_SUBGRAPH_ENV_VAR, None)
    env.update(
        TORCH_NEURONX_DEBUG_DIR=str(debug_dir),
        TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS="1",
        TORCH_NEURONX_NEFF_DISABLE_CACHE="1",
        TORCH_NEURONX_NEFF_CACHE_DIR=str(debug_dir / "neff_cache"),
        TORCH_NEURONX_HLO_CACHE="0",
        TORCH_NEURONX_HLO_COMPILE_CACHE="0",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "region" if region else "no_region"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return debug_dir


def _partitions(debug_dir: Path) -> list[list[str]]:
    """The HierarchySplitter partition keys of each neuronx-cc compile that partitioned."""
    result = []
    logs = glob.glob(str(debug_dir / "neuronx-cc" / "*" / "log-neuron-cc.txt"))
    for log in sorted(logs):
        text = Path(log).read_text(errors="replace")
        keys = re.findall(r"HierarchySplitter partition: (\S+) with", text)
        if keys:
            result.append([re.sub(r"#\d+", "", key) for key in keys])
    return result


def _peak_intermediate_bytes(debug_dir: Path) -> list[int]:
    """The peak intermediate memory of each neuronx-cc compile that partitioned."""
    result = []
    logs = glob.glob(str(debug_dir / "neuronx-cc" / "*" / "log-neuron-cc.txt"))
    for log in sorted(logs):
        text = Path(log).read_text(errors="replace")
        if "HierarchySplitter partition:" not in text:
            continue
        match = re.search(
            r"Peak intermediate memory demand is at Partition .+?\. Num live intermediates at "
            r"peak is \d+ and memory usage is (\d+) bytes",
            text,
        )
        assert match, f"{log} has partitions but no peak intermediate memory"
        result.append(int(match.group(1)))
    return result


def _layers(keys: list[str]) -> set[int]:
    return {int(i) for key in keys for i in re.findall(r"Block\[(\d+)\]", key)}


def _region_calls(debug_dir: Path) -> int:
    paths = glob.glob(str(debug_dir / "**" / "*.stablehlo.mlir"), recursive=True)
    return sum(Path(p).read_text(errors="ignore").count("call @invoke_subgraph_") for p in paths)


def test_hierarchy_splitter_partitions_region_by_layer(tmp_path):
    region_dir = _compile_and_train(tmp_path, region=True)
    no_region_dir = _compile_and_train(tmp_path, region=False)

    # Positive control: the region arm lowers each layer to a func.call.
    assert _region_calls(region_dir) == 2 * N_LAYERS  # forward and backward
    assert _region_calls(no_region_dir) == 0

    region, no_region = _partitions(region_dir), _partitions(no_region_dir)
    assert len(region) == len(no_region) == 2, (region, no_region)  # forward and backward

    # Each layer keeps its own hierarchy. Without the call-site hierarchy, all keys
    # have layer 0.
    for keys in region:
        assert _layers(keys) == set(range(N_LAYERS)), keys

    # The backward graph has one partition for each layer, as without the region. The
    # forward graph can group the layers differently: without the region, StableHLO CSE
    # shares values of all layers that have the hierarchy of layer 0.
    region_backward = max(region, key=len)
    no_region_backward = max(no_region, key=len)
    assert region_backward == no_region_backward

    # A bad split keeps more tensors live between partitions. For Llama3-8B, the
    # collapse increases the peak from 67 MB to 6.6 GB.
    region_peak = max(_peak_intermediate_bytes(region_dir))
    no_region_peak = max(_peak_intermediate_bytes(no_region_dir))
    assert (
        region_peak <= 1.1 * no_region_peak
    ), f"peak intermediate bytes: region {region_peak}, no region {no_region_peak}"


if __name__ == "__main__":
    _train_step(region=sys.argv[1] == "region")

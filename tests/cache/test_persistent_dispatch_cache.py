import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = pytest.mark.needs_process_isolation(
    reason="Starts Neuron subprocesses that need the cores of the worker."
)

_SCRIPT = textwrap.dedent(
    """
    import json

    import torch
    import torch_neuronx
    import torch_neuronx.metrics as met


    def run(device):
        torch.manual_seed(0)
        a = torch.randn(4, 8).to(device)
        b = torch.randn(8, 4).to(device)
        c = torch.randn(8, 4).to(device)
        # TORCH_NEURONX_ENABLE_NKI_SDPA changes the lowering of this op.
        q = torch.randn(1, 2, 128, 64).to(device)
        # A transposed input takes the prologue path, and a transposed output the epilogue path.
        out = torch.empty(8, 4, device=device).t()
        torch.add(a, a, out=out)
        # The index is an int64 broadcast over the batch, so the lowering traces its base shape.
        x = torch.randn(2, 4, 8).to(device)
        index = torch.tensor([[[0, 3], [1, 2], [7, 4], [5, 6]]]).to(device).expand(2, 4, 2)
        return {
            "broadcast_index": torch.gather(x, 2, index).cpu().tolist(),
            "mm": torch.mm(a, b).cpu().tolist(),
            "prologue": (a.t() + c).cpu().tolist(),
            "epilogue": out.cpu().tolist(),
            "sdpa": torch.nn.functional.scaled_dot_product_attention(q, q, q).cpu().tolist(),
        }


    def raises_runtime_error(fn):
        try:
            fn()
        except RuntimeError:
            return True
        return False


    # The cache key does not hold std, so a record of the valid call below must not skip the
    # check. Call it first: a valid call in this process fills the in-memory cache.
    checks = {
        "normal_negative_std": raises_runtime_error(
            lambda: torch.empty(10, device="neuron").normal_(0, -1)
        )
    }
    torch.empty(10, device="neuron").normal_(0, 1)

    # add.Tensor has an input check, which C++ calls on a record hit. In a compiled region,
    # dynamo must not trace that check.
    from torch._dynamo.utils import counters as dynamo_counters

    torch.compile(lambda t: t + t, backend="eager")(torch.ones(3, 3, device="neuron"))
    checks["graph_breaks"] = sum(dynamo_counters["graph_break"].values())
    results = run("neuron")
    torch.neuron.synchronize()
    counters = {
        name: met.get_counter_value(name) or 0
        for name in (
            "DispatchCache.PersistentHits",
            "CompilationCache.TotalCompilations",
            "LazyTransformation.MergesSkipped",
        )
    }
    print(
        json.dumps(
            {"results": results, "expected": run("cpu"), "counters": counters, "checks": checks}
        )
    )
    """
)


def _run(env):
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


_TOLERANCES = {"sdpa": {"rtol": 1e-2, "atol": 1e-2}}


def _assert_correct(run):
    for name, expected in run["expected"].items():
        torch.testing.assert_close(
            torch.tensor(run["results"][name]), torch.tensor(expected), **_TOLERANCES.get(name, {})
        )


def _count_files(directory, pattern):
    return sum(1 for _ in directory.rglob(pattern))


@pytest.fixture
def cache_env(tmp_path):
    env = dict(os.environ)
    env.pop("TORCH_NEURONX_NEFF_DISABLE_CACHE", None)
    env.update(
        {
            "TORCH_NEURONX_HLO_CACHE": "read_hint",
            "TORCH_NEURONX_NEFF_CACHE_DIR": str(tmp_path / "neff"),
            "TORCH_NEURONX_HLO_CACHE_DIR": str(tmp_path / "hlo"),
            "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": str(tmp_path / "local"),
            "TORCH_NEURONX_METRICS_ENABLED": "1",
        }
    )
    return env


def test_second_process_skips_the_lowering(cache_env):
    first = _run(cache_env)
    second = _run(cache_env)

    assert first["counters"]["DispatchCache.PersistentHits"] == 0
    assert second["counters"]["DispatchCache.PersistentHits"] > 0
    assert second["counters"]["CompilationCache.TotalCompilations"] == 0
    # The prologue and epilogue NEFFs are on disk, so their MLIR merges are skipped.
    assert second["counters"]["LazyTransformation.MergesSkipped"] > 0
    # A record hit still runs the input check of the op.
    assert first["checks"]["normal_negative_std"]
    assert second["checks"]["normal_negative_std"]
    assert second["checks"]["graph_breaks"] == 0
    _assert_correct(second)
    assert second["results"] == first["results"]


def test_read_hlo_mode_writes_no_dispatch_records(cache_env, tmp_path):
    cache_env["TORCH_NEURONX_HLO_CACHE"] = "read_hlo"
    _run(cache_env)
    second = _run(cache_env)

    assert second["counters"]["DispatchCache.PersistentHits"] == 0
    assert _count_files(tmp_path / "hlo", "*.dispatch") == 0
    assert _count_files(tmp_path / "neff", "*.hint") == 0
    # The HLO cache still serves the lowering, so the NEFFs come from disk.
    assert _count_files(tmp_path / "hlo", "*.bin") > 0
    assert second["counters"]["CompilationCache.TotalCompilations"] == 0
    _assert_correct(second)


@pytest.mark.parametrize("concatenation", ["0", "1"])
def test_neff_cache_miss_reads_the_deferred_hlo(cache_env, tmp_path, concatenation):
    cache_env["TORCH_NEURONX_ENABLE_CONCATENATION"] = concatenation
    first = _run(cache_env)
    shutil.rmtree(tmp_path / "neff")
    second = _run(cache_env)

    # The ops skip the lowering, then read the HLO from the HLO cache to merge and compile.
    assert second["counters"]["DispatchCache.PersistentHits"] > 0
    assert second["counters"]["CompilationCache.TotalCompilations"] > 0
    assert second["counters"]["LazyTransformation.MergesSkipped"] == 0
    _assert_correct(second)
    assert second["results"] == first["results"]


def test_lowering_variable_change_misses_the_record(cache_env, tmp_path):
    _run(cache_env)
    blobs_before = _count_files(tmp_path / "hlo", "*.bin")
    second = _run(dict(cache_env, TORCH_NEURONX_ENABLE_NKI_SDPA="0"))

    assert second["counters"]["DispatchCache.PersistentHits"] == 0
    # The HLO cache key also holds the variable, so the run lowers its own HLO.
    assert _count_files(tmp_path / "hlo", "*.bin") > blobs_before
    _assert_correct(second)


def test_jobs_with_other_lowering_settings_share_a_neff_cache(cache_env, tmp_path):
    # The two jobs share the NEFF cache but not the HLO cache. A key hint of one job must
    # never point the other job at its NEFF.
    other_job = dict(
        cache_env,
        TORCH_NEURONX_HLO_CACHE_DIR=str(tmp_path / "hlo_other"),
        TORCH_NEURONX_ENABLE_NKI_SDPA="0",
    )
    _run(cache_env)
    hints_before = _count_files(tmp_path / "neff", "*.hint")
    _run(other_job)
    # The compile key holds the lowering settings, so the other job writes its own hints.
    assert _count_files(tmp_path / "neff", "*.hint") > hints_before
    third = _run(cache_env)

    assert third["counters"]["DispatchCache.PersistentHits"] > 0
    _assert_correct(third)


def test_version_hash_changes_with_a_lowering_variable(monkeypatch):
    from torch_neuronx.utils import global_version_hash

    monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "0")
    sdpa_off = global_version_hash()
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "1")
    assert global_version_hash() != sdpa_off

    # A variable outside kLoweringEnvironment does not change the hash.
    sdpa_on = global_version_hash()
    monkeypatch.setenv("TORCH_NEURONX_LOG_LEVEL", "3")
    assert global_version_hash() == sdpa_on

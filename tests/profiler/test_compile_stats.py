"""
Tests for the per-rank compile stats file that TORCH_NEURONX_OP_TIMELINE=1 turns on.

The variable is read at import, so the device test runs the workload in a new interpreter. That
interpreter uses a NeuronCore that this process does not hold.
"""

import json

from tests.neuron_dynamo_backend.compile_only_utils import run_in_subprocess
from torch_neuronx._compile_stats import _top_level_phases

_BODY = """
import torch
import torch_neuronx

x = torch.randn(48, 48).to("neuron")
compiled = torch.compile(lambda a: torch.relu(a @ a) + 1, backend="neuron", dynamic=False)
y = compiled(x)
z = x * 3 + 2
torch_neuronx.synchronize()
print("RESULT:", float(y.sum().cpu()), float(z.sum().cpu()))
"""


def _cold_cache_env(tmp_path):
    """Return the environment for empty NEFF and HLO caches, so the ops compile their NEFFs."""
    names = ("NEFF_CACHE_DIR", "HLO_CACHE_DIR", "NEFF_LOCAL_CACHE_DIR")
    return {f"TORCH_NEURONX_{name}": str(tmp_path / name.lower()) for name in names}


def test_top_level_phases_keep_outer_spans():
    """Verify that nested spans are not top level and that the totals include nested spans."""
    phases = [
        ("entire_frame_compile", 100, 900, "MainThread"),
        ("bytecode_tracing", 110, 400, "MainThread"),
        ("torch_neuronx_lower", 950, 990, "MainThread"),
        ("entire_backward_compile", 500, 700, "autograd"),
    ]
    top, totals = _top_level_phases(phases)
    assert [p["name"] for p in top] == [
        "entire_frame_compile",
        "entire_backward_compile",
        "torch_neuronx_lower",
    ]
    assert totals["bytecode_tracing"] == {"count": 1, "total_ns": 290}


def test_stats_file_has_phases_compiles_and_milestones(tmp_path):
    """Verify the stats file of a cold run with one compiled graph and eager ops."""
    stats_dir = tmp_path / "stats"
    env = {
        "TORCH_NEURONX_OP_TIMELINE": "1",
        "TORCH_NEURONX_METRICS_ENABLED": "1",
        "TORCH_NEURONX_METRICS_DIR": str(stats_dir),
        "RANK": "5",
    }
    env.update(_cold_cache_env(tmp_path))
    proc = run_in_subprocess(_BODY, env_overrides=env, timeout=1200)
    assert proc.returncode == 0, f"workload failed:\n{proc.stdout}\n{proc.stderr}"

    path = stats_dir / "compile_stats_rank5.json"
    assert path.exists(), f"Expected {path}, got {sorted(stats_dir.glob('*'))}"
    stats = json.loads(path.read_text())
    assert stats["schema_version"] == 1
    assert stats["native_schema_version"] == 1
    assert stats["clock"] == "unix_ns"
    assert stats["rank"] == "5"
    start = stats["import_unix_ns"]
    assert 0 < start < stats["written_unix_ns"]

    first_graph = stats["milestones"]["first_execution_start"]["graph"]
    assert first_graph is not None and first_graph > start

    graph = [c for c in stats["compiles"] if c["graph"]]
    eager = [c for c in stats["compiles"] if not c["graph"]]
    assert len(graph) == 1, f"Expected one own graph compile, got {graph}"
    assert eager, "Expected eager compiles"
    for c in stats["compiles"]:
        assert start < c["start_ns"] < c["end_ns"]
        # The record starts at the compiler start, so its span is the compiler time.
        assert c["compiler_ns"] > 0
        assert c["end_ns"] - c["start_ns"] == c["compiler_ns"]
        assert c["service_queue_ns"] >= 0

    waits = stats["waits"]
    assert waits, "Expected the stream to wait for a NEFF on a cold run"
    assert all(start <= w["start_ns"] < w["end_ns"] for w in waits)
    assert {w["outcome"] for w in waits} <= {"compiled", "persistent_hit", "waited_pending"}

    # torch 2.14 wraps entire_frame_compile in a chromium span named "dynamo".
    frames = [p for p in stats["dynamo_phases"] if p["name"] in ("dynamo", "entire_frame_compile")]
    assert frames, f"Expected a top-level Dynamo frame, got {stats['dynamo_phases']}"
    assert all(start < p["start_ns"] < p["end_ns"] for p in frames)
    assert {"entire_frame_compile", "torch_neuronx_lower"} <= set(stats["dynamo_phase_totals"])

    metrics = stats["metrics"]
    compilations = metrics["CompilationCache.TotalCompilations"]
    assert compilations >= len(graph) + 1
    assert metrics["CompilationCache.CompilerTime"]["total_samples"] == compilations
    for name in ("CompilationCache.LockWaitTime", "NRTHandler.NeffLoadTime"):
        assert metrics[name]["total_samples"] >= 1, f"Expected samples of {name}: {metrics}"


def test_process_without_ops_writes_no_file(tmp_path):
    """Verify that a process like the torchrun launcher writes no file that replaces rank 0."""
    stats_dir = tmp_path / "stats"
    env = {
        "TORCH_NEURONX_OP_TIMELINE": "1",
        "TORCH_NEURONX_METRICS_DIR": str(stats_dir),
    }
    proc = run_in_subprocess("import torch\nimport torch_neuronx\n", env_overrides=env, timeout=600)
    assert proc.returncode == 0, f"import failed:\n{proc.stdout}\n{proc.stderr}"
    # The op timeline also writes no file and no summary.
    assert not list(stats_dir.glob("*")), f"Expected no file, got {sorted(stats_dir.glob('*'))}"
    assert "[torch_neuronx op_timeline]" not in proc.stdout


_ATEXIT_ORDER_BODY = """
import atexit

names = []
register = atexit.register


def record(func, *args, **kwargs):
    names.append(getattr(func, "__qualname__", ""))
    return register(func, *args, **kwargs)


atexit.register = record
import torch_neuronx

atexit.register = register
print("RESULT:", names.index("_State.write") < names.index("_write_csv_at_exit"))
"""


def test_stats_write_runs_after_the_metrics_exit_handler(tmp_path):
    """Verify that the stats register their exit write before the metrics CSV handler.

    atexit runs the handlers in reverse order. Thus the stats include the ops that complete in the
    synchronize() call of the metrics handler.
    """
    env = {"TORCH_NEURONX_OP_TIMELINE": "1", "TORCH_NEURONX_METRICS_DIR": str(tmp_path)}
    proc = run_in_subprocess(_ATEXIT_ORDER_BODY, env_overrides=env, timeout=600)
    assert proc.returncode == 0, f"import failed:\n{proc.stdout}\n{proc.stderr}"
    assert "RESULT: True" in proc.stdout, proc.stdout


def test_file_without_rank_has_host_and_pid(tmp_path):
    """Verify that a process without RANK writes a file that no other process can replace."""
    stats_dir = tmp_path / "stats"
    env = {
        "TORCH_NEURONX_OP_TIMELINE": "1",
        "TORCH_NEURONX_METRICS_DIR": str(stats_dir),
        "RANK": "",
    }
    proc = run_in_subprocess(_BODY, env_overrides=env, timeout=1200)
    assert proc.returncode == 0, f"workload failed:\n{proc.stdout}\n{proc.stderr}"
    files = list(stats_dir.glob("compile_stats_*.json"))
    assert len(files) == 1, f"Expected one file, got {files}"
    stats = json.loads(files[0].read_text())
    assert files[0].name == f"compile_stats_{stats['hostname']}_{stats['pid']}.json"
    assert stats["rank"] is None

"""
Tests for the op timeline dump that TORCH_NEURONX_OP_TIMELINE=1 turns on.

The dump uses no profiler session. Each process writes one JSON Lines file with a header record
and one record for each completed op. At normal exit it prints a milestone summary to stderr and
appends it as a summary record. The variable is read at import, so the test runs the workload in a
new interpreter. That interpreter needs a NeuronCore that this process does not hold.
"""

import json

from tests.neuron_dynamo_backend.compile_only_utils import run_in_subprocess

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


def test_dump_without_profiler_has_compile_and_eager_records(tmp_path):
    """Verify the dump has a header, a torch.compile compile record and an eager record."""
    dump_dir = tmp_path / "timeline"
    env = {"TORCH_NEURONX_OP_TIMELINE": "1", "TORCH_NEURONX_METRICS_DIR": str(dump_dir)}
    # Cold caches. Then the compile-only op and the eager ops make their NEFFs.
    for name in ("NEFF_CACHE_DIR", "HLO_CACHE_DIR", "NEFF_LOCAL_CACHE_DIR"):
        env[f"TORCH_NEURONX_{name}"] = str(tmp_path / name.lower())
    proc = run_in_subprocess(_BODY, env_overrides=env, timeout=1200)
    assert proc.returncode == 0, f"workload failed:\n{proc.stdout}\n{proc.stderr}"

    files = sorted(dump_dir.glob("op_timeline_*.jsonl"))
    assert len(files) == 1, f"Expected one dump file, got {files}"
    # The same variable turns on the compile stats, in the same directory.
    stats_files = list(dump_dir.glob("compile_stats_*.json"))
    assert len(stats_files) == 1, f"Expected one compile stats file, got {stats_files}"
    with open(files[0]) as f:
        records = [json.loads(line) for line in f]

    header = records[0]
    assert header["record"] == "header"
    assert header["schema_version"] == 1
    assert header["timestamp_unit"] == "ns"
    assert str(header["pid"]) in files[0].name
    assert isinstance(header["steady_to_system_offset_ns"], int)
    assert header["import_steady_ns"] > 0

    # Normal exit appends one summary record as the last record and prints the same values to
    # stderr. The dump drops the ops that complete after the summary.
    summaries = [r for r in records if r["record"] == "summary"]
    assert len(summaries) == 1, f"Expected one summary record, got {len(summaries)}"
    summary = summaries[0]
    assert records[-1] is summary, "Expected the summary as the last record"
    assert summary["import_steady_ns"] == header["import_steady_ns"]
    first_start = summary["milestones"]["first_neuronx_cc_start"]["all"]
    assert first_start is not None and first_start["since_t0_s"] > 0
    # run_in_subprocess sends stderr to stdout.
    _check_stderr_summary(proc.stdout, summary)

    ops = [r for r in records if r["record"] == "op"]
    assert ops, "Expected op records"
    assert {r["record"] for r in records} == {"header", "op", "summary"}
    assert len({r["op_id"] for r in ops}) == len(ops), "op_id values repeat"

    compiles = [r for r in ops if r["compile_only"] and r["compile_outcome"] == "compiled"]
    assert len(compiles) == 1, "Expected one compile-only op that compiled"
    compile_op = compiles[0]
    assert compile_op["torch_compile"]
    assert 0 < compile_op["backend_start_ns"] < compile_op["backend_end_ns"]
    assert compile_op["compile_end_ns"] >= compile_op["backend_end_ns"]

    eager = [r for r in ops if not r["torch_compile"] and r["compile_outcome"] == "compiled"]
    assert eager, "Expected an eager op that compiled its NEFF"
    assert all(0 < r["backend_start_ns"] < r["backend_end_ns"] for r in eager)

    executes = [r for r in ops if r["torch_compile"] and not r["compile_only"]]
    assert executes, "Expected the execute op of the compiled graph"
    for r in executes:
        assert r["dispatch_start_ns"] <= r["execute_start_ns"] <= r["execute_end_ns"]

    assert summary["ops"] == len(ops)
    assert summary["graph_compiles"] == 1
    assert summary["eager_compiles"] == len(eager)


_PREFIX = "[torch_neuronx op_timeline]"
_ROWS = (
    ("first neuronx-cc start", "first_neuronx_cc_start"),
    ("first neuronx-cc end", "first_neuronx_cc_end"),
    ("last neuronx-cc start", "last_neuronx_cc_start"),
    ("last neuronx-cc end", "last_neuronx_cc_end"),
    ("first execution start", "first_execution_start"),
    ("first execution end", "first_execution_end"),
    ("last execution start", "last_execution_start"),
    ("last execution end", "last_execution_end"),
)


def _check_stderr_summary(output, summary):
    """Verify the stderr summary rows show the values of the summary record."""
    lines = [line for line in output.splitlines() if line.startswith(_PREFIX)]
    assert len(lines) == 11, "Expected 11 summary lines:\n" + "\n".join(lines)
    assert lines[0].startswith(f"{_PREFIX} summary pid={summary['pid']} ")
    for line, (label, key) in zip(lines[2:10], _ROWS, strict=True):
        cells = line[len(_PREFIX) :].split(label, 1)[1].split()[:3]
        for cell, kind in zip(cells, ("all", "graph", "eager"), strict=True):
            mark = summary["milestones"][key][kind]
            if mark is None:
                assert cell == "-", f"{label} {kind}: expected '-', got {cell!r}"
            else:
                assert abs(float(cell.rstrip("s")) - mark["since_t0_s"]) <= 0.006, line
    assert f"compiles={summary['graph_compiles'] + summary['eager_compiles']} " in lines[10]

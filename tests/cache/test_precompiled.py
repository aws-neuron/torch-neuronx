"""Tests for the pre-compiled NEFF packs."""

import importlib
import json
import subprocess
import sys
import textwrap

import torch

from torch_neuronx.precompiled import build, manifest

_RUN = textwrap.dedent(
    """
    import json
    import sys

    import torch
    import torch_neuronx.metrics as met
    from torch_neuronx import _C, synchronize
    from torch_neuronx.precompiled import build

    _C._precompiled_set_root(sys.argv[1])
    args = json.loads(sys.argv[2])
    torch.ops.aten._grouped_mm(**{k: build.make_arg(v, "neuron") for k, v in args.items()})
    synchronize()
    names = ("Precompiled.Hits", "CompilationCache.TotalCompilations")
    print(json.dumps({name: met.get_counter_value(name) or 0 for name in names}))
    """
)


def _run_call(tmp_path, name, variant, env, root, args):
    """Run the call in a compile-only process. Return its counters and its NEFF keys."""
    work_dir = tmp_path / name
    child_env = dict(build.call_env(variant, env, work_dir), TORCH_NEURONX_METRICS_ENABLED="1")
    proc = subprocess.run(
        [sys.executable, "-c", _RUN, root, json.dumps(args)],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    counters = json.loads(proc.stdout.strip().splitlines()[-1])
    return counters, {p.stem for p in (work_dir / "neff").rglob("*.neff")}


def test_manifest_names_exist():
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
        get_dynamic_nki_entry,
    )

    for _, op, impl, _, args in build.load_calls(build.MANIFEST):
        assert args
        if op.startswith(build._DYNAMIC_NKI):
            # The entry must be registered and allow-listed, or no call reaches its NEFF.
            assert get_dynamic_nki_entry(op.removeprefix(build._DYNAMIC_NKI)) is not None, op
            continue
        assert op.startswith("aten::")
        if impl is not None:
            module, _, name = impl.rpartition(".")
            assert hasattr(importlib.import_module(module), name), impl


def test_call_env_uses_default_lowering_and_compiler_settings(monkeypatch, tmp_path):
    from torch_neuronx import _C

    names = [*_C._lowering_environment_variables(), *build._COMPILER_VARIABLES]
    for name in names:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", "/tmp/kept")
    env = build.call_env("trn2_lnc2", {"TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS": "0"}, tmp_path)
    assert "UNSAFE_FP8FNCAST" in names
    assert {n for n in names if n in env} == {"TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"}
    assert env["TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS"] == "0"
    assert env["TORCH_NEURONX_DEBUG_DIR"] == "/tmp/kept"


def test_make_arg_builds_each_spec_kind():
    t = build.make_arg(manifest.tensor("bfloat16", [2, 3], strides=[1, 2]), "cpu")
    assert (t.dtype, t.shape, t.stride()) == (torch.bfloat16, (2, 3), (1, 2))
    tensors = build.make_arg([manifest.tensor("bool", [4]), manifest.tensor("int32", [1])], "cpu")
    assert [x.dtype for x in tensors] == [torch.bool, torch.int32]
    assert build.make_arg(manifest.dtype("float32"), "cpu") is torch.float32
    assert build.make_arg(0.5, "cpu") == 0.5


def test_implementation_spy_reads_register_aten_function():
    spy = build.implementation_spy("aten::add.Tensor")
    assert spy() == "torch_neuronx.python_ops.torch_mlir.ops.binary.torch_add"


def test_jobs_split_calls_by_variant_and_env():
    calls = [
        ("trn2_lnc2", "aten::add.Tensor", None, {}, {"i": 0}),
        ("trn2_lnc2", "aten::add.Tensor", None, {}, {"i": 1}),
        ("trn2_lnc2", "aten::add.Tensor", None, {"E": "1"}, {"i": 2}),
        ("trn3_lnc2", "aten::add.Tensor", None, {}, {"i": 3}),
    ]
    jobs = build._jobs(calls, jobs=2)
    assert sorted((key, [args["i"] for _, _, args in part]) for key, part in jobs) == [
        (("trn2_lnc2", ()), [0]),
        (("trn2_lnc2", ()), [1]),
        (("trn2_lnc2", (("E", "1"),)), [2]),
        (("trn3_lnc2", ()), [3]),
    ]


def test_pack_serves_neff_without_compile(tmp_path):
    variant = "trn2_lnc2"
    grouped_mm = {
        "self": manifest.tensor("bfloat16", [512, 256]),
        "mat2": manifest.tensor("bfloat16", [4, 256, 128]),
        "offs": manifest.tensor("int32", [4]),
    }
    add = {
        "self": manifest.tensor("float32", [8, 4], strides=[1, 8]),
        "other": manifest.tensor("float32", [8, 4]),
        "alpha": 2,
    }
    env = {"TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS": "1"}
    spec = {
        "aten::_grouped_mm": {
            "impl": "torch_neuronx.python_ops.grouped_mm.GroupedMMRaggedNKIImpl",
            "env": env,
            "calls": {variant: [grouped_mm]},
        },
        "aten::add.Tensor": {
            "impl": "torch_neuronx.python_ops.torch_mlir.ops.binary.torch_add",
            "env": env,
            "calls": {variant: [add]},
        },
    }
    packs = tmp_path / "packs"
    assert build.build(spec, packs, jobs=1)[variant] >= 2
    index = json.loads((packs / variant / "index.json").read_text())

    jit, jit_neffs = _run_call(tmp_path, "jit", variant, env, "", grouped_mm)
    hit, hit_neffs = _run_call(tmp_path, "hit", variant, env, str(packs), grouped_mm)
    assert jit["Precompiled.Hits"] == 0
    assert jit["CompilationCache.TotalCompilations"] == 1
    assert len(jit_neffs) == 1 and jit_neffs <= index["neffs"].keys()
    assert hit["Precompiled.Hits"] == 1
    assert hit["CompilationCache.TotalCompilations"] == 0
    assert hit_neffs == set()

"""Build the pre-compiled packs from the manifest.

    python -m torch_neuronx.precompiled.build [--manifest JSON] [--out DIR] [--variant V]
        [--jobs N]

The manifest calls run through the dispatcher in compile-only mode. The calls of one variant
and environment run in the same processes, at most ``--jobs`` at a time. Every NEFF that the
processes compile goes into the pack of the variant, under its persistent NEFF key. A NEFF is
found by the hash of its HLO, so a NEFF of a helper op in the pack is harmless.

A call that fails (an entry that is not available, an error, or a failed compile) or that
selects an implementation other than the ``impl`` of its op only gives a warning. The pack
then has no NEFF for the call, and the call compiles at its first use. A variant that compiles
no NEFF gets no pack, and the tool then exits with code 2 after it writes the other packs. The
default manifest is ``manifest.MANIFEST``.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torch_neuronx.precompiled import PACKS_DIR
from torch_neuronx.precompiled.manifest import MANIFEST

_RESULT = "PRECOMPILED_RESULT "
# A job that runs longer than this fails the build, so a stuck compile cannot hang it.
_JOB_TIMEOUT_S = 3600
_DYNAMIC_NKI = "dynamic_nki::"
# The compiler config of the NEFF key, other than the target and the LNC, and the compile
# service, which compiles with its own config.
_COMPILER_VARIABLES = (
    "NEURON_CC_FLAGS",
    "NEURON_COMPILER_OPT_LEVEL",
    "NEURON_COMPILE_SERVICE",
    "NEURON_COMPILE_SERVICE_CLIENT_ONLY",
    "NEURON_COMPILE_SERVICE_SOCKET",
)


def load_calls(manifest, variants=None):
    """Return ``(variant, op, impl, env, args)`` for each call in the manifest dict."""
    calls = []
    for op, spec in manifest.items():
        for variant, args_list in spec["calls"].items():
            if variants and variant not in variants:
                continue
            for args in args_list:
                calls.append((variant, op, spec.get("impl"), spec.get("env", {}), args))
    return calls


def call_env(variant, op_env, work_dir):
    """Environment of a process that compiles calls of one variant.

    It has the default value of each variable that can change a NEFF key: the lowering
    environment of the dispatch records and the compiler config. The variant and the ``env``
    of the manifest entry are set on top.
    """
    from torch_neuronx import _C

    target, lnc = variant.split("_lnc")
    defaults = {*_C._lowering_environment_variables(), *_COMPILER_VARIABLES}
    env = {k: v for k, v in os.environ.items() if k not in defaults}
    env.update(
        {
            "TORCH_NEURONX_COMPILE_ONLY": "1",
            "NEURON_PLATFORM_TARGET_OVERRIDE": target,
            "NEURON_LOGICAL_NC_CONFIG": lnc,
            # The runtime accepts <target>.48xlarge for trn2 and trn3.
            "NEURON_RT_FAKE_INSTANCE_TYPE": f"{target}.48xlarge",
            "TORCH_NEURONX_NEFF_KEY_FROM_HLO": "1",
            "TORCH_NEURONX_NEFF_CACHE_DIR": str(Path(work_dir) / "neff"),
            "TORCH_NEURONX_HLO_CACHE": "0",
            "NKI_COMPILE_CACHE_URL": str(Path(work_dir) / "nki"),
            "NKI_ENABLE_TRACE_CACHE": "0",
        }
    )
    env.update(op_env)
    return env


def make_arg(spec, device):
    """Build a call argument from its manifest spec (see ``manifest.tensor`` and
    ``manifest.dtype``). A list builds each item. Other values pass unchanged."""
    import torch

    if isinstance(spec, list):
        return [make_arg(item, device) for item in spec]
    if not isinstance(spec, dict):
        return spec
    if "dtype" in spec:
        return getattr(torch, spec["dtype"])
    dtype, shape, strides = getattr(torch, spec["tensor"]), spec["shape"], spec.get("strides")
    if strides is None:
        return torch.empty(shape, dtype=dtype).to(device)
    numel = 1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True) if n)
    return torch.empty(numel, dtype=dtype).to(device).as_strided(shape, strides)


def implementation_spy(op):
    """Return a function that gives the implementation that lowered the last call of ``op``.

    A ``neuron_op`` op selects the first implementation whose ``can_handle`` accepts the call.
    A ``register_aten`` op has one registered function. The spy replaces ``can_handle`` of the
    implementations for the rest of the process.
    """
    from torch_neuronx.python_ops.auto_registration import _NEURON_OPS_REGISTRY
    from torch_neuronx.python_ops.torch_mlir.registry import get_torch_mlir_function

    registration = _NEURON_OPS_REGISTRY.get(op) or _NEURON_OPS_REGISTRY.get(op.partition(".")[0])
    if registration and registration["implementations"]:
        selected, asked = [], []
        for cls in registration["implementations"]:

            def spy(self, *args, _orig=cls.can_handle, _cls=cls, **kwargs):
                asked.append(True)
                result = _orig(self, *args, **kwargs)
                ok = result[0] if isinstance(result, tuple) else result
                if ok and not selected:
                    selected.append(f"{_cls.__module__}.{_cls.__qualname__}")
                return result

            cls.can_handle = spy

        def last():
            # None: the call did not lower (a dispatch cache hit). "": no implementation took it.
            name = (selected[0] if selected else "") if asked else None
            selected.clear()
            asked.clear()
            return name

        return last
    entry = get_torch_mlir_function(op)
    fn = entry["torch_fn"] if entry else None
    name = f"{fn.__module__}.{fn.__qualname__}" if fn else None
    return lambda: name


def _compile_dynamic_nki(name, compile_key):
    """Compile the NEFF of the dynamic NKI entry ``name`` for its compile key."""
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
        get_dynamic_nki_entry,
    )

    entry = get_dynamic_nki_entry(name)
    if entry is None:
        raise RuntimeError(
            f"The dynamic NKI entry {name} is not available. "
            "Turn on the dynamic NKI kernels, and use an entry of the allow list."
        )
    entry.get_compiled(tuple(make_arg(v, "neuron") for v in compile_key))


def _run_calls(calls_path):
    """Run the calls of one process in compile-only mode. Print the selections, the failed
    calls and the NEFFs."""
    import torch

    from torch_neuronx import _C, synchronize

    _C._precompiled_set_root("")
    spies = {}
    selected, failed = [], []
    for op, args in json.loads(Path(calls_path).read_text()):
        try:
            if op.startswith(_DYNAMIC_NKI):
                _compile_dynamic_nki(op.removeprefix(_DYNAMIC_NKI), args["compile_key"])
                selected.append(None)
                continue
            spy = spies.setdefault(op, implementation_spy(op))
            name, _, overload = op.removeprefix("aten::").partition(".")
            fn = getattr(getattr(torch.ops.aten, name), overload or "default")
            fn(**{k: make_arg(v, "neuron") for k, v in args.items()})
            selected.append(spy())
        except Exception as e:
            selected.append(None)
            failed.append(f"{op} {args}: {type(e).__name__}: {e}")
    # The compiles run in the background. A failed compile shows here, for no call in particular.
    try:
        synchronize()
    except Exception as e:
        failed.append(f"a compile failed: {type(e).__name__}: {e}")

    neff_dir = Path(os.environ["TORCH_NEURONX_NEFF_CACHE_DIR"])
    neffs = {
        p.stem: [str(p), _C._precompiled_hash(p.read_bytes())]
        for p in sorted(neff_dir.rglob("*.neff"))
    }
    result = {
        "selected": selected,
        "failed": failed,
        "neffs": neffs,
        "fingerprint": _C._precompiled_fingerprint(),
    }
    print(_RESULT + json.dumps(result), flush=True)


def _warn(variant, message):
    print(f"WARNING: {variant}: {message}", file=sys.stderr, flush=True)


def _compile(job, work_dir):
    """Compile one job: calls ``[(op, impl, args)]`` of one variant and environment.

    Returns ``(variant, result)``, or ``(variant, None)`` when the job process fails.
    """
    (variant, op_env), calls = job
    work_dir.mkdir(parents=True)
    calls_path = work_dir / "calls.json"
    calls_path.write_text(json.dumps([(op, args) for op, _, args in calls]))
    cmd = [sys.executable, "-m", __spec__.name, "--run-calls", str(calls_path)]
    env = call_env(variant, dict(op_env), work_dir)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=_JOB_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _warn(variant, f"{len(calls)} calls skipped: the job ran longer than {_JOB_TIMEOUT_S} s.")
        return variant, None
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(_RESULT)]
    if proc.returncode != 0 or not lines:
        _warn(variant, f"{len(calls)} calls skipped: the job failed.\n{proc.stderr[-3000:]}")
        return variant, None
    result = json.loads(lines[-1][len(_RESULT) :])
    for message in result["failed"]:
        _warn(variant, f"call skipped: {message}")
    for (op, impl, args), selected in zip(calls, result["selected"], strict=True):
        if impl is not None and selected is not None and selected != impl:
            _warn(variant, f"{op} {args} selected {selected or 'no implementation'}, not {impl}.")
    return variant, result


def _jobs(calls, jobs):
    """Group the calls by variant and environment, and split each group into ``jobs`` parts."""
    groups = {}
    for variant, op, impl, op_env, args in calls:
        key = (variant, tuple(sorted(op_env.items())))
        groups.setdefault(key, []).append((op, impl, args))
    return [
        (key, part)
        for key, group in groups.items()
        for part in (group[i::jobs] for i in range(jobs))
        if part
    ]


def write_pack(pack_dir, fingerprint, neffs):
    """Write the NEFFs ``{key: (path, xxh3)}`` and the index of one pack. The index goes last."""
    pack_dir = Path(pack_dir)
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    (pack_dir / "neffs").mkdir(parents=True)
    entries = {}
    for key, (path, xxh3) in sorted(neffs.items()):
        shutil.copyfile(path, pack_dir / "neffs" / f"{key}.neff")
        entries[key] = {"file": f"neffs/{key}.neff", "xxh3": xxh3}
    index = {**fingerprint, "neffs": entries}
    (pack_dir / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


def build(manifest=MANIFEST, out_dir=PACKS_DIR, variants=None, jobs=4):
    """Build the packs of the manifest calls into ``out_dir``. Returns the NEFF count of each
    variant, 0 for a variant that gets no pack.

    Without ``variants``, the packs of variants that are not in the manifest or that compile
    no NEFF are removed.
    """
    work = _jobs(load_calls(manifest, variants), jobs)
    packs = {}
    with tempfile.TemporaryDirectory(prefix="precompiled_") as tmp:
        work_dirs = [Path(tmp) / str(i) for i in range(len(work))]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_compile, work, work_dirs))
        for variant, result in results:
            if result is None:
                continue
            pack = packs.setdefault(variant, {"fingerprint": result["fingerprint"], "neffs": {}})
            if pack["fingerprint"] != result["fingerprint"]:
                raise RuntimeError(f"{variant}: calls compiled with different fingerprints")
            pack["neffs"].update(result["neffs"])
        counts = {variant: 0 for variant, _ in results}
        for variant, pack in packs.items():
            if not pack["neffs"]:
                continue
            counts[variant] = len(pack["neffs"])
            write_pack(Path(out_dir) / variant, pack["fingerprint"], pack["neffs"])
            print(f"{variant}: {len(pack['neffs'])} NEFFs for {pack['fingerprint']}", flush=True)
    if variants is None and Path(out_dir).is_dir():
        for stale in Path(out_dir).glob("*/index.json"):
            if not counts.get(stale.parent.name):
                shutil.rmtree(stale.parent)
    for variant, count in counts.items():
        if not count:
            _warn(variant, "the calls compiled no NEFF, so the variant has no pack.")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", help="JSON file in the format of manifest.MANIFEST")
    ap.add_argument("--out", default=str(PACKS_DIR))
    ap.add_argument("--variant", action="append", help="build only this variant, e.g. trn2_lnc2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--run-calls", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.run_calls:
        _run_calls(a.run_calls)
        return 0
    manifest = json.loads(Path(a.manifest).read_text()) if a.manifest else MANIFEST
    counts = build(manifest, a.out, a.variant, a.jobs)
    print(json.dumps(counts))
    return 0 if all(counts.values()) else 2


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Upstream PyTorch test runner.

Linear port of the prior ``run_upstream_tests.sh``. Most of this file
mirrors the bash flow line-for-line; only the parts that genuinely benefit
from Python are abstracted out:

  - argparse for CLI parsing (instead of bash ``case``).
  - subprocess wall-clock timeout with SIGINT-then-SIGKILL grace
    (instead of ``timeout --signal=SIGINT --kill-after=300``).
  - Small testable helpers for argv assembly, report-path derivation,
    and retry-on-exit-code policy.

For everything else, prefer "do it the way the bash did" over abstraction.
The pytest invocation has two flavors:

  - distributed/* items get ``--forked`` only (no per-test timeout — the
    multi-rank teardown deadlocks under signal-based timeouts, and
    ``pytest-timeout``'s SIGKILL-to-process-group on the forked child
    can take down the xdist worker).
  - everything else gets ``--timeout=$TEST_TIMEOUT`` only (no ``--forked``;
    the worker-level isolation is sufficient and ``--forked`` interacts
    badly with ``pytest-timeout``).

``test_foreach`` must NOT get ``--forked``: forking a worker that holds a
live Neuron runtime (background ``RuntimeWorker`` thread) segfaults the child.
The glibc<2.41 ``environ`` race it was meant to dodge is handled by the
``env_lock.so`` shim below.

No ``--dist=loadfile``, no ``--max-worker-restart`` — bash didn't have
those and adding them caused regressions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from execution_config import CACHE_ENV_DIRS, EXECUTION_CONFIG_FLAGS, OVERLAP_SUFFIX


# Anchor path: the workspace root is the repository directory containing
# tests/, tools/, etc. Computed by walking up from this file (which lives at
# tests/pytorch_tests_native/runner/run_upstream_tests.py) until we find a
# distinguishing marker: the repository's pyproject.toml together with either the
# torch_neuronx package source or the .github/ directory. This is more robust than counting
# Path.parent levels, which silently breaks if the file moves. The source tree and the
# public skills tree carry torch_neuronx/; the wheel-test image installs torch_neuronx and
# keeps no source copy, but it still has .github/.
def _find_workspace_root() -> Path:
    """Walk up to the repo root: pyproject.toml plus torch_neuronx/ or .github/.

    Raises RuntimeError if no parent contains the marker, so the function cannot
    return an arbitrarily high directory in the filesystem.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (
            (parent / "torch_neuronx" / "__init__.py").is_file() or (parent / ".github").is_dir()
        ):
            return parent
    raise RuntimeError(
        f"Could not locate workspace root from {here}: no parent contains "
        "pyproject.toml with torch_neuronx/ or .github/"
    )


WORKSPACE_ROOT = _find_workspace_root()

# Path to the upstream tests, relative to WORKSPACE_ROOT. Used in pytest argv
# (e.g. ``--ignore=tests/pytorch_tests_native/test/...``) and as the prefix
# for items expanded into pytest targets.
TEST_ROOT = "tests/pytorch_tests_native/test"
CONFIG_DIR = WORKSPACE_ROOT / "tests" / "pytorch_tests_native"


def _is_repo_path(path: str) -> bool:
    return path == "tests" or path.startswith("tests/")


def _resolve_item_path(path: str) -> str:
    """Resolve a dist-config item/ignore. A repo-relative path (``tests/...``) is
    used as-is so a node can target an in-tree suite; anything else resolves under
    the cloned upstream TEST_ROOT."""
    if path == "torch_test_root_files":
        return TEST_ROOT
    elif _is_repo_path(path):
        return path
    else:
        return f"{TEST_ROOT}/{path}"


# Defaults that mirror the bash script's env-var fallbacks.
DEFAULT_NUM_WORKERS = 64
DEFAULT_NUM_WORKERS_RETRY = 4
DEFAULT_TEST_TIMEOUT = 800
DEFAULT_CLASS_TIMEOUT = 7200
# Wall-clock budget for the retry pass, not a per-test ceiling. Both passes keep
# the DEFAULT_TEST_TIMEOUT ceiling that build_pytest_argv injects.
DEFAULT_RETRY_TIMEOUT = 1800
# Low on purpose: the tests marked needs_process_isolation use a lot of device memory.
ISOLATED_NUM_WORKERS = 4
# pytest exit code when no test is selected.
NO_TESTS_COLLECTED = 5
POST_PROCESSING_BUFFER = 1200  # seconds reserved for HUD + CSV conversion

# Exit codes that mean wall-clock budget was exceeded. The pytest cache is
# incomplete in these states, so a --last-failed retry would replay nothing
# useful — we skip retry and surface the timeout instead.
TIMEOUT_EXIT_CODES = {124, 130, 137}


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable)
# ---------------------------------------------------------------------------
def derive_safe_name(
    items: Sequence[str], shard_id: int | None, execution_config: str | None = None
) -> str:
    """Build the artifact filename stem from items + shard.

    First item drives the stem; if there are more, append ``_and_N_more``.
    Slashes collapse to underscores; the ``.py`` suffix is dropped. A pytest
    node id (``file.py::Class``) keeps only its path; the ``::`` selector is
    dropped so the filename has no colon.
    """
    if not items:
        raise ValueError("items must be non-empty")
    stem = items[0].split("::", 1)[0].replace("/", "_").removesuffix(".py")
    if len(items) > 1:
        stem = f"{stem}_and_{len(items)}_more"
    if shard_id is not None:
        stem = f"{stem}_shard{shard_id}"
    return stem + (OVERLAP_SUFFIX if execution_config == "hostcc" else "")


def derive_report_paths(output_dir: Path, safe: str) -> dict[str, Path]:
    return {
        "report": output_dir / f"test_results_{safe}.json",
        "html": output_dir / f"{safe}.html",
        "log": output_dir / f"{safe}.log",
    }


def retry_paths(paths: dict[str, Path]) -> dict[str, Path]:
    """Return retry-pass artifact paths derived from the main paths."""
    return {
        "report": paths["report"].with_name(paths["report"].stem + "_retry.json"),
        "html": paths["html"].with_name(paths["html"].stem + "_retry.html"),
        "log": paths["log"].with_name(paths["log"].stem + "_retry.log"),
    }


def _final_exit_code(exit_code: int, soft_fail: bool) -> int:
    """Final process exit code.

    Advisory (``--soft-fail``) suites always return 0 regardless of test outcome:
    they cannot fail the CI job. The workflow excludes configured soft-fail suites
    from aggregate reports. Other suites keep their real exit code.
    """
    return 0 if soft_fail else exit_code


def should_retry(exit_code: int) -> bool:
    """Decide whether to run the --last-failed retry pass.

    Retry only on exit code 1 (test failures with a complete cache). Skip
    timeouts (cache incomplete) and internal / usage / collection errors
    (retry won't help).
    """
    return exit_code == 1


def retry_selection_args(main_report: Path, cache_dir: Path) -> list[str]:
    """Return the retry flags, with a pytest cache seeded from the main report.

    A failed unittest subTest marks its parent failed in the JSON report. pytest removes
    the parent from lastfailed when the parent call passes, so --last-failed skips it.
    Seed lastfailed from the report so the retry runs every failure that
    retry_fully_cleared checks.
    """
    extra = ["--last-failed", "--last-failed-no-failures=none"]
    try:
        report = json.loads(main_report.read_text())
        # Keep the failed collectors, as pytest does, so the retry collects them again.
        failures = {
            entry["nodeid"]: True
            for entry in [*report.get("tests", []), *report.get("collectors", [])]
            if entry.get("outcome") in ("failed", "error") and entry.get("nodeid")
        }
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(f"WARNING: Cannot read {main_report}: {error}. Use the existing pytest cache.")
        return extra
    lastfailed = cache_dir / "v" / "cache" / "lastfailed"
    lastfailed.parent.mkdir(parents=True, exist_ok=True)
    lastfailed.write_text(json.dumps(failures))
    print(f"Retry selects {len(failures)} failures from {main_report.name}")
    return [*extra, "-o", f"cache_dir={cache_dir}"]


def retry_fully_cleared(main_report: Path, retry_report: Path, retry_exit: int) -> bool:
    """Whether a successful retry ran every failed test of the main report."""
    from convert_reports import extract_test_data_from_json

    main_rows = extract_test_data_from_json(str(main_report))
    retry_rows = extract_test_data_from_json(str(retry_report))
    failures = {row["nodeid"] for row in main_rows if row.get("status") in ("failed", "error")}
    # Compare the IDs, not the counts. An extra retry row, for example a test from a
    # collector that failed in the main run, keeps the run red.
    return retry_exit == 0 and bool(failures) and failures == {row["nodeid"] for row in retry_rows}


def needs_process_isolation_flag(items: Sequence[str]) -> bool:
    """Suites that need --forked to isolate test execution.

    Ensures each test runs in its own subprocess, preventing crashes
    or segmentation faults from halting the entire test suite.
    """
    return any(item.startswith("distributed") for item in items)


def describe_test_timeout(args: argparse.Namespace) -> str:
    """Report the per-test timeout that ``build_pytest_argv`` injects.

    A ``--forked`` suite gets no ``--timeout``, so a number would be wrong.
    """
    if needs_process_isolation_flag(args.items):
        return "none (--forked)"
    return f"{args.test_timeout}s"


def build_pytest_argv(
    args: argparse.Namespace,
    paths: dict[str, Path],
    *,
    num_workers: int,
    extra: Sequence[str] = (),
) -> list[str]:
    """Assemble the pytest argv.

    distributed items get ``--forked`` (no per-test timeout). Everything
    else gets ``--timeout=$TEST_TIMEOUT`` (no ``--forked``). See the module
    docstring for the rationale.

    ``extra`` lets the retry pass inject ``--last-failed`` without
    duplicating the rest of the command.
    """
    argv: list[str] = [
        "pytest",
        "-n",
        str(num_workers),
        "--json-report",
        f"--json-report-file={paths['report']}",
        f"--html={paths['html']}",
        "--self-contained-html",
        "--tb=short",
        "--maxfail=0",
        "--continue-on-collection-errors",
        "-v",
    ]
    forked = args.forked if args.forked is not None else needs_process_isolation_flag(args.items)
    argv.append("--forked" if forked else f"--timeout={args.test_timeout}")
    if args.marker:
        argv.extend(["-m", args.marker])
    if args.shard_id is not None and args.num_shards is not None:
        argv.extend([f"--shard-id={args.shard_id}", f"--num-shards={args.num_shards}"])
    for ign in args.ignore:
        argv.append(f"--ignore={_resolve_item_path(ign)}")
    if args.execution_config == "hostcc":
        argv.extend(["-o", f"cache_dir={args.cache_root / 'pytest' / args.name}"])
    argv.extend(extra)
    argv.extend(_resolve_item_path(item) for item in args.items)
    return argv


# ---------------------------------------------------------------------------
# env-lock LD_PRELOAD shim
# ---------------------------------------------------------------------------
# glibc < 2.41 getenv() can walk the global environment array while
# setenv()/unsetenv() mutate it. libnrt calls getenv() during nrt_load, while
# upstream tests restore os.environ in teardown, so the race can crash a worker.
# unittest.mock.patch.dict also clears and rebuilds os.environ non-atomically;
# a compiler spawn can therefore observe a valid but incomplete environment
# without PATH. env_lock.c interposes environment readers/mutators, captures
# an immutable startup baseline, and takes a consistent current snapshot for
# each ProcessExecutor spawn. A missing PATH is filled from the baseline, while
# intentional late additions, updates, and other removals still reach children.
# Executables are resolved against that snapshot and the child working directory,
# closing both the memory-safety race and the partial-restoration race.
ENV_LOCK_SOURCE = Path(__file__).resolve().parent / "env_lock.c"


def build_env_lock_shim(build_dir: Path | None = None) -> Path:
    """Compile env_lock.c to the shared object required by upstream tests."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("env-lock shim requires a C compiler (cc or gcc)")
    if build_dir is None:
        build_dir = Path(tempfile.mkdtemp(prefix="env_lock_"))
    shim = build_dir / "env_lock.so"
    cmd = [
        cc,
        "-O2",
        "-g",
        "-fPIC",
        "-shared",
        "-o",
        str(shim),
        str(ENV_LOCK_SOURCE),
        "-lpthread",
        "-ldl",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"env-lock shim compile failed: {detail}") from exc
    print(f"env-lock shim: {shim} (preloaded into pytest)")
    return shim


def preload_env(shim: Path) -> dict[str, str]:
    """Return a subprocess environment that preloads the env-lock shim."""
    env = os.environ.copy()
    env["LD_PRELOAD"] = f"{shim} {env.get('LD_PRELOAD', '')}".strip()
    return env


# ---------------------------------------------------------------------------
# Subprocess execution
# ---------------------------------------------------------------------------
def run_with_timeout(
    cmd: list[str],
    log_path: Path,
    wall_timeout: int,
    env: dict[str, str] | None = None,
) -> tuple[int, bool]:
    """Run ``cmd``, tee output to ``log_path``, kill after ``wall_timeout`` seconds.

    Mirrors the prior ``timeout --signal=SIGINT --kill-after=300`` behavior:
    SIGINT first (lets pytest-xdist tear down workers cleanly), SIGKILL after
    a 5-minute grace period if the process hasn't exited.

    Uses ``select`` for non-blocking reads so the deadline check fires
    even when pytest produces no output for a long time (a hung test
    can silence stdout indefinitely otherwise).

    Returns (exit_code, timed_out): exit_code is from child, timed_out indicates killed here
    due to timeout. pytest installs its own SIGINT
    handler, so it absorbs our timeout signal and exits 2 (ExitCode.INTERRUPTED)
    after writing its reports. Without this timed_out signal, a wall-clock kill would
    misclassify a timeout as a usage failure.
    """
    import select

    grace_period = 300
    timed_out = False
    poll_interval = 1.0  # seconds between deadline checks when no output
    print(f"$ {shlex.join(cmd)}", flush=True)
    with open(log_path, "w") as log_file:
        # start_new_session=True puts pytest in its own process group so the
        # SIGINT we send reaches xdist controller + workers, not just the
        # immediate child.
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
            env=env,
        )
        deadline = time.monotonic() + wall_timeout
        kill_deadline: float | None = None
        assert proc.stdout is not None
        stdout_fd = proc.stdout.fileno()
        while True:
            # Wait up to poll_interval for output. select returns early when
            # data is available; otherwise the loop tick lets us check the
            # deadline regardless of how silent pytest has gone.
            ready, _, _ = select.select([stdout_fd], [], [], poll_interval)
            if ready:
                line = proc.stdout.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    log_file.flush()
                elif proc.poll() is not None:
                    # readline returned EOF and process has exited — done.
                    break
            elif proc.poll() is not None:
                # No pending output and process has exited.
                break
            now = time.monotonic()
            if kill_deadline is None and now >= deadline:
                print(
                    f"WARNING: Hit timeout after {wall_timeout}s — sending SIGINT",
                    flush=True,
                )
                timed_out = True
                _signal_group(proc.pid, signal.SIGINT)
                kill_deadline = now + grace_period
            elif kill_deadline is not None and now >= kill_deadline:
                print("WARNING: SIGINT grace expired — sending SIGKILL", flush=True)
                _signal_group(proc.pid, signal.SIGKILL)
                break
        return proc.wait(), timed_out


def _signal_group(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(os.getpgid(pid), sig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run upstream PyTorch tests on Neuron.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  run_upstream_tests.py --config internal_test_distribution_config.json --node aten-unit-tests
  run_upstream_tests.py test_ops.py
  run_upstream_tests.py --shard-id 0 --num-shards 4 test_ops.py
  run_upstream_tests.py --ignore distributed/fsdp distributed
  run_upstream_tests.py test_nn.py test_torch.py
""",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/upstream_pytorch_artifacts"))
    parser.add_argument("--total-timeout", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--ignore", action="append", default=[])
    parser.add_argument("--pytorch-fork-branch", default="main")
    parser.add_argument(
        "--soft-fail",
        action="store_true",
        help="Return 0 for an advisory suite. The distribution config controls reporting.",
    )
    parser.add_argument(
        "--download-neff-cache",
        action="store_true",
        help="Hydrate the NEFF cache from the shared S3 store to local NVMe before "
        "the run (and enable HLO-derived NEFF keying). Fail-open: an S3 error "
        "degrades to a cold local compile, never blocks the run. The S3 prefix is "
        "scoped per job, derived from the run's items + shard.",
    )
    parser.add_argument(
        "--refresh-neff-cache",
        action="store_true",
        help="After the run, upload the local NEFF cache back to the shared store. "
        "Only effective with --download-neff-cache AND on the main branch. Set by "
        "main Nightly and main Dependency Guard. PR and Merge Queue runs leave it off.",
    )
    parser.add_argument(
        "--config",
        default="internal_test_distribution_config.json",
        help="The distribution config in tests/pytorch_tests_native that --node reads.",
    )
    parser.add_argument(
        "--node",
        help="Run the config entries that have this node id, one after the other.",
    )
    parser.add_argument("items", nargs="*")
    parser.set_defaults(forked=None, marker=None, env={}, allow_empty=False)
    parser.add_argument("--execution-config", choices=tuple(EXECUTION_CONFIG_FLAGS))
    args = parser.parse_args(argv)
    if bool(args.node) == bool(args.items):
        parser.error("Give the test items or --node, but not both.")

    # Env vars override the defaults — preserved from the bash script for
    # GitHub Actions and CI runner workflow compatibility.
    args.num_workers = int(os.environ.get("NUM_WORKERS", DEFAULT_NUM_WORKERS))
    args.num_workers_retry = int(os.environ.get("NUM_WORKERS_RETRY", DEFAULT_NUM_WORKERS_RETRY))
    args.test_timeout = int(os.environ.get("TEST_TIMEOUT", DEFAULT_TEST_TIMEOUT))
    args.class_timeout = int(os.environ.get("CLASS_TIMEOUT", DEFAULT_CLASS_TIMEOUT))
    args.retry_timeout = int(os.environ.get("RETRY_TIMEOUT", DEFAULT_RETRY_TIMEOUT))

    if args.total_timeout is not None:
        # --total-timeout encodes the post-processing buffer math the env
        # var doesn't, so it wins when both are set.
        args.class_timeout = args.total_timeout - POST_PROCESSING_BUFFER

    return args


# ---------------------------------------------------------------------------
# Top-level orchestration helpers (named functions, not inline subprocesses)
# ---------------------------------------------------------------------------
def resolve_execution_config(args: argparse.Namespace) -> None:
    """Resolve flags before report names and cache keys. Explicit mode takes precedence."""
    args.env = dict(args.env)
    if args.execution_config is not None:
        streams, host_cc = EXECUTION_CONFIG_FLAGS[args.execution_config]
        args.env["TORCH_NEURONX_ENABLE_STREAMS"] = streams
        args.env["TORCH_NEURONX_ENABLE_HOST_CC"] = host_cc
    elif (
        args.env.get("TORCH_NEURONX_ENABLE_HOST_CC", os.environ.get("TORCH_NEURONX_ENABLE_HOST_CC"))
        == "1"
    ):
        args.execution_config = "hostcc"


def node_runs(args: argparse.Namespace) -> list[argparse.Namespace]:
    """Return one pytest run for each config entry of ``args.node``.

    An entry can set ``forked``, ``env`` (a None value unsets the variable), and
    ``isolated_pass``. ``isolated_pass`` runs the tests marked needs_process_isolation
    in a second, forked run. See "Process isolation" in docs/AI-testing.md.
    """
    from distribution_config import expand_distribution_config

    with open(CONFIG_DIR / args.config) as f:
        entries = expand_distribution_config(json.load(f))
    entries = [entry for entry in entries if entry.get("node") == args.node]
    if not entries:
        raise SystemExit(f"Node {args.node!r} is not in {args.config}. Use a node id from it.")
    runs: list[argparse.Namespace] = []
    for entry in entries:
        run = argparse.Namespace(**vars(args))
        run.items = entry["items"]
        run.ignore = entry["ignore"]
        run.shard_id = entry["shard_id"]
        run.num_shards = entry["num_shards"]
        run.forked = entry.get("forked")
        run.marker = entry.get("marker")
        run.env = entry.get("env", {})
        run.execution_config = args.execution_config or entry.get("execution_config")
        resolve_execution_config(run)
        if entry["num_workers"] is not None:
            run.num_workers = entry["num_workers"]
        run.name = derive_safe_name(run.items, run.shard_id, run.execution_config)
        if any(r.name == run.name for r in runs):
            run.name += f"_{len(runs)}"
        runs.append(run)
        if entry.get("isolated_pass"):
            run.forked = False
            run.marker = "not needs_process_isolation"
            isolated = argparse.Namespace(**vars(run))
            isolated.forked = True
            isolated.marker = "needs_process_isolation"
            isolated.num_workers = ISOLATED_NUM_WORKERS
            isolated.name += "_isolated"
            isolated.allow_empty = True
            runs.append(isolated)
    return runs


def clone_upstream_tests(branch: str) -> None:
    """Clone upstream PyTorch tests at the given branch. Non-fatal on failure.

    If tests are already baked into the Docker image (test/ directory exists),
    skip the clone entirely.
    """
    test_dir = Path("tests/pytorch_tests_native/test")
    if test_dir.exists() and any(test_dir.iterdir()):
        print(f"Upstream tests already present at {test_dir}, skipping clone")
        return

    try:
        subprocess.run(
            [
                sys.executable,
                "tests/pytorch_tests_native/clone_device_agnostic_tests.py",
                "--pytorch-fork-branch",
                branch,
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        print(f"Cloning branch {branch} failed (non-fatal)")


def generate_hud_results(output_dir: Path) -> None:
    """Run generate_hud.py to emit benchmark NDJSON. Non-fatal on failure."""
    print("\n=== Generating HUD benchmark results ===")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(WORKSPACE_ROOT / "tests"), env.get("PYTHONPATH", "")])
    try:
        subprocess.run(
            [
                sys.executable,
                "tests/utils/generate_hud.py",
                "Neuron PyTorch Upstream tests",
                str(output_dir / "test_results_*.json"),
                str(output_dir),
            ],
            env=env,
            check=True,
        )
    except subprocess.CalledProcessError:
        print("WARNING: HUD generation failed (non-fatal)")


def convert_pytest_reports_to_csv(output_dir: Path) -> None:
    """Run convert_reports.py to emit per-class CSVs. Non-fatal on failure."""
    print("\n=== Converting JSON reports to per-class CSVs ===")
    try:
        subprocess.run(
            [
                sys.executable,
                "tests/pytorch_tests_native/runner/convert_reports.py",
                str(output_dir),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        print("WARNING: CSV conversion failed (non-fatal)")


def print_run_summary(args: argparse.Namespace) -> None:
    """Print the run-config banner shown at the top of every invocation."""
    if args.total_timeout is not None:
        print(
            f"Auto-calculated CLASS_TIMEOUT: {args.class_timeout}s "
            f"(total: {args.total_timeout}s, buffer: {POST_PROCESSING_BUFFER}s)"
        )
    print("=== PyTorch Test Runner ===")
    print(f"Items to run: {args.node or ' '.join(args.items)}")
    print(f"Workers: {args.num_workers}")
    print(f"Item timeout: {args.class_timeout}s, Test timeout: {describe_test_timeout(args)}")
    print(f"Output: {args.output_dir}")
    if args.shard_id is not None and args.num_shards is not None:
        print(f"Sharding: shard {args.shard_id} of {args.num_shards}")
    print("=================================")


def print_retry_header(args: argparse.Namespace, rpaths: dict[str, Path]) -> None:
    """Print the retry-pass banner.

    Name both timeouts. A bare "timeout" is ambiguous, and the per-test ceiling
    is the one that fails a slow test.
    """
    print(f"\n=== Retrying failed tests (single pass, {args.num_workers_retry} workers) ===")
    print(f"Pass budget: {args.retry_timeout}s, Test timeout: {describe_test_timeout(args)}")
    print("Retry reports:")
    print(f"  json: {rpaths['report']}")
    print(f"  html: {rpaths['html']}")
    print(f"  log:  {rpaths['log']}")


def print_completion_summary(items: Sequence[str], exit_code: int) -> None:
    """Print the bottom-of-run summary block."""
    total = len(items)
    failed = 0 if exit_code == 0 else 1
    print()
    print("=== All Items Complete ===")
    print(f"Total: {total}, Failed: {failed}")
    print("Status: SUCCESS" if failed == 0 else f"Status: {failed}/{total} items had failures")


# ---------------------------------------------------------------------------
# Top-level orchestration (linear, mirroring the bash script)
# ---------------------------------------------------------------------------
def run_items(args: argparse.Namespace, shim: Path) -> int:
    """Run one pytest pass over ``args.items``, retry its failures, and write its summary."""
    # A test can delete the output dir. Thus make it again before each run.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pytest_env = preload_env(shim)
    for name, value in args.env.items():
        if value is None:
            pytest_env.pop(name, None)
        else:
            pytest_env[name] = value

    if args.execution_config == "hostcc":
        for variable, directory in CACHE_ENV_DIRS.items():
            pytest_env[variable] = str(args.cache_root / directory)

    paths = derive_report_paths(args.output_dir, args.name)
    print(f"=== Running: {' '.join(args.items)} ===")
    main_cmd = build_pytest_argv(args, paths, num_workers=args.num_workers)
    exit_code, timed_out = run_with_timeout(
        main_cmd, paths["log"], args.class_timeout, env=pytest_env
    )

    if timed_out or exit_code in TIMEOUT_EXIT_CODES:
        print(f"WARNING: Hit timeout after {args.class_timeout}s (exit code: {exit_code})")
    if exit_code == NO_TESTS_COLLECTED and args.allow_empty:
        print("=== No tests selected ===")
        return 0

    # Single retry pass for failed tests — mirrors the bash retry block.
    # See the bash comment block for the worker-crash flakiness rationale.
    if not timed_out and should_retry(exit_code):
        rpaths = retry_paths(paths)
        print_retry_header(args, rpaths)
        with tempfile.TemporaryDirectory(prefix="retry_cache_") as retry_cache:
            # A run with 0 or 1 workers needs all of the devices, so the retry uses no more workers.
            retry_cmd = build_pytest_argv(
                args,
                rpaths,
                num_workers=min(args.num_workers_retry, args.num_workers),
                extra=retry_selection_args(paths["report"], Path(retry_cache)),
            )
            retry_exit, _ = run_with_timeout(
                retry_cmd, rpaths["log"], args.retry_timeout, env=pytest_env
            )
        if retry_fully_cleared(paths["report"], rpaths["report"], retry_exit):
            print(
                "\n=== Retry SUCCESS: all previously-failing tests re-ran and passed on retry ==="
            )
            exit_code = 0
        else:
            print(
                f"\n=== Retry incomplete: some tests still failing (retry exit: "
                f"{retry_exit}). Also check the aggregator summary for all failing tests ==="
            )

    print_completion_summary(args.items, exit_code)

    # Per-node GitHub Actions step summary. If the retry pass produced a
    # report file, pass it so the markdown reflects post-retry final state.
    # Lazy import so the runner stays importable when convert_reports'
    # dependencies aren't on path.
    from step_summary import write_node_step_summary

    retry_report = retry_paths(paths)["report"]
    write_node_step_summary(
        args.items,
        paths["report"],
        retry_report if retry_report.exists() else None,
        output_dir=args.output_dir,
    )
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="upstream-collective-overlap-") as cache_root:
        args.cache_root = Path(cache_root)
        return run(args)


def run(args: argparse.Namespace) -> int:
    """Keep mode-specific caches until report generation and cache upload finish."""
    # Chdir to the workspace root before any file ops. Every relative path
    # below (args.output_dir, --json-report-file, pytest test targets,
    # generate_hud.py, convert_reports.py) depends on it. The bash script
    # did `cd "$BASE_PATH"`; this is the Python equivalent.
    os.chdir(WORKSPACE_ROOT)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "step_summary.md").unlink(missing_ok=True)
    os.environ.setdefault("TEST_RUN_TIMESTAMP", time.strftime("%Y%m%d_%H%M%S"))

    if args.node:
        runs = node_runs(args)
    else:
        resolve_execution_config(args)
        args.name = derive_safe_name(args.items, args.shard_id, args.execution_config)
        runs = [args]
    if not all(_is_repo_path(item) for run in runs for item in run.items):
        clone_upstream_tests(args.pytorch_fork_branch)
    print_run_summary(args)

    # Persistent NEFF cache: hydrate from the shared S3 store to local NVMe before
    # any compile happens, so the run reads warm entries instead of recompiling.
    # hydrate() sets the cache env vars for the pytest children below. Fail-open:
    # a miss or S3 error just means a cold compile. The job name (the node id, or
    # the same stem as the report artifacts) scopes the S3 prefix, unique per
    # matrix node across the full suite (not just the smoke set).
    caches = {}
    if args.download_neff_cache:
        # Late import: sibling runner module, resolved via the runner dir on
        # sys.path at runtime (mirrors step_summary / job_metadata below).
        from persistent_cache import PersistentNeffCache

        for run in runs:
            hostcc = run.execution_config == "hostcc"
            if hostcc in caches:
                continue
            cache_name = (args.node or run.name).removesuffix(OVERLAP_SUFFIX)
            if hostcc:
                cache_name += OVERLAP_SUFFIX
            cache = PersistentNeffCache(cache_name)
            if hostcc:
                cache.neff_dir = str(
                    args.cache_root / CACHE_ENV_DIRS["TORCH_NEURONX_NEFF_CACHE_DIR"]
                )
            cache.hydrate()
            caches[hostcc] = cache

    # Build the env-lock LD_PRELOAD shim once; each pass preloads it. See the
    # "env-lock LD_PRELOAD shim" section.
    shim = build_env_lock_shim()
    exit_code = 0
    for run in runs:
        exit_code = run_items(run, shim) or exit_code

    # Post-process: HUD NDJSON + per-class CSVs. All non-fatal so a failure in a
    # post-processing step doesn't mask the real test exit code.
    if not args.node:
        generate_hud_results(args.output_dir)
    convert_pytest_reports_to_csv(args.output_dir)

    # Capture the environment versions this node ran against (torch, neuronx-cc,
    # dkms, collectives, runtime-lib, ...) into a sidecar the aggregator folds
    # into the job_metadata table. This is the only place these packages are
    # installed (the aggregator runs on a plain runner). Non-fatal: a probe
    # failure must never mask the real test exit code.
    try:
        from job_metadata import write_versions_sidecar

        write_versions_sidecar(args.output_dir, node_label=os.environ.get("NODE_LABEL"))
    except Exception as exc:
        print(f"WARNING: version sidecar capture failed (non-fatal): {exc}")

    # Persistent cache: on --refresh-neff-cache, upload newly-compiled NEFFs back
    # to S3 (upload() further restricts this to the main branch), then drop the
    # cache_metrics file the aggregator collects. Non-fatal.
    for hostcc, cache in caches.items():
        if args.refresh_neff_cache:
            cache.upload()
        metrics_dir = args.output_dir
        if len(caches) > 1:
            metrics_dir /= "hostcc" if hostcc else "default"
        cache.write_metrics(metrics_dir)

    if args.soft_fail and exit_code != 0:
        print(
            f"\n=== SOFT-FAIL suite: results captured/uploaded; overriding exit "
            f"{exit_code} -> 0 so this advisory suite does not block CI. ==="
        )
    return _final_exit_code(exit_code, args.soft_fail)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Shared runner for the vertical ATen op suites (gate, coverage, perf, dispatch).

One entry point drives every mode, so the workflow calls this script instead of
building a long pytest command inline. The caller picks the mode, the suite,
and, for the record modes, the shape budget.

Modes:
  gate     - merge-queue signal. Runs the selected suites (fused for both) non-forked
             at one shape per op, asserts each op, retries the failed ops once, and
             returns a non-zero exit on a real regression to block the merge. It
             also fails if the main pass skips too many tests. An outer
             wall-clock guard fails the gate instead of running to the runner cap.
  coverage - nightly signal. Runs each suite ``--forked`` so a native crash stays
             in one op's process. Writes dashboard CSVs. Judges the case records
             against the same correctness baseline as the gate, and returns a
             non-zero exit on a new failure or a fixed baseline case.
  perf     - record-only. Runs the eager suite non-forked for stable timing and
             the compile suite ``--forked``. Always exits 0.
  dispatch - record-only. Runs the per-op dispatch-latency suite on one worker
             with async launches, so the timed span holds host time only. Writes
             the dispatch CSV. Eager only. Returns the pytest exit code; a failed
             case means a lost row.

Suites: eager, compile, or both (default both). CI runs one suite on each node
in parallel. The gate checks each suite on its own node. A local run keeps the
default and checks both.

Usage:
  python testing/vertical/run_vertical.py --mode gate --csv-dir outputs/vertical_coverage
  python testing/vertical/run_vertical.py --mode coverage --max-shapes-per-op 6 --write-baseline
  python testing/vertical/run_vertical.py --mode coverage --max-shapes-per-op 6 --num-workers 64
  python testing/vertical/run_vertical.py --mode dispatch --suite eager \\
      --csv-dir outputs/vertical_dispatch
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import correctness_gate

EAGER_SUITE = "tests/vertical/test_target_ops_coverage.py"
COMPILE_SUITE = "tests/vertical/test_target_ops_compile_coverage.py"
DISPATCH_SUITE = "tests/vertical/test_dispatch_latency.py"
SUITE_FILES = {
    "eager": [EAGER_SUITE],
    "compile": [COMPILE_SUITE],
    "both": [EAGER_SUITE, COMPILE_SUITE],
}

# Gate: one shape per op by design - a fast, deterministic merge signal. It runs one
# worker per logical NeuronCore (--num-workers): 64 on trn2, fewer on a smaller host.
GATE_SHAPES_PER_OP = "1"
GATE_WORKERS = "64"
# Per-op signal backstop for the non-forked runs (gate, eager perf). It bounds a
# hang in the exec loop or the correctness oracle, which nothing else caps. A
# --forked run cannot use it: the alarm fires in the parent during proc.join and
# raises a pytest INTERNALERROR, so a forked run uses an outer wall-clock guard.
PER_OP_TIMEOUT = "720"
# Eager perf runs at a lower worker count for stable per-op timing.
PERF_EAGER_WORKERS = "16"
# Dispatch latency is host time at microsecond scale. Parallel workers competing
# for the host add noise to it, so the sweep runs on one worker.
DISPATCH_WORKERS = "1"
# The full sweep took 23.5 minutes on trn2 (11/06). One hour bounds a hang without
# cutting off a slow but healthy run.
DISPATCH_WALL_CLOCK_SECONDS = 3600

# Outer wall-clock guards. The gate guard covers both gate passes. The record
# guard bounds one forked suite run. Both kill the whole xdist tree, so a hang
# outside a test cannot run to the multi-hour runner cap. Each node runs one suite.
# Measured gate runs on trn2 (10/23) take about 17 minutes for eager and about 30
# minutes for compile. 5400s (1.5h) leaves room for the retry pass and for the
# correctness check that a later change adds.
GATE_WALL_CLOCK_SECONDS = 5400
RECORD_WALL_CLOCK_SECONDS = 9000

# pytest exit code for "tests failed with a complete cache". Only this code is
# safe to funnel into a --last-failed retry.
PYTEST_TESTS_FAILED = 1
# pytest exit code for "no tests collected".
PYTEST_NO_TESTS = 5
# Exit code the gate returns when a wall-clock guard fires. Matches GNU timeout.
GATE_TIMEOUT_EXIT = 124
# Exit code the gate returns when its own check fails, not a pytest result.
GATE_CHECK_FAILED_EXIT = 1

# The gate fails if the main pass skips more than this fraction of its tests. A
# healthy main pass skips about 2.6% (eager) and 5.7% (compile) of its tests (no
# sample, known hang). A bad device can skip most ops and leave every test green,
# so a high skip rate means "not tested".
MAX_SKIP_FRACTION = 0.10
# Main-pass JUnit report, next to the CSVs. The skip check reads it.
GATE_JUNIT_FILE = "gate_main_junit.xml"
# Correctness case records, next to the CSVs. The op suites write them.
CASES_SUBDIR = "correctness_cases"


def _run(cmd: list[str], timeout: float | None, env: dict | None = None) -> int:
    """Run a pytest command, killing the whole process group on a timeout.

    Return the child exit code, or GATE_TIMEOUT_EXIT if the guard fired. The run
    starts in a new process group so the guard kills the whole xdist tree, not
    only the pytest controller.
    """
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(
            f"::error::A vertical suite run exceeded its {timeout:.0f}s wall-clock "
            "limit. A hang stalled the run. Kill the run.",
            flush=True,
        )
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()
        return GATE_TIMEOUT_EXIT


# --- gate -----------------------------------------------------------------

GATE_OPTS = [
    "--max-shapes-per-op",
    GATE_SHAPES_PER_OP,
    f"--timeout={PER_OP_TIMEOUT}",
    "--timeout-method=signal",
]


def _gate_pytest(
    suite: str, workers: str, report_flags: list[str], extra: list[str], timeout: float
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *SUITE_FILES[suite],
        *GATE_OPTS,
        "-n",
        workers,
        *report_flags,
        *extra,
    ]
    return _run(cmd, timeout)


def should_retry(main_exit: int) -> bool:
    """Retry only on a clean per-test failure (pytest exit 1).

    A timeout or an internal, usage, or collection error leaves the
    --last-failed cache incomplete, so a retry replays nothing useful.
    """
    return main_exit == PYTEST_TESTS_FAILED


def resolve_exit(retry_exit: int) -> int:
    """A retry that collects no test (exit 5) means every main-pass failure was
    flaky and cleared, so treat it as a pass."""
    return 0 if retry_exit == PYTEST_NO_TESTS else retry_exit


def count_outcomes(junit_xml: str) -> dict[str, int]:
    """Count the passed, failed, xfailed, and skipped tests in a JUnit XML report.

    pytest writes an xfail as ``<skipped type="pytest.xfail">``, so the type
    attribute tells an xfail from a real skip.
    """
    counts = {"passed": 0, "failed": 0, "xfailed": 0, "skipped": 0}
    for case in ET.fromstring(junit_xml).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            counts["failed"] += 1
        elif (skipped := case.find("skipped")) is not None:
            counts["xfailed" if skipped.get("type") == "pytest.xfail" else "skipped"] += 1
        else:
            counts["passed"] += 1
    return counts


def too_many_skips(counts: dict[str, int], max_fraction: float = MAX_SKIP_FRACTION) -> bool:
    """True if the skipped fraction is above ``max_fraction``. An empty report tested nothing."""
    total = sum(counts.values())
    return total == 0 or counts["skipped"] / total > max_fraction


def check_skip_rate(junit_path: Path) -> bool:
    """Print the main-pass counts. Return False if the gate must fail on skips."""
    try:
        counts = count_outcomes(junit_path.read_text())
    except (OSError, ET.ParseError) as e:
        print(
            f"::error::The gate cannot read the main-pass report {junit_path}: {e}. Fail the gate."
        )
        return False
    total = sum(counts.values())
    skip_fraction = counts["skipped"] / total if total else 0.0
    print(
        f"::notice::Gate main pass: {total - counts['skipped']} tested "
        f"({counts['passed']} passed, {counts['failed']} failed, {counts['xfailed']} xfailed), "
        f"{counts['skipped']} skipped ({skip_fraction:.1%}) of {total} tests."
    )
    if too_many_skips(counts):
        print(
            f"::error::The main pass skipped {skip_fraction:.1%} of {total} tests. The limit is "
            f"{MAX_SKIP_FRACTION:.0%}, so too many ops were not tested. Examine the skip reasons "
            "and the device state."
        )
        return False
    return True


def _use_cases_dir(csv_dir: str) -> Path:
    """Point the op suites at an empty case-record directory next to the CSVs."""
    cases = Path(csv_dir) / CASES_SUBDIR
    os.environ[correctness_gate.CASES_DIR_ENV] = str(cases)
    correctness_gate.clear_records(cases)
    return cases


def report_correctness(cases: Path, *, record: bool) -> list[str]:
    """Print the correctness counts. A record mode also lists each unmatched entry.

    Return the gate failures of all the cases. In gate mode the op suites already fail
    each judged case, so the caller ignores the list.
    """
    records = correctness_gate.load_records(cases)
    groups = correctness_gate.load_baseline()
    n = correctness_gate.summarize(records, groups)
    unmatched = correctness_gate.find_unmatched(groups, records)
    print(
        f"::notice::Correctness: {n['judged']} judged of {n['cases']} cases. {n['passed']} "
        f"passed, {n['failed']} failed ({n['known']} in the baseline, {n['new']} new). "
        f"{n['fixed']} fixed (they pass, but a baseline entry lists them). "
        f"{len(unmatched)} baseline entries matched no judged case."
    )
    failures, _ = correctness_gate.judge(records, groups)
    if not record:
        return failures
    for reason, (op, path, dtype, shape) in unmatched:
        print(
            f"::notice::The baseline entry {op} [{path}, {dtype}] ({shape}) matched no judged "
            f"case. The run did not test the shape. Its reason: {reason}"
        )
    return failures


def write_candidate(cases: Path, csv_dir: str) -> Path:
    """Write a candidate baseline file from the failing cases, next to the CSVs."""
    text = correctness_gate.render_candidate(
        correctness_gate.BASELINE_FILE.read_text(),
        correctness_gate.load_baseline(),
        correctness_gate.load_records(cases),
    )
    path = Path(csv_dir) / correctness_gate.CANDIDATE_FILE
    path.write_text(text)
    print(
        f"::notice::Wrote the candidate baseline {path}. Find the root cause of each "
        f"{correctness_gate.UNTRIAGED} group, then copy the file to "
        f"{correctness_gate.BASELINE_FILE.name}."
    )
    return path


def run_gate(
    csv_dir: str, suite: str = "both", write_baseline: bool = False, workers: str = GATE_WORKERS
) -> int:
    """Run the gate passes on ``suite``, then report the correctness counts."""
    cases = _use_cases_dir(csv_dir)
    rc = _run_gate_passes(csv_dir, suite, workers)
    # An incomplete run has no record for some cases, so its counts are not complete.
    if rc not in (0, PYTEST_TESTS_FAILED):
        return rc
    if write_baseline:
        write_candidate(cases, csv_dir)
    report_correctness(cases, record=False)
    return rc


def _run_gate_passes(csv_dir: str, suite: str, workers: str) -> int:
    """Run the gate on ``suite``: one main pass, then a retry of the failed ops."""
    os.environ["NEURON_COVERAGE_GATE"] = "1"
    os.environ["NEURON_COVERAGE_CSV_DIR"] = csv_dir

    # One wall-clock budget covers both passes. Each pass gets the time left.
    deadline = time.monotonic() + GATE_WALL_CLOCK_SECONDS

    junit_path = Path(csv_dir) / GATE_JUNIT_FILE
    main_exit = _gate_pytest(
        suite, workers, ["--tb=no", "-q", f"--junitxml={junit_path}"], [], GATE_WALL_CLOCK_SECONDS
    )
    # Only a complete main pass has a full report. Any other exit fails below.
    if main_exit in (0, PYTEST_TESTS_FAILED) and not check_skip_rate(junit_path):
        return GATE_CHECK_FAILED_EXIT
    if main_exit == 0:
        print("Main pass clean: no regression, no retry.")
        return 0
    if not should_retry(main_exit):
        print(
            f"::error::Main pass exited {main_exit} (not a clean test failure). "
            "The run did not complete. Fail the gate."
        )
        return main_exit

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        print("::error::The gate ran out of wall-clock time before the retry. Fail the gate.")
        return GATE_TIMEOUT_EXIT
    print("Main pass reported test failures. Retry the failed ops once.")
    retry_exit = _gate_pytest(
        suite,
        workers,
        ["--tb=short", "-rf"],
        ["--last-failed", "--last-failed-no-failures=none"],
        remaining,
    )
    if retry_exit == PYTEST_NO_TESTS:
        print("Retry collected no test to re-run. Treat as pass.")
    return resolve_exit(retry_exit)


# --- record (coverage / perf) ---------------------------------------------


def _run_record_suite(
    suite_file: str,
    *,
    csv_dir: str,
    max_shapes: str,
    forked: bool,
    workers: str,
    signal_timeout: bool,
    hard_abort: bool,
    wall_clock: float | None,
    perf_timing: bool,
) -> int:
    run_env = dict(os.environ)
    run_env["NEURON_COVERAGE_CSV_DIR"] = csv_dir
    if hard_abort:
        # compile_time_limit ends a child that ignores SIGALRM. Safe only with
        # --forked, where each test owns its process.
        run_env["NEURON_COMPILE_HARD_ABORT"] = "1"
    cmd = [sys.executable, "-m", "pytest", suite_file]
    if perf_timing:
        cmd.append("--perf-timing")
    cmd += ["--max-shapes-per-op", max_shapes, "-n", workers]
    if forked:
        cmd.append("--forked")
    if signal_timeout:
        cmd += [f"--timeout={PER_OP_TIMEOUT}", "--timeout-method=signal"]
    cmd += ["--tb=no", "-q"]
    return _run(cmd, wall_clock, env=run_env)


def run_record(
    mode: str, suite: str, csv_dir: str, max_shapes: str, workers: str, write_baseline: bool = False
) -> int:
    """Run the record modes. Return non-zero if coverage mode finds a correctness failure.

    The suite exit codes do not change the result. Perf mode always returns 0.
    """
    perf = mode == "perf"
    run_eager = suite in ("eager", "both")
    run_compile = suite in ("compile", "both")
    cases = _use_cases_dir(csv_dir)

    if run_eager:
        if perf:
            # Non-forked for stable timing; the eager suite keeps a live Neuron
            # runtime, so it cannot fork.
            _run_record_suite(
                EAGER_SUITE,
                csv_dir=csv_dir,
                max_shapes=max_shapes,
                forked=False,
                workers=PERF_EAGER_WORKERS,
                signal_timeout=True,
                hard_abort=False,
                wall_clock=None,
                perf_timing=True,
            )
        else:
            _run_record_suite(
                EAGER_SUITE,
                csv_dir=csv_dir,
                max_shapes=max_shapes,
                forked=True,
                workers=workers,
                signal_timeout=False,
                hard_abort=True,
                wall_clock=RECORD_WALL_CLOCK_SECONDS,
                perf_timing=False,
            )
    if run_compile:
        # The compile suite has no live runtime, so it always forks for a clean
        # neuronx-cc teardown per op.
        _run_record_suite(
            COMPILE_SUITE,
            csv_dir=csv_dir,
            max_shapes=max_shapes,
            forked=True,
            workers=workers,
            signal_timeout=False,
            hard_abort=True,
            wall_clock=RECORD_WALL_CLOCK_SECONDS,
            perf_timing=perf,
        )
    if write_baseline:
        write_candidate(cases, csv_dir)
    failures = report_correctness(cases, record=True)
    if perf or not failures:
        return 0
    for failure in failures:
        print(f"::error::{failure}")
    return GATE_CHECK_FAILED_EXIT


# --- dispatch -------------------------------------------------------------


def run_dispatch(csv_dir: str) -> int:
    """Run the dispatch-latency sweep and return the pytest exit code.

    NEURON_LAUNCH_BLOCKING=1 would put the device wait inside the timed span, so the
    child gets 0. The suite fixture fails every case if it sees 1. A slow op is data,
    not a failure, so a failed case means its row was lost. The workflow runs this
    with continue-on-error, so a failure shows red without blocking the caller.
    """
    run_env = dict(os.environ)
    run_env["NEURON_COVERAGE_CSV_DIR"] = csv_dir
    run_env["NEURON_LAUNCH_BLOCKING"] = "0"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        DISPATCH_SUITE,
        "-n",
        DISPATCH_WORKERS,
        f"--timeout={PER_OP_TIMEOUT}",
        "--timeout-method=signal",
        "--tb=short",
        "-q",
    ]
    rc = _run(cmd, DISPATCH_WALL_CLOCK_SECONDS, env=run_env)
    if rc != 0:
        print(f"::warning::The dispatch sweep exited {rc}. Its CSV may be missing or partial.")
    return rc


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["gate", "coverage", "perf", "dispatch"])
    parser.add_argument(
        "--suite",
        default="both",
        choices=["eager", "compile", "both"],
        help="Suite to run. CI runs one suite on each node. Use both to run the two suites.",
    )
    parser.add_argument("--csv-dir", default="outputs/vertical_coverage")
    parser.add_argument("--max-shapes-per-op", default="6")
    parser.add_argument("--num-workers", default="64")
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help=(
            "Gate or coverage mode. Write a candidate correctness baseline from the failing "
            f"cases to {correctness_gate.CANDIDATE_FILE} in --csv-dir."
        ),
    )
    args = parser.parse_args(argv[1:])
    if args.write_baseline and args.mode in ("perf", "dispatch"):
        parser.error("--write-baseline needs --mode gate or --mode coverage.")
    if args.mode == "dispatch" and args.suite == "compile":
        parser.error("--mode dispatch times eager dispatch. Pass --suite eager.")
    # The baseline keys come from cache-key shapes. The pytest child reads this flag.
    os.environ.setdefault("NEURON_CACHE_KEY_SHAPES", "1")

    if args.mode == "gate":
        return run_gate(
            args.csv_dir, args.suite, write_baseline=args.write_baseline, workers=args.num_workers
        )
    if args.mode == "dispatch":
        return run_dispatch(args.csv_dir)
    return run_record(
        args.mode,
        args.suite,
        args.csv_dir,
        args.max_shapes_per_op,
        args.num_workers,
        write_baseline=args.write_baseline,
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

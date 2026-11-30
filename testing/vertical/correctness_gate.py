"""Case keys, baseline matching, and gate decisions for the vertical correctness check.

Pure Python with no torch import, so the runner and the unit tests can use it on
any host. The op suites write one record for each case that they run. The gate
judges each record against the baseline in tests/vertical/correctness_baseline.py.

A case key is ``(op, path, dtype, shape)``:
  - ``op``    - the op with its overload, for example ``aten::add.Tensor``.
  - ``path``  - ``eager`` or ``compile``.
  - ``dtype`` - the dtype of the first tensor input, or ``none``.
  - ``shape`` - the shape signature of the sample (see ``shape_signature``).

A baseline entry has the same four fields. Each field can use ``*`` as a wildcard.
No other character is special, so ``[`` and ``]`` in a shape match literally.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from numbers import Number
from pathlib import Path

PATHS = ("eager", "compile")

# The op suites write case records to this directory. The runner sets it next to
# the CSVs, so the records ship with the test results.
CASES_DIR_ENV = "NEURON_CORRECTNESS_CASES_DIR"

BASELINE_FILE = (
    Path(__file__).resolve().parents[2] / "tests" / "vertical" / "correctness_baseline.py"
)
# The candidate file keeps the baseline header and replaces the text from this marker on.
BASELINE_MARKER = "BASELINE_GROUPS: list[Group] = "
CANDIDATE_FILE = "correctness_baseline_candidate.py"
UNTRIAGED = "[untriaged]"

# A baselined case that passes is fixed only if its error is at most this fraction of
# its budget. A case near its budget can pass or fail after a small compiler change, so
# it keeps its entry.
FIXED_MARGIN = 0.5

_FIELDS = ("op", "path", "dtype", "shape")


def cases_dir() -> Path:
    root = os.environ.get("NEURON_COVERAGE_METRICS_DIR", tempfile.gettempdir())
    default = Path(root) / "correctness_cases"
    return Path(os.environ.get(CASES_DIR_ENV, default))


def load_baseline() -> list:
    """Import BASELINE_GROUPS. The op suites import the same module by name."""
    baseline_dir = str(BASELINE_FILE.parent)
    if baseline_dir not in sys.path:
        sys.path.insert(0, baseline_dir)
    import correctness_baseline

    return correctness_baseline.BASELINE_GROUPS


# --- case keys --------------------------------------------------------------


def _is_tensor(x) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and callable(getattr(x, "stride", None))


def _dtype_name(dtype) -> str:
    text = str(dtype)
    return text[len("torch.") :] if text.startswith("torch.") else text


def _canon(x) -> str:
    """Canonical text for one sample argument. It must not change from run to run."""
    if _is_tensor(x):
        text = f"{_dtype_name(x.dtype)}[{','.join(str(int(d)) for d in x.shape)}]"
        # A stride is part of the case only when it is not the default layout, for
        # example a broadcast index with a zero stride.
        if not x.is_contiguous():
            text += f"@({','.join(str(int(s)) for s in x.stride())})"
        return text
    if isinstance(x, list):
        return "[" + ",".join(map(_canon, x)) + "]"
    if isinstance(x, tuple):
        return "(" + ",".join(map(_canon, x)) + ")"
    if isinstance(x, dict):
        return "{" + ",".join(f"{k}:{_canon(x[k])}" for k in sorted(x)) + "}"
    if isinstance(x, str):
        return repr(x)
    if x is None or isinstance(x, Number):
        return repr(x)
    if str(x).startswith("torch."):
        return str(x)[len("torch.") :]
    # Other objects (for example a generator) have an address in their repr.
    return f"<{type(x).__name__}>"


def shape_signature(positional, kwargs) -> str:
    """Shape signature of a sample: the positional args, then the kwargs by name.

    A tensor gives its dtype and shape, and its stride if it is not contiguous. An
    empty tensor gets a key too, for example ``float32[0,8]``.
    """
    parts = [_canon(a) for a in positional]
    parts += [f"{k}={_canon(kwargs[k])}" for k in sorted(kwargs)]
    return ", ".join(parts)


def case_dtype(positional) -> str:
    for a in positional:
        items = a if isinstance(a, Sequence) and not isinstance(a, str) else (a,)
        for x in items:
            if _is_tensor(x):
                return _dtype_name(x.dtype)
    return "none"


def build_records(op: str, path: str, per_shape: list[dict], *, op_judged: bool) -> list[dict]:
    """One record for each sample of an op.

    A case is judged only if the gate expects the op to work (``op_judged``), the
    sample ran on Neuron, and the check gave a pass or a fail.
    """
    records = []
    for r in per_shape:
        correctness = r.get("correctness", "")
        records.append(
            {
                "op": op,
                "path": path,
                "dtype": r.get("case_dtype", "none"),
                "shape": r.get("case_shape", ""),
                "status": r.get("status", ""),
                "correctness": correctness,
                "judged": op_judged
                and r.get("status") in ("runs_on_neuron", "supported")
                and correctness in ("pass", "fail"),
                "metric": r.get("correctness_metric", ""),
                "error": r.get("correctness_error"),
                "budget": r.get("correctness_budget"),
                "cpu_error": r.get("correctness_cpu_error"),
                "detail": r.get("correctness_detail", ""),
            }
        )
    return records


def case_key(record: dict) -> tuple[str, str, str, str]:
    return tuple(record[f] for f in _FIELDS)


# --- matching ---------------------------------------------------------------


def _glob(pattern: str, value: str) -> bool:
    regex = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.fullmatch(regex, value) is not None


def entry_matches(entry: tuple, key: tuple) -> bool:
    return all(map(_glob, entry, key))


def find_entry(groups: list, key: tuple):
    """Return ``(group, entry)`` for the first entry that matches ``key``, or None."""
    for group in groups:
        for entry in group.cases:
            if entry_matches(entry, key):
                return group, entry
    return None


# --- gate decisions ---------------------------------------------------------


def _describe(record: dict) -> str:
    return f"{record['op']} [{record['path']}, {record['dtype']}] ({record['shape']})"


def is_fixed(record: dict) -> bool:
    """True if a passing case is far enough in its budget to remove its baseline entry."""
    error, budget = record.get("error"), record.get("budget")
    return error is None or budget is None or error <= FIXED_MARGIN * budget


def judge(records: list[dict], groups: list) -> tuple[list[str], list[str]]:
    """Judge the cases of one op. Return ``(failures, known)`` messages.

    A failure is a failing case that is not in the baseline, or a baseline case that
    is fixed (see ``is_fixed``). A known message is a failing case that the baseline
    lists. A baseline case that passes near its budget, or in a ``may_pass`` group, is
    neither.
    """
    failures, known = [], []
    for record in records:
        if not record["judged"]:
            continue
        hit = find_entry(groups, case_key(record))
        if record["correctness"] == "fail" and hit is None:
            failures.append(
                f"{_describe(record)}: correctness regression. {record['detail']} Fix the op, "
                f"or add the case to {BASELINE_FILE.name} with the root cause."
            )
        elif record["correctness"] == "fail":
            known.append(f"{_describe(record)}: known correctness gap: {hit[0].reason}")
        elif hit is not None and is_fixed(record) and not hit[0].may_pass:
            failures.append(
                f"{_describe(record)}: the case passes now, but the baseline entry {hit[1]!r} "
                f"lists it. Remove or narrow the entry in {BASELINE_FILE.name}."
            )
    return failures, known


def find_unmatched(groups: list, records: list[dict]) -> list[tuple[str, tuple]]:
    """Return ``(reason, entry)`` for each baseline entry that matched no judged case.

    Only a judged case that matches an entry judges the entry. The gate tests
    fewer shapes for each op than the nightly, and a skip or the other suite judges no
    case. Thus an unmatched entry is not an error.
    """
    judged = [case_key(r) for r in records if r["judged"]]
    return [
        (group.reason, entry)
        for group in groups
        for entry in group.cases
        if not any(entry_matches(entry, key) for key in judged)
    ]


def _strict_entry(groups: list, key: tuple) -> bool:
    hit = find_entry(groups, key)
    return hit is not None and not hit[0].may_pass


def summarize(records: list[dict], groups: list) -> dict[str, int]:
    judged = [r for r in records if r["judged"]]
    failing = [r for r in judged if r["correctness"] == "fail"]
    known = sum(1 for r in failing if find_entry(groups, case_key(r)) is not None)
    fixed = sum(
        1
        for r in judged
        if r["correctness"] == "pass" and is_fixed(r) and _strict_entry(groups, case_key(r))
    )
    return {
        "cases": len(records),
        "judged": len(judged),
        "passed": len(judged) - len(failing),
        "failed": len(failing),
        "known": known,
        "new": len(failing) - known,
        "fixed": fixed,
    }


# --- record files -----------------------------------------------------------


def write_records(directory: Path, op: str, path: str, records: list[dict]) -> None:
    """Write the records of one op and path. A retry of the op replaces the file."""
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{op.replace('::', '_').replace('.', '_')}__{path}.json"
    (directory / name).write_text(json.dumps(records))


def load_records(directory: Path) -> list[dict]:
    records = []
    for fp in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        records.extend(json.loads(fp.read_text()))
    return records


def clear_records(directory: Path) -> None:
    for fp in directory.glob("*.json") if directory.is_dir() else []:
        fp.unlink()


# --- candidate baseline -----------------------------------------------------


def _render_group(reason: str, entries: list[tuple], may_pass: bool = False) -> list[str]:
    # JSON strings are valid Python strings. Pre-commit formats the copied file.
    line = f"        {json.dumps(reason)},"
    lines = ["    Group(", line + ("  # noqa: E501" if len(line) > 100 else ""), "        ("]
    lines += [f"            ({', '.join(map(json.dumps, entry))})," for entry in entries]
    return [*lines, "        ),", *(["        may_pass=True,"] if may_pass else []), "    ),"]


def render_candidate(baseline_source: str, groups: list, records: list[dict]) -> str:
    """Return a candidate baseline file for the failing cases of this run.

    The file keeps each existing entry under its group reason, except an entry that
    only fixed cases match (see ``is_fixed``). Thus an entry for a shape that this run did not test
    stays. Each other failing case goes in one ``[untriaged]`` group per op.
    The case records keep the measured errors. Examine each untriaged group, find
    the root cause, and replace the reason.
    """
    failing = {case_key(r): r for r in records if r["judged"] and r["correctness"] == "fail"}
    passing = [
        case_key(r) for r in records if r["judged"] and r["correctness"] == "pass" and is_fixed(r)
    ]
    blocks, covered = [], set()
    for group in groups:
        kept = [
            e
            for e in group.cases
            if group.may_pass
            or any(entry_matches(e, k) for k in failing)
            or not any(entry_matches(e, k) for k in passing)
        ]
        covered.update(k for k in failing for e in kept if entry_matches(e, k))
        if kept:
            blocks.append((group.reason, kept, group.may_pass))
    by_op: dict[str, list[tuple]] = {}
    for key in sorted(set(failing) - covered):
        by_op.setdefault(key[0], []).append(key)
    for op, keys in by_op.items():
        # The reason has no measured value, so the file does not change from run to run.
        check = failing[keys[0]].get("metric") or "correctness"
        blocks.append(
            (f"{UNTRIAGED} {op}: the {check} check fails. Find the root cause.", keys, False)
        )

    head = baseline_source[: baseline_source.index(BASELINE_MARKER)]
    lines = [BASELINE_MARKER + "["]
    for reason, entries, may_pass in blocks:
        lines += _render_group(reason, entries, may_pass)
    lines.append("]")
    return head + "\n".join(lines) + "\n"

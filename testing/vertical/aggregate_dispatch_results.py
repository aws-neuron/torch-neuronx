"""Convert the dispatch-latency CSV to dashboard parquet.

The dispatch CSV has its own columns (``DISPATCH_FIELDS`` in
``tests/vertical/internal/dispatch_timing.py``), so it cannot use the coverage
writer in ``aggregate_vertical_results.py``. The partition layout is the same:

    custom-test-artifacts/vertical_ops/op_dispatch_latency/branch=<branch>/dt=<date>/run_<id>.parquet

``--summary`` also writes a short markdown digest (status counts, percentiles,
slowest ops) for the job summary.

Usage::

    python testing/vertical/aggregate_dispatch_results.py \\
        --csv outputs/vertical_dispatch/dispatch_latency_<ts>.csv \\
        --output-dir /tmp/vertical-results \\
        --summary /tmp/vertical-results/dispatch_summary.md
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from write_vertical_parquet import (
    ARTIFACT_ROOT,
    _append_run_metadata,
    _as_float,
    _as_int,
    _get_run_metadata,
    _partition_path,
    _resolve_run_timestamp,
    read_coverage_csv,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

TABLE_NAME = "op_dispatch_latency"

# Blank cells become null, so a missing timing is not read as a real zero.
_FLOAT_FIELDS = ("dispatch_us", "e2e_us", "dispatch_us_min", "dispatch_us_max")
_INT_FIELDS = ("dispatch_samples", "n_iters")
_STR_FIELDS = (
    "op_name",
    "op_group",
    "status",
    "timing_source",
    "input_shapes",
    "input_dtype",
    "error",
    "torch_neuronx_version",
    "neuronx_cc_version",
    "aws_neuronx_runtime_lib_version",
)


_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def _as_timestamp(value: str | None) -> datetime | None:
    """CSV cell to datetime, or None for an empty or malformed cell."""
    try:
        return datetime.strptime(value, _TIMESTAMP_FORMAT)
    except (TypeError, ValueError):
        return None


def _run_timestamp_from_csv(csv_path: Path) -> datetime:
    """The UTC time ``conftest.py`` stamped into the CSV name when the sweep ended.

    The aggregate job runs on another host, later, so its own clock can give the wrong day.
    """
    stem = csv_path.stem.replace("dispatch_latency_", "", 1)
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S")
    except ValueError:
        logger.warning("Cannot read a time from %s. Using the run metadata.", csv_path.name)
        return _resolve_run_timestamp()


def _make_op_dispatch_latency_table(
    rows: list[dict], metadata: dict, run_timestamp: datetime
) -> pa.Table:
    """Build the op_dispatch_latency table, one typed row per op."""
    # Sort so parquet row-group stats are tight for Athena predicate pushdown.
    rows = sorted(rows, key=lambda r: (r.get("op_group") or "", r.get("op_name") or ""))

    schema = pa.schema(
        [
            ("commit_sha", pa.string()),
            ("branch", pa.string()),
            ("run_id", pa.string()),
            ("workflow_type", pa.string()),
            ("run_timestamp", pa.timestamp("us")),
            *((f, pa.string()) for f in _STR_FIELDS),
            *((f, pa.int64()) for f in _INT_FIELDS),
            *((f, pa.float64()) for f in _FLOAT_FIELDS),
            ("last_updated", pa.timestamp("us")),
        ]
    )

    columnar: dict[str, list] = {name: [] for name in schema.names}
    for row in rows:
        _append_run_metadata(columnar, metadata, run_timestamp)
        for f in _STR_FIELDS:
            columnar[f].append(row.get(f) or None)
        for f in _INT_FIELDS:
            columnar[f].append(_as_int(row.get(f)))
        for f in _FLOAT_FIELDS:
            columnar[f].append(_as_float(row.get(f)))
        columnar["last_updated"].append(_as_timestamp(row.get("last_updated")))

    unreadable = sum(1 for value in columnar["last_updated"] if value is None)
    if unreadable:
        logger.warning(
            "%d rows have an unreadable last_updated. Write it as %s.",
            unreadable,
            _TIMESTAMP_FORMAT,
        )
    return pa.table(columnar, schema=schema)


def _percentile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list. ``q`` is in [0, 1]."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def render_summary(rows: list[dict], top_n: int = 10) -> str:
    """Markdown digest of one sweep: status counts, percentiles, slowest ops.

    Only ``timed`` rows with a dispatch time count toward the percentiles.
    """
    counts = Counter(row.get("status") or "unknown" for row in rows)
    timed = [
        (value, row)
        for row in rows
        if row.get("status") == "timed" and (value := _as_float(row.get("dispatch_us"))) is not None
    ]
    lines = ["### Dispatch latency", ""]
    lines.append(
        "Ops: " + ", ".join(f"{counts[s]} {s}" for s in sorted(counts)) + f" ({len(rows)} total)."
    )
    if not timed:
        lines += ["", "No op reported a dispatch time."]
        return "\n".join(lines) + "\n"

    values = sorted(value for value, _ in timed)
    lines += [
        "",
        "| p50 | p90 | p99 | max |",
        "| ---: | ---: | ---: | ---: |",
        "| " + " | ".join(f"{_percentile(values, q):.1f} us" for q in (0.5, 0.9, 0.99, 1.0)) + " |",
        "",
        f"Slowest {min(top_n, len(timed))} ops by dispatch time:",
        "",
        "| op | group | dispatch | e2e |",
        "| --- | --- | ---: | ---: |",
    ]
    for value, row in sorted(timed, key=lambda item: item[0], reverse=True)[:top_n]:
        e2e = _as_float(row.get("e2e_us"))
        e2e_text = f"{e2e:.1f} us" if e2e is not None else ""
        op, group = row.get("op_name", ""), row.get("op_group", "")
        lines.append(f"| `{op}` | {group} | {value:.1f} us | {e2e_text} |")
    return "\n".join(lines) + "\n"


def schema_fields() -> tuple[str, ...]:
    """Every CSV column this writer carries into parquet."""
    return (*_STR_FIELDS, *_INT_FIELDS, *_FLOAT_FIELDS, "last_updated")


def _parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", required=True, help="Aggregated dispatch-latency CSV.")
    parser.add_argument(
        "--output-dir",
        default="/tmp/vertical-results",
        help="Directory that receives the custom-test-artifacts tree.",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Optional markdown file for the job summary. Written even when no parquet is.",
    )
    return parser.parse_args(argv)


def main(argv: list | None = None) -> int:
    args = _parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.exists():
        logger.error("Dispatch CSV not found: %s. Run the dispatch benchmark first.", csv_path)
        return 1

    rows = read_coverage_csv(csv_path)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(render_summary(rows))
    if not rows:
        logger.warning("No rows in %s; nothing to write.", csv_path)
        return 0

    # Cannot import DISPATCH_FIELDS here: dispatch_timing imports torch, which the
    # aggregate runner does not have. TestSchemaDrift keeps the two lists equal.
    # str(): DictReader puts the cells of an overlong row under the key None.
    unknown = sorted(str(k) for k in set(rows[0]) - set(schema_fields()))
    if unknown:
        logger.warning("Ignored CSV columns: %s. Add them to the schema.", unknown)

    metadata = _get_run_metadata()
    run_timestamp = _run_timestamp_from_csv(csv_path)
    output_path = _partition_path(
        Path(args.output_dir) / ARTIFACT_ROOT,
        TABLE_NAME,
        metadata["branch"],
        metadata["run_id"],
        run_timestamp.strftime("%Y-%m-%d"),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = _make_op_dispatch_latency_table(rows, metadata, run_timestamp)
    pq.write_table(table, output_path, compression="snappy")
    logger.info("Dispatch latency parquet: %s (%d rows)", output_path, table.num_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

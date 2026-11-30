"""Build the PyTorch CRCR summary from aggregate upstream test rows."""

import json
from pathlib import Path

PASSED_STATUSES = frozenset(
    ("passed", "xpassed", "passed_on_retry", "xpassed_on_retry", "subtests passed")
)
SKIPPED_STATUSES = frozenset(("skipped", "skipped_on_retry", "xfailed", "xfailed_on_retry"))
FAILURE_LIMIT = 1_000


def build_pytorch_crcr_result(test_rows: list[dict], *, data_found: bool = True) -> dict:
    """Build the CRCR result from aggregate test rows."""
    counts = {"passed": 0, "failed": 0, "skipped": 0, "total": len(test_rows)}
    failures = []

    for row in test_rows:
        status = row.get("status") or "unknown"
        if status in PASSED_STATUSES:
            counts["passed"] += 1
        elif status in SKIPPED_STATUSES:
            counts["skipped"] += 1
        else:
            counts["failed"] += 1
            name = row.get("test_id") or row.get("nodeid") or "unknown"
            classname = row.get("test_class") or "unknown"
            artifact_label = row.get("artifact_label") or ""
            if artifact_label.endswith(("-collective-overlap", "-hostcc")):
                name = f"{name} [{artifact_label}]"
                classname = f"{classname} [{artifact_label}]"
            failures.append(
                {
                    "name": name,
                    "classname": classname,
                    "message": (row.get("failure_reason") or f"The test status is {status}.")[
                        :1024
                    ],
                }
            )

    if not data_found:
        failures = [
            {
                "name": "upstream-test-suite",
                "message": "The aggregate has no upstream test data.",
            }
        ]

    return {
        "conclusion": "success" if data_found and counts["failed"] == 0 else "failure",
        "test_results": counts,
        "failed_tests_detail": failures[:FAILURE_LIMIT],
    }


def write_pytorch_crcr_result(
    output_path: Path,
    test_rows: list[dict],
    *,
    data_found: bool = True,
) -> None:
    """Write the CRCR result for the reporting job."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_pytorch_crcr_result(test_rows, data_found=data_found)))

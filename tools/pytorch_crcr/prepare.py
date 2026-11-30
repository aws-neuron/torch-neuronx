#!/usr/bin/env python3
"""Prepare and validate the PyTorch CRCR callback."""

import argparse
import json
import os
from pathlib import Path


def _invalid_result(message: str) -> dict:
    return {
        "conclusion": "failure",
        "test_results": {"passed": 0, "failed": 0, "skipped": 0, "total": 0},
        "failed_tests_detail": [{"name": "upstream-test-suite", "message": message}],
    }


def read_pytorch_crcr_result(result_path: Path) -> dict:
    """Read and validate the aggregate CRCR result."""
    if not result_path.is_file():
        return _invalid_result("The aggregate CRCR result is missing.")
    try:
        result = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError):
        return _invalid_result("The aggregate CRCR result is invalid.")

    counts = result.get("test_results")
    failures = result.get("failed_tests_detail")
    valid_counts = isinstance(counts, dict) and all(
        isinstance(counts.get(name), int) and counts[name] >= 0
        for name in ("passed", "failed", "skipped", "total")
    )
    valid_counts = valid_counts and counts["total"] == sum(
        counts[name] for name in ("passed", "failed", "skipped")
    )
    valid_failures = isinstance(failures, list) and all(
        isinstance(failure, dict) and failure.get("name") for failure in failures
    )
    if result.get("conclusion") not in ("success", "failure"):
        return _invalid_result("The aggregate CRCR conclusion is invalid.")
    if not valid_counts or not valid_failures:
        return _invalid_result("The aggregate CRCR payload is invalid.")
    return result


def select_conclusion(suite_result: str, aggregate_result: str, result: dict) -> str:
    """Combine the workflow and aggregate conclusions."""
    if "cancelled" in (suite_result, aggregate_result):
        return "cancelled"
    if (
        suite_result == "success"
        and aggregate_result == "success"
        and result["conclusion"] == "success"
    ):
        return "success"
    return "failure"


def write_output(name: str, value: str) -> None:
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"{name}={value}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-path", required=True, type=Path)
    parser.add_argument("--suite-result", required=True)
    parser.add_argument("--aggregate-result", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = read_pytorch_crcr_result(args.result_path)
    conclusion = select_conclusion(
        args.suite_result,
        args.aggregate_result,
        result,
    )

    write_output("conclusion", conclusion)
    write_output("test-results", json.dumps(result["test_results"], separators=(",", ":")))
    write_output(
        "failed-tests-detail",
        json.dumps(result["failed_tests_detail"], separators=(",", ":")),
    )


if __name__ == "__main__":
    main()

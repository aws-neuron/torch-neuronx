"""Select the block perf groups for one run of the block perf workflow.

group_configs/groups.json lists each group, its platforms and the caller suites that run it
("pr" for pull request checks, "full" for the full wheel suites). The plan job of
.github/workflows/_reusable-block-perf.yml runs this script and uses the result as its matrix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GROUPS_FILE = Path(__file__).resolve().parent / "group_configs" / "groups.json"
PLATFORMS = ("trn2", "trn3pds-b1")
SUITES = ("pr", "full")
FIELDS = ("both_modes", "config", "display_name", "id", "platforms", "suites")
MATRIX_FIELDS = ("id", "display_name", "config", "both_modes")


def load_groups(path=GROUPS_FILE):
    groups = json.loads(Path(path).read_text())["groups"]
    ids = [group.get("id") for group in groups]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: the group IDs are not unique")
    for group in groups:
        if sorted(group) != sorted(FIELDS):
            raise ValueError(f"{group.get('id')}: the fields must be {', '.join(FIELDS)}")
        if not set(group["platforms"]) <= set(PLATFORMS):
            raise ValueError(f"{group['id']}: the platforms must be in {', '.join(PLATFORMS)}")
        if not set(group["suites"]) <= set(SUITES):
            raise ValueError(f"{group['id']}: the suites must be in {', '.join(SUITES)}")
        if not isinstance(group["both_modes"], bool):
            raise ValueError(f"{group['id']}: both_modes must be true or false")
        if not (ROOT / group["config"]).is_file():
            raise ValueError(f"{group['id']}: {group['config']} does not exist")
    return groups


def plan(groups, suite, platforms, disabled):
    """Return the matrix include list: one entry for each platform and selected group."""
    return [
        {"platform": platform, "group": {field: group[field] for field in MATRIX_FIELDS}}
        for platform in platforms
        for group in groups
        if suite in group["suites"]
        and platform in group["platforms"]
        and group["id"] not in disabled
    ]


def split(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--platforms", default="trn2", help="Comma-separated platforms.")
    parser.add_argument(
        "--disabled",
        default="",
        help="Comma-separated group IDs to skip (BLOCK_PERF_DISABLED_GROUPS).",
    )
    parser.add_argument("--github-output", type=Path, help="Append matrix=<JSON> to this file.")
    args = parser.parse_args(argv)
    platforms = split(args.platforms)
    if not platforms or not set(platforms) <= set(PLATFORMS):
        parser.error(f"--platforms must be in {', '.join(PLATFORMS)}")
    disabled = set(split(args.disabled))

    groups = load_groups()
    for name in sorted(disabled - {group["id"] for group in groups}):
        print(f"::warning::BLOCK_PERF_DISABLED_GROUPS has an unknown group ID: {name}")
    for name in sorted(disabled & {group["id"] for group in groups}):
        print(f"{name}: skipped (BLOCK_PERF_DISABLED_GROUPS)")
    include = plan(groups, args.suite, platforms, disabled)
    for leg in include:
        print(f"{leg['group']['id']}: {leg['platform']}")
    if not include:
        print(f"::error::No block perf group to run for suite {args.suite} on {args.platforms}")
        return 1

    line = "matrix=" + json.dumps({"include": include}, separators=(",", ":"))
    if args.github_output is None:
        print(line)
    else:
        with args.github_output.open("a") as output:
            output.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

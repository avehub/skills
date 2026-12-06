#!/usr/bin/env python3
"""Generate the machine-maintained Skill index in README.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _skill_utils import semver, scan_skills  # noqa: E402

BEGIN = "<!-- SKILLS:START -->"
END = "<!-- SKILLS:END -->"


def index_block(records) -> str:
    rows = [BEGIN, "", "| Name | Description | Version |", "| --- | --- | --- |"]
    for record in sorted(records, key=lambda item: item.name.lower()):
        description = " ".join(record.metadata.get("description", "").split()).replace("|", "\\|")
        rows.append(f"| `{record.name}` | {description} | `{record.version}` |")
    rows.extend(["", END])
    return "\n".join(rows)


def replace_index(readme: str, block: str) -> str:
    begin_at = readme.find(BEGIN)
    end_at = readme.find(END)
    if (begin_at == -1) != (end_at == -1):
        raise ValueError("README must contain both Skill index markers or neither")
    if begin_at == -1:
        separator = "" if not readme or readme.endswith("\n\n") else "\n"
        return readme.rstrip("\n") + separator + "\n## Skill Index\n\n" + block + "\n"
    if end_at < begin_at:
        raise ValueError("README Skill index markers are out of order")
    end_at += len(END)
    return readme[:begin_at] + block + readme[end_at:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR.parent, help="repository root")
    parser.add_argument("--readme", type=Path, help="README path relative to root")
    parser.add_argument("--check", action="store_true", help="check without writing")
    args = parser.parse_args()
    root = args.root.resolve()
    readme_path = (args.readme if args.readme and args.readme.is_absolute() else root / (args.readme or "README.md")).resolve()
    records, errors = scan_skills(root)
    for record in records:
        for error in record.errors:
            errors.append(f"{record.directory.name}: {error}")
        if record.errors:
            continue
        for key in ("name", "description", "version"):
            if not record.metadata.get(key, "").strip():
                errors.append(f"{record.directory.name}: frontmatter field {key!r} is required")
        if record.metadata.get("name") and record.metadata["name"] != record.directory.name:
            errors.append(f"{record.directory.name}: frontmatter name does not match directory name")
        if record.version and not semver(record.version):
            errors.append(f"{record.directory.name}: version {record.version!r} is not valid Semantic Versioning")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if not readme_path.is_file():
        print(f"ERROR: missing README: {readme_path}", file=sys.stderr)
        return 1
    try:
        current = readme_path.read_text(encoding="utf-8")
        expected = replace_index(current, index_block(records))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.check:
        if current != expected:
            print(f"ERROR: Skill index is out of date in {readme_path}", file=sys.stderr)
            return 1
        print("Skill index is up to date.")
        return 0
    if current != expected:
        readme_path.write_text(expected, encoding="utf-8")
        print(f"Updated Skill index in {readme_path}.")
    else:
        print("Skill index is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


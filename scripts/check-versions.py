#!/usr/bin/env python3
"""Check Skill versions and their changelog entries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _skill_utils import changelog_versions, semver, scan_skills, version_tuple  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR.parent, help="repository root")
    parser.add_argument("--allow-missing-changelog", action="store_true", help="report missing changelogs as warnings")
    args = parser.parse_args()
    root = args.root.resolve()
    records, errors = scan_skills(root)
    warnings = []
    for record in records:
        prefix = str(record.directory.relative_to(root))
        if record.errors:
            errors.extend(f"{prefix}: {error}" for error in record.errors)
            continue
        version = record.version
        if not semver(version):
            errors.append(f"{prefix}: invalid Skill version {version!r}")
            continue
        changelog = record.directory / "CHANGELOG.md"
        versions, changelog_errors = changelog_versions(changelog)
        for error in changelog_errors:
            (warnings if error == "missing CHANGELOG.md" and args.allow_missing_changelog else errors).append(f"{prefix}: {error}")
        if not changelog.is_file():
            continue
        if version not in versions:
            errors.append(f"{prefix}: CHANGELOG.md has no entry for current version {version}")
        if len(versions) != len(set(versions)):
            errors.append(f"{prefix}: CHANGELOG.md contains duplicate version headings")
        valid_versions = [value for value in versions if semver(value)]
        if valid_versions and valid_versions != sorted(valid_versions, key=version_tuple, reverse=True):
            warnings.append(f"{prefix}: CHANGELOG versions are not in descending order")

    for message in errors:
        print(f"ERROR: {message}", file=sys.stderr)
    for message in warnings:
        print(f"WARNING: {message}", file=sys.stderr)
    if errors:
        return 1
    print(f"Checked versions for {len(records)} Skill(s) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


#!/usr/bin/env python3
"""Validate Skill directories and their executable metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _skill_utils import SKILL_NAME_RE, semver, scan_skills, valid_local_links  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR.parent, help="repository root")
    parser.add_argument("--strict", action="store_true", help="treat warnings as errors")
    args = parser.parse_args()
    root = args.root.resolve()
    records, errors = scan_skills(root)
    warnings = []
    names = {}

    for record in records:
        prefix = str(record.directory.relative_to(root))
        for error in record.errors:
            errors.append(f"{prefix}: {error}")
        if record.errors:
            continue
        metadata = record.metadata
        for key in ("name", "description", "version"):
            if not metadata.get(key, "").strip():
                errors.append(f"{prefix}: frontmatter field {key!r} is required")
        name = metadata.get("name", "")
        if name and name != record.directory.name:
            errors.append(f"{prefix}: frontmatter name {name!r} does not match directory name")
        if name:
            if name in names:
                errors.append(f"duplicate Skill name {name!r} in {prefix} and {names[name]}")
            names[name] = prefix
            if len(name) > 64 or not SKILL_NAME_RE.fullmatch(name):
                errors.append(f"{prefix}: name must use lowercase letters, numbers, and single hyphens, with max length 64")
        version = metadata.get("version", "")
        if version and not semver(version):
            errors.append(f"{prefix}: version {version!r} is not valid Semantic Versioning")
        fence_count = record.body.count("```")
        if fence_count % 2:
            errors.append(f"{prefix}: Markdown fenced code blocks are unbalanced")
        for problem in valid_local_links(record):
            errors.append(f"{prefix}: {problem}")
        if len(record.body.strip()) < 20:
            warnings.append(f"{prefix}: SKILL.md body is unusually short")

    for message in errors:
        print(f"ERROR: {message}", file=sys.stderr)
    for message in warnings:
        print(f"WARNING: {message}", file=sys.stderr)
    if errors or (warnings and args.strict):
        return 1
    print(f"Validated {len(records)} Skill(s) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


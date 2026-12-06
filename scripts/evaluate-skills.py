#!/usr/bin/env python3
"""Create an evaluation-materials report without pretending to test Agent behavior."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _skill_utils import scan_skills  # noqa: E402


def report(record, output: Path) -> None:
    tests_dir = record.directory / "tests"
    test_files = sorted(path for path in tests_dir.rglob("*") if path.is_file()) if tests_dir.is_dir() else []
    has_cases = bool(test_files)
    lines = [
        "# Skill Quality Report",
        "",
        f"- Skill: {record.name}",
        f"- Version: {record.version}",
        f"- Evaluation Date: {date.today().isoformat()}",
        "- Evaluator: repository evaluation script",
        "",
        "## Overall Score",
        "",
        "- Score: pending Agent-behavior evaluation",
        "- Grade: N/A",
        "- Result: NOT RUN",
        "",
        "This report records available evaluation materials. The script performs deterministic repository checks and does not execute an Agent or assign a quality score.",
        "",
        "## Dimension Scores",
        "",
        "| Dimension | Score (1-5) | Weight | Weighted Score |",
        "|---|---:|---:|---:|",
        "| 目标清晰度 | PENDING | 10 | PENDING |",
        "| 触发准确性 | PENDING | 15 | PENDING |",
        "| 执行完整性 | PENDING | 20 | PENDING |",
        "| 输出质量 | PENDING | 20 | PENDING |",
        "| 约束与异常处理 | PENDING | 15 | PENDING |",
        "| 可维护性 | PENDING | 10 | PENDING |",
        "| 可复用性 | PENDING | 10 | PENDING |",
        "",
        "## Materials Check",
        "",
        f"- Tests directory: {'PRESENT' if tests_dir.is_dir() else 'MISSING'}",
        f"- Test files: {len(test_files)}",
        f"- Evaluation cases available: {'YES' if has_cases else 'NO'}",
        "",
        "## Test Results",
        "",
        "- Normal Scenario: NOT RUN",
        "- Boundary Scenario: NOT RUN",
        "- Negative Scenario: NOT RUN",
        "- Output Quality: NOT RUN",
        "",
        "## Problems Found",
        "",
        "- Agent behavior has not been evaluated by this static script.",
        "",
        "## Improvement Suggestions",
        "",
        "- Run the test cases with an Agent and record observed results in this report.",
        "",
        "## Final Conclusion",
        "",
        "Materials were inspected. A human or Agent-led behavioral evaluation is still required.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCRIPT_DIR.parent, help="repository root")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--skill", help="only evaluate one Skill by directory name")
    selection.add_argument("--all", action="store_true", help="evaluate all Skills")
    parser.add_argument("--output-dir", type=Path, help="report directory relative to root")
    parser.add_argument("--write-reports", action="store_true", help="write missing report drafts")
    args = parser.parse_args()
    root = args.root.resolve()
    records, errors = scan_skills(root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    selected = [record for record in records if not args.skill or record.directory.name == args.skill]
    if args.skill and not selected:
        print(f"ERROR: Skill not found: {args.skill}", file=sys.stderr)
        return 1
    output_dir = args.output_dir if args.output_dir and args.output_dir.is_absolute() else root / (args.output_dir or "evaluations/reports")
    for record in selected:
        if record.errors:
            print(f"ERROR: {record.directory.name}: {'; '.join(record.errors)}", file=sys.stderr)
            return 1
        output = output_dir / f"{record.name}-v{record.version}.md"
        if args.write_reports:
            if output.exists():
                print(f"Report exists, leaving it unchanged: {output}")
            else:
                report(record, output)
                print(f"Wrote {output}")
        else:
            tests_dir = record.directory / "tests"
            test_files = [path for path in tests_dir.rglob("*") if path.is_file()] if tests_dir.is_dir() else []
            if test_files:
                print(f"{record.name}: evaluation materials present ({len(test_files)} file(s)); report writing skipped")
            else:
                print(f"WARNING: {record.name}: no evaluation material found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


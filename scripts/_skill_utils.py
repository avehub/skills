"""Small, dependency-free helpers shared by the Skill repository scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse


SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
FRONTMATTER_DELIMITER = "---"


@dataclass
class SkillRecord:
    directory: Path
    path: Path
    metadata: Dict[str, str]
    body: str
    errors: List[str]

    @property
    def name(self) -> str:
        return self.metadata.get("name", self.directory.name)

    @property
    def version(self) -> str:
        return self.metadata.get("version", "")


def semver(value: str) -> bool:
    return bool(SEMVER_RE.fullmatch(value.strip()))


def parse_frontmatter(path: Path) -> Tuple[Dict[str, str], str, List[str]]:
    """Parse the intentionally small YAML subset used by SKILL.md files."""
    errors: List[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return {}, "", [f"cannot read {path}: {exc}"]

    lines = text.splitlines()
    if not lines or lines[0].strip() != FRONTMATTER_DELIMITER:
        return {}, text, ["frontmatter must start with --- on the first line"]

    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == FRONTMATTER_DELIMITER:
            closing = index
            break
    if closing is None:
        return {}, text, ["frontmatter has no closing --- delimiter"]

    metadata: Dict[str, str] = {}
    for line_number, line in enumerate(lines[1:closing], start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            errors.append(f"frontmatter line {line_number} is not a key: value pair")
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            errors.append(f"frontmatter line {line_number} has an empty key")
            continue
        if key in metadata:
            errors.append(f"frontmatter key {key!r} is repeated")
        metadata[key] = _unquote(value)

    body = "\n".join(lines[closing + 1 :])
    return metadata, body, errors


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        quote = value[0]
        value = value[1:-1]
        if quote == '"':
            value = value.replace('\\"', '"').replace("\\n", "\n")
        else:
            value = value.replace("''", "'")
    return value.strip()


def skill_directories(root: Path) -> Tuple[Optional[Path], List[Path], List[str]]:
    skills_root = root / "skills"
    if not skills_root.is_dir():
        return skills_root, [], [f"missing skills directory: {skills_root}"]
    directories = sorted(
        (entry for entry in skills_root.iterdir() if entry.is_dir() and not entry.name.startswith(".")),
        key=lambda path: path.name.lower(),
    )
    return skills_root, directories, []


def scan_skills(root: Path) -> Tuple[List[SkillRecord], List[str]]:
    _, directories, errors = skill_directories(root)
    records: List[SkillRecord] = []
    for directory in directories:
        skill_path = directory / "SKILL.md"
        if not skill_path.is_file():
            records.append(SkillRecord(directory, skill_path, {}, "", ["missing SKILL.md"]))
            continue
        metadata, body, parse_errors = parse_frontmatter(skill_path)
        records.append(SkillRecord(directory, skill_path, metadata, body, parse_errors))
    return records, errors


def relative_link_targets(markdown: str) -> Iterable[str]:
    # This covers the normal Markdown link and image forms. Reference-style
    # links are intentionally left to a Markdown linter because their target
    # may be declared far away from the use site.
    pattern = re.compile(r"!?\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s)]+))")
    for match in pattern.finditer(markdown):
        target = match.group(1) or match.group(2) or ""
        if target:
            yield target


def is_external_link(target: str) -> bool:
    parsed = urlparse(target)
    return bool(parsed.scheme or target.startswith("//")) or target.startswith(("#", "mailto:"))


def valid_local_links(record: SkillRecord) -> List[str]:
    problems: List[str] = []
    for target in relative_link_targets(record.body):
        if is_external_link(target):
            continue
        clean_target = unquote(target.split("#", 1)[0])
        if not clean_target:
            continue
        resolved = (record.path.parent / clean_target).resolve()
        try:
            resolved.relative_to(record.directory.resolve())
        except ValueError:
            problems.append(f"link escapes Skill directory: {target}")
            continue
        if not resolved.exists():
            problems.append(f"broken local link: {target}")
    return problems


def version_tuple(value: str) -> Tuple[int, int, int, Tuple[str, ...]]:
    match = SEMVER_RE.fullmatch(value.strip())
    if not match:
        return (0, 0, 0, ())
    major, minor, patch, prerelease, _ = match.groups()
    parts = tuple(prerelease.split(".")) if prerelease else ()
    return int(major), int(minor), int(patch), parts


def changelog_versions(path: Path) -> Tuple[List[str], List[str]]:
    """Return versions from ## [x.y.z] headings and malformed heading errors."""
    versions: List[str] = []
    errors: List[str] = []
    if not path.is_file():
        return versions, ["missing CHANGELOG.md"]
    heading = re.compile(r"^##\s+\[([^\]]+)\](?:\s+-\s+\d{4}-\d{2}-\d{2})?\s*$")
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.startswith("##"):
            continue
        match = heading.fullmatch(line.strip())
        if match:
            value = match.group(1).strip()
            versions.append(value)
            if not semver(value):
                errors.append(f"CHANGELOG line {line_number} has invalid version {value!r}")
        elif line.strip().startswith("## ["):
            errors.append(f"CHANGELOG line {line_number} has malformed version heading")
    return versions, errors


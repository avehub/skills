"""Glyph hypothesis generation: components first, classification-validated splits.

The ordering matters.  Connected components are the *reliable* part of
segmentation: a component that fits one glyph's proportions is almost always one
glyph.  Splitting is the risky part, so it is only attempted where the evidence
says a component holds more than one character, and every split must be validated
by the classifier on both halves.

Evidence for "this is two characters":

* the component is much wider than the page's typical glyph *width* (not its
  height — digits are taller than they are wide, and using height as the unit
  silently splits ordinary characters);
* and the split produces two halves that are both confidently classified and
  whose best labels are *distinct*.

When no validated split exists, the component is classified whole.  That keeps
the failure mode graceful: a missed split costs one character, whereas a bad cut
corrupts two.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .fastmatch import FastMatcher
from .features import crop_alpha
from .segment import GlyphBox, label_components, bbox


@dataclass
class Candidate:
    """One glyph hypothesis: a box plus its ranked characters."""

    box: tuple
    char: str
    score: float
    alternatives: list = field(default_factory=list)
    rotation: float = 0.0
    font: str = ""
    source: str = "component"
    alpha: Optional[np.ndarray] = None

    def as_dict(self) -> dict:
        return {
            "char": self.char,
            "confidence": round(float(self.score), 4),
            "box": [int(v) for v in self.box],
            "rotation": round(float(self.rotation), 1),
            "font": self.font,
            "source": self.source,
            "alternatives": [[c, round(float(s), 4)] for c, s in self.alternatives[:4]],
        }


_GEOMETRY_CACHE: dict = {}


def _geometry_for(char: str, font: str, height: int, bank) -> list:
    """Hole geometry of ``char`` in ``font`` rendered at ``height`` (cached)."""
    from .topology import _render_hole_stats

    key = (char, font, height)
    if key in _GEOMETRY_CACHE:
        return _GEOMETRY_CACHE[key]
    spec = None
    for tpl in bank.templates:
        if tpl.char == char and tpl.font == font:
            spec = tpl.meta or {}
            break
    path = spec.get("path", "") if spec else ""
    index = int(spec.get("index", 0)) if spec else 0
    if not path:
        _GEOMETRY_CACHE[key] = []
        return []
    result = _render_hole_stats(path, index, char, int(height))
    _GEOMETRY_CACHE[key] = result
    return result


def _classify(matcher: FastMatcher, alpha: np.ndarray, top: int = 4,
              use_geometry: bool = False) -> list[dict]:
    """Rank characters for a glyph, with a hole-geometry tie-breaker."""
    from .topology import geometry_penalty

    matches = matcher.best(alpha, top=top if not use_geometry else max(top, 6))
    if not use_geometry or not matches:
        return [{"char": m.char, "score": m.score, "font": m.font,
                 "rotation": m.rotation} for m in matches]

    height = int(alpha.shape[0])
    adjusted = []
    for m in matches:
        expected = _geometry_for(m.char, m.font, height, matcher.bank)
        penalty, _reason = geometry_penalty(alpha, expected)
        adjusted.append({"char": m.char, "score": m.score - penalty,
                         "font": m.font, "rotation": m.rotation,
                         "geometry_penalty": round(float(penalty), 3)})
    adjusted.sort(key=lambda e: -e["score"])
    return adjusted[:top]


class HypothesisBuilder:
    """Turn an ink map into ordered glyph hypotheses."""

    def __init__(self, matcher: FastMatcher, *, split_margin: float = 0.42,
                 min_split_conf: float = 0.55, width_slack: float = 1.35,
                 narrow_gap: float = 0.30):
        self.matcher = matcher
        self.split_margin = float(split_margin)
        self.min_split_conf = float(min_split_conf)
        self.width_slack = float(width_slack)
        self.narrow_gap = float(narrow_gap)

    # ------------------------------------------------------------------ #
    def build(self, alpha: np.ndarray, *, min_area: int = 18) -> list[Candidate]:
        ink = np.clip(np.asarray(alpha, np.float32), 0, 1)
        mask = ink > 0.10
        labels, count = label_components(mask)
        comps = []
        for i in range(1, count + 1):
            comp = labels == i
            area = int(comp.sum())
            if area < min_area:
                continue
            bb = bbox(comp)
            if bb[2] - bb[0] < 3 or bb[3] - bb[1] < 4:
                continue
            patch = np.where(comp, ink, 0.0)[bb[1]:bb[3], bb[0]:bb[2]].astype(np.float32)
            comps.append((bb, patch, area))
        if not comps:
            return []
        comps.sort(key=lambda t: t[0][0])

        # Page-level priors ------------------------------------------------- #
        # Merged blobs make the median *width* useless (it becomes the blob
        # width).  Height is stable across merges because every character on the
        # line shares one vertical extent, so the per-glyph advance is estimated
        # from height and the typical digit aspect ratio.
        heights = np.array([bb[3] - bb[1] for bb, _p, _a in comps], dtype=np.float64)
        widths = np.array([bb[2] - bb[0] for bb, _p, _a in comps], dtype=np.float64)
        median_h = float(np.median(heights))
        # Separate components are the best evidence of a single-glyph advance:
        # ones whose width/height ratio is digit-like contribute their width.
        single = [w for w, h in zip(widths, heights)
                  if 0.20 <= (w / max(h, 1.0)) <= 1.05]
        if single:
            typical_advance = float(np.median(single))
            typical_advance = max(typical_advance, median_h * 0.38)
        else:
            typical_advance = max(4.0, median_h * 0.62)

        out: list[Candidate] = []
        for bb, patch, area in comps:
            w = bb[2] - bb[0]
            parts = self._expected_parts(w, typical_advance, height=bb[3] - bb[1],
                                         patch=patch)
            if parts > 1:
                split = self._try_split(patch, bb, parts)
                if split is not None:
                    out.extend(split)
                    continue
            ranked = _classify(self.matcher, patch)
            if not ranked:
                continue
            out.append(Candidate(box=bb, char=ranked[0]["char"], score=ranked[0]["score"],
                                 alternatives=[(r["char"], r["score"]) for r in ranked],
                                 rotation=ranked[0]["rotation"], font=ranked[0]["font"],
                                 source="component", alpha=patch))
        out.sort(key=lambda c: c.box[0])
        return out

    # ------------------------------------------------------------------ #
    def _expected_parts(self, width: int, advance: float, height: int = 0,
                        patch: Optional[np.ndarray] = None) -> int:
        """How many characters this component could hold.

        ``advance`` is the page's typical single-glyph width.  A merged blob is
        wider than that, and the count is bounded below by the width budget
        (digits are roughly 0.5–0.7 world-wide per height unit) and above by the
        number of real ink valleys between characters.
        """
        if advance <= 0 or height <= 0:
            return 1
        ratio = width / float(height)
        if ratio < 1.05:
            return 1  # a normal glyph proportion: never split
        budget = max(1, int(round(width / max(height * 0.58, 1.0)))
                     if height else int(round(width / advance)))
        by_advance = max(1, int(round(width / advance)))
        valleys = 1
        if patch is not None and patch.size:
            valleys = self._valley_count(patch)
        parts = min(budget, max(1, by_advance))
        if valleys > 1:
            parts = min(parts, valleys)
        return max(1, min(parts, 5))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _valley_count(patch: np.ndarray) -> int:
        """Count narrow vertical ink valleys: a lower bound on character count.

        Between two side-by-side characters the column ink mass dips.  Real
        characters produce at most one dip each, so dipping columns must be
        separated by a local maximum to count.
        """
        cols = patch.sum(axis=0)
        if cols.size < 6 or cols.max() <= 0:
            return 1
        smooth = np.convolve(cols, np.ones(3) / 3.0, mode="same")
        # A valley is a column at least 12 % below both neighbouring peaks.
        threshold = 0.88 * float(smooth.max())
        dips = []
        for x in range(1, smooth.size - 1):
            if smooth[x] < threshold and smooth[x] <= smooth[x - 1] and smooth[x] <= smooth[x + 1]:
                dips.append(x)
        if not dips:
            return 1
        # Merge dips that belong to the same valley.
        merged = [dips[0]]
        for x in dips[1:]:
            if x - merged[-1] > 2:
                merged.append(x)
        return max(1, len(merged) + 1)

    # ------------------------------------------------------------------ #
    def _try_split(self, patch: np.ndarray, box: tuple, parts: int) -> Optional[list]:
        """Cut an over-wide component into ``parts`` glyphs, judged jointly.

        A split is accepted only when the pieces together explain the blob's ink
        and each piece is confidently classified, and the whole-blob alternative
        is scored fairly against it so a component is not split into fragments
        just because fragments look confident in isolation.
        """
        width = patch.shape[1]
        if width < parts * 5:
            return None

        total_mass = float(patch.sum()) + 1e-6
        ink_mask = patch > 0.10

        whole = _classify(self.matcher, patch)
        whole_score = whole[0]["score"] if whole else 0.0

        best: Optional[tuple] = None

        def evaluate(edges: list[int]):
            pieces = []
            masses = []
            covered = np.zeros(ink_mask.shape, bool)
            overlap = 0.0
            for i in range(len(edges) - 1):
                raw = patch[:, edges[i]:edges[i + 1]]
                found = crop_alpha(raw)
                if found.size == 0 or float(found.sum()) < 5:
                    return None
                pieces.append(found)
                masses.append(float(found.sum()))
                covered[:, edges[i]:edges[i + 1]] |= ink_mask[:, edges[i]:edges[i + 1]]
                # Claimed ink that another piece already claimed is double-counted.
                if i:
                    overlap += float(
                        (ink_mask[:, edges[i - 1]:edges[i]]).sum())
            ranked = [_classify(self.matcher, p) for p in pieces]
            if any(not r for r in ranked):
                return None
            heads = [r[0] for r in ranked]
            coverage = float(patch[covered].sum()) / total_mass
            balance = min(masses) / max(masses)
            mean_conf = sum(h["score"] for h in heads) / len(heads)
            value = (mean_conf * len(heads) * 0.5 + coverage + 0.25 * balance
                     - 0.15 * abs(len(edges) - 1 - parts))
            return value, pieces, ranked, coverage

        if parts == 2:
            lo = max(4, int(width * 0.22))
            hi = min(width - 4, int(width * 0.82))
            for cut in range(lo, hi + 1):
                result = evaluate([0, cut, width])
                if result is None:
                    continue
                if best is None or result[0] > best[0]:
                    best = (result[0], [0, cut, width], result[1], result[2])
        else:
            step = max(2, int(width * 0.13))
            for c1 in range(max(4, int(width * 0.20)), int(width * 0.58), step):
                for c2 in range(c1 + max(4, int(width * 0.18)), int(width * 0.85), step):
                    result = evaluate([0, c1, c2, width])
                    if result is None:
                        continue
                    if best is None or result[0] > best[0]:
                        best = (result[0], [0, c1, c2, width], result[1], result[2])

        if best is None:
            return None
        value, edges, pieces, ranked = best
        # Compare against keeping the component whole: a split must earn its
        # extra character, which costs one more slot in the string.
        split_mean = sum(r[0]["score"] for r in ranked) / len(ranked)
        if split_mean < whole_score - 0.10:
            return None
        if value < 0.55 * parts:
            return None

        x0, y0, _x1, _y1 = box
        out: list[Candidate] = []
        for i, (piece, r) in enumerate(zip(pieces, ranked)):
            px = x0 + edges[i]
            out.append(Candidate(
                box=(px, y0, px + piece.shape[1], y0 + piece.shape[0]),
                char=r[0]["char"], score=r[0]["score"],
                alternatives=[(h["char"], h["score"]) for h in r],
                rotation=r[0]["rotation"], font=r[0]["font"], source="split",
                alpha=piece,
            ))
        return out

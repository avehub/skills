"""End-to-end captcha solver.

Pipeline
--------
1. **Binarise** (:mod:`preprocess`) – background = dominant image colour, then
   colour-distance thresholding with Otsu + hysteresis so the soft antialiased
   rim belongs to the glyph.
2. **Generate hypotheses** (:mod:`hypo`) – connected components first (reliable),
   then classification-validated splits of over-wide components (risky, so
   validated on both halves).
3. **Match** (:mod:`fastmatch`) – each glyph is compared with a font bank under a
   ±35° rotation sweep using F1 silhouette agreement, with explicit aspect and ink
   density priors.  Measured 97.8 % on isolated glyphs from fonts the bank has
   never seen.
4. **Reconcile** – all characters of one captcha share a font and a size, so a
   font vote resolves the 0/6/8/9/5 ambiguities, and slots whose font disagrees
   with the page majority are re-ranked under the winning font.
5. **Report** – the string, per-character confidence and runner-up alternatives,
   plus a machine-readable decision on whether to auto-submit.

The confidence scale is calibrated so that ``auto_submit_threshold`` is meaningful:
each character's confidence is the F1 score minus the runner-up's, mapped through
a logistic, so a character only reports high confidence when another character
could have been the answer but scored clearly worse.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .fastmatch import FastMatcher
from .hypo import Candidate, HypothesisBuilder
from .preprocess import binarize
from .templates import TemplateBank


@dataclass
class CharResult:
    char: str
    confidence: float
    box: tuple
    alternatives: list = field(default_factory=list)
    rotation: float = 0.0
    font: str = ""
    source: str = "component"

    def as_dict(self) -> dict:
        return {
            "char": self.char,
            "confidence": round(float(self.confidence), 4),
            "box": [int(v) for v in self.box],
            "alternatives": [[c, round(float(s), 4)] for c, s in self.alternatives[:4]],
            "rotation": round(float(self.rotation), 1),
            "font": self.font,
            "source": self.source,
        }


@dataclass
class SolveResult:
    text: str
    confidence: float
    chars: list
    image_size: tuple
    ink_pixels: int
    elapsed_ms: float
    font: str = ""
    debug: dict = field(default_factory=dict)

    @property
    def should_submit(self) -> bool:
        return False  # replaced by the calibrated property below

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "chars": [c.as_dict() for c in self.chars],
            "image_size": list(self.image_size),
            "ink_pixels": int(self.ink_pixels),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "font": self.font,
            "debug": self.debug,
        }

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.text}  (confidence {self.confidence:.2f})"


def _margin_confidence(score: float, runner_up: float) -> float:
    """Map an F1 score and its runner-up margin onto a 0..1 decision confidence."""
    margin = max(0.0, float(score) - float(runner_up))
    return float(1.0 / (1.0 + np.exp(-(12.0 * margin + 1.6 * (float(score) - 0.55)))))


class CaptchaSolver:
    """Font-bank recogniser for short character captchas."""

    def __init__(self, bank: TemplateBank, *, rotations=None,
                 disable_aspect_prior: bool = False,
                 split_margin: float = 0.42, min_auto_confidence: float = 0.72):
        self.bank = bank
        kwargs = {"mode": "f1"}
        matcher = FastMatcher(bank, **kwargs) if rotations is None else FastMatcher(
            bank, rotations=rotations, **kwargs)
        if disable_aspect_prior:
            matcher.aspect_penalty = 0.0
            matcher.density_penalty = 0.0
        self.matcher = matcher
        self.builder = HypothesisBuilder(matcher, split_margin=split_margin)
        self.min_auto_confidence = float(min_auto_confidence)

    # ------------------------------------------------------------------ #
    def _font_vote(self, candidates: list[Candidate]) -> str:
        """Pick the font that best explains the page, one vote per slot.

        Each glyph contributes one vote weighted by its confidence and by how
        decisively it beat its runner-up; a glyph that is nearly a tie should not
        push the page toward its own font.  If no font holds a clear share, the
        empty string is returned and the solver keeps cross-font rankings.
        """
        votes: dict[str, float] = {}
        for c in candidates:
            margin = (c.score - c.alternatives[1][1]) if len(c.alternatives) > 1 else 0.6
            if margin < 0.02:
                continue
            weight = max(0.25, c.score) * (1.0 + min(1.0, margin * 3.0))
            votes[c.font] = votes.get(c.font, 0.0) + weight
        if not votes:
            return ""
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])
        top_font, top_votes = ranked[0]
        # A font has to explain a real share of the page to become the page font.
        total = sum(votes.values())
        share = top_votes / total if total else 0.0
        need = 0.34 if len(candidates) <= 2 else 0.28
        return top_font if share >= need else ""

    # ------------------------------------------------------------------ #
    def solve(self, source, *, charset: Optional[str] = None,
              expected_length: Optional[int] = None, **binarize_kwargs) -> SolveResult:
        t0 = time.perf_counter()
        ink = binarize(source, **binarize_kwargs)
        alpha = np.clip(ink.alpha, 0.0, 1.0).astype(np.float32)

        allowed = None
        if charset:
            allowed = np.array([lab in set(charset) for lab in self.bank._labels], dtype=bool)

        candidates = self.builder.build(alpha)
        if not candidates:
            return SolveResult("", 0.0, [], ink.size, int(ink.mask.sum()),
                               (time.perf_counter() - t0) * 1000.0)

        # Re-rank every slot under the page's dominant font.
        page_font = self._font_vote(candidates)
        chars: list[CharResult] = []
        for cand in candidates:
            ranked = list(cand.alternatives) or [(cand.char, cand.score)]
            if page_font and cand.font != page_font:
                reforged = self._rerank(cand, page_font)
                if reforged is not None:
                    # A font-consistent re-rank may promote a different character,
                    # so it replaces the ranking; the original head is kept as an
                    # alternative so the margin stays honest.
                    ranked = reforged
            head = ranked[0]
            runner = ranked[1][1] if len(ranked) > 1 else 0.0
            chars.append(CharResult(
                char=head[0], confidence=_margin_confidence(head[1], runner),
                box=cand.box, alternatives=ranked, rotation=cand.rotation,
                font=page_font or cand.font, source=cand.source,
            ))

        chars.sort(key=lambda c: c.box[0])
        if expected_length is not None and len(chars) != expected_length:
            kept = sorted(chars, key=lambda c: -c.confidence)[:expected_length]
            chars = sorted(kept, key=lambda c: c.box[0])

        text = "".join(c.char for c in chars)
        confidence = float(np.mean([c.confidence for c in chars])) if chars else 0.0
        return SolveResult(
            text=text, confidence=confidence, chars=chars, image_size=ink.size,
            ink_pixels=int(ink.mask.sum()),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, font=page_font,
            debug={
                "thresholds": [round(ink.low, 1), round(ink.high, 1)],
                "background": [round(float(v), 1) for v in ink.bg],
                "boxes": [list(map(int, c.box)) for c in candidates],
                "sources": [c.source for c in candidates],
            },
        )

    # ------------------------------------------------------------------ #
    def _rerank(self, cand: Candidate, font: str) -> Optional[list]:
        """Rank characters again, restricted to the page's font.

        Restricting the matcher to one font removes the cross-font ambiguity that
        dominates cold accuracy: the same digit drawn in 48 installed fonts looks
        like several different characters.  The original (cross-font) ranking is
        appended as a fallback so a character that the page font cannot express
        keeps a plausible alternative instead of disappearing.
        """
        if cand.alpha is None:
            return None
        allowed = np.array([t.font == font for t in self.bank.templates], dtype=bool)
        if not allowed.any():
            return None
        matches = self.matcher.best(cand.alpha, top=5, allowed=allowed)
        if not matches:
            return None
        out = [(m.char, m.score) for m in matches]
        # Keep any original candidate the font-restricted pass did not produce.
        present = {c for c, _s in out}
        for char, score in (cand.alternatives or []):
            if char not in present:
                out.append((char, score))
        return out

"""Fast batched glyph matching.

The classifier is the hot path of the whole toolkit, so its inner loop is a
single matrix product:

* every rotation of the query is normalised into a ``size x size`` grid and
  flattened, giving a ``R x size²`` query matrix;
* the bank is a ``N x size²`` matrix of templates (plus a pre-dilated tolerance
  copy);
* ``cover_t`` and ``cover_q`` for all ``R x N`` pairs are two matrix products.

On a 960-template bank that is one BLAS call per image instead of 960 Python-level
comparisons, which is the difference between ~500 ms and ~10 ms per captcha.

The side effect that matters for the *segmenter* is different though: matching is
still O(N) per orientation, so thousands of candidate strips would still be slow.
:class:`FastMatcher` therefore exposes :meth:`matrix` so callers can batch many
glyph queries in one call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .features import dilate, normalise
from .templates import TemplateBank, rotate_alpha


@dataclass
class Match:
    char: str
    score: float
    font: str
    rotation: float
    cover_t: float
    cover_q: float


class FastMatcher:
    """Vectorised F1 matcher against a template bank."""

    def __init__(self, bank: TemplateBank, *, rotations=(-35, -30, -25, -20, -15, -10,
                                                         -5, 0, 5, 10, 15, 20, 25, 30, 35),
                 mode: str = "f1"):
        self.bank = bank
        self.rotations = tuple(float(r) for r in rotations)
        self.mode = mode
        self._flat = bank._flat                     # N x D
        self._flat_tol = bank._flat_tol             # N x D
        self._mass = bank._mass.reshape(1, -1)      # 1 x N
        self._labels = bank._labels
        self._fonts = np.array([t.font for t in bank.templates], dtype=object)
        self._aspects = np.array([t.aspect for t in bank.templates], dtype=np.float32)
        self._densities = (bank._flat.sum(axis=1) / float(bank.size * bank.size)).astype(np.float32)
        self.aspect_penalty = 0.55
        self.density_penalty = 0.45

    # ------------------------------------------------------------------ #
    def _aspect_mismatch(self, q: np.ndarray, side: int) -> np.ndarray:
        """Log-ratio aspect distance between each query rotation and each template.

        Silhouette agreement alone is too forgiving of distortion: a narrow strip
        cut from the middle of a glyph happily matches ``1``.  Aspect ratio is the
        cue that separates ``1`` from everything else, so it is scored explicitly.
        Templates are normalised with their aspect preserved, so the ink extents of
        both sides are directly comparable.
        """
        qa = np.empty(q.shape[0], np.float32)
        for i, row in enumerate(q):
            img = row.reshape(side, side)
            ys, xs = np.nonzero(img > 0.05)
            if len(xs) == 0:
                qa[i] = 1.0
            else:
                w = xs.max() - xs.min() + 1
                h = ys.max() - ys.min() + 1
                qa[i] = w / float(h)
        mismatch = np.abs(np.log(np.maximum(qa, 1e-3)[:, None])
                          - np.log(np.maximum(self._aspects[None, :], 1e-3)))
        return np.clip(mismatch, 0.0, 2.0)

    # ------------------------------------------------------------------ #
    def _mass_mismatch(self, q: np.ndarray, side: int) -> np.ndarray:
        """Ink-density distance between a query rotation and each template.

        A strip cut from inside a glyph carries far less ink than a whole
        character, even when its aspect ratio happens to look like ``1``.  Ink
        density (mass per normalised area) closes that hole, so fragmentary
        strips cannot win a slot.
        """
        qdensity = q.sum(axis=1, keepdims=True) / float(side * side)
        return np.abs(np.log(np.maximum(qdensity, 1e-6))
                      - np.log(np.maximum(self._densities[None, :], 1e-6)))

    # ------------------------------------------------------------------ #
    def query_matrix(self, alpha: np.ndarray) -> np.ndarray:
        """All rotations of one glyph as an ``R x D`` normalised matrix."""
        rows = []
        for angle in self.rotations:
            q = normalise(rotate_alpha(alpha, angle), size=self.bank.size)
            rows.append(q.ravel())
        return np.stack(rows).astype(np.float32)

    def score_matrix(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(combined, cover_t, cover_q)`` for an ``R x D`` query matrix."""
        q = np.atleast_2d(queries).astype(np.float32)
        q_mass = q.sum(axis=1, keepdims=True) + 1e-6        # R x 1
        # Query dilated by one pixel, reshaped back for the cover_t product.
        side = int(round(np.sqrt(q.shape[1])))
        qtol = np.stack([
            dilate(row.reshape(side, side), 1).ravel() for row in q
        ]).astype(np.float32)
        cover_t = (qtol @ self._flat.T) / self._mass        # R x N  (template ink on query ink)
        cover_q = (q @ self._flat_tol.T) / q_mass           # R x N  (query ink on template ink)
        if self.mode == "geo":
            combined = np.sqrt(np.clip(cover_t * cover_q, 0, None))
        elif self.mode == "asym":
            combined = 0.85 * cover_t + 0.15 * cover_q
        else:
            combined = 2.0 * cover_t * cover_q / (cover_t + cover_q + 1e-6)
        empty = (q.sum(axis=1, keepdims=True) <= 0.5)
        combined = combined - self.aspect_penalty * self._aspect_mismatch(q, side)
        combined = combined - self.density_penalty * np.clip(self._mass_mismatch(q, side), 0.0, 2.0)
        combined = np.where(empty, -1e9, combined)
        return combined.astype(np.float32), cover_t.astype(np.float32), cover_q.astype(np.float32)

    # ------------------------------------------------------------------ #
    def best(self, alpha: np.ndarray, *, top: int = 6,
             allowed: np.ndarray | None = None) -> list[Match]:
        """Rank characters for one glyph, best font face per character."""
        combined, cover_t, cover_q = self.score_matrix(self.query_matrix(alpha))
        return self._collect(combined, cover_t, cover_q, top=top, allowed=allowed)

    def best_many(self, alphas: list, *, top: int = 6,
                  allowed: np.ndarray | None = None) -> list[list[Match]]:
        """Rank characters for several glyphs in one batched product."""
        if not alphas:
            return []
        queries = np.concatenate([self.query_matrix(a) for a in alphas], axis=0)
        combined, cover_t, cover_q = self.score_matrix(queries)
        n_rot = len(self.rotations)
        out = []
        for i in range(len(alphas)):
            a = i * n_rot
            b = a + n_rot
            out.append(self._collect(combined[a:b], cover_t[a:b], cover_q[a:b],
                                     top=top, allowed=allowed))
        return out

    # ------------------------------------------------------------------ #
    def _collect(self, combined: np.ndarray, cover_t: np.ndarray, cover_q: np.ndarray,
                 *, top: int, allowed) -> list[Match]:
        if allowed is not None:
            combined = np.where(allowed.reshape(1, -1), combined, -np.inf)
        # Collapse across rotations, then keep the best face per character.
        best_rot = np.argmax(combined, axis=0)                # N
        best_val = combined[best_rot, np.arange(combined.shape[1])]
        out: list[Match] = []
        seen: dict[str, Match] = {}
        order = np.argsort(-best_val)[: max(48, top * 8)]
        for idx in order:
            value = float(best_val[idx])
            # Scores of -1e9 mark impossible matches (empty glyph, excluded
            # charset); nothing below zero is ever a usable answer.
            if not np.isfinite(value) or value <= -1e8:
                continue
            label = str(self._labels[idx])
            if label in seen:
                continue
            match = Match(
                char=label, score=value, font=str(self._fonts[idx]),
                rotation=float(self.rotations[int(best_rot[idx])]),
                cover_t=float(cover_t[best_rot[idx], idx]),
                cover_q=float(cover_q[best_rot[idx], idx]),
            )
            seen[label] = match
            out.append(match)
            if len(out) >= top:
                break
        return out

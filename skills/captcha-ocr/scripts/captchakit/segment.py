"""Interference-robust glyph segmentation for small captchas.

Two cases must be handled:

1. *Touching glyphs* – several characters are rendered so close that their ink
   merges into one connected component.  These are split with a vertical
   projection search that repeatedly finds the weakest cut inside a component.
2. *Overlapping glyphs* – one character is partly drawn over another (the
   samples' right-hand pairs).  Connected components cannot recover that; a
   separate template-guided search in :mod:`captchakit.solver` proposes glyph
   placements, so this module only reports boxes and lets the solver refine.

Nothing here assumes a fixed character count: the segmenter proposes boxes and
the solver scores placements.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Connected components
# --------------------------------------------------------------------------- #
def label_components(mask: np.ndarray, *, eight: bool = True) -> tuple[np.ndarray, int]:
    """Label 8- (or 4-) connected foreground components without SciPy."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    count = 0
    neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    if not eight:
        neighbours = neighbours[:4]
    for y0 in range(h):
        row = mask[y0]
        if not row.any():
            continue
        for x0 in np.nonzero(row & (labels[y0] == 0))[0]:
            count += 1
            labels[y0, x0] = count
            queue = deque([(y0, int(x0))])
            while queue:
                cy, cx = queue.popleft()
                for dy, dx in neighbours:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = count
                        queue.append((ny, nx))
        # Guard: a mask with an enormous number of specks is noise, not glyphs.
        if count > w * h // 3:
            break
    return labels, count


def bbox(region: np.ndarray) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of the non-zero pixels; ``(0, 0, 0, 0)`` when empty."""
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def count_holes(mask: np.ndarray, min_area: int = 2) -> list[int]:
    """Areas of enclosed background regions (holes) inside a glyph shape."""
    m = np.pad(np.asarray(mask, bool), 1, constant_values=False)
    labels, count = label_components(~m)
    outer = labels[0, 0]
    holes: list[int] = []
    for index in range(1, count + 1):
        if index == outer:
            continue
        area = int((labels == index).sum())
        if area >= min_area:
            holes.append(area)
    return holes


@dataclass
class GlyphBox:
    """A proposed glyph region in image coordinates."""

    box: tuple[int, int, int, int]
    source: str = "component"  # component | split | merged
    confidence: float = 1.0
    pixels: Optional[np.ndarray] = None  # boolean mask, only inside ``box``
    label: Optional[str] = None

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    def centre(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)


# --------------------------------------------------------------------------- #
# Projection splitting
# --------------------------------------------------------------------------- #
def _split_once(mask: np.ndarray, min_piece: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
    bx = bbox(mask)
    if bx == (0, 0, 0, 0):
        return None
    width = bx[2] - bx[0]
    if width < 2 * min_piece:
        return None

    cols = mask.sum(axis=0)[bx[0]:bx[2]].astype(np.float64)

    if cols.min() == 0:
        # Background column already separates the ink: cut at the widest run.
        zeros = np.nonzero(cols == 0)[0]
        runs = np.split(zeros, np.nonzero(np.diff(zeros) != 1)[0] + 1)
        run = max(runs, key=len)
        cut = int(run[len(run) // 2]) + bx[0]
    else:
        smooth = np.convolve(cols, np.ones(3) / 3.0, mode="same")
        lo = max(1, int(width * 0.2))
        hi = width - lo
        if hi <= lo:
            return None
        cut = lo + int(np.argmin(smooth[lo:hi])) + bx[0]

    left = mask.copy()
    right = mask.copy()
    left[:, cut:] = False
    right[:, :cut] = False
    lb, rb = bbox(left), bbox(right)
    if lb == (0, 0, 0, 0) or rb == (0, 0, 0, 0):
        return None
    if lb[2] - lb[0] < min_piece or rb[2] - rb[0] < min_piece:
        return None
    if int(left.sum()) < min_piece * 2 or int(right.sum()) < min_piece * 2:
        return None
    return left, right


def _projection_split(mask: np.ndarray, min_piece: int = 6, depth: int = 6) -> list[np.ndarray]:
    """Recursively cut a component at its weakest vertical ink valley."""
    pieces = [np.asarray(mask, bool)]
    for _ in range(depth):
        grown = False
        out: list[np.ndarray] = []
        for piece in pieces:
            result = _split_once(piece, min_piece)
            if result is None:
                out.append(piece)
                continue
            out.extend(result)
            grown = True
        pieces = out
        if not grown:
            break
    return pieces


def segment(mask: np.ndarray, *, min_area: int = 20, min_dim: int = 5,
            max_pieces: int = 10) -> list[GlyphBox]:
    """Split an ink mask into ordered glyph boxes.

    Components smaller than ``min_area`` are dropped as noise; wide components
    are split recursively.  Boxes are returned left-to-right.
    """
    labels, count = label_components(mask)
    boxes: list[GlyphBox] = []
    for index in range(1, count + 1):
        comp_mask = labels == index
        if int(comp_mask.sum()) < min_area:
            continue
        bx = bbox(comp_mask)
        if bx[2] - bx[0] < min_dim or bx[3] - bx[1] < min_dim:
            continue
        width = bx[2] - bx[0]
        height = bx[3] - bx[1]
        # Only over-wide components are candidates for a merge; tall thin ones
        # (e.g. "1") must not be cut.
        pieces = [comp_mask]
        if width > 1.6 * height:
            pieces = _projection_split(comp_mask, min_piece=max(5, int(height * 0.25)))
        if len(pieces) > max_pieces:
            pieces = [comp_mask]
        for piece in pieces:
            pb = bbox(piece)
            if pb == (0, 0, 0, 0):
                continue
            pa = int(piece.sum())
            if pa < min_area // 2 or pb[2] - pb[0] < min_dim or pb[3] - pb[1] < min_dim:
                continue
            boxes.append(
                GlyphBox(
                    box=pb,
                    source="split" if len(pieces) > 1 else "component",
                    pixels=piece[pb[1]:pb[3], pb[0]:pb[2]],
                )
            )
    boxes.sort(key=lambda g: g.box[0])

    if boxes:
        widths = np.array([b.width for b in boxes], dtype=np.float64)
        heights = np.array([b.height for b in boxes], dtype=np.float64)
        median_h = float(np.median(heights))
        for box in boxes:
            # A box noticeably wider than the typical glyph is a suspected merge.
            ratio = box.width / max(box.height, 1)
            typical = float(np.median(widths / np.maximum(heights, 1)))
            box.confidence = float(np.clip(typical / max(ratio, 1e-3), 0.2, 1.0))
            if box.width > 1.5 * median_h and box.source == "component":
                box.source = "merged"
    return boxes

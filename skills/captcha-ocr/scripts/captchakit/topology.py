"""Second-opinion scoring: shape topology (hole count) at the glyph's own scale.

Silhouette matching confuses characters that differ only by a small stroke:
``3``/``8`` (an extra waist stroke), ``2``/``3`` (a curved tail), ``6``/``0``.
Topology settles most of these: the number of enclosed background regions is
very stable at the resolution a captcha is drawn at.

The prior is *scale aware*: a candidate character is rendered in its winning
font at the query glyph's height, and its hole count is compared to the query's.
Comparing at the same scale avoids expecting two holes from ``8`` when the
image is only 20 px tall and the holes have merged.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .segment import count_holes


def holes_of_mask(mask: np.ndarray, min_area: int = 2) -> int:
    return len(count_holes(mask, min_area=min_area))


def holes_of_alpha(alpha: np.ndarray, threshold: float = 0.4, rel_area: float = 0.004) -> int:
    """Hole count of a soft alpha map, ignoring specks below a relative area."""
    a = np.asarray(alpha, np.float32)
    area = max(2, int(a.size * rel_area))
    return holes_of_mask(a > threshold, min_area=area)


def render_at_height(alpha: np.ndarray, height: int) -> np.ndarray:
    """Resize a template so its *ink* is exactly ``height`` pixels tall."""
    from .templates import ink_bbox

    x0, y0, x1, y1 = ink_bbox(alpha)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), np.float32)
    crop = alpha[y0:y1, x0:x1]
    scale = height / float(y1 - y0)
    nh = max(1, int(round(crop.shape[0] * scale)))
    nw = max(1, int(round(crop.shape[1] * scale)))
    im = Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8), "L")
    im = im.resize((nw, nh), Image.BILINEAR)
    result = np.asarray(im, np.float32) / 255.0
    # Antialiasing shrinks the effective stroke; captcha text is drawn heavy.
    return result


class TopologyPrior:
    """Reward candidate characters whose hole count matches the query's."""

    def __init__(self, bonus: float = 0.05, penalty: float = 0.075, min_height: int = 10):
        self.bonus = float(bonus)
        self.penalty = float(penalty)
        self.min_height = int(min_height)

    def query_holes(self, alpha: np.ndarray) -> int:
        if alpha.shape[0] < self.min_height or alpha.shape[1] < self.min_height:
            return -1
        return holes_of_alpha(alpha)

    def expected(self, template_alpha: np.ndarray, height: int) -> int:
        rendered = render_at_height(template_alpha, int(max(8, round(height))))
        if rendered.size == 0:
            return -1
        return holes_of_alpha(rendered)

    def adjust(self, scores: dict[str, float], template_for: dict[str, np.ndarray],
               alpha: np.ndarray) -> dict[str, float]:
        """Apply the hole-count prior in place and return the adjusted scores."""
        query_holes = self.query_holes(alpha)
        if query_holes < 0:
            return scores
        height = alpha.shape[0]
        for char, score in list(scores.items()):
            tpl = template_for.get(char)
            if tpl is None:
                continue
            expected = self.expected(tpl, height)
            if expected < 0:
                continue
            if expected == query_holes:
                scores[char] = score + self.bonus
            elif abs(expected - query_holes) >= 1:
                scores[char] = score - self.penalty * min(2, abs(expected - query_holes))
        return scores


# --------------------------------------------------------------------------- #
# Hole geometry (position + size), not just count
# --------------------------------------------------------------------------- #
def hole_stats(mask: np.ndarray, min_area: int = 2) -> list[tuple[float, float, float]]:
    """Enclosed regions as ``(cx, cy, area_ratio)`` in normalised glyph space.

    ``cx``/``cy`` are 0..1 positions inside the glyph's ink box and ``area_ratio``
    is the hole's area as a fraction of the ink box.  Position is what separates
    ``3`` from ``5`` and ``2`` from ``4`` at small sizes.
    """
    from .segment import label_components

    m = np.asarray(mask, bool)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return []
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    padded = np.pad(m, 1, constant_values=False)
    labels, count = label_components(~padded)
    outer = labels[0, 0]
    out = []
    for i in range(1, count + 1):
        if i == outer:
            continue
        hole = labels == i
        area = int(hole.sum())
        if area < min_area:
            continue
        hy, hx = np.nonzero(hole)
        cx = (float(hx.mean()) - 1 - x0) / w
        cy = (float(hy.mean()) - 1 - y0) / h
        out.append((round(cx, 3), round(cy, 3), round(area / float(w * h), 4)))
    out.sort(key=lambda t: -t[2])
    return out


def _render_hole_stats(font_path: str, index: int, char: str, height: int
                       ) -> list[tuple[float, float, float]]:
    """Hole geometry of ``char`` rendered at ``height`` pixels, cropped to ink."""
    from PIL import Image, ImageDraw, ImageFilter

    from .fonts import FontSpec, load_font

    try:
        font = load_font(FontSpec(path=font_path, index=index, name=font_path), height)
    except Exception:
        return []
    canvas = Image.new("L", (height * 3, height * 3), 0)
    try:
        ImageDraw.Draw(canvas).text((height, height * 2), char, fill=255, font=font,
                                    anchor="ls")
    except Exception:
        return []
    alpha = np.asarray(canvas, np.float32) / 255.0
    ys, xs = np.nonzero(alpha > 0.05)
    if len(xs) == 0:
        return []
    crop = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # Small captcha glyphs are heavily antialiased; threshold proportionally.
    area = max(2, int(crop.size * 0.01))
    return hole_stats(crop > 0.35, min_area=area)


def geometry_penalty(query: np.ndarray, expected: list[tuple[float, float, float]],
                     weight: float = 0.16) -> tuple[float, str]:
    """Penalty for hole-geometry mismatch between the query glyph and a candidate.

    Returns ``(penalty, reason)``.  The rules encode what distinguishes the pairs
    that silhouette matching cannot separate.
    """
    q = hole_stats(query > 0.35, min_area=max(2, int(query.size * 0.010)))
    penalty = 0.0
    reason = ""

    if not q and not expected:
        return 0.0, ""
    if not q and expected:
        # The query shows no enclosed region where the candidate has a big one:
        # almost always a different character family.
        big = [e for e in expected if e[2] > 0.02]
        if big:
            return weight * 1.6, "missing hole"
        return weight * 0.5, "small hole missing"
    if q and not expected:
        big = [e for e in q if e[2] > 0.02]
        if big:
            return weight * 1.6, "unexpected hole"
        return weight * 0.5, "extra small hole"

    # Both have holes: compare position of the largest hole.
    q_big = max(q, key=lambda t: t[2])
    e_big = max(expected, key=lambda t: t[2])
    dist = abs(q_big[0] - e_big[0]) + abs(q_big[1] - e_big[1])
    if dist > 0.45:
        return weight * 1.4, f"hole moved {dist:.2f}"
    if dist > 0.25:
        penalty += weight * 0.7
        reason = f"hole offset {dist:.2f}"
    # Hole count beyond one is meaningful for 8/6/9/0.
    if abs(len(q) - len(expected)) >= 1:
        penalty += weight * 1.1
        reason = reason or "hole count"
    return penalty, reason

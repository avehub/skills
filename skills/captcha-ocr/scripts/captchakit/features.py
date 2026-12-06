"""Glyph descriptors and fast matching primitives.

Everything is implemented with ``numpy`` only (no SciPy/OpenCV) so the toolkit
runs on a bare Python installation.  The primitives are:

* ``normalise`` – crop a soft alpha bitmap to its ink bbox and resample it to a
  fixed square grid, keeping the aspect ratio (stroke thickness and aspect are
  what separate ``1`` from ``0``).
* ``dilate``  – a Chebyshev max-pool used as the 1-pixel tolerance region.
* ``score_map`` – an all-positions "coverage minus violation" score used by the
  template-guided search that resolves overlapping glyphs.
"""

from __future__ import annotations

import numpy as np

from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def ink_bbox(alpha: np.ndarray, threshold: float = 0.05) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of ink above ``threshold``."""
    ys, xs = np.nonzero(alpha > threshold)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def crop_alpha(alpha: np.ndarray, pad: int = 0) -> np.ndarray:
    """Crop to ink, optionally padding with zeros."""
    x0, y0, x1, y1 = ink_bbox(alpha)
    if x1 == x0 or y1 == y0:
        return np.zeros((0, 0), np.float32)
    h, w = alpha.shape
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    return np.asarray(alpha[y0:y1, x0:x1], np.float32)


def resize_bilinear(alpha: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize of a float alpha map (no Pillow dependency here)."""
    h, w = alpha.shape
    if h == height and w == width:
        return alpha.astype(np.float32)
    ys = (np.arange(height) + 0.5) * (h / height) - 0.5
    xs = (np.arange(width) + 0.5) * (w / width) - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0).astype(np.float32)[:, None]
    fx = (xs - x0).astype(np.float32)[None, :]
    a = alpha[y0][:, x0]
    b = alpha[y0][:, x1]
    c = alpha[y1][:, x0]
    d = alpha[y1][:, x1]
    top = a * (1 - fx) + b * fx
    bottom = c * (1 - fx) + d * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def normalise(alpha: np.ndarray, size: int = 20, pad_ratio: float = 0.06,
              keep_aspect: bool = True) -> np.ndarray:
    """Resample an ink map into a fixed ``size x size`` grid.

    ``keep_aspect`` scales both dimensions by the same factor and centres the
    glyph, which keeps ``1`` thin and ``0`` round.  ``False`` stretches to fill
    the grid (useful when the renderer always uses the same glyph metrics).
    """
    crop = crop_alpha(alpha)
    if crop.size == 0:
        return np.zeros((size, size), np.float32)
    h, w = crop.shape
    pad = max(1, int(round(size * pad_ratio)))
    inner = max(2, size - 2 * pad)
    out = np.zeros((size, size), np.float32)
    if keep_aspect:
        scale = inner / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = resize_bilinear(crop, nh, nw)
        oy = (size - nh) // 2
        ox = (size - nw) // 2
        out[oy:oy + nh, ox:ox + nw] = resized
    else:
        out[pad:pad + inner, pad:pad + inner] = resize_bilinear(crop, inner, inner)
    return out


def dilate(alpha: np.ndarray, step: int = 1) -> np.ndarray:
    """Chebyshev (square) dilation by ``step`` pixels.

    Separable: grow horizontally first, then vertically *from the grown result*.
    Doing both axes on the original would produce a plus shape rather than the
    ``(2·step+1)²`` square neighbourhood.
    """
    out = np.asarray(alpha, np.float32)
    step = int(step)
    if step <= 0:
        return out
    # Horizontal pass.
    for i in range(1, step + 1):
        o = out.copy()
        o[:, i:] = np.maximum(o[:, i:], out[:, :-i])
        o[:, :-i] = np.maximum(o[:, :-i], out[:, i:])
        out = o
    # Vertical pass on the result of the horizontal pass.
    for i in range(1, step + 1):
        o = out.copy()
        o[i:, :] = np.maximum(o[i:, :], out[:-i, :])
        o[:-i, :] = np.maximum(o[:-i, :], out[i:, :])
        out = o
    return out


def box_blur(alpha: np.ndarray, radius: int = 1) -> np.ndarray:
    """Separable box blur (softens templates into a sub-pixel tolerance band)."""
    if radius <= 0:
        return np.asarray(alpha, np.float32)
    a = np.asarray(alpha, np.float32)
    if a.size == 0:
        return a
    k = 2 * radius + 1
    padded = np.pad(a, ((0, 0), (radius, radius)), mode="edge")
    cum = np.cumsum(padded, axis=1)
    cum = np.pad(cum, ((0, 0), (1, 0)))
    a = (cum[:, k:] - cum[:, :-k]) / k
    padded = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
    cum = np.cumsum(padded, axis=0)
    cum = np.pad(cum, ((1, 0), (0, 0)))
    return ((cum[k:] - cum[:-k]) / k).astype(np.float32)


# --------------------------------------------------------------------------- #
# Matching primitives
# --------------------------------------------------------------------------- #
def _windows(image: np.ndarray, th: int, tw: int) -> np.ndarray:
    return sliding_window_view(np.asarray(image, np.float32), (th, tw))


def cover_map(image_alpha: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Map of ``template`` ink mass covered by image ink, at every offset."""
    tpl = np.asarray(template, np.float32)
    th, tw = tpl.shape
    mass = float(tpl.sum()) + 1e-6
    win = _windows(np.minimum(1.0, np.asarray(image_alpha, np.float32) * 1.6), th, tw)
    return np.einsum("ijkl,kl->ij", win, tpl, optimize=True) / mass


def violation_map(tolerance: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Map of ``template`` ink mass landing outside the tolerance region."""
    tpl = np.asarray(template, np.float32)
    th, tw = tpl.shape
    mass = float(tpl.sum()) + 1e-6
    win = _windows(np.minimum(1.0, np.asarray(tolerance, np.float32) * 2.0), th, tw)
    covered = np.einsum("ijkl,kl->ij", win, tpl, optimize=True) / mass
    return 1.0 - covered


def score_map(image_alpha: np.ndarray, tolerance: np.ndarray, template: np.ndarray,
              lam: float = 0.9) -> np.ndarray:
    """``cover - lam * violation`` for every valid top-left placement.

    The asymmetry is deliberate: a glyph hidden behind another may lack support
    (no cost), but drawing template ink where the image is truly empty is
    penalised, so a wrong shape cannot "borrow" a neighbour's stroke.
    """
    return (cover_map(image_alpha, template)
            - lam * violation_map(tolerance, template)).astype(np.float32)


def placement_score(image_alpha: np.ndarray, tolerance: np.ndarray, template: np.ndarray,
                    offset: tuple[int, int], lam: float = 0.9) -> float:
    """Scalar version of :func:`score_map` for one placement."""
    x, y = offset
    tpl = np.asarray(template, np.float32)
    th, tw = tpl.shape
    h, w = image_alpha.shape
    if y < 0 or x < 0 or y + th > h or x + tw > w:
        return -1e9
    mass = float(tpl.sum()) + 1e-6
    patch = np.minimum(1.0, np.asarray(image_alpha[y:y + th, x:x + tw], np.float32) * 1.6)
    tol = np.minimum(1.0, np.asarray(tolerance[y:y + th, x:x + tw], np.float32) * 2.0)
    cover = float((tpl * patch).sum()) / mass
    violation = float((tpl * (1.0 - tol)).sum()) / mass
    return cover - lam * violation


def ncc(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of a template over an image (score map)."""
    img = np.asarray(image, np.float32)
    tpl = np.asarray(template, np.float32)
    th, tw = tpl.shape
    if th > img.shape[0] or tw > img.shape[1]:
        return np.zeros((0, 0), np.float32)
    win = _windows(img, th, tw)
    tmean = float(tpl.mean())
    tnorm = tpl - tmean
    tenergy = float(np.sqrt((tnorm ** 2).sum())) + 1e-6
    win_mean = win.mean(axis=(2, 3))
    centred = win - win_mean[:, :, None, None]
    win_energy = np.sqrt((centred ** 2).sum(axis=(2, 3))) + 1e-6
    cross = np.einsum("ijkl,kl->ij", centred, tnorm, optimize=True)
    return (cross / (tenergy * win_energy)).astype(np.float32)


def hole_count(mask: np.ndarray, min_area: int = 2) -> int:
    """Number of enclosed background regions – a cheap shape prior."""
    from .segment import count_holes

    return len(count_holes(mask, min_area=min_area))

"""Colour-aware binarisation for small graphical captchas.

The module depends only on ``numpy`` and ``Pillow``.  It turns a captcha image
into:

* ``mask``  – a boolean ink mask,
* ``alpha`` – a soft ink coverage map in ``[0, 1]`` (better than a hard mask for
  template matching),
* ``bg``    – the estimated background colour.

Design notes
------------
Captcha images are usually drawn as coloured text over a light background and
are surrounded by a page frame of a *different* light colour.  Estimating the
background from border pixels therefore fails; instead the dominant colour of
the whole image is used, which is robust for these images (the background
covers most of the area).

Pixels are then scored by their distance to that background colour and
thresholded with Otsu's method.  A two-level hysteresis keeps the faint
anti-aliased rim of the glyphs without pulling in the page frame.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
from PIL import Image

ArrayLike = Union[str, bytes, bytearray, Image.Image, np.ndarray]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def to_rgb(source: ArrayLike) -> np.ndarray:
    """Return an ``H x W x 3`` float32 RGB array for any supported input."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"unsupported array shape: {arr.shape}")
        if arr.dtype == np.uint8:
            return arr.astype(np.float32)
        return arr.astype(np.float32)
    if isinstance(source, Image.Image):
        im = source
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.float32)
    if isinstance(source, (bytes, bytearray)):
        im = Image.open(io.BytesIO(source))
        return np.asarray(im.convert("RGB"), dtype=np.float32)
    with Image.open(source) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def to_pil(source: ArrayLike) -> Image.Image:
    """Return a ``PIL.Image`` for any supported input."""
    if isinstance(source, Image.Image):
        return source if source.mode == "RGB" else source.convert("RGB")
    if isinstance(source, np.ndarray):
        return Image.fromarray(np.clip(to_rgb(source), 0, 255).astype(np.uint8), "RGB")
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source)).convert("RGB")
    with Image.open(source) as im:
        return im.convert("RGB")


# --------------------------------------------------------------------------- #
# Colour statistics
# --------------------------------------------------------------------------- #
def dominant_color(rgb: np.ndarray) -> np.ndarray:
    """Return the most frequent colour (median refined), as float32 RGB."""
    arr = np.clip(rgb, 0, 255).astype(np.uint16)
    packed = (
        (arr[..., 0] >> 3) << 10 | (arr[..., 1] >> 3) << 5 | (arr[..., 2] >> 3)
    )
    counts = np.bincount(packed.ravel(), minlength=1024)
    best = int(counts.argmax())
    pixels = rgb.reshape(-1, 3)
    keys = packed.ravel()
    members = pixels[keys == best]
    if len(members) > 4096:  # avoid paying for a huge median on big images
        members = members[:: max(1, len(members) // 4096)]
    return np.median(members, axis=0).astype(np.float32)


def _otsu(values: np.ndarray, bins: int = 256) -> int:
    """Otsu threshold for a non-negative array; returns an index in ``bins``."""
    vals = np.clip(values, 0, None)
    hi = float(vals.max())
    if hi <= 0:
        return 0
    idx = np.clip((vals / hi * (bins - 1)).round().astype(np.int32), 0, bins - 1)
    hist = np.bincount(idx.ravel(), minlength=bins).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu = np.cumsum(hist * np.arange(bins))
    m0 = np.divide(mu, w0, out=np.zeros(bins), where=w0 > 0)
    m1 = np.divide(mu[-1] - mu, w1, out=np.zeros(bins), where=w1 > 0)
    var = w0 * w1 * (m0 - m1) ** 2
    return int(np.argmax(var))


def _dilate4(mask: np.ndarray) -> np.ndarray:
    """4-neighbour dilation without SciPy."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


@dataclass
class InkImage:
    """Binarisation result.

    Attributes
    ----------
    rgb: original image as float32 RGB.
    bg: estimated background colour.
    distance: per-pixel colour distance to ``bg``.
    mask: hard boolean ink mask (hysteresis grown).
    alpha: soft ink coverage, equal to 1 inside the core and ramps down to 0
        at the outer threshold.
    low, high: the two thresholds actually used (distance units).
    """

    rgb: np.ndarray
    bg: np.ndarray
    distance: np.ndarray
    mask: np.ndarray
    alpha: np.ndarray
    low: float
    high: float

    @property
    def size(self) -> tuple[int, int]:
        return int(self.rgb.shape[1]), int(self.rgb.shape[0])


def binarize(
    source: ArrayLike,
    *,
    bg: Optional[np.ndarray] = None,
    threshold_scale: float = 1.0,
    min_threshold: float = 40.0,
    grow: int = 3,
) -> InkImage:
    """Binarise a captcha image.

    Parameters
    ----------
    source: path, bytes, PIL image or numpy array.
    bg: override the background colour (useful for batched video frames).
    threshold_scale: multiply the automatic Otsu threshold (>1 keeps less ink).
    min_threshold: floor for the "core" threshold in RGB distance units.
    grow: hysteresis passes; ``0`` disables the soft rim.
    """
    rgb = to_rgb(source)
    if rgb.size == 0:
        raise ValueError("empty image")
    if bg is None:
        bg = dominant_color(rgb)
    bg = np.asarray(bg, dtype=np.float32).reshape(3)

    dist = np.linalg.norm(rgb - bg, axis=2)
    auto = float(_otsu(dist))
    high = max(auto * threshold_scale, min_threshold)
    high = min(high, float(dist.max()) * 0.95 + 1e-6)
    low = max(high * 0.55, 0.0)

    core = dist >= high
    if grow and low > 0:
        region = dist >= low
        for _ in range(int(grow)):
            expanded = core | (_dilate4(core) & region)
            if np.array_equal(expanded, core):
                break
            core = expanded

    alpha = np.clip((dist - low) / max(high - low, 1e-6), 0.0, 1.0) * core
    return InkImage(
        rgb=rgb,
        bg=bg,
        distance=dist,
        mask=core,
        alpha=alpha.astype(np.float32),
        low=float(low),
        high=float(high),
    )


def crop_to_alpha(alpha: np.ndarray, margin: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop ``alpha`` to its non-zero bounding box; returns ``(crop, box)``."""
    ys, xs = np.nonzero(alpha)
    if len(xs) == 0:
        return alpha[:0, :0], (0, 0, 0, 0)
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    if margin:
        h, w = alpha.shape
        x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
        x1, y1 = min(w, x1 + margin), min(h, y1 + margin)
    return alpha[y0:y1, x0:x1], (x0, y0, x1, y1)

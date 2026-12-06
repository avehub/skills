"""Synthetic captcha generator for benchmarking and self-supervision.

The two provided samples share a style: a short 3-4 character code, a solid
saturated colour on a near-white background, heavy antialiasing (the images look
like screenshots of something rendered much smaller), a random per-character
rotation of up to ~30°, and characters that frequently touch or overlap.

The generator reproduces that style from arbitrary fonts, so the recogniser can be
measured on *held-out* fonts it has never seen.  That is the only honest way to
estimate accuracy on a new website.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .fonts import FontSpec, load_font


@dataclass
class SynthConfig:
    chars: str = "0123456789"
    length_min: int = 3
    length_max: int = 4
    glyph_min: int = 17          # glyph ink height in FINAL image pixels
    glyph_max: int = 27
    rotate_max: float = 32.0
    overlap: float = 0.12        # fraction of glyph advance taken back (moderate)
    blur: float = 0.75           # gaussian radius on the final image
    bg: tuple = (243, 251, 254)
    border: Optional[tuple] = (230, 230, 230)
    width: int = 130
    height: int = 55
    y_centre: float = 0.48
    alpha_jitter: float = 0.10   # ink colour jitter


GLYPH_CANVAS = 72


def _glyph_bitmap(char: str, font, angle: float) -> Optional[np.ndarray]:
    """Render one character upright, rotate it, crop to its ink."""
    canvas = GLYPH_CANVAS
    img = Image.new("L", (canvas, canvas), 0)
    try:
        ImageDraw.Draw(img).text((canvas // 2, canvas * 0.72), char, fill=255,
                                 font=font, anchor="ms")
    except Exception:
        return None
    alpha = np.asarray(img, np.float32) / 255.0
    if float(alpha.max()) < 0.05:
        return None
    if abs(angle) > 0.5:
        im = Image.fromarray((alpha * 255).astype(np.uint8), "L")
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=0)
        alpha = np.asarray(im, np.float32) / 255.0
    ys, xs = np.nonzero(alpha > 0.02)
    if len(xs) == 0:
        return None
    return alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _resize(alpha: np.ndarray, h: int, w: int) -> np.ndarray:
    im = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L")
    im = im.resize((max(1, w), max(1, h)), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0


def make_captcha(labels: str, font, cfg: SynthConfig, rng: random.Random,
                 color: tuple) -> tuple[Image.Image, list[tuple]]:
    """Render one captcha.

    Returns ``(image, boxes)`` where ``boxes`` are the ink bounding boxes of each
    character *in final image coordinates*, in reading order.
    """
    W, H = cfg.width, cfg.height
    target_h = rng.uniform(cfg.glyph_min, cfg.glyph_max)

    glyphs = []
    for ch in labels:
        g = _glyph_bitmap(ch, font, rng.uniform(-cfg.rotate_max, cfg.rotate_max))
        if g is None:
            return _blank(cfg), []
        scale = target_h / max(g.shape[0], 1) * rng.uniform(0.96, 1.04)
        nh = max(4, int(round(g.shape[0] * scale)))
        nw = max(3, int(round(g.shape[1] * scale)))
        glyphs.append(_resize(g, nh, nw))

    # Horizontal layout: left-packed, then centred as a block.
    overlap_px = int(round(target_h * cfg.overlap))
    span = sum(g.shape[1] for g in glyphs) - overlap_px * max(0, len(glyphs) - 1)
    x = int(round((W - span) / 2.0))
    x = max(3, x)

    canvas = np.zeros((H, W), np.float32)
    boxes: list[tuple] = []
    for g in glyphs:
        nh, nw = g.shape
        y = int(round(H * cfg.y_centre - nh / 2.0))
        y = max(2, min(H - nh - 2, y))
        x0 = x
        x1 = x + nw
        if x1 > W - 3:
            nw = max(2, W - 3 - x0)
            g = g[:, :nw]
            x1 = x0 + nw
        if x1 <= x0 or nh <= 0:
            break
        ys, xs = np.nonzero(g > 0.02)
        if len(xs) == 0:
            x += max(2, nw - overlap_px)
            continue
        gy0, gy1 = int(ys.min()), int(ys.max()) + 1
        cy0, cy1 = y + gy0, y + gy1
        cy1 = min(H, cy1)
        region = canvas[cy0:cy1, x0:x1]
        piece = g[gy0:gy1, :][: cy1 - cy0, :]
        canvas[cy0:cy1, x0:x1] = np.maximum(region, piece)
        boxes.append((x0 + int(xs.min()), cy0, x0 + int(xs.max()) + 1, cy1))
        x += max(2, nw - int(round(overlap_px * rng.uniform(0.6, 1.0))))

    alpha = np.clip(canvas, 0, 1)
    if cfg.blur > 0:
        im = Image.fromarray((alpha * 255).astype(np.uint8), "L")
        im = im.filter(ImageFilter.GaussianBlur(cfg.blur))
        alpha = np.asarray(im, np.float32) / 255.0

    page = np.empty((H, W, 3), np.float32)
    page[:] = np.asarray(cfg.bg, np.float32).reshape(1, 1, 3)
    if cfg.border is not None:
        page[0, :] = cfg.border
        page[-1, :] = cfg.border
        page[:, 0] = cfg.border
        page[:, -1] = cfg.border
    ink_rgb = np.asarray(color, np.float32).reshape(1, 1, 3)
    a3 = alpha[..., None]
    page = page * (1 - a3) + ink_rgb * a3
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8), "RGB"), boxes


def _blank(cfg: SynthConfig) -> Image.Image:
    return Image.new("RGB", (cfg.width, cfg.height), tuple(cfg.bg))


HUE_BASES = [(40, 100, 90), (60, 40, 140), (150, 40, 60), (30, 80, 150),
             (120, 60, 25), (20, 95, 65), (95, 35, 120), (160, 90, 25)]


def palette(rng: random.Random, cfg: SynthConfig = None) -> tuple:
    """Saturated ink colour, as in the samples (teal / indigo)."""
    cfg = cfg or SynthConfig()
    base = rng.choice(HUE_BASES)
    jitter = cfg.alpha_jitter * 255
    return tuple(int(max(0, min(255, c + rng.uniform(-jitter, jitter)))) for c in base)


@dataclass
class SynthSample:
    image: Image.Image
    text: str
    boxes: list
    font: str = ""


def generate_samples(fonts: Iterable[FontSpec], count: int, cfg: Optional[SynthConfig] = None,
                     seed: int = 0, render_size: int = 56) -> list[SynthSample]:
    """Generate ``count`` labelled captchas, cycling through ``fonts``."""
    cfg = cfg or SynthConfig()
    rng = random.Random(seed)
    font_list = list(fonts)
    if not font_list:
        raise ValueError("no fonts available for synthetic generation")
    out: list[SynthSample] = []
    for i in range(count):
        spec = font_list[i % len(font_list)]
        try:
            font = load_font(spec, render_size)
        except Exception:
            continue
        length = rng.randint(cfg.length_min, cfg.length_max)
        text = "".join(rng.choice(cfg.chars) for _ in range(length))
        image, boxes = make_captcha(text, font, cfg, rng, palette(rng, cfg))
        if not boxes:
            continue
        out.append(SynthSample(image=image, text=text, boxes=boxes, font=spec.name.lower()))
    return out

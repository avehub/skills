"""Overlay rendering: show *why* the solver believes an answer.

Debugging a captcha recogniser without a visual explanation is guesswork, so every
result can be rendered as an image: each glyph box is outlined, labelled with its
character and confidence, and the background is left readable.  This is what makes
misses diagnosable in seconds and what a human reviewer needs when confirming an
answer for the learning loop.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_explanation(source, result, *, scale: int = 4, palette: bool = True) -> Image.Image:
    """Render an annotated copy of the captcha.

    ``source`` may be a path, bytes or a PIL image; ``result`` is a
    :class:`captchakit.solver.SolveResult`.  Each character box is outlined and
    annotated with its label, confidence and how the glyph was produced
    (component / split / site font).
    """
    from .preprocess import to_pil

    base = to_pil(source)
    img = base.resize((base.width * scale, base.height * scale), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    label_font = _font(max(10, 4 * scale))
    colours = [(220, 40, 40), (30, 110, 200), (30, 150, 90), (200, 120, 20),
               (140, 60, 190), (200, 60, 140)]

    for i, char in enumerate(getattr(result, "chars", [])):
        x0, y0, x1, y1 = char.box
        colour = colours[i % len(colours)]
        draw.rectangle([x0 * scale, y0 * scale, x1 * scale - 1, y1 * scale - 1],
                       outline=colour, width=max(1, scale // 2))
        caption = f"{char.char} {char.confidence:.0%}"
        draw.text((x0 * scale, max(0, y0 * scale - 4 * scale)), caption,
                  fill=colour, font=label_font)

    text = getattr(result, "text", "")
    confidence = getattr(result, "confidence", 0.0)
    banner = f"{text}  ({confidence:.0%})"
    draw.rectangle([0, img.height - 5 * scale, img.width, img.height], fill=(255, 255, 255))
    draw.text((2, img.height - 5 * scale), banner, fill=(20, 20, 20), font=label_font)
    return img


def save_explanation(path: str, source, result, **kwargs) -> str:
    image = render_explanation(source, result, **kwargs)
    image.save(path)
    return path

"""Font-derived glyph templates and the on-disk template bank.

Why fonts?
----------
A captcha renderer draws its characters with some font; that font is almost
always installed on the machine that renders it (or a close cousin is).  A bank
of digits rendered from the host's own fonts therefore covers unseen sites
without shipping any binary asset, and it needs no training data.

Matching strategy
-----------------
A template is a soft alpha bitmap normalised into a ``size x size`` grid with
aspect preserved.  Classification compares the query glyph against templates
with *two asymmetric coverage terms*:

``cover_t`` – how much template ink is supported by the query's ink, where the
query is first dilated by one pixel to absorb antialiasing.

``cover_q`` – how much query ink is supported by the template (dilated).

The asymmetric weighting (``cover_t`` heavier) is what makes the matcher
tolerant of *occlusion*: when two characters overlap, the hidden glyph's own
shape is still fully inked but it gains extra ink from the character drawn over
it.  Heavy penalty on ``cover_q`` alone would reject the correct label.

Fonts, angles, weights and sub-pixel offsets are all part of the bank, and
query-side rotation sweeps let one upright template match a slanted glyph.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .features import dilate, normalise


def _f1(cover_t: np.ndarray, cover_q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return 2.0 * cover_t * cover_q / (cover_t + cover_q + eps)


def _asym(cover_t: np.ndarray, cover_q: np.ndarray, w: float = 0.9) -> np.ndarray:
    return w * cover_t + (1.0 - w) * cover_q
from .fonts import FontSpec, discover_fonts, load_font

# Characters that are visually distinct enough to be worth a template.  A site
# usually renders a subset; ``charset`` filters the bank at solve time.
DEFAULT_CHARSET = "0123456789"
EXTRA_CHARSET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Query sweeps: the glyph is rotated to upright before normalisation.  A 5°
# step is enough: 1° differences at 20 px are sub-pixel.
ROTATIONS = tuple(float(v) for v in range(-40, 45, 5))

# Two weights (normal, thickened) model the fact that small captchas are
# usually drawn bold and then antialiased.
WEIGHTS = (0, 1)

BANK_VERSION = "b4"


@dataclass
class Template:
    char: str
    alpha: np.ndarray            # (size, size) float32, 0..1
    weight: float = 1.0          # learned templates score higher
    origin: str = "font"
    font: str = ""
    meta: Optional[dict] = None

    @property
    def aspect(self) -> float:
        x0, y0, x1, y1 = ink_bbox(self.alpha)
        if x1 <= x0 or y1 <= y0:
            return 1.0
        return (x1 - x0) / float(y1 - y0)


def ink_bbox(alpha: np.ndarray, threshold: float = 0.05) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(alpha > threshold)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def rotate_alpha(alpha: np.ndarray, degrees: float, expand: bool = True) -> np.ndarray:
    """Rotate a soft ink map (PIL convention: positive is counter-clockwise)."""
    if abs(degrees) < 1e-6:
        return alpha
    im = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8), "L")
    im = im.rotate(degrees, resample=Image.BICUBIC, expand=expand, fillcolor=0)
    return np.asarray(im, dtype=np.float32) / 255.0


def render_char_alpha(char: str, font: ImageFont.FreeTypeFont, canvas: int = 96,
                      shear: float = 0.0, weight: int = 0,
                      subpixel: tuple[float, float] = (0.0, 0.0)) -> Optional[np.ndarray]:
    """Render one character to a soft alpha bitmap.

    ``shear`` slants the glyph (italic emulation), ``weight`` dilates (+1) or
    erodes (-1) the stroke by one pixel, ``subpixel`` shifts it by a fraction of
    a pixel so that antialiasing jitter is covered by the bank.
    """
    img = Image.new("L", (canvas, canvas), 0)
    draw = ImageDraw.Draw(img)
    size = font.size
    x = canvas / 2 - size * 0.3 + subpixel[0]
    y = canvas / 2 + size * 0.35 + subpixel[1]
    draw.text((x, y), char, fill=255, font=font, anchor="ls")
    alpha = np.asarray(img, dtype=np.float32) / 255.0
    if shear:
        im = Image.fromarray((alpha * 255).astype(np.uint8), "L")
        im = im.transform(
            im.size, Image.AFFINE, (1, shear, -shear * canvas * 0.5, 0, 1, 0),
            resample=Image.BICUBIC, fillcolor=0,
        )
        alpha = np.asarray(im, dtype=np.float32) / 255.0
    if weight != 0:
        im = Image.fromarray((alpha * 255).astype(np.uint8), "L")
        im = im.filter(ImageFilter.MaxFilter(3) if weight > 0 else ImageFilter.MinFilter(3))
        alpha = np.asarray(im, dtype=np.float32) / 255.0
    if float(alpha.max()) <= 0.02:
        return None
    return alpha


def build_font_templates(charset: str = DEFAULT_CHARSET, size: int = 24,
                         fonts: Optional[Iterable[FontSpec]] = None,
                         render_size: int = 64, verbose: bool = False) -> list[Template]:
    """Render one template per (character, font, weight)."""
    if fonts is None:
        fonts = discover_fonts(limit=48)
    templates: list[Template] = []
    for spec in fonts:
        try:
            font = load_font(spec, render_size)
        except Exception:
            continue
        for char in charset:
            for weight in WEIGHTS:
                alpha = render_char_alpha(char, font, canvas=96, weight=weight)
                if alpha is None:
                    continue
                tpl = normalise(alpha, size=size)
                if float(tpl.sum()) < size * 0.5:  # nearly empty glyph
                    continue
                templates.append(
                    Template(
                        char=char, alpha=tpl, weight=1.0, origin="font",
                        font=os.path.basename(spec.path).lower(),
                        meta={"bold": spec.bold, "italic": spec.italic,
                              "weight": weight, "index": spec.index,
                              "path": spec.path},
                    )
                )
        if verbose:
            print(f"  rendered {os.path.basename(spec.path)}", file=sys.stderr)
    return templates


# --------------------------------------------------------------------------- #
# Bank
# --------------------------------------------------------------------------- #
class TemplateBank:
    """Vectorised template store for one charset and grid size."""

    def __init__(self, charset: str = DEFAULT_CHARSET, size: int = 24,
                 templates: Optional[list[Template]] = None):
        self.charset = charset
        self.size = size
        self.templates: list[Template] = []
        self._flat = np.zeros((0, size * size), np.float32)
        self._flat_tol = np.zeros((0, size * size), np.float32)
        self._mass = np.zeros(0, np.float32)
        self._labels = np.array([], dtype=object)
        self._weights = np.zeros(0, np.float32)
        self._origins = np.array([], dtype=object)
        if templates:
            self.add_templates(templates)

    # -- construction ------------------------------------------------------ #
    def add_templates(self, templates: list[Template], rebuild: bool = True) -> None:
        self.templates.extend(templates)
        if rebuild:
            self._rebuild()

    def rebuild(self) -> None:
        self._rebuild()

    def add_learned(self, char: str, alpha: np.ndarray, *, weight: float = 1.8,
                    origin: str = "learned", font: str = "",
                    meta: Optional[dict] = None) -> None:
        """Add a template captured from a real captcha."""
        tpl = normalise(alpha, size=self.size)
        if float(tpl.sum()) < self.size * 0.5:
            return
        self.templates.append(Template(char=char, alpha=tpl, weight=weight,
                                       origin=origin, font=font, meta=meta))
        self._rebuild()

    def _rebuild(self) -> None:
        if not self.templates:
            self._flat = np.zeros((0, self.size * self.size), np.float32)
            self._flat_tol = self._flat.copy()
            self._mass = np.zeros(0, np.float32)
            self._labels = np.array([], dtype=object)
            self._weights = np.zeros(0, np.float32)
            self._origins = np.array([], dtype=object)
            self._aspects = np.zeros(0, np.float32)
            return
        self._flat = np.stack([t.alpha.ravel() for t in self.templates]).astype(np.float32)
        self._flat_tol = np.stack(
            [dilate(t.alpha, 1).ravel() for t in self.templates]
        ).astype(np.float32)
        self._mass = self._flat.sum(axis=1).astype(np.float32)
        self._labels = np.array([t.char for t in self.templates], dtype=object)
        self._weights = np.array([t.weight for t in self.templates], dtype=np.float32)
        self._origins = np.array([t.origin for t in self.templates], dtype=object)
        self._aspects = np.array([t.aspect for t in self.templates], dtype=np.float32)

    @property
    def n(self) -> int:
        return len(self.templates)

    def chars(self) -> set[str]:
        return set(self._labels.tolist())

    def subset(self, charset: Iterable[str], per_char: int = 4) -> "TemplateBank":
        """Return a smaller bank with at most ``per_char`` templates/char."""
        counter: dict[str, int] = {}
        keep: list[Template] = []
        allowed = set(charset)
        for tpl in self.templates:
            if tpl.char not in allowed:
                continue
            if counter.get(tpl.char, 0) >= per_char:
                continue
            counter[tpl.char] = counter.get(tpl.char, 0) + 1
            keep.append(tpl)
        return TemplateBank(charset="".join(sorted(allowed)), size=self.size, templates=keep)

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = [{"char": t.char, "origin": t.origin, "font": t.font,
                 "weight": t.weight, "meta": t.meta} for t in self.templates]
        np.savez_compressed(
            path,
            alphas=np.stack([(t.alpha * 255).astype(np.uint8) for t in self.templates]),
            meta=np.array(json.dumps(meta)),
            charset=np.array(self.charset),
            size=np.array(self.size),
        )

    @classmethod
    def load(cls, path: str) -> "TemplateBank":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        bank = cls(charset=str(data["charset"]), size=int(data["size"]))
        alphas = data["alphas"].astype(np.float32) / 255.0
        for item, alpha in zip(meta, alphas):
            bank.templates.append(
                Template(char=item["char"], alpha=alpha, weight=float(item["weight"]),
                         origin=item["origin"], font=item.get("font", ""),
                         meta=item.get("meta"))
            )
        bank._rebuild()
        return bank

    # -- matching ---------------------------------------------------------- #
    def score(self, query_alpha: np.ndarray, *, cover_t_weight: float = 0.68,
              mode: str = "f1", overlap_weight: float = 0.9,
              allowed_mask: Optional[np.ndarray] = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score every template against a normalised query glyph.

        Returns ``(combined, cover_t, cover_q)`` arrays of length ``n``.
        """
        q = np.asarray(query_alpha, np.float32).ravel()
        qtol = dilate(q.reshape(self.size, self.size), 1).ravel()
        qmass = float(q.sum()) + 1e-6

        cover_t = (self._flat * qtol).sum(axis=1) / self._mass
        cover_q = (self._flat_tol * q).sum(axis=1) / qmass
        # Learned templates carry a weight: they are the site's own rendering.
        if float(self._weights.max(initial=0)) != 1.0:
            cover_t = cover_t * self._weights
        if mode == "f1":
            combined = _f1(cover_t, cover_q)
        elif mode == "geo":
            combined = np.sqrt(np.clip(cover_t * cover_q, 0, None))
        elif mode == "overlap":
            combined = _asym(cover_t, cover_q, overlap_weight)
        else:
            combined = cover_t_weight * cover_t + (1.0 - cover_t_weight) * cover_q
        if allowed_mask is not None:
            combined = np.where(allowed_mask, combined, -np.inf)
        return combined.astype(np.float32), cover_t.astype(np.float32), cover_q.astype(np.float32)

    def best(self, query_alpha: np.ndarray, *, top: int = 5,
             allowed: Optional[set[str]] = None) -> list[dict]:
        """Top-k label candidates for a query glyph."""
        mask = None
        if allowed is not None:
            mask = np.array([lab in allowed for lab in self._labels], dtype=bool)
            if not mask.any():
                return []
        combined, cover_t, cover_q = self.score(query_alpha, allowed_mask=mask)
        order = np.argsort(-combined)[: max(top * 6, 12)]
        best_per_char: dict[str, dict] = {}
        for idx in order:
            if not np.isfinite(combined[idx]):
                continue
            lab = str(self._labels[idx])
            entry = {
                "char": lab,
                "score": float(combined[idx]),
                "cover_t": float(cover_t[idx]),
                "cover_q": float(cover_q[idx]),
                "font": self.templates[idx].font,
                "origin": str(self._origins[idx]),
                "template_weight": float(self._weights[idx]),
                "path": (self.templates[idx].meta or {}).get("path", ""),
            }
            if lab not in best_per_char or entry["score"] > best_per_char[lab]["score"]:
                best_per_char[lab] = entry
        return sorted(best_per_char.values(), key=lambda e: -e["score"])[:top]


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #
def bank_fingerprint(charset: str, size: int, fonts: list[FontSpec], render_size: int) -> str:
    payload = json.dumps({
        "version": BANK_VERSION,
        "charset": charset,
        "size": size,
        "render_size": render_size,
        "weights": WEIGHTS,
        "fonts": [f"{f.path}#{f.index}" for f in fonts],
    }, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def load_or_build_bank(cache_dir: Optional[str], charset: str = DEFAULT_CHARSET,
                       size: int = 24, font_limit: int = 48,
                       render_size: int = 64, verbose: bool = False) -> TemplateBank:
    """Load a cached bank or render one from local fonts."""
    fonts = discover_fonts(limit=font_limit)
    fingerprint = bank_fingerprint(charset, size, fonts, render_size)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"bank_{BANK_VERSION}_{fingerprint}.npz")
        if os.path.exists(path):
            try:
                bank = TemplateBank.load(path)
                if verbose:
                    print(f"loaded bank {path} ({bank.n} templates)", file=sys.stderr)
                return bank
            except Exception:
                pass
    templates = build_font_templates(charset=charset, size=size, fonts=fonts,
                                     render_size=render_size)
    bank = TemplateBank(charset=charset, size=size, templates=templates)
    if verbose:
        print(f"built bank of {bank.n} templates from {len(fonts)} fonts", file=sys.stderr)
    if cache_dir:
        try:
            bank.save(path)
        except Exception:
            pass
    return bank

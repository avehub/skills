"""Font discovery and synthetic glyph rendering.

The template bank is built from fonts installed on the host, so the toolkit
never ships or redistributes font binaries.  A curated set of Windows/Linux/
macOS families is preferred; every discovered font that can render a probe
glyph is used, which keeps the bank font-agnostic for unseen sites.

All rendering keeps a single baseline anchor so that italic, weight and shear
variants stay comparable after normalisation.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Families that commonly appear in captcha renderers (CSS stacks / Canvas
# defaults) come first, but the bank also includes everything else that can
# draw digits, because the exact font of an unseen site is unknown.
PREFERRED = [
    "segoe ui", "segoeuib", "seguisb", "seguisbi", "segoeuii", "segoeuiz", "seguibli", "seguisli",
    "arial", "verdana", "tahoma", "trebuchet", "calibri", "candara", "corbel", "consolas", "lucon",
    "franklin", "framd", "framdit", "bahnschrift", "comic", "impact", "georgia", "palatino", "pala",
    "constantia", "constan", "times", "cambria", "segoe print", "segoepr", "segoe script", "segoesc",
    "ink free", "inkfree", "gabriola", "mv boli", "mvboli", "sitka", "ebrima", "gadugi", "nirmala",
    "leelawadee", "leelaui", "myanmar", "mmrtext", "sylfaen", "microsoft yahei", "msyh", "simhei",
    "simsun", "malgun", "yu gothic", "yugothb", "ms gothic", "msgothic", "noto sans", "opensans",
    "dejavu sans", "liberation sans", "freesans", "roboto", "helvetica", "lato", "source sans",
]

# Fonts that draw symbols, icons or non-Latin-only glyphs; they add noise.
EXCLUDE_MARKERS = (
    "symbol", "wingding", "webdings", "marlett", "segmdl2", "segoeicons", "seguisym",
    "seguiemj", "holomdl2", "l_10646", "minecraft", "emoji", "fangsong", "kaiti", "simkai",
    "simfang", "msjh", "msjhl", "deng", "mingliu", "mingliub", "simsunb", "simsunxg",
    "ntailu", "taile", "phagspa", "javatext", "msyi", "himalaya", "sansserifcollection",
    "simsunb", "msjhbd",
)

SYSTEM_FONT_DIRS = {
    "win32": [r"C:\Windows\Fonts", r"C:\Users\Public\Fonts"],
    "darwin": ["/System/Library/Fonts", "/Library/Fonts", os.path.expanduser("~/Library/Fonts")],
    "linux": ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
              "/usr/share/fonts/truetype"],
}


@dataclass(frozen=True)
class FontSpec:
    path: str
    index: int = 0
    name: str = ""
    bold: bool = False
    italic: bool = False

    def key(self) -> str:
        return f"{os.path.basename(self.path)}#{self.index}"


def _font_dirs(extra: Optional[Iterable[str]] = None) -> list[str]:
    dirs = list(SYSTEM_FONT_DIRS.get(sys.platform, []))
    env = os.environ.get("CAPTCHAKIT_FONT_DIRS")
    if env:
        dirs.extend(env.split(os.pathsep))
    if extra:
        dirs.extend(extra)
    return [d for d in dirs if os.path.isdir(d)]


# Windows names its faces with compact suffixes: ``arialbd`` = bold,
# ``ariali`` = italic, ``arialbi`` = bold italic, ``arial`` = regular,
# ``arialblk`` = black.  The family part must be stripped first, otherwise
# letters of the family name (``segoeuib`` etc.) are misread as styles.
_FAMILY_MARKERS = {}


def _classify(name: str) -> tuple[bool, bool]:
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    bold = any(m in stem for m in ("bd", "bold", "black", "heavy", "sb", "semibold", "blk"))
    italic = False
    for marker in ("bi", "z", "i", "it", "italic", "obl"):
        # Only treat the marker as a style suffix when it ends the stem.
        if stem.endswith(marker) and len(stem) - len(marker) >= 3:
            italic = True
            break
    # "bi" also means bold italic; "z" is the Windows name for italic.
    if stem.endswith(("bi", "z")) and len(stem) >= 5:
        bold = True
    return bold, italic


def discover_fonts(extra_dirs: Optional[Iterable[str]] = None, limit: int = 96) -> list[FontSpec]:
    """Return usable fonts, preferred families first."""
    found: list[FontSpec] = []
    seen: set[str] = set()
    for d in _font_dirs(extra_dirs):
        try:
            walker = os.walk(d) if os.path.isdir(d) else []
            for root, _dirs, files in walker:
                for fn in files:
                    if not fn.lower().endswith((".ttf", ".ttc", ".otf")):
                        continue
                    low = (root + "/" + fn).lower()
                    if any(m in low for m in EXCLUDE_MARKERS):
                        continue
                    spec = FontSpec(path=os.path.join(root, fn), name=fn.lower(),
                                    bold=_classify(fn)[0], italic=_classify(fn)[1])
                    if spec.path in seen:
                        continue
                    seen.add(spec.path)
                    found.append(spec)
        except OSError:
            continue

    def rank(spec: FontSpec) -> tuple[int, int]:
        name = os.path.basename(spec.path).lower()
        stem = os.path.splitext(name)[0]
        pref = next((i for i, p in enumerate(PREFERRED) if p.replace(" ", "") in stem.replace(" ", "")), 999)
        return (pref, 0 if not spec.italic else 1)

    found.sort(key=rank)
    usable: list[FontSpec] = []
    for spec in found:
        if len(usable) >= limit:
            break
        try:
            _probe(spec)
        except Exception:
            continue
        usable.append(spec)
    return usable


@lru_cache(maxsize=256)
def _probe_cached(path: str, index: int, size: int) -> bool:
    try:
        font = ImageFont.truetype(path, size, index=index)
        mask = font.getmask("0")
        return mask.size[0] > 0 and mask.size[1] > 0
    except Exception:
        return False


def _probe(spec: FontSpec) -> bool:
    for index in ([spec.index] if not spec.path.lower().endswith(".ttc") else range(0, 4)):
        if _probe_cached(spec.path, index, 32):
            return True
    return False


def load_font(spec: FontSpec, size: int) -> ImageFont.FreeTypeFont:
    """Load a font, resolving the collection index for ``.ttc`` files."""
    if spec.path.lower().endswith(".ttc"):
        for index in ([spec.index] if spec.index else range(0, 4)):
            try:
                return ImageFont.truetype(spec.path, size, index=index)
            except Exception:
                continue
    return ImageFont.truetype(spec.path, size, index=spec.index)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_glyph(char: str, font: ImageFont.FreeTypeFont, canvas: int = 128,
                 shear: float = 0.0, weight: int = 0, subpixel: tuple[float, float] = (0.0, 0.0)
                 ) -> Optional[np.ndarray]:
    """Render one character to a soft alpha bitmap (``0..1`` float32).

    ``shear`` emulates italic slant, ``weight`` dilates(+1)/erodes(-1) the
    stroke one pixel, ``subpixel`` shifts the glyph by a fraction of a pixel to
    reproduce renderer antialiasing jitter.
    """
    img = Image.new("L", (canvas, canvas), 0)
    draw = ImageDraw.Draw(img)
    size = font.size
    base_x = canvas / 2 - size * 0.35 + subpixel[0]
    base_y = canvas / 2 + size * 0.35 + subpixel[1]
    draw.text((base_x, base_y), char, fill=255, font=font, anchor="ls")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    if shear:
        im = Image.fromarray((arr * 255).astype(np.uint8))
        im = im.transform(
            im.size,
            Image.AFFINE,
            (1, shear, -shear * canvas * 0.45, 0, 1, 0),
            resample=Image.BICUBIC,
            fillcolor=0,
        )
        arr = np.asarray(im, dtype=np.float32) / 255.0

    if weight:
        im = Image.fromarray((arr * 255).astype(np.uint8))
        if weight > 0:
            im = im.filter(ImageFilter.MaxFilter(3))
        else:
            im = im.filter(ImageFilter.MinFilter(3))
        arr = np.asarray(im, dtype=np.float32) / 255.0

    ys, xs = np.nonzero(arr > 0.02)
    if len(xs) == 0:
        return None
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def render_text(text: str, font: ImageFont.FreeTypeFont, canvas: tuple[int, int],
                spacing: int = 0) -> Image.Image:
    """Render a whole string, used by the synthetic benchmark generator."""
    img = Image.new("L", canvas, 0)
    draw = ImageDraw.Draw(img)
    draw.text((4, canvas[1] - 8), text, fill=255, font=font, anchor="ls", spacing=spacing)
    return img

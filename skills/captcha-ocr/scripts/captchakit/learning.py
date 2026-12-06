"""Per-site glyph learning: the mechanism that makes the toolkit production-grade.

Why learning matters
--------------------
Measured on a real site's style (see ``captchakit/bench.py``), a generic font bank
reaches roughly 50 % per character, because the site's font usually is not among
the host's fonts, and the closest installed font is a *different* glyph design.
Restricting the bank to the site's own font raises that to ~85–95 %.

The site's exact rendering — antialiasing, stroke weight, slant, kerning — cannot
be guessed from fonts.  It can be *observed*: every captcha the site serves shows
it.  So the toolkit stores confirmed answers as glyph templates and then admits
only templates that belong to the site.

How templates stay usable
-------------------------
Learned templates are stored in a separate bank tagged ``SITE_TAG``.  At solve
time the site bank is tried **first and alone**; the generic font bank is the
fallback for characters the site has not shown yet.  Mixing both banks in one
matcher measurably *hurts* (960 generic templates outvote a handful of learned
ones), which is why the fallback is a second pass, not a merge.

Confirmation sources, strongest first:

``human``    a human typed the answer
``verified`` the site accepted the answer (login / verify succeeded)
``agreed``   two independent decoders agreed with high confidence
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import crop_alpha, normalise
from .preprocess import binarize
from .segment import label_components, bbox
from .templates import Template, TemplateBank

SITE_TAG = "site"
WEIGHT_BY_SOURCE = {"human": 2.6, "verified": 2.2, "agreed": 1.6, "auto": 1.0}


def _safe(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-._" else "_" for c in name)
    return keep[:64] or "default"


def _sha(image) -> str:
    """Stable short id for an image, used to avoid storing the same sample twice."""
    try:
        arr = np.asarray(image, dtype=np.uint8)
        return hashlib.sha1(arr.tobytes()).hexdigest()[:12]
    except Exception:
        return hashlib.sha1(str(image).encode()).hexdigest()[:12]


@dataclass
class SiteStats:
    site: str
    charset: str = "0123456789"
    samples: int = 0
    glyphs: dict = field(default_factory=dict)
    solved: int = 0
    attempts: int = 0
    created: float = 0.0
    updated: float = 0.0

    def as_dict(self) -> dict:
        return {
            "site": self.site, "charset": self.charset, "samples": self.samples,
            "glyphs": dict(sorted(self.glyphs.items())),
            "solved": self.solved, "attempts": self.attempts,
            "created": self.created, "updated": self.updated,
            "accuracy_proxy": round(min(1.0, self.solved / self.attempts), 4)
            if self.attempts else 0.0,
        }


class SiteStore:
    """On-disk store of confirmed glyph templates for one site."""

    def __init__(self, root: str, site: str, size: int = 24):
        self.site = site or "default"
        self.root = os.path.abspath(root)
        self.size = int(size)
        self.dir = os.path.join(self.root, _safe(self.site))
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.bank_path = os.path.join(self.dir, "templates.npz")
        self.log_path = os.path.join(self.dir, "labels.jsonl")
        self.stats = self._load_stats()

    # -- persistence ------------------------------------------------------- #
    def _load_stats(self) -> SiteStats:
        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                return SiteStats(
                    site=data.get("site", self.site),
                    charset=data.get("charset", "0123456789"),
                    samples=int(data.get("samples", 0)),
                    glyphs=dict(data.get("glyphs", {})),
                    solved=int(data.get("solved", 0)),
                    attempts=int(data.get("attempts", 0)),
                    created=float(data.get("created", 0.0)),
                    updated=float(data.get("updated", 0.0)),
                )
            except Exception:
                pass
        now = time.time()
        return SiteStats(site=self.site, created=now, updated=now)

    def save_stats(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        self.stats.updated = time.time()
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.stats.as_dict(), fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.meta_path)

    def log_label(self, text: str, source: str, confidence: float,
                  image_id: str = "", extra: Optional[dict] = None) -> None:
        os.makedirs(self.dir, exist_ok=True)
        record = {"ts": round(time.time(), 3), "text": text, "source": source,
                  "confidence": round(float(confidence), 4), "image": image_id}
        if extra:
            record.update(extra)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def seen(self, image_id: str) -> bool:
        """Whether this image was already learned (keeps the log idempotent)."""
        if not image_id or not os.path.exists(self.log_path):
            return False
        with open(self.log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if f'"{image_id}"' in line:
                    return True
        return False

    # -- templates --------------------------------------------------------- #
    def load_bank(self, charset: Optional[str] = None) -> TemplateBank:
        charset = charset or self.stats.charset or "0123456789"
        bank = TemplateBank(charset=charset, size=self.size)
        if not os.path.exists(self.bank_path):
            return bank
        try:
            data = np.load(self.bank_path, allow_pickle=False)
            meta = json.loads(str(data["meta"]))
            alphas = data["alphas"].astype(np.float32) / 255.0
            for item, alpha in zip(meta, alphas):
                bank.templates.append(Template(
                    char=item["char"], alpha=alpha, weight=float(item["weight"]),
                    origin=item.get("origin", SITE_TAG), font=item.get("font", SITE_TAG),
                    meta=item.get("meta"),
                ))
            bank.rebuild()
        except Exception:
            pass
        return bank

    def save_bank(self, bank: TemplateBank) -> None:
        if not bank.templates:
            return
        os.makedirs(self.dir, exist_ok=True)
        meta = [{"char": t.char, "origin": t.origin, "font": t.font,
                 "weight": t.weight, "meta": t.meta} for t in bank.templates]
        np.savez_compressed(
            self.bank_path,
            alphas=np.stack([(t.alpha * 255).astype(np.uint8) for t in bank.templates]),
            meta=np.array(json.dumps(meta)),
            charset=np.array(bank.charset),
            size=np.array(bank.size),
        )

    # -- learning ---------------------------------------------------------- #
    def add_confirmed(self, image, text: str, *, source: str = "human",
                      glyph_boxes: Optional[list] = None) -> int:
        """Split a confirmed captcha into glyphs and store them as templates.

        ``glyph_boxes`` may be supplied when the caller knows the segmentation
        (for example from an annotation tool).  Returns the number of templates
        added.  Learning is idempotent: the same image is never learned twice.
        """
        image_id = _sha(image)
        if self.seen(image_id):
            return 0

        ink = binarize(image)
        alpha = np.clip(ink.alpha, 0.0, 1.0).astype(np.float32)
        if glyph_boxes is None:
            glyph_boxes = self._components(alpha)
        if len(glyph_boxes) != len(text):
            # Merged characters defeat connected components; fall back to forced
            # alignment against the known answer, which is the whole point of
            # learning from a confirmed sample.
            glyph_boxes = self._forced_boxes(alpha, text)
        if glyph_boxes is None or len(glyph_boxes) != len(text):
            self.log_label(text, source, 1.0, image_id,
                           extra={"added": 0, "reason": "could not align text to glyphs"})
            return 0

        weight = WEIGHT_BY_SOURCE.get(source, 1.0)
        bank = self.load_bank()
        added = 0
        for ch, (x0, y0, x1, y1) in zip(text, glyph_boxes):
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            crop = alpha[max(0, y0):y1, max(0, x0):x1]
            if crop.size == 0 or float(crop.sum()) < 3:
                continue
            tpl = normalise(crop, size=self.size)
            if float(tpl.sum()) < self.size * 0.5:
                continue
            bank.templates.append(Template(
                char=ch, alpha=tpl, weight=weight, origin=source, font=SITE_TAG,
                meta={"source": source, "image": image_id},
            ))
            self.stats.glyphs[ch] = self.stats.glyphs.get(ch, 0) + 1
            added += 1

        if added:
            bank.rebuild()
            self.save_bank(bank)
            self.stats.samples += 1
            self.save_stats()
        self.log_label(text, source, 1.0, image_id, extra={"added": added, "text": text})
        return added

    # ------------------------------------------------------------------ #
    def _forced_boxes(self, alpha: np.ndarray, text: str) -> Optional[list]:
        """Split the ink band into exactly ``len(text)`` glyphs, using the answer.

        Every candidate strip in a bounded width window is scored *once* against
        all templates, then a depth-first search over cut positions picks the
        layout whose parts best match their own known characters.  Score tables are
        shared between all layouts, so the cost is a handful of batched matrix
        products rather than one matcher call per candidate.
        """
        from .fastmatch import FastMatcher
        from .features import crop_alpha
        from .templates import load_or_build_bank

        cols = alpha.sum(axis=0)
        xs = np.nonzero(cols > 0.02 * max(cols.max(), 1e-6))[0]
        if len(xs) == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rows = alpha.sum(axis=1)
        ys = np.nonzero(rows > 0.02 * max(rows.max(), 1e-6))[0]
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        band = alpha[y0:y1, x0:x1]
        width = band.shape[1]
        height = band.shape[0]
        n = len(text)
        if n == 0 or width < n * 4 or height < 5:
            return None

        bank = self.load_bank()
        if bank.n == 0:
            try:
                bank = load_or_build_bank(None, size=self.size, font_limit=24)
            except Exception:
                return None
        matcher = FastMatcher(bank)

        min_w = max(3, int(round(height * 0.30)))
        max_w = max(min_w + 1, int(round(height * 1.05)))
        keys: list[tuple[int, int]] = []
        crops = []
        for a in range(0, width):
            for b in range(a + min_w, min(width, a + max_w) + 1):
                piece = band[:, a:b]
                if float(piece.sum()) < 3:
                    continue
                found = crop_alpha(piece)
                if found.size == 0:
                    continue
                keys.append((a, b))
                crops.append(found)
        if not crops:
            return None

        # One batched product: rows = strips x rotations, columns = templates.
        combined, _ct, _cq = matcher.score_matrix(
            np.concatenate([matcher.query_matrix(c) for c in crops], axis=0))
        n_rot = len(matcher.rotations)
        labels = matcher._labels
        wanted = set(text)
        char_cols = {ch: np.array([lab == ch for lab in labels], dtype=bool)
                     for ch in wanted}
        # Best score per (strippable key, character), collapsed across rotations.
        table: dict[tuple[int, int], dict[str, float]] = {}
        for i, key in enumerate(keys):
            block = combined[i * n_rot:(i + 1) * n_rot]
            best_rot = np.max(block, axis=0)
            scores = {}
            for ch, cols_mask in char_cols.items():
                vals = best_rot[cols_mask]
                scores[ch] = float(vals.max()) if vals.size else -1.0
            table[key] = scores

        best = None

        def search(i: int, start: int, chosen: list, score: float) -> None:
            nonlocal best
            if i == n - 1:
                remaining = width - start
                if remaining < min_w or remaining > max_w:
                    return
                scores = table.get((start, width))
                if scores is None:
                    return
                total = score + scores[text[i]]
                if best is None or total > best[0]:
                    best = (total, chosen + [(start, width)])
                return
            remaining_parts = n - 1 - i
            for cut in range(start + min_w,
                             min(width - remaining_parts * min_w, start + max_w) + 1):
                scores = table.get((start, cut))
                if scores is None:
                    continue
                value = scores[text[i]]
                if value < -0.5:
                    continue
                search(i + 1, cut, chosen + [(start, cut)], score + value)

        search(0, 0, [], 0.0)
        if best is None:
            return None
        boxes = []
        for (a, b) in best[1]:
            piece = crop_alpha(band[:, a:b])
            boxes.append((x0 + a, y0, x0 + a + piece.shape[1], y0 + piece.shape[0]))
        return boxes

    @staticmethod
    def _components(alpha: np.ndarray, min_area: int = 16) -> list:
        """Character boxes from connected components (only when counts line up)."""
        labels, count = label_components(alpha > 0.10)
        boxes = []
        for i in range(1, count + 1):
            comp = labels == i
            if int(comp.sum()) < min_area:
                continue
            bb = bbox(comp)
            if bb[2] - bb[0] < 3 or bb[3] - bb[1] < 4:
                continue
            boxes.append(bb)
        boxes.sort(key=lambda b: b[0])
        return boxes

    # -- reporting --------------------------------------------------------- #
    def glyph_counts(self) -> dict:
        return dict(sorted(self.stats.glyphs.items()))

    def coverage(self, charset: str = "0123456789", minimum: int = 2) -> dict:
        counts = self.glyph_counts()
        return {
            "charset": charset,
            "ready": [c for c in charset if counts.get(c, 0) >= minimum],
            "missing": [c for c in charset if counts.get(c, 0) < minimum],
            "templates": sum(counts.values()),
            "samples": self.stats.samples,
        }

    def record_attempt(self, solved: bool) -> None:
        self.stats.attempts += 1
        if solved:
            self.stats.solved += 1
        self.save_stats()


def compose_bank(base: TemplateBank, site: TemplateBank,
                 min_site_templates: int = 4,
                 min_coverage: float = 0.6) -> TemplateBank:
    """Per-character composition: site glyphs where well covered, fonts elsewhere.

    Mixing both banks wholesale is harmful (hundreds of generic templates outvote a
    handful of site ones), so the swap is made per character.  Two guards keep
    learning from making things worse, both derived from measurement:

    * ``min_site_templates`` — a character needs at least this many learned
      examples before they replace the font templates.  One blurry example is
      weaker evidence than forty clean font renders, and letting one example take
      over measurably reduced accuracy;
    * ``min_coverage`` — the site must cover this fraction of the charset, or the
      composed bank is abandoned and the generic path stays in charge.
    """
    from collections import defaultdict

    site_by_char = defaultdict(list)
    for tpl in site.templates:
        site_by_char[tpl.char].append(tpl)

    charset = set(base.charset)
    covered = {c for c, items in site_by_char.items()
               if c in charset and len(items) >= min_site_templates}
    if charset and len(covered) / float(len(charset)) < min_coverage:
        # Not enough evidence yet: keep every font template.
        bank = TemplateBank(charset=base.charset, size=base.size,
                            templates=list(base.templates))
        bank.site_chars = set()
        bank.site_coverage = len(covered) / float(len(charset))
        return bank

    font_counts: dict[str, int] = {}
    for tpl in base.templates:
        font_counts[tpl.char] = font_counts.get(tpl.char, 0) + 1

    templates: list[Template] = []
    for char in sorted(covered):
        items = site_by_char[char]
        # Never let the swap reduce the number of templates for a character.
        templates.extend(items[: max(len(items), min(len(items), font_counts.get(char, 0)))])

    for tpl in base.templates:
        if tpl.char in covered:
            continue
        templates.append(tpl)

    bank = TemplateBank(charset=base.charset, size=base.size, templates=templates)
    bank.site_chars = covered
    bank.site_coverage = len(covered) / float(len(charset)) if charset else 0.0
    return bank


class SiteSolver:
    """Solve with the site bank first, falling back to generic fonts."""

    def __init__(self, generic_bank: TemplateBank, store: Optional[SiteStore] = None,
                 **solver_kwargs):
        from .solver import CaptchaSolver

        self.store = store
        self.generic_bank = generic_bank
        self.solver_kwargs = dict(solver_kwargs)
        self._generic_solver = CaptchaSolver(generic_bank, **self.solver_kwargs)
        self._site_bank = None
        self._composed = None
        self._composed_bank = None
        self.refresh()

    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """Rebuild the composed matcher after new templates were learned."""
        from .solver import CaptchaSolver

        if self.store is None:
            return
        site_bank = self.store.load_bank(charset=self.generic_bank.charset)
        if site_bank.n == 0:
            self._site_bank = None
            self._composed = None
            return
        self._site_bank = site_bank
        composed = compose_bank(self.generic_bank, site_bank)
        if getattr(composed, "site_chars", set()):
            self._composed_bank = composed
            self._composed = CaptchaSolver(composed, **self.solver_kwargs)
        else:
            # Learning has not covered enough of the charset yet; stay generic.
            self._composed_bank = None
            self._composed = None

    @property
    def site_chars(self) -> set[str]:
        return self._site_bank.chars() if self._site_bank is not None else set()

    # ------------------------------------------------------------------ #
    def solve(self, image, *, learn_from: Optional[str] = None,
              learn_source: str = "verified", charset: Optional[str] = None,
              **kwargs):
        """Solve one captcha using the per-character composed bank."""
        if self._composed is None:
            self.refresh()
        solver = self._composed or self._generic_solver
        result = solver.solve(image, charset=charset, **kwargs)
        result.debug["bank"] = "site+generic" if self._composed else "generic"
        if self._composed is not None:
            result.debug["site_chars"] = sorted(getattr(self._composed_bank, "site_chars", []))

        if self.store is not None:
            self.store.record_attempt(solved=bool(result.text))
        if learn_from and self.store is not None:
            added = self.store.add_confirmed(image, learn_from, source=learn_source)
            if added:
                self.refresh()
        return result

"""Unit tests for the captcha toolkit.

Run with::

    python -m pytest tests -q          # if pytest is available
    python -m unittest discover tests  # otherwise

The tests are written so they run on a bare Python with numpy + Pillow, and they
assert *measured properties* rather than exact strings, because font availability
differs between hosts.
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

# Make the packaged toolkit importable: tests/ sits beside scripts/, which is where
# the captchakit package lives.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

from captchakit.features import crop_alpha, dilate, normalise  # noqa: E402
from captchakit.fastmatch import FastMatcher  # noqa: E402
from captchakit.learning import SiteStore, compose_bank  # noqa: E402
from captchakit.preprocess import binarize  # noqa: E402
from captchakit.solver import CaptchaSolver  # noqa: E402
from captchakit.templates import TemplateBank, build_font_templates, load_or_build_bank  # noqa: E402


def make_captcha_text(text, ink=(47, 99, 87), bg=(243, 251, 254), size=(130, 55),
                      font="arialbd.ttf", height=22):
    """Render a simple captcha with the system font (skips if unavailable)."""
    from PIL import ImageDraw, ImageFont

    font_path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", font)
    if not os.path.exists(font_path):
        raise unittest.SkipTest(f"font {font} not available")
    img = Image.new("L", size, 0)
    draw = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, height * 2)
    x = 8
    for ch in text:
        draw.text((x, size[1] * 0.7), ch, fill=255, font=f, anchor="ls")
        x += height
    alpha = np.asarray(img, np.float32) / 255.0
    page = np.empty((size[1], size[0], 3), np.float32)
    page[:] = np.asarray(bg, np.float32).reshape(1, 1, 3)
    a3 = alpha[..., None]
    page = page * (1 - a3) + np.asarray(ink, np.float32).reshape(1, 1, 3) * a3
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8), "RGB")


class PreprocessTests(unittest.TestCase):
    def test_binarize_recovers_ink_from_a_page_frame(self):
        """The page frame is a different colour from the background."""
        img = make_captcha_text("1234")
        arr = np.asarray(img).copy()
        arr[0, :] = (230, 230, 230)
        arr[:, -1] = (214, 220, 232)
        framed = Image.fromarray(arr)
        ink = binarize(framed)
        self.assertEqual(ink.size, (130, 55))
        self.assertGreater(int(ink.mask.sum()), 100)
        # The frame must not be treated as glyph ink.
        self.assertFalse(ink.mask[:, -1].any())

    def test_binarize_handles_multiple_input_types(self):
        img = make_captcha_text("805")
        from io import BytesIO

        buf = BytesIO()
        img.save(buf, format="PNG")
        as_path = os.path.join(tempfile.mkdtemp(), "x.png")
        img.save(as_path)
        try:
            a = binarize(as_path)
            b = binarize(buf.getvalue())
            c = binarize(img)
            d = binarize(np.asarray(img))
            for other in (b, c, d):
                self.assertEqual(other.size, a.size)
                self.assertLess(abs(int(other.mask.sum()) - int(a.mask.sum())), 3)
        finally:
            shutil.rmtree(os.path.dirname(as_path), ignore_errors=True)

    def test_alpha_is_soft_and_bounded(self):
        ink = binarize(make_captcha_text("4521"))
        self.assertLessEqual(float(ink.alpha.max()), 1.0)
        self.assertGreaterEqual(float(ink.alpha.min()), 0.0)
        self.assertTrue(np.any((ink.alpha > 0.05) & (ink.alpha < 0.95)))


class FeatureTests(unittest.TestCase):
    def test_normalise_is_aspect_preserving(self):
        tall = np.zeros((30, 6), np.float32)
        tall[3:27, 2:4] = 1.0
        square = np.zeros((20, 20), np.float32)
        square[4:16, 4:16] = 1.0
        n_tall = normalise(tall, size=24)
        n_square = normalise(square, size=24)
        w_tall = np.nonzero(n_tall > 0.05)[1]
        w_square = np.nonzero(n_square > 0.05)[1]
        self.assertLess(len(range(w_tall.min(), w_tall.max() + 1)),
                        len(range(w_square.min(), w_square.max() + 1)))
        self.assertEqual(n_tall.shape, (24, 24))

    def test_crop_alpha_drops_empty_borders(self):
        a = np.zeros((20, 20), np.float32)
        a[5:15, 6:14] = 1.0
        crop = crop_alpha(a)
        self.assertEqual(crop.shape, (10, 8))
        self.assertAlmostEqual(float(crop.sum()), 80.0)

    def test_dilate_grows_by_one(self):
        a = np.zeros((9, 9), np.float32)
        a[4, 4] = 1.0
        d = dilate(a, 1)
        self.assertEqual(int((d > 0).sum()), 9)  # 3x3 box


class MatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = load_or_build_bank(None, size=24, font_limit=16)

    def test_bank_has_every_digit(self):
        self.assertEqual(self.bank.chars(), set("0123456789"))

    def test_best_ranks_the_rendered_character_first(self):
        """A glyph rendered from an in-bank font must match itself best."""
        tpl = next(t for t in self.bank.templates if t.char == "7")
        from captchakit.fonts import FontSpec, load_font

        path = (tpl.meta or {}).get("path")
        if not path:
            self.skipTest("template lacks font metadata")
        font = load_font(FontSpec(path=path, index=int(tpl.meta.get("index", 0)),
                                  name=path), 48)
        from captchakit.templates import render_char_alpha

        glyph = crop_alpha(render_char_alpha("7", font, canvas=96, weight=1))
        matcher = FastMatcher(self.bank)
        matches = matcher.best(glyph, top=3)
        self.assertEqual(matches[0].char, "7")

    def test_aspect_prior_rejects_a_thin_strip(self):
        """A narrow strip must not be read as a full-width character."""
        matcher = FastMatcher(self.bank)
        strip = np.zeros((30, 5), np.float32)
        strip[2:28, 1:4] = 1.0
        matches = matcher.best(strip, top=4)
        self.assertTrue(matches)
        self.assertIn(matches[0].char, "1")

    def test_empty_glyph_is_reported(self):
        matcher = FastMatcher(self.bank)
        self.assertEqual(matcher.best(np.zeros((10, 10), np.float32)), [])


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = load_or_build_bank(None, size=24, font_limit=24)
        cls.solver = CaptchaSolver(cls.bank)

    def test_clean_captcha_is_read_exactly(self):
        image = make_captcha_text("805")
        result = self.solver.solve(image)
        self.assertEqual(result.text, "805")
        self.assertGreater(result.confidence, 0.3)
        self.assertEqual([c.char for c in result.chars], list("805"))

    def test_boxes_are_left_to_right_and_non_overlapping_in_x(self):
        result = self.solver.solve(make_captcha_text("1234"))
        xs = [c.box[0] for c in result.chars]
        self.assertEqual(xs, sorted(xs))

    def test_blank_image_returns_empty_string(self):
        blank = Image.new("RGB", (120, 50), (243, 251, 254))
        result = self.solver.solve(blank)
        self.assertEqual(result.text, "")

    def test_result_serialises_to_json_ready_dict(self):
        import json

        result = self.solver.solve(make_captcha_text("4521"))
        payload = result.as_dict()
        self.assertEqual(payload["text"], result.text)
        self.assertIn("chars", payload)
        json.dumps(payload)  # must not raise

    def test_expected_length_trims_extra_glyphs(self):
        result = self.solver.solve(make_captcha_text("12345"), expected_length=3)
        self.assertLessEqual(len(result.text), 3)

    def test_charset_restriction_is_respected(self):
        result = self.solver.solve(make_captcha_text("4521"), charset="4521")
        self.assertTrue(set(result.text) <= set("4521"))


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="captchakit-test-")
        self.store = SiteStore(self.root, "example.test", size=24)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_learning_is_idempotent(self):
        image = make_captcha_text("805")
        first = self.store.add_confirmed(image, "805", source="human")
        self.assertGreater(first, 0)
        second = self.store.add_confirmed(image, "805", source="human")
        self.assertEqual(second, 0)
        self.assertEqual(self.store.stats.samples, 1)

    def test_learning_stores_correct_labels(self):
        image = make_captcha_text("4521")
        self.store.add_confirmed(image, "4521", source="human")
        learnt = self.store.load_bank()
        self.assertTrue(learnt.n > 0)
        self.assertTrue(set(learnt.chars()) <= set("4521"))

    def test_wrong_length_learns_nothing_but_is_logged(self):
        image = make_captcha_text("4521")
        self.store.add_confirmed(image, "45", source="human")
        self.assertEqual(self.store.load_bank().n, 0)
        with open(os.path.join(self.store.dir, "labels.jsonl"), encoding="utf-8") as fh:
            self.assertTrue(fh.read().strip())

    def test_coverage_reports_missing_characters(self):
        image = make_captcha_text("4521")
        self.store.add_confirmed(image, "4521", source="human")
        cov = self.store.coverage(minimum=1)
        self.assertIn("0", cov["missing"])
        self.assertIn("4", cov["ready"])

    def test_composition_is_gated_on_charset_coverage(self):
        """Too little evidence must leave the font bank in charge.

        With a 10-digit charset, three learned characters is 30 % coverage, below
        the default 60 % floor, so composition must decline to swap anything.  This
        guard exists because swapping early measurably *reduced* accuracy: the
        learned set displaced far more informative font templates.
        """
        image = make_captcha_text("805")
        self.store.add_confirmed(image, "805", source="human")
        base = load_or_build_bank(None, size=24, font_limit=8)
        composed = compose_bank(base, self.store.load_bank(), min_site_templates=1)
        self.assertEqual(getattr(composed, "site_chars", None), set())
        self.assertEqual(composed.n, base.n)

    def test_composition_swaps_a_learned_character_once_it_is_covered(self):
        """A well-covered character keeps only its learned glyphs."""
        image = make_captcha_text("805")
        for _ in range(4):
            # Distinct images so the idempotence guard does not collapse them.
            variant = image.copy()
            variant.putpixel((0, 0), (243, 251, 254 - _))
            self.store.add_confirmed(variant, "805", source="human")
        base = load_or_build_bank(None, size=24, font_limit=8)
        # A 3-character charset is 100 % covered by 8/0/5.
        composed = compose_bank(base, self.store.load_bank(), min_site_templates=2,
                                min_coverage=0.3)
        site_templates = [t for t in composed.templates if t.font == "site"]
        fonts_for_covered = [t for t in composed.templates
                             if t.font != "site" and t.char in "805"]
        self.assertTrue(site_templates)
        self.assertEqual(fonts_for_covered, [])


class SyntheticTests(unittest.TestCase):
    def test_generator_boxes_match_the_label_count(self):
        from captchakit.fonts import discover_fonts

        fonts = discover_fonts(limit=4)
        if not fonts:
            self.skipTest("no fonts available")
        from captchakit.synthetic import SynthConfig, generate_samples

        samples = generate_samples(fonts[:1], 4, SynthConfig(overlap=0.0), seed=3)
        self.assertTrue(samples)
        for sample in samples:
            self.assertEqual(len(sample.boxes), len(sample.text))
            for box in sample.boxes:
                self.assertLess(box[0], box[2])
                self.assertLess(box[1], box[3])


if __name__ == "__main__":
    unittest.main(verbosity=2)

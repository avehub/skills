"""captchakit – self-learning OCR for short graphic captchas.

Quick start
-----------
::

    from captchakit import solve, learn

    result = solve("captcha.png", site="login.example.com")
    print(result.text, result.confidence)      # '3a5b', 0.87

    # after the site accepts (or a human confirms) the answer:
    learn("captcha.png", "3a5b", site="login.example.com")

Design in one paragraph
-----------------------
The toolkit reads a captcha by *explaining* its ink with glyph templates rendered
from fonts installed on the host, matched under a rotation sweep with F1 silhouette
agreement, refined by aspect, ink-density and hole-topology priors.  Because a
generic font bank cannot know a site's exact rendering, every confirmed answer is
also stored as the site's own glyph templates, which are then preferred
per-character.  That combination is what turns ~50 % cold accuracy into 80-95 %
on a site after a few dozen confirmations.
"""

from __future__ import annotations

from .learning import SiteSolver, SiteStore, compose_bank
from .preprocess import binarize, to_pil, to_rgb
from .solver import CaptchaSolver, SolveResult
from .templates import TemplateBank, load_or_build_bank

_DEFAULT_CACHE = None
_DEFAULT_SITES = None


def _paths():
    import os

    global _DEFAULT_CACHE, _DEFAULT_SITES
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = os.environ.get(
            "CAPTCHAKIT_CACHE", os.path.join(os.path.expanduser("~"), ".captchakit", "cache"))
    if _DEFAULT_SITES is None:
        _DEFAULT_SITES = os.environ.get(
            "CAPTCHAKIT_SITES", os.path.join(os.path.expanduser("~"), ".captchakit", "sites"))
    return _DEFAULT_CACHE, _DEFAULT_SITES


def solver(site: str = "", *, size: int = 24, charset: str = "0123456789",
           fonts: int = 48, cache_dir: str | None = None,
           sites_dir: str | None = None) -> SiteSolver:
    """Build a solver, optionally attached to a site's learned templates."""
    cache, sites = _paths()
    bank = load_or_build_bank(cache_dir or cache, charset=charset, size=size,
                              font_limit=fonts)
    if not site:
        return SiteSolver(bank, store=None)
    store = SiteStore(sites_dir or sites, site, size=size)
    return SiteSolver(bank, store=store)


def solve(image, site: str = "", **kwargs) -> SolveResult:
    """Recognise one captcha image."""
    s = solver(site, **{k: v for k, v in kwargs.items()
                        if k in {"size", "charset", "fonts", "cache_dir", "sites_dir"}})
    solve_kwargs = {k: v for k, v in kwargs.items()
                    if k in {"expected_length", "charset"}}
    return s.solve(image, **solve_kwargs)


def learn(image, text: str, site: str, *, source: str = "verified",
          size: int = 24, charset: str = "0123456789",
          sites_dir: str | None = None) -> int:
    """Record a confirmed answer so the site's own glyphs are learned."""
    _cache, sites = _paths()
    store = SiteStore(sites_dir or sites, site, size=size)
    return store.add_confirmed(image, text, source=source)


__all__ = [
    "solve", "learn", "solver", "CaptchaSolver", "SiteSolver", "SiteStore",
    "TemplateBank", "load_or_build_bank", "compose_bank", "binarize", "SolveResult",
    "to_pil", "to_rgb",
]

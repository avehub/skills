#!/usr/bin/env python3
"""Command-line entry point for the captcha OCR toolkit.

Usage from the Skill directory::

    python scripts/cli.py solve captcha.png --site example.com
    python scripts/cli.py status --site example.com
    python scripts/cli.py bench --count 60
    python scripts/cli.py fonts

Why this file exists separately from ``captchakit/cli.py``
--------------------------------------------------------
``captchakit/cli.py`` uses relative imports (``from .templates import ...``), so it only
works when imported as part of the package (``python -m captchakit.cli``).  Running it
directly as a script has no parent package and fails with
``ImportError: attempted relative import with no known parent package``.

This wrapper puts the package's parent directory on ``sys.path`` and delegates, so both
invocation styles work from a fresh clone with no install step.
"""
from __future__ import annotations

import os
import sys

# scripts/ is the package's parent: make ``import captchakit`` succeed.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from captchakit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

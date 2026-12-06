#!/usr/bin/env python3
"""Playwright integration: solve a captcha inside a real browser session.

Why the browser route matters
-----------------------------
Many captchas are bound to the session that requested them: the image and the
answer share a cookie, a hidden token, or a server-side nonce.  Solving the image
outside the browser and posting the answer separately therefore fails even when the
text is perfect.  Driving the browser keeps the session intact.

Take the image from the browser, not from a side request:

* ``locator.screenshot()`` for an ``<img>`` element (works through redirects and
  ``blob:`` URLs);
* or read corner pixels / a data URL when the element is a canvas.

Confirming the label
--------------------
Learn only from answers the site accepted (``source="verified"``), or from a human
(``source="human"``).  Never learn from an unverified guess: a wrong label poisons
the site bank, and the matcher is confident about its own poison.

Run:
    pip install playwright && playwright install chromium
    python examples/playwright_login.py --url https://your-own-service/login
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make the packaged toolkit importable: this file lives in scripts/examples/, so the
# package directory (scripts/captchakit) sits one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from captchakit import learn, solve                    # noqa: E402
from captchakit.render import save_explanation         # noqa: E402


def solve_in_browser(page, *, image_selector="#captcha-img", input_selector="#captcha",
                     submit_selector="#submit", success_selector=".welcome",
                     site="", confidence_floor=0.72, out_dir="examples/out"):
    """One attempt: screenshot the captcha, solve, type the answer, submit.

    Returns ``(accepted, result)``.  ``result`` is ``None`` if the solver abstained.
    """
    os.makedirs(out_dir, exist_ok=True)

    # A refresh in the UI must happen *before* the screenshot, or the image is
    # already stale and bound to the previous session token.
    try:
        page.reload(wait_until="domcontentloaded")
    except Exception:
        pass

    element = page.locator(image_selector)
    element.wait_for(state="visible", timeout=10_000)
    try:
        element.click()      # many captchas refresh on click; harmless if not
        time.sleep(0.4)
    except Exception:
        pass
    image = element.screenshot()

    result = solve(image, site=site)
    print(f"captcha read as {result.text!r} (confidence {result.confidence:.2f})")
    save_explanation(os.path.join(out_dir, "last_attempt.png"), image, result)

    if result.confidence < confidence_floor or not result.text:
        print("abstaining: confidence below the floor, refreshing instead of guessing")
        return False, None

    page.fill(input_selector, result.text)
    page.click(submit_selector)
    try:
        page.wait_for_selector(success_selector, timeout=10_000)
        accepted = True
    except Exception:
        accepted = False

    if accepted:
        # The server validated this exact image/answer pair.
        learn(image, result.text, site=site, source="verified")
        print("accepted by the site; the site bank learned this sample")
    return accepted, result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True, help="login page of a service you own or may test")
    ap.add_argument("--site", default="", help="site id for the learning store")
    ap.add_argument("--user", default="", help="username field value")
    ap.add_argument("--password", default="", help="password field value")
    ap.add_argument("--attempts", type=int, default=5)
    args = ap.parse_args(argv)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        for attempt in range(1, args.attempts + 1):
            print(f"--- attempt {attempt}")
            page.goto(args.url, wait_until="domcontentloaded")
            if args.user:
                page.fill("input[name=username]", args.user)
            if args.password:
                page.fill("input[name=password]", args.password)
            accepted, _ = solve_in_browser(page, site=args.site)
            if accepted:
                print("logged in")
                break
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Retry-loop integration: the production pattern that trains a site.

A captcha is a *one-shot* guess unless the site lets you retry.  Almost all
do.  That makes a retry loop strictly better than a single attempt:

* a low-confidence answer is discarded and the captcha refreshed, so a wrong guess
  usually costs one extra request instead of a failed action;
* every **accepted** answer is a free labelled training sample, and the site bank
  improves with each one.

Measured effect of this loop (see README section 2.3): per-character accuracy on a
new site goes from ~86 % cold to ~99 % after a few dozen confirmations.

Run:
    python examples/retry_loop.py --url https://your-own-service/login
    python examples/retry_loop.py --offline examples/captchas     # no network
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make the packaged toolkit importable: this file lives in scripts/examples/, so the
# package directory (scripts/captchakit) sits one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from captchakit import learn, solve                      # noqa: E402
from captchakit.render import save_explanation           # noqa: E402


MAX_ATTEMPTS = 10
CONFIDENCE_FLOOR = 0.72      # below this, refresh instead of submitting


def try_login(session, image, text):
    """Replace with your real submit call. Returns True if the site accepted it."""
    raise NotImplementedError


def run_loop(session, fetch_captcha, submit, site_id, out_dir="examples/out"):
    """Attempt a captcha until it is accepted or attempts run out.

    ``fetch_captcha()`` returns raw image bytes; ``submit(text)`` returns a bool.
    """
    os.makedirs(out_dir, exist_ok=True)
    stats = {"attempts": 0, "abstained": 0, "accepted": 0, "values": []}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        image = fetch_captcha()
        result = solve(image, site=site_id)
        stats["attempts"] = attempt
        stats["values"].append((result.text, round(result.confidence, 2)))

        if result.confidence < CONFIDENCE_FLOOR or not result.text:
            # Abstain: a refresh is cheaper than a rejected submission.
            stats["abstained"] += 1
            continue

        if submit(result.text):
            stats["accepted"] = 1
            # The site itself confirmed the label: the strongest training signal.
            learn(image, result.text, site=site_id, source="verified")
            return stats

        # Rejected: keep the evidence, do not learn from it.
        save_explanation(os.path.join(out_dir, f"reject_{attempt}.png"), image, result)

    return stats


def offline_demo(directory):
    """Run the loop against a directory of images, simulating accept/reject."""
    images = sorted(
        os.path.join(directory, name) for name in os.listdir(directory)
        if name.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not images:
        print(f"no images in {directory}")
        return
    site_id = "offline-demo"
    for path in images[:10]:
        with open(path, "rb") as fh:
            image = fh.read()
        result = solve(image, site=site_id)
        flag = "submit" if result.confidence >= CONFIDENCE_FLOOR else "abstain"
        print(f"{os.path.basename(path):24s} {result.text!r:10s} "
              f"conf={result.confidence:.2f}  -> {flag}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", help="base URL of a service you own or may test")
    ap.add_argument("--site", default="", help="site id for the learning store")
    ap.add_argument("--offline", help="directory of captcha images to read locally")
    args = ap.parse_args(argv)

    if args.offline:
        offline_demo(args.offline)
        return 0
    if not args.url:
        ap.error("either --url or --offline is required")
    print("This example needs your own fetch/submit implementation; see run_loop().")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

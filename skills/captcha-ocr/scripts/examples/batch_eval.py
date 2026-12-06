#!/usr/bin/env python3
"""Batch throughput example: measure accuracy and latency on a folder of images.

Batch mode is what you need before deploying to production, because it answers the
two questions that decide the operating point:

1. **What is the per-character accuracy on my site?**  Feed 50–200 captchas whose
   answers you know (or that you will confirm), and read the numbers.
2. **What is the latency?**  The solver is ~100 ms per image on a cold cache; with
   a warm site bank it is faster because the font is already narrowed.

Then choose the abstention threshold: the confidence value at which accuracy is
good enough to auto-submit.  `calibrate()` computes that trade-off directly, which
is far more useful than any fixed default.

Run:
    python examples/batch_eval.py path/to/labelled_captchas --labels labels.csv
    python examples/batch_eval.py path/to/captchas --threshold 0.7   # no labels
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time

# Make the packaged toolkit importable: this file lives in scripts/examples/, so the
# package directory (scripts/captchakit) sits one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from captchakit import solve                                        # noqa: E402
from captchakit.learning import SiteStore                           # noqa: E402


def read_labels(path):
    """Read ``filename,text`` pairs (CSV with or without a header)."""
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            if not row or len(row) < 2:
                continue
            name, text = row[0].strip(), row[1].strip()
            if name.lower() in {"file", "filename", "image"}:
                continue
            labels[os.path.basename(name)] = text
    return labels


def evaluate(directory, labels, site):
    rows = []
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
            continue
        path = os.path.join(directory, name)
        t0 = time.perf_counter()
        result = solve(path, site=site)
        ms = (time.perf_counter() - t0) * 1000
        truth = labels.get(name, "")
        correct = bool(truth) and result.text == truth
        char_ok = char_total = 0
        if truth and len(result.text) == len(truth):
            for a, b in zip(result.text, truth):
                char_total += 1
                char_ok += a == b
        rows.append({"file": name, "pred": result.text, "truth": truth,
                     "confidence": result.confidence, "correct": correct,
                     "char_ok": char_ok, "char_total": char_total, "ms": ms})
    return rows


def report(rows):
    if not rows:
        print("no images found")
        return
    labelled = [r for r in rows if r["truth"]]
    print(f"{len(rows)} images, {len(labelled)} labelled")
    if labelled:
        exact = sum(r["correct"] for r in labelled) / len(labelled)
        chars = sum(r["char_ok"] for r in labelled)
        total_chars = sum(r["char_total"] for r in labelled)
        char_acc = chars / total_chars if total_chars else float("nan")
        print(f"exact match     : {exact:.1%}")
        print(f"per character   : {char_acc:.1%}")
    print(f"median latency  : {statistics.median(r['ms'] for r in rows):.0f} ms")
    print(f"median confidence: {statistics.median(r['confidence'] for r in rows):.2f}")


def calibrate(rows, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """Accuracy among auto-submitted answers as the threshold rises."""
    labelled = [r for r in rows if r["truth"]]
    if not labelled:
        print("calibration needs labels")
        return
    print("\nthreshold   submitted   accuracy-on-submitted")
    for th in thresholds:
        submitted = [r for r in labelled if r["confidence"] >= th]
        if not submitted:
            print(f"   {th:.2f}         0              -")
            continue
        acc = sum(r["correct"] for r in submitted) / len(submitted)
        share = len(submitted) / len(labelled)
        print(f"   {th:.2f}    {len(submitted):3d} ({share:.0%})        {acc:.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory")
    ap.add_argument("--labels", help="CSV of filename,text")
    ap.add_argument("--site", default="", help="site id to use learned templates")
    ap.add_argument("--learn", action="store_true",
                    help="learn from correctly-read labelled images (confirmed by us)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="only report images above this confidence")
    ap.add_argument("--csv-out", default="", help="write per-image results here")
    args = ap.parse_args(argv)

    labels = read_labels(args.labels) if args.labels else {}
    rows = evaluate(args.directory, labels, args.site)
    report(rows)
    if labels:
        calibrate(rows)

    if args.learn and labels and args.site:
        from captchakit import learn

        added = 0
        for row in rows:
            if row["correct"]:
                added += learn(os.path.join(args.directory, row["file"]),
                               row["truth"], site=args.site, source="verified")
        print(f"\nlearned {added} templates into site {args.site!r}")

    if args.csv_out:
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

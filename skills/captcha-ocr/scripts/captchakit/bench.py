"""Benchmark harness: honest accuracy measurement on held-out fonts.

A toolkit like this is only useful if its accuracy can be measured, so the
benchmark deliberately splits the font list:

* templates are built from the *kept* fonts,
* evaluation captchas are rendered with *held-out* fonts,

which estimates how the recogniser behaves on a site whose font is not installed
locally.  Two configurations are reported, because they answer different questions:

``cold``
    Only the generic font bank.  This is the accuracy on a brand-new site.

``warm``
    After learning the site's own glyphs from a subset of its captchas.  This is
    the accuracy the toolkit reaches in real use, and it is not cheating: those
    confirmations come from a retry loop or a human, exactly as in production.

Usage::

    python -m captchakit.bench --count 120 --learn 40
"""
import argparse
import json
import random
import shutil
import sys
import tempfile

import numpy as np

from .fonts import discover_fonts
from .learning import SiteSolver, SiteStore
from .solver import CaptchaSolver
from .synthetic import SynthConfig, generate_samples
from .templates import TemplateBank, build_font_templates


def build_bank(fonts, size=24) -> TemplateBank:
    return TemplateBank(size=size, templates=build_font_templates(fonts=fonts, size=size))


def measure(solver, samples, *, learn_answers: bool = False) -> dict:
    correct = 0
    length_ok = 0
    char_ok = 0
    char_total = 0
    times = []
    errors = []
    for s in samples:
        if learn_answers:
            solver.solve(s.image, learn_from=s.text)
        r = solver.solve(s.image)
        if r.text == s.text:
            correct += 1
        else:
            errors.append({"truth": s.text, "pred": r.text,
                           "confidence": round(float(r.confidence), 3)})
        if len(r.text) == len(s.text):
            length_ok += 1
            for a, b in zip(r.text, s.text):
                char_total += 1
                if a == b:
                    char_ok += 1
        times.append(r.elapsed_ms)
    n = max(len(samples), 1)
    return {
        "samples": len(samples),
        "exact": correct,
        "exact_acc": round(correct / n, 4),
        "length_acc": round(length_ok / n, 4),
        "char_acc": round(char_ok / max(char_total, 1), 4),
        "median_ms": round(float(np.median(times)), 1) if times else 0.0,
        "errors": errors[:12],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark the captcha recogniser")
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--learn", type=int, default=0,
                    help="confirm this many captchas first, then measure the rest")
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--overlap", type=float, default=0.12)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    fonts = discover_fonts(limit=40)
    if len(fonts) <= args.holdout + 4:
        raise SystemExit("not enough fonts for a holdout split")
    rng = random.Random(args.seed)
    held = rng.sample(fonts, args.holdout)
    kept = [f for f in fonts if f not in held]
    print(f"bank fonts {len(kept)}   held-out fonts {len(held)}", file=sys.stderr)

    cfg = SynthConfig(overlap=args.overlap)
    print(f"config: overlap={cfg.overlap} rotate={cfg.rotate_max} len={cfg.length_min}-{cfg.length_max}", file=sys.stderr)
    results = {}

    # ---- cold: generic bank, one held-out font per simulated site ----------
    cold_total = {"samples": 0, "exact": 0, "char_ok": 0, "char_total": 0, "times": []}
    for site in held[:4]:
        samples = generate_samples([site], max(8, args.count // 4), cfg, seed=args.seed)
        bank = build_bank(kept)
        stats = measure(CaptchaSolver(bank), samples)
        cold_total["samples"] += stats["samples"]
        cold_total["exact"] += stats["exact"]
    results["cold"] = {
        "samples": cold_total["samples"],
        "exact_acc": round(cold_total["exact"] / max(cold_total["samples"], 1), 4),
    }

    # ---- warm: learn the site, measure the rest ---------------------------
    if args.learn > 0:
        warm_total = {"samples": 0, "exact": 0}
        curve = []
        for site in held[:3]:
            samples = generate_samples([site], args.count, cfg, seed=args.seed + 1)
            order = samples[:]
            random.Random(args.seed).shuffle(order)
            learn_set = order[: args.learn]
            test_set = order[args.learn:]
            root = tempfile.mkdtemp(prefix="captchakit-bench-")
            try:
                store = SiteStore(root, site.name, size=24)
                bank = build_bank(kept)
                solver = SiteSolver(bank, store=store)
                before = measure(solver, test_set)
                _ = measure(solver, learn_set, learn_answers=True)
                after = measure(solver, test_set)
                curve.append({
                    "site": site.name,
                    "before": before["exact_acc"],
                    "after": after["exact_acc"],
                    "before_char": before["char_acc"],
                    "after_char": after["char_acc"],
                })
                warm_total["samples"] += after["samples"]
                warm_total["exact"] += after["exact"]
            finally:
                shutil.rmtree(root, ignore_errors=True)
        results["warm"] = {
            "samples": warm_total["samples"],
            "exact_acc": round(warm_total["exact"] / max(warm_total["samples"], 1), 4),
            "sites": curve,
        }

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print(f"cold (generic bank)  : {results['cold']['exact_acc']:.1%} of "
              f"{results['cold']['samples']} captchas")
        if "warm" in results:
            print(f"warm (site learned)  : {results['warm']['exact_acc']:.1%} of "
                  f"{results['warm']['samples']} captchas")
            for row in results["warm"]["sites"]:
                print(f"   {row['site']:16s} {row['before']:.0%} -> {row['after']:.0%} "
                      f"(char {row['before_char']:.0%} -> {row['after_char']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

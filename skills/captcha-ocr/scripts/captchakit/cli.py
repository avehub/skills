"""Command-line entry point: ``captcha-ocr``.

Sub-commands
------------
``solve``    recognise one image or a whole directory and print JSON results
``label``    record a confirmed answer for an image (the learning step)
``status``   print a site's learning progress and glyph coverage
``bench``    measure cold vs warm accuracy on held-out synthetic fonts
``fonts``    list the fonts available to the template bank

Examples::

    captcha-ocr solve samples/sample_a.png
    captcha-ocr solve ./captchas --jsonl --confidence-threshold 0.7
    captcha-ocr label ./captchas/c1.png 3a5b --site login.example.com
    captcha-ocr status --site login.example.com
    captcha-ocr bench --count 100 --learn 30
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .templates import load_or_build_bank


def _default_cache() -> str:
    return os.environ.get("CAPTCHAKIT_CACHE", os.path.join(os.path.expanduser("~"), ".captchakit", "cache"))


def _default_sites() -> str:
    return os.environ.get("CAPTCHAKIT_SITES", os.path.join(os.path.expanduser("~"), ".captchakit", "sites"))


# --------------------------------------------------------------------------- #
# solve
# --------------------------------------------------------------------------- #
def cmd_solve(args) -> int:
    from .learning import SiteSolver, SiteStore

    bank = load_or_build_bank(_default_cache(), charset=args.charset,
                              size=args.size, font_limit=args.fonts, verbose=args.verbose)
    store = SiteStore(_default_sites(), args.site, size=args.size) if args.site else None
    solver = SiteSolver(bank, store=store) if store else None
    from .solver import CaptchaSolver

    plain = solver or CaptchaSolver(bank)

    paths = _collect(args.input)
    if not paths:
        print("no input images found", file=sys.stderr)
        return 2

    results = []
    failures = 0
    for path in paths:
        try:
            result = plain.solve(path, charset=args.charset or None,
                                 expected_length=args.length or None)
        except Exception as exc:  # a bad image must not abort a batch
            print(f"{path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        payload = {"file": path, **result.as_dict()}
        payload["auto_submit"] = bool(
            result.text and result.confidence >= args.confidence_threshold
            and len(result.text) >= (args.length or 3)
        )
        results.append(payload)
        if not args.jsonl:
            print(f"{path}\t{result.text}\tconf={result.confidence:.2f}"
                  f"\t{result.elapsed_ms:.0f}ms")
        else:
            print(json.dumps(payload, ensure_ascii=False))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
    if not args.jsonl:
        accepted = sum(1 for r in results if r["auto_submit"])
        print(f"\n{len(results)} images, {accepted} above the auto-submit threshold"
              f" ({args.confidence_threshold})", file=sys.stderr)
    return 0 if not failures else 1


# --------------------------------------------------------------------------- #
# label
# --------------------------------------------------------------------------- #
def cmd_label(args) -> int:
    from .learning import SiteStore

    store = SiteStore(_default_sites(), args.site, size=args.size)
    added = store.add_confirmed(args.image, args.text, source=args.source)
    if added:
        print(f"learned {added} glyph template(s) from {args.image}")
        print(f"coverage: {store.coverage(charset=args.charset)}")
    else:
        print(f"nothing learned from {args.image} "
              f"(already seen, or the text length does not match the glyphs)",
              file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def cmd_status(args) -> int:
    from .learning import SiteStore

    store = SiteStore(_default_sites(), args.site, size=args.size)
    print(json.dumps({"stats": store.stats.as_dict(),
                      "coverage": store.coverage(charset=args.charset)}, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# fonts
# --------------------------------------------------------------------------- #
def cmd_fonts(args) -> int:
    from .fonts import discover_fonts

    for spec in discover_fonts(limit=args.limit):
        print(f"{os.path.basename(spec.path):28s} index={spec.index} "
              f"{'bold' if spec.bold else '    '} {'italic' if spec.italic else '      '}")
    return 0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _collect(path) -> list[str]:
    if not path:
        return []
    if os.path.isdir(path):
        out = []
        for root, _dirs, files in os.walk(path):
            for name in sorted(files):
                if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")):
                    out.append(os.path.join(root, name))
        return out
    return [path]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="captcha-ocr",
                                 description="Self-learning OCR for short graphic captchas")
    ap.add_argument("--size", type=int, default=24, help="template grid size")
    ap.add_argument("--charset", default="0123456789",
                    help="characters the site can show (default: digits)")
    ap.add_argument("--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="recognise images")
    p.add_argument("input", help="image file or a directory")
    p.add_argument("--site", default="", help="site id; enables learned templates")
    p.add_argument("--length", type=int, default=0, help="expected number of characters")
    p.add_argument("--confidence-threshold", type=float, default=0.72)
    p.add_argument("--fonts", type=int, default=48, help="font families in the bank")
    p.add_argument("--jsonl", action="store_true", help="one JSON object per line")
    p.add_argument("--output", default="", help="also write results as a JSON array")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("label", help="confirm an answer and learn from it")
    p.add_argument("image")
    p.add_argument("text")
    p.add_argument("--site", default="default")
    p.add_argument("--source", default="human",
                   choices=["human", "verified", "agreed", "auto"])
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("status", help="learning progress for a site")
    p.add_argument("--site", default="default")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("fonts", help="list fonts the bank can use")
    p.add_argument("--limit", type=int, default=48)
    p.set_defaults(func=cmd_fonts)

    p = sub.add_parser("bench", help="measure cold vs warm accuracy",
                       conflict_handler="resolve")
    p.add_argument("--count", type=int, default=120)
    p.add_argument("--learn", type=int, default=0)
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--overlap", type=float, default=0.12)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_bench)
    return ap


def _cmd_bench(args) -> int:
    from .bench import main as bench_main

    argv = ["--count", str(args.count), "--holdout", str(args.holdout),
            "--seed", str(args.seed), "--overlap", str(args.overlap)]
    if args.learn:
        argv += ["--learn", str(args.learn)]
    if args.json:
        argv.append("--json")
    return bench_main(argv)


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

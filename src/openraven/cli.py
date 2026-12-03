"""Command line: ``openraven serve | fit | eval | bench | show``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

import numpy as np

from .model import DEMO_LAYOUTS


def _src(args):
    from .demo import open_source

    return open_source(args.data)


def cmd_serve(args) -> None:
    from .server import serve

    serve(args.host, args.port, args.data, args.threads)


def cmd_fit(args) -> None:
    """Fit on one seed's thirty puzzles; print the rules and one puzzle's rules in logic."""
    from .demo import DemoSet
    from .learner import articulate, evaluate, fit
    from .topos.theory import FORMULAS

    src = _src(args)
    demo = DemoSet.build(src, args.seed)
    th = fit(demo.train, args.mode)
    seen = [r for r in th.rules if r.support]
    print(f"{args.mode}: {len(th.rules)} of {len(FORMULAS)} formulas kept, from {len(demo.train)} puzzles, "
          f"{th.cpu_seconds * 1000:.1f} ms of processor time\n")
    print("  confirmed by the training puzzles:")
    for r in seen:
        d = r.as_dict()
        print(f"  {d['fol']:<34} {d['plain']:<50} {d['support']:>3}x  e.g. {d['sort_plain']} ({d['layout_plain']})")
    print(f"  ... and {len(th.rules) - len(seen)} more built from the same atoms by ∧")
    for name, ps in (("new (test)", demo.test), ("familiar (control)", demo.control)):
        e = evaluate(th, ps)
        print(f"\n{name}: {e['correct']} of {e['n']}", end="")
    print("\n")
    p = demo.test[0]
    print(f"{p.id}, in first-order logic:\n")
    print(articulate(th, p))


def cmd_eval(args) -> None:
    """The rule learner, in each mode, over many seeds and many test puzzles."""
    from .learner import MODES, evaluate, fit

    src = _src(args)
    test = [p for lay in DEMO_LAYOUTS for p in src.iter(lay, "test", args.n)]  # type: ignore[attr-defined]
    val = [p for lay in DEMO_LAYOUTS for p in src.iter(lay, "val", args.n)]  # type: ignore[attr-defined]
    print(f"puzzles: {src.name}; {len(test)} new (test), {len(val)} familiar (val); {args.seeds} draws of 30 to learn from\n")
    print(f"{'mode':<10}{'new: mean':>12}{'min':>8}{'familiar: mean':>17}{'min':>8}{'rules':>8}{'fit ms':>9}")
    out = {}
    for mode in MODES:
        accs, vals, nrules, ms = [], [], [], []
        for s in range(args.seeds if mode != "self" else 1):
            rng = np.random.default_rng(s)
            train = [p for lay in DEMO_LAYOUTS for p in src.sample(lay, "train", 5, rng)]
            th = fit(train, mode)
            accs.append(evaluate(th, test)["correct"] / len(test))
            vals.append(evaluate(th, val)["correct"] / len(val))
            nrules.append(len(th.rules))
            ms.append(th.cpu_seconds * 1000)
        out[mode] = {"test": float(np.mean(accs)), "test_min": float(np.min(accs)), "val": float(np.mean(vals)),
                     "val_min": float(np.min(vals))}
        print(f"{mode:<10}{np.mean(accs):>12.4f}{np.min(accs):>8.4f}{np.mean(vals):>17.4f}{np.min(vals):>8.4f}"
              f"{np.mean(nrules):>8.1f}{np.mean(ms):>9.2f}")
    if args.json:
        print(json.dumps(out))


def cmd_bench(args) -> None:
    """The demo's comparison for one seed, transformer included, as a table."""
    from .demo import DemoSet, fit_summary
    from .transformer import Config, run_job

    src = _src(args)
    demo = DemoSet.build(src, args.seed)
    f = fit_summary(demo)
    t0 = time.time()

    def emit(d: dict) -> None:
        if "step" in d and d.get("step") and d["step"] % 100 == 0:
            print(f"  transformer: step {d['step']} of {d['steps']}, loss {d.get('loss', 0):.3f}", file=sys.stderr)

    cfg = Config(seed=args.seed, threads=args.threads, steps=args.steps)
    r = run_job(demo.transformer_train(src), {"test": demo.test, "control": demo.control}, cfg, emit)
    W = 10  # watts per core, as on the page
    rows = [
        ("puzzles to learn from", f"{r['puzzles']:,}", f"{len(demo.train)}"),
        ("processor time to learn", f"{r['cpu_seconds']:.1f} s", f"{f['cpu_seconds'] * 1000:.1f} ms"),
        ("energy to learn (10 W/core)", f"{r['cpu_seconds'] * W:,.0f} J", f"{f['cpu_seconds'] * W:.3f} J"),
        ("new puzzles solved", f"{r['correct']['test']} of {len(demo.test)}", f"{f['correct']['test']} of {len(demo.test)}"),
        ("familiar puzzles solved", f"{r['correct']['control']} of {len(demo.control)}",
         f"{f['correct']['control']} of {len(demo.control)}"),
        ("what it keeps", f"{r['params']:,} weights", f"{len(f['rules'])} formulas"),
    ]
    print(f"\nseed {args.seed} · puzzles: {src.name} · wall time {time.time() - t0:.0f} s\n")
    print(f"{'':<30}{'transformer':>18}{'rule learner':>16}")
    for name, a, b in rows:
        print(f"{name:<30}{a:>18}{b:>16}")
    print(f"\nablation, rules kept per attribute: new {f['perattr']['correct']['test']} of {len(demo.test)}, "
          f"familiar {f['perattr']['correct']['control']} of {len(demo.control)}")
    print(f"ablation, no learning (every formula): new {f['self']['correct']['test']} of {len(demo.test)}, "
          f"familiar {f['self']['correct']['control']} of {len(demo.control)}")


def cmd_show(args) -> None:
    """Draw a puzzle: the 3x3 grid (answer in place) and the eight candidates, to a PNG."""
    from PIL import Image, ImageDraw

    p = _src(args).load(args.id)
    im = p.images()
    s, g = im.shape[1], 4
    W = 4 * s + 5 * g
    out = Image.new("L", (W, 3 * (s + g) + g + 2 * (s + g) + 3 * g), 255)
    d = ImageDraw.Draw(out)
    for i in range(9):
        src_i = i if i < 8 else 8 + p.target
        x, y = g + (i % 3) * (s + g), g + (i // 3) * (s + g)
        out.paste(Image.fromarray(im[src_i]), (x, y))
        d.rectangle([x - 1, y - 1, x + s, y + s], outline=0)
    y0 = 3 * (s + g) + 3 * g
    for j in range(8):
        x, y = g + (j % 4) * (s + g), y0 + (j // 4) * (s + g)
        out.paste(Image.fromarray(im[8 + j]), (x, y))
        d.rectangle([x - 1, y - 1, x + s, y + s], outline=0, width=3 if j == p.target else 1)
    out.save(args.out)
    print(f"{p.id}: answer {p.target}; rules {p.rules}\nwrote {args.out}")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="openraven", description=__doc__)
    ap.add_argument("--data", default=None, help="a RAVEN-format dataset directory (default: generated puzzles, "
                                                  "or $OPENRAVEN_DATA)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="serve the demo page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("fit", help="fit the rule learner on one seed and print its rules")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mode", default="learned", choices=["learned", "perattr", "self"])
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("eval", help="evaluate the rule learner over many seeds")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n", type=int, default=300, help="test puzzles per layout")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("bench", help="the full comparison on one seed, transformer included")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=900)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("show", help="draw one puzzle to a PNG")
    p.add_argument("id", help="a puzzle id, e.g. distribute_four/12/test")
    p.add_argument("--out", default="puzzle.png")
    p.set_defaults(func=cmd_show)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

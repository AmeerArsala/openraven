"""What the demo shows for one seed: which puzzles, what the rule learner made of them, and its articulated rules.

Everything here is a pure function of (puzzle source, seed), so the server can cache it.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import numpy as np

from .learner import Theory, articulate, evaluate, fit, reasons, solve, values
from .model import DEMO_LAYOUTS, LAYOUTS, Puzzle
from .topos.objects import Interval, vocabulary
from .topos.theory import FORMULAS

N_TRAIN = 5  # per layout: 30 puzzles to learn from
N_TEST = 4  # per layout: 24 new puzzles
N_TRANSFORMER = 500  # per layout: the transformer's 3,000

CATCH = ("In the puzzles they learn from, the kind of shape (triangle, square, circle ...) never changes in a "
         "pattern along the rows: it stays the same, or, in the grids, the kinds come mixed.")
CATCH_NEW = "In these, it does: along every row the kind of shape changes from picture to picture, in a pattern."


class Source(Protocol):
    name: str

    def load(self, pid: str) -> Puzzle: ...

    def sample(self, layout: str, split: str, k: int, rng: np.random.Generator) -> list[Puzzle]: ...


def open_source(path: Optional[str] = None) -> Source:
    """A RAVEN-format dataset directory if given (or in $OPENRAVEN_DATA), else puzzles generated on demand."""
    path = path or os.environ.get("OPENRAVEN_DATA")
    if path:
        from .data.airaven import RavenDir

        src = RavenDir(path)
        src.name = f"dataset at {path}"  # type: ignore[attr-defined]
        return src  # type: ignore[return-value]
    from .data.generate import GeneratedSource

    return GeneratedSource()


@dataclass
class DemoSet:
    seed: int
    train: list[Puzzle]
    test: list[Puzzle]
    control: list[Puzzle]

    @classmethod
    def build(cls, src: Source, seed: int, layouts: Sequence[str] = DEMO_LAYOUTS) -> "DemoSet":
        rng = np.random.default_rng(seed)
        train = [p for lay in layouts for p in src.sample(lay, "train", N_TRAIN, rng)]
        test = [p for lay in layouts for p in src.sample(lay, "test", N_TEST, rng)]
        control = [p for lay in layouts for p in src.sample(lay, "val", N_TEST, rng)]
        for ps in (train, test, control):
            rng.shuffle(ps)  # type: ignore[arg-type]
        return cls(seed, train, test, control)

    def transformer_train(self, src: Source, layouts: Sequence[str] = DEMO_LAYOUTS) -> list[Puzzle]:
        """The transformer's 3,000: drawn from the same training split, and including the rule learner's 30."""
        rng = np.random.default_rng(self.seed + 10_000)
        seen = {p.id for p in self.train}
        more = [p for lay in layouts for p in src.sample(lay, "train", N_TRANSFORMER, rng) if p.id not in seen]
        return (self.train + more)[: N_TRANSFORMER * len(layouts)]

    def describe(self) -> dict:
        def ids(ps: list[Puzzle]) -> list[dict]:
            return [{"id": p.id, "target": p.target, "layout": p.layout} for p in ps]

        return {"seed": self.seed, "catch": CATCH, "catch_new": CATCH_NEW,
                "train": ids(self.train), "test": ids(self.test), "control": ids(self.control)}


def _scored(theory: Theory, demo: DemoSet) -> dict:
    out: dict = {"answers": {}, "correct": {}, "per_layout": defaultdict(dict), "cpu_seconds_answer": 0.0}
    for name, ps in (("test", demo.test), ("control", demo.control)):
        e = evaluate(theory, ps)
        out["answers"][name] = e["answers"]
        out["correct"][name] = e["correct"]
        out["cpu_seconds_answer"] += e["cpu_seconds"]
        for p, a in zip(ps, e["answers"]):
            d = out["per_layout"][p.layout]
            d[name] = d.get(name, 0) + int(a == p.target)
    out["per_layout"] = dict(out["per_layout"])
    out["cpu_seconds_answer"] = round(out["cpu_seconds_answer"], 4)
    return out


def fit_summary(demo: DemoSet) -> dict:
    """The rule learner on this seed: its rules, its answers, and the two ablations."""
    # Fitting is quick; time it over a few repeats so the figure is not just timer noise.
    reps, t0 = 5, time.process_time()
    for _ in range(reps):
        theory = fit(demo.train)
    cpu = (time.process_time() - t0) / reps
    vocab = {t.plain for p in demo.train for t in vocabulary(p.grid())}
    out = {"seed": demo.seed, "cpu_seconds": round(cpu, 5), "rules": [r.as_dict() for r in theory.rules],
           "row_example": row_example(theory, demo.train), "formulas": len(FORMULAS), "terms": len(vocab)}
    out.update(_scored(theory, demo))
    for mode in ("perattr", "self"):
        th = fit(demo.train, mode)
        s = _scored(th, demo)
        out[mode] = {"rules": len(th.rules), "correct": s["correct"], "per_layout": s["per_layout"],
                     "answers": s["answers"]}
    return out


def row_example(theory: Theory, train: Sequence[Puzzle]) -> Optional[dict]:
    """One row of one training puzzle, in the learner's terms: three panels, a sort, three values and the rule."""
    steps = [r.formula for r in theory.rules if r.formula.even_step in (1, -1)]
    best = None
    for p in train:
        grid = p.grid()
        for t in vocabulary(grid):
            if not isinstance(t.model, Interval) or t.acc == "count":
                continue
            vals = values(t, grid)
            for f in steps:
                if f.truth(t.model, vals).is_top:
                    score = (t.acc == "shade", t.multi)  # shades read best as bars; grids show the "every shape" part
                    if best is None or score > best[0]:
                        best = (score, p, t, f, vals[:3])
    if best is None:
        return None
    _, p, t, f, row = best
    return {"pid": p.id, "row": 0, "panels": [0, 1, 2], "sort_plain": t.plain, "layout_plain": LAYOUTS[p.layout].plain,
            "values": [int(v) + 1 for v in row], "top": t.model.hi + 1, "rule_plain": f.plain(t.model.kind),
            "fol": f.fol(t.fol, t.model.kind)[0], "construction": t.construction}


def finals(demo: DemoSet, theory: Optional[Theory] = None) -> list[dict]:
    """For one test puzzle per layout that the learner solved: its rules in first-order logic."""
    theory = theory or fit(demo.train)
    out, seen = [], set()
    for p in demo.test:
        if p.layout in seen:
            continue
        a = solve(theory, p)
        if a.choice != p.target:
            continue
        seen.add(p.layout)
        why = [{"term": f.term.plain, "construction": f.term.construction, "rule": f.formula.plain(f.term.model.kind),
                "known": f.known.describe(), "with_answer": "⊤"} for f in reasons(theory, p, p.target)]
        out.append({"id": p.id, "answer": p.target, "layout_plain": LAYOUTS[p.layout].plain,
                    "fol": articulate(theory, p, p.target), "truths": why})
    return out

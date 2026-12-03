"""The rule learner: which formulas of T do the puzzles make true, and which panel makes them true again.

Everything is phrased in the presheaf topos of ``topos/site.py``:

* **Fitting.** Each training grid, answer in place, is a global section. For each term of
  its generated vocabulary, the learner finds the formula of shortest description whose
  truth value χ_φ is ⊤ (true on every region). That formula, and each of its atoms (its
  equations), is counted once. The learned theory is every formula built by ∧ from learned
  atoms, and how often each was confirmed becomes a prior over them. Rules are kept per
  *formula*, not per sort: a formula is syntax, and it can be interpreted in any model of T.

* **Answering.** The eight known cells are a section over the sieve K. A rule is *in
  force* for a term when χ_φ ≥ K: it holds wherever the known part can check it. Each
  candidate extends the section to the whole grid; for each term, the in-force rules of
  shortest description given the prior (and that some candidate extends to ⊤) cast the
  term's vote, shared among the candidates whose extension makes their truth value ⊤.
  Terms that factor through a term already constrained do not vote.

Three modes, for comparison:

* ``learned``  (default) rules per formula, interpreted in every model,
* ``perattr``  rules per (attribute, formula): the ablation where a rule seen on sizes stays about sizes,
* ``self``     no training: every formula of the space is in play.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .model import LAYOUTS, Panel, Puzzle
from .topos.objects import Term, vocabulary
from .topos.site import Sieve, in_force
from .topos.theory import FORMULAS, Formula, Step

MODES = ("learned", "perattr", "self")


def values(t: Term, panels: Sequence[Panel]) -> list:
    return [t(p) for p in panels]


@dataclass
class Rule:
    formula: Formula
    support: int
    seen_on: Counter  # (term.plain, layout plain) -> count
    attr: Optional[str] = None  # perattr mode: the attribute (kind, size, ..., place, count) it was learned on

    def as_dict(self) -> dict:
        seen = [{"sort_plain": s, "layout_plain": l, "n": n} for (s, l), n in self.seen_on.most_common()]
        return {
            "plain": self.formula.plain() + (f" (on {self.attr})" if self.attr else ""),
            "fol": self.formula.fol(lambda v: v)[0] if not self.formula.rot else "(x′, y′, z′) ∈ rot(x, y, z)",
            "mdl": self.formula.mdl,
            "sort_plain": seen[0]["sort_plain"] if seen else "",
            "layout_plain": seen[0]["layout_plain"] if seen else "",
            "support": self.support,
            "seen_on": seen,
        }


@dataclass
class Theory:
    mode: str
    rules: list[Rule]
    cpu_seconds: float = 0.0
    puzzles: int = 0

    def applicable(self, t: Term) -> list[Rule]:
        if self.mode == "perattr":
            return [r for r in self.rules if r.attr == _attr(t)]
        return self.rules

    def as_dict(self) -> dict:
        return {"mode": self.mode, "puzzles": self.puzzles, "cpu_seconds": round(self.cpu_seconds, 4),
                "rules": [r.as_dict() for r in self.rules]}


def _attr(t: Term) -> str:
    return t.attr or t.acc


def explain(t: Term, grid: Sequence[Panel]) -> Optional[Formula]:
    """The formula of shortest description whose truth value on this full grid is ⊤."""
    vals = values(t, grid)
    for f in FORMULAS:
        if f.truth(t.model, vals).is_top:
            return f
    return None


def fit(puzzles: Sequence[Puzzle], mode: str = "learned", min_support: int = 1) -> Theory:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t0 = time.process_time()
    if mode == "self":
        return Theory(mode, [Rule(f, 0, Counter()) for f in FORMULAS], time.process_time() - t0, 0)
    support: Counter = Counter()  # (formula, attr) -> times it was the best explanation
    atoms: Counter = Counter()  # (atom, attr) -> times it was part of the best explanation
    seen: dict = defaultdict(Counter)
    for p in puzzles:
        grid = p.grid()
        lay = LAYOUTS[p.layout].plain
        for t in vocabulary(grid):
            f = explain(t, grid)
            if f is None:
                continue
            a = _attr(t) if mode == "perattr" else None
            support[(f, a)] += 1
            seen[(f, a)][(t.plain, lay)] += 1
            for atom in f.atoms:
                atoms[(atom, a)] += 1
    # The theory: every formula all of whose atoms were learned. Theories are closed under ∧, so a rule
    # first seen inside a longer conjunction (say z = x − y − 1 next to a chance y = x − 1) is learned too.
    learned = {a for (_, a) in atoms}
    rules = [Rule(f, support.get((f, a), 0), seen.get((f, a), Counter()), a)
             for a in learned for f in FORMULAS
             if all(atoms.get((atom, a), 0) >= min_support for atom in f.atoms)]
    rules.sort(key=lambda r: (-r.support, r.formula.mdl))
    return Theory(mode, rules, time.process_time() - t0, len(puzzles))


@dataclass
class Finding:
    """A rule in force for one term of a puzzle: its truth on the known part, and which candidates make it ⊤."""

    term: Term
    formula: Formula
    support: int
    known: Sieve
    satisfied: list  # 8 booleans


@dataclass
class Answer:
    choice: int
    scores: list[float]
    findings: list[Finding] = field(default_factory=list)

    @property
    def tied(self) -> bool:
        return self.scores.count(max(self.scores)) > 1

    def kept(self, i: int) -> list[Finding]:
        return [f for f in self.findings if f.satisfied[i]]


def solve(theory: Theory, p: Puzzle) -> Answer:
    ctx, cands = p.context, p.candidates
    findings: list[Finding] = []
    for t in vocabulary(ctx):
        known = values(t, ctx) + [None]
        ninth = values(t, cands)
        for r in theory.applicable(t):
            chi = r.formula.truth(t.model, known)
            if not in_force(chi):
                continue
            sat = [r.formula.truth(t.model, known[:8] + [v]).is_top for v in ninth]
            if any(sat):  # some extension of the section makes it true
                findings.append(Finding(t, r.formula, r.support, chi, sat))
    scores = [0.0] * 8
    for fs in _votes(findings).values():
        for f in fs:
            for i in range(8):
                if f.satisfied[i]:
                    scores[i] += 1.0 / len(fs)
    return Answer(max(range(8), key=lambda i: (scores[i], -i)), scores, findings)


BETA = 6  # bits of description length saved by each doubling of how often training confirmed a formula


def rank(f: Finding) -> tuple:
    """Shortest description first, where a formula's description is shortened by the evidence for it.

    Its own length and what it leaves unexplained (``mdl``), minus β log₂(1 + support): the
    prior learned from the training puzzles. Unseen formulas pay their full syntactic price.
    """
    return (f.formula.mdl - BETA * math.log2(1 + f.support), f.formula.mdl)


def _votes(findings: list[Finding]) -> dict:
    """For each term that adds information, its best in-force rules (Occam's razor, with the learned prior).

    A term that factors through another (count = card ∘ supp factors through place = supp) adds nothing
    once the other is constrained by a rule in force, so it does not vote: its vote could only repeat
    the other's, or contradict it by coincidence.
    """
    by_term: dict = defaultdict(list)
    for f in findings:
        by_term[f.term].append(f)
    constrained = {(t.comp, t.path) for t in by_term}
    out = {}
    for t, fs in by_term.items():
        if any((t.comp, t.path[:k]) in constrained for k in range(1, len(t.path))):
            continue
        best = min(rank(f) for f in fs)
        out[t] = [f for f in fs if rank(f) == best]
    return out


def evaluate(theory: Theory, puzzles: Sequence[Puzzle]) -> dict:
    t0 = time.process_time()
    answers = [solve(theory, p) for p in puzzles]
    return {
        "answers": [a.choice for a in answers],
        "correct": sum(a.choice == p.target for a, p in zip(answers, puzzles)),
        "ties": sum(a.tied for a in answers),
        "n": len(puzzles),
        "cpu_seconds": time.process_time() - t0,
    }


# --------------------------------------------------------------------------- articulation


def reasons(theory: Theory, p: Puzzle, answer: Optional[int] = None) -> list[Finding]:
    """The rules the chosen panel satisfies: per term, the one of shortest description. In vocabulary order."""
    a = solve(theory, p)
    pick = a.choice if answer is None else answer
    best: dict = {}
    for f in a.kept(pick):
        if f.term not in best or rank(f) < rank(best[f.term]):
            best[f.term] = f
    order = {t: i for i, t in enumerate(vocabulary(p.context))}
    return [f for f in sorted(best.values(), key=lambda f: order[f.term]) if not _trivial(f)]


def articulate(theory: Theory, p: Puzzle, answer: Optional[int] = None) -> str:
    """The rules of one puzzle in first-order logic, as the learner found them."""
    chosen = reasons(theory, p, answer)
    rows = [f for f in chosen if not f.formula.rot]
    cross = [f for f in chosen if f.formula.rot]
    out = []
    if rows:
        out.append("∀ row (x, y, z):")
        out += ["  " + line for f in rows for line in f.formula.fol(f.term.fol, f.term.model.kind)]
    if cross:
        out.append("∀ rows (x, y, z) ≠ (x′, y′, z′):")
        out += ["  " + line for f in cross for line in f.formula.fol(f.term.fol, f.term.model.kind)]
    where = []
    if any(f.term.model.kind != "ordinal" and _has_step(f.formula) for f in chosen):
        where.append("  σ: every place moved one step round")
    if any(f.term.model.kind == "bag" for f in chosen):
        where.append("  kinds, sizes, shades: the values the shapes hold, as a multiset")
    if any(f.term.model.kind == "arrangement" for f in chosen):
        where.append("  kind_at, size_at, shade_at: the value at each place")
    if cross:
        where.append("  rot(a, b, c) = {(a, b, c), (b, c, a), (c, a, b)}")
    if where:
        out.append("where")
        out += where
    return "\n".join(out)


def _has_step(f: Formula) -> bool:
    def walk(t) -> bool:
        if isinstance(t, Step):
            return True
        return any(walk(getattr(t, k)) for k in ("a", "b") if hasattr(t, k))

    return any(walk(e.rhs) for e in f.eqs)


def _trivial(f: Finding) -> bool:
    """The outer shape is always white: saying so is true but tells nobody anything."""
    return f.formula.is_same and f.term.role == "outer" and f.term.acc == "shade"

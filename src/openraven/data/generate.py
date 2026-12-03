"""Our own Raven matrices, so the project runs without downloading a dataset.

A clean-room generator in the style of RAVEN / I-RAVEN / A-I-RAVEN:

* seven layouts, each a few components (a single shape, a 2x2 or 3x3 grid, left-right,
  up-down, a shape or a 2x2 grid inside a shape),
* rules along the rows on Number or Position, Type, Size and Color: Constant,
  Progression, Arithmetic, Distribute_Three,
* the eight candidates built as in I-RAVEN: three attributes of the answer are each
  given one other value, and the candidates are the eight combinations, so no candidate
  can be spotted without the grid,
* the A-I-RAVEN "type" split: in ``train`` and ``val`` the kind of shape never follows a
  pattern (Constant; in grids the kinds may come mixed), in ``test`` it always does
  (Progression or Distribute_Three).

Every puzzle id ``<layout>/<n>/<split>`` determines its puzzle, so any puzzle can be
regenerated from its id alone.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..model import LAYOUTS, Component, Entity, Panel, Puzzle

SPLITS = ("train", "val", "test")
SPLIT_SIZE = {"train": 6000, "val": 2000, "test": 2000}


def _grid(n: int, lo: float, hi: float, size: float) -> tuple:
    cs = np.linspace(lo, hi, n)
    return tuple((round(float(y), 4), round(float(x), 4), size, size) for y in cs for x in cs)


@dataclass(frozen=True)
class CompSpec:
    role: str
    slots: tuple
    kinds: tuple[int, int] = (0, 4)
    sizes: tuple[int, int] = (0, 5)
    shades: tuple[int, int] = (0, 9)
    outer: bool = False

    @property
    def multi(self) -> bool:
        return len(self.slots) > 1


_OUTER = dict(sizes=(3, 5), shades=(0, 0), outer=True)
SPECS: dict[str, tuple[CompSpec, ...]] = {
    "center_single": (CompSpec("shape", ((0.5, 0.5, 1, 1),)),),
    "distribute_four": (CompSpec("shapes", _grid(2, 0.25, 0.75, 0.5)),),
    "distribute_nine": (CompSpec("shapes", _grid(3, 0.16, 0.83, 0.33)),),
    "left_center_single_right_center_single": (
        CompSpec("left", ((0.5, 0.25, 0.5, 0.5),)), CompSpec("right", ((0.5, 0.75, 0.5, 0.5),))),
    "up_center_single_down_center_single": (
        CompSpec("top", ((0.25, 0.5, 0.5, 0.5),)), CompSpec("bottom", ((0.75, 0.5, 0.5, 0.5),))),
    "in_center_single_out_center_single": (
        CompSpec("outer", ((0.5, 0.5, 1, 1),), **_OUTER), CompSpec("inner", ((0.5, 0.5, 0.33, 0.33),))),
    "in_distribute_four_out_center_single": (
        CompSpec("outer", ((0.5, 0.5, 1, 1),), **_OUTER), CompSpec("inner", _grid(2, 0.42, 0.58, 0.15))),
}


class Reject(Exception):
    """This draw of rules cannot be realised; draw again."""


# --------------------------------------------------------------------------- rules on numbers


def _rows(rule: str, lo: int, hi: int, rng: np.random.Generator, arith_offset: int = 0) -> np.ndarray:
    """A 3x3 matrix of values in lo..hi following the rule along every row."""
    m = np.zeros((3, 3), int)
    if rule == "Constant":
        for r in range(3):
            m[r] = rng.integers(lo, hi + 1)
    elif rule == "Progression":
        ks = [k for k in (1, -1, 2, -2) if hi - lo >= 2 * abs(k)]
        if not ks:
            raise Reject
        k = int(rng.choice(ks))
        for r in range(3):
            first = rng.integers(lo + max(0, -2 * k), hi - max(0, 2 * k) + 1)
            m[r] = [first, first + k, first + 2 * k]
    elif rule == "Arithmetic":
        add = bool(rng.integers(2))
        for r in range(3):
            opts = [(x, y) for x in range(lo, hi + 1) for y in range(lo, hi + 1)
                    if lo <= (x + y + arith_offset if add else x - y - arith_offset) <= hi
                    and (y != 0 or arith_offset != 0)]  # adding nothing would read as Constant
            if not opts:
                raise Reject
            x, y = opts[rng.integers(len(opts))]
            m[r] = [x, y, x + y + arith_offset if add else x - y - arith_offset]
    elif rule == "Distribute_Three":
        if hi - lo < 2:
            raise Reject
        vals = rng.choice(np.arange(lo, hi + 1), 3, replace=False)
        shift = 1 if rng.integers(2) else 2
        for r in range(3):
            m[r] = np.roll(vals, -shift * r)
    else:
        raise ValueError(rule)
    return m


def _places_rows(rule: str, n: int, rng: np.random.Generator) -> list[list[frozenset]]:
    """A 3x3 matrix of sets of occupied slots (out of n) following a Position rule."""

    def rand_set(k: int) -> frozenset:
        return frozenset(int(i) for i in rng.choice(n, k, replace=False))

    out = []
    if rule == "Progression":
        k = int(rng.choice((1, -1, 2, -2)))
        count = int(rng.integers(1, n))
        for _ in range(3):
            s = rand_set(count)
            row = [s, frozenset((i + k) % n for i in s), frozenset((i + 2 * k) % n for i in s)]
            if len(set(row)) < 3:
                raise Reject
            out.append(row)
    elif rule == "Arithmetic":
        add = bool(rng.integers(2))
        for _ in range(3):
            for _try in range(50):
                a, b = rand_set(int(rng.integers(1, n))), rand_set(int(rng.integers(1, n)))
                if add and not b <= a and len(a | b) < n + 1:
                    out.append([a, b, a | b])
                    break
                if not add and b < a and (a - b):
                    out.append([a, b, a - b])
                    break
            else:
                raise Reject
    elif rule == "Distribute_Three":
        count = int(rng.integers(1, n))
        sets: list[frozenset] = []
        while len(sets) < 3:
            s = rand_set(count)
            if s not in sets:
                sets.append(s)
        shift = 1 if rng.integers(2) else 2
        for r in range(3):
            out.append([sets[(c + shift * r) % 3] for c in range(3)])
    else:
        raise ValueError(rule)
    return out


# --------------------------------------------------------------------------- one component


@dataclass
class CompPlan:
    spec: CompSpec
    rules: dict  # attribute -> rule name; attribute in Number | Position | Number/Position | Type | Size | Color
    places: list  # 9 sets of slots (row-major)
    values: dict  # attr -> 9 values (uniform) or None
    bags: dict  # attr -> 3 bags (per row) for mixed attributes


def _plan_component(spec: CompSpec, split: str, rng: np.random.Generator) -> CompPlan:
    rules: dict = {}
    n = len(spec.slots)
    places: list
    if spec.multi:
        choice = rng.choice(["Constant", "Number:Progression", "Number:Arithmetic", "Number:Distribute_Three",
                             "Position:Progression", "Position:Arithmetic", "Position:Distribute_Three"])
        if choice == "Constant":
            rules["Number/Position"] = "Constant"
            k = int(rng.integers(1, n + 1))
            places = []
            for _ in range(3):
                s = frozenset(int(i) for i in rng.choice(n, k, replace=False))
                places += [s, s, s]
        else:
            attr, rule = choice.split(":")
            rules[attr] = rule
            if attr == "Number":
                counts = _rows(rule, 1, n, rng)
                places = [frozenset(int(i) for i in rng.choice(n, int(c), replace=False)) for c in counts.ravel()]
            else:
                places = [s for row in _places_rows(rule, n, rng) for s in row]
    else:
        rules["Number/Position"] = "Constant"
        places = [frozenset({0})] * 9

    if split == "test":
        rules["Type"] = str(rng.choice(["Progression", "Distribute_Three"]))
    else:
        rules["Type"] = "Constant"
    size_rules = ["Constant", "Progression", "Distribute_Three"] + ([] if spec.outer else ["Arithmetic"])
    rules["Size"] = str(rng.choice(size_rules))
    rules["Color"] = "Constant" if spec.outer else str(rng.choice(["Constant", "Progression", "Arithmetic", "Distribute_Three"]))

    values: dict = {}
    bags: dict = {}
    counts_constant = len({len(s) for s in places[0:3]}) == 1 and len({len(s) for s in places[3:6]}) == 1 \
        and len({len(s) for s in places[6:9]}) == 1
    for attr, key, (lo, hi), offset in (("kind", "Type", spec.kinds, 0), ("size", "Size", spec.sizes, 1),
                                        ("shade", "Color", spec.shades, 0)):
        rule = rules[key]
        if rule == "Constant" and spec.multi and counts_constant and lo < hi and rng.random() < 0.5:
            # Mixed: the shapes of a panel disagree, and every panel of a row carries the same bag of values.
            bags[attr] = [[int(v) for v in rng.integers(lo, hi + 1, len(places[3 * r]))] for r in range(3)]
            if all(len(set(b)) == 1 for b in bags[attr]):
                del bags[attr]
            else:
                values[attr] = None
                continue
        values[attr] = [int(v) for v in _rows(rule, lo, hi, rng, offset).ravel()]
    return CompPlan(spec, rules, places, values, bags)


def _entities(plan: CompPlan, cell: int, rng: np.random.Generator) -> tuple:
    places, values, bags = plan.places[cell], plan.values, plan.bags
    slots = sorted(places)
    attrs = {}
    for a in ("kind", "size", "shade"):
        if values.get(a) is None:
            bag = list(bags[a][cell // 3])
            rng.shuffle(bag)
            attrs[a] = bag
        else:
            v = values[a][cell] if isinstance(values[a], list) else values[a]
            attrs[a] = [v] * len(slots)
    return tuple(Entity(s, attrs["kind"][i], attrs["size"][i], attrs["shade"][i], int(rng.integers(0, 8)))
                 for i, s in enumerate(slots))


# --------------------------------------------------------------------------- candidates (I-RAVEN style)


def _alternatives(plan: CompPlan, rng: np.random.Generator) -> dict:
    """For each attribute of the answer that a candidate may change, one other value for it."""
    spec, ans = plan.spec, 8
    alts = {}
    for a, (lo, hi) in (("kind", spec.kinds), ("size", spec.sizes), ("shade", spec.shades)):
        if lo == hi:
            continue
        if plan.values[a] is None:
            bag = plan.bags[a][2]
            for _ in range(20):
                new = [int(v) for v in rng.integers(lo, hi + 1, len(bag))]
                if sorted(new) != sorted(bag) and len(set(new)) > 1:
                    alts[a] = ("bag", new)
                    break
        else:
            cur = plan.values[a][ans]
            alts[a] = ("value", int(rng.choice([v for v in range(lo, hi + 1) if v != cur])))
    if plan.spec.multi:
        n, cur = len(plan.spec.slots), plan.places[ans]
        if "Number" in plan.rules or "Number/Position" in plan.rules and rng.random() < 0.5:
            k = int(rng.choice([c for c in range(1, n + 1) if c != len(cur)]))
            alts["number"] = ("places", frozenset(int(i) for i in rng.choice(n, k, replace=False)))
        else:
            for _ in range(50):
                s = frozenset(int(i) for i in rng.choice(n, len(cur), replace=False))
                if s != cur:
                    alts["position"] = ("places", s)
                    break
    return alts


def generate(layout: str, split: str, n: int) -> Puzzle:
    """The puzzle with id ``<layout>/<n>/<split>``. Deterministic."""
    if layout not in SPECS or split not in SPLITS:
        raise KeyError(f"{layout}/{n}/{split}")
    seed = int.from_bytes(hashlib.sha256(f"{layout}/{n}/{split}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    for _ in range(100):
        try:
            return _generate(layout, split, n, rng)
        except Reject:
            continue
    raise RuntimeError(f"could not generate {layout}/{n}/{split}")


def _generate(layout: str, split: str, n: int, rng: np.random.Generator) -> Puzzle:
    specs = SPECS[layout]
    plans = [_plan_component(s, split, rng) for s in specs]
    grid: list[Panel] = []
    for cell in range(9):
        grid.append(tuple(Component(p.spec.role, p.spec.slots, _entities(p, cell, rng)) for p in plans))

    # Three (component, attribute) pairs to vary among the candidates.
    choices = [(ci, a, alt) for ci, p in enumerate(plans) for a, alt in _alternatives(p, rng).items()]
    if len(choices) < 3:
        raise Reject
    picked = [choices[i] for i in rng.choice(len(choices), 3, replace=False)]
    picked.sort(key=lambda c: c[2][0] == "places")  # change values first, then how many and where
    combos = [tuple((m >> b) & 1 for b in range(3)) for m in range(8)]
    order = rng.permutation(8)
    candidates: list[Optional[Panel]] = [None] * 8
    answer = grid[8]
    for slot, ci_combo in zip(order, combos):
        comps = list(answer)
        for (ci, a, (how, new)), on in zip(picked, ci_combo):
            if not on:
                continue
            comps[ci] = _modify(comps[ci], a, how, new, rng)
        candidates[int(slot)] = tuple(comps)
    target = int(order[0])  # combo 0 changes nothing
    if len(set(candidates)) < 8:  # a change in how many shapes can resample a mixed bag back onto another candidate
        raise Reject
    rules = [(p.spec.role, a, r) for p in plans for a, r in p.rules.items()]
    return Puzzle(f"{layout}/{n}/{split}", layout, grid[:8] + candidates, target, rules)  # type: ignore[arg-type]


def _modify(c: Component, attr: str, how: str, new, rng: np.random.Generator) -> Component:
    ents = list(c.entities)
    if how == "places":
        # Keep the shapes' look; only how many and where change.
        slots = sorted(new)
        if len(slots) == len(ents):
            out = [Entity(s, **_attrs(e)) for s, e in zip(slots, ents)]
        else:
            bag = {a: [getattr(e, a) for e in ents] for a in ("kind", "size", "shade")}
            out = [Entity(s, *(int(rng.choice(bag[a])) for a in ("kind", "size", "shade")), ents[0].angle) for s in slots]
        return Component(c.role, c.slots, tuple(out))
    if how == "value":
        ents = [Entity(e.slot, **{**_attrs(e), attr: new}) for e in ents]
    else:  # a new bag
        vals = list(new)
        if len(vals) != len(ents):
            raise Reject
        ents = [Entity(e.slot, **{**_attrs(e), attr: v}) for e, v in zip(ents, vals)]
    return Component(c.role, c.slots, tuple(ents))


def _attrs(e: Entity) -> dict:
    return {"kind": e.kind, "size": e.size, "shade": e.shade, "angle": e.angle}


class GeneratedSource:
    """Puzzles made on demand; the same interface as :class:`RavenDir`."""

    name = "generated"

    def layouts(self) -> list[str]:
        return list(SPECS)

    def ids(self, layout: str, split: str) -> list[int]:
        return list(range(SPLIT_SIZE[split]))

    def load(self, pid: str) -> Puzzle:
        layout, n, split = pid.split("/")
        if not n.isdigit() or int(n) >= SPLIT_SIZE.get(split, 0):
            raise KeyError(pid)
        return generate(layout, split, int(n))

    def sample(self, layout: str, split: str, k: int, rng: np.random.Generator) -> list[Puzzle]:
        pick = rng.choice(SPLIT_SIZE[split], size=k, replace=False)
        return [generate(layout, split, int(i)) for i in sorted(pick)]

    def iter(self, layout: str, split: str, limit: Optional[int] = None):
        for i in range(SPLIT_SIZE[split] if limit is None else limit):
            yield generate(layout, split, i)


assert set(SPECS) == set(LAYOUTS)

"""The theory T the rules are written in, its formulas, and their interpretation in any model.

T has one sort and the signature

    +  : X × X ⇀ X        −  : X × X ⇀ X        s^k : X ⇀ X   (k = ±1, ±2)

(partial: a model may leave a symbol undefined, or defined on part of X). Every sort the
constructions produce (``objects.py``) is a model of T, and interprets the symbols its own way.

A *row formula* φ(x, y, z) is a conjunction of at most two equations that solve the
second and third cells of a row in terms of the cells before them:

    y = u(x)          u ∈ { x, s^k x }
    z = v(x, y)       v ∈ { x, y, s^k x, s^k y, x + y, x − y, y − x, s^k(x + y), s^k(x − y) }

All of them are generated from the signature (130 row formulas, once the two ways of saying "stays the same" are counted as one), so "stays the same",
"steps evenly", "adds up" and also odd ones like "the third is the second minus 2" are
all in the space. One *cross-row formula* relates two rows (x, y, z), (x′, y′, z′):

    (x′, y′, z′) ∈ rot(x, y, z)  ∧  (x′, y′, z′) ≠ (x, y, z)

Because a formula is syntax, it can be interpreted in any model: that is what lets a rule
learned on sizes be tested on kinds. The learner ranks formulas by description length:
the formula's own size, plus what it leaves unexplained (λ per free cell of the grid).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional, Sequence, Union

from .objects import Model
from .site import Sieve, characteristic

STEPS = (1, -1, 2, -2)
LAMBDA = 3  # bits per unexplained cell: about log2 of the number of values a cell can take


# --------------------------------------------------------------------------- syntax


@dataclass(frozen=True)
class Var:
    name: str  # x y z


@dataclass(frozen=True)
class Step:
    k: int
    arg: "TermT"


@dataclass(frozen=True)
class Add:
    a: "TermT"
    b: "TermT"


@dataclass(frozen=True)
class Sub:
    a: "TermT"
    b: "TermT"


TermT = Union[Var, Step, Add, Sub]
X, Y, Z = Var("x"), Var("y"), Var("z")


@dataclass(frozen=True)
class Eq:
    lhs: Var
    rhs: TermT


def size(t) -> int:
    if isinstance(t, Var):
        return 1
    if isinstance(t, Step):
        return abs(t.k) + size(t.arg)
    if isinstance(t, (Add, Sub)):
        return 1 + size(t.a) + size(t.b)
    if isinstance(t, Eq):
        return 1 + size(t.lhs) + size(t.rhs)
    raise TypeError(t)


def evaluate(t: TermT, m: Model, env: dict) -> Optional[object]:
    if isinstance(t, Var):
        return env[t.name]
    if isinstance(t, Step):
        v = evaluate(t.arg, m, env)
        return None if v is None else m.step(v, t.k)
    a, b = evaluate(t.a, m, env), evaluate(t.b, m, env)
    if a is None or b is None:
        return None
    return m.add(a, b) if isinstance(t, Add) else m.sub(a, b)


# --------------------------------------------------------------------------- formulas


@dataclass(frozen=True)
class Formula:
    eqs: tuple[Eq, ...] = ()  # a row formula: their conjunction
    rot: bool = False  # the cross-row formula

    # -- truth

    def row_holds(self, m: Model, x, y, z) -> bool:
        if x is None or y is None or z is None:
            return False
        env = {"x": x, "y": y, "z": z}
        for e in self.eqs:
            v = evaluate(e.rhs, m, env)
            if v is None or v != env[e.lhs.name]:
                return False
        return True

    def pair_holds(self, r: Sequence, r2: Sequence) -> bool:
        if any(v is None for v in r) or any(v is None for v in r2):
            return False
        r, r2 = tuple(r), tuple(r2)
        return r2 != r and r2 in (r[1:] + r[:1], r[2:] + r[:2])

    def truth(self, m: Model, cells: Sequence) -> Sieve:
        """χ_φ at the section given by nine cell values (the ninth may be None: unknown)."""
        rows = [tuple(cells[3 * r: 3 * r + 3]) for r in range(3)]
        if self.rot:
            return characteristic(pairs=tuple(self.pair_holds(rows[i], rows[j]) for i, j in ((0, 1), (0, 2), (1, 2))))
        return characteristic(rows=tuple(self.row_holds(m, *row) for row in rows))

    @property
    def atoms(self) -> tuple:
        """The atomic formulas it is the conjunction of."""
        return ("rot",) if self.rot else self.eqs

    # -- description length

    @cached_property
    def cost(self) -> int:
        return 7 if self.rot else sum(size(e) for e in self.eqs)

    @cached_property
    def free_cells(self) -> int:
        """Cells of the grid the formula leaves to be given: 3 per row, less one per equation; rot fixes all but row one."""
        return 3 if self.rot else 3 * (3 - len(self.eqs))

    @cached_property
    def mdl(self) -> int:
        return self.cost + LAMBDA * self.free_cells

    # -- words

    def fol(self, render, kind: str = "ordinal") -> list[str]:
        """First-order logic, with `render(var)` writing a variable as a term of the puzzle, e.g. size(inner(x)).

        `kind` is the model's: it decides the notation (x + 1 for numbers, σ(x) and x ∪ y for places).
        """
        places = kind != "ordinal"
        if self.rot:
            xp, yp, zp = (render(v + "′") for v in "xyz")
            return [f"({xp}, {yp}, {zp})", f"    ∈ rot({render('x')}, {render('y')}, {render('z')})"]
        if self.is_same:
            return [f"{render('x')} = {render('y')} = {render('z')}"]
        return [" ∧ ".join(f"{render(e.lhs.name)} = {_fol_term(e.rhs, render, places)}" for e in self.eqs)]

    @property
    def is_same(self) -> bool:
        return self.eqs == (Eq(Y, X), Eq(Z, Y))

    @property
    def even_step(self) -> Optional[int]:
        if len(self.eqs) == 2:
            (a, b) = self.eqs
            if isinstance(a.rhs, Step) and isinstance(b.rhs, Step) and a.rhs.arg == X and b.rhs.arg == Y and a.rhs.k == b.rhs.k:
                return a.rhs.k
        return None

    def plain(self, kind: Optional[str] = None) -> str:
        """In words. With `kind` (the model's), the words fit the sort; without, they leave it open."""
        if self.rot:
            return "the same three in each row, shifted along"
        if self.is_same:
            return "stays the same"
        k = self.even_step
        places = kind in ("places", "arrangement", "bag")
        if k is not None:
            if kind is None:
                return f"steps evenly ({'+' if k > 0 else '−'}{abs(k)})"
            if places:
                return f"moves round by {abs(k)} place{'s' if abs(k) > 1 else ''} each step" + ("" if k > 0 else ", backwards")
            return f"goes {'up' if k > 0 else 'down'} by {abs(k)} each step"
        if len(self.eqs) == 1 and self.eqs[0].lhs == Z and isinstance(self.eqs[0].rhs, (Add, Sub)) \
                and (self.eqs[0].rhs.a, self.eqs[0].rhs.b) == (X, Y):
            if places:
                return "the third is the first " + ("together with" if isinstance(self.eqs[0].rhs, Add) else "without") + " the second"
            return "adds up" if isinstance(self.eqs[0].rhs, Add) else "takes away"
        parts = [("the second is " if e.lhs == Y else "the third is ") + _words(e.rhs, places) for e in self.eqs]
        return ", and ".join(parts)


def _fol_term(t, render, places: bool) -> str:
    if isinstance(t, Var):
        return render(t.name)
    if isinstance(t, Step):
        inner = _fol_term(t.arg, render, places)
        if places:
            return f"{sigma(t.k)}({inner})"
        return f"{inner} + {t.k}" if t.k > 0 else f"{inner} − {-t.k}"
    op = ("∪" if isinstance(t, Add) else "∖") if places else ("+" if isinstance(t, Add) else "−")
    return f"{_fol_term(t.a, render, places)} {op} {_fol_term(t.b, render, places)}"


def _words(t, places: bool) -> str:
    if isinstance(t, Var):
        return {"x": "the first", "y": "the second", "z": "the third"}[t.name]
    if isinstance(t, Step):
        if places:
            return f"{_words(t.arg, places)} moved round {abs(t.k)} place{'s' if abs(t.k) > 1 else ''}"
        return f"{_words(t.arg, places)} {'plus' if t.k > 0 else 'minus'} {abs(t.k)}"
    if places:
        return f"{_words(t.a, places)} {'together with' if isinstance(t, Add) else 'without'} {_words(t.b, places)}"
    return f"{_words(t.a, places)} {'plus' if isinstance(t, Add) else 'minus'} {_words(t.b, places)}"


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sigma(k: int) -> str:
    return "σ" if k == 1 else "σ" + str(k).translate(_SUP)


ROT = Formula(rot=True)


def formulas() -> list[Formula]:
    """Every formula of the space, generated from the signature; best (shortest description) first."""
    ys: list[Optional[Eq]] = [None, Eq(Y, X)] + [Eq(Y, Step(k, X)) for k in STEPS]
    zs: list[Optional[Eq]] = [None, Eq(Z, X), Eq(Z, Y)]
    zs += [Eq(Z, Step(k, v)) for v in (X, Y) for k in STEPS]
    zs += [Eq(Z, Add(X, Y)), Eq(Z, Sub(X, Y)), Eq(Z, Sub(Y, X))]
    zs += [Eq(Z, Step(k, op(X, Y))) for op in (Add, Sub) for k in STEPS]
    out = [Formula(tuple(e for e in (ey, ez) if e is not None)) for ey in ys for ez in zs
           if (ey or ez) and (ey, ez) != (Eq(Y, X), Eq(Z, X))]  # y = x ∧ z = x is y = x ∧ z = y, in every model
    out.append(ROT)
    return sorted(out, key=lambda f: f.mdl)  # stable: ties keep the order above


FORMULAS = formulas()

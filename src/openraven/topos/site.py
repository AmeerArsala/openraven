"""The site of a puzzle, its presheaf topos, and the subobject classifier Ω.

The regions of a Raven grid form a poset C:

    cell (9)  ≤  row (3)  ≤  pair of rows (3)  ≤  grid (1)

with a cell below the row it lies in, a row below the pairs that contain it, and every
pair below the grid. The learner works in the presheaf topos Set^(C^op).

* A puzzle, once a term has been chosen, is a presheaf F: F(U) is an assignment of
  values to the cells of U, and restriction forgets cells. F is a sheaf for the covers
  {cells of a row} → row, {rows of a pair} → pair, {pairs} → grid.
* A rule φ is a subpresheaf R_φ ⊆ F: on a row, the triples satisfying φ; on a pair or
  the grid, the assignments all of whose rows (or pairs) satisfy it; on a cell, anything.
* Ω(U) is the set of sieves on U. Here C is a poset, so a sieve on U is a down-closed
  set of regions below U, and Ω(U) is a Heyting algebra (∩, ∪, ⇒).
* The truth value of φ at a section s ∈ F(grid) is the characteristic map
  χ_φ(s) = { V ≤ grid : s|V ∈ R_φ(V) } ∈ Ω(grid), the sieve of regions where φ holds.

A section over the eight known cells is a section over the sieve K of regions that do not
contain the ninth cell. A rule is *in force* on a puzzle when it holds wherever it can be
checked: χ_φ ∩ K = K. Choosing the ninth panel is choosing the extension of the section
to the whole grid whose truth value is ⊤ for the rules in force.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import FrozenSet, Iterable, Optional

Region = str  # "c0".."c8", "r0".."r2", "p01", "p02", "p12", "G"


@dataclass(frozen=True)
class Poset:
    elements: tuple[Region, ...]
    below: dict  # region -> frozenset of regions ≤ it (reflexive)

    def down(self, u: Region) -> FrozenSet[Region]:
        return self.below[u]

    def is_sieve(self, s: Iterable[Region], on: Region) -> bool:
        s = frozenset(s)
        return s <= self.below[on] and all(self.below[v] <= s for v in s)


def _grid_site() -> Poset:
    cells = [f"c{i}" for i in range(9)]
    rows = [f"r{r}" for r in range(3)]
    pairs = ["p01", "p02", "p12"]
    below: dict[Region, set] = {c: {c} for c in cells}
    for r in range(3):
        below[f"r{r}"] = {f"r{r}"} | {f"c{3 * r + i}" for i in range(3)}
    for p in pairs:
        a, b = int(p[1]), int(p[2])
        below[p] = {p} | below[f"r{a}"] | below[f"r{b}"]
    below["G"] = {"G"} | set().union(*(below[p] for p in pairs))
    return Poset(tuple(cells + rows + pairs + ["G"]), {k: frozenset(v) for k, v in below.items()})


SITE = _grid_site()
CELLS = tuple(f"c{i}" for i in range(9))
ROWS = ("r0", "r1", "r2")
PAIRS = ("p01", "p02", "p12")


@dataclass(frozen=True)
class Sieve:
    """An element of Ω(grid): a down-closed set of regions. A Heyting algebra."""

    regions: FrozenSet[Region]

    def __post_init__(self) -> None:
        assert SITE.is_sieve(self.regions, "G"), self.regions

    def __and__(self, o: "Sieve") -> "Sieve":
        return Sieve(self.regions & o.regions)

    def __or__(self, o: "Sieve") -> "Sieve":
        return Sieve(self.regions | o.regions)

    def implies(self, o: "Sieve") -> "Sieve":
        """The largest sieve S with S ∧ self ≤ o."""
        return Sieve(frozenset(u for u in SITE.down("G") if not (SITE.down(u) & self.regions) - o.regions))

    def __invert__(self) -> "Sieve":
        return self.implies(BOTTOM)

    def __le__(self, o: "Sieve") -> bool:
        return self.regions <= o.regions

    @property
    def is_top(self) -> bool:
        return "G" in self.regions

    def describe(self) -> str:
        """The sieve named by its largest regions: '⊤', '⊥', 'rows 1, 2', ..."""
        if self.is_top:
            return "⊤"
        rows = [str(int(r[1]) + 1) for r in ROWS if r in self.regions]
        pairs = [p for p in PAIRS if p in self.regions]
        if not rows:
            return "⊥ (on the rows)"
        s = ("row " if len(rows) == 1 else "rows ") + ", ".join(rows)
        if pairs:
            s += " and " + ", ".join(f"rows {int(p[1]) + 1}–{int(p[2]) + 1} together" for p in pairs)
        return s


TOP = Sieve(SITE.down("G"))
BOTTOM = Sieve(frozenset())

# The regions the eight known cells cover: K, the sieve of the known part.
KNOWN = Sieve(frozenset([f"c{i}" for i in range(8)] + ["r0", "r1", "p01"]))


@lru_cache(maxsize=None)
def characteristic(rows: Optional[tuple] = None, pairs: Optional[tuple] = None) -> Sieve:
    """χ_φ(s), assembled region by region from how R_φ is defined on each level.

    A row rule is given by its truth on the three rows, a cross-row rule by its truth on
    the three pairs of rows. There are only eight of each, so they are computed once.
    """
    if rows is not None:
        ok = {r for r in range(3) if rows[r]}
        regions = set(CELLS) | {f"r{r}" for r in ok}  # a row rule asks nothing of a single cell
        regions |= {p for p in PAIRS if int(p[1]) in ok and int(p[2]) in ok}
    else:
        assert pairs is not None
        regions = set(CELLS) | set(ROWS)  # a cross-row rule asks nothing of a single row
        regions |= {p for p, ok in zip(PAIRS, pairs) if ok}
    if all(p in regions for p in PAIRS):
        regions.add("G")
    return Sieve(frozenset(regions))


def in_force(chi: Sieve) -> bool:
    """True wherever the known part lets it be checked: K ≤ χ."""
    return KNOWN <= chi

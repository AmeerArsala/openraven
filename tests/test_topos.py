"""The topos layer: the site and Ω, the constructions, the theory and its formulas."""

from openraven.topos.objects import Exponential, InhabitedPowerObject, Interval, SymmetricQuotient, vocabulary
from openraven.topos.site import BOTTOM, KNOWN, SITE, TOP, Sieve, characteristic, in_force
from openraven.topos.theory import FORMULAS, ROT, Add, Eq, Formula, Step, Sub, X, Y, Z

SIZE = Interval(0, 5)
PLACE = InhabitedPowerObject(4)
SAME = Formula((Eq(Y, X), Eq(Z, Y)))
UP = Formula((Eq(Y, Step(1, X)), Eq(Z, Step(1, Y))))


# --------------------------------------------------------------------------- the site and Ω


def test_site_is_the_poset_of_regions():
    assert len(SITE.elements) == 16
    assert SITE.down("r0") == {"r0", "c0", "c1", "c2"}
    assert SITE.down("G") == set(SITE.elements)
    assert SITE.is_sieve({"c0", "c1", "c2", "r0"}, "G")
    assert not SITE.is_sieve({"r0"}, "G")  # not down-closed


def test_omega_is_a_heyting_algebra():
    a = characteristic(rows=(True, True, False))
    b = characteristic(rows=(False, True, True))
    assert (a & b) == characteristic(rows=(False, True, False))
    assert a & a.implies(b) <= b  # modus ponens
    assert TOP.implies(a) == a and a.implies(TOP) == TOP
    assert (a & ~a) == BOTTOM
    # Not Boolean: a ∨ ¬a need not be ⊤.
    assert not (a | ~a).is_top


def test_known_part_and_truth():
    assert KNOWN.describe() == "rows 1, 2 and rows 1–2 together"
    chi = characteristic(rows=(True, True, False))
    assert in_force(chi) and not chi.is_top
    assert characteristic(rows=(True, True, True)) == TOP
    assert not in_force(characteristic(rows=(True, False, True)))


# --------------------------------------------------------------------------- the constructions


def test_each_construction_interprets_the_signature_its_own_way():
    assert SIZE.add(2, 3) == 5 and SIZE.add(3, 3) is None and SIZE.step(4, 1) == 5
    a, b = frozenset({0, 1}), frozenset({1, 2})
    assert PLACE.add(a, b) == {0, 1, 2} and PLACE.sub(a, b) == {0}
    assert PLACE.sub(a, a) is None  # ∅ is not inhabited
    assert PLACE.step(frozenset({3}), 1) == {0}  # σ wraps round
    assert Exponential(3).step((1, None, 2), 1) == (2, 1, None)
    assert SymmetricQuotient().step((1, 2), 1) == (1, 2)  # Z/n ⊂ Sym(S): the action descends trivially
    assert SymmetricQuotient().add((1,), (2,)) is None


def test_vocabulary_is_generated_from_the_layout(src):
    p = src.load("in_distribute_four_out_center_single/3/train")
    terms = {t.fol("x") for t in vocabulary(p.grid())}
    assert {"kind(outer(x))", "size(outer(x))", "place(inner(x))", "count(inner(x))", "size(inner(x))"} <= terms
    assert "place(outer(x))" not in terms  # one slot: supp and card are constant


# --------------------------------------------------------------------------- the theory


def test_formulas_are_generated_and_ranked():
    assert len(FORMULAS) == 131 and ROT in FORMULAS
    assert FORMULAS[0] == SAME
    assert UP.even_step == 1


def test_one_formula_many_models():
    """The same syntax, true in two different models: the mechanism of transfer."""
    sizes = [1, 2, 3, 0, 1, 2, 2, 3, 4]
    places = [frozenset({i}) for i in (0, 1, 2, 1, 2, 3, 3, 0, 1)]
    assert UP.truth(SIZE, sizes).is_top
    assert UP.truth(PLACE, places).is_top


def test_truth_on_the_known_part():
    known = [1, 2, 3, 0, 1, 2, 2, 3, None]
    chi = UP.truth(SIZE, known)
    assert in_force(chi) and not chi.is_top
    assert UP.truth(SIZE, known[:8] + [4]).is_top
    assert not UP.truth(SIZE, known[:8] + [2]).is_top


def test_rot_and_arithmetic():
    assert ROT.truth(SIZE, [1, 2, 3, 2, 3, 1, 3, 1, 2]).is_top
    assert not ROT.truth(SIZE, [1, 2, 3, 2, 3, 1, 2, 3, 1]).is_top
    minus1 = Formula((Eq(Z, Step(-1, Sub(X, Y))),))
    assert minus1.truth(SIZE, [5, 1, 3, 4, 2, 1, 3, 1, 1]).is_top
    union = Formula((Eq(Z, Add(X, Y)),))
    a, b = frozenset({0}), frozenset({1})
    assert union.truth(PLACE, [a, b, a | b] * 3).is_top


def test_words_and_logic():
    assert SAME.plain() == "stays the same"
    assert Formula((Eq(Z, Sub(X, Y)),)).plain("places") == "the third is the first without the second"
    assert Formula((Eq(Z, Step(1, Add(X, Y))),)).plain("ordinal") == "the third is the first plus the second plus 1"
    assert UP.plain("places").startswith("moves round by 1 place")
    assert UP.fol(lambda v: f"place(s({v}))", "places") == ["place(s(y)) = σ(place(s(x))) ∧ place(s(z)) = σ(place(s(y)))"]
    assert Sieve(frozenset()).describe().startswith("⊥")

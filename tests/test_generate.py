import pytest

from openraven.data.generate import generate
from openraven.learner import values
from openraven.topos.objects import vocabulary
from openraven.topos.theory import FORMULAS, Add, Step, Sub
from openraven.model import LAYOUTS

def _arith(f) -> bool:
    if len(f.eqs) != 1 or f.eqs[0].lhs.name != "z":
        return False
    t = f.eqs[0].rhs
    t = t.arg if isinstance(t, Step) else t
    return isinstance(t, (Add, Sub))


FAMILIES = {"Constant": lambda f: f.is_same, "Progression": lambda f: f.even_step is not None,
            "Arithmetic": _arith, "Distribute_Three": lambda f: f.rot}
TERMS = {"Type": "kind", "Size": "size", "Color": "shade", "Number": "count", "Position": "place",
         "Number/Position": "place"}


def test_deterministic():
    a, b = generate("distribute_four", "train", 7), generate("distribute_four", "train", 7)
    assert a.panels == b.panels and a.target == b.target


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("split", ["train", "test"])
def test_every_puzzle_obeys_its_rules(layout, split):
    for n in range(40):
        p = generate(layout, split, n)
        assert len(p.panels) == 16 and 0 <= p.target < 8
        assert len({c for c in p.candidates}) == 8, "candidates must differ"
        grid = p.grid()
        terms = {(t.role, t.acc): t for t in vocabulary(grid)}
        for role, attr, rule in p.rules:
            acc = TERMS[attr]
            t = terms.get((role, acc))
            if t is None:  # a single shape has no count or place
                assert attr == "Number/Position"
                continue
            if any(v is None for v in values(t, grid)):  # mixed shapes: the rule is about the multiset
                t = terms[(role, acc + "s")]
            vals = values(t, grid)
            ok = [f for f in FORMULAS if FAMILIES[rule](f) and f.truth(t.model, vals).is_top]
            assert ok, f"{p.id}: {role} {attr} {rule} does not hold: {vals}"


def test_type_split():
    """Kinds never follow a pattern in train, always in test: the point of the A-I-RAVEN split."""
    for n in range(30):
        assert ("Type", "Constant") in {(a, r) for _, a, r in generate("distribute_nine", "train", n).rules}
        assert all(r != "Constant" for _, a, r in generate("distribute_nine", "test", n).rules if a == "Type")


def test_candidates_are_balanced():
    """I-RAVEN: the right answer is never the odd one out, so it cannot be found without the grid."""
    for n in range(30):
        p = generate("center_single", "train", n)
        for attr in ("kind", "size", "shade"):
            vals = [getattr(c[0].entities[0], attr) for c in p.candidates]
            for v in set(vals):
                assert vals.count(v) in (4, 8)

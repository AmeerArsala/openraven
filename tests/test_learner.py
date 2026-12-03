import numpy as np
import pytest

from openraven.demo import DemoSet, finals, fit_summary
from openraven.learner import articulate, evaluate, fit, solve
from openraven.model import DEMO_LAYOUTS


@pytest.fixture(scope="module")
def demo(src):
    return DemoSet.build(src, 0)


def test_demo_set_shape(demo):
    assert (len(demo.train), len(demo.test), len(demo.control)) == (30, 24, 24)
    assert all(p.id.endswith("/train") for p in demo.train)
    assert all(p.id.endswith("/test") for p in demo.test)


def test_learns_rules_and_transfers_them(demo):
    th = fit(demo.train)
    assert 10 <= len(th.rules) < 131  # learning keeps part of the generated space
    assert evaluate(th, demo.test)["correct"] >= 23
    assert evaluate(th, demo.control)["correct"] >= 23


def test_without_transfer_it_fails_on_new_kinds(src):
    """Kept per attribute, kinds only ever 'stay the same', so the new puzzles are mostly guessed."""
    rng = np.random.default_rng(1)
    train = [p for lay in DEMO_LAYOUTS for p in src.sample(lay, "train", 5, rng)]
    test = [p for lay in DEMO_LAYOUTS for p in src.iter(lay, "test", 30)]
    learned = evaluate(fit(train), test)["correct"] / len(test)
    perattr = evaluate(fit(train, "perattr"), test)["correct"] / len(test)
    assert learned > 0.97 and perattr < 0.75


def test_learning_beats_no_learning(src):
    """With the whole generated space in play, chance coincidences cost answers; training prunes them."""
    rng = np.random.default_rng(2)
    train = [p for lay in DEMO_LAYOUTS for p in src.sample(lay, "train", 5, rng)]
    test = [p for lay in DEMO_LAYOUTS for p in src.iter(lay, "test", 100)]
    assert evaluate(fit(train), test)["correct"] > evaluate(fit(train, "self"), test)["correct"]


def test_articulation_is_first_order_logic(demo):
    th = fit(demo.train)
    p = demo.test[0]
    text = articulate(th, p)
    assert text.startswith("∀ row (x, y, z):") or text.startswith("∀ rows")
    assert solve(th, p).choice == p.target


def test_summary_and_finals(demo):
    f = fit_summary(demo)
    assert f["correct"]["test"] >= 23 and f["row_example"] is not None
    assert f["perattr"]["correct"]["test"] < f["correct"]["test"]
    fs = finals(demo)
    assert fs and all("∀" in x["fol"] for x in fs)


def test_on_real_a_i_raven(real_data):
    rng = np.random.default_rng(0)
    train = [p for lay in DEMO_LAYOUTS for p in real_data.sample(lay, "train", 5, rng)]
    test = [p for lay in DEMO_LAYOUTS for p in real_data.iter(lay, "test", 50)]
    assert evaluate(fit(train), test)["correct"] / len(test) > 0.97

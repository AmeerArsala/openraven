import pytest

torch = pytest.importorskip("torch")

from openraven import transformer as T  # noqa: E402


def test_size_matches_the_demo():
    m = T.build(T.Config())
    assert 8_000 < T.params(m) < 10_000


def test_trains_and_answers(src):
    ps = [src.load(f"distribute_four/{i}/train") for i in range(64)]
    x, y = T.featurize(ps)
    assert x.shape == (64, 16, T.FEATS)
    m = T.train(x, y, T.Config(steps=5, batch=16, threads=1))
    out = T.predict(m, x)
    assert len(out) == 64 and all(0 <= a < 8 for a in out)

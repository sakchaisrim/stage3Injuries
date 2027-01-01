import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import e6_analyze as ea
import e6_train as et
import train
from models import NAMES

M = train.load_manifest(data.load_config())


@pytest.mark.parametrize("model", NAMES)
@pytest.mark.parametrize("pair", list(et.PAIRS))
def test_training_hides_the_held_out_group(model, pair):
    g = et.groups(M, model, pair)
    seen = []
    for fold in range(5):
        tr, te = et.split(M, g, pair, fold)
        assert set(g[tr]) == set(et.PAIRS[pair])
        assert not set(M.group_id[tr]) & set(M.group_id[te])
        seen += list(te)
    assert sorted(seen) == list(np.where(g > 0)[0])
    if pair not in et.BANDS:
        assert set(M.stage[tr]) == set(et.PAIRS[pair])


@pytest.mark.parametrize("model", NAMES)
def test_bands_are_ordered_thirds_without_stage_3(model):
    q = et.severity(M, model)
    g = et.bands(M.stage.to_numpy(), q)
    assert set(M.stage[g > 0]) == {2, 4} and np.ptp(np.bincount(g)[1:]) <= 1
    assert q[g == 1].max() <= q[g == 2].min() and q[g == 2].max() <= q[g == 3].min()


def test_every_test_uses_a_held_out_group():
    for dirs in ea.TESTS.values():
        for pair, mid, held, sign in dirs.values():
            lo, hi = et.PAIRS[pair]
            assert held not in (lo, hi) and mid == (hi if sign == 1 else lo)


def frame(score, group, rng):
    n = len(score)
    return pd.DataFrame({"score": score, "group": group, "fold": np.arange(n) % 5, "group_id": np.arange(n) // 1})


def simulate(kind, noise, seed):
    """Linear two-class models on (severity, distinctive feature), scored on the unseen stage."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    stage = np.repeat([2, 3, 4], 250)
    z = rng.normal(stage, 0.5) + rng.normal(0, noise, 750)
    u = rng.normal((stage == 3) * (3.0 if kind == "H3" else 0.0), 1)
    f = np.c_[z * (kind == "H1"), u]
    out = {}
    for d, (pair, mid, held, sign) in ea.TESTS["E6_stage3"].items():
        k = np.isin(stage, et.PAIRS[pair])
        s = LogisticRegression().fit(f[k], stage[k] == et.PAIRS[pair][1]).decision_function(f)
        out[d] = (frame(s, stage, rng), mid, held, sign)
    return out


@pytest.mark.parametrize("noise", [0.0, 0.6, 1.2])
def test_h1_is_above_half_whatever_the_noise(noise):
    for d, mid, held, sign in simulate("H1", noise, 0).values():
        _, draws = ea.analyse([d], mid, held, sign, 200)
        assert np.percentile(draws, 2.5) > 0.5


def test_h3_is_below_half():
    for d, mid, held, sign in simulate("H3", 0.6, 0).values():
        _, draws = ea.analyse([d], mid, held, sign, 200)
        assert np.percentile(draws, 97.5) < 0.5


def test_t_matches_brute_force_within_folds():
    rng = np.random.default_rng(1)
    d = frame(rng.integers(0, 6, 60).astype(float), rng.integers(2, 5, 60), rng)
    w = rng.integers(0, 3, 60).astype(float)
    num = den = 0
    for i in range(60):
        for j in range(60):
            if d.group[i] == 4 and d.group[j] == 3 and d.fold[i] == d.fold[j]:
                num += w[i] * w[j] * ((d.score[i] > d.score[j]) + 0.5 * (d.score[i] == d.score[j]))
                den += w[i] * w[j]
    assert ea.t_stat(ea.fold_blocks(d, 3, 4, 1), w) == pytest.approx(num / den)


def test_decision_rule():
    A, B, X = ("above",) * 2, ("below",) * 2, ("above", "below")
    def r(*e6, c1=A):
        return {(m, t): v for m, e in zip("abc", e6) for t, v in
                (("E6_stage3", e), ("C1_middle", c1 if m == "a" else A), ("C2_stage1", B))}
    assert ea.decide(r(A, A, A))[1] == "H1"
    assert ea.decide(r(B, B, B))[1] == "H3"
    assert ea.decide(r(A, A, B))[1] == ea.decide(r(X, X, X))[1] == "cannot separate H1 and H3"
    assert "control failed" in ea.decide(r(A, A, A, c1=X))[1]

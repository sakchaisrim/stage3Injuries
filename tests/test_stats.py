import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats


def sample(seed=0, n=250):
    rng = np.random.default_rng(seed)
    stage = np.repeat([2, 3, 4], n)
    return rng, stage, rng.normal(stage, 0.6)


def test_matched_auc_is_half_for_noise():
    rng, stage, q = sample()
    auc, n = stats.matched_auc(q, rng.random(len(q)), stage, 3, 2, 4)
    assert abs(auc - 0.5) < 0.06 and n > 150


def test_matched_auc_removes_severity_only_signal():
    _, stage, q = sample()
    p = np.exp(-(q - 3) ** 2)  # depends on severity alone, so it peaks at stage 3
    assert stats.roc_auc_score(stage == 3, p) > 0.6
    assert abs(stats.matched_auc(q, p, stage, 3, 2, 4)[0] - 0.5) < 0.06


def test_matched_auc_finds_stage3_signal():
    rng, stage, q = sample()
    assert stats.matched_auc(q, rng.normal(stage == 3, 0.5), stage, 3, 2, 4)[0] > 0.85


def test_mixture_keeps_true_mixtures_and_rejects_a_middle_group():
    keep = 0
    for s in range(10):
        rng = np.random.default_rng(s)
        L, H = rng.normal(2, 0.3, 250), rng.normal(4, 0.3, 250)
        T = np.where(rng.random(200) < 0.28, rng.normal(2, 0.3, 200), rng.normal(4, 0.3, 200))
        stage = np.repeat([2, 4, 3], [250, 250, 200])
        r = stats.mixture_test(np.r_[L, H, T], stage, 3, 2, 4, n_sim=200)
        keep += r["p"] > 0.05
        assert abs(r["weight_lo"] - 0.28) < 0.12
    assert keep >= 7
    mid = stats.mixture_test(np.r_[L, H, rng.normal(3, 0.3, 200)], stage, 3, 2, 4, n_sim=200)
    assert mid["p"] < 0.05


def test_position():
    stage = np.repeat([2, 3, 4], 3)
    assert stats.position(stage.astype(float), stage, 3, 2, 4) == 0.5


def test_bootstrap_difference():
    def runs(shift):
        out = []
        for s in range(2):
            rng, stage, q = sample(s, 120)
            out.append({"q": q, "p": rng.normal(shift * (stage == 3), 1), "label": stage,
                        "group": np.arange(len(q)) // 2})
        return out
    a, b = runs(1.5), runs(0)
    lo, hi = stats.bootstrap_ci([a, b], 3, 2, 4, n_boot=60, repeats=2)
    assert 0 < lo < hi
    lo, hi = stats.bootstrap_ci([b, b], 3, 2, 4, n_boot=20, repeats=2)
    assert lo == hi == 0  # identical arms share every draw


def test_performance():
    y = np.array([1, 2, 3, 4])
    r = stats.performance(y, np.eye(4))
    assert r["accuracy"] == r["macro_f1"] == r["qwk"] == 1

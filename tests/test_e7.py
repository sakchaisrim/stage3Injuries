import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import e6_train as et
import e7_analyze as e7
import stats
import train

M = train.load_manifest(data.load_config())


def fake(seed=0, n=300):
    """Stages 2, 3, 4 with file size rising with stage, as in the dataset."""
    rng = np.random.default_rng(seed)
    g = np.repeat([2, 3, 4], n)
    return pd.DataFrame({"group": g, "fold": np.arange(3 * n) % 5, "group_id": np.arange(3 * n),
                         "size": rng.normal(0.15 * g, 0.3), "score": 0.0}), rng


@pytest.mark.parametrize("held,sign", [(4, 1), (2, -1)])
@pytest.mark.parametrize("flip", [1, -1])
def test_file_size_score_gives_exactly_half(held, sign, flip):
    d, _ = fake()
    d["score"] = flip * d["size"]
    per, draws = e7.analyse_adj([d], 3, held, sign, 0.1, 50)
    assert per[0, 0] == pytest.approx(0.5) and np.allclose(draws[:, 0], 0.5)


@pytest.mark.parametrize("held,sign", [(4, 1), (2, -1)])
def test_severity_unrelated_to_size_stays_above_half(held, sign):
    d, rng = fake(1)
    d["score"] = rng.normal(d.group, 1.0)
    _, draws = e7.analyse_adj([d], 3, held, sign, 0.1, 300)
    assert np.percentile(draws[:, 0], 2.5) > 0.5


def test_t_adj_matches_brute_force():
    d, rng = fake(2, 20)
    d["score"] = rng.integers(0, 5, len(d)).astype(float)
    w = rng.integers(0, 3, len(d)).astype(float)
    num, den = np.zeros(2), np.zeros(2)
    for i in np.where(d.group == 4)[0]:
        for j in np.where(d.group == 3)[0]:
            x = d["size"][i] - d["size"][j]
            if d.fold[i] == d.fold[j] and 0 < abs(x) <= 0.2:
                k = int(x < 0)
                num[k] += w[i] * w[j] * ((d.score[i] > d.score[j]) + 0.5 * (d.score[i] == d.score[j]))
                den[k] += w[i] * w[j]
    got = e7.t_adj(e7.size_blocks(d, d["size"].to_numpy(), 3, 4, 1, 0.2), w)
    assert got == pytest.approx([(num / den).mean(), *(num / den)])


def test_low_detail_removes_fine_detail_only():
    X = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    keep = X.clone()
    Y = et.low_detail(X)
    assert Y.shape == X.shape and Y.dtype == torch.uint8 and torch.equal(X, keep)
    assert Y.float().std() < 0.3 * X.float().std()
    flat = torch.full((1, 3, 224, 224), 77, dtype=torch.uint8)
    assert torch.equal(et.low_detail(flat), flat)


def test_originals_unchanged():
    """md5 snapshot taken before E7; every file still had its 2020-12-28 modification date then."""
    m = pd.read_csv(data.ROOT / "data/originals_md5.csv", encoding="utf-8-sig")
    now = data.list_images(data.load_config())
    assert len(m) == 1091 and dict(zip(m.path, m.md5)) == dict(zip(now.path, now.md5))


def test_size_matching_reduces_to_the_locked_function():
    d, rng = fake(3, 60)
    q, p = rng.normal(d.group, 0.5), rng.random(len(d))
    a = e7.matched_auc_size(q, p, d.group.to_numpy(), d["size"].to_numpy(), 3, 2, 4, size_caliper=np.inf, repeats=40)
    b = stats.matched_auc(q, p, d.group.to_numpy(), 3, 2, 4, repeats=40)
    assert a == pytest.approx(b, abs=0.02)
    assert e7.matched_auc_size(q, p, d.group.to_numpy(), d["size"].to_numpy(), 3, 2, 4, repeats=40)[1] < b[1]


def test_decision_rule():
    A, B, X = ("above",) * 2, ("below",) * 2, ("above", "crosses")
    def r(e=A, c1=A, c2=B):
        return {(m, t): v for m in "abc" for t, v in
                (("E6_stage3", e if m == "b" else A), ("C1_middle", c1 if m == "a" else A), ("C2_stage1", c2))}
    assert e7.verdict(r(), "a") == e7.verdict(r(), "b") == "pass"
    assert e7.verdict(r(e=X), "a") == e7.verdict(r(e=B), "b") == "fail"
    assert e7.verdict(r(c1=X), "a") == "unusable"
    c2 = ("crosses", "below")
    assert e7.verdict(r(c2=c2), "a") == "pass" and e7.verdict(r(c2=c2), "b") == "unusable"
    assert "incomplete" in e7.conclude("unusable", "pass")
    assert len({e7.conclude(a, b) for a in ("pass", "fail") for b in ("pass", "fail")}) == 4

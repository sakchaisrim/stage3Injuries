"""E6 statistics and the locked decision rule (EXPERIMENT_PLAN.md section 10)."""
import numpy as np
import pandas as pd

import analyze
import data
import e6_train
import stats
import train

# test -> direction -> (run, middle group, held-out group, sign that turns log-odds into "middle-ness")
TESTS = {"E6_stage3": {"up": ("2v3", 3, 4, 1), "down": ("3v4", 3, 2, -1)},
         "C1_middle": {"up": ("LvM", 2, 3, 1), "down": ("MvH", 2, 1, -1)},
         "C2_stage1": {"up": ("1v2", 1, 4, -1), "down": ("1v4", 1, 2, -1)},
         "stage2": {"up": ("1v2", 2, 3, 1), "down": ("2v3", 2, 1, -1)}}


def fold_blocks(d, mid, held, sign):
    """Per fold: rows of held and middle images and the matrix 1[held > middle] + 0.5 ties."""
    s = sign * d.score.to_numpy()
    g, f = d.group.to_numpy(), d.fold.to_numpy()
    out = []
    for k in np.unique(f):
        h, c = (np.where((f == k) & (g == v))[0] for v in (held, mid))
        diff = s[h][:, None] - s[c][None]
        out.append((h, c, (diff > 0) + 0.5 * (diff == 0)))
    return out


def t_stat(blocks, w):
    """P(held-out image scores more middle-like than a middle image), same-fold pairs only; w = image weights."""
    num = sum(w[h] @ M @ w[c] for h, c, M in blocks)
    return num / sum(w[h].sum() * w[c].sum() for h, c, _ in blocks)


def analyse(runs, mid, held, sign, n_boot, seed=0):
    """runs: one frame per seed (score, group, fold, group_id). Mean over seeds and bootstrap draws."""
    groups = np.unique(np.concatenate([d.group_id for d in runs]))
    pos = [np.searchsorted(groups, d.group_id) for d in runs]
    blocks = [fold_blocks(d, mid, held, sign) for d in runs]
    per_seed = [t_stat(b, np.ones(len(d))) for b, d in zip(blocks, runs)]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        k = rng.integers(len(runs))
        count = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups)).astype(float)
        draws[i] = t_stat(blocks[k], count[pos[k]])
    return per_seed, draws


def side(lo, hi):
    return "above" if lo > 0.5 else "below" if hi < 0.5 else "crosses"


def decide(r):
    """r: {(model, test): (side up, side down)} -> per-model results and the overall conclusion."""
    models = sorted({m for m, _ in r})
    per = {}
    for m in models:
        if r[m, "C1_middle"] != ("above",) * 2 or r[m, "C2_stage1"] != ("below",) * 2:
            per[m] = "control failed"
        else:
            per[m] = {("above",) * 2: "H1", ("below",) * 2: "H3"}.get(r[m, "E6_stage3"], "undecided")
    v = set(per.values())
    if "control failed" in v:
        return per, "no overall conclusion: control failed"
    return per, v.pop() if len(v) == 1 and v <= {"H1", "H3"} else "cannot separate H1 and H3"


def load(model, pair, seed, raw=e6_train.RAW):
    d = pd.concat([pd.read_csv(data.ROOT / raw / model / f"{pair}_s{seed}_f{f}.csv", encoding="utf-8-sig")
                   for f in range(5)], ignore_index=True)
    assert d.path.is_unique
    return d


def averaged_severity(cfg):
    """Supporting analysis: E1/E2 matched AUC when q is averaged over more regressors."""
    _, root, n = analyze.context()
    arms = {(m, s): analyze.load_arm(root, m, "stage3_real", s, n)[0] for m in cfg["models"] for s in range(5)}
    everything = np.mean([d["q"] for d in arms.values()], axis=0)
    rows = []
    for (m, s), d in arms.items():
        for k, q in ((1, d["q"]), (5, np.mean([arms[m, j]["q"] for j in range(5)], axis=0)), (15, everything)):
            auc, pairs = stats.matched_auc(q, d["p"], d["label"], 3, 2, 4)
            rows.append({"model": m, "seed": s, "n_regressors": k, "auc": auc, "pairs": pairs})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = data.load_config()
    out = data.ROOT / cfg["paths"]["tables"]
    rows, sides = [], {}
    for model in cfg["models"]:
        for test, dirs in TESTS.items():
            for d, (pair, mid, held, sign) in dirs.items():
                per_seed, draws = analyse([load(model, pair, s) for s in range(5)], mid, held, sign, cfg["stats"]["bootstrap"])
                lo, hi = np.percentile(draws, [2.5, 97.5])
                rows.append({"model": model, "test": test, "direction": d, "run": pair, "T": np.mean(per_seed),
                             "ci_low": lo, "ci_high": hi, "side": side(lo, hi),
                             **{f"seed{i}": v for i, v in enumerate(per_seed)}})
            sides[model, test] = tuple(r["side"] for r in rows[-2:])
    t = pd.DataFrame(rows)
    t.to_csv(out / "e6_results.csv", index=False)
    a = averaged_severity(cfg)
    a.to_csv(out / "e6_averaged_severity.csv", index=False)
    print(t.round(3).to_string())
    print(decide(sides))
    print(a.groupby(["model", "n_regressors"])[["auc", "pairs"]].mean().round(3))

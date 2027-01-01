"""E7 (EXPERIMENT_PLAN.md section 11): is the E6 result explained by file size (E7a) or fine detail (E7b)?
python src/e7_analyze.py a        size-balanced T from the existing E6 scores
python src/e7_analyze.py b        E6 statistics on the low-detail runs, then the conclusion
python src/e7_analyze.py support  supporting analyses, never used to decide"""
import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

import analyze
import data
import e6_analyze as ea
import e6_train
import train

CALIPER, SENSITIVITY = 0.1, (0.05, 0.2)
CONCLUSION = {
    ("pass", "pass"): "E6 H1 result not explained by file size or fine detail",
    ("pass", "fail"): "not fully explained by file size, but depends on fine detail (wound texture or sharpness)",
    ("fail", "pass"): "does not need fine detail, but cannot be separated from the amount of detail: limit the H1 claim",
    ("fail", "fail"): "may come from image properties unrelated to the wound: not evidence for H1"}


def log_size(paths):
    return np.log([(data.ROOT / p).stat().st_size for p in paths])


def size_blocks(d, size, mid, held, sign, caliper):
    """fold_blocks plus masks of the near-size pairs whose held-out image has the larger / smaller file."""
    out = []
    for h, c, M in ea.fold_blocks(d, mid, held, sign):
        diff = size[h][:, None] - size[c][None]
        near = np.abs(diff) <= caliper
        out.append((h, c, M, near & (diff > 0), near & (diff < 0)))
    return out


def t_adj(blocks, w):
    """(T_adj, T when held-out file is larger, T when smaller); each pooled over folds, then averaged equally."""
    r = []
    for k in (3, 4):
        num = sum(w[b[0]] @ (b[2] * b[k]) @ w[b[1]] for b in blocks)
        r.append(num / sum(w[b[0]] @ b[k] @ w[b[1]] for b in blocks))
    return np.array([np.mean(r), *r])


def analyse_adj(runs, mid, held, sign, caliper, n_boot, seed=0):
    """Same bootstrap as e6_analyze.analyse. Returns per-seed values and draws, columns as in t_adj."""
    groups = np.unique(np.concatenate([d.group_id for d in runs]))
    pos = [np.searchsorted(groups, d.group_id) for d in runs]
    blocks = [size_blocks(d, d["size"].to_numpy(), mid, held, sign, caliper) for d in runs]
    per_seed = np.array([t_adj(b, np.ones(len(d))) for b, d in zip(blocks, runs)])
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, 3))
    for i in range(n_boot):
        k = rng.integers(len(runs))
        count = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups)).astype(float)
        draws[i] = t_adj(blocks[k], count[pos[k]])
    assert np.isfinite(draws).all()
    return per_seed, draws


def verdict(r, check):
    """r: {(model, test): (side up, side down)} -> 'pass', 'fail' or 'unusable'. C2 up is not used in E7a."""
    for m in {m for m, _ in r}:
        c2 = r[m, "C2_stage1"][1:] if check == "a" else r[m, "C2_stage1"]
        if r[m, "C1_middle"] != ("above",) * 2 or set(c2) != {"below"}:
            return "unusable"
    return "pass" if all(v == ("above",) * 2 for (_, t), v in r.items() if t == "E6_stage3") else "fail"


def conclude(a, b):
    return CONCLUSION.get((a, b), "file-property check incomplete: keep the file-size limitation")


def table(cfg, check):
    rows, n_boot = [], cfg["stats"]["bootstrap"]
    for model in cfg["models"]:
        for test in ("E6_stage3", "C1_middle", "C2_stage1"):
            for d, (pair, mid, held, sign) in ea.TESTS[test].items():
                base = {"model": model, "test": test, "direction": d, "run": pair}
                if check == "b":
                    runs = [ea.load(model, pair, s, e6_train.RAW_LOWRES) for s in range(5)]
                    per, draws = ea.analyse(runs, mid, held, sign, n_boot)
                    lo, hi = np.percentile(draws, [2.5, 97.5])
                    rows.append(base | {"T": np.mean(per), "ci_low": lo, "ci_high": hi, "side": ea.side(lo, hi),
                                        **{f"seed{i}": v for i, v in enumerate(per)}})
                    continue
                runs = [ea.load(model, pair, s) for s in range(5)]
                for x in runs:
                    x["size"] = log_size(x.path)
                for cal in (CALIPER, *SENSITIVITY):
                    per, draws = analyse_adj(runs, mid, held, sign, cal, n_boot)
                    lo, hi = np.percentile(draws[:, 0], [2.5, 97.5])
                    rows.append(base | {"caliper": cal, "T": per[:, 0].mean(), "ci_low": lo, "ci_high": hi,
                                        "side": ea.side(lo, hi), "T_larger": per[:, 1].mean(),
                                        "T_smaller": per[:, 2].mean(), **{f"seed{i}": v for i, v in enumerate(per[:, 0])}})
    return pd.DataFrame(rows)


def table_verdict(t, check):
    if "caliper" in t:
        t = t[t.caliper == CALIPER]
    s = {k: dict(zip(g.direction, g.side)) for k, g in t.groupby(["model", "test"])}
    return verdict({k: (v["up"], v["down"]) for k, v in s.items()}, check)


# ---- supporting analyses ----
def matched_auc_size(q, p, stage, size, s, lo, hi, caliper=0.1, size_caliper=CALIPER, repeats=100, seed=0):
    """stats.matched_auc with one more condition on a match: log file size within size_caliper."""
    rng = np.random.default_rng(seed)
    S, O = np.where(stage == s)[0], np.where((stage == lo) | (stage == hi))[0]
    ok = (np.abs(q[O][None] - q[S][:, None]) < caliper) & (np.abs(size[O][None] - size[S][:, None]) <= size_caliper)
    aucs, n = [], []
    for _ in range(repeats):
        free, a, b = np.ones(len(O), bool), [], []
        for i in rng.permutation(len(S)):
            c = np.where(free & ok[i])[0]
            if len(c):
                j = rng.choice(c)
                free[j] = False
                a.append(S[i])
                b.append(O[j])
        aucs.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], p[np.r_[a, b]]))
        n.append(len(a))
    return float(np.mean(aucs)), float(np.mean(n))


def load_arm_size(model, arm, seed):
    _, root, n = analyze.context()
    d, spec = analyze.load_arm(root, model, arm, seed, n)
    c = analyze.load_oof(root, model, analyze.ALL_ARMS[arm][0], "cls", seed, n)
    return d | {"size": log_size(c.path[c.label > 0])}, spec


def phase5(model):
    """E4b - E4a with size-matched pairs; same paired bootstrap as stats.bootstrap_draws."""
    st = analyze.context()[0]["stats"]
    arms = [[load_arm_size(model, a, s)[0] for s in range(5)] for a in ("E4b_equal_n", "E4a_pseudo")]
    args = lambda d, i=slice(None): (d["q"][i], d["p"][i], d["label"][i], d["size"][i], 3, 2, 4)
    est = [[matched_auc_size(*args(d), repeats=st["match_repeats"], seed=k) for k, d in enumerate(r)] for r in arms]
    rng = np.random.default_rng(0)
    groups = np.unique(np.concatenate([d["group"] for r in arms for d in r]))
    rows = [[{g: np.where(d["group"] == g)[0] for g in np.unique(d["group"])} for d in r] for r in arms]
    draws = []
    for b in range(st["bootstrap"]):
        k, pick, v = rng.integers(5), rng.choice(groups, len(groups)), []
        for r, ix in zip(arms, rows):
            i = np.concatenate([ix[k][g] for g in pick if g in ix[k]])
            v.append(matched_auc_size(*args(r[k], i), repeats=st["bootstrap_match_repeats"], seed=b)[0])
        draws.append(v[0] - v[1])
    auc = np.array(est)[:, :, 0].mean(1)
    share = [np.mean([e[1] / (d["label"] == 3).sum() for e, d in zip(x, r)]) for x, r in zip(est, arms)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"model": model, "E4b": auc[0], "E4a": auc[1], "difference": auc[0] - auc[1], "ci_low": lo, "ci_high": hi,
            "matched_E4b": share[0], "matched_E4a": share[1]}


def resaved_size(cfg):
    """T of file size after re-saving in memory with the dataset's own JPEG tables, with and without fine detail."""
    import torch
    m = train.load_manifest(cfg)
    with Image.open(data.ROOT / m.path[0]) as im:
        tables = im.quantization
    X = torch.from_numpy(np.stack([data.read_rgb(p) for p in m.path])).permute(0, 3, 1, 2)
    rows = []
    for name, Y in (("original", X), ("low detail", e6_train.low_detail(X))):
        size = []
        for a in Y.permute(0, 2, 3, 1).numpy():
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "JPEG", qtables=tables, subsampling=2)
            size.append(buf.tell())
        d = m.assign(group=m.stage, score=size)
        for k, held, sign in (("up", 4, 1), ("down", 2, -1)):
            per, draws = ea.analyse([d], 3, held, sign, cfg["stats"]["bootstrap"])
            lo, hi = np.percentile(draws, [2.5, 97.5])
            rows.append({"images": name, "direction": k, "T": per[0], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = data.load_config()
    out, step = data.ROOT / cfg["paths"]["tables"], sys.argv[1]
    if step in ("a", "b"):
        t = table(cfg, step)
        t.to_csv(out / f"e7{step}_results.csv", index=False)
        print(t.round(3).to_string())
        print(f"E7{step}:", table_verdict(t, step))
        if step == "b":
            print("conclusion:", conclude(table_verdict(pd.read_csv(out / "e7a_results.csv"), "a"), table_verdict(t, "b")))
    elif step == "support":
        r = resaved_size(cfg)
        r.to_csv(out / "e7_resaved_size.csv", index=False)
        print(r.round(3).to_string(), flush=True)
        with ProcessPoolExecutor(3) as ex:
            f = pd.DataFrame(ex.map(phase5, cfg["models"]))
        f.to_csv(out / "e7_phase5_size_matched.csv", index=False)
        print(f.round(3).to_string())

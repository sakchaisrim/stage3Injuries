"""Point estimates per model, arm and seed from results/raw, using the locked statistics.
python src/analyze.py                                    all phase-4 runs -> point_estimates.csv, performance.csv
python src/analyze.py --models resnet18 --seeds 0 --prefix pilot_check_
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import data
import stats

E5_RATES = (10, 20, 30, 40)
# name: (classification run, regression run, tested stage, lower and upper neighbour)
ARMS = {"stage3_real": ("E1", "E2", 3, 2, 4), "stage2_real": ("E1", "E3", 2, 1, 3),
        "E4a_pseudo": ("E4a", "E4a", 3, 2, 4), "E4b_equal_n": ("E4b", "E4b", 3, 2, 4)}
E5_ARMS = {f"E5_{r}": (f"E5_{r}", f"E5_{r}", 3, 2, 4) for r in E5_RATES}
ALL_ARMS = ARMS | E5_ARMS
PROBS = ["p1", "p2", "p3", "p4"]


def load_oof(root, model, exp, task, seed, n_images):
    d = pd.concat([pd.read_csv(root / model / f"{exp}_{task}_s{seed}_f{f}.csv", encoding="utf-8-sig")
                   for f in range(5)], ignore_index=True)
    assert d.path.is_unique and len(d) == n_images
    return d.sort_values("path").reset_index(drop=True)


def load_arm(root, model, arm, seed, n_images):
    cls, reg, s, lo, hi = ALL_ARMS[arm]
    c = load_oof(root, model, cls, "cls", seed, n_images)
    r = load_oof(root, model, reg, "reg", seed, n_images)
    assert (c.path == r.path).all() and (c.label == r.label).all()
    k = (c.label > 0).to_numpy()
    return {"q": r.q.to_numpy()[k], "p": c[f"p{s}"].to_numpy()[k],
            "label": c.label.to_numpy()[k], "group": c.group_id.to_numpy()[k]}, (s, lo, hi)


def context():
    cfg = data.load_config()
    m = pd.read_csv(data.ROOT / cfg["paths"]["manifest"], encoding="utf-8-sig")
    return cfg, data.ROOT / cfg["paths"]["raw_results"], int((~m.exclude).sum())


def n_seeds(cfg, arm):
    return cfg["n_seeds"]["E5"] if arm.startswith("E5") else cfg["n_seeds"][ALL_ARMS[arm][0]]


def point(job):
    model, arm, seed = job
    cfg, root, n = context()
    st = cfg["stats"]
    d, (s, lo, hi) = load_arm(root, model, arm, seed, n)
    row = {"model": model, "seed": seed, "arm": arm, "n_stage": int((d["label"] == s).sum()),
           "position": stats.position(d["q"], d["label"], s, lo, hi)}
    for c in [st["caliper"], *st["caliper_sensitivity"]]:
        auc, pairs = stats.matched_auc(d["q"], d["p"], d["label"], s, lo, hi, c, st["match_repeats"])
        row |= {f"auc_c{c}": auc, f"pairs_c{c}": pairs}
    row["matched_share"] = row[f"pairs_c{st['caliper']}"] / row["n_stage"]
    mix = stats.mixture_test(d["q"], d["label"], s, lo, hi, st["mixture_sims"])
    return row | {f"mix_{k}": v for k, v in mix.items()}


def perf(job):
    model, exp, seed = job
    _, root, n = context()
    d = load_oof(root, model, exp, "cls", seed, n)
    d = d[d.label > 0]
    r = stats.performance(d.label.to_numpy(), d[PROBS].to_numpy())
    return {"model": model, "seed": seed, "exp": exp, **r, "confusion": r["confusion"].tolist()}


if __name__ == "__main__":
    cfg, _, _ = context()
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=cfg["models"])
    a.add_argument("--seeds", nargs="+", type=int, help="default: every seed in the plan, E5 included")
    a.add_argument("--prefix", default="")
    a = a.parse_args()
    jobs = [(m, arm, s) for m in a.models for arm in ARMS for s in (a.seeds or range(n_seeds(cfg, arm)))]
    if a.seeds is None and "resnet18" in a.models:
        jobs += [("resnet18", arm, s) for arm in E5_ARMS for s in range(n_seeds(cfg, arm))]
    pjobs = list(dict.fromkeys((m, ALL_ARMS[arm][0], s) for m, arm, s in jobs))
    out = data.ROOT / cfg["paths"]["tables"]
    with ProcessPoolExecutor(6) as ex:
        pd.DataFrame(ex.map(point, jobs)).to_csv(out / f"{a.prefix}point_estimates.csv", index=False)
        pd.DataFrame(ex.map(perf, pjobs)).to_csv(out / f"{a.prefix}performance.csv", index=False)

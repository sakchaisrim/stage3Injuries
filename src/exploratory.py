"""EXPLORATORY, added after the point estimates were seen; not part of the locked plan.
Could a stage 3 that is purely intermediate (H1) exceed AUC 0.5 just because severity is measured with error?
A: in the real E4b data, replace P(3) by a score that knows severity only: closeness to the stage 3 median of a
   severity score from ANOTHER model (same seed, also never trained on stage 3). Any AUC above 0.5 is leakage.
B: simulation of a pure one-dimensional severity continuum with independent errors in q and P(3)."""
import numpy as np
import pandas as pd

import analyze
import data
import stats

cfg, root, n = analyze.context()
rows = []
for m in cfg["models"]:
    for seed in range(5):
        d, _ = analyze.load_arm(root, m, "E4b_equal_n", seed, n)
        real = stats.matched_auc(d["q"], d["p"], d["label"], 3, 2, 4)[0]
        for other in cfg["models"]:
            if other == m:
                continue
            e, _ = analyze.load_arm(root, other, "E4b_equal_n", seed, n)
            assert (e["label"] == d["label"]).all() and (e["group"] == d["group"]).all()
            score = -np.abs(e["q"] - np.median(e["q"][e["label"] == 3]))
            rows.append({"model": m, "severity_from": other, "seed": seed, "auc_p3": real,
                         "auc_severity_only": stats.matched_auc(d["q"], score, d["label"], 3, 2, 4)[0]})
a = pd.DataFrame(rows)
a.to_csv(data.ROOT / cfg["paths"]["tables"] / "exploratory_severity_only.csv", index=False)
print(a.groupby(["model", "severity_from"])[["auc_p3", "auc_severity_only"]].mean().round(3))

rows = []
stage = np.repeat([2, 3, 4], [255, 200, 123])
for sd in (0.3, 0.5, 0.7):
    for err_q in (0.0, 0.3, 0.6):
        for err_p in (0.1, 0.3):
            v = []
            for s in range(10):
                rng = np.random.default_rng(s)
                z = rng.normal(stage, sd)
                q = z + rng.normal(0, err_q, len(z)) if err_q else z
                p = -np.abs(z + rng.normal(0, err_p, len(z)) - 3)
                v.append((*stats.matched_auc(q, p, stage, 3, 2, 4, repeats=10), stats.roc_auc_score(stage == 3, p),
                          stats.mixture_test(q, stage, 3, 2, 4, n_sim=100)["p"]))
            v = np.array(v)
            rows.append({"true_sd": sd, "err_q": err_q, "err_p3": err_p, "matched_auc": v[:, 0].mean(),
                         "matched_share": v[:, 1].mean() / 200, "unmatched_auc": v[:, 2].mean(), "mixture_rejected": (v[:, 3] < .05).mean()})
b = pd.DataFrame(rows)
b.to_csv(data.ROOT / cfg["paths"]["tables"] / "exploratory_h1_simulation.csv", index=False)
print(b.round(3).to_string())
for m in cfg["models"]:
    d, _ = analyze.load_arm(root, m, "E4b_equal_n", 0, n)
    print(m, "observed unmatched AUC of P(3):", round(stats.roc_auc_score(d["label"][d["label"] > 1] == 3, d["p"][d["label"] > 1]), 3),
          {k: int((d["label"] == k).sum()) for k in (1, 2, 3, 4)})

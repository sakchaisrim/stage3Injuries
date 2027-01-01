"""95% CIs for every arm, for E4b - E4a, and for the caliper sensitivity analysis.
Each job writes its draws to results/tables/bootstrap/ and is skipped when already there."""
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import analyze
import data
import stats


def run(job):
    model, arms, caliper, seeds = job
    cfg, root, n = analyze.context()
    st = cfg["stats"]
    name = f"{model}__{'-'.join(arms)}__c{caliper}__s{seeds}"
    f = data.ROOT / cfg["paths"]["tables"] / "bootstrap" / f"{name}.npy"
    runs, spec = [], None
    for arm in arms:
        loaded = [analyze.load_arm(root, model, arm, s, n) for s in range(seeds)]
        spec = loaded[0][1]
        runs.append([d for d, _ in loaded])
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, stats.bootstrap_draws(runs, *spec, caliper, st["bootstrap"], st["bootstrap_match_repeats"]))
    v = np.load(f)
    assert len(v) == st["bootstrap"] and np.isfinite(v).all()
    est = [stats.matched_auc_seeds(r, *spec, caliper, st["match_repeats"]) for r in runs]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"model": model, "quantity": " - ".join(arms), "caliper": caliper, "n_seeds": seeds,
            "estimate": est[0][0] - est[1][0] if len(est) == 2 else est[0][0],
            "ci_low": lo, "ci_high": hi, "boot_mean": v.mean(), "pairs": " / ".join(f"{e[1]:.1f}" for e in est)}


if __name__ == "__main__":
    cfg, _, _ = analyze.context()
    st = cfg["stats"]
    jobs = [(m, ("E4b_equal_n", "E4a_pseudo"), c, 5) for m in cfg["models"]
            for c in [st["caliper"], *st["caliper_sensitivity"]]]
    jobs += [(m, (arm,), st["caliper"], 5) for m in cfg["models"] for arm in analyze.ARMS]
    # E5 with its own 0% reference: real stage 3 from the same three seeds
    jobs += [("resnet18", (arm,), st["caliper"], 3) for arm in ["stage3_real", *analyze.E5_ARMS]]
    rows = {}
    with ProcessPoolExecutor(6) as ex:
        fut = {ex.submit(run, j): i for i, j in enumerate(jobs)}
        for k, x in enumerate(as_completed(fut), 1):
            rows[fut[x]] = x.result()
            print(f"{k}/{len(jobs)} {jobs[fut[x]]}", flush=True)
    pd.DataFrame([rows[i] for i in range(len(jobs))]).to_csv(
        data.ROOT / cfg["paths"]["tables"] / "confidence_intervals.csv", index=False)

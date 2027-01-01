"""E6 figure, and an exploratory check (added after seeing E6): does file size alone look intermediate?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
import e6_analyze
import figures
import train

ROWS = {("E6_stage3", "up"): "Stage 3 test\n(stage 4 held out)", ("E6_stage3", "down"): "Stage 3 test\n(stage 2 held out)",
        ("C1_middle", "up"): "Control C1, middle band\n(high band held out)",
        ("C1_middle", "down"): "Control C1, middle band\n(low band held out)",
        ("C2_stage1", "up"): "Control C2, stage 1\n(stage 4 held out)",
        ("C2_stage1", "down"): "Control C2, stage 1\n(stage 2 held out)"}


def figure(t, out):
    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    for i, (test, d) in enumerate(ROWS):
        for k, (m, (name, col, mk)) in enumerate(figures.MODELS.items()):
            r = t[(t.model == m) & (t.test == test) & (t.direction == d)].iloc[0].rename({"T": "estimate"})
            figures.dot_ci(ax, r, i + (k - 1) * 0.22, col, mk)
            if i == 0:
                ax.plot([], [], mk, color=col, ms=7, label=name)
    ax.set_yticks(range(len(ROWS)), ROWS.values())
    ax.tick_params(axis="y", labelcolor=figures.INK, length=0)
    ax.invert_yaxis()
    ax.axvline(0.5, color=figures.INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="x", color=figures.GRID, lw=0.8)
    ax.set_xlim(-0.02, 1)
    ax.set_xlabel("T (95% CI): above 0.5 = intermediate, below 0.5 = not intermediate")
    fig.legend(loc="outside upper center", ncols=3)
    figures.save(fig, out, "fig5_e6_intermediate")


def file_size(m, n_boot):
    d = m.assign(group=m.stage, score=[(data.ROOT / p).stat().st_size for p in m.path])
    rows = []
    for k, held in (("up", 4), ("down", 2)):
        # larger file = higher stage in this dataset, so the sign is the one the 2v3 / 3v4 classifier would learn
        per, draws = e6_analyze.analyse([d], 3, held, 1 if k == "up" else -1, n_boot)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"score": "file size in bytes", "direction": k, "T": per[0], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = data.load_config()
    tables = data.ROOT / cfg["paths"]["tables"]
    figure(pd.read_csv(tables / "e6_results.csv"), data.ROOT / "results/figures")
    f = file_size(train.load_manifest(cfg), cfg["stats"]["bootstrap"])
    f.to_csv(tables / "exploratory_e6_file_size.csv", index=False)
    print(f.round(3).to_string())

"""Figure 6: stage 3 intermediacy T in E6, with file size balanced (E7a) and without fine detail (E7b)."""
import matplotlib.pyplot as plt
import pandas as pd

import data
import e7_analyze
import figures

if __name__ == "__main__":
    tables = data.ROOT / data.load_config()["paths"]["tables"]
    a = pd.read_csv(tables / "e7a_results.csv")
    sets = {"Original (E6)": pd.read_csv(tables / "e6_results.csv"),
            "File size balanced\n(E7a)": a[a.caliper == e7_analyze.CALIPER],
            "Fine detail removed\n(E7b)": pd.read_csv(tables / "e7b_results.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=True, sharey=True, layout="constrained")
    for ax, d, title in zip(axes, ("up", "down"), ("(a) Stage 4 held out", "(b) Stage 2 held out")):
        for i, t in enumerate(sets.values()):
            for k, (m, (name, col, mk)) in enumerate(figures.MODELS.items()):
                r = t[(t.model == m) & (t.test == "E6_stage3") & (t.direction == d)].iloc[0].rename({"T": "estimate"})
                figures.dot_ci(ax, r, i + (k - 1) * 0.22, col, mk)
                if i == 0 and d == "up":
                    ax.plot([], [], mk, color=col, ms=7, label=name)
        ax.axvline(0.5, color=figures.INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.grid(axis="x", color=figures.GRID, lw=0.8)
        ax.set(title=title, xlabel="T (95% CI)", xlim=(0.4, 0.9))
        ax.tick_params(axis="y", labelcolor=figures.INK, length=0)
    axes[0].set_yticks(range(len(sets)), sets)
    axes[0].set_ylim(2.5, -0.5)
    fig.legend(loc="outside upper center", ncols=3)
    figures.save(fig, data.ROOT / "results/figures", "fig6_e7_file_properties")

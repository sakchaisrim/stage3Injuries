"""Paper figures (English, 300 dpi PNG + PDF) and summary tables, built only from results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import analyze
import data

INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODELS = {"yolov8s-cls": ("YOLOv8s-cls", BLUE, "o"), "resnet18": ("ResNet-18", ORANGE, "s"),
          "swin_t": ("Swin-T", AQUA, "D")}
ARM_TEXT = {"stage3_real": "Real stage 3\n(E1/E2)", "stage2_real": "Real stage 2\n(E1/E3)",
            "E4b_equal_n": "Real stage 3,\nequal n (E4b)", "E4a_pseudo": "Pseudo stage 3,\n2+4 mixture (E4a)"}
DIFF = "E4b_equal_n - E4a_pseudo"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def dot_ci(ax, r, y, color, marker):
    ax.plot([r.ci_low, r.ci_high], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(r.estimate, y, marker, color=color, ms=8, mec="white", mew=1.2, zorder=3)


def fig_matched_auc(ci, out):
    main = ci[(ci.caliper == 0.1) & (ci.n_seeds == 5)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6), width_ratios=[1.7, 1], layout="constrained")
    for i, arm in enumerate(ARM_TEXT):
        for k, (m, (_, col, mk)) in enumerate(MODELS.items()):
            dot_ci(a, main[(main.model == m) & (main.quantity == arm)].iloc[0], i + (k - 1) * 0.22, col, mk)
    a.set_yticks(range(len(ARM_TEXT)), ARM_TEXT.values())
    a.tick_params(axis="y", labelcolor=INK, length=0)
    a.invert_yaxis()
    a.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a.set(xlabel="Severity-matched AUC (95% CI)", title="(a) AUC after matching on severity")
    for k, (m, (name, col, mk)) in enumerate(MODELS.items()):
        r = main[(main.model == m) & (main.quantity == DIFF)].iloc[0]
        dot_ci(b, r, k, col, mk)
        b.annotate(f"{r.estimate:.2f}", (r.estimate, k), xytext=(0, 9), textcoords="offset points", ha="center", color=INK)
    b.set_yticks(range(3), [v[0] for v in MODELS.values()])
    b.tick_params(axis="y", labelcolor=INK, length=0)
    b.set_ylim(2.6, -0.6)
    b.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    b.set(xlabel="AUC difference (95% CI)", title="(b) Real minus pseudo (E4b − E4a)")
    b.set_xlim(left=-0.03)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], color=c, marker=mk, ms=7, lw=2, label=n) for n, c, mk in MODELS.values()]
    fig.legend(handles=h, loc="outside lower center", ncols=3)
    save(fig, out, "fig1_matched_auc")


def fig_severity(pts, out):
    _, root, n = analyze.context()
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), sharex=True, sharey=True, layout="constrained")
    x = np.linspace(0.8, 4.6, 400)
    F = lambda v: np.searchsorted(np.sort(v), x, side="right") / len(v)
    for row, (arm, lab) in enumerate([("stage3_real", "Real stage 3"), ("E4a_pseudo", "Pseudo stage 3")]):
        for ax, m in zip(axes[row], MODELS):
            # seed 0, the same unit the mixture test works on
            d, _ = analyze.load_arm(root, m, arm, 0, n)
            r = pts[(pts.model == m) & (pts.arm == arm) & (pts.seed == 0)].iloc[0]
            f = {s: F(d["q"][d["label"] == s]) for s in (2, 3, 4)}
            ax.plot(x, f[2], color=BLUE, lw=2)
            ax.plot(x, f[4], color=ORANGE, lw=2)
            ax.plot(x, r.mix_weight_lo * f[2] + (1 - r.mix_weight_lo) * f[4], color=INK2, lw=1.5, ls=(0, (4, 2)))
            ax.plot(x, f[3], color=AQUA, lw=2.4)
            p = "p = 0.001" if r.mix_p < 0.0015 else f"p = {r.mix_p:.3f}"
            ax.text(0.03, 0.97, f"KS = {r.mix_ks:.3f}\n{p}", transform=ax.transAxes, va="top", color=INK, fontsize=8)
            ax.set_title(f"{MODELS[m][0]}: {lab.lower()}", fontsize=9)
            ax.grid(color=GRID, lw=0.8)
    axes[1, 1].set_xlabel("Predicted visual severity (stage 3 never seen in training; seed 0)")
    fig.supylabel("Cumulative proportion of images", color=INK2, fontsize=9)
    h = [plt.Line2D([], [], color=c, lw=2, ls=s, label=t) for c, s, t in
         [(BLUE, "-", "Stage 2"), (AQUA, "-", "Stage 3 (real or pseudo)"), (ORANGE, "-", "Stage 4"),
          (INK2, (0, (4, 2)), "Best-fitting 2+4 mixture")]]
    fig.legend(handles=h, loc="outside lower center", ncols=4)
    save(fig, out, "fig2_severity_mixture")


def fig_label_noise(ci, pts, out):
    arms = ["stage3_real", *analyze.E5_ARMS]
    d = ci[(ci.model == "resnet18") & (ci.n_seeds == 3)].set_index("quantity").loc[arms]
    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    x = np.array([0, 10, 20, 30, 40])
    ax.fill_between(x, d.ci_low, d.ci_high, color=BLUE, alpha=0.15, lw=0, label="95% CI")
    ax.plot(x, d.estimate, "-o", color=BLUE, lw=2, ms=7, mec="white", mew=1.2, label="Mean of 3 seeds")
    for xi, arm in zip(x, arms):
        v = pts[(pts.model == "resnet18") & (pts.arm == arm) & (pts.seed < 3)]["auc_c0.1"]
        ax.plot([xi] * len(v), v, "o", color=INK2, ms=3, zorder=4, label="Single seed" if xi == 0 else None)
    ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set(xlabel="Stage 3 and stage 4 labels swapped (%)", ylabel="Severity-matched AUC, stage 3", xticks=x)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="upper right")
    save(fig, out, "fig3_label_noise")


def fig_confusion(perf, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True, layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", BLUE, "#0e3d7e"])
    for ax, (m, (name, _, _)) in zip(axes, MODELS.items()):
        c = np.sum([eval_list(v) for v in perf[(perf.model == m) & (perf.exp == "E1")].confusion], axis=0)
        c = 100 * c / c.sum(1, keepdims=True)
        ax.imshow(c, cmap=cmap, vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", color="white" if c[i, j] > 50 else INK)
        ax.set_xticks(range(4), range(1, 5))
        ax.set_yticks(range(4), range(1, 5))
        ax.set(title=name, xlabel="Predicted stage")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Dataset label (stage)")
    fig.suptitle("Row percentages, out-of-fold, summed over 5 seeds", fontsize=9, color=INK2)
    save(fig, out, "fig4_confusion")


def eval_list(s):
    import json
    return np.array(json.loads(s))


def tables(ci, pts, perf, out):
    f = lambda r: f"{r.estimate:.3f} ({r.ci_low:.3f} to {r.ci_high:.3f})"
    w = pts.groupby(["model", "arm"]).agg(
        seeds=("seed", "size"), n_stage=("n_stage", "first"), position=("position", "mean"),
        auc_seed_min=("auc_c0.1", "min"), auc_seed_max=("auc_c0.1", "max"),
        pairs=("pairs_c0.1", "mean"), matched_share=("matched_share", "mean"),
        **{"auc_c0.05": ("auc_c0.05", "mean"), "auc_c0.2": ("auc_c0.2", "mean")},
        weight_lo=("mix_weight_lo", "mean"), ks=("mix_ks", "mean"), p_min=("mix_p", "min"),
        p_median=("mix_p", "median"), p_max=("mix_p", "max"), rejected=("mix_p", lambda p: int((p < 0.05).sum())))
    c = ci[ci.caliper == 0.1].copy()
    c = c[(c.n_seeds == 5) | c.quantity.str.startswith("E5")].set_index(["model", "quantity"])
    w.insert(3, "auc_ci", [f(c.loc[k]) for k in w.index])
    w.round(3).to_csv(out / "table_main.csv", encoding="utf-8-sig")
    d = ci[ci.quantity == DIFF].assign(difference=lambda t: t.apply(f, axis=1))
    d.pivot(index="model", columns="caliper", values="difference").to_csv(out / "table_difference.csv", encoding="utf-8-sig")
    g = perf.drop(columns=["confusion", "seed"]).groupby(["model", "exp"])
    (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).to_csv(out / "table_performance.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    cfg, _, _ = analyze.context()
    t, out = data.ROOT / cfg["paths"]["tables"], data.ROOT / cfg["paths"]["figures"]
    out.mkdir(parents=True, exist_ok=True)
    ci, pts, perf = (pd.read_csv(t / f"{n}.csv") for n in ("confidence_intervals", "point_estimates", "performance"))
    tables(ci, pts, perf, t)
    fig_matched_auc(ci, out)
    fig_severity(pts, out)
    fig_label_noise(ci, pts, out)
    fig_confusion(perf, out)

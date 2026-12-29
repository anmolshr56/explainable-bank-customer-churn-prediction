"""Regenerate all manuscript figures from the aggregate reports and saved model."""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from engine import example, review
from matplotlib.patches import FancyBboxPatch

base = Path("results/figures")
base.mkdir(exist_ok=True, parents=True)
c = ["#15354C", "#016F70", "#AD441E", "#5B4B8A"]
mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7.2,
        "axes.labelcolor": "#192B38",
        "text.color": "#14232F",
        "axes.edgecolor": "#6C7B85",
        "lines.linewidth": 1.3,
        "lines.markersize": 3.8,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
    }
)


def save(f, n):
    for ext in ["png", "pdf"]:
        f.savefig(base / (n + "." + ext), bbox_inches="tight", pad_inches=0.035, dpi=420)
    plt.close(f)


f, ax = plt.subplots(figsize=(3.52, 1.92))
f.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 100), ylim=(0, 100))
ax.axis("off")


def box(x, y, w, h, a, b, col):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1.4",
            linewidth=0.8,
            edgecolor=col,
            facecolor=col + "0B",
        )
    )
    ax.text(
        x + w / 2, y + h * 0.68, a, ha="center", va="center", weight="bold", fontsize=7.3, color=col
    )
    ax.text(x + w / 2, y + h * 0.29, b, ha="center", va="center", fontsize=7.1)


def connect(x1, y1, x2, y2):
    ax.annotate(
        "",
        (x2, y2),
        (x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.8,
            "color": "#455765",
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )


box(19, 78, 62, 21, "10,000 bank records", "Stratified split  ·  seed 42", c[0])
box(0.4, 50, 57, 20, "Development  ·  8,000", "Five stratified outer folds", c[1])
box(62, 50, 37.6, 20, "Holdout  ·  2,000", "Reused split", c[2])
box(0.4, 22, 57, 20, "Inner cross-validation", "Tune cutoffs or fit calibrators", c[1])
box(62, 22, 37.6, 20, "Paired audit", "0.55 and 0.65", c[2])
for x in [29, 81]:
    connect(x, 78, x, 70.3)
    connect(x, 50, x, 42.3)
    connect(x, 22, x, 14)
connect(57.5, 57, 64.5, 42.5)
ax.text(
    29, 9, "Outer-fold estimates", ha="center", va="center", fontsize=7.4, weight="bold", color=c[1]
)
ax.text(81, 9, "Review rules", ha="center", va="center", fontsize=7.4, weight="bold", color=c[2])
save(f, "design")
f, ax = plt.subplots(figsize=(3.52, 1.99))
f.subplots_adjust(left=0.16, right=0.97, top=0.94, bottom=0.2)
for label, path, marker, color, style in [
    ("Original", "audit/original", "o", c[0], "-"),
    ("Fresh", "rerun/fresh", "s", c[2], "--"),
]:
    grid = pd.read_csv(f"reports/{path}_grid.csv")
    data = grid[(grid.Method == "Raw_Weighted_XGBoost") & (grid.Threshold >= 0.40)]
    best = data.loc[data.F1.idxmax()]
    ax.plot(
        data.Threshold,
        data.F1,
        ls=style,
        color=color,
        marker=marker,
        label=label,
        mfc="white",
        mew=0.85,
    )
    ax.scatter(best.Threshold, best.F1, marker=marker, color=color, s=24, zorder=5)
    ax.text(
        best.Threshold,
        best.F1 + 0.0023,
        f"{best.F1:.4f}",
        ha="center",
        fontsize=7.2,
        color=color,
        weight="bold",
    )
ax.set(
    xticks=np.arange(0.4, 0.701, 0.05),
    ylim=(0.583, 0.625),
    xlim=(0.39, 0.71),
    xlabel="Raw score cutoff",
    ylabel="Pooled F1",
)
ax.grid(axis="y", color="#dce2e6", lw=0.55)
ax.legend(loc="lower right", ncol=2, handlelength=1.8, columnspacing=1.1)
save(f, "cutoffs")
reliability = pd.read_csv("reports/audit/reliability.csv")
f, ax = plt.subplots(figsize=(3.52, 2.34))
f.subplots_adjust(left=0.12, right=0.97, top=0.95, bottom=0.18)
ax.plot([0, 1], [0, 1], ls=":", color="0.25", lw=1)

for i, (name, mark, col, ls) in enumerate(
    zip(["Raw", "Sigmoid", "Isotonic"], ["o", "s", "^"], [c[2], c[0], c[1]], ["-", "--", "-."]), 1
):
    g = reliability[reliability.method == name]
    ax.plot(
        g.mean_score, g.exit_rate, label=name, ls=ls, color=col, marker=mark, mfc="white", mew=0.95
    )
ax.set(
    xlim=(-0.02, 1.02),
    ylim=(-0.02, 1.02),
    xlabel="Mean score in bin",
    ylabel="Observed exit fraction",
)
ax.grid(color="#dce2e6", lw=0.5)
ax.legend(loc="upper left", labelspacing=0.3)
save(f, "reliability")
r = review(pd.DataFrame([example("Case C")]))[0]
f, ax = plt.subplots(figsize=(3.52, 1.66))
f.subplots_adjust(left=0.29, bottom=0.21, top=0.96, right=0.99)
data = sorted(r.contributions.items(), key=lambda a: abs(a[1]), reverse=True)
terms = [v for _, v in data[:4]] + [sum(v for _, v in data[4:])]
a = r.baseline
for i, x in enumerate(terms):
    col = c[1] if x > 0 else c[2]
    ax.barh(i, x, left=a, height=0.58, color=col)
    if i < 4:
        ax.plot([a + x, a + x], [i + 0.29, i + 0.71], color="#576E77", ls=":", lw=0.9)
    ax.text(
        a + 0.5 * x if abs(x) > 1 else min(a, a + x) - 0.08,
        i,
        f"{x:+.2f}",
        color="white" if abs(x) > 1 else col,
        va="center",
        ha="center" if abs(x) > 1 else "right",
        fontsize=7.5,
        weight="bold",
    )
    a += x
ax.set(
    xlim=(-0.12, 4.7),
    ylim=(4.55, -0.68),
    yticks=range(5),
    yticklabels=["Product count", "Age", "Balance", "Activity", "Other 9 inputs"],
    xlabel="Raw margin (log odds)",
)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.axvline(r.baseline, ls="--", lw=0.7, color="0.45", zorder=-1)
save(f, "case")
subgroups = pd.read_csv("reports/audit/model_groups.csv")
g = subgroups[subgroups.model == "original"]
f, aa = plt.subplots(1, 2, figsize=(3.52, 2.40), sharey=True, gridspec_kw={"wspace": 0.2})
f.subplots_adjust(left=0.20, right=0.974, bottom=0.195, top=0.91)
for a, t, label, col, lim, xt in zip(
    aa,
    ["recall", "fpr"],
    ["Recall", "False positive rate"],
    c[1:3],
    [1, 0.41],
    [[0, 0.25, 0.5, 0.75, 1], [0, 0.1, 0.2, 0.3, 0.4]],
):
    x = g[t]
    y = np.arange(9)
    a.set_axisbelow(True)
    a.set(xlim=(0, lim), xticks=xt, yticks=y, ylim=(8.6, -0.6))
    a.set_xticklabels([f"{int(v * 100)}" for v in xt])
    a.tick_params(axis="y", length=0)
    a.tick_params(axis="x", length=2)
    a.set_yticklabels(g.group)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", lw=0.45, color="#dae2e6")
    for j in [3.5, 5.5]:
        a.axhline(j, color="#9eabb4", lw=0.6)
    for key, delta, marker, color in [("original", -0.175, "o", c[0]), ("fresh", 0.175, "s", c[2])]:
        subset = subgroups[subgroups.model == key]
        x = subset[t]
        a.errorbar(
            x,
            y + delta,
            xerr=(x - subset[t + "_low"], subset[t + "_high"] - x),
            color=color,
            capsize=1.3,
            fmt=marker,
            lw=0.8,
            ms=2.9,
            label=key.title(),
        )
    a.set_title(label + " (%)", fontsize=7.4, weight="bold", pad=4)
f.legend(*aa[0].get_legend_handles_labels(), loc="lower center", ncol=2, borderaxespad=0.0)
save(f, "intervals")

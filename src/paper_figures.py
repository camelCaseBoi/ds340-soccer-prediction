# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
"""Figures for the DS340 final paper. Usage: python paper_figures.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, TEXT, TEXT2 = "#fcfcfb", "#0b0b0b", "#52514e"
GRID, AXIS = "#eceae6", "#c9c8c4"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a6a0"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)


# All plotted metrics are loaded from the saved results file, never typed in.
with open("../outputs/experiments.json") as f:
    EXP = json.load(f)
BYNAME = {r["model"]: r for r in EXP["model_grid"]}

# ---------------------------------------------------------------- fig 1
# Model comparison on validation. Every bar, the market's included, is the
# log loss on the SAME odds-covered subset (n stored per row), so the
# comparison uses matching rows. Best variant per family = lowest
# full-validation log loss within the family.


def best_of(prefix):
    fam = [r for r in EXP["model_grid"]
           if r["model"].startswith(prefix) and r["log_loss"] is not None]
    return min(fam, key=lambda r: r["log_loss"])


bar_rows = [
    ("Market consensus", BYNAME["market_consensus"], ORANGE),
    ("Logistic regression", best_of("LR"), BLUE),
    ("MLP", best_of("MLP"), BLUE),
    ("XGBoost", best_of("XGB"), BLUE),  # grid-best config per family
    ("Class prior", BYNAME["class_prior"], GRAY),
]
n_odds = {r[1]["n_odds"] for r in bar_rows}
assert len(n_odds) == 1, "all bars must be scored on the same matches"

fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
fig.patch.set_facecolor(SURFACE)
names = [r[0] for r in bar_rows]
vals = [r[1]["log_loss_odds"] for r in bar_rows]
colors = [r[2] for r in bar_rows]
bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.62,
               zorder=3, edgecolor=SURFACE, linewidth=2)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}",
            va="center", color=TEXT2, fontsize=9)
ax.set_xlim(0.94, 1.09)
style(ax)
ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Log loss, validation 2014/15, same odds-covered matches "
              f"(n = {n_odds.pop():,}); lower is better", color=TEXT2)
ax.set_title("Model comparison — the market leads; LR is the best public-data model",
             color=TEXT, fontsize=11, loc="left")
fig.tight_layout()
fig.savefig("../outputs/fig_model_comparison.png", facecolor=SURFACE)

# ---------------------------------------------------------------- fig 2
# Feature-set ablation (LR rows from the saved results)
abl = [r for r in EXP["feature_ablation"] if r["model"].startswith("LR")]
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
fig.patch.set_facecolor(SURFACE)
names = ["Form only (8 feats)", "+ venue, rest, H2H (16)", "+ Elo (20, full)"]
vals = [r["log_loss"] for r in abl]
bars = ax.barh(names[::-1], vals[::-1], color=BLUE, height=0.58, zorder=3,
               edgecolor=SURFACE, linewidth=2)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.0015, b.get_y() + b.get_height() / 2, f"{v:.3f}",
            va="center", color=TEXT2, fontsize=9)
ax.set_xlim(0.98, 1.035)
style(ax)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Log loss on validation (LR; lower is better)", color=TEXT2)
ax.set_title("Feature ablation — Elo carries the largest share of the signal",
             color=TEXT, fontsize=11, loc="left")
fig.tight_layout()
fig.savefig("../outputs/fig_feature_ablation.png", facecolor=SURFACE)

# ---------------------------------------------------------------- fig 3
# Calibration on the held-out test season
cal = pd.read_csv("../outputs/calibration_test.csv")
fig, ax = plt.subplots(figsize=(6.4, 5), dpi=150)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", zorder=1)
for name, color, label in [("lr", BLUE, "Final model (LR)"),
                           ("market", ORANGE, "Betting market")]:
    sub = cal[cal.model == name].sort_values("p_mean")
    ax.plot(sub.p_mean, sub.freq, color=color, lw=2, marker="o", ms=5,
            zorder=3, label=label)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Predicted home-win probability", color=TEXT2)
ax.set_ylabel("Observed home-win frequency", color=TEXT2)
ax.set_title("Calibration on the held-out 2015/16 test season",
             color=TEXT, fontsize=11, loc="left")
ax.tick_params(colors=TEXT2)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(AXIS)
ax.grid(color=GRID, lw=0.7, zorder=0)
ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT2)
fig.tight_layout()
fig.savefig("../outputs/fig_calibration_test.png", facecolor=SURFACE)

print("wrote fig_model_comparison.png, fig_feature_ablation.png, "
      "fig_calibration_test.png")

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


# ---------------------------------------------------------------- fig 1
# Model comparison on validation (best variant of each family) + market
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
fig.patch.set_facecolor(SURFACE)
names = ["Market consensus*", "Logistic regression", "MLP (32)",
         "XGBoost (d=3)", "Class prior"]
vals = [0.9684, 0.9928, 0.9967, 1.0114, 1.0688]
colors = [ORANGE, BLUE, BLUE, BLUE, GRAY]
bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.62,
               zorder=3, edgecolor=SURFACE, linewidth=2)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}",
            va="center", color=TEXT2, fontsize=9)
ax.set_xlim(0.94, 1.09)
style(ax)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Log loss on validation season 2014/15 (lower is better)",
              color=TEXT2)
ax.set_title("Model comparison — simple beats complex on pre-match features",
             color=TEXT, fontsize=11, loc="left")
ax.text(0.94, -0.32, "*market scored on its odds-covered subset",
        transform=ax.get_yaxis_transform(), color=TEXT2, fontsize=8)
fig.tight_layout()
fig.savefig("../outputs/fig_model_comparison.png", facecolor=SURFACE)

# ---------------------------------------------------------------- fig 2
# Feature-set ablation (LR)
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
fig.patch.set_facecolor(SURFACE)
names = ["Form only (8 feats)", "+ venue, rest, H2H (16)", "+ Elo (20, full)"]
vals = [1.0263, 1.0103, 0.9929]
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

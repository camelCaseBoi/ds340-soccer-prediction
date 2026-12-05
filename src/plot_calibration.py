# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""Calibration (reliability) plot of the home-win probability on the 2014/15
validation season: logistic regression vs the betting market.

Reads calibration_val.csv written by train_baseline.py.
Usage: python plot_calibration.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
BLUE = "#2a78d6"    # logistic regression
ORANGE = "#eb6834"  # betting market

df = pd.read_csv("../outputs/calibration_val.csv")

fig, ax = plt.subplots(figsize=(7, 5.4), dpi=150)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

# perfect-calibration diagonal (reference, recessive)
ax.plot([0, 1], [0, 1], color="#c9c8c4", lw=1, ls="--", zorder=1)

for name, color, label in [("lr", BLUE, "Logistic regression"),
                           ("market", ORANGE, "Betting market (consensus)")]:
    sub = df[df.model == name].sort_values("p_mean")
    ax.plot(sub.p_mean, sub.freq, color=color, lw=2, zorder=3,
            marker="o", ms=5, label=label)
    # direct label at the right end of each line
    end = sub.iloc[-1]
    ax.annotate(label, (end.p_mean, end.freq), xytext=(6, -2),
                textcoords="offset points", color=color, fontsize=9,
                fontweight="bold", ha="left", va="center")

ax.set_xlim(0, 1.12)
ax.set_ylim(0, 1)
ax.set_xlabel("Predicted home-win probability", color=TEXT2)
ax.set_ylabel("Observed home-win frequency", color=TEXT2)
ax.set_title("Calibration of home-win probabilities — validation season 2014/15",
             color=TEXT, fontsize=11, loc="left")
ax.tick_params(colors=TEXT2)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#c9c8c4")
ax.grid(color="#eceae6", lw=0.7, zorder=0)
ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT2)

fig.tight_layout()
fig.savefig("../outputs/calibration_val.png", facecolor=SURFACE)
print("wrote ../outputs/calibration_val.png")

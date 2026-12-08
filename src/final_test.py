# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - THE single held-out evaluation on the 2015/16 test season.

Config was frozen from validation results (run_experiments.py):
  multinomial logistic regression, C=0.1, window-10 features, uncalibrated
  (calibration did not improve LR on validation).
Model is retrained on train+val (2008/09-2014/15), then evaluated ONCE on
2015/16 alongside the naive baselines and the bookmaker market.

Usage: python final_test.py
"""
import json

import numpy as np
import pandas as pd

from train_baseline import CLASSES, metrics
from run_experiments import lr_pipe, ALL_FEATS

df = pd.read_csv("../outputs/features_w10.csv", parse_dates=["date"])
fit = df[df.split.isin(["train", "val"])]
test = df[df.split == "test"]
y_fit, y_te = fit["outcome"].values, test["outcome"].values
print(f"fit on {len(fit)} matches (2008/09-2014/15), test on {len(test)} (2015/16)")

model = lr_pipe(C=0.1)
model.fit(fit[ALL_FEATS], y_fit)
order = [list(model.classes_).index(c) for c in CLASSES]
p_lr = model.predict_proba(test[ALL_FEATS])[:, order]

# naive baselines
p_home = np.tile([1 - 2e-6, 1e-6, 1e-6], (len(test), 1))
prior = np.array([(y_fit == c).mean() for c in CLASSES])
p_prior = np.tile(prior, (len(test), 1))

# market on the odds subset
has_mkt = test[["market_pH", "market_pD", "market_pA"]].notna().all(axis=1).values
p_mkt = test.loc[has_mkt, ["market_pH", "market_pD", "market_pA"]].values

rows = [
    metrics("always_home", y_te, p_home),
    metrics("class_prior", y_te, p_prior),
    metrics("final LR (C=0.1, w10)", y_te, p_lr),
    metrics("final LR [odds subset]", y_te[has_mkt], p_lr[has_mkt]),
    metrics("market consensus [odds subset]", y_te[has_mkt], p_mkt),
]
out = pd.DataFrame(rows)
print("\n=== HELD-OUT TEST: season 2015/16 (evaluated once) ===")
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
with open("../outputs/final_test.json", "w") as f:
    json.dump(rows, f, indent=2)

# calibration data on test for the paper figure
rows_cal = []
for name, probs, yy in [("lr", p_lr[has_mkt], y_te[has_mkt]),
                        ("market", p_mkt, y_te[has_mkt])]:
    ph = probs[:, 0]
    hit = (yy == "H").astype(float)
    bins = np.clip((ph * 10).astype(int), 0, 9)
    for b in range(10):
        sel = bins == b
        if sel.sum() > 0:
            rows_cal.append({"model": name, "p_mean": float(ph[sel].mean()),
                             "freq": float(hit[sel].mean()), "n": int(sel.sum())})
pd.DataFrame(rows_cal).to_csv("../outputs/calibration_test.csv", index=False)
print("\nwrote final_test.json, calibration_test.csv")

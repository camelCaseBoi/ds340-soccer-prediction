# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - Nov 17 milestone: multinomial logistic regression baseline.

Trains on 2008/09-2013/14, evaluates on the 2014/15 validation season, and
compares against (a) an always-predict-home-win baseline, (b) the class-prior
baseline (for log loss / Brier, since a deterministic always-home predictor
has unbounded log loss), and (c) the bookmaker market (consensus implied
probabilities) and Bet365 alone.

The 2015/16 test season is NOT touched here - it stays held out for the
final evaluation in December.

Usage: python train_baseline.py <features.csv>
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["H", "D", "A"]

FEATURES = [
    "elo_home", "elo_away", "elo_diff", "elo_expected_home",
    "form_ppg_home", "form_gf_home", "form_ga_home", "form_shots_home",
    "form_ppg_away", "form_gf_away", "form_ga_away", "form_shots_away",
    "venue_ppg_home", "venue_ppg_away",
    "rest_home", "rest_away",
    "h2h_ppg_home", "h2h_n",
    "n_played_home", "n_played_away",
]


def one_hot(y):
    return np.column_stack([(y == c).astype(float) for c in CLASSES])


def brier(y, p):
    """Multiclass Brier score: mean over matches of sum_k (p_k - y_k)^2."""
    return float(np.mean(np.sum((p - one_hot(y)) ** 2, axis=1)))


def xent(y, p):
    """Multiclass log loss, with columns of p in CLASSES order.

    Computed directly (rather than sklearn.metrics.log_loss) so the column
    order ["H","D","A"] can never be silently re-sorted alphabetically.
    """
    p = np.clip(p, 1e-15, 1.0)
    p_true = np.sum(p * one_hot(y), axis=1)
    return float(-np.mean(np.log(p_true)))


def metrics(name, y, p):
    pred = np.array(CLASSES)[np.argmax(p, axis=1)]
    return {
        "model": name,
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": xent(y, p),
        "brier": brier(y, p),
    }


def main(path):
    df = pd.read_csv(path, parse_dates=["date"])
    train = df[df.split == "train"]
    val = df[df.split == "val"]

    X_tr, y_tr = train[FEATURES], train["outcome"].values
    X_va, y_va = val[FEATURES], val["outcome"].values

    # ------------------------------------------------ logistic regression
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, C=1.0)),
    ])
    pipe.fit(X_tr, y_tr)
    order = [list(pipe.classes_).index(c) for c in CLASSES]
    p_lr_va = pipe.predict_proba(X_va)[:, order]

    # ------------------------------------------------ naive baselines
    # (a) always predict home win, as a probability vector (1,0,0)
    p_home = np.tile([1.0, 0.0, 0.0], (len(val), 1))
    # clipped so log loss is finite; report accuracy from the argmax anyway
    p_home_cl = np.clip(p_home, 1e-6, 1 - 1e-6)
    p_home_cl = p_home_cl / p_home_cl.sum(1, keepdims=True)
    # (b) class prior from the training seasons
    prior = np.array([(y_tr == c).mean() for c in CLASSES])
    p_prior = np.tile(prior, (len(val), 1))

    # ------------------------------------------------ the betting market
    has_mkt = val[["market_pH", "market_pD", "market_pA"]].notna().all(axis=1).values
    p_mkt = val.loc[has_mkt, ["market_pH", "market_pD", "market_pA"]].values
    p_b365 = val.loc[has_mkt, ["b365_pH", "b365_pD", "b365_pA"]].values
    b365_ok = ~np.isnan(p_b365).any(1)

    results = [
        metrics("always_home", y_va, p_home_cl),
        metrics("class_prior (train)", y_va, p_prior),
        metrics("logistic_regression", y_va, p_lr_va),
        # odds subset: everyone evaluated on the SAME matches for fairness
        metrics("always_home [odds subset]", y_va[has_mkt], p_home_cl[has_mkt]),
        metrics("logistic_regression [odds subset]", y_va[has_mkt],
                p_lr_va[has_mkt]),
        metrics("market_consensus [odds subset]", y_va[has_mkt], p_mkt),
        metrics("bet365 [odds subset]", y_va[has_mkt][b365_ok],
                p_b365[b365_ok]),
    ]

    out = pd.DataFrame(results)
    print("\n=== Validation season 2014/15 ===")
    print(out.to_string(index=False,
                        float_format=lambda x: f"{x:.4f}"))

    with open("../outputs/metrics_val.json", "w") as f:
        json.dump(results, f, indent=2)

    # ------------------------------------------------ coefficients
    lr = pipe.named_steps["lr"]
    coefs = pd.DataFrame(lr.coef_[ [list(pipe.classes_).index(c) for c in CLASSES] ],
                         index=CLASSES, columns=FEATURES).T
    coefs["abs_max"] = coefs.abs().max(axis=1)
    coefs = coefs.sort_values("abs_max", ascending=False).drop(columns="abs_max")
    print("\nTop LR coefficients (standardised features):")
    print(coefs.head(8).to_string(float_format=lambda x: f"{x:+.3f}"))

    # ------------------------------------------------ calibration data
    # reliability of the home-win probability, 10 equal-width bins
    rows = []
    for name, probs, yy in [("lr", p_lr_va[has_mkt], y_va[has_mkt]),
                            ("market", p_mkt, y_va[has_mkt])]:
        ph = probs[:, 0]
        hit = (yy == "H").astype(float)
        bins = np.clip((ph * 10).astype(int), 0, 9)
        for b in range(10):
            sel = bins == b
            if sel.sum() > 0:
                rows.append({"model": name, "bin_mid": b / 10 + 0.05,
                             "p_mean": float(ph[sel].mean()),
                             "freq": float(hit[sel].mean()),
                             "n": int(sel.sum())})
    pd.DataFrame(rows).to_csv("../outputs/calibration_val.csv", index=False)
    print("\nSaved metrics_val.json and calibration_val.csv")
    print("NOTE: the 2015/16 test season remains held out.")

    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../outputs/features.csv")

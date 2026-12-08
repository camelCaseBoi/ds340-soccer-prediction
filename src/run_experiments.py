# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - roadmap experiments (Nov 18-30 phase, per proposal).

All model selection happens on the 2014/15 validation season. The 2015/16
test season is NOT used here (see final_test.py for the single held-out run).

Experiments:
1. Model comparison: logistic regression vs XGBoost vs MLP (small grids)
2. Probability calibration of the best model: Platt (sigmoid) vs isotonic,
   calibrators fitted with 3-fold CV on the training seasons only
3. Feature-set ablation: form-only vs +context (venue/rest/h2h) vs +Elo (all)
4. Rolling-window ablation: N = 3 / 5 / 10 (separate feature builds)

Usage: python run_experiments.py
Writes ../outputs/experiments.json and prints summary tables.
"""
import json

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from train_baseline import CLASSES, FEATURES, brier, metrics, one_hot, xent

RNG = 340

FORM_ONLY = ["form_ppg_home", "form_gf_home", "form_ga_home", "form_shots_home",
             "form_ppg_away", "form_gf_away", "form_ga_away", "form_shots_away"]
CONTEXT = FORM_ONLY + ["venue_ppg_home", "venue_ppg_away", "rest_home",
                       "rest_away", "h2h_ppg_home", "h2h_n",
                       "n_played_home", "n_played_away"]
ALL_FEATS = FEATURES  # CONTEXT + Elo block


def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    tr, va = df[df.split == "train"], df[df.split == "val"]
    return df, tr, va


def lr_pipe(C=1.0):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, C=C))])


def mlp_pipe(hidden=(64, 32), alpha=1e-3):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
                                           max_iter=400, early_stopping=True,
                                           random_state=RNG))])


def xgb(**kw):
    kw.setdefault("n_estimators", 400)
    kw.setdefault("learning_rate", 0.05)
    kw.setdefault("max_depth", 4)
    return XGBClassifier(objective="multi:softprob", num_class=3,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric="mlogloss", random_state=RNG,
                         n_jobs=4, **kw)


def eval_on(model, X_tr, y_tr, X_va, y_va, name, feats=None):
    """Fit on train, return metrics dict on validation (columns H,D,A)."""
    y_tr_enc = pd.Categorical(y_tr, categories=CLASSES).codes
    if isinstance(model, (XGBClassifier, CalibratedClassifierCV)):
        model.fit(X_tr, y_tr_enc)
        p = model.predict_proba(X_va)          # columns already 0,1,2 = H,D,A
    else:
        model.fit(X_tr, y_tr)
        order = [list(model.classes_).index(c) for c in CLASSES]
        p = model.predict_proba(X_va)[:, order]
    m = metrics(name, y_va, p)
    if feats is not None:
        m["n_features"] = len(feats)
    return m, p


def main():
    df, tr, va = load("../outputs/features.csv")
    y_tr, y_va = tr["outcome"].values, va["outcome"].values
    results = {}

    # ---------------- 1. model comparison (small grids, tuned on val) ----
    rows = []
    for C in [0.1, 1.0, 10.0]:
        m, _ = eval_on(lr_pipe(C), tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                       f"LR C={C}")
        rows.append(m)
    for md, ne, lr_ in [(3, 400, 0.05), (4, 400, 0.05), (5, 300, 0.05),
                        (4, 600, 0.03)]:
        m, _ = eval_on(xgb(max_depth=md, n_estimators=ne, learning_rate=lr_),
                       tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                       f"XGB depth={md} trees={ne} lr={lr_}")
        rows.append(m)
    for hidden, alpha in [((32,), 1e-3), ((64, 32), 1e-3), ((64, 32), 1e-2)]:
        m, _ = eval_on(mlp_pipe(hidden, alpha), tr[ALL_FEATS], y_tr,
                       va[ALL_FEATS], y_va, f"MLP {hidden} a={alpha}")
        rows.append(m)
    results["model_grid"] = rows
    grid = pd.DataFrame(rows).sort_values("log_loss")
    print("\n=== Model grid (validation 2014/15) ===")
    print(grid.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_name = grid.iloc[0]["model"]
    print(f"\nBest by val log loss: {best_name}")

    # ---------------- 2. calibration of the best model -------------------
    # Calibrators fitted via 3-fold CV on TRAIN only, evaluated on val.
    best_xgb = xgb()  # depth=4, trees=400, lr=0.05 default
    base_lr = lr_pipe(1.0)
    cal_rows = []
    for label, base in [("XGB", best_xgb), ("LR", base_lr)]:
        m, _ = eval_on(base.__class__(**base.get_params()) if label == "XGB"
                       else lr_pipe(1.0),
                       tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                       f"{label} uncalibrated")
        cal_rows.append(m)
        for method in ["sigmoid", "isotonic"]:
            cc = CalibratedClassifierCV(
                xgb() if label == "XGB" else lr_pipe(1.0),
                method=method, cv=3)
            m, _ = eval_on(cc, tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                           f"{label} + {method}")
            cal_rows.append(m)
    results["calibration"] = cal_rows
    print("\n=== Calibration (validation) ===")
    print(pd.DataFrame(cal_rows).to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}"))

    # ---------------- 3. feature-set ablation ----------------------------
    abl_rows = []
    for fname, feats in [("form only", FORM_ONLY),
                         ("+ venue/rest/h2h", CONTEXT),
                         ("+ Elo (all)", ALL_FEATS)]:
        for label, mk in [("LR", lambda: lr_pipe(1.0)), ("XGB", xgb)]:
            m, _ = eval_on(mk() if label == "LR" else xgb(),
                           tr[feats], y_tr, va[feats], y_va,
                           f"{label}: {fname}", feats)
            abl_rows.append(m)
    results["feature_ablation"] = abl_rows
    print("\n=== Feature-set ablation (validation) ===")
    print(pd.DataFrame(abl_rows).to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}"))

    # ---------------- 4. window ablation ---------------------------------
    win_rows = []
    for w, path in [(3, "../outputs/features_w3.csv"),
                    (5, "../outputs/features.csv"),
                    (10, "../outputs/features_w10.csv")]:
        dfw, trw, vaw = load(path)
        m, _ = eval_on(lr_pipe(1.0), trw[ALL_FEATS], trw["outcome"].values,
                       vaw[ALL_FEATS], vaw["outcome"].values, f"LR window={w}")
        win_rows.append(m)
    results["window_ablation"] = win_rows
    print("\n=== Rolling-window ablation (validation, LR) ===")
    print(pd.DataFrame(win_rows).to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}"))

    with open("../outputs/experiments.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote ../outputs/experiments.json")


if __name__ == "__main__":
    main()

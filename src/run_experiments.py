# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - roadmap experiments (Nov 18-30 phase, per proposal).

All model selection happens on the 2014/15 validation season. The 2015/16
test season is NOT used here (see final_test.py for the single held-out run).

Experiments:
1. Model comparison: logistic regression vs XGBoost vs MLP (small grids).
   Every row records metrics on the full validation season AND on its
   odds-covered subset, so model-vs-market comparisons use matching rows.
2. Probability calibration (Platt vs isotonic) of the best LR and the best
   XGBoost configuration from the grid. Chronology is preserved: the base
   model is fitted on seasons 2008/09-2012/13 and the calibrator on the
   LAST training season, 2013/14 (a forward holdout), so the calibrator
   never sees data from before its base model's training period ended.
3. Feature-set ablation: form-only vs +context (venue/rest/h2h) vs +Elo (all)
4. Rolling-window ablation: N = 3 / 5 / 10 (separate feature builds)

Usage: python run_experiments.py
Writes ../outputs/experiments.json and prints summary tables.
"""
import json

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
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


def enc(y):
    return pd.Categorical(y, categories=CLASSES).codes


def main():
    df, tr, va = load("../outputs/features.csv")
    y_tr, y_va = tr["outcome"].values, va["outcome"].values
    results = {}

    # odds-covered subset of validation: the SAME rows for every model and
    # for the market, so comparisons are apples to apples
    has_mkt = va[["market_pH", "market_pD", "market_pA"]].notna().all(axis=1).values
    p_mkt = va.loc[has_mkt, ["market_pH", "market_pD", "market_pA"]].values

    def with_subset(m, p):
        """Attach odds-subset metrics to a row (same matches as the market)."""
        sub = metrics(m["model"], y_va[has_mkt], p[has_mkt])
        m["accuracy_odds"] = sub["accuracy"]
        m["log_loss_odds"] = sub["log_loss"]
        m["brier_odds"] = sub["brier"]
        m["n_odds"] = sub["n"]
        return m

    # ---------------- 1. model comparison (small grids, tuned on val) ----
    rows = []
    for C in [0.1, 1.0, 10.0]:
        m, p = eval_on(lr_pipe(C), tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                       f"LR C={C}")
        rows.append(with_subset(m, p))
    for md, ne, lr_ in [(2, 200, 0.10), (2, 300, 0.05), (3, 200, 0.10),
                        (3, 400, 0.05), (4, 400, 0.05), (5, 300, 0.05),
                        (4, 600, 0.03)]:
        m, p = eval_on(xgb(max_depth=md, n_estimators=ne, learning_rate=lr_),
                       tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                       f"XGB depth={md} trees={ne} lr={lr_}")
        rows.append(with_subset(m, p))
    for hidden, alpha in [((32,), 1e-3), ((64, 32), 1e-3), ((64, 32), 1e-2)]:
        m, p = eval_on(mlp_pipe(hidden, alpha), tr[ALL_FEATS], y_tr,
                       va[ALL_FEATS], y_va, f"MLP {hidden} a={alpha}")
        rows.append(with_subset(m, p))
    # class-prior and market reference rows on the same subset
    prior = np.array([(y_tr == c).mean() for c in CLASSES])
    rows.append(with_subset(
        metrics("class_prior", y_va, np.tile(prior, (len(va), 1))),
        np.tile(prior, (len(va), 1))))
    mkt_row = metrics("market_consensus", y_va[has_mkt], p_mkt)
    mkt_row.update({"accuracy_odds": mkt_row["accuracy"],
                    "log_loss_odds": mkt_row["log_loss"],
                    "brier_odds": mkt_row["brier"], "n_odds": mkt_row["n"],
                    "accuracy": None, "log_loss": None, "brier": None,
                    "n": None})  # market exists only on the odds subset
    rows.append(mkt_row)
    results["model_grid"] = rows
    grid = pd.DataFrame(rows).sort_values("log_loss_odds")
    print("\n=== Model grid (validation 2014/15; *_odds = odds subset) ===")
    print(grid.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------------- 2. calibration, chronology preserved ----------------
    # Base model: seasons 2008/09-2012/13. Calibrator: 2013/14, the last
    # training season (forward holdout). Evaluated on val 2014/15.
    # Calibrated models are the grid winners: LR C=0.1 and XGB depth=3.
    cal_fit = tr[tr.season != "2013/2014"]
    cal_hold = tr[tr.season == "2013/2014"]
    assert cal_fit["date"].max() < cal_hold["date"].min()
    y_cf, y_ch = cal_fit["outcome"].values, cal_hold["outcome"].values
    print(f"\ncalibration: base fit n={len(cal_fit)}, "
          f"forward holdout 2013/14 n={len(cal_hold)}")

    cal_rows = []
    # Like-for-like: the calibrated models' base is fitted on the REDUCED
    # train (2008/09-2012/13), so the fair uncalibrated comparator is the
    # same base model used raw. The full-train uncalibrated row is also
    # reported, as the deployment alternative.
    best_md = min((r for r in rows if r["model"].startswith("XGB")),
                  key=lambda r: r["log_loss"])["model"]
    import re as _re
    _m = _re.search(r"depth=(\d+) trees=(\d+) lr=([\d.]+)", best_md)
    BD, BT, BL = int(_m.group(1)), int(_m.group(2)), float(_m.group(3))
    print(f"calibrating grid-best XGB: depth={BD} trees={BT} lr={BL}")

    # --- XGB, grid-best config
    m, _ = eval_on(xgb(max_depth=BD, n_estimators=BT, learning_rate=BL),
                   tr[ALL_FEATS], y_tr, va[ALL_FEATS],
                   y_va, "XGB best uncalibrated (full train)")
    cal_rows.append(m)
    xgb_base = xgb(max_depth=BD, n_estimators=BT, learning_rate=BL)
    xgb_base.fit(cal_fit[ALL_FEATS], enc(y_cf))
    p_base = xgb_base.predict_proba(va[ALL_FEATS])
    cal_rows.append(metrics("XGB best uncalibrated (reduced train, "
                            "like-for-like base)", y_va, p_base))
    for method in ["sigmoid", "isotonic"]:
        cc = CalibratedClassifierCV(FrozenEstimator(xgb_base), method=method)
        cc.fit(cal_hold[ALL_FEATS], enc(y_ch))
        p = cc.predict_proba(va[ALL_FEATS])      # classes 0,1,2 = H,D,A
        cal_rows.append(metrics(f"XGB best + {method} (fwd holdout)", y_va, p))
    # --- LR, best grid config (C=0.1)
    m, _ = eval_on(lr_pipe(0.1), tr[ALL_FEATS], y_tr, va[ALL_FEATS], y_va,
                   "LR C=0.1 uncalibrated (full train)")
    cal_rows.append(m)
    lr_base = lr_pipe(0.1)
    lr_base.fit(cal_fit[ALL_FEATS], y_cf)
    order_b = [list(lr_base.classes_).index(c) for c in CLASSES]
    cal_rows.append(metrics("LR C=0.1 uncalibrated (reduced train, "
                            "like-for-like base)", y_va,
                            lr_base.predict_proba(va[ALL_FEATS])[:, order_b]))
    for method in ["sigmoid", "isotonic"]:
        cc = CalibratedClassifierCV(FrozenEstimator(lr_base), method=method)
        cc.fit(cal_hold[ALL_FEATS], y_ch)
        order = [list(cc.classes_).index(c) for c in CLASSES]
        p = cc.predict_proba(va[ALL_FEATS])[:, order]
        cal_rows.append(metrics(f"LR C=0.1 + {method} (fwd holdout)", y_va, p))
    results["calibration"] = cal_rows
    print("\n=== Calibration (validation; chronological forward holdout) ===")
    print(pd.DataFrame(cal_rows).to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}"))

    # ---------------- 3. feature-set ablation ----------------------------
    abl_rows = []
    for fname, feats in [("form only", FORM_ONLY),
                         ("+ venue/rest/h2h", CONTEXT),
                         ("+ Elo (all)", ALL_FEATS)]:
        for label in ["LR", "XGB"]:
            # XGB uses its grid-best config, not a default
            model = lr_pipe(1.0) if label == "LR" else \
                xgb(max_depth=BD, n_estimators=BT, learning_rate=BL)
            m, _ = eval_on(model, tr[feats], y_tr, va[feats], y_va,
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

    # ---------------- 5. final-combo check on validation ------------------
    # The final model combines the best C (0.1) with the best window (10).
    # The combination itself is verified on validation before being frozen.
    dfw, trw, vaw = load("../outputs/features_w10.csv")
    combo_rows = []
    for C in [0.1, 1.0]:
        m, _ = eval_on(lr_pipe(C), trw[ALL_FEATS], trw["outcome"].values,
                       vaw[ALL_FEATS], vaw["outcome"].values,
                       f"LR C={C} window=10")
        combo_rows.append(m)
    results["final_combo_check"] = combo_rows
    print("\n=== Final-combo check (validation, window-10 features) ===")
    print(pd.DataFrame(combo_rows).to_string(index=False,
                                             float_format=lambda x: f"{x:.4f}"))

    with open("../outputs/experiments.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote ../outputs/experiments.json")


if __name__ == "__main__":
    main()

# DS340 Final Project — Predicting Soccer Match Outcomes vs. the Betting Market

Nehal Ramlukan and Omar Ettaleb

Code and outputs for the **Nov 17 milestone**: cleaned, leakage-free feature
dataset + working logistic regression baseline, evaluated against an
always-predict-home-win baseline and against bookmaker odds.

## Data

[European Soccer Database (Kaggle)](https://www.kaggle.com/datasets/hugomathien/soccer) —
25,979 matches, 11 European leagues, seasons 2008/09–2015/16, delivered as
`database.sqlite` (~313 MB, not committed). Download it from Kaggle and place it
at `data/database.sqlite`.

## How to run

```bash
pip install -r requirements.txt          # pinned, tested versions (incl. xgboost)
cd src

# 1. sanity checks + split sizes
python explore.py ../data/database.sqlite

# 2. feature builds (window 5 default, plus the 3- and 10-match ablation builds)
python build_features.py ../data/database.sqlite ../outputs/features.csv
N_FORM=3  python build_features.py ../data/database.sqlite ../outputs/features_w3.csv
N_FORM=10 python build_features.py ../data/database.sqlite ../outputs/features_w10.csv

# 3. baseline, experiment suite, final held-out test, figures
python train_baseline.py  ../outputs/features.csv
python run_experiments.py
python final_test.py
python plot_calibration.py
python paper_figures.py
```

Note: `outputs/features.csv.zip` in this repo is the pre-built window-5 feature
dataset (zipped to fit GitHub). Either `unzip outputs/features.csv.zip -d outputs/`
or regenerate it with step 2 above — the two are identical.

## What each file does

| File | Purpose |
|---|---|
| `src/explore.py` | Schema overview, chronological split definition, odds coverage |
| `src/odds.py` | Decimal odds → implied probabilities, overround removed (basic normalisation); per-book + market consensus |
| `src/elo.py` | Our own soccer Elo: start 1500, K=20, +80 Elo home advantage, log2(1+GD) margin multiplier (Hvattum & Arntzen-style) |
| `src/build_features.py` | Single chronological pass over all matches. State is read **before** each match and updated after, so no feature can see its own match or the future. Built-in leakage audits (asserts) run on every build |
| `src/train_baseline.py` | Multinomial LR (impute → scale → LR). Reports accuracy / log loss / Brier on the 2014/15 validation season vs naive baselines and the market. 2015/16 stays held out |
| `src/plot_calibration.py` | Reliability curve of home-win probability, LR vs market |
| `outputs/features.csv` | The milestone feature dataset: one row per match, 57 columns |
| `outputs/metrics_val.json` | The milestone numbers |

## Chronological splits (per proposal)

| Split | Seasons | Matches | Dates |
|---|---|---|---|
| train | 2008/09–2013/14 | 19,328 | 2008-07-18 → 2014-05-18 |
| validation | 2014/15 | 3,325 | 2014-07-18 → 2015-05-31 |
| test (held out) | 2015/16 | 3,326 | 2015-07-17 → 2016-05-25 |

## Features (all strictly pre-match)

- **Elo**: home/away pre-match rating, difference, Elo expected home score
- **Rolling form (last 5, any venue)**: points per game, goals for/against per game, shots per game (where match-event data exists — ~55% of matches, the big-5 leagues)
- **Venue form**: home team's PPG over last 5 *home* matches; away team's PPG over last 5 *away* matches
- **Rest days** since previous match (capped at 30)
- **Head-to-head**: home team's PPG over last 5 meetings with this opponent
- **Experience**: matches played so far (burn-in indicator)

## Final results

**Final model** (frozen on validation): multinomial logistic regression, C=0.1, window-10 features, uncalibrated. **Held-out test season 2015/16, evaluated once** (odds subset, n=2,906): accuracy 0.509, log loss 0.994 vs market consensus 0.519 / 0.978 — the model closes ~83% of the log-loss gap between the class-prior floor and the market.

Experiments (see `src/run_experiments.py`, results in `outputs/experiments.json`):
- **Model grid**: LR beat MLP and XGBoost at every setting tried (val log loss 0.993 vs 0.997 vs 1.011)
- **Calibration**: isotonic helps XGBoost (1.024→1.009), not the already-calibrated LR
- **Feature ablation**: form-only 1.026 → +venue/rest/h2h 1.010 → +Elo 0.993
- **Window ablation**: N=3/5/10 → 0.9933/0.9929/0.9915 (N=10 chosen)

## Milestone results — validation season 2014/15

| Model | n | Accuracy | Log loss | Brier |
|---|---|---|---|---|
| Always home win | 3,325 | 0.449 | — (unbounded) | 1.101 |
| Class prior (train) | 3,325 | 0.449 | 1.069 | 0.646 |
| **Logistic regression** | 3,325 | **0.516** | **0.993** | **0.592** |
| Logistic regression *(odds subset)* | 2,904 | 0.522 | 0.986 | 0.587 |
| Market consensus *(odds subset)* | 2,904 | 0.531 | 0.968 | 0.576 |
| Bet365 *(odds subset)* | 2,904 | 0.531 | 0.968 | 0.576 |

*Odds subset* = the 2,904 validation matches (87%) with bookmaker odds; model
and market are compared on the same matches.

**Takeaway:** the baseline clearly beats naive prediction (+6.7 pts accuracy,
−0.08 log loss vs class prior) and sits ~0.018 log loss behind the market —
public statistics close most, but not all, of the gap. Elo features carry the
most weight. Next (Nov 18–30): XGBoost, MLP, calibration, ablations.

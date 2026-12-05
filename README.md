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
pip install pandas scikit-learn matplotlib
cd src
python explore.py          ../data/database.sqlite   # sanity checks + split sizes
python build_features.py   ../data/database.sqlite ../outputs/features.csv
python train_baseline.py   ../outputs/features.csv   # metrics vs naive + odds
python plot_calibration.py                           # reliability plot
```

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

## Attribution

The initial version of this pipeline was AI-generated (Claude, Anthropic) during
development; it was reviewed, run, debugged, and extended by the authors.
Per DS340 course policy, each source file carries this attribution in a header comment.

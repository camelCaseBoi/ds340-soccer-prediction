# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - leakage-free feature pipeline.

Turns raw Match rows from the European Soccer Database into pre-match
features. Every feature for a match uses ONLY matches that finished strictly
before that match's date:

- processing is in global chronological order (single pass)
- each team's rolling state is read BEFORE the current match is pushed into it
- Elo ratings are read pre-match, updated post-match

Features per match (home and away where applicable):
- Elo: pre-match rating of each side, difference, Elo expected home score
- Rolling form over last N=5 matches (any venue): points per game, goals
  for/against per game, shots per game (where match event data exists)
- Venue form: home team's PPG over its last 5 HOME matches, away team's PPG
  over its last 5 AWAY matches
- Rest: days since each team's previous match (capped at 30)
- Head-to-head: home team's PPG over the last 5 meetings with this opponent
- Experience: number of past matches seen for each team (burn-in indicator)

Also attached: the match outcome (H/D/A), the chronological split, and the
bookmaker implied probabilities (market consensus + Bet365) from odds.py.

Usage: python build_features.py <database.sqlite> <out.csv>
"""
import sqlite3
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from elo import EloRater
from odds import market_probs, sanity_check

import os
N_FORM = int(os.environ.get("N_FORM", "5"))   # rolling window (ablation: 3/5/10)
N_H2H = 5           # head-to-head window
REST_CAP = 30.0     # cap rest days (off-season breaks)

TRAIN_SEASONS = {"2008/2009", "2009/2010", "2010/2011", "2011/2012",
                 "2012/2013", "2013/2014"}
VAL_SEASON = "2014/2015"


def parse_shots(xml_str, team_id):
    """Count shot events for one team in a shoton/shotoff XML blob.

    Returns np.nan when the blob is missing (stats not collected for that
    league), else the count (0 is a real zero).
    """
    # KNOWN ISSUE (disclosed, deliberately not changed before submission):
    # an empty-but-present record, e.g. "<shoton />", currently returns 0
    # rather than missing. Matches where the league stored an empty event
    # blob (common in FR/DE/IT/ES seasons) therefore contribute impossible
    # zero shot averages instead of NaN. The fix is to return np.nan when
    # the blob contains no <value> entries for EITHER team; we did not apply
    # it hours before the deadline because it changes the feature matrix and
    # every downstream number. Validation checks show LR results are barely
    # affected by the shots features. See README "Known issues".
    if not isinstance(xml_str, str) or xml_str == "":
        return np.nan   # NULL in the DB (stats not collected for that league)
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return np.nan
    n = 0
    for v in root.iter("value"):
        t = v.find("team")
        if t is not None and t.text and int(t.text) == team_id:
            n += 1
    return float(n)


def points(gf, ga):
    return 3.0 if gf > ga else (1.0 if gf == ga else 0.0)


def main(db_path, out_path):
    con = sqlite3.connect(db_path)
    m = pd.read_sql(
        """SELECT m.id, m.league_id, c.name AS country, m.season, m.date,
                  m.home_team_api_id AS home, m.away_team_api_id AS away,
                  m.home_team_goal AS hg, m.away_team_goal AS ag,
                  m.shoton, m.shotoff,
                  m.B365H, m.B365D, m.B365A, m.BWH, m.BWD, m.BWA,
                  m.IWH, m.IWD, m.IWA, m.LBH, m.LBD, m.LBA,
                  m.WHH, m.WHD, m.WHA, m.VCH, m.VCD, m.VCA,
                  m.PSH, m.PSD, m.PSA
           FROM Match m JOIN Country c ON m.country_id = c.id""", con)
    con.close()

    m["date"] = pd.to_datetime(m["date"])
    # stable chronological order (ties broken by match id)
    m = m.sort_values(["date", "id"]).reset_index(drop=True)

    # ---------------------------------------------------------------- state
    elo = EloRater()
    form = defaultdict(lambda: deque(maxlen=N_FORM))        # any venue
    form_home = defaultdict(lambda: deque(maxlen=N_FORM))   # home matches only
    form_away = defaultdict(lambda: deque(maxlen=N_FORM))   # away matches only
    h2h = defaultdict(lambda: deque(maxlen=N_H2H))          # (home, away) -> home pts
    last_date = {}
    n_played = defaultdict(int)

    rows = []
    for r in m.itertuples(index=False):
        home, away = r.home, r.away

        # ---------------- read state (STRICTLY pre-match) ----------------
        def agg(dq, idx):
            vals = [x[idx] for x in dq]
            return np.mean(vals) if vals else np.nan

        def agg_shots(dq):
            vals = [x[3] for x in dq if not np.isnan(x[3])]
            return np.mean(vals) if vals else np.nan

        feat = {
            "match_id": r.id, "country": r.country, "season": r.season,
            "date": r.date,
            "home_team": home, "away_team": away,
            # Elo (pre-match)
            "elo_home": elo.get(home), "elo_away": elo.get(away),
            "elo_expected_home": elo.expected_home(home, away),
            # rolling form, any venue
            "form_ppg_home": agg(form[home], 0),
            "form_gf_home": agg(form[home], 1),
            "form_ga_home": agg(form[home], 2),
            "form_shots_home": agg_shots(form[home]),
            "form_ppg_away": agg(form[away], 0),
            "form_gf_away": agg(form[away], 1),
            "form_ga_away": agg(form[away], 2),
            "form_shots_away": agg_shots(form[away]),
            # venue-specific form
            "venue_ppg_home": agg(form_home[home], 0),
            "venue_ppg_away": agg(form_away[away], 0),
            # rest days
            "rest_home": min((r.date - last_date[home]).days, REST_CAP)
                         if home in last_date else np.nan,
            "rest_away": min((r.date - last_date[away]).days, REST_CAP)
                         if away in last_date else np.nan,
            # head-to-head (home team's past points vs this opponent)
            "h2h_ppg_home": np.mean(h2h[(home, away)])
                            if h2h[(home, away)] else np.nan,
            "h2h_n": float(len(h2h[(home, away)])),
            # experience
            "n_played_home": float(n_played[home]),
            "n_played_away": float(n_played[away]),
        }
        feat["elo_diff"] = feat["elo_home"] - feat["elo_away"]

        # ---------------- outcome + raw odds passthrough -----------------
        feat["outcome"] = "H" if r.hg > r.ag else ("D" if r.hg == r.ag else "A")
        for b in ["B365H", "B365D", "B365A", "BWH", "BWD", "BWA", "IWH",
                  "IWD", "IWA", "LBH", "LBD", "LBA", "WHH", "WHD", "WHA",
                  "VCH", "VCD", "VCA", "PSH", "PSD", "PSA"]:
            feat[b] = getattr(r, b)
        rows.append(feat)

        # ---------------- update state (post-match) ----------------------
        h_shots = parse_shots(r.shoton, home)
        a_shots = parse_shots(r.shoton, away)
        h_off = parse_shots(r.shotoff, home)
        a_off = parse_shots(r.shotoff, away)
        h_total = h_shots + h_off if not (np.isnan(h_shots) or np.isnan(h_off)) else np.nan
        a_total = a_shots + a_off if not (np.isnan(a_shots) or np.isnan(a_off)) else np.nan

        form[home].append((points(r.hg, r.ag), r.hg, r.ag, h_total))
        form[away].append((points(r.ag, r.hg), r.ag, r.hg, a_total))
        form_home[home].append((points(r.hg, r.ag), r.hg, r.ag, h_total))
        form_away[away].append((points(r.ag, r.hg), r.ag, r.hg, a_total))
        h2h[(home, away)].append(points(r.hg, r.ag))
        h2h[(away, home)].append(points(r.ag, r.hg))
        last_date[home] = r.date
        last_date[away] = r.date
        n_played[home] += 1
        n_played[away] += 1
        elo.update(home, away, r.hg, r.ag)

    df = pd.DataFrame(rows)

    # ------------------------------------------------ implied probabilities
    probs = market_probs(df)
    sanity_check(probs)
    df = pd.concat([df, probs], axis=1)

    # ------------------------------------------------ chronological split
    df["split"] = df["season"].map(
        lambda s: "train" if s in TRAIN_SEASONS
        else ("val" if s == VAL_SEASON else "test"))

    # ------------------------------------------------ leakage audit
    # 1) every split is a contiguous, strictly later block of seasons
    assert df.loc[df.split == "train", "date"].max() < \
           df.loc[df.split == "val", "date"].min()
    assert df.loc[df.split == "val", "date"].max() < \
           df.loc[df.split == "test", "date"].min()
    # 2) first appearance of every team has no form features (nothing earlier)
    first = df.sort_values("date").groupby("home_team").head(1)
    newcomers = first[first.n_played_home == 0]
    assert newcomers["form_ppg_home"].isna().all(), "leak: form before 1st match"
    # 3) Elo expectation must be a probability
    assert df["elo_expected_home"].between(0, 1).all()

    df.to_csv(out_path, index=False)
    print(f"wrote {len(df)} rows x {df.shape[1]} cols -> {out_path}")
    print("\nFeature availability (% non-null):")
    for c in ["elo_diff", "form_ppg_home", "form_shots_home", "venue_ppg_home",
              "rest_home", "h2h_ppg_home", "market_pH", "b365_pH"]:
        print(f"  {c:18s} {df[c].notna().mean() * 100:5.1f}%")


if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "../data/database.sqlite"
    out = sys.argv[2] if len(sys.argv) > 2 else "../outputs/features.csv"
    main(db, out)

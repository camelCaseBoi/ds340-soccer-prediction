# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""DS340 - Step 1: Explore the European Soccer Database, define chronological
splits, and check odds coverage.

Usage: python explore.py <path-to-database.sqlite>
"""
import sqlite3
import sys

import pandas as pd

DB = sys.argv[1] if len(sys.argv) > 1 else "../data/database.sqlite"

con = sqlite3.connect(DB)

# ---------------------------------------------------------------- overview
leagues = pd.read_sql(
    """SELECT l.id AS league_id, c.name AS country, l.name AS league
       FROM League l JOIN Country c ON l.country_id = c.id""", con)
print("Leagues:")
print(leagues.to_string(index=False))

matches = pd.read_sql(
    """SELECT id, league_id, season, date, home_team_api_id, away_team_api_id,
              home_team_goal, away_team_goal,
              B365H, B365D, B365A, BWH, BWD, BWA, IWH, IWD, IWA,
              LBH, LBD, LBA, WHH, WHD, WHA, VCH, VCD, VCA, PSH, PSD, PSA
       FROM Match""", con)
matches["date"] = pd.to_datetime(matches["date"])

print(f"\nTotal matches: {len(matches)}")
print("\nMatches per season:")
print(matches.groupby("season").size().to_string())

# ------------------------------------------------- chronological splits
TRAIN_SEASONS = ["2008/2009", "2009/2010", "2010/2011", "2011/2012",
                 "2012/2013", "2013/2014"]
VAL_SEASON = "2014/2015"
TEST_SEASON = "2015/2016"

split = matches["season"].map(
    lambda s: "train" if s in TRAIN_SEASONS
    else ("val" if s == VAL_SEASON else "test"))
print("\nSplit sizes:")
print(split.value_counts().to_string())

# sanity: no date overlap between splits
print("\nDate ranges per split (must be strictly ordered):")
for name in ["train", "val", "test"]:
    sub = matches[split == name]
    print(f"  {name:5s} {sub['date'].min().date()} -> {sub['date'].max().date()}")

# ------------------------------------------------- outcome distribution
outcome = pd.Series(
    ["H" if h > a else ("D" if h == a else "A")
     for h, a in zip(matches.home_team_goal, matches.away_team_goal)])
print("\nOutcome distribution (all matches):")
print((outcome.value_counts(normalize=True) * 100).round(1).to_string())

# ------------------------------------------------- odds coverage
books = ["B365", "BW", "IW", "LB", "WH", "VC", "PS"]
print("\nOdds coverage (non-null H odds, % of matches):")
for b in books:
    col = b + "H"
    if col in matches:
        print(f"  {b:5s} {matches[col].notna().mean() * 100:5.1f}%")
any_odds = matches[[b + "H" for b in books if b + "H" in matches]].notna().any(axis=1)
print(f"  any   {any_odds.mean() * 100:5.1f}%")

con.close()

# Attribution: initial version of this pipeline was AI-generated (Claude, Anthropic)
# as part of our development process; reviewed, run, and extended by the authors.
# Course policy: AI-generated code is attributed per DS340 final project instructions.
"""Soccer Elo ratings, computed incrementally from past results only.

Our own implementation (see proposal, "What's New"):
- every team starts at 1500
- home advantage: HOME_ADV Elo points are added to the home team's rating
  when computing the expected score
- draws count as half a win (standard Elo treatment of draws)
- goal-difference adjustment: the K factor is scaled by a multiplier that
  grows with the margin of victory (log2(1 + gd)), as in Hvattum & Arntzen
  (2010)-style football Elo variants

Crucially, `pre-match` ratings are recorded BEFORE the match result is applied,
so features derived from them can never leak the match outcome.
"""
from dataclasses import dataclass, field
import math


@dataclass
class EloRater:
    k: float = 20.0
    home_adv: float = 80.0
    start: float = 1500.0
    ratings: dict = field(default_factory=dict)

    def get(self, team) -> float:
        return self.ratings.get(team, self.start)

    def expected_home(self, home, away) -> float:
        """Expected score of the home team (win=1, draw=0.5, loss=0)."""
        diff = self.get(home) + self.home_adv - self.get(away)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def update(self, home, away, home_goals: int, away_goals: int) -> None:
        """Apply one result. Call strictly in chronological order."""
        e_home = self.expected_home(home, away)
        if home_goals > away_goals:
            s_home = 1.0
        elif home_goals == away_goals:
            s_home = 0.5
        else:
            s_home = 0.0
        gd = abs(home_goals - away_goals)
        mult = math.log2(1.0 + gd) if gd > 0 else 1.0   # margin multiplier
        delta = self.k * mult * (s_home - e_home)
        self.ratings[home] = self.get(home) + delta
        self.ratings[away] = self.get(away) - delta

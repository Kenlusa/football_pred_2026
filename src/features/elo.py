"""
Multi-scale dynamic Elo rating engine (overall + attack/defense + momentum).
All ratings are emitted BEFORE updating with match outcomes (strict zero leakage).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EloEngine:
    initial_rating: float = 1500.0
    k_factor: float = 20.0
    home_advantage: float = 65.0
    mov_adjustment: bool = True
    season_regression: float = 0.20

    ratings: dict[str, float] = field(default_factory=dict)
    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    history: dict[str, deque] = field(default_factory=dict)
    last_season: dict[str, str] = field(default_factory=dict)
    league_mean: dict[str, float] = field(default_factory=dict)

    def _ensure_team(self, team: str, league: str) -> None:
        base = self.league_mean.get(league, self.initial_rating)
        if team not in self.ratings:
            self.ratings[team] = base
            self.attack[team] = 1.0
            self.defense[team] = 1.0
            self.history[team] = deque(maxlen=20)

    def _maybe_regress_season(self, team: str, league: str, season: str) -> None:
        prev = self.last_season.get(team)
        if prev is not None and prev != season and self.season_regression > 0:
            target = self.league_mean.get(league, self.initial_rating)
            self.ratings[team] = (1.0 - self.season_regression) * self.ratings[team] + self.season_regression * target
            self.attack[team] = (1.0 - self.season_regression) * self.attack[team] + self.season_regression * 1.0
            self.defense[team] = (1.0 - self.season_regression) * self.defense[team] + self.season_regression * 1.0
        self.last_season[team] = season

    def expected_score(self, home_elo: float, away_elo: float) -> float:
        diff = (home_elo + self.home_advantage) - away_elo
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def get_prematch_features(self, home: str, away: str, league: str, season: str) -> dict[str, float]:
        """Extract strictly pre-match Elo features without mutating ratings."""
        self._ensure_team(home, league)
        self._ensure_team(away, league)
        self._maybe_regress_season(home, league, season)
        self._maybe_regress_season(away, league, season)

        h_elo = self.ratings[home]
        a_elo = self.ratings[away]
        h_att, h_def = self.attack[home], self.defense[home]
        a_att, a_def = self.attack[away], self.defense[away]
        exp_h = self.expected_score(h_elo, a_elo)

        def _delta(team: str, n: int) -> float:
            hist = self.history[team]
            if len(hist) == 0:
                return 0.0
            ref = hist[-min(n, len(hist))]
            return self.ratings[team] - ref

        return {
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": (h_elo + self.home_advantage) - a_elo,
            "elo_diff_raw": h_elo - a_elo,
            "elo_expected_home": exp_h,
            "home_elo_att": h_att,
            "away_elo_att": a_att,
            "home_elo_def": h_def,
            "away_elo_def": a_def,
            "elo_att_vs_def_home": h_att - a_def,
            "elo_att_vs_def_away": a_att - h_def,
            "home_elo_mom_5": _delta(home, 5),
            "away_elo_mom_5": _delta(away, 5),
            "home_elo_mom_10": _delta(home, 10),
            "away_elo_mom_10": _delta(away, 10),
            "elo_mom_diff_5": _delta(home, 5) - _delta(away, 5),
        }

    def update(
        self,
        home: str,
        away: str,
        home_goals: float,
        away_goals: float,
        league: str,
        season: str,
        league_avg_goals: float = 1.35,
    ) -> None:
        """Update Elo ratings after observing a completed match."""
        self._ensure_team(home, league)
        self._ensure_team(away, league)
        self.last_season[home] = season
        self.last_season[away] = season

        h_elo = self.ratings[home]
        a_elo = self.ratings[away]
        self.history[home].append(h_elo)
        self.history[away].append(a_elo)

        exp_h = self.expected_score(h_elo, a_elo)
        if home_goals > away_goals:
            s_h = 1.0
        elif home_goals == away_goals:
            s_h = 0.5
        else:
            s_h = 0.0

        gd = abs(home_goals - away_goals)
        if self.mov_adjustment and gd > 0:
            elo_gap = abs((h_elo + self.home_advantage) - a_elo)
            mov_mult = math.log(gd + 1.0) * (2.2 / (elo_gap * 0.001 + 2.2))
        else:
            mov_mult = 1.0

        delta = self.k_factor * mov_mult * (s_h - exp_h)
        self.ratings[home] = h_elo + delta
        self.ratings[away] = a_elo - delta

        # Update attack / defense multiplicative ratings (smoothed SGD step)
        lr = 0.04
        base = max(0.8, league_avg_goals)
        # Expected goals given current attack/defense
        exp_hg = np.clip(base * 1.12 * self.attack[home] / max(0.3, self.defense[away]), 0.2, 5.0)
        exp_ag = np.clip(base * 0.90 * self.attack[away] / max(0.3, self.defense[home]), 0.2, 5.0)
        err_h = (home_goals - exp_hg) / base
        err_a = (away_goals - exp_ag) / base

        self.attack[home] = float(np.clip(self.attack[home] + lr * err_h, 0.35, 2.8))
        self.defense[away] = float(np.clip(self.defense[away] - lr * err_h, 0.35, 2.8))
        self.attack[away] = float(np.clip(self.attack[away] + lr * err_a, 0.35, 2.8))
        self.defense[home] = float(np.clip(self.defense[home] - lr * err_a, 0.35, 2.8))

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_rating": self.initial_rating,
            "k_factor": self.k_factor,
            "home_advantage": self.home_advantage,
            "mov_adjustment": self.mov_adjustment,
            "season_regression": self.season_regression,
            "ratings": dict(self.ratings),
            "attack": dict(self.attack),
            "defense": dict(self.defense),
            "history": {k: list(v) for k, v in self.history.items()},
            "last_season": dict(self.last_season),
            "league_mean": dict(self.league_mean),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EloEngine":
        eng = cls(
            initial_rating=data["initial_rating"],
            k_factor=data["k_factor"],
            home_advantage=data["home_advantage"],
            mov_adjustment=data["mov_adjustment"],
            season_regression=data["season_regression"],
        )
        eng.ratings = dict(data["ratings"])
        eng.attack = dict(data["attack"])
        eng.defense = dict(data["defense"])
        eng.history = {k: deque(v, maxlen=20) for k, v in data["history"].items()}
        eng.last_season = dict(data["last_season"])
        eng.league_mean = dict(data["league_mean"])
        return eng

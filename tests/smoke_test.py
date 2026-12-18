#!/usr/bin/env python3
"""
Smoke & zero-leakage test suite for football_pred_2026.
Runs quickly on synthetic data (no internet required!) — ideal to run right after cloning in Colab.

Usage:
    python tests/smoke_test.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.team_mapping import core_team_tokens, normalize_team_name, resolve_single_team
from src.features.builder import FeatureStateTracker, build_feature_matrix
from src.features.dixon_coles import DixonColesModel, derive_markets_from_matrix, score_matrix_from_lambdas
from src.features.elo import EloEngine
from src.models.ensemble import AuxiliaryHeads, MatchOutcomeEnsemble
from src.predictor import FootballPredictor
from src.utils import (
    brier_multiclass,
    devig_power,
    expected_calibration_error,
    haversine_km,
    kelly_stake,
    ranked_probability_score,
)


def test_utils() -> None:
    # De-vigging sums to 1.0
    p = devig_power(np.array([1.90, 3.60, 4.20]))
    assert abs(p.sum() - 1.0) < 1e-6, f"Expected sum 1, got {p.sum()}"
    assert p[0] > p[2] > p[1] or p[0] > p[1] > p[2]

    # RPS ordering check
    y = np.array([0, 1, 2])
    perfect = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    uniform = np.full((3, 3), 1 / 3)
    assert ranked_probability_score(y, perfect) == 0.0
    assert ranked_probability_score(y, uniform) > 0.1
    assert brier_multiclass(y, perfect) == 0.0
    assert expected_calibration_error(y, perfect) == 0.0

    # Haversine London -> Manchester (~262 km)
    d = haversine_km(51.5074, -0.1278, 53.4808, -2.2426)
    assert 250 < d < 280, f"Unexpected London-Manchester distance: {d}"

    # Kelly positive only for +EV
    assert kelly_stake(0.60, 2.00) > 0.0
    assert kelly_stake(0.40, 2.00) == 0.0
    print("[PASS] test_utils")


def test_team_mapping() -> None:
    assert normalize_team_name("Man Utd") == "manchester united"
    assert normalize_team_name("Paris SG") == "paris saint germain"
    assert normalize_team_name("FC Bayern München") == "bayern munchen"
    assert "dortmund" in core_team_tokens("Borussia Dortmund")

    known = ["Arsenal", "Man United", "Man City", "Liverpool", "Chelsea", "Tottenham"]
    assert resolve_single_team("Manchester United", known) == "Man United"
    assert resolve_single_team("Spurs", known) == "Tottenham"
    assert resolve_single_team("Arsenal FC", known) == "Arsenal"
    print("[PASS] test_team_mapping")


def test_dixon_coles() -> None:
    mat = score_matrix_from_lambdas(1.8, 1.1, rho=-0.05, max_goals=8)
    assert abs(mat.sum() - 1.0) < 1e-6
    mk = derive_markets_from_matrix(mat)
    assert abs(mk["prob_home"] + mk["prob_draw"] + mk["prob_away"] - 1.0) < 1e-6
    assert 0.0 < mk["prob_over_25"] < 1.0
    assert len(mk["top_scores"]) == 5

    rng = np.random.default_rng(7)
    teams = ["A", "B", "C", "D", "E", "F"]
    rows = []
    start = pd.Timestamp("2025-01-01")
    for day in range(0, 180, 2):
        h, a = rng.choice(teams, size=2, replace=False)
        rows.append((start + pd.Timedelta(days=day), h, a, int(rng.poisson(1.6)), int(rng.poisson(1.1))))
    df = pd.DataFrame(rows, columns=["date", "h", "a", "hg", "ag"])
    m = DixonColesModel().fit(df["h"].to_numpy(), df["a"].to_numpy(), df["hg"].to_numpy(), df["ag"].to_numpy(), df["date"].to_numpy())
    assert m.is_fitted
    pred = m.predict_match("A", "B")
    assert 0.2 < pred["lambda_home"] < 4.5
    print("[PASS] test_dixon_coles")


def test_no_leakage_in_tracker() -> None:
    cfg = {
        "features": {
            "rolling_windows": [3, 5],
            "venue_windows": [3],
            "ewm_spans": [3],
            "h2h_window": 3,
            "elo": {"initial_rating": 1500.0, "k_factor": 20.0, "home_advantage": 65.0, "mov_adjustment": True, "season_regression": 0.2},
            "referee": {"prior_strength": 10.0},
            "manager": {"prior_strength": 8.0},
        }
    }
    base_matches = [
        {"league": "E0", "season": "2025-26", "home_team": "TeamA", "away_team": "TeamB", "match_date": pd.Timestamp("2025-08-10"), "home_goals": 2, "away_goals": 0, "referee": "Ref1"},
        {"league": "E0", "season": "2025-26", "home_team": "TeamB", "away_team": "TeamA", "match_date": pd.Timestamp("2025-08-20"), "home_goals": 1, "away_goals": 1, "referee": "Ref1"},
    ]
    # Run 1: actual second match 1-1
    t1 = FeatureStateTracker(cfg)
    f1_m1 = t1.extract_prematch_features(base_matches[0])
    t1.update(base_matches[0])
    f1_m2 = t1.extract_prematch_features(base_matches[1])
    t1.update(base_matches[1])

    # Run 2: mutate second match outcome to 9-0 -> pre-match features of match 1 & 2 MUST be identical!
    alt_m2 = dict(base_matches[1], home_goals=9, away_goals=0)
    t2 = FeatureStateTracker(cfg)
    f2_m1 = t2.extract_prematch_features(base_matches[0])
    t2.update(base_matches[0])
    f2_m2 = t2.extract_prematch_features(alt_m2)
    t2.update(alt_m2)

    assert f1_m1["home_elo"] == f2_m1["home_elo"]
    assert f1_m2["home_elo"] == f2_m2["home_elo"]
    assert f1_m2["ref_goals_pg"] == f2_m2["ref_goals_pg"]
    assert t1.elo.ratings["TeamB"] != t2.elo.ratings["TeamB"]  # AFTER update they MUST differ
    print("[PASS] test_no_leakage_in_tracker")


def test_end_to_end_synthetic_pipeline() -> None:
    rng = np.random.default_rng(42)
    teams = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Tottenham", "Man United"]
    refs = ["M Oliver", "A Taylor", "P Tierney"]
    rows = []
    start = pd.Timestamp("2024-01-01")
    mid = 0
    for day in range(0, 600, 2):
        h, a = rng.choice(teams, size=2, replace=False)
        hg = int(rng.poisson(1.6))
        ag = int(rng.poisson(1.2))
        res = "H" if hg > ag else ("D" if hg == ag else "A")
        rows.append({
            "match_id": mid,
            "league": "E0",
            "season_code": "2425",
            "season": "2024-25",
            "match_date": start + pd.Timedelta(days=day),
            "kickoff_time": rng.choice(["12:30", "15:00", "17:30", "20:00"]),
            "home_team": h,
            "away_team": a,
            "home_goals": hg,
            "away_goals": ag,
            "result": res,
            "referee": rng.choice(refs),
            "home_shots": int(rng.integers(6, 20)),
            "away_shots": int(rng.integers(5, 18)),
            "home_sot": int(rng.integers(2, 9)),
            "away_sot": int(rng.integers(1, 8)),
            "home_fouls": int(rng.integers(7, 16)),
            "away_fouls": int(rng.integers(7, 16)),
            "home_corners": int(rng.integers(2, 10)),
            "away_corners": int(rng.integers(2, 9)),
            "home_yellows": int(rng.integers(0, 4)),
            "away_yellows": int(rng.integers(0, 4)),
            "home_reds": 0,
            "away_reds": 0,
            "PSH": float(rng.uniform(1.6, 3.5)),
            "PSD": float(rng.uniform(3.1, 4.2)),
            "PSA": float(rng.uniform(2.0, 5.0)),
            "B365H": float(rng.uniform(1.6, 3.5)),
            "B365D": float(rng.uniform(3.1, 4.2)),
            "B365A": float(rng.uniform(2.0, 5.0)),
            "away_travel_km": float(rng.uniform(15, 350)),
        })
        mid += 1

    matches = pd.DataFrame(rows)
    cfg = {
        "project": {"name": "smoke", "seed": 42},
        "features": {
            "rolling_windows": [3, 5],
            "venue_windows": [3],
            "ewm_spans": [3],
            "h2h_window": 3,
            "elo": {"initial_rating": 1500.0, "k_factor": 20.0, "home_advantage": 65.0, "mov_adjustment": True, "season_regression": 0.2},
            "referee": {"prior_strength": 10.0},
            "manager": {"prior_strength": 8.0},
            "dixon_coles": {"enabled": True, "xi": 0.002, "min_history_days": 60, "refit_interval_days": 60},
            "player_rolling_games": 5,
        },
        "training": {
            "models": {"lightgbm": True, "xgboost": False, "catboost": False, "neural_net": False},
            "optuna": {"enabled": False},
            "calibration": "temperature",
        },
    }

    full_df, pure_cols, mkt_cols, state = build_feature_matrix(matches, {}, cfg, save_dir=None)
    assert len(pure_cols) > 30 and len(mkt_cols) > len(pure_cols)

    df_tr = full_df.iloc[:200].copy()
    df_va = full_df.iloc[200:260].copy()

    tmp_dir = Path(tempfile.mkdtemp(prefix="fb_smoke_"))
    try:
        for track, cols in (("pure", pure_cols), ("market", mkt_cols)):
            ens = MatchOutcomeEnsemble(track, cols, cfg)
            ens.fit(df_tr, df_va)
            ens.save(tmp_dir)

        aux = AuxiliaryHeads(mkt_cols, seed=42)
        aux.fit(df_tr, df_va, train_goals=True, train_over25=True, train_btts=True)
        aux.save(tmp_dir)

        import joblib, json
        joblib.dump(state, tmp_dir / "inference_state.joblib")
        with open(tmp_dir / "bundle_info.json", "w") as f:
            json.dump({"tracks": ["pure", "market"]}, f)

        pred = FootballPredictor(tmp_dir)
        out = pred.predict_one({
            "home_team": "Arsenal",
            "away_team": "Man Utd",
            "league": "E0",
            "date": "2026-12-20",
            "time": "16:30",
            "referee": "M Oliver",
            "odds_h": 1.90,
            "odds_d": 3.50,
            "odds_a": 4.00,
        })
        assert abs(out["prob_home"] + out["prob_draw"] + out["prob_away"] - 1.0) < 1e-2
        assert out["value_analysis"] is not None
        assert len(out["top_scorelines"]) == 5
        print(f"[PASS] test_end_to_end_synthetic_pipeline (sample pick: {out['match']} -> {out['prediction']} {out['confidence']:.2f})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_utils()
    test_team_mapping()
    test_dixon_coles()
    test_no_leakage_in_tracker()
    test_end_to_end_synthetic_pipeline()
    print("\nALL SMOKE TESTS PASSED!")

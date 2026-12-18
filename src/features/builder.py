"""
Master zero-leakage feature engineering pipeline.
Computes all pre-match features chronologically:
  - Temporal / kickoff / calendar context
  - Venue capacity, GPS coords, Haversine away travel distance, derby flag
  - Multi-scale dynamic Elo (overall, attack, defense, momentum)
  - Expanding-window Dixon-Coles expected goals & implied probabilities
  - Multi-window team rolling form (overall, venue-specific, EWM, SOS-adjusted)
  - xG / xGA & finishing regression (when Understat loaded)
  - Rest days & fixture congestion (14d / 28d)
  - Pre-match league standings (rank, pts, GD, PPG, pressure flags)
  - Head-to-head history (last 5 meetings)
  - Empirical-Bayes smoothed Referee tendencies & home/away card bias
  - Empirical-Bayes smoothed Manager tendencies & tenure ("new manager bounce")
  - Transfermarkt player / lineup / valuation / fatigue / continuity features
  - De-vigged Market / Odds implied probabilities (isolated into MARKET_COLS!)

Saves a complete FeatureState snapshot for consistent pre-match inference on new matches.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.dixon_coles import DixonColesModel, compute_expanding_dixon_coles_features
from src.features.elo import EloEngine
from src.features.player_features import PLAYER_FEATURE_COLS, build_player_lineup_features
from src.utils import devig_power, ensure_dir, get_logger, haversine_km

logger = get_logger(__name__)

# Columns strictly belonging to the betting market (excluded from Track A "pure" model!)
MARKET_COLS = [
    "mkt_prob_home", "mkt_prob_draw", "mkt_prob_away",
    "mkt_pinn_home", "mkt_pinn_draw", "mkt_pinn_away",
    "mkt_b365_home", "mkt_b365_draw", "mkt_b365_away",
    "mkt_overround", "mkt_entropy", "mkt_book_std_home",
    "mkt_prob_over25", "mkt_prob_under25",
    "mkt_ah_line",
    "mkt_home_minus_away_prob",
    "mkt_vs_elo_diff_home",
    "mkt_vs_dc_diff_home",
]

CATEGORICAL_COLS = ["league", "referee_cat", "home_manager_cat", "away_manager_cat"]

# Helper to parse kickoff hour string ("15:00", "20:45") -> float hour
def parse_kickoff_hour(time_val: Any) -> float:
    if time_val is None or (isinstance(time_val, float) and math.isnan(time_val)):
        return np.nan
    s = str(time_val).strip()
    if ":" not in s:
        return np.nan
    try:
        parts = s.split(":")
        h = int(parts[0])
        m = int(parts[1]) if len(parts) > 1 else 0
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h + m / 60.0
    except Exception:
        return np.nan
    return np.nan


def _compute_odds_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute de-vigged pre-match betting odds features (NO closing odds!)."""
    n = len(df)
    out = pd.DataFrame(np.nan, index=df.index, columns=MARKET_COLS, dtype=float)

    def _devig_triplet(h_col: str, d_col: str, a_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not ({h_col, d_col, a_col}.issubset(df.columns)):
            nan = np.full(n, np.nan)
            return nan, nan, nan, nan
        arr = df[[h_col, d_col, a_col]].to_numpy(dtype=float)
        ph = np.full(n, np.nan)
        pd_ = np.full(n, np.nan)
        pa = np.full(n, np.nan)
        ov = np.full(n, np.nan)
        for i in range(n):
            row = arr[i]
            if np.all(np.isfinite(row)) and np.all(row > 1.0):
                p = devig_power(row)
                ph[i], pd_[i], pa[i] = p[0], p[1], p[2]
                ov[i] = float(np.sum(1.0 / row) - 1.0)
        return ph, pd_, pa, ov

    p_pinn_h, p_pinn_d, p_pinn_a, ov_pinn = _devig_triplet("PSH", "PSD", "PSA")
    p_b365_h, p_b365_d, p_b365_a, ov_b365 = _devig_triplet("B365H", "B365D", "B365A")
    p_avg_h, p_avg_d, p_avg_a, ov_avg = _devig_triplet("AvgH", "AvgD", "AvgA")

    out["mkt_pinn_home"], out["mkt_pinn_draw"], out["mkt_pinn_away"] = p_pinn_h, p_pinn_d, p_pinn_a
    out["mkt_b365_home"], out["mkt_b365_draw"], out["mkt_b365_away"] = p_b365_h, p_b365_d, p_b365_a

    # Primary consensus market probability: prefer Pinnacle (sharpest) -> Avg -> Bet365
    best_h = np.where(np.isfinite(p_pinn_h), p_pinn_h, np.where(np.isfinite(p_avg_h), p_avg_h, p_b365_h))
    best_d = np.where(np.isfinite(p_pinn_d), p_pinn_d, np.where(np.isfinite(p_avg_d), p_avg_d, p_b365_d))
    best_a = np.where(np.isfinite(p_pinn_a), p_pinn_a, np.where(np.isfinite(p_avg_a), p_avg_a, p_b365_a))
    best_ov = np.where(np.isfinite(ov_pinn), ov_pinn, np.where(np.isfinite(ov_avg), ov_avg, ov_b365))

    out["mkt_prob_home"] = best_h
    out["mkt_prob_draw"] = best_d
    out["mkt_prob_away"] = best_a
    out["mkt_overround"] = best_ov
    out["mkt_home_minus_away_prob"] = best_h - best_a

    # Entropy of consensus probability (uncertainty measure)
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = np.vstack([best_h, best_d, best_a]).T
        ent = -np.sum(np.where(probs > 0, probs * np.log(np.clip(probs, 1e-12, 1.0)), 0.0), axis=1)
        ent[~np.isfinite(best_h)] = np.nan
    out["mkt_entropy"] = ent

    # Bookmaker disagreement (std dev of implied home win prob across Pinnacle / B365 / Avg)
    stacked_h = np.vstack([p_pinn_h, p_b365_h, p_avg_h])
    with np.errstate(all="ignore"):
        cnt = np.sum(np.isfinite(stacked_h), axis=0)
        std_h = np.nanstd(stacked_h, axis=0)
        std_h[cnt < 2] = np.nan
    out["mkt_book_std_home"] = std_h

    # Over/Under 2.5 market implied prob
    ou_pairs = [("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")]
    p_o25 = np.full(n, np.nan)
    for o_col, u_col in ou_pairs:
        if o_col in df.columns and u_col in df.columns:
            arr = df[[o_col, u_col]].to_numpy(dtype=float)
            for i in range(n):
                if np.isfinite(p_o25[i]):
                    continue
                if np.all(np.isfinite(arr[i])) and np.all(arr[i] > 1.0):
                    p = devig_power(arr[i])
                    p_o25[i] = p[0]
    out["mkt_prob_over25"] = p_o25
    out["mkt_prob_under25"] = 1.0 - p_o25

    if "AHh" in df.columns:
        out["mkt_ah_line"] = pd.to_numeric(df["AHh"], errors="coerce").to_numpy()

    return out


def _safe_mean(vals: list[float]) -> float:
    valid = [v for v in vals if v is not None and math.isfinite(v)]
    return float(sum(valid) / len(valid)) if valid else np.nan


def _ewm_mean(vals: list[float], span: int) -> float:
    valid = [v for v in vals if v is not None and math.isfinite(v)]
    if not valid:
        return np.nan
    alpha = 2.0 / (span + 1.0)
    ewm = valid[0]
    for v in valid[1:]:
        ewm = alpha * v + (1.0 - alpha) * ewm
    return float(ewm)


def _summarize_team_history(
    records: list[dict[str, float]],
    windows: list[int],
    ewm_spans: list[int],
    prefix: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if not records:
        return out
    keys_avg = [
        "gf", "ga", "gd", "pts", "win", "draw", "loss",
        "cs", "btts", "over25",
        "shots", "shots_ag", "sot", "sot_ag",
        "corners", "fouls", "yellows", "reds",
        "ht_gd", "ht_lead",
        "xg", "xga", "xg_diff",
        "opp_elo", "sos_pts",
    ]
    for w in windows:
        sub = records[-w:]
        for k in keys_avg:
            out[f"{prefix}_{k}_r{w}"] = _safe_mean([r.get(k, np.nan) for r in sub])
        # Finishing luck regression: actual goals - xG
        gf_m = out[f"{prefix}_gf_r{w}"]
        xg_m = out[f"{prefix}_xg_r{w}"]
        out[f"{prefix}_fin_luck_r{w}"] = (gf_m - xg_m) if (math.isfinite(gf_m) and math.isfinite(xg_m)) else np.nan
        # Shot conversion & accuracy
        sh = out[f"{prefix}_shots_r{w}"]
        sot = out[f"{prefix}_sot_r{w}"]
        out[f"{prefix}_shot_conv_r{w}"] = (gf_m / sh) if (math.isfinite(gf_m) and math.isfinite(sh) and sh > 0) else np.nan
        out[f"{prefix}_sot_ratio_r{w}"] = (sot / sh) if (math.isfinite(sot) and math.isfinite(sh) and sh > 0) else np.nan

    for sp in ewm_spans:
        for k in ("gf", "ga", "gd", "pts", "xg", "xga", "sot", "sos_pts"):
            out[f"{prefix}_{k}_ewm{sp}"] = _ewm_mean([r.get(k, np.nan) for r in records[-max(30, sp * 3) :]], sp)

    return out


def _summarize_venue_history(
    records: list[dict[str, float]],
    windows: list[int],
    prefix: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if not records:
        return out
    for w in windows:
        sub = records[-w:]
        for k in ("gf", "ga", "gd", "pts", "win", "cs", "xg", "xga", "sot"):
            out[f"{prefix}_{k}_vr{w}"] = _safe_mean([r.get(k, np.nan) for r in sub])
    return out


def _new_deque_20() -> deque:
    return deque(maxlen=20)


def _new_deque_12() -> deque:
    return deque(maxlen=12)


def _new_league_stats() -> dict[str, float]:
    return {"n": 0.0, "goals": 0.0, "home_goals": 0.0, "home_win": 0.0, "yellows": 0.0, "reds": 0.0, "fouls": 0.0}


def _new_ref_stats() -> dict[str, float]:
    return {
        "n": 0.0, "yellows": 0.0, "reds": 0.0, "fouls": 0.0,
        "goals": 0.0, "home_win": 0.0, "h_y": 0.0, "a_y": 0.0,
        "n_cards": 0.0, "n_fouls": 0.0,
    }


def _new_mgr_stats() -> dict[str, float]:
    return {"n": 0.0, "pts": 0.0, "gf": 0.0, "ga": 0.0}


class FeatureStateTracker:
    """
    Maintains strictly chronological match, Elo, league table, H2H, referee, and manager state.
    Used BOTH during training feature generation AND serialized for inference on future matches!
    """

    def __init__(self, cfg: dict[str, Any]):
        from functools import partial

        f_cfg = cfg["features"]
        self.rolling_windows: list[int] = list(f_cfg.get("rolling_windows", [3, 5, 10, 20]))
        self.venue_windows: list[int] = list(f_cfg.get("venue_windows", [5, 10]))
        self.ewm_spans: list[int] = list(f_cfg.get("ewm_spans", [5, 12]))
        self.h2h_window: int = int(f_cfg.get("h2h_window", 5))
        self.ref_prior: float = float(f_cfg.get("referee", {}).get("prior_strength", 10.0))
        self.mgr_prior: float = float(f_cfg.get("manager", {}).get("prior_strength", 8.0))

        elo_cfg = f_cfg.get("elo", {})
        self.elo = EloEngine(
            initial_rating=float(elo_cfg.get("initial_rating", 1500.0)),
            k_factor=float(elo_cfg.get("k_factor", 20.0)),
            home_advantage=float(elo_cfg.get("home_advantage", 65.0)),
            mov_adjustment=bool(elo_cfg.get("mov_adjustment", True)),
            season_regression=float(elo_cfg.get("season_regression", 0.20)),
        )

        max_hist = max(self.rolling_windows + [30])
        self.team_hist: dict[str, deque] = defaultdict(partial(deque, maxlen=max_hist))
        self.team_home_hist: dict[str, deque] = defaultdict(_new_deque_20)
        self.team_away_hist: dict[str, deque] = defaultdict(_new_deque_20)
        self.team_dates: dict[str, deque] = defaultdict(_new_deque_20)

        # League table: (league, season) -> team -> [pts, gf, ga, played]
        self.tables: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
        # League baseline averages (for Empirical-Bayes shrinkage & Elo attack/defense)
        self.league_stats: dict[str, dict[str, float]] = defaultdict(_new_league_stats)
        # H2H: (min_team, max_team) -> deque of (date, home_team, hg, ag)
        self.h2h: dict[tuple[str, str], deque] = defaultdict(_new_deque_12)
        # Referee stats: ref -> sums
        self.ref_stats: dict[str, dict[str, float]] = defaultdict(_new_ref_stats)
        # Manager stats & tenure
        self.mgr_stats: dict[str, dict[str, float]] = defaultdict(_new_mgr_stats)
        self.team_mgr_tenure: dict[str, tuple[str, pd.Timestamp, int]] = {}  # team -> (mgr, start_date, matches)
        # Known team venues & metadata (for inference fallback!)
        self.team_coords: dict[str, tuple[float, float]] = {}
        self.team_stadium_cap: dict[str, float] = {}
        self.team_league: dict[str, str] = {}
        self.latest_season: dict[str, str] = {}
        self.latest_date: pd.Timestamp | None = None

    def _league_avg(self, league: str) -> dict[str, float]:
        ls = self.league_stats[league]
        n = ls["n"]
        if n < 20:
            return {"goals": 2.65, "home_goals": 1.48, "home_win": 0.45, "yellows": 3.8, "reds": 0.16, "fouls": 23.0}
        return {
            "goals": ls["goals"] / n,
            "home_goals": ls["home_goals"] / n,
            "home_win": ls["home_win"] / n,
            "yellows": ls["yellows"] / n if ls["yellows"] > 0 else 3.8,
            "reds": ls["reds"] / n if ls["reds"] > 0 else 0.16,
            "fouls": ls["fouls"] / n if ls["fouls"] > 0 else 23.0,
        }

    def _standings_snapshot(self, league: str, season: str, home: str, away: str) -> dict[str, float]:
        tbl = self.tables.get((league, season), {})
        n_teams = len(tbl)
        out = {
            "home_tbl_pos": np.nan, "away_tbl_pos": np.nan, "tbl_pos_diff": np.nan,
            "home_tbl_pts": 0.0, "away_tbl_pts": 0.0, "tbl_pts_diff": 0.0,
            "home_tbl_ppg": np.nan, "away_tbl_ppg": np.nan, "tbl_ppg_diff": np.nan,
            "home_tbl_gd_pg": np.nan, "away_tbl_gd_pg": np.nan,
            "home_tbl_played": 0.0, "away_tbl_played": 0.0,
        }
        if n_teams < 4:
            return out

        ranked = sorted(
            tbl.items(),
            key=lambda kv: (kv[1][0], kv[1][1] - kv[1][2], kv[1][1]),
            reverse=True,
        )
        pos_map = {t: i + 1 for i, (t, _) in enumerate(ranked)}

        for side, team in (("home", home), ("away", away)):
            st = tbl.get(team)
            if st and st[3] > 0:
                pts, gf, ga, pl = st
                out[f"{side}_tbl_pos"] = pos_map[team] / max(1, n_teams)
                out[f"{side}_tbl_pts"] = pts
                out[f"{side}_tbl_ppg"] = pts / pl
                out[f"{side}_tbl_gd_pg"] = (gf - ga) / pl
                out[f"{side}_tbl_played"] = pl

        if math.isfinite(out["home_tbl_pos"]) and math.isfinite(out["away_tbl_pos"]):
            out["tbl_pos_diff"] = out["away_tbl_pos"] - out["home_tbl_pos"]  # positive = home ranked higher
        out["tbl_pts_diff"] = out["home_tbl_pts"] - out["away_tbl_pts"]
        if math.isfinite(out["home_tbl_ppg"]) and math.isfinite(out["away_tbl_ppg"]):
            out["tbl_ppg_diff"] = out["home_tbl_ppg"] - out["away_tbl_ppg"]
        return out

    def extract_prematch_features(
        self,
        row: dict[str, Any],
        dc_models: dict[str, DixonColesModel] | None = None,
    ) -> dict[str, float]:
        """Extract strictly pre-match features for one match BEFORE calling `update()`."""
        league = str(row["league"])
        season = str(row["season"])
        home = str(row["home_team"])
        away = str(row["away_team"])
        m_date = pd.Timestamp(row["match_date"])
        ref = row.get("referee")
        ref_str = str(ref).strip() if (ref is not None and pd.notna(ref) and str(ref).strip()) else None
        h_mgr = row.get("home_club_manager_name")
        a_mgr = row.get("away_club_manager_name")
        h_mgr_str = str(h_mgr).strip() if (h_mgr is not None and pd.notna(h_mgr) and str(h_mgr).strip()) else None
        a_mgr_str = str(a_mgr).strip() if (a_mgr is not None and pd.notna(a_mgr) and str(a_mgr).strip()) else None

        feat: dict[str, Any] = {}

        # --- 1. Temporal / kickoff context ---
        dow = m_date.dayofweek
        month = m_date.month
        # Season progress proxy (Europe Aug->May)
        season_day = ((month - 8) % 12) * 30.4 + m_date.day
        feat["dow"] = float(dow)
        feat["is_weekend"] = 1.0 if dow >= 5 else 0.0
        feat["is_midweek"] = 1.0 if dow in (1, 2, 3) else 0.0
        feat["month_sin"] = math.sin(2.0 * math.pi * month / 12.0)
        feat["month_cos"] = math.cos(2.0 * math.pi * month / 12.0)
        feat["season_progress"] = float(np.clip(season_day / 290.0, 0.0, 1.0))

        kh = parse_kickoff_hour(row.get("kickoff_time"))
        feat["kickoff_hour"] = kh
        feat["kickoff_sin"] = math.sin(2.0 * math.pi * kh / 24.0) if math.isfinite(kh) else np.nan
        feat["kickoff_cos"] = math.cos(2.0 * math.pi * kh / 24.0) if math.isfinite(kh) else np.nan
        feat["is_evening_ko"] = (1.0 if kh >= 18.0 else 0.0) if math.isfinite(kh) else np.nan

        # --- 2. Venue & travel distance ---
        st_cap = row.get("stadium_capacity")
        if st_cap is None or not pd.notna(st_cap):
            st_cap = self.team_stadium_cap.get(home, np.nan)
        feat["stadium_capacity"] = float(st_cap) if pd.notna(st_cap) else np.nan
        feat["log_stadium_capacity"] = math.log1p(float(st_cap)) if (pd.notna(st_cap) and float(st_cap) > 0) else np.nan

        hl, hlo = row.get("home_lat"), row.get("home_lon")
        al, alo = row.get("away_lat"), row.get("away_lon")
        if not (pd.notna(hl) and pd.notna(hlo)) and home in self.team_coords:
            hl, hlo = self.team_coords[home]
        if not (pd.notna(al) and pd.notna(alo)) and away in self.team_coords:
            al, alo = self.team_coords[away]
        travel = row.get("away_travel_km")
        if (travel is None or not pd.notna(travel)) and all(pd.notna(v) for v in (hl, hlo, al, alo)):
            travel = haversine_km(float(hl), float(hlo), float(al), float(alo))
        feat["home_lat"] = float(hl) if pd.notna(hl) else np.nan
        feat["home_lon"] = float(hlo) if pd.notna(hlo) else np.nan
        feat["away_travel_km"] = float(travel) if pd.notna(travel) else np.nan
        feat["log_away_travel_km"] = math.log1p(float(travel)) if (pd.notna(travel) and float(travel) >= 0) else np.nan
        feat["is_derby"] = (1.0 if float(travel) < 40.0 else 0.0) if pd.notna(travel) else np.nan

        # --- 3. Rest days & fixture congestion ---
        for side, team in (("home", home), ("away", away)):
            dates = list(self.team_dates.get(team, []))
            if dates:
                rest = (m_date - dates[-1]).days
                feat[f"{side}_rest_days"] = float(np.clip(rest, 0, 30))
                feat[f"{side}_games_14d"] = float(sum(1 for d in dates if 0 < (m_date - d).days <= 14))
                feat[f"{side}_games_28d"] = float(sum(1 for d in dates if 0 < (m_date - d).days <= 28))
            else:
                feat[f"{side}_rest_days"] = np.nan
                feat[f"{side}_games_14d"] = 0.0
                feat[f"{side}_games_28d"] = 0.0
        if math.isfinite(feat["home_rest_days"]) and math.isfinite(feat["away_rest_days"]):
            feat["rest_diff"] = feat["home_rest_days"] - feat["away_rest_days"]
        else:
            feat["rest_diff"] = np.nan
        feat["congestion_diff_14d"] = feat["home_games_14d"] - feat["away_games_14d"]

        # --- 4. Dynamic Elo ---
        feat.update(self.elo.get_prematch_features(home, away, league, season))

        # --- 5. Optional live Dixon-Coles lookup (used during inference; training fills expanding-window) ---
        if dc_models is not None and league in dc_models:
            dp = dc_models[league].predict_match(home, away)
            feat["dc_lam_home"] = dp["lambda_home"]
            feat["dc_lam_away"] = dp["lambda_away"]
            feat["dc_lam_diff"] = dp["lambda_home"] - dp["lambda_away"]
            feat["dc_lam_total"] = dp["lambda_home"] + dp["lambda_away"]
            feat["dc_prob_home"] = dp["prob_home"]
            feat["dc_prob_draw"] = dp["prob_draw"]
            feat["dc_prob_away"] = dp["prob_away"]
            feat["dc_prob_over25"] = dp["prob_over_25"]
            feat["dc_prob_btts"] = dp["prob_btts_yes"]

        # --- 6. Rolling team form (overall + venue-specific + EWM) ---
        h_rec = list(self.team_hist.get(home, []))
        a_rec = list(self.team_hist.get(away, []))
        h_form = _summarize_team_history(h_rec, self.rolling_windows, self.ewm_spans, "home")
        a_form = _summarize_team_history(a_rec, self.rolling_windows, self.ewm_spans, "away")
        feat.update(h_form)
        feat.update(a_form)
        feat.update(_summarize_venue_history(list(self.team_home_hist.get(home, [])), self.venue_windows, "home"))
        feat.update(_summarize_venue_history(list(self.team_away_hist.get(away, [])), self.venue_windows, "away"))

        # Key head-to-head feature differences (home - away)
        for w in self.rolling_windows:
            for k in ("gd", "pts", "gf", "ga", "xg_diff", "sot", "sos_pts"):
                hv = feat.get(f"home_{k}_r{w}", np.nan)
                av = feat.get(f"away_{k}_r{w}", np.nan)
                feat[f"diff_{k}_r{w}"] = (hv - av) if (math.isfinite(hv) and math.isfinite(av)) else np.nan
        for sp in self.ewm_spans:
            for k in ("gd", "pts", "xg", "sos_pts"):
                hv = feat.get(f"home_{k}_ewm{sp}", np.nan)
                av = feat.get(f"away_{k}_ewm{sp}", np.nan)
                feat[f"diff_{k}_ewm{sp}"] = (hv - av) if (math.isfinite(hv) and math.isfinite(av)) else np.nan

        # --- 7. Pre-match league table standings ---
        feat.update(self._standings_snapshot(league, season, home, away))

        # --- 8. Head-to-head (strictly past meetings) ---
        h2h_key = (min(home, away), max(home, away))
        h2h_rec = list(self.h2h.get(h2h_key, []))[-self.h2h_window :]
        if h2h_rec:
            pts_list, gd_list, tot_list, btts_list, hwin_list = [], [], [], [], []
            for d, h_t, hg, ag in h2h_rec:
                if h_t == home:
                    gf, ga = hg, ag
                else:
                    gf, ga = ag, hg
                pts_list.append(3.0 if gf > ga else (1.0 if gf == ga else 0.0))
                gd_list.append(gf - ga)
                tot_list.append(hg + ag)
                btts_list.append(1.0 if (hg > 0 and ag > 0) else 0.0)
                hwin_list.append(1.0 if gf > ga else 0.0)
            feat["h2h_n"] = float(len(h2h_rec))
            feat["h2h_home_ppg"] = float(np.mean(pts_list))
            feat["h2h_home_gd"] = float(np.mean(gd_list))
            feat["h2h_avg_goals"] = float(np.mean(tot_list))
            feat["h2h_btts_rate"] = float(np.mean(btts_list))
            feat["h2h_home_win_rate"] = float(np.mean(hwin_list))
            feat["h2h_days_since"] = float(np.clip((m_date - h2h_rec[-1][0]).days, 0, 2000))
        else:
            feat["h2h_n"] = 0.0
            feat["h2h_home_ppg"] = np.nan
            feat["h2h_home_gd"] = np.nan
            feat["h2h_avg_goals"] = np.nan
            feat["h2h_btts_rate"] = np.nan
            feat["h2h_home_win_rate"] = np.nan
            feat["h2h_days_since"] = np.nan

        # --- 9. Empirical-Bayes Referee tendencies ---
        la = self._league_avg(league)
        p_w = self.ref_prior
        if ref_str and ref_str in self.ref_stats:
            rs = self.ref_stats[ref_str]
            rn = rs["n"]
            feat["ref_games"] = rn
            feat["ref_goals_pg"] = (rs["goals"] + p_w * la["goals"]) / (rn + p_w)
            feat["ref_home_win_rate"] = (rs["home_win"] + p_w * la["home_win"]) / (rn + p_w)
            nc = rs["n_cards"]
            feat["ref_yellows_pg"] = (rs["yellows"] + p_w * la["yellows"]) / (nc + p_w)
            feat["ref_reds_pg"] = (rs["reds"] + p_w * la["reds"]) / (nc + p_w)
            feat["ref_card_home_bias"] = ((rs["h_y"] - rs["a_y"]) / (nc + p_w)) if nc > 0 else 0.0
            nf = rs["n_fouls"]
            feat["ref_fouls_pg"] = (rs["fouls"] + p_w * la["fouls"]) / (nf + p_w)
        else:
            feat["ref_games"] = 0.0
            feat["ref_goals_pg"] = la["goals"]
            feat["ref_home_win_rate"] = la["home_win"]
            feat["ref_yellows_pg"] = la["yellows"]
            feat["ref_reds_pg"] = la["reds"]
            feat["ref_card_home_bias"] = 0.0
            feat["ref_fouls_pg"] = la["fouls"]

        # --- 10. Manager quality & tenure ("new manager bounce") ---
        mp = self.mgr_prior
        for side, team, m_str in (("home", home, h_mgr_str), ("away", away, a_mgr_str)):
            if m_str and m_str in self.mgr_stats:
                ms = self.mgr_stats[m_str]
                mn = ms["n"]
                feat[f"{side}_mgr_ppg"] = (ms["pts"] + mp * 1.35) / (mn + mp)
                feat[f"{side}_mgr_gf_pg"] = (ms["gf"] + mp * 1.35) / (mn + mp)
                feat[f"{side}_mgr_ga_pg"] = (ms["ga"] + mp * 1.35) / (mn + mp)
                feat[f"{side}_mgr_exp"] = mn
            else:
                feat[f"{side}_mgr_ppg"] = np.nan
                feat[f"{side}_mgr_gf_pg"] = np.nan
                feat[f"{side}_mgr_ga_pg"] = np.nan
                feat[f"{side}_mgr_exp"] = np.nan

            ten = self.team_mgr_tenure.get(team)
            if m_str and ten and ten[0] == m_str:
                feat[f"{side}_mgr_tenure_days"] = float(np.clip((m_date - ten[1]).days, 0, 4000))
                feat[f"{side}_mgr_tenure_matches"] = float(ten[2])
                feat[f"{side}_new_mgr_bounce"] = 1.0 if ten[2] < 5 else 0.0
            elif m_str:
                feat[f"{side}_mgr_tenure_days"] = 0.0
                feat[f"{side}_mgr_tenure_matches"] = 0.0
                feat[f"{side}_new_mgr_bounce"] = 1.0
            else:
                feat[f"{side}_mgr_tenure_days"] = np.nan
                feat[f"{side}_mgr_tenure_matches"] = np.nan
                feat[f"{side}_new_mgr_bounce"] = np.nan

        h_mp = feat["home_mgr_ppg"]
        a_mp = feat["away_mgr_ppg"]
        if pd.notna(h_mp) and pd.notna(a_mp) and math.isfinite(float(h_mp)) and math.isfinite(float(a_mp)):
            feat["mgr_ppg_diff"] = float(h_mp) - float(a_mp)
        else:
            feat["mgr_ppg_diff"] = np.nan

        # --- 11. Categoricals ---
        feat["league"] = league
        feat["referee_cat"] = ref_str if ref_str else "UNKNOWN"
        feat["home_manager_cat"] = h_mgr_str if h_mgr_str else "UNKNOWN"
        feat["away_manager_cat"] = a_mgr_str if a_mgr_str else "UNKNOWN"

        return feat

    def update(self, row: dict[str, Any]) -> None:
        """Update all rolling histories & ratings strictly AFTER extracting pre-match features."""
        league = str(row["league"])
        season = str(row["season"])
        home = str(row["home_team"])
        away = str(row["away_team"])
        m_date = pd.Timestamp(row["match_date"])
        hg = float(row["home_goals"])
        ag = float(row["away_goals"])
        if not (math.isfinite(hg) and math.isfinite(ag)):
            return

        # Track team metadata for inference fallback
        self.team_league[home] = league
        self.team_league[away] = league
        self.latest_season[league] = season
        if self.latest_date is None or m_date > self.latest_date:
            self.latest_date = m_date
        if pd.notna(row.get("home_lat")) and pd.notna(row.get("home_lon")):
            self.team_coords[home] = (float(row["home_lat"]), float(row["home_lon"]))
        if pd.notna(row.get("away_lat")) and pd.notna(row.get("away_lon")):
            self.team_coords[away] = (float(row["away_lat"]), float(row["away_lon"]))
        if pd.notna(row.get("stadium_capacity")):
            self.team_stadium_cap[home] = float(row["stadium_capacity"])

        # Pre-update Elos for opponent-adjusted SOS feature
        h_elo_pre = self.elo.ratings.get(home, self.elo.initial_rating)
        a_elo_pre = self.elo.ratings.get(away, self.elo.initial_rating)

        def _f(key: str) -> float:
            v = row.get(key)
            if v is None or not pd.notna(v):
                return np.nan
            return float(v)

        h_pts = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
        a_pts = 3.0 if ag > hg else (1.0 if hg == ag else 0.0)
        ht_hg, ht_ag = _f("ht_home_goals"), _f("ht_away_goals")
        h_xg, a_xg = _f("home_xg"), _f("away_xg")

        # SOS weight: winning vs a stronger opponent earns more credit
        h_sos = h_pts * (a_elo_pre / self.elo.initial_rating)
        a_sos = a_pts * (h_elo_pre / self.elo.initial_rating)

        h_rec = {
            "gf": hg, "ga": ag, "gd": hg - ag, "pts": h_pts,
            "win": 1.0 if hg > ag else 0.0,
            "draw": 1.0 if hg == ag else 0.0,
            "loss": 1.0 if hg < ag else 0.0,
            "cs": 1.0 if ag == 0 else 0.0,
            "btts": 1.0 if (hg > 0 and ag > 0) else 0.0,
            "over25": 1.0 if (hg + ag) >= 3 else 0.0,
            "shots": _f("home_shots"), "shots_ag": _f("away_shots"),
            "sot": _f("home_sot"), "sot_ag": _f("away_sot"),
            "corners": _f("home_corners"), "fouls": _f("home_fouls"),
            "yellows": _f("home_yellows"), "reds": _f("home_reds"),
            "ht_gd": (ht_hg - ht_ag) if (math.isfinite(ht_hg) and math.isfinite(ht_ag)) else np.nan,
            "ht_lead": (1.0 if ht_hg > ht_ag else 0.0) if (math.isfinite(ht_hg) and math.isfinite(ht_ag)) else np.nan,
            "xg": h_xg, "xga": a_xg,
            "xg_diff": (h_xg - a_xg) if (math.isfinite(h_xg) and math.isfinite(a_xg)) else np.nan,
            "opp_elo": a_elo_pre, "sos_pts": h_sos,
        }
        a_rec = {
            "gf": ag, "ga": hg, "gd": ag - hg, "pts": a_pts,
            "win": 1.0 if ag > hg else 0.0,
            "draw": 1.0 if ag == hg else 0.0,
            "loss": 1.0 if ag < hg else 0.0,
            "cs": 1.0 if hg == 0 else 0.0,
            "btts": 1.0 if (hg > 0 and ag > 0) else 0.0,
            "over25": 1.0 if (hg + ag) >= 3 else 0.0,
            "shots": _f("away_shots"), "shots_ag": _f("home_shots"),
            "sot": _f("away_sot"), "sot_ag": _f("home_sot"),
            "corners": _f("away_corners"), "fouls": _f("away_fouls"),
            "yellows": _f("away_yellows"), "reds": _f("away_reds"),
            "ht_gd": (ht_ag - ht_hg) if (math.isfinite(ht_hg) and math.isfinite(ht_ag)) else np.nan,
            "ht_lead": (1.0 if ht_ag > ht_hg else 0.0) if (math.isfinite(ht_hg) and math.isfinite(ht_ag)) else np.nan,
            "xg": a_xg, "xga": h_xg,
            "xg_diff": (a_xg - h_xg) if (math.isfinite(h_xg) and math.isfinite(a_xg)) else np.nan,
            "opp_elo": h_elo_pre, "sos_pts": a_sos,
        }

        self.team_hist[home].append(h_rec)
        self.team_hist[away].append(a_rec)
        self.team_home_hist[home].append(h_rec)
        self.team_away_hist[away].append(a_rec)
        self.team_dates[home].append(m_date)
        self.team_dates[away].append(m_date)

        # League table
        tbl = self.tables[(league, season)]
        if home not in tbl:
            tbl[home] = [0.0, 0.0, 0.0, 0.0]
        if away not in tbl:
            tbl[away] = [0.0, 0.0, 0.0, 0.0]
        tbl[home][0] += h_pts
        tbl[home][1] += hg
        tbl[home][2] += ag
        tbl[home][3] += 1.0
        tbl[away][0] += a_pts
        tbl[away][1] += ag
        tbl[away][2] += hg
        tbl[away][3] += 1.0

        # League averages & Elo update
        ls = self.league_stats[league]
        ls["n"] += 1.0
        ls["goals"] += hg + ag
        ls["home_goals"] += hg
        ls["home_win"] += 1.0 if hg > ag else 0.0
        hy, ay = _f("home_yellows"), _f("away_yellows")
        hr, ar = _f("home_reds"), _f("away_reds")
        hf, af = _f("home_fouls"), _f("away_fouls")
        if math.isfinite(hy) and math.isfinite(ay):
            ls["yellows"] += hy + ay
        if math.isfinite(hr) and math.isfinite(ar):
            ls["reds"] += hr + ar
        if math.isfinite(hf) and math.isfinite(af):
            ls["fouls"] += hf + af

        la_hg = (ls["home_goals"] / ls["n"]) if ls["n"] >= 10 else 1.45
        self.elo.update(home, away, hg, ag, league, season, league_avg_goals=la_hg)

        # H2H
        h2h_key = (min(home, away), max(home, away))
        self.h2h[h2h_key].append((m_date, home, hg, ag))

        # Referee update
        ref = row.get("referee")
        if ref is not None and pd.notna(ref) and str(ref).strip():
            rs = self.ref_stats[str(ref).strip()]
            rs["n"] += 1.0
            rs["goals"] += hg + ag
            rs["home_win"] += 1.0 if hg > ag else 0.0
            if math.isfinite(hy) and math.isfinite(ay):
                rs["yellows"] += hy + ay
                rs["h_y"] += hy
                rs["a_y"] += ay
                rs["n_cards"] += 1.0
            if math.isfinite(hr) and math.isfinite(ar):
                rs["reds"] += hr + ar
            if math.isfinite(hf) and math.isfinite(af):
                rs["fouls"] += hf + af
                rs["n_fouls"] += 1.0

        # Manager update
        for team, m_val, pts, gf, ga in (
            (home, row.get("home_club_manager_name"), h_pts, hg, ag),
            (away, row.get("away_club_manager_name"), a_pts, ag, hg),
        ):
            if m_val is not None and pd.notna(m_val) and str(m_val).strip():
                ms_name = str(m_val).strip()
                ms = self.mgr_stats[ms_name]
                ms["n"] += 1.0
                ms["pts"] += pts
                ms["gf"] += gf
                ms["ga"] += ga
                ten = self.team_mgr_tenure.get(team)
                if ten and ten[0] == ms_name:
                    self.team_mgr_tenure[team] = (ms_name, ten[1], ten[2] + 1)
                else:
                    self.team_mgr_tenure[team] = (ms_name, m_date, 1)


def build_feature_matrix(
    matches: pd.DataFrame,
    tm_tables: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    save_dir: str | None = None,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, Any]]:
    """
    Build the full leakage-free feature matrix for training & evaluation.

    Returns:
        features_df: DataFrame containing metadata, targets, pure features, market features
        pure_feature_cols: Feature list WITHOUT any betting odds
        market_feature_cols: Full feature list (pure + de-vigged odds)
        inference_state: Serializable dict containing Elo, rolling histories, Dixon-Coles, player snapshot
    """
    matches = matches.sort_values(["match_date", "league", "home_team", "away_team"]).reset_index(drop=True)
    logger.info("Building features chronologically for %d matches...", len(matches))

    # 1. Core chronological tracker (Elo, rolling form, venue, travel, standings, H2H, refs, managers)
    tracker = FeatureStateTracker(cfg)
    rows_out: list[dict[str, Any]] = []
    for rec in matches.to_dict(orient="records"):
        rows_out.append(tracker.extract_prematch_features(rec))
        tracker.update(rec)
    feat_df = pd.DataFrame(rows_out, index=matches.index)

    # 2. Expanding-window Dixon-Coles features (zero leakage!)
    dc_cfg = cfg["features"].get("dixon_coles", {})
    dc_models: dict[str, DixonColesModel] = {}
    if dc_cfg.get("enabled", True):
        logger.info("Computing expanding-window Dixon-Coles features...")
        dc_df, dc_models = compute_expanding_dixon_coles_features(
            matches=matches,
            xi=float(dc_cfg.get("xi", 0.002)),
            min_history_days=int(dc_cfg.get("min_history_days", 180)),
            refit_interval_days=int(dc_cfg.get("refit_interval_days", 30)),
        )
        feat_df = pd.concat([feat_df, dc_df], axis=1)

    # 3. Transfermarkt player / lineup / valuation / fatigue features
    player_df, player_state = build_player_lineup_features(
        matches=matches,
        tm_tables=tm_tables,
        rolling_games=int(cfg["features"].get("player_rolling_games", 10)),
    )
    feat_df = pd.concat([feat_df, player_df], axis=1)

    # 4. Pre-match de-vigged Market / Odds features
    odds_df = _compute_odds_features(matches)
    odds_df["mkt_vs_elo_diff_home"] = odds_df["mkt_prob_home"] - feat_df["elo_expected_home"]
    if "dc_prob_home" in feat_df.columns:
        odds_df["mkt_vs_dc_diff_home"] = odds_df["mkt_prob_home"] - feat_df["dc_prob_home"]
    feat_df = pd.concat([feat_df, odds_df], axis=1)

    # 5. Targets & metadata (strictly separated from feature lists!)
    result_map = {"H": 0, "D": 1, "A": 2}
    meta_df = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "match_date": matches["match_date"],
            "season": matches["season"],
            "home_team": matches["home_team"],
            "away_team": matches["away_team"],
            "home_goals": matches["home_goals"].astype(float),
            "away_goals": matches["away_goals"].astype(float),
            "result": matches["result"],
            "target_1x2": matches["result"].map(result_map).astype(int),
            "target_over25": ((matches["home_goals"] + matches["away_goals"]) >= 3).astype(int),
            "target_btts": ((matches["home_goals"] >= 1) & (matches["away_goals"] >= 1)).astype(int),
            # Keep closing/main odds columns ONLY for out-of-sample ROI backtest evaluation
            "eval_odds_h": (
                matches["PSH"].combine_first(matches["B365H"])
                if ("PSH" in matches.columns and "B365H" in matches.columns)
                else matches["PSH"] if "PSH" in matches.columns else matches.get("B365H", np.nan)
            ),
            "eval_odds_d": (
                matches["PSD"].combine_first(matches["B365D"])
                if ("PSD" in matches.columns and "B365D" in matches.columns)
                else matches["PSD"] if "PSD" in matches.columns else matches.get("B365D", np.nan)
            ),
            "eval_odds_a": (
                matches["PSA"].combine_first(matches["B365A"])
                if ("PSA" in matches.columns and "B365A" in matches.columns)
                else matches["PSA"] if "PSA" in matches.columns else matches.get("B365A", np.nan)
            ),
            "eval_odds_max_h": matches.get("MaxH", np.nan),
            "eval_odds_max_d": matches.get("MaxD", np.nan),
            "eval_odds_max_a": matches.get("MaxA", np.nan),
            "eval_odds_close_h": matches.get("PSCH", np.nan),
            "eval_odds_close_d": matches.get("PSCD", np.nan),
            "eval_odds_close_a": matches.get("PSCA", np.nan),
        },
        index=matches.index,
    )

    full_df = pd.concat([meta_df, feat_df], axis=1)

    # Identify feature lists & drop all-NaN columns (e.g. if an optional source was disabled)
    all_feat_candidates = [c for c in feat_df.columns]
    usable_cols = [c for c in all_feat_candidates if c in CATEGORICAL_COLS or feat_df[c].notna().any()]

    pure_feature_cols = [c for c in usable_cols if c not in MARKET_COLS]
    market_feature_cols = list(usable_cols)

    # Build serializable inference state snapshot
    inference_state = {
        "tracker": tracker,
        "dc_models": {k: v.to_dict() for k, v in dc_models.items()},
        "player_state": player_state,
        "known_teams": sorted(set(matches["home_team"]) | set(matches["away_team"])),
        "known_leagues": sorted(matches["league"].unique().tolist()),
        "known_referees": sorted(set(matches["referee"].dropna().astype(str).tolist())),
        "feature_medians": {
            c: float(full_df[c].median())
            for c in market_feature_cols
            if c not in CATEGORICAL_COLS and full_df[c].notna().any()
        },
        "last_match_date": str(matches["match_date"].max().date()),
    }

    if save_dir is not None:
        out_path = ensure_dir(save_dir)
        full_df.to_parquet(out_path / "features.parquet", index=False)
        joblib.dump(inference_state, out_path / "inference_state.joblib", compress=3)
        logger.info("Saved features.parquet (%d rows, %d pure cols, %d market cols)", len(full_df), len(pure_feature_cols), len(market_feature_cols))

    return full_df, pure_feature_cols, market_feature_cols, inference_state

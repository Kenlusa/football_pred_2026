"""
Pre-match inference engine (`FootballPredictor`).
Loads a saved model bundle and generates rich predictions for either a single match
or a batch of matches using strictly pre-match data (date, time, referee, optional odds,
optional confirmed lineups, managers, venue, etc.).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.team_mapping import resolve_single_team
from src.features.builder import FeatureStateTracker, MARKET_COLS
from src.features.dixon_coles import DixonColesModel, derive_markets_from_matrix, score_matrix_from_lambdas
from src.models.ensemble import AuxiliaryHeads, MatchOutcomeEnsemble
from src.utils import devig_power, get_logger, kelly_stake

logger = get_logger(__name__)


def _score_xi_from_snapshot(
    player_state: dict[str, Any],
    team: str,
    match_date: pd.Timestamp,
    xi_override: list[str] | str | None = None,
) -> dict[str, float]:
    """Build player/XI features from the saved snapshot using confirmed XI override or last known XI."""
    if not player_state or not player_state.get("available", False):
        return {}

    t2c = player_state.get("team_to_club_id", {})
    cid = t2c.get(team)
    profiles = player_state.get("player_profiles", {})
    name_to_id = player_state.get("player_name_to_id", {})

    pids: list[int] = []
    if xi_override:
        names = [x.strip() for x in xi_override.split(",")] if isinstance(xi_override, str) else list(xi_override)
        for nm in names:
            key = nm.lower().strip()
            if key in name_to_id:
                pids.append(name_to_id[key])
            else:
                # Lightweight substring match fallback
                hit = next((pid for pnm, pid in name_to_id.items() if key in pnm or pnm in key), None)
                if hit is not None:
                    pids.append(hit)

    if not pids and cid is not None:
        pids = list(player_state.get("club_last_xi", {}).get(int(cid), []))

    if not pids:
        return {}

    vals, ages, heights = [], [], []
    att_v = mid_v = def_v = gk_v = 0.0
    has_att = has_mid = has_def = has_gk = False
    sum_g = sum_a = sum_c = sum_m = 0.0
    m7_l, m14_l, m30_l = [], [], []

    for pid in pids:
        prof = profiles.get(str(pid))
        if not prof:
            continue
        v = prof.get("value_eur")
        if v is not None and math.isfinite(float(v)):
            vf = float(v)
            vals.append(vf)
            b = prof.get("pos_bucket", "mid")
            if b == "att":
                att_v += vf
                has_att = True
            elif b == "mid":
                mid_v += vf
                has_mid = True
            elif b == "def":
                def_v += vf
                has_def = True
            elif b == "gk":
                gk_v += vf
                has_gk = True

        dob = prof.get("dob")
        if dob:
            age = (match_date - pd.Timestamp(dob)).days / 365.25
            if 15 <= age <= 48:
                ages.append(age)
        h = prof.get("height")
        if h is not None and math.isfinite(float(h)):
            heights.append(float(h))

        sum_g += float(prof.get("form_g", 0.0))
        sum_a += float(prof.get("form_a", 0.0))
        sum_c += float(prof.get("form_c", 0.0))
        sum_m += float(prof.get("form_m", 0.0))

        m7 = m14 = m30 = 0.0
        for dt_s, mins in prof.get("recent_mins", []):
            dd = (match_date - pd.Timestamp(dt_s)).days
            if 0 < dd <= 7:
                m7 += mins
            if 0 < dd <= 14:
                m14 += mins
            if 0 < dd <= 30:
                m30 += mins
        m7_l.append(m7)
        m14_l.append(m14)
        m30_l.append(m30)

    tot_val = float(sum(vals)) if len(vals) >= 5 else np.nan
    avg_val = float(np.mean(vals)) if len(vals) >= 5 else np.nan
    max_share = float(max(vals) / tot_val) if (math.isfinite(tot_val) and tot_val > 0) else np.nan

    prev_xi = set(player_state.get("club_last_xi", {}).get(int(cid), [])) if cid is not None else set()
    curr_xi = set(pids)
    continuity = (len(curr_xi & prev_xi) / max(1, len(curr_xi | prev_xi))) if (prev_xi and xi_override) else (1.0 if prev_xi else np.nan)

    club_ga = player_state.get("club_recent_ga", {}).get(int(cid), {}) if cid is not None else {}
    tot_ga = sum(club_ga.values())
    missing_ga = float(np.clip(1.0 - sum(club_ga.get(p, 0.0) for p in curr_xi) / tot_ga, 0.0, 1.0)) if tot_ga > 0.5 else np.nan

    scale = 90.0 / max(90.0, sum_m) if sum_m > 0 else np.nan
    squad_size = player_state.get("club_squad_size", {}).get(int(cid), np.nan) if cid is not None else np.nan

    return {
        "xi_value_eur": tot_val,
        "xi_avg_value": avg_val,
        "xi_max_value_share": max_share,
        "xi_att_val": att_v if has_att else np.nan,
        "xi_mid_val": mid_v if has_mid else np.nan,
        "xi_def_val": def_v if has_def else np.nan,
        "xi_gk_val": gk_v if has_gk else np.nan,
        "xi_avg_age": float(np.mean(ages)) if len(ages) >= 5 else np.nan,
        "xi_avg_height": float(np.mean(heights)) if len(heights) >= 5 else np.nan,
        "xi_continuity": continuity,
        "captain_kept": 1.0 if not xi_override else np.nan,
        "missing_ga_share": missing_ga,
        "xi_form_goals90": sum_g * scale if math.isfinite(scale) else np.nan,
        "xi_form_assists90": sum_a * scale if math.isfinite(scale) else np.nan,
        "xi_form_cards90": sum_c * scale if math.isfinite(scale) else np.nan,
        "xi_min_7d": float(np.mean(m7_l)) if m7_l else np.nan,
        "xi_min_14d": float(np.mean(m14_l)) if m14_l else np.nan,
        "xi_min_30d": float(np.mean(m30_l)) if m30_l else np.nan,
        "squad_size": squad_size,
    }


class FootballPredictor:
    """Self-contained predictor loaded from a saved `football_pred_bundle` directory."""

    def __init__(self, bundle_dir: str | Path = "models/football_pred_bundle"):
        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.exists():
            raise FileNotFoundError(f"Model bundle not found at: {self.bundle_dir}")

        with open(self.bundle_dir / "bundle_info.json", "r", encoding="utf-8") as f:
            self.info = json.load(f)

        state = joblib.load(self.bundle_dir / "inference_state.joblib")
        self.tracker: FeatureStateTracker = state["tracker"]
        self.dc_models: dict[str, DixonColesModel] = {
            k: DixonColesModel.from_dict(v) for k, v in state.get("dc_models", {}).items()
        }
        self.player_state: dict[str, Any] = state.get("player_state", {"available": False})
        self.known_teams: list[str] = state.get("known_teams", [])
        self.known_leagues: list[str] = state.get("known_leagues", [])
        self.last_match_date: str = state.get("last_match_date", "unknown")

        self.ensembles: dict[str, MatchOutcomeEnsemble] = {}
        for track in self.info.get("tracks", []):
            if (self.bundle_dir / track / "meta.joblib").exists():
                self.ensembles[track] = MatchOutcomeEnsemble.load(self.bundle_dir, track)

        self.aux_heads: AuxiliaryHeads | None = AuxiliaryHeads.load(self.bundle_dir)
        logger.info(
            "Loaded FootballPredictor (tracks=%s, teams=%d, data up to %s)",
            list(self.ensembles.keys()),
            len(self.known_teams),
            self.last_match_date,
        )

    def _build_single_feature_row(self, fixture: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Convert a user fixture dict into the exact feature dict expected by the trained models."""
        home_raw = str(fixture["home_team"])
        away_raw = str(fixture["away_team"])
        home = resolve_single_team(home_raw, self.known_teams) or home_raw
        away = resolve_single_team(away_raw, self.known_teams) or away_raw

        league = fixture.get("league")
        if not league or pd.isna(league):
            league = self.tracker.team_league.get(home) or self.tracker.team_league.get(away) or (self.known_leagues[0] if self.known_leagues else "E0")
        league = str(league).strip()

        m_date = pd.Timestamp(fixture.get("date") or fixture.get("match_date") or pd.Timestamp.today().normalize())
        season = str(fixture.get("season") or self.tracker.latest_season.get(league, "2026-27"))

        row_in: dict[str, Any] = {
            "league": league,
            "season": season,
            "home_team": home,
            "away_team": away,
            "match_date": m_date,
            "kickoff_time": fixture.get("time") or fixture.get("kickoff_time"),
            "referee": fixture.get("referee"),
            "home_club_manager_name": fixture.get("home_manager"),
            "away_club_manager_name": fixture.get("away_manager"),
            "stadium_capacity": fixture.get("stadium_capacity"),
            "home_lat": fixture.get("home_lat"),
            "home_lon": fixture.get("home_lon"),
            "away_lat": fixture.get("away_lat"),
            "away_lon": fixture.get("away_lon"),
            "away_travel_km": fixture.get("away_travel_km"),
        }

        feat = self.tracker.extract_prematch_features(row_in, dc_models=self.dc_models)

        # Player / XI features from snapshot (supports optional confirmed XI!)
        h_p = _score_xi_from_snapshot(self.player_state, home, m_date, fixture.get("home_xi"))
        a_p = _score_xi_from_snapshot(self.player_state, away, m_date, fixture.get("away_xi"))
        for k, v in h_p.items():
            feat[f"home_{k}"] = v
        for k, v in a_p.items():
            feat[f"away_{k}"] = v
        if h_p and a_p:
            hv, av = h_p.get("xi_value_eur", np.nan), a_p.get("xi_value_eur", np.nan)
            if math.isfinite(hv) and math.isfinite(av) and hv > 0 and av > 0:
                feat["xi_value_log_ratio"] = math.log(hv / av)
            if math.isfinite(h_p.get("xi_avg_age", np.nan)) and math.isfinite(a_p.get("xi_avg_age", np.nan)):
                feat["xi_age_diff"] = h_p["xi_avg_age"] - a_p["xi_avg_age"]
            if math.isfinite(h_p.get("xi_avg_height", np.nan)) and math.isfinite(a_p.get("xi_avg_height", np.nan)):
                feat["xi_height_diff"] = h_p["xi_avg_height"] - a_p["xi_avg_height"]
            if math.isfinite(h_p.get("xi_form_goals90", np.nan)) and math.isfinite(a_p.get("xi_form_goals90", np.nan)):
                feat["xi_form_ga90_diff"] = (h_p["xi_form_goals90"] + h_p["xi_form_assists90"]) - (a_p["xi_form_goals90"] + a_p["xi_form_assists90"])
            if math.isfinite(h_p.get("xi_min_14d", np.nan)) and math.isfinite(a_p.get("xi_min_14d", np.nan)):
                feat["xi_fatigue_diff_14d"] = h_p["xi_min_14d"] - a_p["xi_min_14d"]

        # Optional pre-match odds features
        for mc in MARKET_COLS:
            feat[mc] = np.nan

        oh, od, oa = fixture.get("odds_h"), fixture.get("odds_d"), fixture.get("odds_a")
        has_odds = all(v is not None and pd.notna(v) and float(v) > 1.0 for v in (oh, od, oa))
        if has_odds:
            odds_arr = np.array([float(oh), float(od), float(oa)], dtype=float)
            imp = devig_power(odds_arr)
            feat["mkt_prob_home"] = float(imp[0])
            feat["mkt_prob_draw"] = float(imp[1])
            feat["mkt_prob_away"] = float(imp[2])
            feat["mkt_pinn_home"] = float(imp[0])
            feat["mkt_pinn_draw"] = float(imp[1])
            feat["mkt_pinn_away"] = float(imp[2])
            feat["mkt_b365_home"] = float(imp[0])
            feat["mkt_b365_draw"] = float(imp[1])
            feat["mkt_b365_away"] = float(imp[2])
            feat["mkt_overround"] = float(np.sum(1.0 / odds_arr) - 1.0)
            feat["mkt_entropy"] = float(-np.sum(imp * np.log(np.clip(imp, 1e-12, 1.0))))
            feat["mkt_home_minus_away_prob"] = float(imp[0] - imp[2])
            feat["mkt_vs_elo_diff_home"] = float(imp[0] - feat.get("elo_expected_home", imp[0]))
            if "dc_prob_home" in feat and pd.notna(feat["dc_prob_home"]):
                feat["mkt_vs_dc_diff_home"] = float(imp[0] - feat["dc_prob_home"])

        o25, u25 = fixture.get("odds_over25"), fixture.get("odds_under25")
        if o25 is not None and u25 is not None and pd.notna(o25) and pd.notna(u25) and float(o25) > 1.0 and float(u25) > 1.0:
            p_ou = devig_power(np.array([float(o25), float(u25)]))
            feat["mkt_prob_over25"] = float(p_ou[0])
            feat["mkt_prob_under25"] = float(p_ou[1])

        if fixture.get("ah_line") is not None and pd.notna(fixture.get("ah_line")):
            feat["mkt_ah_line"] = float(fixture["ah_line"])

        meta = {
            "home_team": home,
            "away_team": away,
            "home_team_input": home_raw,
            "away_team_input": away_raw,
            "league": league,
            "date": str(m_date.date()),
            "time": fixture.get("time") or fixture.get("kickoff_time") or "",
            "referee": fixture.get("referee") or "",
            "has_odds": has_odds,
            "odds_h": float(oh) if has_odds else None,
            "odds_d": float(od) if has_odds else None,
            "odds_a": float(oa) if has_odds else None,
            "unknown_home": home not in self.known_teams,
            "unknown_away": away not in self.known_teams,
        }
        return feat, meta

    def predict_one(self, fixture: dict[str, Any], track: str = "auto") -> dict[str, Any]:
        """Predict a single upcoming fixture dict."""
        return self.predict_batch([fixture], track=track)[0]

    def predict_batch(self, fixtures: list[dict[str, Any]] | pd.DataFrame, track: str = "auto") -> list[dict[str, Any]]:
        """Predict a list or DataFrame of upcoming fixtures."""
        if isinstance(fixtures, pd.DataFrame):
            fixture_list = fixtures.to_dict(orient="records")
        else:
            fixture_list = list(fixtures)
        if not fixture_list:
            return []

        feats, metas = zip(*(self._build_single_feature_row(fx) for fx in fixture_list))
        df_feat = pd.DataFrame(list(feats))

        # Ensure every required column exists in df_feat
        all_req = set()
        for ens in self.ensembles.values():
            all_req.update(ens.feature_cols)
        if self.aux_heads is not None:
            all_req.update(self.aux_heads.feature_cols)
        for c in all_req:
            if c not in df_feat.columns:
                df_feat[c] = np.nan

        # Run ensembles
        track_probs: dict[str, np.ndarray] = {}
        for tname, ens in self.ensembles.items():
            track_probs[tname] = ens.predict_proba(df_feat)

        aux_out = self.aux_heads.predict(df_feat) if self.aux_heads is not None else {}

        labels = ["H", "D", "A"]
        label_names = ["Home Win", "Draw", "Away Win"]
        results: list[dict[str, Any]] = []

        for i, meta in enumerate(metas):
            # Pick track
            if track == "auto":
                chosen_track = "market" if (meta["has_odds"] and "market" in track_probs) else ("pure" if "pure" in track_probs else next(iter(track_probs)))
            elif track in track_probs:
                chosen_track = track
            else:
                chosen_track = next(iter(track_probs))

            p = track_probs[chosen_track][i]
            p = np.clip(p, 1e-6, 1.0)
            p = p / p.sum()
            best_k = int(np.argmax(p))

            # Expected goals & derived scoreline matrix
            lam_h = float(aux_out["lambda_home"][i]) if "lambda_home" in aux_out else float(df_feat.at[i, "dc_lam_home"]) if pd.notna(df_feat.at[i, "dc_lam_home"]) else 1.40
            lam_a = float(aux_out["lambda_away"][i]) if "lambda_away" in aux_out else float(df_feat.at[i, "dc_lam_away"]) if pd.notna(df_feat.at[i, "dc_lam_away"]) else 1.15
            dc_m = self.dc_models.get(meta["league"])
            rho = dc_m.rho if dc_m is not None else -0.05
            mat = score_matrix_from_lambdas(lam_h, lam_a, rho=rho, max_goals=8)
            derived = derive_markets_from_matrix(mat)

            # Blend Over 2.5 and BTTS binary classifiers with Poisson-derived probabilities
            p_o25 = float(derived["prob_over_25"])
            if "prob_over25_clf" in aux_out:
                p_o25 = 0.55 * float(aux_out["prob_over25_clf"][i]) + 0.45 * p_o25
            p_btts = float(derived["prob_btts_yes"])
            if "prob_btts_clf" in aux_out:
                p_btts = 0.55 * float(aux_out["prob_btts_clf"][i]) + 0.45 * p_btts

            # Optional value-edge & Kelly analysis if user supplied bookmaker odds
            value_analysis: dict[str, Any] = {}
            if meta["has_odds"]:
                odds_arr = np.array([meta["odds_h"], meta["odds_d"], meta["odds_a"]], dtype=float)
                imp = devig_power(odds_arr)
                pure_p = track_probs["pure"][i] if "pure" in track_probs else p
                best_edge = -1.0
                best_pick = None
                for k in range(3):
                    edge = float(pure_p[k] - imp[k])
                    ev = float(pure_p[k] * odds_arr[k] - 1.0)
                    value_analysis[labels[k]] = {
                        "odds": round(float(odds_arr[k]), 3),
                        "implied_prob": round(float(imp[k]), 4),
                        "pure_model_edge": round(edge, 4),
                        "ev": round(ev, 4),
                        "kelly_quarter_pct": round(100.0 * kelly_stake(float(pure_p[k]), float(odds_arr[k]), fraction=0.25, cap=0.05), 2),
                    }
                    if edge > best_edge and ev > 0:
                        best_edge = edge
                        best_pick = labels[k]
                value_analysis["best_value_pick"] = best_pick if best_edge >= 0.03 else "NO_VALUE"

            row_f = df_feat.iloc[i]
            context_notes = {
                "home_elo": round(float(row_f["home_elo"]), 1) if pd.notna(row_f.get("home_elo")) else None,
                "away_elo": round(float(row_f["away_elo"]), 1) if pd.notna(row_f.get("away_elo")) else None,
                "elo_diff_adj": round(float(row_f["elo_diff"]), 1) if pd.notna(row_f.get("elo_diff")) else None,
                "home_rest_days": float(row_f["home_rest_days"]) if pd.notna(row_f.get("home_rest_days")) else None,
                "away_rest_days": float(row_f["away_rest_days"]) if pd.notna(row_f.get("away_rest_days")) else None,
                "away_travel_km": round(float(row_f["away_travel_km"]), 0) if pd.notna(row_f.get("away_travel_km")) else None,
                "ref_yellows_pg": round(float(row_f["ref_yellows_pg"]), 2) if pd.notna(row_f.get("ref_yellows_pg")) else None,
                "xi_value_ratio": round(float(math.exp(row_f["xi_value_log_ratio"])), 2) if pd.notna(row_f.get("xi_value_log_ratio")) else None,
                "home_form_ppg_5": round(float(row_f["home_pts_r5"]), 2) if pd.notna(row_f.get("home_pts_r5")) else None,
                "away_form_ppg_5": round(float(row_f["away_pts_r5"]), 2) if pd.notna(row_f.get("away_pts_r5")) else None,
            }

            warnings_list = []
            if meta["unknown_home"]:
                warnings_list.append(f"Team '{meta['home_team_input']}' not seen in training history; using league baseline.")
            if meta["unknown_away"]:
                warnings_list.append(f"Team '{meta['away_team_input']}' not seen in training history; using league baseline.")

            res = {
                "match": f"{meta['home_team']} vs {meta['away_team']}",
                "date": meta["date"],
                "time": meta["time"],
                "league": meta["league"],
                "referee": meta["referee"],
                "track_used": chosen_track,
                "prediction": labels[best_k],
                "prediction_label": label_names[best_k],
                "confidence": round(float(p[best_k]), 4),
                "prob_home": round(float(p[0]), 4),
                "prob_draw": round(float(p[1]), 4),
                "prob_away": round(float(p[2]), 4),
                "fair_odds_home": round(1.0 / max(1e-4, float(p[0])), 2),
                "fair_odds_draw": round(1.0 / max(1e-4, float(p[1])), 2),
                "fair_odds_away": round(1.0 / max(1e-4, float(p[2])), 2),
                "double_chance_1x": round(float(p[0] + p[1]), 4),
                "double_chance_x2": round(float(p[1] + p[2]), 4),
                "double_chance_12": round(float(p[0] + p[2]), 4),
                "expected_home_goals": round(lam_h, 2),
                "expected_away_goals": round(lam_a, 2),
                "expected_total_goals": round(lam_h + lam_a, 2),
                "prob_over_15": round(float(derived["prob_over_15"]), 4),
                "prob_over_25": round(p_o25, 4),
                "prob_under_25": round(1.0 - p_o25, 4),
                "prob_over_35": round(float(derived["prob_over_35"]), 4),
                "prob_btts_yes": round(p_btts, 4),
                "top_scorelines": derived["top_scores"],
                "pure_track_probs": (
                    {
                        "H": round(float(track_probs["pure"][i][0]), 4),
                        "D": round(float(track_probs["pure"][i][1]), 4),
                        "A": round(float(track_probs["pure"][i][2]), 4),
                    }
                    if "pure" in track_probs
                    else None
                ),
                "value_analysis": value_analysis if value_analysis else None,
                "context": context_notes,
                "warnings": warnings_list,
            }
            results.append(res)

        return results

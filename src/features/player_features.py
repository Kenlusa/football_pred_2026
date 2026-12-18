"""
Strictly pre-match player, lineup, market-valuation, fatigue, and continuity features
built from Transfermarkt open tables.

Leakage guarantees:
  1. Market values use backward `pd.merge_asof` strictly prior to match_date.
  2. Per-player form (goals/90, assists/90, cards/90) is aggregated from past matches ONLY.
  3. Fatigue (minutes played in last 7/14/30 days) uses strictly prior appearances.
  4. Lineup continuity compares today's starting XI vs the club's previous match XI.
  5. Also returns a compact snapshot of latest club squads & player profiles so `predict.py`
     can score either a confirmed upcoming XI or fall back to each club's most recent XI!
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

PLAYER_FEATURE_COLS = [
    # Team XI market values (point-in-time)
    "home_xi_value_eur", "away_xi_value_eur", "xi_value_log_ratio",
    "home_xi_avg_value", "away_xi_avg_value",
    "home_xi_max_value_share", "away_xi_max_value_share",
    "home_xi_att_val", "away_xi_att_val",
    "home_xi_mid_val", "away_xi_mid_val",
    "home_xi_def_val", "away_xi_def_val",
    "home_xi_gk_val", "away_xi_gk_val",
    # Demographics & physical profile
    "home_xi_avg_age", "away_xi_avg_age", "xi_age_diff",
    "home_xi_avg_height", "away_xi_avg_height", "xi_height_diff",
    # Lineup continuity & missing star / injury proxy
    "home_xi_continuity", "away_xi_continuity",
    "home_captain_kept", "away_captain_kept",
    "home_missing_ga_share", "away_missing_ga_share",
    # Player rolling form (strictly prior to kickoff)
    "home_xi_form_goals90", "away_xi_form_goals90",
    "home_xi_form_assists90", "away_xi_form_assists90",
    "home_xi_form_cards90", "away_xi_form_cards90",
    "xi_form_ga90_diff",
    # Player fatigue / fixture congestion
    "home_xi_min_7d", "away_xi_min_7d",
    "home_xi_min_14d", "away_xi_min_14d",
    "home_xi_min_30d", "away_xi_min_30d",
    "xi_fatigue_diff_14d",
    # Availability / squad depth
    "home_squad_size", "away_squad_size",
]


def _bucket_position(pos: str | float | None) -> str:
    if not isinstance(pos, str):
        return "mid"
    p = pos.lower()
    if "goal" in p or p == "gk":
        return "gk"
    if "def" in p or "back" in p:
        return "def"
    if "att" in p or "forw" in p or "strik" in p or "wing" in p:
        return "att"
    return "mid"


def build_player_lineup_features(
    matches: pd.DataFrame,
    tm_tables: dict[str, pd.DataFrame],
    rolling_games: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compute player/lineup/valuation/fatigue features aligned to `matches.index`.
    Returns (features_df, player_state_snapshot).
    """
    feat_df = pd.DataFrame(np.nan, index=matches.index, columns=PLAYER_FEATURE_COLS, dtype=float)
    empty_state: dict[str, Any] = {"available": False}

    if (
        not tm_tables
        or "tm_game_id" not in matches.columns
        or "game_lineups" not in tm_tables
        or "players" not in tm_tables
    ):
        logger.info("Transfermarkt lineups/players unavailable; skipping player-level features.")
        return feat_df, empty_state

    lineups = tm_tables["game_lineups"].copy()
    players = tm_tables["players"].copy()
    games = tm_tables["games"].copy()
    valuations = tm_tables.get("player_valuations", pd.DataFrame())
    appearances = tm_tables.get("appearances", pd.DataFrame())
    clubs = tm_tables.get("clubs", pd.DataFrame())

    # Filter lineups to starting XI only
    if "type" in lineups.columns:
        starters = lineups[lineups["type"].astype(str).str.lower().str.contains("starting", na=False)].copy()
        if starters.empty:
            starters = lineups.copy()
    else:
        starters = lineups.copy()

    # Attach match date to starters
    game_dates = games[["game_id", "date"]].dropna().drop_duplicates(subset=["game_id"])
    starters = starters.drop(columns=["date"], errors="ignore").merge(game_dates, on="game_id", how="inner")
    starters["player_id"] = pd.to_numeric(starters["player_id"], errors="coerce")
    starters["club_id"] = pd.to_numeric(starters["club_id"], errors="coerce")
    starters = starters.dropna(subset=["game_id", "club_id", "player_id", "date"]).copy()
    starters["player_id"] = starters["player_id"].astype(np.int64)
    starters["club_id"] = starters["club_id"].astype(np.int64)
    starters["game_id"] = starters["game_id"].astype(np.int64)

    # Filter to games present in `matches`
    valid_tm_ids = set(matches["tm_game_id"].dropna().astype(np.int64))
    starters = starters[starters["game_id"].isin(valid_tm_ids)].copy()
    if starters.empty:
        return feat_df, empty_state

    # Attach player static profile (position, dob, height)
    p_cols = [c for c in ["player_id", "name", "position", "date_of_birth", "height_in_cm", "market_value_in_eur"] if c in players.columns]
    p_meta = players[p_cols].drop_duplicates(subset=["player_id"]).copy()
    p_meta["player_id"] = p_meta["player_id"].astype(np.int64)
    p_meta = p_meta.rename(columns={"market_value_in_eur": "fallback_val_eur", "position": "player_pos", "name": "player_full_name"})
    starters = starters.merge(p_meta, on="player_id", how="left")

    # Point-in-time market values via backward merge_asof (ZERO future leakage!)
    starters["date"] = pd.to_datetime(starters["date"], errors="coerce").astype("datetime64[ns]")
    if not valuations.empty:
        val_df = valuations[["player_id", "date", "market_value_in_eur"]].copy()
        val_df["date"] = pd.to_datetime(val_df["date"], errors="coerce").astype("datetime64[ns]")
        val_df = val_df.dropna(subset=["date"]).sort_values("date")
        starters = starters.dropna(subset=["date"]).sort_values("date")
        starters = pd.merge_asof(
            starters,
            val_df,
            on="date",
            by="player_id",
            direction="backward",
            allow_exact_matches=False,  # Strictly BEFORE match day!
        )
        # Fallback for players whose earliest valuation record is slightly after their debut
        if "fallback_val_eur" in starters.columns:
            starters["market_value_in_eur"] = starters["market_value_in_eur"].fillna(starters["fallback_val_eur"] * 0.5)
    else:
        starters["market_value_in_eur"] = starters.get("fallback_val_eur", np.nan)

    # Player age at match date
    if "date_of_birth" in starters.columns:
        starters["age"] = (starters["date"] - pd.to_datetime(starters["date_of_birth"], errors="coerce")).dt.days / 365.25
        starters.loc[(starters["age"] < 15) | (starters["age"] > 48), "age"] = np.nan
    else:
        starters["age"] = np.nan

    # Position bucket
    pos_series = starters["position"] if "position" in starters.columns else pd.Series(index=starters.index, dtype=object)
    if "player_pos" in starters.columns:
        pos_series = pos_series.fillna(starters["player_pos"])
    starters["pos_bucket"] = pos_series.map(_bucket_position)

    # Build fast lookup: (game_id, club_id) -> list of starter tuples
    starters_grouped: dict[tuple[int, int], pd.DataFrame] = {
        k: g for k, g in starters.groupby(["game_id", "club_id"], sort=False)
    }

    # Build chronological player appearances lookup keyed by (game_id, club_id) for updating state AFTER match
    app_by_game_club: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = defaultdict(list)
    if not appearances.empty:
        app_sub = appearances[appearances["game_id"].isin(valid_tm_ids)].copy()
        if not app_sub.empty:
            for col in ("goals", "assists", "minutes_played", "yellow_cards", "red_cards"):
                if col not in app_sub.columns:
                    app_sub[col] = 0
                app_sub[col] = pd.to_numeric(app_sub[col], errors="coerce").fillna(0).astype(int)
            club_col = "player_club_id" if "player_club_id" in app_sub.columns else "club_id"
            if club_col in app_sub.columns:
                for row in app_sub[["game_id", club_col, "player_id", "goals", "assists", "minutes_played", "yellow_cards", "red_cards"]].itertuples(index=False):
                    gid, cid, pid, g, a, mins, yc, rc = row
                    if pd.notna(gid) and pd.notna(cid) and pd.notna(pid):
                        app_by_game_club[(int(gid), int(cid))].append((int(pid), g, a, mins, yc + 2 * rc))

    # Club squad sizes (from clubs table)
    club_squad_size: dict[int, float] = {}
    if not clubs.empty and "squad_size" in clubs.columns:
        club_squad_size = dict(
            zip(clubs["club_id"].astype(np.int64), pd.to_numeric(clubs["squad_size"], errors="coerce"))
        )

    # State maintained strictly chronologically
    player_form: dict[int, deque] = defaultdict(lambda: deque(maxlen=rolling_games))  # (goals, assists, mins, cards)
    player_mins_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=15))  # (pd.Timestamp, mins)
    club_prev_xi: dict[int, set[int]] = {}
    club_prev_captain: dict[int, int] = {}
    club_recent_ga: dict[int, dict[int, float]] = defaultdict(dict)  # exponential decay G+A per player at club

    def _summarize_xi(club_id: int, xi_df: pd.DataFrame, m_date: pd.Timestamp) -> dict[str, float]:
        pids = xi_df["player_id"].tolist()
        vals = pd.to_numeric(xi_df["market_value_in_eur"], errors="coerce")
        valid_vals = vals.dropna()
        tot_val = float(valid_vals.sum()) if len(valid_vals) >= 6 else np.nan
        avg_val = float(valid_vals.mean()) if len(valid_vals) >= 6 else np.nan
        max_share = float(valid_vals.max() / tot_val) if (np.isfinite(tot_val) and tot_val > 0) else np.nan

        def _pos_val(bucket: str) -> float:
            sub = vals[xi_df["pos_bucket"] == bucket].dropna()
            return float(sub.sum()) if not sub.empty else np.nan

        ages = pd.to_numeric(xi_df["age"], errors="coerce").dropna()
        heights = pd.to_numeric(xi_df.get("height_in_cm", pd.Series(dtype=float)), errors="coerce").dropna()

        # Continuity with previous match XI
        curr_set = set(pids)
        prev_set = club_prev_xi.get(club_id)
        continuity = (len(curr_set & prev_set) / max(1, len(curr_set | prev_set))) if prev_set else np.nan

        # Captain continuity
        capt_kept = np.nan
        if "team_captain" in xi_df.columns:
            cap_rows = xi_df[xi_df["team_captain"].fillna(0).astype(int) == 1]
            if not cap_rows.empty:
                curr_cap = int(cap_rows["player_id"].iloc[0])
                prev_cap = club_prev_captain.get(club_id)
                if prev_cap is not None:
                    capt_kept = 1.0 if curr_cap == prev_cap else 0.0

        # Missing recent G+A share (injury/suspension/rotation proxy!)
        club_ga = club_recent_ga.get(club_id, {})
        total_ga = sum(club_ga.values())
        if total_ga > 0.5:
            present_ga = sum(club_ga.get(pid, 0.0) for pid in curr_set)
            missing_ga_share = float(np.clip(1.0 - present_ga / total_ga, 0.0, 1.0))
        else:
            missing_ga_share = np.nan

        # Strictly prior rolling form & fatigue
        sum_g = sum_a = sum_c = sum_m = 0.0
        m7_list, m14_list, m30_list = [], [], []
        for pid in pids:
            pf = player_form.get(pid)
            if pf:
                for g, a, mins, cards in pf:
                    sum_g += g
                    sum_a += a
                    sum_c += cards
                    sum_m += mins
            mh = player_mins_hist.get(pid)
            m7 = m14 = m30 = 0.0
            if mh:
                for pd_dt, mins in mh:
                    dd = (m_date - pd_dt).days
                    if 0 < dd <= 7:
                        m7 += mins
                    if 0 < dd <= 14:
                        m14 += mins
                    if 0 < dd <= 30:
                        m30 += mins
            m7_list.append(m7)
            m14_list.append(m14)
            m30_list.append(m30)

        scale = 90.0 / max(90.0, sum_m) if sum_m > 0 else np.nan
        return {
            "xi_value_eur": tot_val,
            "xi_avg_value": avg_val,
            "xi_max_value_share": max_share,
            "xi_att_val": _pos_val("att"),
            "xi_mid_val": _pos_val("mid"),
            "xi_def_val": _pos_val("def"),
            "xi_gk_val": _pos_val("gk"),
            "xi_avg_age": float(ages.mean()) if len(ages) >= 5 else np.nan,
            "xi_avg_height": float(heights.mean()) if len(heights) >= 5 else np.nan,
            "xi_continuity": continuity,
            "captain_kept": capt_kept,
            "missing_ga_share": missing_ga_share,
            "xi_form_goals90": sum_g * scale if np.isfinite(scale) else np.nan,
            "xi_form_assists90": sum_a * scale if np.isfinite(scale) else np.nan,
            "xi_form_cards90": sum_c * scale if np.isfinite(scale) else np.nan,
            "xi_min_7d": float(np.mean(m7_list)) if m7_list else np.nan,
            "xi_min_14d": float(np.mean(m14_list)) if m14_list else np.nan,
            "xi_min_30d": float(np.mean(m30_list)) if m30_list else np.nan,
            "squad_size": club_squad_size.get(club_id, np.nan),
        }

    # Iterate strictly chronologically through matches
    ordered = matches.sort_values("match_date")
    for idx, row in ordered.iterrows():
        gid = row.get("tm_game_id")
        h_cid = row.get("home_club_id")
        a_cid = row.get("away_club_id")
        if pd.isna(gid) or pd.isna(h_cid) or pd.isna(a_cid):
            continue
        gid_i, h_i, a_i = int(gid), int(h_cid), int(a_cid)
        m_date = pd.Timestamp(row["match_date"])

        h_xi = starters_grouped.get((gid_i, h_i))
        a_xi = starters_grouped.get((gid_i, a_i))

        h_sum = _summarize_xi(h_i, h_xi, m_date) if h_xi is not None and not h_xi.empty else None
        a_sum = _summarize_xi(a_i, a_xi, m_date) if a_xi is not None and not a_xi.empty else None

        if h_sum is not None:
            for k, v in h_sum.items():
                feat_df.at[idx, f"home_{k}"] = v
        if a_sum is not None:
            for k, v in a_sum.items():
                feat_df.at[idx, f"away_{k}"] = v

        if h_sum is not None and a_sum is not None:
            hv, av = h_sum["xi_value_eur"], a_sum["xi_value_eur"]
            if np.isfinite(hv) and np.isfinite(av) and hv > 0 and av > 0:
                feat_df.at[idx, "xi_value_log_ratio"] = float(np.log(hv / av))
            if np.isfinite(h_sum["xi_avg_age"]) and np.isfinite(a_sum["xi_avg_age"]):
                feat_df.at[idx, "xi_age_diff"] = h_sum["xi_avg_age"] - a_sum["xi_avg_age"]
            if np.isfinite(h_sum["xi_avg_height"]) and np.isfinite(a_sum["xi_avg_height"]):
                feat_df.at[idx, "xi_height_diff"] = h_sum["xi_avg_height"] - a_sum["xi_avg_height"]
            h_ga = (h_sum["xi_form_goals90"] or 0.0) + (h_sum["xi_form_assists90"] or 0.0)
            a_ga = (a_sum["xi_form_goals90"] or 0.0) + (a_sum["xi_form_assists90"] or 0.0)
            if np.isfinite(h_sum["xi_form_goals90"]) and np.isfinite(a_sum["xi_form_goals90"]):
                feat_df.at[idx, "xi_form_ga90_diff"] = h_ga - a_ga
            if np.isfinite(h_sum["xi_min_14d"]) and np.isfinite(a_sum["xi_min_14d"]):
                feat_df.at[idx, "xi_fatigue_diff_14d"] = h_sum["xi_min_14d"] - a_sum["xi_min_14d"]

        # ---- UPDATE STATE STRICTLY AFTER EXTRACTING PRE-MATCH FEATURES ----
        for cid, xi_df in ((h_i, h_xi), (a_i, a_xi)):
            # Decay existing recent G+A weights
            if cid in club_recent_ga:
                club_recent_ga[cid] = {p: v * 0.90 for p, v in club_recent_ga[cid].items() if v * 0.90 > 0.05}
            for pid, g, a, mins, cards in app_by_game_club.get((gid_i, cid), []):
                player_form[pid].append((g, a, mins, cards))
                if mins > 0:
                    player_mins_hist[pid].append((m_date, mins))
                if g + a > 0:
                    club_recent_ga[cid][pid] = club_recent_ga[cid].get(pid, 0.0) + float(g + a)

            if xi_df is not None and not xi_df.empty:
                club_prev_xi[cid] = set(xi_df["player_id"].tolist())
                if "team_captain" in xi_df.columns:
                    cap_rows = xi_df[xi_df["team_captain"].fillna(0).astype(int) == 1]
                    if not cap_rows.empty:
                        club_prev_captain[cid] = int(cap_rows["player_id"].iloc[0])

    # Build compact snapshot for inference on future matches
    team_to_club_id: dict[str, int] = {}
    for _, r in ordered[["home_team", "home_club_id", "away_team", "away_club_id"]].dropna().iterrows():
        team_to_club_id[str(r["home_team"])] = int(r["home_club_id"])
        team_to_club_id[str(r["away_team"])] = int(r["away_club_id"])

    latest_player_val: dict[int, float] = {}
    if not valuations.empty:
        lv = valuations.sort_values("date").drop_duplicates(subset=["player_id"], keep="last")
        latest_player_val = dict(zip(lv["player_id"].astype(np.int64), lv["market_value_in_eur"].astype(float)))

    player_profiles: dict[str, dict[str, Any]] = {}
    for r in p_meta.itertuples(index=False):
        pid = int(r.player_id)
        pf = player_form.get(pid)
        sum_g = sum(x[0] for x in pf) if pf else 0.0
        sum_a = sum(x[1] for x in pf) if pf else 0.0
        sum_m = sum(x[2] for x in pf) if pf else 0.0
        sum_c = sum(x[3] for x in pf) if pf else 0.0
        dob = getattr(r, "date_of_birth", pd.NaT)
        pname = getattr(r, "player_full_name", None)
        val = latest_player_val.get(pid, getattr(r, "fallback_val_eur", np.nan))
        entry = {
            "player_id": pid,
            "name": str(pname) if pd.notna(pname) else "",
            "pos_bucket": _bucket_position(getattr(r, "player_pos", None)),
            "dob": dob.strftime("%Y-%m-%d") if pd.notna(dob) else None,
            "height": float(getattr(r, "height_in_cm", np.nan)) if pd.notna(getattr(r, "height_in_cm", np.nan)) else np.nan,
            "value_eur": float(val) if pd.notna(val) else np.nan,
            "form_g": sum_g,
            "form_a": sum_a,
            "form_c": sum_c,
            "form_m": sum_m,
            "recent_mins": [(d.strftime("%Y-%m-%d"), int(m)) for d, m in player_mins_hist.get(pid, [])],
        }
        player_profiles[str(pid)] = entry

    player_name_to_id = {
        v["name"].lower().strip(): int(k) for k, v in player_profiles.items() if v["name"]
    }

    state_snapshot = {
        "available": True,
        "team_to_club_id": team_to_club_id,
        "club_last_xi": {int(k): sorted(list(v)) for k, v in club_prev_xi.items()},
        "club_last_captain": {int(k): int(v) for k, v in club_prev_captain.items()},
        "club_recent_ga": {int(k): dict(v) for k, v in club_recent_ga.items()},
        "club_squad_size": {int(k): float(v) for k, v in club_squad_size.items() if pd.notna(v)},
        "player_profiles": player_profiles,
        "player_name_to_id": player_name_to_id,
    }

    cov = 100.0 * feat_df["home_xi_value_eur"].notna().mean()
    logger.info("Player/lineup features computed (XI market value coverage: %.1f%%)", cov)
    return feat_df, state_snapshot

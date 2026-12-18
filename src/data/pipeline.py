"""
Merge football-data.co.uk core matches with optional Transfermarkt (players, lineups,
valuations, managers, stadiums, attendance), Understat xG, and Stadium GPS coordinates.
All merges are strictly aligned on canonical team names and match date (tolerance +/- 1 day).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.external_sources import fetch_stadium_coordinates, fetch_understat_xg
from src.data.football_data_uk import fetch_football_data_uk
from src.data.team_mapping import build_name_map
from src.data.transfermarkt import fetch_transfermarkt_tables
from src.utils import ensure_dir, get_logger, haversine_km

logger = get_logger(__name__)


def _merge_matches_by_date_window(
    base: pd.DataFrame,
    other: pd.DataFrame,
    other_league_col: str,
    other_home_col: str,
    other_away_col: str,
    other_date_col: str,
    payload_cols: list[str],
    threshold: int = 84,
) -> pd.DataFrame:
    """
    Attach payload_cols from `other` onto `base` matching (league, home_team, away_team)
    and date within +/- 1 day (handles timezone / late-night fixture date differences).
    """
    if other is None or other.empty:
        return base

    out = base.copy()
    all_base_teams = pd.unique(pd.concat([out["home_team"], out["away_team"]], ignore_index=True))
    all_other_teams = pd.unique(pd.concat([other[other_home_col], other[other_away_col]], ignore_index=True))
    name_map = build_name_map(all_other_teams, all_base_teams, threshold=threshold)

    rhs = other[[other_league_col, other_date_col, other_home_col, other_away_col] + payload_cols].copy()
    rhs["_home"] = rhs[other_home_col].map(name_map)
    rhs["_away"] = rhs[other_away_col].map(name_map)
    rhs = rhs.dropna(subset=["_home", "_away", other_date_col]).copy()
    rhs["_date"] = pd.to_datetime(rhs[other_date_col]).dt.normalize()
    rhs["_league"] = rhs[other_league_col].astype(str)

    # First pass: exact date match
    lookup_cols = ["_league", "_date", "_home", "_away"]
    rhs_dedup = rhs.drop_duplicates(subset=lookup_cols, keep="last")
    exact_key = out[["match_id", "league", "match_date", "home_team", "away_team"]].copy()
    exact_key["_league"] = exact_key["league"].astype(str)
    exact_key["_date"] = exact_key["match_date"].dt.normalize()
    exact_key["_home"] = exact_key["home_team"]
    exact_key["_away"] = exact_key["away_team"]

    merged = exact_key[["match_id"] + lookup_cols].merge(
        rhs_dedup[lookup_cols + payload_cols], on=lookup_cols, how="left"
    )

    # Second pass: +/- 1 day for unmatched rows
    missing_mask = merged[payload_cols[0]].isna()
    if missing_mask.any():
        for offset in (-1, 1):
            still_missing = merged[payload_cols[0]].isna()
            if not still_missing.any():
                break
            probe = exact_key.loc[still_missing, ["match_id"] + lookup_cols].copy()
            probe["_date"] = probe["_date"] + pd.Timedelta(days=offset)
            fill = probe.merge(rhs_dedup[lookup_cols + payload_cols], on=lookup_cols, how="inner")
            if not fill.empty:
                fill = fill.drop_duplicates(subset=["match_id"], keep="first").set_index("match_id")
                idx_mask = merged["match_id"].isin(fill.index)
                for col in payload_cols:
                    merged.loc[idx_mask, col] = merged.loc[idx_mask, "match_id"].map(fill[col])

    # Attach to out using match_id alignment
    payload_indexed = merged.set_index("match_id")[payload_cols]
    for col in payload_cols:
        out[col] = out["match_id"].map(payload_indexed[col])
    return out


def _attach_stadium_gps(
    matches: pd.DataFrame,
    stadiums: pd.DataFrame,
    threshold: int = 80,
) -> pd.DataFrame:
    """Attach home stadium lat/lon and compute away-team Haversine travel distance (km)."""
    out = matches.copy()
    if stadiums is None or stadiums.empty:
        out["home_lat"] = np.nan
        out["home_lon"] = np.nan
        out["away_lat"] = np.nan
        out["away_lon"] = np.nan
        out["away_travel_km"] = np.nan
        return out

    cols_lower = {c.lower(): c for c in stadiums.columns}
    team_col = cols_lower.get("team")
    lat_col = cols_lower.get("latitude") or cols_lower.get("lat")
    lon_col = cols_lower.get("longitude") or cols_lower.get("lon") or cols_lower.get("lng")
    if not (team_col and lat_col and lon_col):
        out["home_lat"] = np.nan
        out["home_lon"] = np.nan
        out["away_lat"] = np.nan
        out["away_lon"] = np.nan
        out["away_travel_km"] = np.nan
        return out

    st = stadiums[[team_col, lat_col, lon_col]].dropna().copy()
    st[lat_col] = pd.to_numeric(st[lat_col], errors="coerce")
    st[lon_col] = pd.to_numeric(st[lon_col], errors="coerce")
    st = st.dropna().drop_duplicates(subset=[team_col], keep="first")

    all_teams = pd.unique(pd.concat([out["home_team"], out["away_team"]], ignore_index=True))
    tmap = build_name_map(st[team_col].astype(str).tolist(), all_teams, threshold=threshold)
    st["_team"] = st[team_col].astype(str).map(tmap)
    st = st.dropna(subset=["_team"]).drop_duplicates(subset=["_team"], keep="first")

    lat_map = dict(zip(st["_team"], st[lat_col]))
    lon_map = dict(zip(st["_team"], st[lon_col]))

    out["home_lat"] = out["home_team"].map(lat_map)
    out["home_lon"] = out["home_team"].map(lon_map)
    out["away_lat"] = out["away_team"].map(lat_map)
    out["away_lon"] = out["away_team"].map(lon_map)

    out["away_travel_km"] = [
        haversine_km(hl, hlo, al, alo)
        for hl, hlo, al, alo in zip(
            out["home_lat"].to_numpy(dtype=float),
            out["home_lon"].to_numpy(dtype=float),
            out["away_lat"].to_numpy(dtype=float),
            out["away_lon"].to_numpy(dtype=float),
        )
    ]
    matched_pct = 100.0 * out["away_travel_km"].notna().mean()
    logger.info("Stadium GPS matched for %.1f%% of matches", matched_pct)
    return out


def build_base_dataset(
    cfg: dict[str, Any],
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Collect and merge all configured open-source football datasets.
    Returns (matches_df, tm_tables_dict) and caches outputs to data/processed/.
    """
    data_cfg = cfg["data"]
    raw_dir = cfg["project"]["raw_dir"]
    proc_dir = ensure_dir(cfg["project"]["processed_dir"])
    sources = data_cfg.get("sources", {})
    threshold = int(data_cfg.get("team_match_threshold", 84))

    # 1. Core: football-data.co.uk
    matches = fetch_football_data_uk(
        leagues=data_cfg["leagues"],
        seasons=data_cfg["seasons"],
        raw_dir=raw_dir,
        force_refresh=force_refresh,
    )

    # 2. Optional: Understat Expected Goals (xG)
    if sources.get("understat_xg", False):
        xg_df = fetch_understat_xg(cfg, raw_dir=raw_dir, force_refresh=force_refresh)
        if not xg_df.empty:
            matches = _merge_matches_by_date_window(
                base=matches,
                other=xg_df,
                other_league_col="league",
                other_home_col="u_home_team",
                other_away_col="u_away_team",
                other_date_col="match_date",
                payload_cols=["home_xg", "away_xg"],
                threshold=threshold,
            )
            logger.info("Understat xG matched for %.1f%% of matches", 100.0 * matches["home_xg"].notna().mean())

    # 3. Optional: Transfermarkt R2 (games, clubs, players, valuations, lineups, appearances)
    tm_tables: dict[str, pd.DataFrame] = {}
    if sources.get("transfermarkt_r2", False):
        tm_tables = fetch_transfermarkt_tables(cfg, raw_dir=raw_dir, force_refresh=force_refresh)
        if "games" in tm_tables and not tm_tables["games"].empty:
            tm_games = tm_tables["games"].copy()
            comp_to_league = {v: k for k, v in data_cfg.get("transfermarkt", {}).get("competition_map", {}).items()}
            tm_games["league"] = tm_games["competition_id"].map(comp_to_league)
            tm_games = tm_games.dropna(subset=["league", "home_club_name", "away_club_name"])

            payload_cols = [
                c for c in [
                    "game_id", "home_club_id", "away_club_id",
                    "home_club_manager_name", "away_club_manager_name",
                    "home_club_formation", "away_club_formation",
                    "home_club_position", "away_club_position",
                    "stadium", "attendance", "referee",
                ] if c in tm_games.columns
            ]
            # Rename TM referee to avoid clobbering football-data.co.uk referee
            tm_games = tm_games.rename(columns={"referee": "tm_referee", "game_id": "tm_game_id"})
            payload_cols = [
                "tm_game_id" if c == "game_id" else ("tm_referee" if c == "referee" else c)
                for c in payload_cols
            ]

            matches = _merge_matches_by_date_window(
                base=matches,
                other=tm_games,
                other_league_col="league",
                other_home_col="home_club_name",
                other_away_col="away_club_name",
                other_date_col="date",
                payload_cols=payload_cols,
                threshold=threshold,
            )

            # Fill missing referee (e.g. non-EPL leagues where football-data.co.uk omits Referee!)
            if "tm_referee" in matches.columns:
                matches["referee"] = matches["referee"].fillna(matches["tm_referee"])
                matches = matches.drop(columns=["tm_referee"])

            # Attach club stadium capacity
            if "clubs" in tm_tables and "stadium_seats" in tm_tables["clubs"].columns:
                seats_map = dict(zip(tm_tables["clubs"]["club_id"], tm_tables["clubs"]["stadium_seats"]))
                matches["stadium_capacity"] = matches["home_club_id"].map(seats_map)

            matched_tm = 100.0 * matches["tm_game_id"].notna().mean() if "tm_game_id" in matches.columns else 0.0
            logger.info(
                "Transfermarkt matched for %.1f%% of matches (referee coverage: %.1f%%)",
                matched_tm,
                100.0 * matches["referee"].notna().mean(),
            )

    # 4. Optional: Stadium GPS coordinates -> Haversine away travel distance
    if sources.get("stadium_coordinates", False):
        stadiums = fetch_stadium_coordinates(
            url=data_cfg.get("stadium_csv_url", ""),
            raw_dir=raw_dir,
            force_refresh=force_refresh,
        )
        matches = _attach_stadium_gps(matches, stadiums, threshold=max(76, threshold - 4))

    # Save merged base dataset
    matches.to_parquet(proc_dir / "base_matches.parquet", index=False)
    logger.info("Saved base_matches.parquet (%d rows, %d cols)", len(matches), matches.shape[1])
    return matches, tm_tables

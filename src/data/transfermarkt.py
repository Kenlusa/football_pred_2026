"""
Collector for dcaribou/transfermarkt-datasets via public Cloudflare R2 mirror.
Provides rich pre-match player, lineup, market valuation, manager, referee, stadium,
and attendance data with zero scraping or authentication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)

R2_FILES = {
    "games": "games.csv.gz",
    "clubs": "clubs.csv.gz",
    "players": "players.csv.gz",
    "player_valuations": "player_valuations.csv.gz",
    "appearances": "appearances.csv.gz",
    "game_lineups": "game_lineups.csv.gz",
}


def _download_file(url: str, dest: Path, force_refresh: bool = False) -> Path | None:
    if dest.exists() and not force_refresh and dest.stat().st_size > 1000:
        return dest
    try:
        logger.info("Downloading %s ...", dest.name)
        with requests.get(url, stream=True, timeout=120) as resp:
            if resp.status_code != 200:
                logger.warning("Transfermarkt download failed (%s): HTTP %d", url, resp.status_code)
                return dest if dest.exists() else None
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest)
        return dest
    except Exception as exc:
        logger.warning("Failed downloading %s: %s", url, exc)
        return dest if dest.exists() else None


def fetch_transfermarkt_tables(
    cfg: dict[str, Any],
    raw_dir: str | Path = "data/raw",
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Download and filter Transfermarkt tables to configured competitions and min_year.
    Returns a dict of DataFrames (may be empty if offline/unavailable).
    """
    tm_cfg = cfg.get("data", {}).get("transfermarkt", {})
    base_url = tm_cfg.get("base_url", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data").rstrip("/")
    comp_map: dict[str, str] = tm_cfg.get("competition_map", {})
    target_comps = set(comp_map.values())
    min_year = int(tm_cfg.get("min_year", 2014))

    cache_dir = ensure_dir(Path(raw_dir) / "transfermarkt")
    tables: dict[str, pd.DataFrame] = {}

    wanted = ["games", "clubs", "players"]
    if tm_cfg.get("include_valuations", True):
        wanted.append("player_valuations")
    if tm_cfg.get("include_appearances", True):
        wanted.append("appearances")
    if tm_cfg.get("include_lineups", True):
        wanted.append("game_lineups")

    # 1. Games (filter immediately to target competitions & min_year to shrink downstream joins!)
    games_path = _download_file(f"{base_url}/{R2_FILES['games']}", cache_dir / R2_FILES["games"], force_refresh)
    if games_path is None:
        logger.warning("Transfermarkt games table unavailable; skipping player/lineup enrichment.")
        return {}

    try:
        games = pd.read_csv(games_path, compression="gzip", low_memory=False)
        games["date"] = pd.to_datetime(games["date"], errors="coerce")
        games = games.dropna(subset=["date"])
        if target_comps and "competition_id" in games.columns:
            games = games[games["competition_id"].isin(target_comps)]
        games = games[games["date"].dt.year >= min_year].copy()

        # Keep clean relevant columns that exist
        keep_game_cols = [
            "game_id", "competition_id", "season", "round", "date",
            "home_club_id", "away_club_id", "home_club_name", "away_club_name",
            "home_club_goals", "away_club_goals",
            "home_club_position", "away_club_position",
            "home_club_manager_name", "away_club_manager_name",
            "home_club_formation", "away_club_formation",
            "stadium", "attendance", "referee",
        ]
        games = games[[c for c in keep_game_cols if c in games.columns]].copy()
        tables["games"] = games.reset_index(drop=True)
        valid_game_ids = set(games["game_id"].dropna().astype(np.int64))
        valid_club_ids = set(
            pd.concat([games["home_club_id"], games["away_club_id"]]).dropna().astype(np.int64)
        )
        logger.info("Transfermarkt games loaded: %d rows (%d clubs)", len(games), len(valid_club_ids))
    except Exception as exc:
        logger.warning("Error reading Transfermarkt games: %s", exc)
        return {}

    # 2. Clubs
    if "clubs" in wanted:
        p = _download_file(f"{base_url}/{R2_FILES['clubs']}", cache_dir / R2_FILES["clubs"], force_refresh)
        if p is not None:
            try:
                clubs = pd.read_csv(p, compression="gzip", low_memory=False)
                keep = [
                    "club_id", "name", "club_code", "domestic_competition_id",
                    "squad_size", "average_age", "foreigners_number",
                    "foreigners_percentage", "national_team_players",
                    "stadium_name", "stadium_seats", "total_market_value",
                ]
                clubs = clubs[[c for c in keep if c in clubs.columns]].copy()
                tables["clubs"] = clubs.reset_index(drop=True)
                # Fill missing home/away club names in games table from clubs table
                if "name" in clubs.columns:
                    club_name_map = dict(zip(clubs["club_id"], clubs["name"]))
                    if "home_club_name" not in tables["games"].columns:
                        tables["games"]["home_club_name"] = tables["games"]["home_club_id"].map(club_name_map)
                    else:
                        tables["games"]["home_club_name"] = tables["games"]["home_club_name"].fillna(
                            tables["games"]["home_club_id"].map(club_name_map)
                        )
                    if "away_club_name" not in tables["games"].columns:
                        tables["games"]["away_club_name"] = tables["games"]["away_club_id"].map(club_name_map)
                    else:
                        tables["games"]["away_club_name"] = tables["games"]["away_club_name"].fillna(
                            tables["games"]["away_club_id"].map(club_name_map)
                        )
                logger.info("Transfermarkt clubs loaded: %d rows", len(clubs))
            except Exception as exc:
                logger.warning("Error reading Transfermarkt clubs: %s", exc)

    # 3. Players
    if "players" in wanted:
        p = _download_file(f"{base_url}/{R2_FILES['players']}", cache_dir / R2_FILES["players"], force_refresh)
        if p is not None:
            try:
                players = pd.read_csv(p, compression="gzip", low_memory=False)
                keep = [
                    "player_id", "name", "position", "sub_position",
                    "date_of_birth", "height_in_cm", "foot",
                    "country_of_citizenship", "current_club_id",
                    "market_value_in_eur", "highest_market_value_in_eur",
                ]
                players = players[[c for c in keep if c in players.columns]].copy()
                if "date_of_birth" in players.columns:
                    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
                tables["players"] = players.reset_index(drop=True)
                logger.info("Transfermarkt players loaded: %d rows", len(players))
            except Exception as exc:
                logger.warning("Error reading Transfermarkt players: %s", exc)

    # 4. Player Valuations (point-in-time market values -> ZERO future leakage!)
    if "player_valuations" in wanted:
        p = _download_file(
            f"{base_url}/{R2_FILES['player_valuations']}", cache_dir / R2_FILES["player_valuations"], force_refresh
        )
        if p is not None:
            try:
                vals = pd.read_csv(
                    p,
                    compression="gzip",
                    usecols=lambda c: c in {"player_id", "date", "market_value_in_eur", "current_club_id"},
                    low_memory=False,
                )
                vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
                vals = vals.dropna(subset=["player_id", "date", "market_value_in_eur"])
                vals = vals[vals["date"].dt.year >= min_year - 2]
                vals["player_id"] = vals["player_id"].astype(np.int64)
                vals["market_value_in_eur"] = pd.to_numeric(vals["market_value_in_eur"], errors="coerce")
                tables["player_valuations"] = vals.dropna(subset=["market_value_in_eur"]).sort_values(
                    ["date", "player_id"]
                ).reset_index(drop=True)
                logger.info("Transfermarkt valuations loaded: %d rows", len(tables["player_valuations"]))
            except Exception as exc:
                logger.warning("Error reading Transfermarkt player_valuations: %s", exc)

    # 5. Appearances (chunked filter to keep RAM low in Colab!)
    if "appearances" in wanted:
        p = _download_file(
            f"{base_url}/{R2_FILES['appearances']}", cache_dir / R2_FILES["appearances"], force_refresh
        )
        if p is not None:
            try:
                chunks = []
                app_cols = {
                    "game_id", "player_id", "player_club_id", "player_name",
                    "date", "yellow_cards", "red_cards", "goals", "assists", "minutes_played",
                }
                for ch in pd.read_csv(
                    p,
                    compression="gzip",
                    usecols=lambda c: c in app_cols,
                    chunksize=250_000,
                    low_memory=False,
                ):
                    sub = ch[ch["game_id"].isin(valid_game_ids)]
                    if not sub.empty:
                        chunks.append(sub)
                if chunks:
                    app = pd.concat(chunks, ignore_index=True)
                    app["date"] = pd.to_datetime(app["date"], errors="coerce")
                    tables["appearances"] = app.reset_index(drop=True)
                    logger.info("Transfermarkt appearances loaded: %d rows", len(app))
            except Exception as exc:
                logger.warning("Error reading Transfermarkt appearances: %s", exc)

    # 6. Game Lineups (starting XI, subs, captain, formation position)
    if "game_lineups" in wanted:
        p = _download_file(
            f"{base_url}/{R2_FILES['game_lineups']}", cache_dir / R2_FILES["game_lineups"], force_refresh
        )
        if p is not None:
            try:
                chunks = []
                lu_cols = {
                    "game_id", "club_id", "player_id", "player_name",
                    "type", "position", "team_captain", "date",
                }
                for ch in pd.read_csv(
                    p,
                    compression="gzip",
                    usecols=lambda c: c in lu_cols,
                    chunksize=300_000,
                    low_memory=False,
                ):
                    sub = ch[ch["game_id"].isin(valid_game_ids)]
                    if not sub.empty:
                        chunks.append(sub)
                if chunks:
                    lu = pd.concat(chunks, ignore_index=True)
                    tables["game_lineups"] = lu.reset_index(drop=True)
                    logger.info("Transfermarkt game_lineups loaded: %d rows", len(lu))
            except Exception as exc:
                logger.warning("Error reading Transfermarkt game_lineups: %s", exc)

    return tables

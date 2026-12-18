"""Collector for football-data.co.uk historical CSVs (matches, stats, referees, odds)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

# Columns we extract when available (missing columns are simply filled with NaN)
KEEP_COLUMNS = [
    "Div", "Date", "Time", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "Referee",
    "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
    # 1X2 pre-match odds (opening/main)
    "B365H", "B365D", "B365A",
    "PSH", "PSD", "PSA",
    "WHH", "WHD", "WHA",
    "MaxH", "MaxD", "MaxA",
    "AvgH", "AvgD", "AvgA",
    "BbMxH", "BbMxD", "BbMxA",
    "BbAvH", "BbAvD", "BbAvA",
    # 1X2 closing odds (used ONLY for market-line benchmarking / backtest CLV, never blindly leaked!)
    "PSCH", "PSCD", "PSCA",
    "B365CH", "B365CD", "B365CA",
    "MaxCH", "MaxCD", "MaxCA",
    "AvgCH", "AvgCD", "AvgCA",
    # Over/Under 2.5 odds
    "B365>2.5", "B365<2.5",
    "P>2.5", "P<2.5",
    "Max>2.5", "Max<2.5",
    "Avg>2.5", "Avg<2.5",
    "BbMx>2.5", "BbMx<2.5",
    "BbAv>2.5", "BbAv<2.5",
    # Asian Handicap
    "AHh", "B365AHH", "B365AHA", "PAHH", "PAHA", "AvgAHH", "AvgAHA",
]


def _parse_dates(series: pd.Series) -> pd.Series:
    """Robustly parse football-data.co.uk date strings (dd/mm/yy or dd/mm/yyyy)."""
    s = series.astype(str).str.strip()
    dt = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(s.loc[mask], format="%d/%m/%y", errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(s.loc[mask], dayfirst=True, errors="coerce")
    return dt


def _season_label(code: str) -> str:
    """Convert '2425' -> '2024-25'."""
    y1 = int(code[:2])
    y2 = int(code[2:])
    y1_full = 1900 + y1 if y1 >= 90 else 2000 + y1
    return f"{y1_full}-{y2:02d}"


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame | None:
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
            if df is not None and not df.empty:
                return df
        except Exception:
            continue
    return None


def fetch_football_data_uk(
    leagues: Iterable[str],
    seasons: Iterable[str],
    raw_dir: str | Path = "data/raw",
    force_refresh: bool = False,
    refresh_latest_n: int = 1,
) -> pd.DataFrame:
    """
    Download and concatenate historical CSVs from football-data.co.uk.
    Caches each league-season CSV locally and gracefully skips unavailable future seasons.
    """
    cache_dir = ensure_dir(Path(raw_dir) / "football_data_uk")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; football_pred_2026/1.0)"})

    seasons_list = list(seasons)
    latest_seasons = set(seasons_list[-refresh_latest_n:]) if refresh_latest_n > 0 else set()

    frames: list[pd.DataFrame] = []
    for season in seasons_list:
        for league in leagues:
            cache_file = cache_dir / f"{season}_{league}.csv"
            raw_bytes: bytes | None = None

            should_download = force_refresh or (not cache_file.exists()) or (season in latest_seasons)
            if should_download:
                url = BASE_URL.format(season=season, league=league)
                try:
                    resp = session.get(url, timeout=20)
                    if resp.status_code == 200 and len(resp.content) > 200:
                        raw_bytes = resp.content
                        cache_file.write_bytes(raw_bytes)
                    elif cache_file.exists():
                        raw_bytes = cache_file.read_bytes()
                    else:
                        logger.debug("Skipping %s %s (HTTP %s)", season, league, resp.status_code)
                        continue
                except requests.RequestException as exc:
                    if cache_file.exists():
                        logger.warning("Network error for %s %s, using cache: %s", season, league, exc)
                        raw_bytes = cache_file.read_bytes()
                    else:
                        logger.warning("Failed to download %s %s: %s", season, league, exc)
                        continue
            else:
                raw_bytes = cache_file.read_bytes()

            df = _read_csv_bytes(raw_bytes)
            if df is None or df.empty:
                continue

            # Clean stray whitespace from column names
            df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
            # Require core columns
            required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
            if not required.issubset(df.columns):
                logger.debug("Missing core columns in %s %s", season, league)
                continue

            # Drop empty separator rows often found at bottom of football-data CSVs
            df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
            if df.empty:
                continue

            present_cols = [c for c in KEEP_COLUMNS if c in df.columns]
            sub = df[present_cols].copy()
            sub["league"] = league
            sub["season_code"] = season
            sub["season"] = _season_label(season)
            sub["match_date"] = _parse_dates(sub["Date"])
            sub = sub.dropna(subset=["match_date"])

            # Standardize column aliases across older/newer seasons
            if "MaxH" not in sub.columns and "BbMxH" in sub.columns:
                sub["MaxH"], sub["MaxD"], sub["MaxA"] = sub["BbMxH"], sub["BbMxD"], sub["BbMxA"]
            if "AvgH" not in sub.columns and "BbAvH" in sub.columns:
                sub["AvgH"], sub["AvgD"], sub["AvgA"] = sub["BbAvH"], sub["BbAvD"], sub["BbAvA"]
            if "Max>2.5" not in sub.columns and "BbMx>2.5" in sub.columns:
                sub["Max>2.5"], sub["Max<2.5"] = sub["BbMx>2.5"], sub["BbMx<2.5"]
            if "Avg>2.5" not in sub.columns and "BbAv>2.5" in sub.columns:
                sub["Avg>2.5"], sub["Avg<2.5"] = sub["BbAv>2.5"], sub["BbAv<2.5"]

            frames.append(sub)

    if not frames:
        raise RuntimeError(
            "No data could be downloaded from football-data.co.uk. "
            "Check internet connectivity or cached files."
        )

    full = pd.concat(frames, ignore_index=True, sort=False)

    # Rename core columns to clean snake_case
    rename_map = {
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "Time": "kickoff_time",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "FTR": "result",
        "HTHG": "ht_home_goals",
        "HTAG": "ht_away_goals",
        "HTR": "ht_result",
        "Referee": "referee",
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_sot",
        "AST": "away_sot",
        "HF": "home_fouls",
        "AF": "away_fouls",
        "HC": "home_corners",
        "AC": "away_corners",
        "HY": "home_yellows",
        "AY": "away_yellows",
        "HR": "home_reds",
        "AR": "away_reds",
    }
    full = full.rename(columns={k: v for k, v in rename_map.items() if k in full.columns})

    # Enforce numeric types
    num_cols = [
        "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
        "home_shots", "away_shots", "home_sot", "away_sot",
        "home_fouls", "away_fouls", "home_corners", "away_corners",
        "home_yellows", "away_yellows", "home_reds", "away_reds",
        "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
        "WHH", "WHD", "WHA", "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
        "PSCH", "PSCD", "PSCA", "B365CH", "B365CD", "B365CA",
        "MaxCH", "MaxCD", "MaxCA", "AvgCH", "AvgCD", "AvgCA",
        "B365>2.5", "B365<2.5", "P>2.5", "P<2.5",
        "Max>2.5", "Max<2.5", "Avg>2.5", "Avg<2.5",
        "AHh", "B365AHH", "B365AHA", "PAHH", "PAHA", "AvgAHH", "AvgAHA",
    ]
    for col in num_cols:
        if col in full.columns:
            full[col] = pd.to_numeric(full[col], errors="coerce")

    full["home_team"] = full["home_team"].astype(str).str.strip()
    full["away_team"] = full["away_team"].astype(str).str.strip()
    full["result"] = full["result"].astype(str).str.strip().str.upper()
    full = full[full["result"].isin(["H", "D", "A"])].copy()

    if "referee" in full.columns:
        full["referee"] = (
            full["referee"]
            .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            .astype("object")
        )
        full.loc[full["referee"].notna(), "referee"] = (
            full.loc[full["referee"].notna(), "referee"].astype(str).str.strip()
        )
    else:
        full["referee"] = np.nan

    if "kickoff_time" not in full.columns:
        full["kickoff_time"] = np.nan

    # Drop duplicate matches if any
    full = full.sort_values(["match_date", "league", "home_team", "away_team"]).drop_duplicates(
        subset=["match_date", "league", "home_team", "away_team"], keep="last"
    )
    full = full.reset_index(drop=True)
    full["match_id"] = np.arange(len(full), dtype=np.int64)

    # Drop raw temporary helper columns
    drop_raw = [c for c in ["Div", "Date", "BbMxH", "BbMxD", "BbMxA", "BbAvH", "BbAvD", "BbAvA", "BbMx>2.5", "BbMx<2.5", "BbAv>2.5", "BbAv<2.5"] if c in full.columns]
    full = full.drop(columns=drop_raw)

    logger.info(
        "Loaded %d matches from football-data.co.uk (%s to %s, %d leagues)",
        len(full),
        full["match_date"].min().date(),
        full["match_date"].max().date(),
        full["league"].nunique(),
    )
    return full

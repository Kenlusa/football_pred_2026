"""Optional fault-tolerant collectors: Understat xG, Stadium GPS coordinates, ClubElo live."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)


def fetch_understat_xg(
    cfg: dict[str, Any],
    raw_dir: str | Path = "data/raw",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch match-level Expected Goals (xG/xGA) from Understat for the Top 5 European leagues.
    Completely fault-tolerant: if Understat is unavailable or blocked, returns an empty DataFrame
    and the pipeline continues smoothly without xG.
    """
    u_cfg = cfg.get("data", {}).get("understat", {})
    league_map: dict[str, str] = u_cfg.get("league_map", {})
    min_season = int(u_cfg.get("min_season", 2014))
    max_season = int(u_cfg.get("max_season", 2026))
    cache_dir = ensure_dir(Path(raw_dir) / "understat")
    cache_file = cache_dir / "understat_matches_xg.parquet"

    if cache_file.exists() and not force_refresh:
        try:
            df = pd.read_parquet(cache_file)
            if not df.empty:
                logger.info("Loaded %d Understat xG matches from cache", len(df))
                return df
        except Exception:
            pass

    try:
        from understatapi import UnderstatClient
    except ImportError:
        logger.info("understatapi not installed; skipping Understat xG.")
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    try:
        with UnderstatClient() as client:
            for fd_league, u_league in league_map.items():
                for season in range(min_season, max_season + 1):
                    try:
                        matches = client.league(league=u_league).get_match_data(season=str(season))
                        if not matches:
                            continue
                        for m in matches:
                            if not m.get("isResult", False):
                                continue
                            xg_h = m.get("xG", {}).get("h")
                            xg_a = m.get("xG", {}).get("a")
                            g_h = m.get("goals", {}).get("h")
                            g_a = m.get("goals", {}).get("a")
                            dt = str(m.get("datetime", ""))[:10]
                            if not dt or xg_h is None or xg_a is None:
                                continue
                            rows.append(
                                {
                                    "league": fd_league,
                                    "match_date": dt,
                                    "u_home_team": m.get("h", {}).get("title", ""),
                                    "u_away_team": m.get("a", {}).get("title", ""),
                                    "home_xg": float(xg_h),
                                    "away_xg": float(xg_a),
                                    "u_home_goals": int(g_h) if g_h is not None else np.nan,
                                    "u_away_goals": int(g_a) if g_a is not None else np.nan,
                                }
                            )
                        time.sleep(0.35)
                    except Exception as exc:
                        logger.debug("Understat %s %s skipped: %s", u_league, season, exc)
    except Exception as exc:
        logger.warning("Understat xG fetch interrupted (%s); continuing with collected rows.", exc)

    if not rows:
        logger.warning("No Understat xG rows collected; pipeline will continue without xG.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "home_xg", "away_xg"]).reset_index(drop=True)
    try:
        df.to_parquet(cache_file, index=False)
    except Exception:
        pass
    logger.info("Collected %d Understat xG matches (%s to %s)", len(df), df["match_date"].min().date(), df["match_date"].max().date())
    return df


def fetch_stadium_coordinates(
    url: str,
    raw_dir: str | Path = "data/raw",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download open-source stadium GPS coordinates CSV (latitude, longitude, team, stadium)."""
    cache_dir = ensure_dir(Path(raw_dir) / "stadiums")
    cache_file = cache_dir / "stadiums_gps.csv"

    if cache_file.exists() and not force_refresh and cache_file.stat().st_size > 200:
        try:
            return pd.read_csv(cache_file)
        except Exception:
            pass

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            logger.warning("Stadium CSV download failed: HTTP %d", resp.status_code)
            return pd.DataFrame()
        cache_file.write_bytes(resp.content)
        df = pd.read_csv(io.BytesIO(resp.content))
        df.columns = [str(c).strip() for c in df.columns]
        logger.info("Loaded %d stadium coordinate records", len(df))
        return df
    except Exception as exc:
        logger.warning("Failed fetching stadium coordinates: %s", exc)
        return pd.DataFrame()


def fetch_clubelo_date(date_str: str) -> pd.DataFrame:
    """
    Fetch ClubElo snapshot for a specific YYYY-MM-DD date (used optionally at inference time).
    """
    url = f"http://api.clubelo.com/{date_str}"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200 or len(resp.text) < 50:
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(resp.text))
        return df
    except Exception as exc:
        logger.warning("ClubElo fetch failed for %s: %s", date_str, exc)
        return pd.DataFrame()

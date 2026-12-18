"""Configuration, logging, and math/utility helpers."""

from __future__ import annotations

import logging
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_logger(name: str = "football_pred", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two GPS coordinates."""
    if any(v is None or math.isnan(v) for v in (lat1, lon1, lat2, lon2)):
        return np.nan
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def devig_power(odds: np.ndarray, tol: float = 1e-8, max_iter: int = 50) -> np.ndarray:
    """
    Remove bookmaker overround using the power method: find k such that sum((1/o_i)^k) = 1.
    Falls back cleanly to multiplicative normalization if needed.
    """
    odds = np.asarray(odds, dtype=float)
    if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
        return np.full_like(odds, np.nan, dtype=float)
    raw = 1.0 / odds
    s = raw.sum()
    if s <= 0:
        return np.full_like(odds, np.nan, dtype=float)
    if abs(s - 1.0) < 1e-6:
        return raw / s

    lo, hi = 0.5, 2.5
    # Ensure bracket
    while np.sum(raw ** hi) > 1.0 and hi < 20.0:
        hi *= 1.5
    while np.sum(raw ** lo) < 1.0 and lo > 0.05:
        lo *= 0.5

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(raw ** mid))
        if abs(val - 1.0) < tol:
            return raw ** mid
        if val > 1.0:
            lo = mid
        else:
            hi = mid

    probs = raw / s
    return probs


def devig_multiplicative(odds: np.ndarray) -> np.ndarray:
    """Simple proportional overround removal."""
    odds = np.asarray(odds, dtype=float)
    if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
        return np.full_like(odds, np.nan, dtype=float)
    raw = 1.0 / odds
    return raw / raw.sum()


def ranked_probability_score(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """
    Ranked Probability Score (RPS) for ordered 1X2 outcomes.
    Expects column ordering [Home (0), Draw (1), Away (2)] — ordered from home dominance to away dominance.
    Lower is better (0 = perfect, ~0.22-0.25 = random/uniform).
    """
    y_true_idx = np.asarray(y_true_idx, dtype=int)
    probs = np.asarray(probs, dtype=float)
    n = len(y_true_idx)
    if n == 0:
        return float("nan")
    one_hot = np.zeros((n, 3), dtype=float)
    one_hot[np.arange(n), y_true_idx] = 1.0
    cum_pred = np.cumsum(probs, axis=1)[:, :2]
    cum_true = np.cumsum(one_hot, axis=1)[:, :2]
    return float(np.mean(0.5 * np.sum((cum_pred - cum_true) ** 2, axis=1)))


def brier_multiclass(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error on probability vector)."""
    y_true_idx = np.asarray(y_true_idx, dtype=int)
    probs = np.asarray(probs, dtype=float)
    one_hot = np.zeros_like(probs, dtype=float)
    one_hot[np.arange(len(y_true_idx)), y_true_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    y_true_idx = np.asarray(y_true_idx, dtype=int)
    probs = np.asarray(probs, dtype=float)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_idx)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def safe_div(a: float, b: float, default: float = np.nan) -> float:
    if b is None or b == 0 or not np.isfinite(b) or not np.isfinite(a):
        return default
    return float(a / b)


def kelly_stake(prob: float, decimal_odds: float, fraction: float = 0.25, cap: float = 0.05) -> float:
    """Fractional Kelly stake as a fraction of bankroll."""
    if not (np.isfinite(prob) and np.isfinite(decimal_odds)) or decimal_odds <= 1.0:
        return 0.0
    b = decimal_odds - 1.0
    q = 1.0 - prob
    raw = (b * prob - q) / b
    if raw <= 0:
        return 0.0
    return float(min(cap, raw * fraction))

"""
Comprehensive out-of-sample evaluation, calibration diagnostics, feature importance plots,
and value-betting backtest simulator (flat-stake + fractional Kelly).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from src.utils import (
    brier_multiclass,
    devig_power,
    ensure_dir,
    expected_calibration_error,
    get_logger,
    kelly_stake,
    ranked_probability_score,
)

logger = get_logger(__name__)


def compute_1x2_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    probs = np.clip(probs, 1e-6, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    return {
        "n": int(len(y_true)),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 5),
        "rps": round(float(ranked_probability_score(y_true, probs)), 5),
        "brier": round(float(brier_multiclass(y_true, probs)), 5),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "ece": round(float(expected_calibration_error(y_true, probs)), 4),
    }


def evaluate_market_benchmark(df_test: pd.DataFrame) -> dict[str, float] | None:
    """Evaluate de-vigged pre-match Pinnacle/Avg odds on test set as benchmark."""
    odds_arr = df_test[["eval_odds_h", "eval_odds_d", "eval_odds_a"]].to_numpy(dtype=float)
    valid = np.all(np.isfinite(odds_arr) & (odds_arr > 1.0), axis=1)
    if valid.sum() < 50:
        return None
    probs = np.vstack([devig_power(row) for row in odds_arr[valid]])
    y = df_test.loc[valid, "target_1x2"].to_numpy(dtype=int)
    return compute_1x2_metrics(y, probs)


def evaluate_auxiliary(df_test: pd.DataFrame, aux_preds: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    if "lambda_home" in aux_preds and "lambda_away" in aux_preds:
        hg = df_test["home_goals"].to_numpy(dtype=float)
        ag = df_test["away_goals"].to_numpy(dtype=float)
        out["home_goals_rmse"] = round(float(np.sqrt(mean_squared_error(hg, aux_preds["lambda_home"]))), 4)
        out["away_goals_rmse"] = round(float(np.sqrt(mean_squared_error(ag, aux_preds["lambda_away"]))), 4)
        out["total_goals_mae"] = round(float(mean_absolute_error(hg + ag, aux_preds["lambda_home"] + aux_preds["lambda_away"])), 4)
    if "prob_over25_clf" in aux_preds:
        y = df_test["target_over25"].to_numpy(dtype=int)
        p = np.clip(aux_preds["prob_over25_clf"], 1e-6, 1 - 1e-6)
        out["over25_logloss"] = round(float(log_loss(y, p)), 5)
        out["over25_auc"] = round(float(roc_auc_score(y, p)), 4)
    if "prob_btts_clf" in aux_preds:
        y = df_test["target_btts"].to_numpy(dtype=int)
        p = np.clip(aux_preds["prob_btts_clf"], 1e-6, 1 - 1e-6)
        out["btts_logloss"] = round(float(log_loss(y, p)), 5)
        out["btts_auc"] = round(float(roc_auc_score(y, p)), 4)
    return out


def run_value_backtest(
    df_test: pd.DataFrame,
    probs: np.ndarray,
    min_edge: float = 0.03,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
    initial_bankroll: float = 1000.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Simulate strictly out-of-sample 1X2 value betting using Pinnacle/Bet365 pre-match odds
    (prefers best-available non-closing pre-match odds only if realistic).
    Note: Backtest is purely diagnostic for model calibration & edge vs market prices.
    """
    odds_cols = ["eval_odds_h", "eval_odds_d", "eval_odds_a"]
    odds_mat = df_test[odds_cols].to_numpy(dtype=float)
    y_true = df_test["target_1x2"].to_numpy(dtype=int)
    dates = df_test["match_date"].to_numpy()
    homes = df_test["home_team"].to_numpy()
    aways = df_test["away_team"].to_numpy()
    labels = ["H", "D", "A"]

    bankroll_kelly = initial_bankroll
    bankroll_flat = initial_bankroll
    flat_unit = initial_bankroll * 0.01  # 1% flat stake

    records: list[dict[str, Any]] = []
    for i in range(len(df_test)):
        o_row = odds_mat[i]
        if not np.all(np.isfinite(o_row) & (o_row > 1.0)):
            continue
        imp = devig_power(o_row)
        p_row = probs[i]
        edges = p_row - imp
        best_k = int(np.argmax(edges))
        edge = float(edges[best_k])
        odds = float(o_row[best_k])
        ev = float(p_row[best_k] * odds - 1.0)
        if edge < min_edge or ev <= 0.0:
            continue

        won = int(y_true[i] == best_k)
        k_frac = kelly_stake(float(p_row[best_k]), odds, fraction=kelly_fraction, cap=max_stake_fraction)
        stake_k = bankroll_kelly * k_frac
        pnl_k = stake_k * (odds - 1.0) if won else -stake_k
        bankroll_kelly += pnl_k

        pnl_f = flat_unit * (odds - 1.0) if won else -flat_unit
        bankroll_flat += pnl_f

        records.append(
            {
                "match_date": dates[i],
                "home_team": homes[i],
                "away_team": aways[i],
                "pick": labels[best_k],
                "model_prob": round(float(p_row[best_k]), 4),
                "implied_prob": round(float(imp[best_k]), 4),
                "edge": round(edge, 4),
                "odds": round(odds, 3),
                "won": won,
                "stake_flat": flat_unit,
                "pnl_flat": round(pnl_f, 2),
                "bankroll_flat": round(bankroll_flat, 2),
                "stake_kelly": round(stake_k, 2),
                "pnl_kelly": round(pnl_k, 2),
                "bankroll_kelly": round(bankroll_kelly, 2),
            }
        )

    bets_df = pd.DataFrame(records)
    if bets_df.empty:
        return {"n_bets": 0, "flat_roi_pct": 0.0, "kelly_return_pct": 0.0, "win_rate": 0.0}, bets_df

    n_bets = len(bets_df)
    total_staked_flat = float(bets_df["stake_flat"].sum())
    summary = {
        "n_bets": n_bets,
        "win_rate": round(float(bets_df["won"].mean()), 4),
        "avg_odds": round(float(bets_df["odds"].mean()), 3),
        "avg_edge": round(float(bets_df["edge"].mean()), 4),
        "flat_pnl": round(float(bankroll_flat - initial_bankroll), 2),
        "flat_roi_pct": round(100.0 * float(bankroll_flat - initial_bankroll) / max(1.0, total_staked_flat), 2),
        "kelly_final_bankroll": round(float(bankroll_kelly), 2),
        "kelly_return_pct": round(100.0 * float(bankroll_kelly - initial_bankroll) / initial_bankroll, 2),
    }
    return summary, bets_df


def save_diagnostic_plots(
    reports_dir: str | Path,
    track_name: str,
    y_test: np.ndarray,
    probs_test: np.ndarray,
    feature_imp: pd.DataFrame | None = None,
    bets_df: pd.DataFrame | None = None,
    model_comparison: dict[str, dict[str, float]] | None = None,
) -> None:
    out_dir = ensure_dir(reports_dir)

    # 1. Reliability / Calibration curves (Home, Draw, Away)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = ["Home Win (H)", "Draw (D)", "Away Win (A)"]
    for k, ax in enumerate(axes):
        p = probs_test[:, k]
        yk = (y_test == k).astype(float)
        bins = np.linspace(0.0, 1.0, 11)
        bx, by = [], []
        for i in range(10):
            m = (p >= bins[i]) & (p < bins[i + 1]) if i < 9 else (p >= bins[i]) & (p <= bins[i + 1])
            if m.sum() >= 15:
                bx.append(p[m].mean())
                by.append(yk[m].mean())
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
        ax.plot(bx, by, "o-", linewidth=2, label="Model")
        ax.set_title(f"{track_name} — {labels[k]}")
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Observed Frequency")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"calibration_{track_name}.png", dpi=140)
    plt.close(fig)

    # 2. Feature importance bar chart
    if feature_imp is not None and not feature_imp.empty:
        top = feature_imp.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(top["feature"], top["importance"], color="#2b6cb0")
        ax.set_title(f"Top 20 Features ({track_name} track — LightGBM Gain)")
        ax.set_xlabel("Total Gain")
        plt.tight_layout()
        plt.savefig(out_dir / f"feature_importance_{track_name}.png", dpi=140)
        plt.close(fig)

    # 3. Model comparison chart (RPS & Log-Loss)
    if model_comparison:
        names = list(model_comparison.keys())
        lls = [model_comparison[n]["log_loss"] for n in names]
        rpss = [model_comparison[n]["rps"] for n in names]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(names, lls, color="#4a5568")
        axes[0].set_title(f"{track_name} — Test Log-Loss (lower = better)")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].set_ylim(max(0.0, min(lls) - 0.05), max(lls) + 0.05)

        axes[1].bar(names, rpss, color="#2f855a")
        axes[1].set_title(f"{track_name} — Test RPS (lower = better)")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].set_ylim(max(0.0, min(rpss) - 0.02), max(rpss) + 0.02)
        plt.tight_layout()
        plt.savefig(out_dir / f"model_comparison_{track_name}.png", dpi=140)
        plt.close(fig)

    # 4. Value backtest equity curve
    if bets_df is not None and not bets_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(range(len(bets_df)), bets_df["bankroll_flat"], label="Flat 1% Stake", linewidth=2)
        ax.plot(range(len(bets_df)), bets_df["bankroll_kelly"], label="Quarter Kelly", linewidth=2)
        ax.axhline(bets_df["bankroll_flat"].iloc[0], color="gray", linestyle="--", alpha=0.6)
        ax.set_title(f"Simulated Out-of-Sample Value Bet Equity Curve ({track_name})")
        ax.set_xlabel("Bet #")
        ax.set_ylabel("Bankroll")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"backtest_equity_{track_name}.png", dpi=140)
        plt.close(fig)


def save_report_json(reports_dir: str | Path, report: dict[str, Any]) -> None:
    out_dir = ensure_dir(reports_dir)
    with open(out_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved evaluation report to %s", out_dir / "evaluation_summary.json")

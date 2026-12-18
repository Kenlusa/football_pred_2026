#!/usr/bin/env python3
"""
End-to-end training pipeline for football_pred_2026.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --force-refresh
    python train.py --config configs/default.yaml --skip-download   # reuse cached features.parquet
    python train.py --config configs/default.yaml --optuna          # enable Optuna tuning
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data.pipeline import build_base_dataset
from src.features.builder import MARKET_COLS, build_feature_matrix
from src.models.ensemble import AuxiliaryHeads, MatchOutcomeEnsemble
from src.models.evaluation import (
    compute_1x2_metrics,
    evaluate_auxiliary,
    evaluate_market_benchmark,
    run_value_backtest,
    save_diagnostic_plots,
    save_report_json,
)
from src.utils import ensure_dir, get_logger, load_config, set_seed

logger = get_logger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train football_pred_2026 multi-source prediction models")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--force-refresh", action="store_true", help="Re-download all open-source datasets")
    p.add_argument("--skip-download", action="store_true", help="Reuse cached data/processed/features.parquet")
    p.add_argument("--optuna", action="store_true", help="Enable Optuna hyperparameter tuning for LightGBM")
    p.add_argument("--no-nn", action="store_true", help="Skip PyTorch neural network for faster runs")
    p.add_argument("--model-dir", type=str, default=None, help="Override output model bundle directory")
    p.add_argument("--reports-dir", type=str, default=None, help="Override evaluation reports directory")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"].get("seed", 42)))

    if args.optuna:
        cfg["training"].setdefault("optuna", {})["enabled"] = True
    if args.no_nn:
        cfg["training"].setdefault("models", {})["neural_net"] = False

    proc_dir = Path(cfg["project"]["processed_dir"])
    model_dir = ensure_dir(args.model_dir or cfg["project"]["model_dir"])
    reports_dir = ensure_dir(args.reports_dir or cfg["project"]["reports_dir"])

    # 1. Data collection + zero-leakage feature engineering
    features_path = proc_dir / "features.parquet"
    state_path = proc_dir / "inference_state.joblib"

    if args.skip_download and features_path.exists() and state_path.exists():
        logger.info("Loading cached features from %s ...", features_path)
        full_df = pd.read_parquet(features_path)
        inference_state = joblib.load(state_path)
        meta_drop = {
            "match_id", "match_date", "season", "home_team", "away_team",
            "home_goals", "away_goals", "result", "target_1x2",
            "target_over25", "target_btts",
            "eval_odds_h", "eval_odds_d", "eval_odds_a",
            "eval_odds_max_h", "eval_odds_max_d", "eval_odds_max_a",
            "eval_odds_close_h", "eval_odds_close_d", "eval_odds_close_a",
        }
        market_cols_all = [c for c in full_df.columns if c not in meta_drop]
        pure_cols = [c for c in market_cols_all if c not in MARKET_COLS]
    else:
        matches, tm_tables = build_base_dataset(cfg, force_refresh=args.force_refresh)
        full_df, pure_cols, market_cols_all, inference_state = build_feature_matrix(
            matches=matches,
            tm_tables=tm_tables,
            cfg=cfg,
            save_dir=str(proc_dir),
        )

    # Ensure match_date is datetime & sorted
    full_df["match_date"] = pd.to_datetime(full_df["match_date"])
    full_df = full_df.sort_values("match_date").reset_index(drop=True)

    # 2. Strict chronological Train / Val / Test split (ZERO future leakage!)
    val_start = pd.Timestamp(cfg["training"]["val_start_date"])
    test_start = pd.Timestamp(cfg["training"]["test_start_date"])

    # Fallback dynamic split if dataset ends earlier than configured dates
    max_dt = full_df["match_date"].max()
    if (full_df["match_date"] >= test_start).sum() < 200:
        logger.warning("Configured test_start_date (%s) leaves too few rows; using 75/12.5/12.5 chronological split.", test_start.date())
        q1 = full_df["match_date"].quantile(0.75)
        q2 = full_df["match_date"].quantile(0.875)
        val_start, test_start = q1, q2

    df_train = full_df[full_df["match_date"] < val_start].copy()
    df_val = full_df[(full_df["match_date"] >= val_start) & (full_df["match_date"] < test_start)].copy()
    df_test = full_df[full_df["match_date"] >= test_start].copy()

    logger.info(
        "Chronological split | Train: %d (%s..%s) | Val: %d (%s..%s) | Test: %d (%s..%s)",
        len(df_train), df_train["match_date"].min().date(), df_train["match_date"].max().date(),
        len(df_val), df_val["match_date"].min().date(), df_val["match_date"].max().date(),
        len(df_test), df_test["match_date"].min().date(), df_test["match_date"].max().date(),
    )

    y_test = df_test["target_1x2"].to_numpy(dtype=int)

    report: dict[str, Any] = {
        "data_summary": {
            "total_matches": int(len(full_df)),
            "train_matches": int(len(df_train)),
            "val_matches": int(len(df_val)),
            "test_matches": int(len(df_test)),
            "date_range": [str(full_df["match_date"].min().date()), str(max_dt.date())],
            "n_leagues": int(full_df["league"].nunique()),
            "n_pure_features": len(pure_cols),
            "n_market_features": len(market_cols_all),
        },
        "tracks": {},
    }

    # Market benchmark (Pinnacle/Avg pre-match odds) on test set
    mkt_bench = evaluate_market_benchmark(df_test)
    if mkt_bench is not None:
        report["market_benchmark"] = mkt_bench
        logger.info("MARKET BENCHMARK (test) | %s", mkt_bench)

    # Dixon-Coles standalone baseline on test set
    if "dc_prob_home" in df_test.columns:
        dc_valid = df_test[["dc_prob_home", "dc_prob_draw", "dc_prob_away"]].notna().all(axis=1)
        if dc_valid.sum() >= 50:
            dc_probs = df_test.loc[dc_valid, ["dc_prob_home", "dc_prob_draw", "dc_prob_away"]].to_numpy(dtype=float)
            dc_metrics = compute_1x2_metrics(df_test.loc[dc_valid, "target_1x2"].to_numpy(dtype=int), dc_probs)
            report["dixon_coles_baseline"] = dc_metrics
            logger.info("DIXON-COLES BASELINE (test) | %s", dc_metrics)

    # 3. Train Track A ("pure") and Track B ("market") ensembles
    tracks = list(cfg["training"].get("tracks", ["pure", "market"]))
    bt_cfg = cfg["training"].get("backtest", {})

    for track in tracks:
        feat_cols = pure_cols if track == "pure" else market_cols_all
        logger.info("=" * 70)
        logger.info("TRAINING TRACK: %s (%d features)", track.upper(), len(feat_cols))
        logger.info("=" * 70)

        ens = MatchOutcomeEnsemble(track_name=track, feature_cols=feat_cols, cfg=cfg)
        ens.fit(df_train, df_val)

        # Evaluate every component + calibrated ensemble on UNSEEN test set
        test_preds = ens.predict_all_components(df_test)
        comp_metrics: dict[str, dict[str, float]] = {}
        for mname, probs in test_preds.items():
            if mname == "ensemble_raw":
                continue
            comp_metrics[mname] = compute_1x2_metrics(y_test, probs)
            logger.info("[%s] TEST %-10s | logloss=%.4f | RPS=%.4f | acc=%.3f | ECE=%.4f",
                        track, mname,
                        comp_metrics[mname]["log_loss"],
                        comp_metrics[mname]["rps"],
                        comp_metrics[mname]["accuracy"],
                        comp_metrics[mname]["ece"])

        # Value-betting backtest on unseen test set
        bt_summary, bets_df = run_value_backtest(
            df_test=df_test,
            probs=test_preds["ensemble"],
            min_edge=float(bt_cfg.get("min_edge", 0.03)),
            kelly_fraction=float(bt_cfg.get("kelly_fraction", 0.25)),
            max_stake_fraction=float(bt_cfg.get("max_stake_fraction", 0.05)),
            initial_bankroll=float(bt_cfg.get("initial_bankroll", 1000.0)),
        )
        logger.info("[%s] Value Backtest (test, min_edge=%.2f): %s", track, float(bt_cfg.get("min_edge", 0.03)), bt_summary)
        if not bets_df.empty:
            bets_df.to_csv(reports_dir / f"backtest_bets_{track}.csv", index=False)

        # Feature importance & diagnostic plots
        fimp = ens.get_feature_importance(top_n=30)
        fimp.to_csv(reports_dir / f"feature_importance_{track}.csv", index=False)
        save_diagnostic_plots(
            reports_dir=reports_dir,
            track_name=track,
            y_test=y_test,
            probs_test=test_preds["ensemble"],
            feature_imp=fimp,
            bets_df=bets_df,
            model_comparison=comp_metrics,
        )

        # Save ensemble into bundle
        ens.save(model_dir)
        report["tracks"][track] = {
            "weights": {k: round(v, 4) for k, v in ens.weights.items()},
            "test_metrics": comp_metrics,
            "backtest": bt_summary,
        }

    # 4. Multi-task Auxiliary Heads (Expected Goals Poisson, Over 2.5, BTTS)
    t_cfg = cfg["training"]
    if any(t_cfg.get(k, True) for k in ("train_goals_model", "train_over25_model", "train_btts_model")):
        aux_cols = market_cols_all if "market" in tracks else pure_cols
        aux = AuxiliaryHeads(feature_cols=aux_cols, seed=int(cfg["project"].get("seed", 42)))
        aux.fit(
            df_train, df_val,
            train_goals=bool(t_cfg.get("train_goals_model", True)),
            train_over25=bool(t_cfg.get("train_over25_model", True)),
            train_btts=bool(t_cfg.get("train_btts_model", True)),
        )
        aux_test_preds = aux.predict(df_test)
        aux_metrics = evaluate_auxiliary(df_test, aux_test_preds)
        logger.info("AUXILIARY HEADS (test) | %s", aux_metrics)
        report["auxiliary_heads"] = aux_metrics
        aux.save(model_dir)

    # 5. Save inference state & bundle manifest
    joblib.dump(inference_state, model_dir / "inference_state.joblib", compress=3)
    bundle_info = {
        "project": cfg["project"]["name"],
        "version": "1.0.0",
        "tracks": tracks,
        "last_match_date": inference_state.get("last_match_date"),
        "n_teams": len(inference_state.get("known_teams", [])),
        "leagues": inference_state.get("known_leagues", []),
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(model_dir / "bundle_info.json", "w", encoding="utf-8") as f:
        json.dump(bundle_info, f, indent=2)

    save_report_json(reports_dir, report)
    logger.info("Training complete in %.1fs! Bundle saved to: %s", time.time() - t0, model_dir)


if __name__ == "__main__":
    main()

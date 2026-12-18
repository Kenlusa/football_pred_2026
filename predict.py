#!/usr/bin/env python3
"""
Pre-match inference CLI for football_pred_2026.

Examples:
  # Single match:
  python predict.py --home "Arsenal" --away "Chelsea" --date "2026-12-20" --time "16:30" --referee "M Oliver" --odds 1.85 3.60 4.20

  # Single match with confirmed starting XI (optional):
  python predict.py --home "Liverpool" --away "Man City" --league E0 --date "2026-12-21" \
      --home-xi "Alisson,Virgil van Dijk,Mohamed Salah" --away-xi "Ederson,Ruben Dias,Erling Haaland"

  # Batch CSV or JSON:
  python predict.py --input examples/sample_fixtures.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.predictor import FootballPredictor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict upcoming football matches using a trained bundle")
    p.add_argument("--model-dir", type=str, default="models/football_pred_bundle", help="Path to saved model bundle")
    p.add_argument("--track", type=str, default="auto", choices=["auto", "pure", "market"], help="Model track to use")

    # Single-match flags
    p.add_argument("--home", type=str, default=None, help="Home team name")
    p.add_argument("--away", type=str, default=None, help="Away team name")
    p.add_argument("--league", type=str, default=None, help="League code (e.g. E0, SP1, D1, I1, F1)")
    p.add_argument("--date", type=str, default=None, help="Match date (YYYY-MM-DD)")
    p.add_argument("--time", type=str, default=None, help="Kickoff time (HH:MM)")
    p.add_argument("--referee", type=str, default=None, help="Assigned match referee")
    p.add_argument("--home-manager", type=str, default=None, help="Home team manager")
    p.add_argument("--away-manager", type=str, default=None, help="Away team manager")
    p.add_argument("--home-xi", type=str, default=None, help="Comma-separated home starting XI player names")
    p.add_argument("--away-xi", type=str, default=None, help="Comma-separated away starting XI player names")
    p.add_argument("--odds", type=float, nargs=3, metavar=("H", "D", "A"), default=None, help="Pre-match 1X2 decimal odds")
    p.add_argument("--odds-over25", type=float, default=None, help="Over 2.5 goals decimal odds")
    p.add_argument("--odds-under25", type=float, default=None, help="Under 2.5 goals decimal odds")

    # Batch mode flags
    p.add_argument("--input", type=str, default=None, help="Path to batch fixtures CSV or JSON")
    p.add_argument("--output", type=str, default=None, help="Optional output path (.csv or .json)")
    p.add_argument("--json", action="store_true", help="Print raw JSON output to stdout")
    return p.parse_args()


def _pretty_print(res: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"  {res['match']}  [{res['league']}]  {res['date']} {res['time']}".rstrip())
    if res.get("referee"):
        print(f"  Referee: {res['referee']}")
    print(f"  Track used: {res['track_used']}")
    print("-" * 72)
    print(
        f"  PICK: {res['prediction']} ({res['prediction_label']})  "
        f"|  Confidence: {res['confidence'] * 100:.1f}%"
    )
    print(
        f"  1X2 Probs :  H {res['prob_home']*100:5.1f}% (fair {res['fair_odds_home']:.2f})  "
        f"|  D {res['prob_draw']*100:5.1f}% (fair {res['fair_odds_draw']:.2f})  "
        f"|  A {res['prob_away']*100:5.1f}% (fair {res['fair_odds_away']:.2f})"
    )
    print(
        f"  Goals (xG):  {res['expected_home_goals']:.2f} - {res['expected_away_goals']:.2f}  "
        f"(total {res['expected_total_goals']:.2f})  "
        f"|  O2.5: {res['prob_over_25']*100:.1f}%  |  BTTS: {res['prob_btts_yes']*100:.1f}%"
    )
    top_sc = ", ".join(f"{s['score']} ({s['prob']*100:.1f}%)" for s in res["top_scorelines"][:5])
    print(f"  Top Scores:  {top_sc}")

    ctx = res.get("context", {})
    print(
        f"  Context   :  Elo {ctx.get('home_elo')} vs {ctx.get('away_elo')}  "
        f"|  Rest {ctx.get('home_rest_days')}d vs {ctx.get('away_rest_days')}d  "
        f"|  Travel {ctx.get('away_travel_km')} km  "
        f"|  XI val ratio {ctx.get('xi_value_ratio')}"
    )

    va = res.get("value_analysis")
    if va:
        bv = va.get("best_value_pick", "NO_VALUE")
        print(f"  Value Scan:  Best value pick = {bv}")
        for k in ("H", "D", "A"):
            d = va[k]
            print(
                f"      {k}: odds {d['odds']:.2f} | imp {d['implied_prob']*100:4.1f}% "
                f"| edge {d['pure_model_edge']*100:+5.1f}% | EV {d['ev']*100:+5.1f}% "
                f"| 1/4-Kelly {d['kelly_quarter_pct']:.2f}%"
            )

    for w in res.get("warnings", []):
        print(f"  [!] {w}")


def _flatten_for_csv(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        flat = {
            k: v
            for k, v in r.items()
            if k not in ("top_scorelines", "pure_track_probs", "value_analysis", "context", "warnings")
        }
        flat["top_scoreline_1"] = r["top_scorelines"][0]["score"] if r.get("top_scorelines") else ""
        flat["top_scoreline_2"] = r["top_scorelines"][1]["score"] if len(r.get("top_scorelines", [])) > 1 else ""
        if r.get("pure_track_probs"):
            flat["pure_prob_home"] = r["pure_track_probs"]["H"]
            flat["pure_prob_draw"] = r["pure_track_probs"]["D"]
            flat["pure_prob_away"] = r["pure_track_probs"]["A"]
        if r.get("value_analysis"):
            flat["best_value_pick"] = r["value_analysis"].get("best_value_pick")
            flat["edge_h"] = r["value_analysis"]["H"]["pure_model_edge"]
            flat["edge_d"] = r["value_analysis"]["D"]["pure_model_edge"]
            flat["edge_a"] = r["value_analysis"]["A"]["pure_model_edge"]
        for ck, cv in (r.get("context") or {}).items():
            flat[f"ctx_{ck}"] = cv
        rows.append(flat)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    predictor = FootballPredictor(args.model_dir)

    if args.input:
        inp = Path(args.input)
        if inp.suffix.lower() == ".json":
            with open(inp, "r", encoding="utf-8") as f:
                fixtures = json.load(f)
        else:
            fixtures = pd.read_csv(inp)
        results = predictor.predict_batch(fixtures, track=args.track)
    elif args.home and args.away:
        fixture: dict[str, Any] = {
            "home_team": args.home,
            "away_team": args.away,
            "league": args.league,
            "date": args.date,
            "time": args.time,
            "referee": args.referee,
            "home_manager": args.home_manager,
            "away_manager": args.away_manager,
            "home_xi": args.home_xi,
            "away_xi": args.away_xi,
            "odds_over25": args.odds_over25,
            "odds_under25": args.odds_under25,
        }
        if args.odds:
            fixture["odds_h"], fixture["odds_d"], fixture["odds_a"] = args.odds
        results = [predictor.predict_one(fixture, track=args.track)]
    else:
        raise SystemExit("Provide either --home and --away OR --input <fixtures.csv|json>")

    if args.output:
        out_p = Path(args.output)
        if out_p.suffix.lower() == ".json":
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        else:
            _flatten_for_csv(results).to_csv(out_p, index=False)
        print(f"Saved {len(results)} prediction(s) to {out_p}")

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            _pretty_print(r)
        print("=" * 72)


if __name__ == "__main__":
    main()

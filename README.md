# ⚽ `football_pred_2026`

A **multi-source, zero-leakage football (soccer) match prediction pipeline** built for training in **Google Colab** (with GPU support) and easy **pre-match inference** on single matches or fixture lists.

---

## ✨ Key Features

- **Diverse Open-Source Data (Automatic Download + Caching + Graceful Fallbacks)**
  - **`football-data.co.uk`**: 11 European leagues (`E0`, `E1`, `SP1`, `D1`, `I1`, `F1`, `N1`, `P1`, `B1`, `T1`, `SC0`) across 2014/15–2026/27 — match scores, kickoff times, referees, shots, shots on target, fouls, corners, cards, halftime scores, and pre-match bookmaker odds (`Pinnacle`, `Bet365`, `Max`, `Avg`, Over/Under 2.5, Asian Handicap).
  - **Transfermarkt Open Data (`dcaribou/transfermarkt-datasets` via Cloudflare R2)**: players, starting XI lineups, **point-in-time** market valuations, player rolling goals/assists/cards, fatigue (minutes played in last 7/14/30 days), lineup continuity, missing recent G+A share (injury/rotation proxy), managers & tenure, stadiums, capacity, attendance, and referee coverage for non-EPL leagues!
  - **Understat (`understatapi`, optional/fault-tolerant)**: match-level Expected Goals (`xG` / `xGA`) for Top 5 European leagues.
  - **Stadium GPS Coordinates (`jokecamp/FootballData`)**: venue lat/lon, **Haversine away-team travel distance (km)**, and derby indicator.

- **Strict Zero-Leakage Feature Engineering**
  - Every rolling stat, Elo rating, league table standing, H2H record, referee tendency, manager stat, and player valuation is computed **strictly before kickoff**.
  - `player_valuations` uses backward `pd.merge_asof(..., allow_exact_matches=False)` — zero future value leakage!
  - Referee & manager stats use **Empirical-Bayes shrinkage** toward league averages so low-sample rookies don't overfit.
  - Expanding-window **Dixon-Coles bivariate Poisson** ratings fitted strictly on past matches.
  - Chronological **Train / Validation / Test** splits (never random K-fold!).

- **Dual-Track Multi-Model Ensemble**
  - **Track A (`pure`)**: Football-only model (NO betting odds) — learns genuine football strength and detects value disagreements vs bookmakers.
  - **Track B (`market`)**: Combines football signals with power-de-vigged pre-match odds (`Pinnacle` / `Avg` / `Bet365`).
  - **Models**: `LightGBM` + `XGBoost` + `CatBoost` + `PyTorch Residual Tabular NN (Entity Embeddings)` + `Dixon-Coles` baseline.
  - **Calibration & Optimization**: SLSQP weights minimizing **Log-Loss + 1.5 × RPS** on validation fold + **Temperature Scaling**.
  - **Multi-Task Outputs**: 1X2 probabilities, fair odds, Double Chance, expected goals (`λ_H`, `λ_A`), Over/Under `1.5/2.5/3.5`, BTTS, and **top 5 exact scorelines**!

- **Evaluation & Backtesting**
  - Log-Loss, **Ranked Probability Score (RPS)**, Brier Score, Accuracy, Expected Calibration Error (ECE), ROC-AUC (O2.5 / BTTS), RMSE/MAE (goals).
  - Benchmarked directly against de-vigged Pinnacle/Avg market odds and standalone Dixon-Coles.
  - Calibration curves, feature importance charts, model comparison plots, and simulated out-of-sample **value-betting backtest** (flat 1% & Quarter-Kelly).

---

## 📁 Project Structure

```text
football_pred_2026/
├── configs/
│   └── default.yaml              # Leagues, seasons, sources, features & training config
├── examples/
│   └── sample_fixtures.csv       # Template CSV for batch pre-match predictions
├── notebooks/
│   └── train_colab.ipynb         # One-click Google Colab notebook (GPU + Drive saving)
├── src/
│   ├── data/
│   │   ├── football_data_uk.py   # football-data.co.uk CSV collector
│   │   ├── transfermarkt.py      # Transfermarkt R2 compressed tables collector
│   │   ├── external_sources.py   # Understat xG, stadium GPS & ClubElo live
│   │   ├── team_mapping.py       # Canonical aliases & rapidfuzz cross-source matcher
│   │   └── pipeline.py           # Unified data merger & caching
│   ├── features/
│   │   ├── elo.py                # Dynamic overall + attack/defense + momentum Elo
│   │   ├── dixon_coles.py        # Time-decayed Dixon-Coles & scoreline matrix
│   │   ├── player_features.py    # Point-in-time XI value, form, fatigue & continuity
│   │   └── builder.py            # Master chronological feature engine & state tracker
│   ├── models/
│   │   ├── neural_net.py         # PyTorch Residual Tabular NN (Entity Embeddings, CUDA)
│   │   ├── ensemble.py           # LGB / XGB / CB / NN ensemble, calibrator & aux heads
│   │   └── evaluation.py         # Metrics, plots & value-betting backtest
│   ├── predictor.py              # Self-contained FootballPredictor inference engine
│   └── utils.py                  # De-vigging, RPS, Brier, ECE, Haversine, Kelly
├── tests/
│   └── smoke_test.py             # Fast offline unit + leakage + round-trip tests
├── train.py                      # End-to-end training CLI
├── predict.py                    # Single-match & batch CSV/JSON prediction CLI
└── requirements.txt
```

---

## 🚀 Quickstart (Google Colab — Recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload/open `notebooks/train_colab.ipynb` from this repo (`Kenlusa/football_pred_2026`).
2. Switch runtime to **GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run all cells — the notebook:
   - Clones this repository & installs `requirements.txt`
   - Optionally mounts Google Drive so your trained model persists forever
   - Runs `tests/smoke_test.py`
   - Downloads data, builds features, trains all models, saves diagnostic plots & evaluation summary
   - Saves the self-contained model bundle to `models/football_pred_bundle/` (or Google Drive)
   - Runs live single-match & batch CSV predictions!

---

## 💻 Training & Inference Commands

### Train
```bash
python train.py --config configs/default.yaml
python train.py --config configs/default.yaml --optuna          # Enable Optuna tuning
python train.py --config configs/default.yaml --skip-download   # Reuse cached features.parquet
python train.py --config configs/default.yaml --no-nn           # Fast CPU run (skip PyTorch NN)
```

### Predict a Single Match
```bash
python predict.py \
  --model-dir models/football_pred_bundle \
  --home "Arsenal" \
  --away "Chelsea" \
  --league E0 \
  --date "2026-12-20" \
  --time "16:30" \
  --referee "M Oliver" \
  --odds 1.85 3.60 4.20
```

You can also pass confirmed pre-match starting lineups & managers (optional):
```bash
python predict.py \
  --home "Liverpool" --away "Man City" --league E0 --date "2026-12-21" \
  --home-xi "Alisson,Virgil van Dijk,Mohamed Salah" \
  --away-xi "Ederson,Ruben Dias,Erling Haaland" \
  --odds 2.35 3.40 2.95
```

### Predict a Batch of Matches (CSV or JSON)
```bash
python predict.py \
  --model-dir models/football_pred_bundle \
  --input examples/sample_fixtures.csv \
  --output predictions.csv
```

See [`examples/sample_fixtures.csv`](examples/sample_fixtures.csv) for supported columns. Only `home_team` and `away_team` are strictly required — missing `league`, `date`, `time`, `referee`, `odds`, `managers`, or `xi` gracefully fall back to the saved state!

### Python API
```python
from src.predictor import FootballPredictor

predictor = FootballPredictor("models/football_pred_bundle")
pred = predictor.predict_one({
    "home_team": "Arsenal",
    "away_team": "Chelsea",
    "date": "2026-12-20",
    "time": "16:30",
    "referee": "M Oliver",
    "odds_h": 1.85, "odds_d": 3.60, "odds_a": 4.20,
})
print(pred["prediction"], pred["prob_home"], pred["prob_draw"], pred["prob_away"], pred["top_scorelines"])
```

---

## ⚠️ Disclaimer

This project is built for **sports analytics, machine learning research, and educational purposes**. Sports outcomes are inherently noisy and simulated backtest ROI does **not** guarantee future profitability. Please gamble responsibly if ever using model insights externally.

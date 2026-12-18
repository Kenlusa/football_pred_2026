"""
Multi-model ensemble trainer, probability calibrator, and multi-task predictor.
Trains LightGBM, XGBoost, CatBoost, and PyTorch Residual Tabular NN on chronological splits,
learns optimal non-negative ensemble weights minimizing Log-Loss + RPS, and fits calibration.
Also trains auxiliary Poisson expected-goals, Over/Under 2.5, and BTTS heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

from src.features.builder import CATEGORICAL_COLS
from src.utils import ensure_dir, get_logger, ranked_probability_score

logger = get_logger(__name__)


def _prep_pandas_cats(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str], cat_categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Prepare DataFrame with consistent pandas Categorical dtypes for LightGBM / XGBoost."""
    X = df[feature_cols].copy()
    cats_out: dict[str, list[str]] = {}
    for c in cat_cols:
        if c not in X.columns:
            continue
        vals = X[c].fillna("UNKNOWN").astype(str)
        if cat_categories is None:
            uniq = sorted(set(vals.tolist()) | {"UNKNOWN"})
        else:
            uniq = cat_categories[c]
            vals = vals.where(vals.isin(uniq), "UNKNOWN")
        cats_out[c] = uniq
        X[c] = pd.Categorical(vals, categories=uniq)
    return X, cats_out


def _prep_catboost_df(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].fillna("UNKNOWN").astype(str)
    return X


class TemperatureScaler:
    """Single-parameter temperature scaling for well-calibrated multi-class probabilities."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        log_p = np.log(np.clip(probs, 1e-7, 1.0))

        def obj(t_arr: np.ndarray) -> float:
            t = float(t_arr[0])
            scaled = softmax(log_p / t, axis=1)
            return float(log_loss(y_true, scaled, labels=[0, 1, 2]))

        res = minimize(obj, x0=[1.0], bounds=[(0.3, 3.5)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        log_p = np.log(np.clip(probs, 1e-7, 1.0))
        return softmax(log_p / self.temperature, axis=1)


class IsotonicMultiCalibrator:
    """Per-class isotonic regression followed by renormalization."""

    def __init__(self) -> None:
        self.calibrators: list[IsotonicRegression] = []

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "IsotonicMultiCalibrator":
        self.calibrators = []
        for k in range(3):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995)
            iso.fit(probs[:, k], (y_true == k).astype(float))
            self.calibrators.append(iso)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        out = np.column_stack([cal.transform(probs[:, k]) for k, cal in enumerate(self.calibrators)])
        s = out.sum(axis=1, keepdims=True)
        return np.where(s > 0, out / s, probs)


def optimize_ensemble_weights(
    val_preds: dict[str, np.ndarray],
    y_val: np.ndarray,
    rps_weight: float = 1.5,
) -> dict[str, float]:
    """Find non-negative simplex weights minimizing Log-Loss + rps_weight * RPS on validation fold."""
    names = list(val_preds.keys())
    if len(names) == 1:
        return {names[0]: 1.0}
    mats = [np.clip(val_preds[n], 1e-6, 1.0) for n in names]

    def loss_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        s = w.sum()
        if s <= 0:
            return 1e9
        w = w / s
        blend = sum(wi * m for wi, m in zip(w, mats))
        blend = blend / blend.sum(axis=1, keepdims=True)
        ll = log_loss(y_val, blend, labels=[0, 1, 2])
        rps = ranked_probability_score(y_val, blend)
        return float(ll + rps_weight * rps)

    x0 = np.ones(len(names)) / len(names)
    bounds = [(0.0, 1.0)] * len(names)
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / max(1e-12, w_opt.sum())
    return {n: float(w_opt[i]) for i, n in enumerate(names)}


class MatchOutcomeEnsemble:
    """Complete multi-model 1X2 ensemble for one feature track ('pure' or 'market')."""

    def __init__(self, track_name: str, feature_cols: list[str], cfg: dict[str, Any]):
        self.track_name = track_name
        self.feature_cols = list(feature_cols)
        self.cat_cols = [c for c in CATEGORICAL_COLS if c in self.feature_cols]
        self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
        self.cfg = cfg
        self.cat_categories: dict[str, list[str]] = {}
        self.models: dict[str, Any] = {}
        self.weights: dict[str, float] = {}
        self.calibrator: TemperatureScaler | IsotonicMultiCalibrator | None = None
        self.val_metrics_: dict[str, dict[str, float]] = {}

    def _tune_lgb(self, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, n_trials: int) -> dict[str, Any]:
        import lightgbm as lgb
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        seed = int(self.cfg["project"].get("seed", 42))

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 40, 200),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 15.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
                "n_estimators": 1500,
                "random_state": seed,
                "n_jobs": -1,
                "verbose": -1,
            }
            m = lgb.LGBMClassifier(**params)
            m.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            preds = m.predict_proba(X_va)
            return float(log_loss(y_va, preds, labels=[0, 1, 2]))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        logger.info("[%s] Optuna best LGB log-loss: %.5f | params: %s", self.track_name, study.best_value, study.best_params)
        return study.best_params

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        t_cfg = self.cfg["training"]
        m_flags = t_cfg.get("models", {})
        seed = int(self.cfg["project"].get("seed", 42))

        y_tr = df_train["target_1x2"].to_numpy(dtype=int)
        y_va = df_val["target_1x2"].to_numpy(dtype=int)

        X_tr_pd, self.cat_categories = _prep_pandas_cats(df_train, self.feature_cols, self.cat_cols, None)
        X_va_pd, _ = _prep_pandas_cats(df_val, self.feature_cols, self.cat_cols, self.cat_categories)

        val_preds: dict[str, np.ndarray] = {}

        # 1. LightGBM
        if m_flags.get("lightgbm", True):
            try:
                import lightgbm as lgb

                params: dict[str, Any] = {
                    "objective": "multiclass",
                    "num_class": 3,
                    "metric": "multi_logloss",
                    "learning_rate": 0.02,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 100,
                    "subsample": 0.80,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.60,
                    "reg_alpha": 2.0,
                    "reg_lambda": 5.0,
                    "n_estimators": 2000,
                    "random_state": seed,
                    "n_jobs": -1,
                    "verbose": -1,
                }
                opt_cfg = t_cfg.get("optuna", {})
                if opt_cfg.get("enabled", False):
                    tuned = self._tune_lgb(X_tr_pd, y_tr, X_va_pd, y_va, int(opt_cfg.get("n_trials", 25)))
                    params.update(tuned)

                model = lgb.LGBMClassifier(**params)
                model.fit(
                    X_tr_pd, y_tr,
                    eval_set=[(X_va_pd, y_va)],
                    callbacks=[lgb.early_stopping(80, verbose=False)],
                )
                self.models["lightgbm"] = model
                val_preds["lightgbm"] = model.predict_proba(X_va_pd)
                logger.info(
                    "[%s] LightGBM val | logloss=%.4f | RPS=%.4f | best_iter=%s",
                    self.track_name,
                    log_loss(y_va, val_preds["lightgbm"], labels=[0, 1, 2]),
                    ranked_probability_score(y_va, val_preds["lightgbm"]),
                    getattr(model, "best_iteration_", "?"),
                )
            except Exception as exc:
                logger.warning("[%s] LightGBM skipped due to error: %s", self.track_name, exc)

        # 2. XGBoost
        if m_flags.get("xgboost", True):
            try:
                import xgboost as xgb

                model = xgb.XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    enable_categorical=True,
                    max_cat_to_onehot=4,
                    learning_rate=0.02,
                    max_depth=4,
                    min_child_weight=25,
                    subsample=0.80,
                    colsample_bytree=0.55,
                    reg_alpha=2.5,
                    reg_lambda=8.0,
                    n_estimators=2000,
                    early_stopping_rounds=80,
                    random_state=seed,
                    n_jobs=-1,
                )
                model.fit(X_tr_pd, y_tr, eval_set=[(X_va_pd, y_va)], verbose=False)
                self.models["xgboost"] = model
                val_preds["xgboost"] = model.predict_proba(X_va_pd)
                logger.info(
                    "[%s] XGBoost  val | logloss=%.4f | RPS=%.4f",
                    self.track_name,
                    log_loss(y_va, val_preds["xgboost"], labels=[0, 1, 2]),
                    ranked_probability_score(y_va, val_preds["xgboost"]),
                )
            except Exception as exc:
                logger.warning("[%s] XGBoost skipped due to error: %s", self.track_name, exc)

        # 3. CatBoost
        if m_flags.get("catboost", True):
            try:
                from catboost import CatBoostClassifier

                X_tr_cb = _prep_catboost_df(df_train, self.feature_cols, self.cat_cols)
                X_va_cb = _prep_catboost_df(df_val, self.feature_cols, self.cat_cols)
                model = CatBoostClassifier(
                    loss_function="MultiClass",
                    eval_metric="MultiClass",
                    iterations=2200,
                    learning_rate=0.025,
                    depth=5,
                    l2_leaf_reg=8.0,
                    random_strength=1.5,
                    rsm=0.65,
                    random_seed=seed,
                    early_stopping_rounds=100,
                    verbose=0,
                    allow_writing_files=False,
                )
                model.fit(X_tr_cb, y_tr, cat_features=self.cat_cols, eval_set=(X_va_cb, y_va), use_best_model=True)
                self.models["catboost"] = model
                val_preds["catboost"] = model.predict_proba(X_va_cb)
                logger.info(
                    "[%s] CatBoost val | logloss=%.4f | RPS=%.4f",
                    self.track_name,
                    log_loss(y_va, val_preds["catboost"], labels=[0, 1, 2]),
                    ranked_probability_score(y_va, val_preds["catboost"]),
                )
            except Exception as exc:
                logger.warning("[%s] CatBoost skipped due to error: %s", self.track_name, exc)

        # 4. PyTorch Residual Tabular NN (Entity Embeddings, CUDA GPU if available)
        if m_flags.get("neural_net", True):
            try:
                from src.models.neural_net import TabularNNWrapper

                nn_cfg = t_cfg.get("neural_net", {})
                model = TabularNNWrapper(
                    num_cols=self.num_cols,
                    cat_cols=self.cat_cols,
                    hidden_dims=nn_cfg.get("hidden_dims", [256, 128, 64]),
                    dropout=float(nn_cfg.get("dropout", 0.30)),
                    lr=float(nn_cfg.get("lr", 1e-3)),
                    weight_decay=float(nn_cfg.get("weight_decay", 5e-4)),
                    batch_size=int(nn_cfg.get("batch_size", 256)),
                    epochs=int(nn_cfg.get("epochs", 40)),
                    patience=int(nn_cfg.get("patience", 8)),
                )
                model.fit(df_train, y_tr, df_val, y_va)
                self.models["neural_net"] = model
                val_preds["neural_net"] = model.predict_proba(df_val)
                logger.info(
                    "[%s] ResNetNN val | logloss=%.4f | RPS=%.4f",
                    self.track_name,
                    log_loss(y_va, val_preds["neural_net"], labels=[0, 1, 2]),
                    ranked_probability_score(y_va, val_preds["neural_net"]),
                )
            except Exception as exc:
                logger.warning("[%s] PyTorch NN skipped due to error: %s", self.track_name, exc)

        if not self.models:
            raise RuntimeError(f"[{self.track_name}] No models succeeded during training!")

        # Optimize ensemble weights on validation fold
        self.weights = optimize_ensemble_weights(val_preds, y_va, rps_weight=1.5)
        raw_blend = self._blend(val_preds)
        logger.info("[%s] Optimized ensemble weights: %s", self.track_name, {k: round(v, 3) for k, v in self.weights.items()})
        logger.info(
            "[%s] Raw Blend val | logloss=%.4f | RPS=%.4f",
            self.track_name,
            log_loss(y_va, raw_blend, labels=[0, 1, 2]),
            ranked_probability_score(y_va, raw_blend),
        )

        # Probability calibration
        cal_method = str(t_cfg.get("calibration", "temperature")).lower()
        if cal_method == "temperature":
            cal = TemperatureScaler().fit(raw_blend, y_va)
            self.calibrator = cal
            logger.info("[%s] Temperature scaling fitted (T=%.3f)", self.track_name, cal.temperature)
        elif cal_method == "isotonic":
            cal_iso = IsotonicMultiCalibrator().fit(raw_blend, y_va)
            self.calibrator = cal_iso
            logger.info("[%s] Isotonic calibration fitted", self.track_name)
        else:
            self.calibrator = None

        cal_blend = self.calibrator.transform(raw_blend) if self.calibrator is not None else raw_blend
        val_preds["ensemble"] = cal_blend
        return val_preds

    def _blend(self, preds_dict: dict[str, np.ndarray]) -> np.ndarray:
        blend = sum(self.weights[k] * preds_dict[k] for k in self.weights if k in preds_dict)
        blend = np.clip(blend, 1e-6, 1.0)
        return blend / blend.sum(axis=1, keepdims=True)

    def predict_all_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        X_pd, _ = _prep_pandas_cats(df, self.feature_cols, self.cat_cols, self.cat_categories)
        for name, model in self.models.items():
            if name == "catboost":
                X_cb = _prep_catboost_df(df, self.feature_cols, self.cat_cols)
                out[name] = model.predict_proba(X_cb)
            elif name == "neural_net":
                out[name] = model.predict_proba(df)
            else:
                out[name] = model.predict_proba(X_pd)
        raw_blend = self._blend(out)
        out["ensemble_raw"] = raw_blend
        out["ensemble"] = self.calibrator.transform(raw_blend) if self.calibrator is not None else raw_blend
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_all_components(df)["ensemble"]

    def get_feature_importance(self, top_n: int = 25) -> pd.DataFrame:
        """Return top feature importances from LightGBM (or XGBoost/CatBoost fallback)."""
        if "lightgbm" in self.models:
            imp = self.models["lightgbm"].booster_.feature_importance(importance_type="gain")
            df_imp = pd.DataFrame({"feature": self.feature_cols, "importance": imp})
        elif "xgboost" in self.models:
            imp = self.models["xgboost"].feature_importances_
            df_imp = pd.DataFrame({"feature": self.feature_cols, "importance": imp})
        elif "catboost" in self.models:
            imp = self.models["catboost"].get_feature_importance()
            df_imp = pd.DataFrame({"feature": self.feature_cols, "importance": imp})
        else:
            return pd.DataFrame(columns=["feature", "importance"])
        return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    def save(self, folder: str | Path) -> None:
        out_dir = ensure_dir(Path(folder) / self.track_name)
        meta = {
            "track_name": self.track_name,
            "feature_cols": self.feature_cols,
            "cat_cols": self.cat_cols,
            "num_cols": self.num_cols,
            "cat_categories": self.cat_categories,
            "weights": self.weights,
            "calibrator": self.calibrator,
            "model_names": list(self.models.keys()),
        }
        joblib.dump(meta, out_dir / "meta.joblib", compress=3)

        for name, model in self.models.items():
            if name == "neural_net":
                joblib.dump(model.to_state(), out_dir / "neural_net.joblib", compress=3)
            elif name == "catboost":
                model.save_model(str(out_dir / "catboost.cbm"))
            else:
                joblib.dump(model, out_dir / f"{name}.joblib", compress=3)

    @classmethod
    def load(cls, folder: str | Path, track_name: str, cfg: dict[str, Any] | None = None) -> "MatchOutcomeEnsemble":
        in_dir = Path(folder) / track_name
        meta = joblib.load(in_dir / "meta.joblib")
        ens = cls(track_name=meta["track_name"], feature_cols=meta["feature_cols"], cfg=cfg or {})
        ens.cat_cols = meta["cat_cols"]
        ens.num_cols = meta["num_cols"]
        ens.cat_categories = meta["cat_categories"]
        ens.weights = meta["weights"]
        ens.calibrator = meta["calibrator"]

        for name in meta["model_names"]:
            if name == "neural_net":
                from src.models.neural_net import TabularNNWrapper

                ens.models[name] = TabularNNWrapper.from_state(joblib.load(in_dir / "neural_net.joblib"))
            elif name == "catboost":
                from catboost import CatBoostClassifier

                cb = CatBoostClassifier()
                cb.load_model(str(in_dir / "catboost.cbm"))
                ens.models[name] = cb
            else:
                ens.models[name] = joblib.load(in_dir / f"{name}.joblib")
        return ens


class AuxiliaryHeads:
    """
    Secondary multi-task heads trained with LightGBM:
      - home_goals_reg / away_goals_reg (Poisson objective -> expected goals lambda!)
      - over25_clf (binary Over 2.5 goals)
      - btts_clf (binary Both Teams To Score)
    """

    def __init__(self, feature_cols: list[str], seed: int = 42):
        self.feature_cols = list(feature_cols)
        self.cat_cols = [c for c in CATEGORICAL_COLS if c in self.feature_cols]
        self.cat_categories: dict[str, list[str]] = {}
        self.seed = seed
        self.models: dict[str, Any] = {}

    def fit(self, df_train: pd.DataFrame, df_val: pd.DataFrame, train_goals: bool = True, train_over25: bool = True, train_btts: bool = True) -> None:
        import lightgbm as lgb

        X_tr, self.cat_categories = _prep_pandas_cats(df_train, self.feature_cols, self.cat_cols, None)
        X_va, _ = _prep_pandas_cats(df_val, self.feature_cols, self.cat_cols, self.cat_categories)

        base_params = {
            "learning_rate": 0.02,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 100,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.60,
            "reg_alpha": 2.0,
            "reg_lambda": 6.0,
            "n_estimators": 1500,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
        }

        if train_goals:
            for side in ("home_goals", "away_goals"):
                m = lgb.LGBMRegressor(objective="poisson", **base_params)
                m.fit(
                    X_tr, df_train[side].to_numpy(dtype=float),
                    eval_set=[(X_va, df_val[side].to_numpy(dtype=float))],
                    callbacks=[lgb.early_stopping(70, verbose=False)],
                )
                self.models[side] = m
            logger.info("Trained Poisson expected-goals heads (home_goals, away_goals)")

        if train_over25:
            m = lgb.LGBMClassifier(objective="binary", **base_params)
            m.fit(
                X_tr, df_train["target_over25"].to_numpy(dtype=int),
                eval_set=[(X_va, df_val["target_over25"].to_numpy(dtype=int))],
                callbacks=[lgb.early_stopping(70, verbose=False)],
            )
            self.models["over25"] = m
            logger.info("Trained Over 2.5 binary classifier")

        if train_btts:
            m = lgb.LGBMClassifier(objective="binary", **base_params)
            m.fit(
                X_tr, df_train["target_btts"].to_numpy(dtype=int),
                eval_set=[(X_va, df_val["target_btts"].to_numpy(dtype=int))],
                callbacks=[lgb.early_stopping(70, verbose=False)],
            )
            self.models["btts"] = m
            logger.info("Trained BTTS binary classifier")

    def predict(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X, _ = _prep_pandas_cats(df, self.feature_cols, self.cat_cols, self.cat_categories)
        out: dict[str, np.ndarray] = {}
        if "home_goals" in self.models:
            out["lambda_home"] = np.clip(self.models["home_goals"].predict(X), 0.1, 6.0)
        if "away_goals" in self.models:
            out["lambda_away"] = np.clip(self.models["away_goals"].predict(X), 0.1, 6.0)
        if "over25" in self.models:
            out["prob_over25_clf"] = self.models["over25"].predict_proba(X)[:, 1]
        if "btts" in self.models:
            out["prob_btts_clf"] = self.models["btts"].predict_proba(X)[:, 1]
        return out

    def save(self, folder: str | Path) -> None:
        out_dir = ensure_dir(Path(folder) / "aux_heads")
        joblib.dump(
            {
                "feature_cols": self.feature_cols,
                "cat_cols": self.cat_cols,
                "cat_categories": self.cat_categories,
                "models": self.models,
            },
            out_dir / "aux_heads.joblib",
            compress=3,
        )

    @classmethod
    def load(cls, folder: str | Path) -> "AuxiliaryHeads | None":
        path = Path(folder) / "aux_heads" / "aux_heads.joblib"
        if not path.exists():
            return None
        d = joblib.load(path)
        ah = cls(feature_cols=d["feature_cols"])
        ah.cat_cols = d["cat_cols"]
        ah.cat_categories = d["cat_categories"]
        ah.models = d["models"]
        return ah

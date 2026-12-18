"""
Time-decayed Dixon-Coles bivariate Poisson model (1997).
Provides:
  - Team attack/defense strengths & home advantage per league
  - Exact scoreline probability matrix (0..max_goals x 0..max_goals)
  - 1X2, Over/Under (1.5/2.5/3.5), BTTS, Double Chance, and top scorelines
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def score_matrix_from_lambdas(
    lam_home: float,
    lam_away: float,
    rho: float = -0.05,
    max_goals: int = 10,
) -> np.ndarray:
    """Build normalized (max_goals+1, max_goals+1) scoreline probability matrix with Dixon-Coles tau."""
    lam_home = float(np.clip(lam_home, 0.05, 7.0))
    lam_away = float(np.clip(lam_away, 0.05, 7.0))
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g, lam_home)
    pa = poisson.pmf(g, lam_away)
    mat = np.outer(ph, pa)

    # Dixon-Coles low-score correlation adjustment
    if rho != 0.0:
        tau_00 = max(0.05, 1.0 - lam_home * lam_away * rho)
        tau_01 = max(0.05, 1.0 + lam_home * rho)
        tau_10 = max(0.05, 1.0 + lam_away * rho)
        tau_11 = max(0.05, 1.0 - rho)
        mat[0, 0] *= tau_00
        mat[0, 1] *= tau_01
        mat[1, 0] *= tau_10
        mat[1, 1] *= tau_11

    total = mat.sum()
    if total > 0:
        mat /= total
    return mat


def derive_markets_from_matrix(mat: np.ndarray) -> dict[str, Any]:
    """Derive 1X2, O/U, BTTS, Double Chance, and top exact scorelines from a score matrix."""
    n = mat.shape[0]
    p_home = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, k=1).sum())

    # Normalize tiny floating drift
    s = p_home + p_draw + p_away
    if s > 0:
        p_home, p_draw, p_away = p_home / s, p_draw / s, p_away / s

    h_idx, a_idx = np.indices((n, n))
    tot = h_idx + a_idx
    p_over15 = float(mat[tot > 1].sum())
    p_over25 = float(mat[tot > 2].sum())
    p_over35 = float(mat[tot > 3].sum())
    p_btts = float(mat[(h_idx >= 1) & (a_idx >= 1)].sum())

    flat_idx = np.argsort(mat.ravel())[::-1][:5]
    top_scores = [
        {"score": f"{i // n}-{i % n}", "prob": round(float(mat.ravel()[i]), 4)}
        for i in flat_idx
    ]

    return {
        "prob_home": p_home,
        "prob_draw": p_draw,
        "prob_away": p_away,
        "prob_1x": p_home + p_draw,
        "prob_x2": p_draw + p_away,
        "prob_12": p_home + p_away,
        "prob_over_15": p_over15,
        "prob_over_25": p_over25,
        "prob_under_25": 1.0 - p_over25,
        "prob_over_35": p_over35,
        "prob_btts_yes": p_btts,
        "prob_btts_no": 1.0 - p_btts,
        "top_scores": top_scores,
    }


class DixonColesModel:
    """Fast time-decayed Dixon-Coles MLE estimator with L2 regularization."""

    def __init__(self, xi: float = 0.002, reg: float = 0.02, max_goals: int = 9):
        self.xi = xi
        self.reg = reg
        self.max_goals = max_goals
        self.teams: list[str] = []
        self.team_to_idx: dict[str, int] = {}
        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}
        self.home_adv: float = 0.25
        self.rho: float = -0.05
        self.intercept: float = 0.15
        self.is_fitted: bool = False

    def fit(
        self,
        home_teams: np.ndarray,
        away_teams: np.ndarray,
        home_goals: np.ndarray,
        away_goals: np.ndarray,
        dates: np.ndarray,
        ref_date: pd.Timestamp | None = None,
        warm_start: "DixonColesModel | None" = None,
    ) -> "DixonColesModel":
        n = len(home_goals)
        if n < 30:
            self.is_fitted = False
            return self

        teams = sorted(set(home_teams) | set(away_teams))
        t = len(teams)
        t_idx = {name: i for i, name in enumerate(teams)}

        hi = np.array([t_idx[h] for h in home_teams], dtype=np.int32)
        ai = np.array([t_idx[a] for a in away_teams], dtype=np.int32)
        hg = np.asarray(home_goals, dtype=np.float64)
        ag = np.asarray(away_goals, dtype=np.float64)

        dt = pd.to_datetime(dates)
        if ref_date is None:
            ref_date = dt.max()
        days_ago = np.maximum(0.0, (ref_date - dt).days.to_numpy(dtype=np.float64))
        weights = np.exp(-self.xi * days_ago)

        # Parameter layout: [att (t), def (t), home_adv (1), intercept (1), rho (1)]
        x0 = np.zeros(2 * t + 3, dtype=np.float64)
        mean_g = max(0.5, float(np.average(0.5 * (hg + ag), weights=weights)))
        x0[2 * t] = 0.25  # home_adv
        x0[2 * t + 1] = math.log(mean_g)  # intercept
        x0[2 * t + 2] = -0.04  # rho

        if warm_start is not None and warm_start.is_fitted:
            for i, name in enumerate(teams):
                if name in warm_start.attack:
                    x0[i] = warm_start.attack[name]
                if name in warm_start.defense:
                    x0[t + i] = warm_start.defense[name]
            x0[2 * t] = warm_start.home_adv
            x0[2 * t + 1] = warm_start.intercept
            x0[2 * t + 2] = np.clip(warm_start.rho, -0.25, 0.25)

        mask_00 = (hg == 0) & (ag == 0)
        mask_01 = (hg == 0) & (ag == 1)
        mask_10 = (hg == 1) & (ag == 0)
        mask_11 = (hg == 1) & (ag == 1)
        log_fact = np.array([math.lgamma(int(g) + 1) for g in range(int(max(hg.max(), ag.max())) + 1)])
        const_term = log_fact[hg.astype(int)] + log_fact[ag.astype(int)]

        reg = self.reg
        w_sum = max(1.0, float(weights.sum()))

        def nll(params: np.ndarray) -> float:
            att = params[:t]
            defn = params[t : 2 * t]
            ha = params[2 * t]
            mu = params[2 * t + 1]
            rho = params[2 * t + 2]

            eta_h = np.clip(mu + ha + att[hi] - defn[ai], -3.0, 3.0)
            eta_a = np.clip(mu + att[ai] - defn[hi], -3.0, 3.0)
            lam_h = np.exp(eta_h)
            lam_a = np.exp(eta_a)

            ll = hg * eta_h - lam_h + ag * eta_a - lam_a - const_term

            tau = np.ones(n, dtype=np.float64)
            if mask_00.any():
                tau[mask_00] = 1.0 - lam_h[mask_00] * lam_a[mask_00] * rho
            if mask_01.any():
                tau[mask_01] = 1.0 + lam_h[mask_01] * rho
            if mask_10.any():
                tau[mask_10] = 1.0 + lam_a[mask_10] * rho
            if mask_11.any():
                tau[mask_11] = 1.0 - rho

            if np.any(tau <= 1e-4):
                return 1e9
            ll += np.log(tau)

            # Soft centering penalty so attack & defense stay identifiable without hard constraints
            center_pen = 2.0 * (att.mean() ** 2 + defn.mean() ** 2)
            l2_pen = reg * (np.sum(att ** 2) + np.sum(defn ** 2))
            return float(-np.sum(weights * ll) / w_sum + l2_pen + center_pen)

        bounds = [(-2.0, 2.0)] * (2 * t) + [(-0.5, 1.0), (-1.0, 1.5), (-0.25, 0.25)]
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120, "ftol": 1e-6})

        p = res.x
        att = p[:t] - p[:t].mean()
        defn = p[t : 2 * t] - p[t : 2 * t].mean()

        self.teams = teams
        self.team_to_idx = t_idx
        self.attack = {name: float(att[i]) for i, name in enumerate(teams)}
        self.defense = {name: float(defn[i]) for i, name in enumerate(teams)}
        self.home_adv = float(p[2 * t])
        self.intercept = float(p[2 * t + 1])
        self.rho = float(p[2 * t + 2])
        self.is_fitted = True
        return self

    def predict_lambdas(self, home: str, away: str) -> tuple[float, float]:
        if not self.is_fitted:
            return 1.45, 1.15
        att_h = self.attack.get(home, 0.0)
        def_h = self.defense.get(home, 0.0)
        att_a = self.attack.get(away, 0.0)
        def_a = self.defense.get(away, 0.0)
        lam_h = float(np.exp(np.clip(self.intercept + self.home_adv + att_h - def_a, -2.5, 2.5)))
        lam_a = float(np.exp(np.clip(self.intercept + att_a - def_h, -2.5, 2.5)))
        return lam_h, lam_a

    def predict_match(self, home: str, away: str) -> dict[str, Any]:
        lam_h, lam_a = self.predict_lambdas(home, away)
        mat = score_matrix_from_lambdas(lam_h, lam_a, rho=self.rho, max_goals=self.max_goals)
        out = derive_markets_from_matrix(mat)
        out["lambda_home"] = lam_h
        out["lambda_away"] = lam_a
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "xi": self.xi,
            "reg": self.reg,
            "max_goals": self.max_goals,
            "attack": self.attack,
            "defense": self.defense,
            "home_adv": self.home_adv,
            "rho": self.rho,
            "intercept": self.intercept,
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DixonColesModel":
        m = cls(xi=data["xi"], reg=data["reg"], max_goals=data["max_goals"])
        m.attack = dict(data["attack"])
        m.defense = dict(data["defense"])
        m.home_adv = float(data["home_adv"])
        m.rho = float(data["rho"])
        m.intercept = float(data["intercept"])
        m.is_fitted = bool(data["is_fitted"])
        return m


def compute_expanding_dixon_coles_features(
    matches: pd.DataFrame,
    xi: float = 0.002,
    min_history_days: int = 180,
    refit_interval_days: int = 30,
    lookback_years: int = 4,
) -> tuple[pd.DataFrame, dict[str, DixonColesModel]]:
    """
    Fit Dixon-Coles per league on strictly past matches (refit every `refit_interval_days`)
    and emit out-of-sample dc_* features for every match.
    Also returns the final fitted DixonColesModel per league for future inference.
    """
    dc_cols = [
        "dc_lam_home", "dc_lam_away", "dc_lam_diff", "dc_lam_total",
        "dc_prob_home", "dc_prob_draw", "dc_prob_away",
        "dc_prob_over25", "dc_prob_btts",
    ]
    out = pd.DataFrame(np.nan, index=matches.index, columns=dc_cols, dtype=float)
    final_models: dict[str, DixonColesModel] = {}

    for league, grp in matches.groupby("league", sort=False):
        grp = grp.sort_values("match_date")
        dates = grp["match_date"].to_numpy()
        min_date = grp["match_date"].min()
        home_arr = grp["home_team"].to_numpy()
        away_arr = grp["away_team"].to_numpy()
        hg_arr = grp["home_goals"].to_numpy(dtype=float)
        ag_arr = grp["away_goals"].to_numpy(dtype=float)
        idx_arr = grp.index.to_numpy()

        model: DixonColesModel | None = None
        last_fit_date: pd.Timestamp | None = None

        for i in range(len(grp)):
            m_date = pd.Timestamp(dates[i])
            if (m_date - min_date).days < min_history_days:
                continue

            if last_fit_date is None or (m_date - last_fit_date).days >= refit_interval_days:
                # Strictly past matches: date < m_date (zero leakage!)
                cutoff_lo = m_date - pd.Timedelta(days=365 * lookback_years)
                hist_dates = pd.to_datetime(dates[:i])
                mask = (hist_dates >= cutoff_lo) & (hist_dates < m_date)
                if mask.sum() >= 60:
                    new_model = DixonColesModel(xi=xi)
                    new_model.fit(
                        home_teams=home_arr[:i][mask],
                        away_teams=away_arr[:i][mask],
                        home_goals=hg_arr[:i][mask],
                        away_goals=ag_arr[:i][mask],
                        dates=dates[:i][mask],
                        ref_date=m_date,
                        warm_start=model,
                    )
                    if new_model.is_fitted:
                        model = new_model
                        last_fit_date = m_date

            if model is not None and model.is_fitted:
                pred = model.predict_match(home_arr[i], away_arr[i])
                r_idx = idx_arr[i]
                out.at[r_idx, "dc_lam_home"] = pred["lambda_home"]
                out.at[r_idx, "dc_lam_away"] = pred["lambda_away"]
                out.at[r_idx, "dc_lam_diff"] = pred["lambda_home"] - pred["lambda_away"]
                out.at[r_idx, "dc_lam_total"] = pred["lambda_home"] + pred["lambda_away"]
                out.at[r_idx, "dc_prob_home"] = pred["prob_home"]
                out.at[r_idx, "dc_prob_draw"] = pred["prob_draw"]
                out.at[r_idx, "dc_prob_away"] = pred["prob_away"]
                out.at[r_idx, "dc_prob_over25"] = pred["prob_over_25"]
                out.at[r_idx, "dc_prob_btts"] = pred["prob_btts_yes"]

        # Final fit on ALL available matches for future match inference
        cutoff_final = grp["match_date"].max() - pd.Timedelta(days=365 * lookback_years)
        fmask = grp["match_date"] >= cutoff_final
        if fmask.sum() >= 60:
            fm = DixonColesModel(xi=xi)
            fm.fit(
                home_teams=home_arr[fmask.to_numpy()],
                away_teams=away_arr[fmask.to_numpy()],
                home_goals=hg_arr[fmask.to_numpy()],
                away_goals=ag_arr[fmask.to_numpy()],
                dates=dates[fmask.to_numpy()],
                ref_date=grp["match_date"].max(),
                warm_start=model,
            )
            if fm.is_fitted:
                final_models[str(league)] = fm

    return out, final_models

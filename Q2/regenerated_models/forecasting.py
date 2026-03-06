"""
Forecasting models for weekly contestant strength imputation / prediction.

This module provides *per-season, per-contestant* forecasting of weekly series like:
  - fan_votes
  - judge_total_score

Design goals
------------
- Works with the project's existing data schema (season, week, celebrity_name, y).
- Supports multiple "models" corresponding to the figure:
  ARIMA, Grey Forecast (GM(1,1)), Regression/ML (Ridge/Lasso/SVR/RandomForest/DecisionTree/BP-MLP).
- Keeps dependencies minimal:
  - numpy/pandas are required
  - statsmodels and sklearn are optional but available in the user's environment

Notes
-----
- Time series are short (typically 10–11 weeks). Complex models can be unstable. This module
  uses conservative defaults and safe fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

ForecastModel = Literal[
    "gm11",
    "arima",
    "ridge",
    "lasso",
    "svr",
    "rf",
    "dt",
    "bp_mlp",
    "hybrid_hier",
]


@dataclass(frozen=True)
class ForecastConfig:
    model: ForecastModel = "gm11"
    # Generic transforms for positive signals (votes/scores)
    use_log1p: bool = True
    clip_min: float = 1e-6
    # Feature config for sklearn regressors
    poly_degree: int = 2
    random_state: int = 7
    # ARIMA search space (small, safe)
    arima_orders: tuple[tuple[int, int, int], ...] = (
        (1, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (0, 0, 1),
        (1, 0, 1),
    )

    # Hybrid: y_hat = alpha * baseline_hier + (1-alpha) * new_model
    # Used only when model == "hybrid_hier"
    hybrid_new_model: ForecastModel = "gm11"
    # Allow different alphas for different targets (fan vs judge).
    hybrid_alpha_fan: float = 0.7
    hybrid_alpha_judge: float = 0.7


def _safe_log1p(y: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(y, a_min=0.0, a_max=None))


def _safe_expm1(x: np.ndarray, clip_min: float) -> np.ndarray:
    y = np.expm1(x)
    y = np.where(np.isfinite(y), y, clip_min)
    return np.clip(y, a_min=clip_min, a_max=None)


def _poly_features(t: np.ndarray, degree: int) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    cols = [np.ones_like(t)]
    for d in range(1, max(1, int(degree)) + 1):
        cols.append(t**d)
    return np.column_stack(cols)


def _gm11_forecast(y: np.ndarray, steps_ahead: int) -> np.ndarray:
    """
    Grey Model GM(1,1) forecast for a positive series.

    Parameters
    ----------
    y : array, shape (n,)
        Observed sequence (must be positive-ish; zeros are allowed but discouraged).
    steps_ahead : int
        Number of future steps to forecast.

    Returns
    -------
    y_hat_future : array, shape (steps_ahead,)
        Forecasts for the next steps after the last observation.
    """
    y = np.asarray(y, dtype=float)
    if len(y) < 4 or steps_ahead <= 0:
        return np.array([], dtype=float)

    # Ensure positivity (GM(1,1) is for non-negative / positive sequences)
    y = np.clip(y, a_min=1e-6, a_max=None)

    x0 = y
    x1 = np.cumsum(x0)
    # background values
    z1 = 0.5 * (x1[1:] + x1[:-1])
    B = np.column_stack([-z1, np.ones_like(z1)])
    Y = x0[1:].reshape(-1, 1)

    # Solve [a, b] by least squares
    try:
        theta, *_ = np.linalg.lstsq(B, Y, rcond=None)
        a = float(theta[0, 0])
        b = float(theta[1, 0])
    except Exception:
        # fallback: constant extrapolation
        return np.full(steps_ahead, float(x0[-1]), dtype=float)

    if not np.isfinite(a) or abs(a) < 1e-12:
        return np.full(steps_ahead, float(x0[-1]), dtype=float)

    # Time response for accumulated series:
    # x1(k) = (x0(1) - b/a) * exp(-a*(k-1)) + b/a, k = 1..n+steps
    n = len(x0)
    k = np.arange(1, n + steps_ahead + 1, dtype=float)
    x1_hat = (x0[0] - b / a) * np.exp(-a * (k - 1.0)) + b / a
    # Restore to original series: x0_hat(k) = x1_hat(k) - x1_hat(k-1)
    x0_hat = np.diff(x1_hat, prepend=x1_hat[0])
    # Return only forecasts beyond observed range
    return x0_hat[n : n + steps_ahead]


def _arima_forecast(y: np.ndarray, steps_ahead: int, orders: tuple[tuple[int, int, int], ...]) -> np.ndarray:
    """
    ARIMA forecast using statsmodels with small-order search and AIC selection.
    Falls back to last-value extrapolation if fitting fails.
    """
    y = np.asarray(y, dtype=float)
    if len(y) < 4 or steps_ahead <= 0:
        return np.array([], dtype=float)

    try:
        from statsmodels.tsa.arima.model import ARIMA  # type: ignore
    except Exception:
        return np.full(steps_ahead, float(y[-1]), dtype=float)

    best = None
    best_aic = float("inf")
    for order in orders:
        try:
            # Very small samples: keep it simple. Disable enforce stationarity/invertibility for robustness.
            m = ARIMA(y, order=order, trend="c", enforce_stationarity=False, enforce_invertibility=False)
            res = m.fit()
            aic = float(getattr(res, "aic", np.nan))
            if np.isfinite(aic) and aic < best_aic:
                best_aic = aic
                best = res
        except Exception:
            continue

    if best is None:
        return np.full(steps_ahead, float(y[-1]), dtype=float)

    try:
        fc = best.forecast(steps=steps_ahead)
        out = np.asarray(fc, dtype=float)
        if out.shape[0] != steps_ahead or not np.all(np.isfinite(out)):
            raise ValueError("bad arima forecast")
        return out
    except Exception:
        return np.full(steps_ahead, float(y[-1]), dtype=float)


def _sklearn_forecast(
    y: np.ndarray,
    t: np.ndarray,
    t_future: np.ndarray,
    model: ForecastModel,
    cfg: ForecastConfig,
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    t_future = np.asarray(t_future, dtype=float)

    try:
        from sklearn.linear_model import Lasso, Ridge  # type: ignore
        from sklearn.neural_network import MLPRegressor  # type: ignore
        from sklearn.svm import SVR  # type: ignore
        from sklearn.ensemble import RandomForestRegressor  # type: ignore
        from sklearn.tree import DecisionTreeRegressor  # type: ignore
        from sklearn.pipeline import Pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
    except Exception:
        # No sklearn: last-value fallback
        return np.full(len(t_future), float(y[-1]), dtype=float)

    X = _poly_features(t, cfg.poly_degree)
    Xf = _poly_features(t_future, cfg.poly_degree)

    if model == "ridge":
        est = Ridge(alpha=1.0, random_state=cfg.random_state)
        pipe: Any = Pipeline([("scaler", StandardScaler()), ("est", est)])
    elif model == "lasso":
        est = Lasso(alpha=0.001, random_state=cfg.random_state, max_iter=10000)
        pipe = Pipeline([("scaler", StandardScaler()), ("est", est)])
    elif model == "svr":
        est = SVR(C=10.0, epsilon=0.1, kernel="rbf")
        pipe = Pipeline([("scaler", StandardScaler()), ("est", est)])
    elif model == "rf":
        pipe = RandomForestRegressor(
            n_estimators=200,
            random_state=cfg.random_state,
            min_samples_leaf=1,
        )
    elif model == "dt":
        pipe = DecisionTreeRegressor(random_state=cfg.random_state)
    elif model == "bp_mlp":
        # "BP neural network" proxy: multilayer perceptron regressor
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "est",
                    MLPRegressor(
                        hidden_layer_sizes=(16, 8),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        learning_rate_init=1e-2,
                        max_iter=5000,
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        )
    else:
        return np.full(len(t_future), float(y[-1]), dtype=float)

    try:
        pipe.fit(X, y)
        pred = pipe.predict(Xf)
        pred = np.asarray(pred, dtype=float)
        pred = np.where(np.isfinite(pred), pred, float(y[-1]))
        return pred
    except Exception:
        return np.full(len(t_future), float(y[-1]), dtype=float)


def forecast_contestant_series(
    *,
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    t_all: np.ndarray,
    cfg: ForecastConfig,
) -> np.ndarray:
    """
    Forecast y over t_all, preserving observed points and imputing missing.

    The function assumes t_all is a sorted array of integer-like weeks.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    t_all = np.asarray(t_all, dtype=float)

    if len(t_all) == 0:
        return np.array([], dtype=float)

    # If no observations: return zeros (caller can decide how to handle)
    if len(t_obs) == 0 or np.all(~np.isfinite(y_obs)):
        return np.zeros_like(t_all, dtype=float)

    # Sort obs by time
    order = np.argsort(t_obs)
    t_obs = t_obs[order]
    y_obs = y_obs[order]
    mask = np.isfinite(y_obs)
    t_obs = t_obs[mask]
    y_obs = y_obs[mask]
    if len(t_obs) == 0:
        return np.zeros_like(t_all, dtype=float)

    # Transform
    y_fit = y_obs.copy()
    if cfg.use_log1p:
        y_fit = _safe_log1p(y_fit)

    # Build full output (in transformed space), fill observed where possible
    y_all_fit = np.full(len(t_all), np.nan, dtype=float)
    obs_map = {float(t): float(y) for t, y in zip(t_obs, y_fit)}
    for i, t in enumerate(t_all):
        if float(t) in obs_map:
            y_all_fit[i] = obs_map[float(t)]

    # Identify forecast region: after last observed time (we mainly need post-elimination)
    t_last = float(np.max(t_obs))
    future_idx = np.where(t_all > t_last)[0]
    if len(future_idx) == 0:
        # just return observed values (and NaNs, if any, forward-filled)
        # forward-fill internal gaps conservatively
        for i in range(len(y_all_fit)):
            if not np.isfinite(y_all_fit[i]):
                y_all_fit[i] = y_all_fit[i - 1] if i > 0 and np.isfinite(y_all_fit[i - 1]) else float(y_fit[-1])
        y_out = y_all_fit
        if cfg.use_log1p:
            return _safe_expm1(y_out, cfg.clip_min)
        return np.clip(y_out, a_min=cfg.clip_min, a_max=None)

    # For fitting, use only observed up to t_last
    y_seg = y_fit
    # Forecast future steps count
    steps = int(len(future_idx))

    if cfg.model == "gm11":
        fc = _gm11_forecast(y_seg, steps_ahead=steps)
    elif cfg.model == "arima":
        fc = _arima_forecast(y_seg, steps_ahead=steps, orders=cfg.arima_orders)
    else:
        t_seg = t_obs
        t_future = t_all[future_idx]
        fc = _sklearn_forecast(y_seg, t_seg, t_future, cfg.model, cfg)

    # Fill future
    fc = np.asarray(fc, dtype=float).reshape(-1)
    if len(fc) != steps:
        fc = np.full(steps, float(y_seg[-1]), dtype=float)
    for j, i in enumerate(future_idx):
        y_all_fit[i] = fc[j]

    # Fill any remaining NaNs (internal gaps) by forward-fill
    for i in range(len(y_all_fit)):
        if not np.isfinite(y_all_fit[i]):
            y_all_fit[i] = y_all_fit[i - 1] if i > 0 and np.isfinite(y_all_fit[i - 1]) else float(y_seg[-1])

    # Inverse transform
    if cfg.use_log1p:
        return _safe_expm1(y_all_fit, cfg.clip_min)
    return np.clip(y_all_fit, a_min=cfg.clip_min, a_max=None)


def forecast_strength_grid(
    *,
    season_df: pd.DataFrame,
    y_col: str,
    season: int,
    contestants: list[str],
    weeks: list[int],
    cfg: ForecastConfig,
    group_col: str = "celebrity_name",
    t_col: str = "week",
) -> pd.DataFrame:
    """
    Build a complete grid with predicted y for all contestants and all weeks in a season.

    season_df must contain columns: group_col, t_col, y_col, and be pre-filtered to one season.
    """
    if season_df.empty:
        raise ValueError("season_df is empty")
    if y_col not in season_df.columns:
        raise ValueError(f"Missing y_col={y_col} in season_df")

    t_all = np.asarray(weeks, dtype=float)
    recs: list[dict[str, Any]] = []

    for name in contestants:
        sub = season_df[season_df[group_col].astype(str) == str(name)].copy()
        t_obs = pd.to_numeric(sub[t_col], errors="coerce").to_numpy(dtype=float)
        y_obs = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=float)
        y_hat = forecast_contestant_series(t_obs=t_obs, y_obs=y_obs, t_all=t_all, cfg=cfg)
        for wk, val in zip(weeks, y_hat):
            recs.append(
                {
                    "season": int(season),
                    "celebrity_name": str(name),
                    "week": int(wk),
                    f"{y_col}_hat": float(val),
                }
            )

    return pd.DataFrame(recs)


def blend_strengths(
    *,
    y_baseline: np.ndarray,
    y_new: np.ndarray,
    alpha_baseline: float,
) -> np.ndarray:
    a = float(alpha_baseline)
    a = 0.0 if not np.isfinite(a) else a
    a = max(0.0, min(1.0, a))
    yb = np.asarray(y_baseline, dtype=float)
    yn = np.asarray(y_new, dtype=float)
    if yb.shape != yn.shape:
        raise ValueError("baseline and new predictions must have same shape")
    return a * yb + (1.0 - a) * yn


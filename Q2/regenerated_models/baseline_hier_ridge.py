"""
Baseline model: hierarchical growth-curve with ridge-regularized random effects.

This wraps the original implementation from `q1_voting_method_comparison.py` so that we can:
- produce full (contestant x week) strength grids
- evaluate forecasting accuracy against new models
- build hybrid ensembles
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import q1_voting_method_comparison as q1


@dataclass(frozen=True)
class HierRidgeCfg:
    degree: int = 2
    ridge_fan: float = 10.0
    ridge_judge: float = 10.0
    use_log1p: bool = True


def build_strength_grid_hier_ridge(
    *,
    season: int,
    contestants: list[str],
    weeks: list[int],
    fan_obs: pd.DataFrame,  # columns: celebrity_name, week, fan_votes
    judge_obs: pd.DataFrame,  # columns: celebrity_name, week, judge_total_score
    cfg: HierRidgeCfg = HierRidgeCfg(),
) -> pd.DataFrame:
    """
    Returns a dataframe with columns:
      season, celebrity_name, week, fan_strength, judge_strength
    """
    cfg_fan = q1.GrowthCurveConfig(degree=cfg.degree, ridge_strength=float(cfg.ridge_fan), use_log1p=cfg.use_log1p)
    cfg_j = q1.GrowthCurveConfig(degree=cfg.degree, ridge_strength=float(cfg.ridge_judge), use_log1p=cfg.use_log1p)

    beta_f, b_f, groups_f, tmean_f = q1._fit_hier_growth_curve_ridge(
        fan_obs, y_col="fan_votes", cfg=cfg_fan, group_col="celebrity_name", t_col="week"
    )
    beta_j, b_j, groups_j, tmean_j = q1._fit_hier_growth_curve_ridge(
        judge_obs, y_col="judge_total_score", cfg=cfg_j, group_col="celebrity_name", t_col="week"
    )

    grid = pd.MultiIndex.from_product([contestants, weeks], names=["celebrity_name", "week"]).to_frame(index=False)
    grid["season"] = int(season)
    grid["fan_strength"] = q1._predict_hier_growth_curve(beta_f, b_f, groups_f, tmean_f, grid, cfg_fan, "celebrity_name", "week")
    grid["judge_strength"] = q1._predict_hier_growth_curve(beta_j, b_j, groups_j, tmean_j, grid, cfg_j, "celebrity_name", "week")
    return grid[["season", "celebrity_name", "week", "fan_strength", "judge_strength"]]


def predict_one_week_hier_ridge(
    *,
    season: int,
    contestants: list[str],
    train_fan: pd.DataFrame,
    train_judge: pd.DataFrame,
    week_to_predict: int,
    cfg: HierRidgeCfg = HierRidgeCfg(),
) -> pd.DataFrame:
    """
    Predict strengths at a single week for all contestants from training data.
    """
    g = build_strength_grid_hier_ridge(
        season=season,
        contestants=contestants,
        weeks=[int(week_to_predict)],
        fan_obs=train_fan,
        judge_obs=train_judge,
        cfg=cfg,
    )
    return g


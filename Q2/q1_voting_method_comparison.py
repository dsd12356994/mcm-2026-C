"""
Q1: Voting method comparison with counterfactual simulation.

Inputs
------
- fan_vote_estimates.csv (long format):
    season, week, celebrity_name, judge_share, fan_share, fan_votes, ...,
    eliminated_this_week (bool)
- processed_data.csv (wide format):
    season, celebrity_name, week1_total_score..week11_total_score, ...

Outputs (saved under ./outputs/)
--------------------------------
- Observed-week comparison (uses only observed participants each week):
    - week_comparison_observed.csv
    - season_summary_observed.csv
    - global_stats_observed.txt
- Counterfactual simulation (imputes missing post-elimination weeks):
    - week_simulation.csv
    - season_summary_simulation.csv
    - global_stats_simulation.txt
- figures (simulation-oriented):
    - scatter_simulated_final_ranks.png
    - boxplot_simulated_rank_diff_by_season.png
    - season_metrics_heatmap_simulation.png

Notes
-----
This script compares methods *week-by-week on the actual participants that week* (observed),
and also supports a counterfactual full-season simulation by imputing missing post-elimination
weeks using a simple hierarchical growth-curve model (random intercept + random slope).
Because contestants who were eliminated in the real show typically have no data in
later weeks, this dataset does not support a full counterfactual "alternate season
trajectory" simulation without additional assumptions.

Season-specific rule (per requirement)
-------------------------------------
- Seasons 1, 2, 28–34: rank-merge (total_rank = judge_rank + vote_rank), lower is better
- Seasons 3–27: percent-merge (total_percent = judge_share + fan_share), higher is better
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import chi2, kendalltau, spearmanr


RANK_MERGE_SEASONS: set[int] = {1, 2, *range(28, 35)}
PERCENT_MERGE_SEASONS: set[int] = set(range(3, 28))


def _safe_to_csv(df: pd.DataFrame, path: str, **kwargs) -> None:
    """
    Write CSV, but keep going if file is locked (Windows/Excel).
    Falls back to '<stem>_new<ext>' on PermissionError.
    """
    try:
        df.to_csv(path, **kwargs)
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt = f"{root}_new{ext or '.csv'}"
        df.to_csv(alt, **kwargs)
        print(f"[warn] Could not write '{path}' (locked). Wrote '{alt}' instead.")


def _safe_write_text(path: str, content: str) -> None:
    """
    Write text file, but keep going if file is locked.
    Falls back to '<stem>_new<ext>' on PermissionError.
    """
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt = f"{root}_new{ext or '.txt'}"
        with open(alt, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[warn] Could not write '{path}' (locked). Wrote '{alt}' instead.")


@dataclass(frozen=True)
class GrowthCurveConfig:
    """
    Hierarchical growth curve (per season):
      y_{i,t} = (β0 + b0_i) + (β1 + b1_i) * t_c + β2 * t_c^2 + ε

    where random effects b0_i, b1_i are ridge-regularized ("partial pooling").
    """

    degree: int = 2  # 1 or 2 supported
    ridge_strength: float = 10.0  # larger => stronger shrinkage toward season trend
    use_log1p: bool = True  # model log1p(y) for positive y


def _safe_expm1(x: np.ndarray) -> np.ndarray:
    y = np.expm1(x)
    return np.where(np.isfinite(y) & (y > 0), y, 1e-6)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)  # stability
    ex = np.exp(x)
    s = ex.sum()
    return ex / s if s > 0 else np.ones_like(ex) / len(ex)


def _as_bool(x) -> bool:
    # robustly parse bool-like values from csv
    if isinstance(x, bool):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return False
    s = str(x).strip().lower()
    return s in {"true", "1", "t", "yes", "y"}


def load_judge_totals(path: str) -> pd.DataFrame:
    """
    Load judge total scores from processed_data.csv (wide) and convert to long:
      season, week, celebrity_name, judge_total_score
    """
    df = pd.read_csv(path)
    if "season" not in df.columns or "celebrity_name" not in df.columns:
        raise ValueError("processed_data.csv must contain columns: season, celebrity_name")

    week_cols = [c for c in df.columns if c.startswith("week") and c.endswith("_total_score")]
    if not week_cols:
        raise ValueError("processed_data.csv missing week*_total_score columns")

    long = df[["season", "celebrity_name", *week_cols]].copy()
    long["season"] = pd.to_numeric(long["season"], errors="raise").astype(int)
    long["celebrity_name"] = long["celebrity_name"].astype(str)
    long = long.melt(id_vars=["season", "celebrity_name"], var_name="week_col", value_name="judge_total_score")
    long["week"] = long["week_col"].str.extract(r"week(\d+)_total_score", expand=False).astype(int)
    long.drop(columns=["week_col"], inplace=True)
    long["judge_total_score"] = pd.to_numeric(long["judge_total_score"], errors="coerce")

    # Treat 0 as missing (typically means contestant not present / eliminated in real data)
    long.loc[long["judge_total_score"] <= 0, "judge_total_score"] = np.nan
    return long


def load_actual_results(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load actual season outcomes from processed_data.csv.

    Returns:
      - season_champions: columns [season, actual_champion]
      - contestant_actual: columns [season, celebrity_name, actual_placement, actual_results, actual_elimination_week]
    """
    df = pd.read_csv(path)
    required = {"season", "celebrity_name", "placement", "results", "elimination_week"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"processed_data.csv missing required columns for actual results: {sorted(missing)}")

    out = df[["season", "celebrity_name", "placement", "results", "elimination_week"]].copy()
    out["season"] = pd.to_numeric(out["season"], errors="raise").astype(int)
    out["celebrity_name"] = out["celebrity_name"].astype(str)
    out["actual_placement"] = pd.to_numeric(out["placement"], errors="coerce")
    out["actual_results"] = out["results"].astype(str)
    out["actual_elimination_week"] = pd.to_numeric(out["elimination_week"], errors="coerce")
    out = out.drop(columns=["placement", "results", "elimination_week"])

    # Champion: placement==1 (fallback to minimum placement per season if missing)
    champs = out.copy()
    champs = champs.dropna(subset=["actual_placement"])
    champs = champs.sort_values(["season", "actual_placement", "celebrity_name"], kind="mergesort")
    season_champs = champs.groupby("season", as_index=False).first()[["season", "celebrity_name"]].rename(
        columns={"celebrity_name": "actual_champion"}
    )
    return season_champs, out


def load_votes(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        converters={"eliminated_this_week": _as_bool},
    )
    required = {"season", "week", "celebrity_name", "judge_share", "fan_share", "eliminated_this_week"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    # Normalize dtypes
    df["season"] = pd.to_numeric(df["season"], errors="raise").astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="raise").astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)
    df["judge_share"] = pd.to_numeric(df["judge_share"], errors="coerce")
    df["fan_share"] = pd.to_numeric(df["fan_share"], errors="coerce")

    # Basic sanity checks
    if df["judge_share"].isna().any() or df["fan_share"].isna().any():
        bad = df[df["judge_share"].isna() | df["fan_share"].isna()][
            ["season", "week", "celebrity_name", "judge_share", "fan_share"]
        ].head(10)
        raise ValueError(
            "Found NaNs in judge_share or fan_share. Example bad rows:\n"
            + bad.to_string(index=False)
        )

    return df


def infer_elimination_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer how many contestants were eliminated each week from the observed data.
    We treat the *last week of a season* as a finale week (no elimination), because
    the dataset often marks all finalists as 'eliminated_this_week=True' (placements).
    """
    g = (
        df.groupby(["season", "week"], as_index=False)["eliminated_this_week"]
        .sum()
        .rename(columns={"eliminated_this_week": "actual_eliminations"})
    )
    last_week = df.groupby("season")["week"].max().rename("last_week").reset_index()
    g = g.merge(last_week, on="season", how="left")
    g["is_finale_week"] = g["week"] == g["last_week"]
    g["k_eliminate"] = np.where(g["is_finale_week"], 0, g["actual_eliminations"]).astype(int)
    return g[["season", "week", "k_eliminate", "actual_eliminations", "is_finale_week", "last_week"]]


def _fit_hier_growth_curve_ridge(
    df: pd.DataFrame,
    y_col: str,
    cfg: GrowthCurveConfig,
    group_col: str = "celebrity_name",
    t_col: str = "week",
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """
    Fit a simple hierarchical growth curve with random intercept + random slope per group,
    using ridge penalty on random effects.

    Returns:
      beta: (p,) fixed effects
      b: (2*G,) random effects stacked [b0_0, b1_0, b0_1, b1_1, ...]
      groups: list of group names (length G) in the same order
      t_mean: mean week used for centering
    """
    d = df[[group_col, t_col, y_col]].dropna().copy()
    if d.empty:
        raise ValueError(f"No observations to fit growth curve for {y_col}")

    y = d[y_col].to_numpy(dtype=float)
    if cfg.use_log1p:
        # log1p for positive variables like votes/scores
        y = np.log1p(np.clip(y, a_min=0.0, a_max=None))

    t = d[t_col].to_numpy(dtype=float)
    t_mean = float(np.mean(t))
    tc = t - t_mean

    if cfg.degree not in (1, 2):
        raise ValueError("GrowthCurveConfig.degree must be 1 or 2")
    if cfg.degree == 1:
        X = np.column_stack([np.ones_like(tc), tc])
    else:
        X = np.column_stack([np.ones_like(tc), tc, tc**2])

    groups = sorted(d[group_col].astype(str).unique().tolist())
    g_index = {g: i for i, g in enumerate(groups)}
    G = len(groups)
    n = len(d)

    # Random effects design: [b0_i, b1_i] per group
    Z = np.zeros((n, 2 * G), dtype=float)
    gi = d[group_col].astype(str).map(g_index).to_numpy()
    Z[np.arange(n), 2 * gi] = 1.0
    Z[np.arange(n), 2 * gi + 1] = tc

    # Ridge penalty on random effects only
    lam = float(cfg.ridge_strength)
    if lam <= 0:
        raise ValueError("GrowthCurveConfig.ridge_strength must be > 0")

    XtX = X.T @ X
    XtZ = X.T @ Z
    ZtX = XtZ.T
    ZtZ = Z.T @ Z + lam * np.eye(2 * G)
    Xty = X.T @ y
    Zty = Z.T @ y

    # Solve block system:
    # [XtX XtZ] [beta] = [Xty]
    # [ZtX ZtZ] [b   ]   [Zty]
    A = np.block([[XtX, XtZ], [ZtX, ZtZ]])
    rhs = np.concatenate([Xty, Zty])
    sol = np.linalg.solve(A, rhs)
    beta = sol[: X.shape[1]]
    b = sol[X.shape[1] :]
    return beta, b, groups, t_mean


def _predict_hier_growth_curve(
    beta: np.ndarray,
    b: np.ndarray,
    groups: list[str],
    t_mean: float,
    df_grid: pd.DataFrame,
    cfg: GrowthCurveConfig,
    group_col: str,
    t_col: str,
) -> np.ndarray:
    """
    Predict y_hat for each row in df_grid with columns [group_col, t_col].
    Returns y_hat on original scale (inverse of log1p if used).
    """
    g_index = {g: i for i, g in enumerate(groups)}
    t = df_grid[t_col].to_numpy(dtype=float)
    tc = t - float(t_mean)
    if cfg.degree == 1:
        X = np.column_stack([np.ones_like(tc), tc])
    else:
        X = np.column_stack([np.ones_like(tc), tc, tc**2])

    gi = df_grid[group_col].astype(str).map(g_index).to_numpy()
    if np.any(pd.isna(gi)):
        # unseen group -> random effects = 0
        gi = np.where(pd.isna(gi), -1, gi).astype(int)

    # random intercept/slope
    b0 = np.where(gi >= 0, b[2 * gi], 0.0)
    b1 = np.where(gi >= 0, b[2 * gi + 1], 0.0)
    y_hat = X @ beta + b0 + b1 * tc

    if cfg.use_log1p:
        return _safe_expm1(y_hat)
    return y_hat


def save_growth_curve_fit_npz(
    *,
    beta: np.ndarray,
    b: np.ndarray,
    groups: list[str],
    t_mean: float,
    cfg: GrowthCurveConfig,
    path: str,
) -> str:
    """
    Save fitted hierarchical growth-curve parameters to a .npz file.
    (This is used by Q2.2 to reuse Q1-generated curves.)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        beta=np.asarray(beta, dtype=float),
        b=np.asarray(b, dtype=float),
        groups=np.asarray([str(x) for x in groups], dtype=object),
        t_mean=float(t_mean),
        degree=int(cfg.degree),
        ridge_strength=float(cfg.ridge_strength),
        use_log1p=bool(cfg.use_log1p),
    )
    return path


def load_growth_curve_fit_npz(path: str) -> tuple[np.ndarray, np.ndarray, list[str], float, GrowthCurveConfig]:
    """
    Load fitted hierarchical growth-curve parameters from a .npz file.
    Returns (beta, b, groups, t_mean, cfg).
    """
    z = np.load(path, allow_pickle=True)
    cfg = GrowthCurveConfig(
        degree=int(z["degree"]),
        ridge_strength=float(z["ridge_strength"]),
        use_log1p=bool(z["use_log1p"]),
    )
    groups_arr = z["groups"]
    groups = [str(x) for x in groups_arr.tolist()] if hasattr(groups_arr, "tolist") else [str(x) for x in groups_arr]
    return (
        np.asarray(z["beta"], dtype=float),
        np.asarray(z["b"], dtype=float),
        groups,
        float(z["t_mean"]),
        cfg,
    )


def add_weekly_method_scores(df: pd.DataFrame, tie_method: str = "average") -> pd.DataFrame:
    """
    Add per-week method scores:
    - percent_sum: judge_share + fan_share (higher is better)
    - total_rank: judge_rank + fan_rank (lower is better)
    """
    out = df.copy()

    # percent-merge (direct shares)
    out["percent_sum"] = out["judge_share"] + out["fan_share"]

    # ranking method: ranks within each (season, week)
    grp = out.groupby(["season", "week"], sort=False)
    # Higher share = better => rank 1 is best
    out["judge_rank"] = grp["judge_share"].rank(method=tie_method, ascending=False)
    out["fan_rank"] = grp["fan_share"].rank(method=tie_method, ascending=False)
    out["total_rank"] = out["judge_rank"] + out["fan_rank"]  # lower is better (per requirement)
    return out


def _pick_worst_k(
    g: pd.DataFrame,
    score_col: str,
    k: int,
    higher_is_better: bool,
    tiebreak_cols: Iterable[str],
) -> list[str]:
    if k <= 0:
        return []
    # Stable, deterministic tie-breaking.
    # - higher_is_better=True  => low score is worse  => sort ascending, take head(k)
    # - higher_is_better=False => high score is worse => sort descending, take head(k)
    cols = [score_col, *tiebreak_cols, "celebrity_name"]
    asc = True if higher_is_better else False
    g2 = g.sort_values(by=cols, ascending=[asc] * len(cols), kind="mergesort")
    return g2["celebrity_name"].head(k).tolist()


def build_week_comparison(df_scored: pd.DataFrame, elim_counts: pd.DataFrame) -> pd.DataFrame:
    """
    Create per-week comparison table (who would be eliminated under each method).
    """
    df = df_scored.merge(elim_counts[["season", "week", "k_eliminate", "is_finale_week"]], on=["season", "week"])

    rows = []
    for (season, week), g in df.groupby(["season", "week"]):
        k = int(g["k_eliminate"].iloc[0])
        is_finale = bool(g["is_finale_week"].iloc[0])
        actual_elims = sorted(g.loc[g["eliminated_this_week"], "celebrity_name"].tolist())

        # For comparison purposes, we only "predict eliminations" on non-finale weeks.
        if is_finale:
            rank_pred = []
            pct_pred = []
            applied_method = "finale"
            applied_pred = []
        else:
            # Rank-merge: total_rank (lower is better) => worst are the HIGHEST total_rank
            rank_pred = _pick_worst_k(
                g,
                score_col="total_rank",
                k=k,
                higher_is_better=False,
                tiebreak_cols=["judge_rank", "fan_rank", "percent_sum", "judge_share", "fan_share"],
            )
            # Percent-merge: percent_sum (higher is better) => worst are the LOWEST percent_sum
            pct_pred = _pick_worst_k(
                g,
                score_col="percent_sum",
                k=k,
                higher_is_better=True,
                tiebreak_cols=["judge_share", "fan_share", "total_rank", "judge_rank", "fan_rank"],
            )

            season_int = int(season)
            if season_int in RANK_MERGE_SEASONS:
                applied_method = "rank_merge"
                applied_pred = rank_pred
            elif season_int in PERCENT_MERGE_SEASONS:
                applied_method = "percent_merge"
                applied_pred = pct_pred
            else:
                applied_method = "unknown"
                applied_pred = []

        rows.append(
            {
                "season": season,
                "week": week,
                "n_contestants": len(g),
                "k_eliminate": k,
                "is_finale_week": is_finale,
                "applied_method": applied_method,
                "actual_eliminated": "; ".join(actual_elims),
                "rank_method_eliminated": "; ".join(rank_pred),
                "pct_method_eliminated": "; ".join(pct_pred),
                "applied_predicted_eliminated": "; ".join(applied_pred),
                "rank_vs_pct_disagree": set(rank_pred) != set(pct_pred),
                "rank_matches_actual": (not is_finale) and (set(rank_pred) == set(actual_elims)),
                "pct_matches_actual": (not is_finale) and (set(pct_pred) == set(actual_elims)),
                "applied_matches_actual": (not is_finale) and (set(applied_pred) == set(actual_elims)),
                "jaccard_rank_pct": np.nan
                if is_finale
                else _jaccard(set(rank_pred), set(pct_pred)),
                "jaccard_rank_actual": np.nan
                if is_finale
                else _jaccard(set(rank_pred), set(actual_elims)),
                "jaccard_pct_actual": np.nan
                if is_finale
                else _jaccard(set(pct_pred), set(actual_elims)),
                "jaccard_applied_actual": np.nan
                if is_finale
                else _jaccard(set(applied_pred), set(actual_elims)),
            }
        )

    return pd.DataFrame(rows).sort_values(["season", "week"])


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def build_cumulative_rankings(df_scored: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-season cumulative scores and ranks (using only weeks with observed data).
    """
    g = (
        df_scored.groupby(["season", "celebrity_name"], as_index=False)[
            ["percent_sum", "total_rank"]
        ]
        .sum()
        .rename(
            columns={
                "percent_sum": "pct_cum_sum",
                "total_rank": "rank_cum_total_rank",
            }
        )
    )
    # Percent-merge: higher is better => rank descending
    g["pct_cum_rank"] = g.groupby("season")["pct_cum_sum"].rank(method="min", ascending=False).astype(int)

    # Rank-merge: lower is better => rank ascending
    g["rank_cum_rank"] = g.groupby("season")["rank_cum_total_rank"].rank(method="min", ascending=True).astype(int)
    g["rank_diff"] = g["pct_cum_rank"] - g["rank_cum_rank"]
    return g.sort_values(["season", "pct_cum_rank"])


def _infer_applied_method_for_season(season: int) -> str:
    if season in RANK_MERGE_SEASONS:
        return "rank_merge"
    if season in PERCENT_MERGE_SEASONS:
        return "percent_merge"
    return "unknown"


@dataclass(frozen=True)
class SimulationResult:
    season: int
    weeks: int
    method: str  # "rank_merge" or "percent_merge"
    champion: str
    final_ranks: pd.DataFrame  # columns: season, celebrity_name, final_rank
    week_log: pd.DataFrame  # per-week eliminations


def _pick_worst_from_scores(
    scores: pd.Series,
    k: int,
    higher_is_better: bool,
    tiebreak: pd.DataFrame | None = None,
) -> list[str]:
    if k <= 0:
        return []
    df = pd.DataFrame({"name": scores.index.astype(str), "score": scores.to_numpy(dtype=float)})
    if tiebreak is not None:
        for c in tiebreak.columns:
            df[c] = tiebreak.loc[scores.index, c].to_numpy()
        sort_cols = ["score", *list(tiebreak.columns), "name"]
    else:
        sort_cols = ["score", "name"]

    asc = True if higher_is_better else False
    df = df.sort_values(by=sort_cols, ascending=[asc] * len(sort_cols), kind="mergesort")
    return df["name"].head(k).tolist()


def simulate_season_counterfactual(
    season: int,
    votes_df: pd.DataFrame,
    judge_totals_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    cfg_judge: GrowthCurveConfig,
    cfg_fan: GrowthCurveConfig,
    tie_method: str = "average",
) -> tuple[SimulationResult, SimulationResult]:
    """
    Counterfactual full-season simulation for a single season.

    Uses hierarchical growth curves to impute judge_total_score and fan_votes for all contestants
    for all weeks up to the last week of that season, then simulates eliminations under both methods.
    """
    season_votes = votes_df[votes_df["season"] == season].copy()
    if season_votes.empty:
        raise ValueError(f"No vote rows for season {season}")

    T = int(season_votes["week"].max())
    contestants = sorted(season_votes["celebrity_name"].unique().tolist())

    season_judge = judge_totals_df[judge_totals_df["season"] == season].copy()
    season_judge = season_judge[season_judge["celebrity_name"].isin(contestants)]

    # Fan observations: use fan_votes (positive), model log1p by default
    fan_obs = season_votes[["celebrity_name", "week", "fan_votes"]].copy()

    # Judge observations: use judge_total_score from processed_data
    judge_obs = season_judge[["celebrity_name", "week", "judge_total_score"]].copy()

    # Fit per-season hierarchical growth curves
    beta_fan, b_fan, groups_fan, tmean_fan = _fit_hier_growth_curve_ridge(
        fan_obs, y_col="fan_votes", cfg=cfg_fan, group_col="celebrity_name", t_col="week"
    )
    beta_j, b_j, groups_j, tmean_j = _fit_hier_growth_curve_ridge(
        judge_obs, y_col="judge_total_score", cfg=cfg_judge, group_col="celebrity_name", t_col="week"
    )

    grid = pd.MultiIndex.from_product([contestants, list(range(1, T + 1))], names=["celebrity_name", "week"]).to_frame(index=False)
    grid["season"] = season

    fan_strength = _predict_hier_growth_curve(beta_fan, b_fan, groups_fan, tmean_fan, grid, cfg_fan, "celebrity_name", "week")
    judge_strength = _predict_hier_growth_curve(beta_j, b_j, groups_j, tmean_j, grid, cfg_judge, "celebrity_name", "week")

    grid["fan_strength"] = fan_strength
    grid["judge_strength"] = judge_strength

    # k_eliminate per week (finale week has k=0 already)
    k_map = (
        elim_counts[elim_counts["season"] == season]
        .set_index("week")["k_eliminate"]
        .reindex(range(1, T + 1))
        .fillna(0)
        .astype(int)
        .to_dict()
    )
    is_finale_week = int(elim_counts[elim_counts["season"] == season]["last_week"].iloc[0]) if not elim_counts[elim_counts["season"] == season].empty else T

    def _simulate(method: str) -> SimulationResult:
        active = contestants.copy()
        elim_week: dict[str, int] = {}
        elim_score: dict[str, float] = {}
        week_rows: list[dict] = []

        for week in range(1, T + 1):
            k = int(k_map.get(week, 0))
            active_df = grid[(grid["week"] == week) & (grid["celebrity_name"].isin(active))].copy()
            if active_df.empty:
                break

            # Normalize to shares within active set
            js = active_df["judge_strength"].to_numpy(dtype=float)
            fs = active_df["fan_strength"].to_numpy(dtype=float)
            judge_share = js / js.sum() if js.sum() > 0 else np.ones_like(js) / len(js)
            fan_share = fs / fs.sum() if fs.sum() > 0 else np.ones_like(fs) / len(fs)
            active_df["judge_share_hat"] = judge_share
            active_df["fan_share_hat"] = fan_share

            if method == "percent_merge":
                active_df["score"] = active_df["judge_share_hat"] + active_df["fan_share_hat"]  # higher is better
                scores = pd.Series(active_df["score"].to_numpy(), index=active_df["celebrity_name"].astype(str))
                worst = _pick_worst_from_scores(scores, k=k, higher_is_better=True)
                # champion in finale: max score
                champ = scores.idxmax()
            elif method == "rank_merge":
                # rank 1 is best
                active_df["judge_rank"] = active_df["judge_share_hat"].rank(method=tie_method, ascending=False)
                active_df["fan_rank"] = active_df["fan_share_hat"].rank(method=tie_method, ascending=False)
                active_df["total_rank"] = active_df["judge_rank"] + active_df["fan_rank"]  # lower is better
                scores = pd.Series(active_df["total_rank"].to_numpy(), index=active_df["celebrity_name"].astype(str))
                worst = _pick_worst_from_scores(scores, k=k, higher_is_better=False)
                champ = scores.idxmin()
            else:
                raise ValueError(f"Unknown method: {method}")

            # Record elimination scores at the week they are eliminated
            for name in worst:
                elim_score[name] = float(scores.loc[name])
                elim_week[name] = week

            # Apply eliminations unless finale (or k=0)
            if week == is_finale_week or k == 0:
                week_rows.append(
                    {
                        "season": season,
                        "week": week,
                        "method": method,
                        "n_active": len(active),
                        "k_eliminate": k,
                        "is_finale_week": week == is_finale_week,
                        "eliminated_this_week": "",
                        "leader_this_week": champ,
                    }
                )
                continue

            # Remove eliminated
            active = [x for x in active if x not in set(worst)]
            week_rows.append(
                {
                    "season": season,
                    "week": week,
                    "method": method,
                    "n_active": len(active) + len(worst),
                    "k_eliminate": k,
                    "is_finale_week": False,
                    "eliminated_this_week": "; ".join(worst),
                    "leader_this_week": champ,
                }
            )

        # If someone never eliminated, they remain to finale
        remaining = [c for c in contestants if c not in elim_week]
        # Choose champion among remaining in finale week
        final_week_df = grid[(grid["week"] == is_finale_week) & (grid["celebrity_name"].isin(remaining))].copy()
        js = final_week_df["judge_strength"].to_numpy(dtype=float)
        fs = final_week_df["fan_strength"].to_numpy(dtype=float)
        judge_share = js / js.sum() if js.sum() > 0 else np.ones_like(js) / len(js)
        fan_share = fs / fs.sum() if fs.sum() > 0 else np.ones_like(fs) / len(fs)
        final_week_df["judge_share_hat"] = judge_share
        final_week_df["fan_share_hat"] = fan_share
        if method == "percent_merge":
            final_week_df["score"] = final_week_df["judge_share_hat"] + final_week_df["fan_share_hat"]
            champion = str(final_week_df.sort_values("score", ascending=False)["celebrity_name"].iloc[0])
        else:
            final_week_df["judge_rank"] = final_week_df["judge_share_hat"].rank(method=tie_method, ascending=False)
            final_week_df["fan_rank"] = final_week_df["fan_share_hat"].rank(method=tie_method, ascending=False)
            final_week_df["total_rank"] = final_week_df["judge_rank"] + final_week_df["fan_rank"]
            champion = str(final_week_df.sort_values("total_rank", ascending=True)["celebrity_name"].iloc[0])

        # Assign elimination week for remaining as finale week
        for name in remaining:
            elim_week[name] = is_finale_week
            # define score for tiebreak at finale
            if method == "percent_merge":
                s = float(final_week_df.set_index("celebrity_name").loc[name, "score"])
            else:
                s = float(final_week_df.set_index("celebrity_name").loc[name, "total_rank"])
            elim_score[name] = s

        # Build final rank table: later elimination is better; ties broken by score direction
        recs = []
        for name in contestants:
            recs.append({"season": season, "celebrity_name": name, "elim_week": elim_week[name], "elim_score": elim_score[name]})
        fr = pd.DataFrame(recs)
        if method == "percent_merge":
            fr = fr.sort_values(["elim_week", "elim_score", "celebrity_name"], ascending=[False, False, True], kind="mergesort")
        else:
            fr = fr.sort_values(["elim_week", "elim_score", "celebrity_name"], ascending=[False, True, True], kind="mergesort")
        fr["final_rank"] = np.arange(1, len(fr) + 1)
        fr.drop(columns=["elim_week", "elim_score"], inplace=True)

        return SimulationResult(
            season=season,
            weeks=T,
            method=method,
            champion=champion,
            final_ranks=fr,
            week_log=pd.DataFrame(week_rows),
        )

    return _simulate("rank_merge"), _simulate("percent_merge")


def _contingency(y1: np.ndarray, y2: np.ndarray) -> tuple[int, int, int, int]:
    """
    Returns (a, b, c, d) where:
      a = both 1, b = y1=1 y2=0, c = y1=0 y2=1, d = both 0
    """
    y1 = y1.astype(int)
    y2 = y2.astype(int)
    a = int(np.sum((y1 == 1) & (y2 == 1)))
    b = int(np.sum((y1 == 1) & (y2 == 0)))
    c = int(np.sum((y1 == 0) & (y2 == 1)))
    d = int(np.sum((y1 == 0) & (y2 == 0)))
    return a, b, c, d


def cohens_kappa(y1: np.ndarray, y2: np.ndarray) -> float:
    a, b, c, d = _contingency(y1, y2)
    n = a + b + c + d
    if n == 0:
        return float("nan")
    po = (a + d) / n
    p1 = (a + b) / n
    p2 = (a + c) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    if np.isclose(1 - pe, 0.0):
        return float("nan")
    return (po - pe) / (1 - pe)


@dataclass(frozen=True)
class McNemarResult:
    b: int
    c: int
    statistic: float
    p_value: float


def mcnemar_test(y1: np.ndarray, y2: np.ndarray, continuity: bool = True) -> McNemarResult:
    """
    McNemar's test for paired binary outcomes (y1 vs y2).
    Uses chi-square approximation with optional continuity correction.
    """
    _, b, c, _ = _contingency(y1, y2)
    if b + c == 0:
        return McNemarResult(b=b, c=c, statistic=0.0, p_value=1.0)
    if continuity:
        stat = (abs(b - c) - 1.0) ** 2 / (b + c)
    else:
        stat = (b - c) ** 2 / (b + c)
    p = 1.0 - float(chi2.cdf(stat, df=1))
    return McNemarResult(b=b, c=c, statistic=float(stat), p_value=p)


def _parse_names_list(s: str) -> list[str]:
    s = str(s).strip()
    if not s:
        return []
    return [x.strip() for x in s.split(";") if x.strip()]


def _build_elim_week_map_from_week_table(
    week_tbl: pd.DataFrame, list_col: str, season: int, last_week: int
) -> dict[str, int]:
    """
    From a per-week table with an eliminated list string column, build {celebrity_name: elim_week}.
    Names that never appear in eliminated lists are treated as finalists (elim_week=last_week).
    """
    d = week_tbl[week_tbl["season"] == season].copy()
    elim_week: dict[str, int] = {}
    for r in d.itertuples():
        wk = int(r.week)
        if wk >= last_week:
            continue
        for name in _parse_names_list(getattr(r, list_col)):
            if name not in elim_week:
                elim_week[name] = wk
    return elim_week


def build_global_binary_labels_simulation(
    votes_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    week_sim: pd.DataFrame,
    contestants_by_season: dict[int, list[str]],
) -> pd.DataFrame:
    """
    Build a (season, week, celebrity) table with elimination labels for:
      actual_elim, sim_rank_elim, sim_pct_elim, applied_elim

    We exclude finale weeks.
    """
    rows = []
    last_week_map = elim_counts.set_index("season")["last_week"].to_dict()
    applied_map = {s: _infer_applied_method_for_season(s) for s in contestants_by_season}

    # Actual elimination week (exclude finale): first week where eliminated_this_week=True and week<last_week
    actual_elim_week: dict[tuple[int, str], int] = {}
    for (s, name), g in votes_df.groupby(["season", "celebrity_name"]):
        s = int(s)
        lw = int(last_week_map.get(s, g["week"].max()))
        wks = g.loc[g["week"] < lw].copy()
        wks = wks[wks["eliminated_this_week"]]
        if len(wks):
            actual_elim_week[(s, str(name))] = int(wks["week"].min())

    for season, names in contestants_by_season.items():
        lw = int(last_week_map.get(season, votes_df[votes_df["season"] == season]["week"].max()))
        # simulated elimination weeks
        sim_rank = _build_elim_week_map_from_week_table(week_sim, "sim_rank_eliminated", season, lw)
        sim_pct = _build_elim_week_map_from_week_table(week_sim, "sim_percent_eliminated", season, lw)
        applied_method = applied_map[season]

        for week in range(1, lw):  # exclude finale week
            for name in names:
                key = (season, name)
                rows.append(
                    {
                        "season": season,
                        "week": week,
                        "celebrity_name": name,
                        "actual_elim": actual_elim_week.get(key, -1) == week,
                        "rank_elim": sim_rank.get(name, lw) == week,
                        "pct_elim": sim_pct.get(name, lw) == week,
                        "applied_elim": (sim_rank.get(name, lw) == week) if applied_method == "rank_merge" else (sim_pct.get(name, lw) == week),
                    }
                )
    return pd.DataFrame(rows)


def build_global_binary_labels(week_cmp: pd.DataFrame, df_scored: pd.DataFrame) -> pd.DataFrame:
    """
    Build a (season, week, celebrity) table with actual/predicted elimination labels.
    We only include non-finale weeks.
    """
    base = df_scored[["season", "week", "celebrity_name", "eliminated_this_week"]].copy()
    base = base.merge(
        week_cmp[
            [
                "season",
                "week",
                "is_finale_week",
                "applied_method",
                "rank_method_eliminated",
                "pct_method_eliminated",
                "applied_predicted_eliminated",
            ]
        ],
        on=["season", "week"],
    )
    base = base[~base["is_finale_week"]].copy()

    def _set_from_str(s: str) -> set[str]:
        s = str(s).strip()
        if not s:
            return set()
        return {x.strip() for x in s.split(";") if x.strip()}

    rank_sets = {(r.season, r.week): _set_from_str(r.rank_method_eliminated) for r in week_cmp.itertuples()}
    pct_sets = {(r.season, r.week): _set_from_str(r.pct_method_eliminated) for r in week_cmp.itertuples()}
    applied_sets = {(r.season, r.week): _set_from_str(r.applied_predicted_eliminated) for r in week_cmp.itertuples()}

    def _pred(row, which: str) -> bool:
        key = (int(row["season"]), int(row["week"]))
        if which == "rank":
            return row["celebrity_name"] in rank_sets.get(key, set())
        return row["celebrity_name"] in pct_sets.get(key, set())

    base["actual_elim"] = base["eliminated_this_week"].astype(bool)
    base["rank_elim"] = base.apply(lambda r: _pred(r, "rank"), axis=1)
    base["pct_elim"] = base.apply(lambda r: _pred(r, "pct"), axis=1)
    base["applied_elim"] = base.apply(
        lambda r: r["celebrity_name"] in applied_sets.get((int(r["season"]), int(r["week"])), set()),
        axis=1,
    )
    return base[["season", "week", "celebrity_name", "actual_elim", "rank_elim", "pct_elim", "applied_elim"]]


def season_summary(cum: pd.DataFrame, week_cmp: pd.DataFrame) -> pd.DataFrame:
    """
    Per-season summary: champions, correlations, mean abs rank diff, elimination agreement.
    """
    season_rows = []
    for season, g in cum.groupby("season"):
        # champion by cumulative ranking (rank 1)
        champ_rank = g.loc[g["rank_cum_rank"].idxmin(), "celebrity_name"]
        champ_pct = g.loc[g["pct_cum_rank"].idxmin(), "celebrity_name"]

        # correlation of cumulative ranks
        x = g["rank_cum_rank"].to_numpy()
        y = g["pct_cum_rank"].to_numpy()
        sp = spearmanr(x, y).statistic
        kt = kendalltau(x, y).statistic

        season_week = week_cmp[week_cmp["season"] == season].copy()
        season_week = season_week[~season_week["is_finale_week"]]

        season_rows.append(
            {
                "season": season,
                "n_contestants": len(g),
                "champion_rank_method": champ_rank,
                "champion_pct_method": champ_pct,
                "champion_different": champ_rank != champ_pct,
                "spearman_cum_rank": float(sp) if sp is not None else np.nan,
                "kendall_cum_rank": float(kt) if kt is not None else np.nan,
                "mean_abs_rank_diff": float(np.mean(np.abs(g["rank_diff"]))),
                "median_abs_rank_diff": float(np.median(np.abs(g["rank_diff"]))),
                "elim_weeks": int(len(season_week)),
                "mean_jaccard_rank_pct": float(season_week["jaccard_rank_pct"].mean()) if len(season_week) else np.nan,
                "mean_jaccard_rank_actual": float(season_week["jaccard_rank_actual"].mean()) if len(season_week) else np.nan,
                "mean_jaccard_pct_actual": float(season_week["jaccard_pct_actual"].mean()) if len(season_week) else np.nan,
                "mean_jaccard_applied_actual": float(season_week["jaccard_applied_actual"].mean()) if len(season_week) else np.nan,
                "weeks_rank_pct_disagree": int(season_week["rank_vs_pct_disagree"].sum()) if len(season_week) else 0,
            }
        )

    return pd.DataFrame(season_rows).sort_values("season")


def _bootstrap_ci(
    x: np.ndarray,
    *,
    stat: str = "mean",
    B: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    Bootstrap CI for a 1D array.
    Returns (mid, lo, hi). If x is empty -> (nan, nan, nan).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")

    if stat == "mean":
        f = np.mean
    elif stat == "median":
        f = np.median
    else:
        raise ValueError("stat must be 'mean' or 'median'")

    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=float)
    n = int(x.size)
    for i in range(B):
        boots[i] = float(f(rng.choice(x, size=n, replace=True)))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    mid = float(f(x))
    return mid, lo, hi


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a = a[m]
    b = b[m]
    if a.size < 3:
        return float("nan")
    # Avoid ConstantInputWarning from scipy when either input is constant
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    r = spearmanr(a, b).statistic
    return float(r) if r is not None else float("nan")


def _fan_leaning_by_season(df_scored: pd.DataFrame) -> pd.DataFrame:
    """
    Fan-leaning index per season:
      leaning(method) = mean_week[ Spearman(score, fan_share) - Spearman(score, judge_share) ].

    For rank-merge score we use (-total_rank) to align direction (higher=better).
    Excludes finale weeks (last week per season).
    """
    last_week = df_scored.groupby("season")["week"].max().rename("last_week").reset_index()
    d = df_scored.merge(last_week, on="season", how="left")
    d = d[d["week"] < d["last_week"]].copy()

    rows = []
    for (s, w), g in d.groupby(["season", "week"], sort=False):
        score_pct = g["percent_sum"].to_numpy(dtype=float)  # higher better
        score_rank = (-g["total_rank"]).to_numpy(dtype=float)  # higher better
        fan = g["fan_share"].to_numpy(dtype=float)
        judge = g["judge_share"].to_numpy(dtype=float)
        rows.append(
            {
                "season": int(s),
                "week": int(w),
                "lean_pct": _safe_spearman(score_pct, fan) - _safe_spearman(score_pct, judge),
                "lean_rank": _safe_spearman(score_rank, fan) - _safe_spearman(score_rank, judge),
            }
        )
    wk = pd.DataFrame(rows)
    out = wk.groupby("season", as_index=False)[["lean_pct", "lean_rank"]].mean()
    out["delta_lean_pct_minus_rank"] = out["lean_pct"] - out["lean_rank"]
    return out.sort_values("season")


def save_figures_observed(cum: pd.DataFrame, season_sum: pd.DataFrame, df_scored: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Scatter: cumulative ranks (overall)
    plt.figure(figsize=(9, 7))
    ax = sns.scatterplot(
        data=cum,
        x="rank_cum_rank",
        y="pct_cum_rank",
        hue="season",
        palette="tab20",
        alpha=0.75,
        edgecolor="none",
    )
    ax.plot([cum["rank_cum_rank"].min(), cum["rank_cum_rank"].max()], [cum["rank_cum_rank"].min(), cum["rank_cum_rank"].max()], linestyle="--", linewidth=1, color="gray")
    ax.set_title("Cumulative Rank Comparison: Rank-merge vs Percent-merge (lower is better)")
    ax.set_xlabel("Rank-merge cumulative rank")
    ax.set_ylabel("Percent-merge cumulative rank")
    ax.legend(title="Season", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scatter_cumulative_ranks_observed.png"), dpi=220)
    plt.close()

    # Boxplot: distribution of rank diffs per season
    plt.figure(figsize=(12, 6))
    ax = sns.boxplot(data=cum, x="season", y="rank_diff", color="#4c72b0")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Distribution of (pct_cum_rank - rank_cum_rank) by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Rank difference (positive => pct ranks worse)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_rank_diff_by_season_observed.png"), dpi=220)
    plt.close()

    # Heatmap: season metrics
    metric_cols = ["mean_abs_rank_diff", "mean_jaccard_rank_pct", "mean_jaccard_applied_actual", "champion_different"]
    heat = season_sum.set_index("season")[metric_cols].copy()
    heat["champion_different"] = heat["champion_different"].astype(int)

    plt.figure(figsize=(7, max(4, 0.25 * len(heat))))
    ax = sns.heatmap(heat, annot=True, fmt=".3g", cmap="viridis", cbar=True)
    ax.set_title("Season-level metrics (lower rank diff, higher Jaccard better)")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Season")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "season_metrics_heatmap_observed.png"), dpi=220)
    plt.close()

    # NEW: point + bootstrap CI for mean rank_diff per season
    rows = []
    for s, g in cum.groupby("season"):
        x = g["rank_diff"].to_numpy(dtype=float)
        mid, lo, hi = _bootstrap_ci(x, stat="mean", B=2000, alpha=0.05, seed=0)
        rows.append({"season": int(s), "mean": mid, "lo": lo, "hi": hi, "n": int(np.sum(np.isfinite(x)))})
    summ = pd.DataFrame(rows).sort_values("season")
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.axhline(0, color="black", linewidth=1)
    ax.errorbar(
        summ["season"].to_numpy(),
        summ["mean"].to_numpy(),
        yerr=[summ["mean"] - summ["lo"], summ["hi"] - summ["mean"]],
        fmt="o",
        color="#4c72b0",
        ecolor="#4c72b0",
        elinewidth=1.5,
        capsize=3,
    )
    ax.set_title("Season mean of (pct_cum_rank - rank_cum_rank) with bootstrap 95% CI")
    ax.set_xlabel("Season")
    ax.set_ylabel("Mean rank difference (positive => percent ranks worse)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "point_ci_rank_diff_by_season_observed.png"), dpi=220)
    plt.close()

    # NEW: weekly elimination disagreement rate by season (observed-week comparison)
    ss = season_sum.sort_values("season").copy()
    denom = ss["elim_weeks"].replace(0, np.nan).to_numpy(dtype=float)
    rate = (ss["weeks_rank_pct_disagree"].to_numpy(dtype=float) / denom) * 100.0
    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    ax.bar(ss["season"].to_numpy(), rate, color="#8172b3")
    ax.set_title("Observed-week elimination disagreement rate: % weeks where methods pick different eliminated set")
    ax.set_xlabel("Season")
    ax.set_ylabel("Disagreement rate (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "elim_disagreement_rate_by_season_observed.png"), dpi=220)
    plt.close()

    # NEW: fan-leaning index by season (who aligns more with fan_share vs judge_share)
    lean = _fan_leaning_by_season(df_scored)
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.axhline(0, color="black", linewidth=1)
    ax.plot(lean["season"], lean["lean_rank"], marker="o", label="Rank-merge")
    ax.plot(lean["season"], lean["lean_pct"], marker="o", label="Percent-merge")
    ax.set_title("Fan-leaning index by season (Spearman(score, fan_share) - Spearman(score, judge_share))")
    ax.set_xlabel("Season")
    ax.set_ylabel("Fan-leaning (>0 fan-leaning, <0 judge-leaning)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fan_leaning_by_season_observed.png"), dpi=220)
    plt.close()

    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    ax.axhline(0, color="black", linewidth=1)
    ax.bar(lean["season"], lean["delta_lean_pct_minus_rank"], color="#c44e52")
    ax.set_title("Delta fan-leaning: Percent-merge minus Rank-merge (positive => percent more fan-leaning)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Δ leaning")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fan_leaning_delta_pct_minus_rank_observed.png"), dpi=220)
    plt.close()

    # NEW: champion flip by season (observed cumulative champion)
    ss["champion_different_int"] = ss["champion_different"].astype(int)
    plt.figure(figsize=(12, 3))
    ax = plt.gca()
    ax.bar(ss["season"], ss["champion_different_int"], color="#dd8452")
    ax.set_ylim(0, 1.1)
    ax.set_title(
        f"Champion differs between methods by season (count={int(ss['champion_different_int'].sum())}/{len(ss)})"
    )
    ax.set_xlabel("Season")
    ax.set_ylabel("Champion different (1=yes)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "champion_flip_by_season_observed.png"), dpi=220)
    plt.close()


def _jaccard_from_str(a: str, b: str) -> float:
    def _set(s: str) -> set[str]:
        s = str(s).strip()
        if not s:
            return set()
        return {x.strip() for x in s.split(";") if x.strip()}

    A = _set(a)
    B = _set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def build_week_simulation_table(
    votes_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    sim_rank: list[SimulationResult],
    sim_pct: list[SimulationResult],
) -> pd.DataFrame:
    """
    Merge per-method simulation logs into one per-season-week table, and attach actual eliminations.
    """
    rank_log = pd.concat([r.week_log for r in sim_rank], ignore_index=True)
    pct_log = pd.concat([r.week_log for r in sim_pct], ignore_index=True)

    base = rank_log.merge(
        pct_log,
        on=["season", "week"],
        suffixes=("_rank", "_pct"),
        how="outer",
    )
    base["applied_method"] = base["season"].astype(int).map(_infer_applied_method_for_season)
    base["applied_predicted_eliminated"] = np.where(
        base["applied_method"] == "rank_merge",
        base["eliminated_this_week_rank"].fillna(""),
        base["eliminated_this_week_pct"].fillna(""),
    )

    # Actual eliminated (non-finale weeks)
    actual = (
        votes_df.groupby(["season", "week"], as_index=False)["eliminated_this_week"]
        .apply(lambda s: "; ".join(sorted(votes_df.loc[s.index][votes_df.loc[s.index, "eliminated_this_week"]]["celebrity_name"].astype(str).tolist())))
    )
    actual = actual.rename(columns={"eliminated_this_week": "actual_eliminated"})
    base = base.merge(actual[["season", "week", "actual_eliminated"]], on=["season", "week"], how="left")

    # k / finale flag
    base = base.merge(elim_counts[["season", "week", "k_eliminate", "is_finale_week"]], on=["season", "week"], how="left")
    base["k_eliminate"] = base["k_eliminate"].fillna(0).astype(int)
    base["is_finale_week"] = base["is_finale_week"].fillna(False).astype(bool)

    # Agreement metrics on non-finale weeks
    base["jaccard_rank_pct"] = base.apply(lambda r: _jaccard_from_str(r.get("eliminated_this_week_rank", ""), r.get("eliminated_this_week_pct", "")), axis=1)
    base["jaccard_rank_actual"] = base.apply(lambda r: _jaccard_from_str(r.get("eliminated_this_week_rank", ""), r.get("actual_eliminated", "")), axis=1)
    base["jaccard_pct_actual"] = base.apply(lambda r: _jaccard_from_str(r.get("eliminated_this_week_pct", ""), r.get("actual_eliminated", "")), axis=1)
    base["jaccard_applied_actual"] = base.apply(lambda r: _jaccard_from_str(r.get("applied_predicted_eliminated", ""), r.get("actual_eliminated", "")), axis=1)

    # Rename for clarity
    out = pd.DataFrame(
        {
            "season": base["season"].astype(int),
            "week": base["week"].astype(int),
            "k_eliminate": base["k_eliminate"],
            "is_finale_week": base["is_finale_week"],
            "actual_eliminated": base["actual_eliminated"].fillna(""),
            "sim_rank_eliminated": base["eliminated_this_week_rank"].fillna(""),
            "sim_percent_eliminated": base["eliminated_this_week_pct"].fillna(""),
            "applied_method": base["applied_method"],
            "applied_predicted_eliminated": base["applied_predicted_eliminated"].fillna(""),
            "jaccard_rank_pct": base["jaccard_rank_pct"],
            "jaccard_rank_actual": base["jaccard_rank_actual"],
            "jaccard_pct_actual": base["jaccard_pct_actual"],
            "jaccard_applied_actual": base["jaccard_applied_actual"],
        }
    ).sort_values(["season", "week"])
    return out


def build_season_summary_simulation(
    sim_rank: list[SimulationResult],
    sim_pct: list[SimulationResult],
    week_sim: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for r_rank, r_pct in zip(sim_rank, sim_pct, strict=True):
        season = int(r_rank.season)
        fr = r_rank.final_ranks.merge(r_pct.final_ranks, on=["season", "celebrity_name"], suffixes=("_rank", "_pct"))
        sp = spearmanr(fr["final_rank_rank"], fr["final_rank_pct"]).statistic
        kt = kendalltau(fr["final_rank_rank"], fr["final_rank_pct"]).statistic

        w = week_sim[(week_sim["season"] == season) & (~week_sim["is_finale_week"]) & (week_sim["k_eliminate"] > 0)]
        rows.append(
            {
                "season": season,
                "n_contestants": int(len(fr)),
                "champion_rank_merge": r_rank.champion,
                "champion_percent_merge": r_pct.champion,
                "champion_different": r_rank.champion != r_pct.champion,
                "spearman_final_rank": float(sp) if sp is not None else np.nan,
                "kendall_final_rank": float(kt) if kt is not None else np.nan,
                "mean_abs_rank_diff": float(np.mean(np.abs(fr["final_rank_pct"] - fr["final_rank_rank"]))),
                "mean_jaccard_rank_pct": float(w["jaccard_rank_pct"].mean()) if len(w) else np.nan,
                "mean_jaccard_rank_actual": float(w["jaccard_rank_actual"].mean()) if len(w) else np.nan,
                "mean_jaccard_pct_actual": float(w["jaccard_pct_actual"].mean()) if len(w) else np.nan,
                "mean_jaccard_applied_actual": float(w["jaccard_applied_actual"].mean()) if len(w) else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values("season")


def save_figures_simulation(
    season_summary_sim: pd.DataFrame,
    sim_rank: list[SimulationResult],
    sim_pct: list[SimulationResult],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fr_rank = pd.concat([r.final_ranks for r in sim_rank], ignore_index=True).rename(columns={"final_rank": "rank_merge_final_rank"})
    fr_pct = pd.concat([r.final_ranks for r in sim_pct], ignore_index=True).rename(columns={"final_rank": "percent_merge_final_rank"})
    fr = fr_rank.merge(fr_pct, on=["season", "celebrity_name"])
    fr["rank_diff"] = fr["percent_merge_final_rank"] - fr["rank_merge_final_rank"]

    plt.figure(figsize=(9, 7))
    ax = sns.scatterplot(
        data=fr,
        x="rank_merge_final_rank",
        y="percent_merge_final_rank",
        hue="season",
        palette="tab20",
        alpha=0.75,
        edgecolor="none",
    )
    m = int(max(fr["rank_merge_final_rank"].max(), fr["percent_merge_final_rank"].max()))
    ax.plot([1, m], [1, m], linestyle="--", linewidth=1, color="gray")
    ax.set_title("Simulated Final Rank Comparison: Rank-merge vs Percent-merge")
    ax.set_xlabel("Rank-merge simulated final rank (1=best)")
    ax.set_ylabel("Percent-merge simulated final rank (1=best)")
    ax.legend(title="Season", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scatter_simulated_final_ranks.png"), dpi=220)
    plt.close()

    plt.figure(figsize=(12, 6))
    ax = sns.boxplot(data=fr, x="season", y="rank_diff", color="#55a868")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Simulated rank diff by season (percent_final_rank - rank_final_rank)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Rank difference (positive => percent ranks worse)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_simulated_rank_diff_by_season.png"), dpi=220)
    plt.close()

    heat = season_summary_sim.set_index("season")[
        ["mean_abs_rank_diff", "mean_jaccard_rank_pct", "mean_jaccard_applied_actual", "champion_different"]
    ].copy()
    heat["champion_different"] = heat["champion_different"].astype(int)
    plt.figure(figsize=(8, max(4, 0.25 * len(heat))))
    ax = sns.heatmap(heat, annot=True, fmt=".3g", cmap="viridis", cbar=True)
    ax.set_title("Simulation season metrics (lower rank diff, higher Jaccard better)")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Season")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "season_metrics_heatmap_simulation.png"), dpi=220)
    plt.close()

    # NEW: point + bootstrap CI for mean simulated rank_diff per season
    rows = []
    for s, g in fr.groupby("season"):
        x = g["rank_diff"].to_numpy(dtype=float)
        mid, lo, hi = _bootstrap_ci(x, stat="mean", B=2000, alpha=0.05, seed=0)
        rows.append({"season": int(s), "mean": mid, "lo": lo, "hi": hi, "n": int(np.sum(np.isfinite(x)))})
    summ = pd.DataFrame(rows).sort_values("season")
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.axhline(0, color="black", linewidth=1)
    ax.errorbar(
        summ["season"].to_numpy(),
        summ["mean"].to_numpy(),
        yerr=[summ["mean"] - summ["lo"], summ["hi"] - summ["mean"]],
        fmt="o",
        color="#55a868",
        ecolor="#55a868",
        elinewidth=1.5,
        capsize=3,
    )
    ax.set_title("Simulation: season mean of (percent_final_rank - rank_final_rank) with bootstrap 95% CI")
    ax.set_xlabel("Season")
    ax.set_ylabel("Mean rank difference (positive => percent ranks worse)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "point_ci_simulated_rank_diff_by_season.png"), dpi=220)
    plt.close()

    # NEW: champion flip by season (simulation champions)
    ss = season_summary_sim.sort_values("season").copy()
    ss["champion_different_int"] = ss["champion_different"].astype(int)
    plt.figure(figsize=(12, 3))
    ax = plt.gca()
    ax.bar(ss["season"], ss["champion_different_int"], color="#dd8452")
    ax.set_ylim(0, 1.1)
    ax.set_title(
        f"Simulation: champion differs between methods by season (count={int(ss['champion_different_int'].sum())}/{len(ss)})"
    )
    ax.set_xlabel("Season")
    ax.set_ylabel("Champion different (1=yes)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "champion_flip_by_season_simulation.png"), dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DWTS voting methods with growth-curve simulation.")
    parser.add_argument(
        "--votes",
        default="fan_vote_estimates.csv",
        help="Path to fan_vote_estimates.csv",
    )
    parser.add_argument(
        "--processed",
        default="processed_data.csv",
        help="Path to processed_data.csv (judge total scores)",
    )
    parser.add_argument("--out", default="outputs", help="Output directory")
    parser.add_argument(
        "--tie-method",
        default="average",
        choices=["average", "min", "max", "dense", "first"],
        help="Tie handling for weekly ranks (pandas rank method)",
    )
    parser.add_argument(
        "--ridge-judge",
        type=float,
        default=10.0,
        help="Ridge strength for judge growth curve random effects (larger => more shrinkage)",
    )
    parser.add_argument(
        "--ridge-fan",
        type=float,
        default=10.0,
        help="Ridge strength for fan growth curve random effects (larger => more shrinkage)",
    )
    args = parser.parse_args()

    df = load_votes(args.votes)
    judge_totals = load_judge_totals(args.processed)
    actual_champs, actual_contestant = load_actual_results(args.processed)
    elim_counts = infer_elimination_counts(df)
    df_scored = add_weekly_method_scores(df, tie_method=args.tie_method)

    # -------------------------
    # Observed-week comparison
    # -------------------------
    week_cmp_obs = build_week_comparison(df_scored, elim_counts)
    cum_obs = build_cumulative_rankings(df_scored)
    season_sum_obs = season_summary(cum_obs, week_cmp_obs)

    # Global agreement / tests (binary elimination label per contestant-week on non-finale weeks)
    labels_obs = build_global_binary_labels(week_cmp_obs, df_scored)
    y_actual = labels_obs["actual_elim"].to_numpy()
    y_rank = labels_obs["rank_elim"].to_numpy()
    y_pct = labels_obs["pct_elim"].to_numpy()
    y_applied = labels_obs["applied_elim"].to_numpy()

    stats_obs = {
        "kappa_rank_vs_pct": cohens_kappa(y_rank, y_pct),
        "kappa_rank_vs_actual": cohens_kappa(y_rank, y_actual),
        "kappa_pct_vs_actual": cohens_kappa(y_pct, y_actual),
        "kappa_applied_vs_actual": cohens_kappa(y_applied, y_actual),
        "mcnemar_rank_vs_pct": mcnemar_test(y_rank, y_pct),
        "mcnemar_rank_vs_actual": mcnemar_test(y_rank, y_actual),
        "mcnemar_pct_vs_actual": mcnemar_test(y_pct, y_actual),
        "mcnemar_applied_vs_actual": mcnemar_test(y_applied, y_actual),
    }

    os.makedirs(args.out, exist_ok=True)
    _safe_to_csv(week_cmp_obs, os.path.join(args.out, "week_comparison_observed.csv"), index=False, encoding="utf-8-sig")
    _safe_to_csv(season_sum_obs, os.path.join(args.out, "season_summary_observed.csv"), index=False, encoding="utf-8-sig")

    obs_lines = []
    obs_lines.append("Observed-week comparison (non-finale weeks)\n")
    obs_lines.append(f"Tie method for weekly ranks: {args.tie_method}\n\n")
    obs_lines.append(f"Cohen's kappa (rank vs pct): {stats_obs['kappa_rank_vs_pct']:.6f}\n")
    obs_lines.append(f"Cohen's kappa (rank vs actual): {stats_obs['kappa_rank_vs_actual']:.6f}\n")
    obs_lines.append(f"Cohen's kappa (pct vs actual): {stats_obs['kappa_pct_vs_actual']:.6f}\n")
    obs_lines.append(f"Cohen's kappa (applied vs actual): {stats_obs['kappa_applied_vs_actual']:.6f}\n\n")
    for key in ["mcnemar_rank_vs_pct", "mcnemar_rank_vs_actual", "mcnemar_pct_vs_actual", "mcnemar_applied_vs_actual"]:
        r: McNemarResult = stats_obs[key]  # type: ignore[assignment]
        obs_lines.append(f"McNemar {key}: b={r.b}, c={r.c}, chi2={r.statistic:.6f}, p={r.p_value:.6g}\n")
    _safe_write_text(os.path.join(args.out, "global_stats_observed.txt"), "".join(obs_lines))

    save_figures_observed(cum_obs, season_sum_obs, df_scored, args.out)

    # -------------------------
    # Counterfactual simulation
    # -------------------------
    cfg_judge = GrowthCurveConfig(degree=2, ridge_strength=float(args.ridge_judge), use_log1p=True)
    cfg_fan = GrowthCurveConfig(degree=2, ridge_strength=float(args.ridge_fan), use_log1p=True)

    seasons = sorted(df["season"].unique().tolist())
    sim_rank: list[SimulationResult] = []
    sim_pct: list[SimulationResult] = []
    contestants_by_season: dict[int, list[str]] = {}

    # Also persist per-season fitted growth-curve parameters so other scripts (e.g. Q2.2)
    # can reuse the exact curves produced by this run.
    curve_param_dir = os.path.join(args.out, "growth_curve_params")
    os.makedirs(curve_param_dir, exist_ok=True)

    for s in seasons:
        s = int(s)
        contestants_by_season[s] = sorted(df[df["season"] == s]["celebrity_name"].astype(str).unique().tolist())
        r_rank, r_pct = simulate_season_counterfactual(
            season=s,
            votes_df=df,
            judge_totals_df=judge_totals,
            elim_counts=elim_counts,
            cfg_judge=cfg_judge,
            cfg_fan=cfg_fan,
            tie_method=args.tie_method,
        )
        sim_rank.append(r_rank)
        sim_pct.append(r_pct)

        # Fit and save growth curve params (fan + judge) for this season.
        season_votes = df[df["season"] == s].copy()
        contestants = sorted(season_votes["celebrity_name"].astype(str).unique().tolist())
        season_judge = judge_totals[judge_totals["season"] == s].copy()
        season_judge = season_judge[season_judge["celebrity_name"].astype(str).isin(contestants)]
        fan_obs = season_votes[["celebrity_name", "week", "fan_votes"]].copy()
        judge_obs = season_judge[["celebrity_name", "week", "judge_total_score"]].copy()
        beta_fan, b_fan, groups_fan, tmean_fan = _fit_hier_growth_curve_ridge(
            fan_obs, y_col="fan_votes", cfg=cfg_fan, group_col="celebrity_name", t_col="week"
        )
        beta_j, b_j, groups_j, tmean_j = _fit_hier_growth_curve_ridge(
            judge_obs, y_col="judge_total_score", cfg=cfg_judge, group_col="celebrity_name", t_col="week"
        )
        save_growth_curve_fit_npz(
            beta=beta_fan,
            b=b_fan,
            groups=groups_fan,
            t_mean=tmean_fan,
            cfg=cfg_fan,
            path=os.path.join(curve_param_dir, f"season_{s}_fan.npz"),
        )
        save_growth_curve_fit_npz(
            beta=beta_j,
            b=b_j,
            groups=groups_j,
            t_mean=tmean_j,
            cfg=cfg_judge,
            path=os.path.join(curve_param_dir, f"season_{s}_judge.npz"),
        )

    week_sim = build_week_simulation_table(df, elim_counts, sim_rank, sim_pct)
    season_sum_sim = build_season_summary_simulation(sim_rank, sim_pct, week_sim)
    _safe_to_csv(week_sim, os.path.join(args.out, "week_simulation.csv"), index=False, encoding="utf-8-sig")
    _safe_to_csv(season_sum_sim, os.path.join(args.out, "season_summary_simulation.csv"), index=False, encoding="utf-8-sig")

    # -------------------------
    # Actual vs simulated merge (for single-chart CSV)
    # -------------------------
    fr_rank = pd.concat([r.final_ranks for r in sim_rank], ignore_index=True).rename(
        columns={"final_rank": "sim_rank_merge_final_rank"}
    )
    fr_pct = pd.concat([r.final_ranks for r in sim_pct], ignore_index=True).rename(
        columns={"final_rank": "sim_percent_merge_final_rank"}
    )
    contestant_sim = fr_rank.merge(fr_pct, on=["season", "celebrity_name"], how="outer")
    contestant_sim["season"] = contestant_sim["season"].astype(int)
    contestant_sim["celebrity_name"] = contestant_sim["celebrity_name"].astype(str)

    contestant_actual_vs_sim = actual_contestant.merge(contestant_sim, on=["season", "celebrity_name"], how="left")
    _safe_to_csv(
        contestant_actual_vs_sim,
        os.path.join(args.out, "contestant_results_actual_vs_simulated.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # Long-format table to plot "actual placement vs simulated final rank" with both methods in one chart
    plot_rows = []
    for method, col in [
        ("rank_merge", "sim_rank_merge_final_rank"),
        ("percent_merge", "sim_percent_merge_final_rank"),
    ]:
        tmp = contestant_actual_vs_sim[["season", "celebrity_name", "actual_placement", col]].copy()
        tmp = tmp.rename(columns={col: "simulated_final_rank"})
        tmp["method"] = method
        plot_rows.append(tmp)
    plot_tbl = pd.concat(plot_rows, ignore_index=True)
    _safe_to_csv(
        plot_tbl,
        os.path.join(args.out, "plot_actual_vs_simulated_final_rank.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # Season-level comparison: add actual champion and keep both simulated champions
    season_sim = season_sum_sim.merge(actual_champs, on="season", how="left")
    _safe_to_csv(
        season_sim,
        os.path.join(args.out, "season_results_actual_vs_simulated.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    labels_sim = build_global_binary_labels_simulation(df, elim_counts, week_sim, contestants_by_season)
    yA = labels_sim["actual_elim"].to_numpy()
    yR = labels_sim["rank_elim"].to_numpy()
    yP = labels_sim["pct_elim"].to_numpy()
    yAp = labels_sim["applied_elim"].to_numpy()
    stats_sim = {
        "kappa_rank_vs_pct": cohens_kappa(yR, yP),
        "kappa_rank_vs_actual": cohens_kappa(yR, yA),
        "kappa_pct_vs_actual": cohens_kappa(yP, yA),
        "kappa_applied_vs_actual": cohens_kappa(yAp, yA),
        "mcnemar_rank_vs_pct": mcnemar_test(yR, yP),
        "mcnemar_rank_vs_actual": mcnemar_test(yR, yA),
        "mcnemar_pct_vs_actual": mcnemar_test(yP, yA),
        "mcnemar_applied_vs_actual": mcnemar_test(yAp, yA),
    }

    sim_lines = []
    sim_lines.append("Counterfactual simulation (exclude finale weeks)\n")
    sim_lines.append(f"Tie method for weekly ranks: {args.tie_method}\n")
    sim_lines.append(f"Growth curve ridge: judge={args.ridge_judge}, fan={args.ridge_fan}\n\n")
    sim_lines.append(f"Cohen's kappa (rank vs pct): {stats_sim['kappa_rank_vs_pct']:.6f}\n")
    sim_lines.append(f"Cohen's kappa (rank vs actual): {stats_sim['kappa_rank_vs_actual']:.6f}\n")
    sim_lines.append(f"Cohen's kappa (pct vs actual): {stats_sim['kappa_pct_vs_actual']:.6f}\n")
    sim_lines.append(f"Cohen's kappa (applied vs actual): {stats_sim['kappa_applied_vs_actual']:.6f}\n\n")
    for key in ["mcnemar_rank_vs_pct", "mcnemar_rank_vs_actual", "mcnemar_pct_vs_actual", "mcnemar_applied_vs_actual"]:
        r: McNemarResult = stats_sim[key]  # type: ignore[assignment]
        sim_lines.append(f"McNemar {key}: b={r.b}, c={r.c}, chi2={r.statistic:.6f}, p={r.p_value:.6g}\n")
    _safe_write_text(os.path.join(args.out, "global_stats_simulation.txt"), "".join(sim_lines))

    save_figures_simulation(season_sum_sim, sim_rank, sim_pct, args.out)

    print(f"Done. Outputs written to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()


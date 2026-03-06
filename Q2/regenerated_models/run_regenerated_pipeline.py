"""
Regenerated pipeline using the models from the provided figure.

This runner combines:
- Forecasting models (ARIMA / GM(1,1) / Regression / ML) to impute weekly strengths
- Decision/evaluation models (TOPSIS / Entropy / AHP / GRA / Fuzzy / RSR) to rank contestants

Outputs are written under ./outputs_regenerated/ in a model-tagged subfolder.

Example
-------
python regenerated_models/run_regenerated_pipeline.py ^
  --season 11 ^
  --forecast gm11 ^
  --decision topsis ^
  --weights entropy
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

# Local modules
from regenerated_models.decision_models import ScoreMethod, WeightMethod, score_alternatives
from regenerated_models.baseline_hier_ridge import HierRidgeCfg, build_strength_grid_hier_ridge
from regenerated_models.forecasting import ForecastConfig, ForecastModel, blend_strengths, forecast_strength_grid


Method = Literal["percent_merge", "rank_merge"]
Mode = Literal["weekly", "counterfactual"]


@dataclass(frozen=True)
class Paths:
    votes_csv: str
    processed_csv: str


def _as_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return False
    s = str(x).strip().lower()
    return s in {"true", "1", "t", "yes", "y"}


def load_votes(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, converters={"eliminated_this_week": _as_bool})
    required = {"season", "week", "celebrity_name", "judge_share", "fan_share", "fan_votes", "eliminated_this_week"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    df["season"] = pd.to_numeric(df["season"], errors="raise").astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="raise").astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)
    for c in ["judge_share", "fan_share", "fan_votes"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_judge_totals(processed_csv: str) -> pd.DataFrame:
    df = pd.read_csv(processed_csv)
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
    # treat 0 as missing
    long.loc[long["judge_total_score"] <= 0, "judge_total_score"] = np.nan
    return long


def infer_elimination_counts(votes_df: pd.DataFrame) -> pd.DataFrame:
    g = (
        votes_df.groupby(["season", "week"], as_index=False)["eliminated_this_week"]
        .sum()
        .rename(columns={"eliminated_this_week": "actual_eliminations"})
    )
    last_week = votes_df.groupby("season")["week"].max().rename("last_week").reset_index()
    g = g.merge(last_week, on="season", how="left")
    g["is_finale_week"] = g["week"] == g["last_week"]
    g["k_eliminate"] = np.where(g["is_finale_week"], 0, g["actual_eliminations"]).astype(int)
    return g[["season", "week", "k_eliminate", "actual_eliminations", "is_finale_week", "last_week"]]


def _rank_desc(series: pd.Series, method: str = "average") -> pd.Series:
    return series.rank(method=method, ascending=False)


def build_week_scored(
    *,
    grid_week: pd.DataFrame,
    tie_method: str = "average",
) -> pd.DataFrame:
    out = grid_week.copy()
    js = out["judge_strength"].to_numpy(dtype=float)
    fs = out["fan_strength"].to_numpy(dtype=float)
    out["judge_share_hat"] = js / js.sum() if js.sum() > 0 else np.ones_like(js) / len(js)
    out["fan_share_hat"] = fs / fs.sum() if fs.sum() > 0 else np.ones_like(fs) / len(fs)
    out["judge_rank_hat"] = _rank_desc(out["judge_share_hat"], method=tie_method)
    out["fan_rank_hat"] = _rank_desc(out["fan_share_hat"], method=tie_method)
    out["d_hat"] = out["judge_rank_hat"] - out["fan_rank_hat"]
    out["S_pct"] = out["judge_share_hat"] + out["fan_share_hat"]
    out["S_rank"] = out["judge_rank_hat"] + out["fan_rank_hat"]
    return out


def build_week_scored_from_observed_shares(
    *,
    week_df: pd.DataFrame,
    tie_method: str = "average",
) -> pd.DataFrame:
    """
    Weekly scoring using observed shares directly (no imputation):
      inputs: celebrity_name, judge_share, fan_share
      outputs: judge_rank_hat, fan_rank_hat, d_hat, S_pct, S_rank, decision features
    """
    out = week_df.copy()
    out["judge_share_hat"] = pd.to_numeric(out["judge_share"], errors="coerce").astype(float)
    out["fan_share_hat"] = pd.to_numeric(out["fan_share"], errors="coerce").astype(float)
    out["judge_rank_hat"] = _rank_desc(out["judge_share_hat"], method=tie_method)
    out["fan_rank_hat"] = _rank_desc(out["fan_share_hat"], method=tie_method)
    out["d_hat"] = out["judge_rank_hat"] - out["fan_rank_hat"]
    out["S_pct"] = out["judge_share_hat"] + out["fan_share_hat"]
    out["S_rank"] = out["judge_rank_hat"] + out["fan_rank_hat"]
    return out


def _pick_bottom_k(df: pd.DataFrame, score_col: str, k: int, higher_is_better: bool) -> list[str]:
    if k <= 0:
        return []
    asc = True if higher_is_better else False
    tmp = df[["celebrity_name", score_col, "judge_share_hat", "fan_share_hat"]].copy()
    tmp = tmp.sort_values(
        [score_col, "judge_share_hat", "fan_share_hat", "celebrity_name"],
        ascending=[asc, asc, asc, True],
        kind="mergesort",
    )
    return tmp["celebrity_name"].astype(str).head(k).tolist()


def simulate_season_weekly(
    *,
    season: int,
    votes_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    decision: ScoreMethod,
    weights: WeightMethod,
    ahp_matrix: np.ndarray | None,
    tie_method: str = "average",
    baseline_method: Method = "percent_merge",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main-analysis mode: use only observed (season, week) rows; no imputation.

    - Each week uses the contestants *present in the data that week*.
    - Weeks are treated as independent for analysis: we DO NOT propagate eliminations,
      because once you deviate from the real show path, later-week data for "saved" couples
      is unavailable without counterfactual assumptions. That is handled by counterfactual mode.
    """
    season_votes = votes_df[votes_df["season"] == season].copy()
    if season_votes.empty:
        raise ValueError(f"No votes for season {season}")

    T = int(season_votes["week"].max())
    weeks = list(range(1, T + 1))

    ec = elim_counts[elim_counts["season"] == season].copy()
    if ec.empty:
        raise ValueError(f"No elimination-count rows for season {season}")
    k_map = (
        ec.set_index("week")["k_eliminate"]
        .reindex(weeks)
        .fillna(0)
        .astype(int)
        .to_dict()
    )
    is_finale = (
        ec.set_index("week")["is_finale_week"]
        .reindex(weeks)
        .fillna(False)
        .astype(bool)
        .to_dict()
    )

    week_rows = []
    final_ranks: pd.DataFrame | None = None

    for wk in weeks:
        wk_obs = season_votes[season_votes["week"] == wk].copy()
        if wk_obs.empty:
            continue

        scored = build_week_scored_from_observed_shares(week_df=wk_obs, tie_method=tie_method)
        k = int(k_map.get(wk, 0))

        # Actual eliminated names from data (if present); for finale this may be empty/ambiguous
        actual_elim = (
            wk_obs[wk_obs.get("eliminated_this_week", False) == True]["celebrity_name"]  # noqa: E712
            .astype(str)
            .tolist()
            if "eliminated_this_week" in wk_obs.columns
            else []
        )

        if bool(is_finale.get(wk, False)) or k <= 0:
            # Finale week: rank contestants present that week.
            X_final = np.column_stack(
                [
                    scored["judge_share_hat"].to_numpy(float),
                    scored["fan_share_hat"].to_numpy(float),
                    -np.abs(scored["d_hat"].to_numpy(float)),
                ]
            )
            benefit_mask = np.array([True, True, True], dtype=bool)
            s_final, _, _info_final = score_alternatives(
                X=X_final,
                benefit_mask=benefit_mask,
                score_method=decision,
                weight_method=weights,
                ahp_matrix=ahp_matrix,
            )
            scored["decision_score"] = s_final
            tmp_final = scored[["celebrity_name", "decision_score", "S_pct", "S_rank"]].copy()
            tmp_final = tmp_final.sort_values(["decision_score", "celebrity_name"], ascending=[False, True], kind="mergesort")
            decision_order = tmp_final["celebrity_name"].astype(str).tolist()
            winner = decision_order[0] if decision_order else ""

            # Baseline finale order using the chosen baseline method
            if baseline_method == "percent_merge":
                tmp_base = scored[["celebrity_name", "S_pct"]].sort_values(["S_pct", "celebrity_name"], ascending=[False, True], kind="mergesort")
                baseline_order = tmp_base["celebrity_name"].astype(str).tolist()
            else:
                tmp_base = scored[["celebrity_name", "S_rank"]].sort_values(["S_rank", "celebrity_name"], ascending=[True, True], kind="mergesort")
                baseline_order = tmp_base["celebrity_name"].astype(str).tolist()

            # Provide a compact "final ranks" table for the finale week only
            fr = tmp_final[["celebrity_name", "decision_score"]].copy()
            fr["season"] = int(season)
            fr["final_rank"] = range(1, len(fr) + 1)
            fr = fr.rename(columns={"decision_score": "final_score"})
            final_ranks = fr[["season", "celebrity_name", "final_score", "final_rank"]].copy()

            week_rows.append(
                {
                    "season": season,
                    "week": wk,
                    "k_eliminate": 0,
                    "is_finale_week": True,
                    "eliminated_names": "",
                    "baseline_bottom_names": "",
                    "actual_eliminated_names": ";".join(actual_elim),
                    "n_contestants": int(len(scored)),
                    "decision": decision,
                    "weights": weights,
                    "finale_order_decision": ";".join(decision_order),
                    "finale_order_baseline": ";".join(baseline_order),
                    "winner": winner,
                    "mode": "weekly",
                }
            )
            continue

        # Baseline "show" bottom-k according to the chosen combination method (this week only)
        if baseline_method == "percent_merge":
            baseline_bottom = _pick_bottom_k(scored, "S_pct", k, higher_is_better=True)
        else:
            baseline_bottom = _pick_bottom_k(scored, "S_rank", k, higher_is_better=False)

        # Decision model "would eliminate" this week (independent of later weeks)
        X = np.column_stack(
            [
                scored["judge_share_hat"].to_numpy(float),
                scored["fan_share_hat"].to_numpy(float),
                -np.abs(scored["d_hat"].to_numpy(float)),
            ]
        )
        benefit_mask = np.array([True, True, True], dtype=bool)
        s, w_used, info = score_alternatives(
            X=X,
            benefit_mask=benefit_mask,
            score_method=decision,
            weight_method=weights,
            ahp_matrix=ahp_matrix,
        )
        scored["decision_score"] = s
        for j in range(len(w_used)):
            scored[f"w{j+1}"] = float(w_used[j])

        # Eliminate k worst (lower decision score is worse)
        tmp = scored[["celebrity_name", "decision_score", "judge_share_hat", "fan_share_hat"]].copy()
        tmp = tmp.sort_values(
            ["decision_score", "judge_share_hat", "fan_share_hat", "celebrity_name"],
            ascending=[True, True, True, True],
            kind="mergesort",
        )
        decision_bottom = tmp["celebrity_name"].head(k).astype(str).tolist()

        week_rows.append(
            {
                "season": season,
                "week": wk,
                "k_eliminate": k,
                "is_finale_week": False,
                "eliminated_names": ";".join(decision_bottom),
                "baseline_bottom_names": ";".join(baseline_bottom),
                "actual_eliminated_names": ";".join(actual_elim),
                "n_contestants": int(len(scored)),
                "decision": decision,
                "weights": weights,
                **{f"info_{k}": float(v) for k, v in info.items()},
                "mode": "weekly",
            }
        )

    # Weekly mode does not define a full-season counterfactual ranking without imputation.
    # We return finale-week ranks if available; otherwise an empty table.
    if final_ranks is None:
        final_ranks = pd.DataFrame(columns=["season", "celebrity_name", "final_score", "final_rank"])
    return pd.DataFrame(week_rows), final_ranks


def simulate_season(
    *,
    season: int,
    votes_df: pd.DataFrame,
    judge_totals_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    forecast_cfg: ForecastConfig,
    decision: ScoreMethod,
    weights: WeightMethod,
    ahp_matrix: np.ndarray | None,
    tie_method: str = "average",
    baseline_method: Method = "percent_merge",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      - week_table: one row per week with eliminated names and key metrics
      - contestant_table: final rank and elimination week per contestant
    """
    season_votes = votes_df[votes_df["season"] == season].copy()
    if season_votes.empty:
        raise ValueError(f"No votes for season {season}")
    contestants = sorted(season_votes["celebrity_name"].astype(str).unique().tolist())
    T = int(season_votes["week"].max())
    weeks = list(range(1, T + 1))

    ec = elim_counts[elim_counts["season"] == season].copy()
    if ec.empty:
        raise ValueError(f"No elimination-count rows for season {season}")
    k_map = (
        ec.set_index("week")["k_eliminate"]
        .reindex(weeks)
        .fillna(0)
        .astype(int)
        .to_dict()
    )
    is_finale = (
        ec.set_index("week")["is_finale_week"]
        .reindex(weeks)
        .fillna(False)
        .astype(bool)
        .to_dict()
    )

    season_judge = judge_totals_df[(judge_totals_df["season"] == season) & (judge_totals_df["celebrity_name"].isin(contestants))].copy()

    # Forecast grid for fan_votes and judge_total_score
    fan_obs = season_votes[["celebrity_name", "week", "fan_votes"]].copy()
    judge_obs = season_judge[["celebrity_name", "week", "judge_total_score"]].copy()

    if forecast_cfg.model == "hybrid_hier":
        # Baseline hierarchical ridge
        base = build_strength_grid_hier_ridge(
            season=season,
            contestants=contestants,
            weeks=weeks,
            fan_obs=fan_obs,
            judge_obs=judge_obs,
            cfg=HierRidgeCfg(),
        )
        # New component
        new_cfg = ForecastConfig(model=forecast_cfg.hybrid_new_model)
        fan_new = forecast_strength_grid(
            season_df=fan_obs.assign(season=season),
            y_col="fan_votes",
            season=season,
            contestants=contestants,
            weeks=weeks,
            cfg=new_cfg,
            group_col="celebrity_name",
            t_col="week",
        ).rename(columns={"fan_votes_hat": "fan_strength_new"})
        judge_new = forecast_strength_grid(
            season_df=judge_obs.assign(season=season),
            y_col="judge_total_score",
            season=season,
            contestants=contestants,
            weeks=weeks,
            cfg=new_cfg,
            group_col="celebrity_name",
            t_col="week",
        ).rename(columns={"judge_total_score_hat": "judge_strength_new"})
        tmp = base.merge(fan_new, on=["season", "celebrity_name", "week"], how="inner").merge(
            judge_new, on=["season", "celebrity_name", "week"], how="inner"
        )
        tmp["fan_strength"] = blend_strengths(
            y_baseline=tmp["fan_strength"].to_numpy(float),
            y_new=tmp["fan_strength_new"].to_numpy(float),
            alpha_baseline=forecast_cfg.hybrid_alpha_fan,
        )
        tmp["judge_strength"] = blend_strengths(
            y_baseline=tmp["judge_strength"].to_numpy(float),
            y_new=tmp["judge_strength_new"].to_numpy(float),
            alpha_baseline=forecast_cfg.hybrid_alpha_judge,
        )
        grid = tmp[["season", "celebrity_name", "week", "fan_strength", "judge_strength"]].copy()
    else:
        fan_hat = forecast_strength_grid(
            season_df=fan_obs.assign(season=season),
            y_col="fan_votes",
            season=season,
            contestants=contestants,
            weeks=weeks,
            cfg=forecast_cfg,
            group_col="celebrity_name",
            t_col="week",
        ).rename(columns={"fan_votes_hat": "fan_strength"})
        judge_hat = forecast_strength_grid(
            season_df=judge_obs.assign(season=season),
            y_col="judge_total_score",
            season=season,
            contestants=contestants,
            weeks=weeks,
            cfg=forecast_cfg,
            group_col="celebrity_name",
            t_col="week",
        ).rename(columns={"judge_total_score_hat": "judge_strength"})
        grid = fan_hat.merge(judge_hat, on=["season", "celebrity_name", "week"], how="inner")
    alive = set(contestants)

    week_rows = []
    elim_week: dict[str, int] = {}
    elim_order: list[str] = []
    final_score: dict[str, float] = {}
    final_order: list[str] = []

    for wk in weeks:
        wk_grid = grid[(grid["week"] == wk) & (grid["celebrity_name"].isin(sorted(alive)))].copy()
        if wk_grid.empty:
            continue
        scored = build_week_scored(grid_week=wk_grid, tie_method=tie_method)

        k = int(k_map.get(wk, 0))
        if bool(is_finale.get(wk, False)) or k <= 0:
            # Finale week: no elimination, but we still score remaining contestants
            # so that the final ranks among finalists are not alphabetical.
            X_final = np.column_stack(
                [
                    scored["judge_share_hat"].to_numpy(float),
                    scored["fan_share_hat"].to_numpy(float),
                    -np.abs(scored["d_hat"].to_numpy(float)),
                ]
            )
            benefit_mask_final = np.array([True, True, True], dtype=bool)
            s_final, _, _info_final = score_alternatives(
                X=X_final,
                benefit_mask=benefit_mask_final,
                score_method=decision,
                weight_method=weights,
                ahp_matrix=ahp_matrix,
            )
            scored["decision_score"] = s_final
            tmp_final = scored[["celebrity_name", "decision_score"]].copy()
            tmp_final = tmp_final.sort_values(
                ["decision_score", "celebrity_name"], ascending=[False, True], kind="mergesort"
            )
            final_order = tmp_final["celebrity_name"].astype(str).tolist()
            for r in tmp_final.itertuples(index=False):
                final_score[str(r.celebrity_name)] = float(r.decision_score)

            week_rows.append(
                {
                    "season": season,
                    "week": wk,
                    "k_eliminate": 0,
                    "is_finale_week": True,
                    "eliminated_names": "",
                    "alive_count": len(alive),
                    "finale_order": ";".join(final_order),
                    "winner": final_order[0] if final_order else "",
                    "decision": decision,
                    "weights": weights,
                    "mode": "counterfactual",
                }
            )
            continue

        # Baseline score (for reference) matches the original two methods
        if baseline_method == "percent_merge":
            baseline_bottom = _pick_bottom_k(scored, "S_pct", k, higher_is_better=True)
        else:
            baseline_bottom = _pick_bottom_k(scored, "S_rank", k, higher_is_better=False)

        # Decision model scoring uses criteria derived from the forecasted week scores.
        # Criteria (3):
        #   C1 judge_share_hat (benefit)
        #   C2 fan_share_hat   (benefit)
        #   C3 agreement = -|d_hat| (benefit after sign)
        X = np.column_stack(
            [
                scored["judge_share_hat"].to_numpy(float),
                scored["fan_share_hat"].to_numpy(float),
                -np.abs(scored["d_hat"].to_numpy(float)),
            ]
        )
        benefit_mask = np.array([True, True, True], dtype=bool)

        s, w_used, info = score_alternatives(
            X=X,
            benefit_mask=benefit_mask,
            score_method=decision,
            weight_method=weights,
            ahp_matrix=ahp_matrix,
        )
        scored["decision_score"] = s
        for j in range(len(w_used)):
            scored[f"w{j+1}"] = float(w_used[j])
        # Pick k worst by decision_score (lower is worse), stable tie-breaker with name
        tmp = scored[["celebrity_name", "decision_score", "judge_share_hat", "fan_share_hat"]].copy()
        tmp = tmp.sort_values(
            ["decision_score", "judge_share_hat", "fan_share_hat", "celebrity_name"],
            ascending=[True, True, True, True],
            kind="mergesort",
        )
        eliminated = tmp["celebrity_name"].head(k).astype(str).tolist()

        for name in eliminated:
            if name in alive:
                alive.remove(name)
            if name not in elim_week:
                elim_week[name] = wk
                elim_order.append(name)

        week_rows.append(
            {
                "season": season,
                "week": wk,
                "k_eliminate": k,
                "is_finale_week": False,
                "eliminated_names": ";".join(eliminated),
                "baseline_bottom_names": ";".join(baseline_bottom),
                "alive_count": len(alive) + len(eliminated),
                "decision": decision,
                "weights": weights,
                **{f"info_{k}": float(v) for k, v in info.items()},
                "mode": "counterfactual",
            }
        )

        if len(alive) <= 1:
            # stop early if we reached final winner
            if len(alive) == 1:
                winner = next(iter(alive))
                final_score[winner] = float("inf")
            break

    # Final ranks:
    # - later elimination => better
    # - among finalists (same elim_week=last_week), use finale decision_score (or +inf for early winner)
    last_week = max(weeks) if weeks else 0
    recs = []
    for name in contestants:
        ew = elim_week.get(name, last_week)
        fs = final_score.get(name, float("-inf"))
        recs.append({"season": season, "celebrity_name": name, "elim_week": ew, "final_score": fs})
    final = pd.DataFrame(recs)
    final = final.sort_values(["elim_week", "final_score", "celebrity_name"], ascending=[False, False, True], kind="mergesort")
    final["final_rank"] = range(1, len(final) + 1)

    week_table = pd.DataFrame(week_rows)
    return week_table, final.drop(columns=["elim_week"])


def _default_ahp_matrix() -> np.ndarray:
    # Criteria: [judge_share, fan_share, agreement(-|d|)]
    # Slightly prioritize shares over agreement.
    return np.array(
        [
            [1.0, 1.0, 3.0],
            [1.0, 1.0, 3.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0],
        ],
        dtype=float,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", default="fan_vote_estimates.csv", help="Path to fan_vote_estimates.csv")
    ap.add_argument("--processed", default="processed_data.csv", help="Path to processed_data.csv")
    ap.add_argument("--season", type=int, default=0, help="If >0, run only this season; else run all seasons")
    ap.add_argument("--mode", type=str, default="weekly", choices=["weekly", "counterfactual"], help="weekly: no imputation; counterfactual: use imputation/forecasting")

    ap.add_argument("--forecast", type=str, default="gm11", choices=list(ForecastModel.__args__), help="Forecast model")
    ap.add_argument("--hybrid-new", type=str, default="gm11", choices=list(ForecastModel.__args__), help="Hybrid new-model component (used when --forecast hybrid_hier)")
    ap.add_argument("--hybrid-alpha-fan", type=float, default=0.7, help="Hybrid alpha for baseline hier-ridge on fan_votes (used when --forecast hybrid_hier)")
    ap.add_argument("--hybrid-alpha-judge", type=float, default=0.7, help="Hybrid alpha for baseline hier-ridge on judge_total_score (used when --forecast hybrid_hier)")
    ap.add_argument("--decision", type=str, default="topsis", choices=list(ScoreMethod.__args__), help="Decision score method")
    ap.add_argument("--weights", type=str, default="entropy", choices=list(WeightMethod.__args__), help="Weighting method")
    ap.add_argument("--baseline", type=str, default="percent_merge", choices=["percent_merge", "rank_merge"], help="Baseline method for reference")
    ap.add_argument("--tie", type=str, default="average", help="Pandas rank tie method")
    ap.add_argument("--out", type=str, default="outputs_regenerated", help="Output directory")
    args = ap.parse_args()

    votes_df = load_votes(args.votes)
    judge_totals_df = load_judge_totals(args.processed)
    elim_counts = infer_elimination_counts(votes_df)

    seasons = sorted(votes_df["season"].unique().tolist())
    if int(args.season) > 0:
        seasons = [int(args.season)]

    forecast_cfg = ForecastConfig(model=args.forecast)  # used only for counterfactual mode
    if forecast_cfg.model == "hybrid_hier":
        forecast_cfg = ForecastConfig(
            model="hybrid_hier",
            hybrid_new_model=args.hybrid_new,
            hybrid_alpha_fan=float(args.hybrid_alpha_fan),
            hybrid_alpha_judge=float(args.hybrid_alpha_judge),
        )
    ahp_matrix = _default_ahp_matrix() if args.weights == "ahp" else None

    tag = f"mode_{args.mode}__fc_{args.forecast}__dec_{args.decision}__w_{args.weights}__base_{args.baseline}"
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)

    week_all = []
    final_all = []
    for s in seasons:
        if args.mode == "weekly":
            wt, ft = simulate_season_weekly(
                season=int(s),
                votes_df=votes_df,
                elim_counts=elim_counts,
                decision=args.decision,
                weights=args.weights,
                ahp_matrix=ahp_matrix,
                tie_method=args.tie,
                baseline_method=args.baseline,
            )
        else:
            wt, ft = simulate_season(
                season=int(s),
                votes_df=votes_df,
                judge_totals_df=judge_totals_df,
                elim_counts=elim_counts,
                forecast_cfg=forecast_cfg,
                decision=args.decision,
                weights=args.weights,
                ahp_matrix=ahp_matrix,
                tie_method=args.tie,
                baseline_method=args.baseline,
            )
        week_all.append(wt)
        final_all.append(ft)

    week_all_df = pd.concat(week_all, ignore_index=True) if week_all else pd.DataFrame()
    final_all_df = pd.concat(final_all, ignore_index=True) if final_all else pd.DataFrame()

    week_path = os.path.join(out_dir, "week_regenerated.csv")
    final_path = os.path.join(out_dir, "contestant_final_ranks_regenerated.csv")
    week_all_df.to_csv(week_path, index=False, encoding="utf-8-sig")
    final_all_df.to_csv(final_path, index=False, encoding="utf-8-sig")

    print("Wrote:")
    print("-", week_path)
    print("-", final_path)


if __name__ == "__main__":
    main()


"""
Compare baseline (hierarchical growth curve + ridge) against new forecasting models.

Evaluation protocol (rolling one-step-ahead)
-------------------------------------------
For each season and each cutoff week t:
  - Fit each model using observations with week <= t
  - Predict week t+1
  - Compute errors on contestants who have observed values at week t+1

We evaluate separately for:
  - fan_votes (positive)
  - judge_total_score (positive, with zeros treated as missing per existing code)

Outputs
-------
Writes to: ./outputs_regenerated/model_comparison/
  - rolling_errors_long.csv
  - summary_by_model.csv
  - hybrid_alpha_search.csv
  - recommended_hybrid.json (simple)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regenerated_models.baseline_hier_ridge import HierRidgeCfg, predict_one_week_hier_ridge
from regenerated_models.forecasting import ForecastConfig, ForecastModel, forecast_contestant_series


@dataclass(frozen=True)
class EvalCfg:
    min_train_weeks: int = 4
    # rolling: evaluate weeks 2..T, but training must have at least min_train_weeks obs points per contestant model
    # for baseline hierarchical we still require min_train_weeks overall for stability.
    metrics: tuple[str, ...] = ("mae", "rmse", "mape")


def _as_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return False
    s = str(x).strip().lower()
    return s in {"true", "1", "t", "yes", "y"}


def load_votes(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, converters={"eliminated_this_week": _as_bool})
    df["season"] = pd.to_numeric(df["season"], errors="raise").astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="raise").astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)
    df["fan_votes"] = pd.to_numeric(df["fan_votes"], errors="coerce")
    return df[["season", "week", "celebrity_name", "fan_votes"]]


def load_judge_totals(processed_csv: str) -> pd.DataFrame:
    df = pd.read_csv(processed_csv)
    week_cols = [c for c in df.columns if c.startswith("week") and c.endswith("_total_score")]
    long = df[["season", "celebrity_name", *week_cols]].copy()
    long["season"] = pd.to_numeric(long["season"], errors="raise").astype(int)
    long["celebrity_name"] = long["celebrity_name"].astype(str)
    long = long.melt(id_vars=["season", "celebrity_name"], var_name="week_col", value_name="judge_total_score")
    long["week"] = long["week_col"].str.extract(r"week(\d+)_total_score", expand=False).astype(int)
    long.drop(columns=["week_col"], inplace=True)
    long["judge_total_score"] = pd.to_numeric(long["judge_total_score"], errors="coerce")
    long.loc[long["judge_total_score"] <= 0, "judge_total_score"] = np.nan
    return long[["season", "week", "celebrity_name", "judge_total_score"]]


def _mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(yhat - y)))


def _rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yhat - y) ** 2)))


def _mape(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = np.clip(np.abs(y), a_min=1e-9, a_max=None)
    return float(np.mean(np.abs(yhat - y) / denom))


def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    return {"mae": _mae(y, yhat), "rmse": _rmse(y, yhat), "mape": _mape(y, yhat)}


def _predict_one_week_new_models(
    *,
    season: int,
    contestants: list[str],
    train_df: pd.DataFrame,  # columns: celebrity_name, week, y
    y_col: str,
    week_to_predict: int,
    model: ForecastModel,
    cfg: ForecastConfig,
) -> pd.DataFrame:
    # Per-contestant prediction
    recs = []
    for name in contestants:
        sub = train_df[train_df["celebrity_name"] == name].copy()
        t_obs = sub["week"].to_numpy(dtype=float)
        y_obs = sub[y_col].to_numpy(dtype=float)
        yhat = forecast_contestant_series(t_obs=t_obs, y_obs=y_obs, t_all=np.array([float(week_to_predict)]), cfg=cfg)
        recs.append({"season": season, "celebrity_name": name, "week": week_to_predict, f"{y_col}_hat": float(yhat[0])})
    return pd.DataFrame(recs)


def run_rolling_eval(
    *,
    votes_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    seasons: list[int],
    models_new: list[ForecastModel],
    cfg_eval: EvalCfg,
    cfg_hier: HierRidgeCfg,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for s in seasons:
        v = votes_df[votes_df["season"] == s].copy()
        j = judge_df[judge_df["season"] == s].copy()
        contestants = sorted(v["celebrity_name"].unique().tolist())
        T = int(v["week"].max())
        weeks = list(range(1, T + 1))

        for t in weeks:
            wk_pred = t + 1
            if wk_pred > T:
                continue

            # Training data up to t
            train_fan = v[v["week"] <= t][["celebrity_name", "week", "fan_votes"]].copy()
            train_judge = j[j["week"] <= t][["celebrity_name", "week", "judge_total_score"]].copy()

            # Observed at wk_pred
            obs_fan = v[v["week"] == wk_pred][["celebrity_name", "fan_votes"]].copy()
            obs_judge = j[j["week"] == wk_pred][["celebrity_name", "judge_total_score"]].copy()

            # Require enough overall training weeks for hierarchical fit stability
            if train_fan["week"].nunique() < cfg_eval.min_train_weeks or train_judge["week"].nunique() < cfg_eval.min_train_weeks:
                continue

            # Baseline: hierarchical ridge predicts both outcomes
            base = predict_one_week_hier_ridge(
                season=s,
                contestants=contestants,
                train_fan=train_fan,
                train_judge=train_judge,
                week_to_predict=wk_pred,
                cfg=cfg_hier,
            )
            base_fan = base[["celebrity_name", "fan_strength"]].rename(columns={"fan_strength": "fan_hat"})
            base_j = base[["celebrity_name", "judge_strength"]].rename(columns={"judge_strength": "judge_hat"})

            # Evaluate baseline on available observed rows
            bf = obs_fan.merge(base_fan, on="celebrity_name", how="inner").dropna()
            bj = obs_judge.merge(base_j, on="celebrity_name", how="inner").dropna()
            if not bf.empty:
                for r in bf.itertuples(index=False):
                    y = float(getattr(r, "fan_votes"))
                    yhat = float(getattr(r, "fan_hat"))
                    rows.append(
                        {
                            "season": s,
                            "cutoff_week": t,
                            "predict_week": wk_pred,
                            "target": "fan_votes",
                            "model": "hier_ridge",
                            "celebrity_name": str(getattr(r, "celebrity_name")),
                            "y_true": y,
                            "y_hat": yhat,
                        }
                    )
            if not bj.empty:
                for r in bj.itertuples(index=False):
                    y = float(getattr(r, "judge_total_score"))
                    yhat = float(getattr(r, "judge_hat"))
                    rows.append(
                        {
                            "season": s,
                            "cutoff_week": t,
                            "predict_week": wk_pred,
                            "target": "judge_total_score",
                            "model": "hier_ridge",
                            "celebrity_name": str(getattr(r, "celebrity_name")),
                            "y_true": y,
                            "y_hat": yhat,
                        }
                    )

            # New models (evaluate each target separately)
            for nm in models_new:
                cfg_new = ForecastConfig(model=nm)

                # fan
                pred_f = _predict_one_week_new_models(
                    season=s,
                    contestants=contestants,
                    train_df=train_fan.rename(columns={"fan_votes": "y"}).rename(columns={"y": "fan_votes"}),
                    y_col="fan_votes",
                    week_to_predict=wk_pred,
                    model=nm,
                    cfg=cfg_new,
                )
                pf = obs_fan.merge(pred_f[["celebrity_name", "fan_votes_hat"]].rename(columns={"fan_votes_hat": "fan_hat"}), on="celebrity_name", how="inner").dropna()
                if not pf.empty:
                    for r in pf.itertuples(index=False):
                        y = float(getattr(r, "fan_votes"))
                        yhat = float(getattr(r, "fan_hat"))
                        rows.append(
                            {
                                "season": s,
                                "cutoff_week": t,
                                "predict_week": wk_pred,
                                "target": "fan_votes",
                                "model": nm,
                                "celebrity_name": str(getattr(r, "celebrity_name")),
                                "y_true": y,
                                "y_hat": yhat,
                            }
                        )

                # judge
                pred_j = _predict_one_week_new_models(
                    season=s,
                    contestants=contestants,
                    train_df=train_judge.rename(columns={"judge_total_score": "y"}).rename(columns={"y": "judge_total_score"}),
                    y_col="judge_total_score",
                    week_to_predict=wk_pred,
                    model=nm,
                    cfg=cfg_new,
                )
                pj = obs_judge.merge(
                    pred_j[["celebrity_name", "judge_total_score_hat"]].rename(columns={"judge_total_score_hat": "judge_hat"}),
                    on="celebrity_name",
                    how="inner",
                ).dropna()
                if not pj.empty:
                    for r in pj.itertuples(index=False):
                        y = float(getattr(r, "judge_total_score"))
                        yhat = float(getattr(r, "judge_hat"))
                        rows.append(
                            {
                                "season": s,
                                "cutoff_week": t,
                                "predict_week": wk_pred,
                                "target": "judge_total_score",
                                "model": nm,
                                "celebrity_name": str(getattr(r, "celebrity_name")),
                                "y_true": y,
                                "y_hat": yhat,
                            }
                        )

    return pd.DataFrame(rows)


def summarize(errors: pd.DataFrame) -> pd.DataFrame:
    if errors.empty:
        return pd.DataFrame()
    d = errors.copy()
    d["abs_err"] = np.abs(d["y_hat"] - d["y_true"])
    d["sq_err"] = (d["y_hat"] - d["y_true"]) ** 2
    d["mape_i"] = d["abs_err"] / np.clip(np.abs(d["y_true"]), a_min=1e-9, a_max=None)
    g = d.groupby(["target", "model"], as_index=False).agg(
        n=("y_true", "size"),
        mae=("abs_err", "mean"),
        mse=("sq_err", "mean"),
        mape=("mape_i", "mean"),
    )
    g["rmse"] = np.sqrt(g["mse"])
    g = g.drop(columns=["mse"])
    g["rmse_rank"] = g.groupby("target")["rmse"].rank(method="min", ascending=True)
    return g.sort_values(["target", "rmse_rank", "model"], kind="mergesort")


def alpha_search_hybrid(
    *,
    errors_long: pd.DataFrame,
    votes_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    seasons: list[int],
    best_new_by_target: dict[str, str],
    cfg_eval: EvalCfg,
    cfg_hier: HierRidgeCfg,
    alphas: np.ndarray,
) -> pd.DataFrame:
    """
    Grid-search alpha for: yhat = alpha * yhat_hier + (1-alpha) * yhat_new
    using the same rolling protocol, minimizing RMSE.
    """
    rows: list[dict[str, object]] = []
    d = errors_long.copy()
    # Prepare baseline + each model on identical samples
    keys = ["season", "cutoff_week", "predict_week", "celebrity_name", "target"]

    base = d[d["model"] == "hier_ridge"][keys + ["y_true", "y_hat"]].rename(columns={"y_hat": "y_base"})
    for target, new_model in best_new_by_target.items():
        nm = str(new_model)
        new = d[(d["target"] == target) & (d["model"] == nm)][keys + ["y_hat"]].rename(columns={"y_hat": "y_new"})
        m = base[base["target"] == target].merge(new, on=keys, how="inner")
        if m.empty:
            continue
        y = m["y_true"].to_numpy(float)
        yb = m["y_base"].to_numpy(float)
        yn = m["y_new"].to_numpy(float)

        for a in alphas:
            yhat = float(a) * yb + (1.0 - float(a)) * yn
            rows.append({"target": target, "new_model": nm, "alpha_baseline": float(a), **_metrics(y, yhat), "n": int(len(y))})

    return pd.DataFrame(rows).sort_values(["target", "rmse", "alpha_baseline"], kind="mergesort")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", default="fan_vote_estimates.csv")
    ap.add_argument("--processed", default="processed_data.csv")
    ap.add_argument("--out", default="outputs_regenerated/model_comparison")
    ap.add_argument("--season", type=int, default=0, help="If >0, evaluate only this season; else all seasons")
    ap.add_argument(
        "--models",
        type=str,
        default="gm11,ridge",
        help="Comma-separated new models to evaluate (e.g. 'gm11,ridge,arima'). Baseline 'hier_ridge' is always included.",
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    votes = load_votes(args.votes)
    judge = load_judge_totals(args.processed)
    seasons = sorted(votes["season"].unique().tolist())
    if args.season > 0:
        seasons = [int(args.season)]

    models_new = [m.strip() for m in str(args.models).split(",") if m.strip()]
    # Validate against ForecastModel choices (string list)
    valid = set(ForecastModel.__args__) - {"hybrid_hier"}
    bad = [m for m in models_new if m not in valid]
    if bad:
        raise ValueError(f"Unknown models in --models: {bad}. Valid: {sorted(valid)}")
    models_new = [m for m in models_new if m != "hybrid_hier"]
    cfg_eval = EvalCfg()
    cfg_hier = HierRidgeCfg()

    errs = run_rolling_eval(
        votes_df=votes,
        judge_df=judge,
        seasons=seasons,
        models_new=models_new,
        cfg_eval=cfg_eval,
        cfg_hier=cfg_hier,
    )
    long_path = os.path.join(args.out, "rolling_errors_long.csv")
    errs.to_csv(long_path, index=False, encoding="utf-8-sig")

    summ = summarize(errs)
    summ_path = os.path.join(args.out, "summary_by_model.csv")
    summ.to_csv(summ_path, index=False, encoding="utf-8-sig")

    # Choose best new model per target by RMSE
    best_new: dict[str, str] = {}
    for target in ["fan_votes", "judge_total_score"]:
        sub = summ[(summ["target"] == target) & (summ["model"] != "hier_ridge")].copy()
        if not sub.empty:
            best_new[target] = str(sub.sort_values(["rmse", "mae"], ascending=[True, True]).iloc[0]["model"])
        else:
            best_new[target] = "gm11"

    # If baseline is best, search alpha to see if hybrid beats baseline
    alphas = np.round(np.linspace(0.0, 1.0, 21), 3)
    hy = alpha_search_hybrid(
        errors_long=errs,
        votes_df=votes,
        judge_df=judge,
        seasons=seasons,
        best_new_by_target=best_new,
        cfg_eval=cfg_eval,
        cfg_hier=cfg_hier,
        alphas=alphas,
    )
    hy_path = os.path.join(args.out, "hybrid_alpha_search.csv")
    hy.to_csv(hy_path, index=False, encoding="utf-8-sig")

    # Recommend best alpha per target (min RMSE)
    rec = {}
    for target in ["fan_votes", "judge_total_score"]:
        sub = hy[hy["target"] == target].copy()
        if sub.empty:
            continue
        best = sub.iloc[0].to_dict()
        rec[target] = {
            "new_model": best.get("new_model"),
            "alpha_baseline": float(best.get("alpha_baseline", 1.0)),
            "rmse": float(best.get("rmse", float("nan"))),
            "mae": float(best.get("mae", float("nan"))),
            "mape": float(best.get("mape", float("nan"))),
            "n": int(best.get("n", 0)),
        }

    rec_path = os.path.join(args.out, "recommended_hybrid.json")
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)

    print("Wrote:")
    print("-", long_path)
    print("-", summ_path)
    print("-", hy_path)
    print("-", rec_path)


if __name__ == "__main__":
    main()


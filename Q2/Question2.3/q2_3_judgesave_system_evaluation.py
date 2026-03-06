"""
Question 2.3 — System improvement evaluation: Judge choice / judge-save mechanism

Goal
----
Evaluate how introducing a "judge choice elimination" rule changes season outcomes under
both vote-combination methods (Percent-merge and Rank-merge):
  - Does it change champions / elimination order?
  - Does it reduce controversy (judge vs fan disagreement) for eliminated contestants?
  - Does it introduce systematic bias toward judge-favored contestants?

Judge-save rule (as specified by user)
--------------------------------------
For season s, week t:
  C1) Bottom two B_{s,t} determined by the method score:
      - percent:  bottom2 = argmin_2 S^(pct)
      - rank:     bottom2 = argmax_2 S^(rank)
  C2) If k_{s,t} == 1, judges eliminate the one with lower judge share among bottom2:
      elim = argmin_{i in bottom2} J_{s,t,i}
  If k_{s,t} != 1, fall back to baseline worst-k elimination.

Inputs
------
Project root:
  - fan_vote_estimates.csv (judge_share, fan_share, fan_votes, eliminated_this_week)
  - processed_data.csv (week*_total_score -> judge_total_score)
  - outputs_q1_growth/week_simulation.csv (baseline week-level table for reference)

Outputs
-------
Written under: Question2.3/outputs_q2_3/
  - season_summary_judgesave.csv
  - week_judgesave.csv
  - contestant_effects_judgesave.csv
  - mc_summary_judgesave.csv (optional; if mc_runs > 0)
  - global_stats_judgesave.txt
  - graphic/*.png

Notes
-----
- We reuse Q1's growth-curve imputation to enable full-season counterfactual simulation.
- For Monte Carlo, we DO NOT refit growth curves per replicate. We perturb the predicted
  fan_strength by lognormal noise to propagate estimation uncertainty efficiently.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

# Ensure project root import works when running from this folder.
_THIS_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import q1_voting_method_comparison as q1  # noqa: E402


Method = Literal["percent_merge", "rank_merge"]


@dataclass(frozen=True)
class Config:
    tie_method: str = "average"
    ridge_judge: float = 10.0
    ridge_fan: float = 10.0
    degree: int = 2
    # controversy threshold (in rank units)
    tau_abs_d: float = 2.0
    # MC settings (set to 0 for deterministic only)
    mc_runs: int = 0
    mc_sigma_log: float = 0.10  # log-noise std on fan_strength; ~10% multiplicative
    mc_seed: int = 7


def _safe_to_csv(df: pd.DataFrame, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        for k in range(2, 1000):
            alt = f"{base}_v{k}{ext}"
            if not os.path.exists(alt):
                df.to_csv(alt, index=False, encoding="utf-8-sig")
                return alt
        alt = f"{base}_v9999{ext}"
        df.to_csv(alt, index=False, encoding="utf-8-sig")
        return alt


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a and b:
        return 0.0
    if a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _rank_desc(series: pd.Series, method: str) -> pd.Series:
    return series.rank(method=method, ascending=False)


def _compute_weekly_scores(df: pd.DataFrame, tie_method: str) -> pd.DataFrame:
    """
    df columns: celebrity_name, judge_strength, fan_strength
    returns columns with shares, ranks, S_pct, S_rank, d=(judge_rank - fan_rank)
    """
    out = df.copy()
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


def _pick_bottom_k(df: pd.DataFrame, score_col: str, k: int, higher_is_better: bool) -> list[str]:
    if k <= 0:
        return []
    asc = True if higher_is_better else False
    tmp = df[["celebrity_name", score_col, "judge_share_hat", "fan_share_hat"]].copy()
    # Stable tiebreak: score, then judge_share_hat, then fan_share_hat, then name
    tmp = tmp.sort_values(
        [score_col, "judge_share_hat", "fan_share_hat", "celebrity_name"],
        ascending=[asc, asc, asc, True],
        kind="mergesort",
    )
    return tmp["celebrity_name"].astype(str).head(k).tolist()


def _bottom_two(scored: pd.DataFrame, method: Method) -> list[str]:
    if len(scored) <= 2:
        return scored["celebrity_name"].astype(str).tolist()
    if method == "percent_merge":
        return _pick_bottom_k(scored, "S_pct", 2, higher_is_better=True)
    return _pick_bottom_k(scored, "S_rank", 2, higher_is_better=False)


@dataclass(frozen=True)
class SeasonStrengths:
    season: int
    weeks: list[int]
    contestants: list[str]
    last_week: int
    k_map: dict[int, int]
    grid: pd.DataFrame  # columns: season, celebrity_name, week, judge_strength, fan_strength


def build_season_strengths(
    *,
    season: int,
    votes_df: pd.DataFrame,
    judge_totals_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    cfg: Config,
) -> SeasonStrengths:
    season_votes = votes_df[votes_df["season"] == season].copy()
    if season_votes.empty:
        raise ValueError(f"No votes for season {season}")

    contestants = sorted(season_votes["celebrity_name"].astype(str).unique().tolist())
    T = int(season_votes["week"].max())

    ec = elim_counts[elim_counts["season"] == season].copy()
    if ec.empty:
        raise ValueError(f"No elim-count rows for season {season}")
    last_week = int(ec["last_week"].iloc[0])
    k_map = (
        ec.set_index("week")["k_eliminate"]
        .reindex(range(1, T + 1))
        .fillna(0)
        .astype(int)
        .to_dict()
    )

    season_judge = judge_totals_df[(judge_totals_df["season"] == season) & (judge_totals_df["celebrity_name"].isin(contestants))].copy()
    fan_obs = season_votes[["celebrity_name", "week", "fan_votes"]].copy()
    judge_obs = season_judge[["celebrity_name", "week", "judge_total_score"]].copy()

    cfg_fan = q1.GrowthCurveConfig(degree=cfg.degree, ridge_strength=cfg.ridge_fan, use_log1p=True)
    cfg_j = q1.GrowthCurveConfig(degree=cfg.degree, ridge_strength=cfg.ridge_judge, use_log1p=True)

    beta_f, b_f, groups_f, tmean_f = q1._fit_hier_growth_curve_ridge(
        fan_obs, y_col="fan_votes", cfg=cfg_fan, group_col="celebrity_name", t_col="week"
    )
    beta_j, b_j, groups_j, tmean_j = q1._fit_hier_growth_curve_ridge(
        judge_obs, y_col="judge_total_score", cfg=cfg_j, group_col="celebrity_name", t_col="week"
    )

    grid = pd.MultiIndex.from_product([contestants, list(range(1, T + 1))], names=["celebrity_name", "week"]).to_frame(index=False)
    grid["season"] = season
    grid["fan_strength"] = q1._predict_hier_growth_curve(
        beta_f, b_f, groups_f, tmean_f, grid, cfg_fan, "celebrity_name", "week"
    )
    grid["judge_strength"] = q1._predict_hier_growth_curve(
        beta_j, b_j, groups_j, tmean_j, grid, cfg_j, "celebrity_name", "week"
    )

    return SeasonStrengths(
        season=season,
        weeks=list(range(1, T + 1)),
        contestants=contestants,
        last_week=last_week,
        k_map={int(k): int(v) for k, v in k_map.items()},
        grid=grid,
    )


@dataclass(frozen=True)
class Simulation:
    season: int
    method: Method
    judge_save: bool
    week_log: pd.DataFrame
    final_ranks: pd.DataFrame  # season, celebrity_name, final_rank
    champion: str


def simulate_from_strengths(
    *,
    strengths: SeasonStrengths,
    method: Method,
    judge_save: bool,
    tie_method: str,
    fan_noise_log_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Simulation:
    """
    Full-season simulation using precomputed strengths.
    If fan_noise_log_sigma>0, multiply fan_strength by lognormal noise exp(N(0,sigma)).
    """
    season = strengths.season
    active = list(strengths.contestants)

    elim_week: dict[str, int] = {}
    elim_order: dict[str, int] = {}
    week_rows: list[dict] = []

    for week in strengths.weeks:
        k = int(strengths.k_map.get(week, 0))
        is_finale = week == strengths.last_week

        wk = strengths.grid[(strengths.grid["week"] == week) & (strengths.grid["celebrity_name"].isin(active))].copy()
        if wk.empty:
            break

        if fan_noise_log_sigma > 0:
            if rng is None:
                rng = np.random.default_rng(0)
            noise = rng.normal(loc=0.0, scale=fan_noise_log_sigma, size=len(wk))
            wk["fan_strength"] = wk["fan_strength"].to_numpy(dtype=float) * np.exp(noise)

        scored = _compute_weekly_scores(wk, tie_method=tie_method)
        bottom2 = _bottom_two(scored, method=method)

        eliminated: list[str] = []
        if (not is_finale) and k > 0:
            if judge_save and k == 1:
                # bottom-2 based on method score, then eliminate lower judge_share_hat
                b2 = scored[scored["celebrity_name"].isin(bottom2)].copy()
                b2 = b2.sort_values(["judge_share_hat", "celebrity_name"], ascending=[True, True], kind="mergesort")
                eliminated = [str(b2["celebrity_name"].iloc[0])]
            else:
                if method == "percent_merge":
                    eliminated = _pick_bottom_k(scored, "S_pct", k, higher_is_better=True)
                else:
                    eliminated = _pick_bottom_k(scored, "S_rank", k, higher_is_better=False)

        # Log all active contestants for this week (needed for controversy metrics)
        for r in scored.itertuples():
            nm = str(r.celebrity_name)
            week_rows.append(
                {
                    "season": season,
                    "week": week,
                    "method": method,
                    "judge_save": bool(judge_save),
                    "celebrity_name": nm,
                    "n_active": int(len(active)),
                    "k_eliminate": int(k),
                    "is_finale_week": bool(is_finale),
                    "judge_share_hat": float(r.judge_share_hat),
                    "fan_share_hat": float(r.fan_share_hat),
                    "judge_rank_hat": float(r.judge_rank_hat),
                    "fan_rank_hat": float(r.fan_rank_hat),
                    "d_hat": float(r.d_hat),
                    "S_pct": float(r.S_pct),
                    "S_rank": float(r.S_rank),
                    "in_bottom2": nm in set(bottom2),
                    "eliminated_this_week": nm in set(eliminated),
                }
            )

        # Apply elimination
        if (not is_finale) and eliminated:
            for idx, nm in enumerate(eliminated):
                if nm not in elim_week:
                    elim_week[nm] = week
                    elim_order[nm] = idx
            active = [x for x in active if x not in set(eliminated)]

    # assign finalists at last_week
    for nm in strengths.contestants:
        if nm not in elim_week:
            elim_week[nm] = strengths.last_week
            elim_order[nm] = 10**9

    fr = pd.DataFrame(
        [{"season": season, "celebrity_name": nm, "elim_week": elim_week[nm], "within": elim_order[nm]} for nm in strengths.contestants]
    )
    fr = fr.sort_values(["elim_week", "within", "celebrity_name"], ascending=[False, False, True], kind="mergesort")
    fr["final_rank"] = np.arange(1, len(fr) + 1)
    champion = str(fr.iloc[0]["celebrity_name"]) if len(fr) else ""
    fr = fr.drop(columns=["elim_week", "within"])

    return Simulation(
        season=season,
        method=method,
        judge_save=bool(judge_save),
        week_log=pd.DataFrame(week_rows),
        final_ranks=fr,
        champion=champion,
    )


def _spearman_rank_corr(a: pd.Series, b: pd.Series) -> float:
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    ok = aa.notna() & bb.notna()
    if ok.sum() < 3:
        return float("nan")
    ra = aa[ok].rank(method="average")
    rb = bb[ok].rank(method="average")
    return float(ra.corr(rb, method="pearson"))


def season_ab_metrics(
    *,
    baseline: Simulation,
    judgesave: Simulation,
    tau_abs_d: float,
) -> dict:
    """
    Compute A/B metrics for one (season, method).
    baseline: judge_save=False
    judgesave: judge_save=True
    """
    season = baseline.season
    method = baseline.method
    if season != judgesave.season or method != judgesave.method:
        raise ValueError("baseline and judgesave mismatch")

    # final rank comparison
    fr_a = baseline.final_ranks.rename(columns={"final_rank": "final_rank_a"})
    fr_b = judgesave.final_ranks.rename(columns={"final_rank": "final_rank_b"})
    fr = fr_a.merge(fr_b, on=["season", "celebrity_name"], how="inner")

    # weekly elimination-set comparison (exclude finale weeks)
    wl_a = baseline.week_log[baseline.week_log["is_finale_week"] == False]  # noqa: E712
    wl_b = judgesave.week_log[judgesave.week_log["is_finale_week"] == False]  # noqa: E712
    weeks = sorted(set(wl_a["week"].unique().tolist()) & set(wl_b["week"].unique().tolist()))
    jaccs = []
    for wk in weeks:
        ea = set(wl_a[(wl_a["week"] == wk) & (wl_a["eliminated_this_week"] == True)]["celebrity_name"].astype(str).tolist())  # noqa: E712
        eb = set(wl_b[(wl_b["week"] == wk) & (wl_b["eliminated_this_week"] == True)]["celebrity_name"].astype(str).tolist())  # noqa: E712
        jaccs.append(_jaccard(ea, eb))

    mean_jacc = float(np.mean(jaccs)) if jaccs else float("nan")

    # controversy among eliminated contestants: mean(|d_hat|) over elimination events
    def _elim_abs_d(wl: pd.DataFrame) -> tuple[float, float]:
        e = wl[(wl["eliminated_this_week"] == True) & (wl["is_finale_week"] == False)].copy()  # noqa: E712
        if e.empty:
            return float("nan"), float("nan")
        absd = e["d_hat"].abs()
        mean_absd = float(absd.mean())
        rate_high = float((absd >= tau_abs_d).mean())
        return mean_absd, rate_high

    mean_absd_a, high_rate_a = _elim_abs_d(baseline.week_log)
    mean_absd_b, high_rate_b = _elim_abs_d(judgesave.week_log)

    return {
        "season": season,
        "method": method,
        "champion_baseline": baseline.champion,
        "champion_judgesave": judgesave.champion,
        "champion_changed": baseline.champion != judgesave.champion,
        "spearman_final_rank_ab": _spearman_rank_corr(fr["final_rank_a"], fr["final_rank_b"]),
        "mean_jaccard_elimset_ab": mean_jacc,
        "mean_abs_d_eliminated_baseline": mean_absd_a,
        "mean_abs_d_eliminated_judgesave": mean_absd_b,
        "delta_mean_abs_d_eliminated": (mean_absd_b - mean_absd_a) if (not math.isnan(mean_absd_a) and not math.isnan(mean_absd_b)) else float("nan"),
        "high_abs_d_rate_baseline": high_rate_a,
        "high_abs_d_rate_judgesave": high_rate_b,
        "delta_high_abs_d_rate": (high_rate_b - high_rate_a) if (not math.isnan(high_rate_a) and not math.isnan(high_rate_b)) else float("nan"),
    }


def build_week_ab_table(baseline: Simulation, judgesave: Simulation) -> pd.DataFrame:
    wl_a = baseline.week_log.copy()
    wl_b = judgesave.week_log.copy()

    # reduce to per-week sets
    def _wk_sets(wl: pd.DataFrame) -> pd.DataFrame:
        t = wl[wl["is_finale_week"] == False].copy()  # noqa: E712
        out = (
            t.groupby(["season", "week", "method", "judge_save"], as_index=False)
            .agg(
                k_eliminate=("k_eliminate", "first"),
                n_active=("n_active", "first"),
                bottom2=("in_bottom2", lambda x: ",".join(t.loc[x.index[x.values], "celebrity_name"].astype(str).tolist())),
                eliminated=("eliminated_this_week", lambda x: ",".join(t.loc[x.index[x.values], "celebrity_name"].astype(str).tolist())),
            )
        )
        return out

    a = _wk_sets(wl_a).rename(columns={"bottom2": "bottom2_baseline", "eliminated": "eliminated_baseline"}).drop(columns=["judge_save"])
    b = _wk_sets(wl_b).rename(columns={"bottom2": "bottom2_judgesave", "eliminated": "eliminated_judgesave"}).drop(columns=["judge_save"])
    m = a.merge(b, on=["season", "week", "method", "k_eliminate", "n_active"], how="inner")

    def _j(row) -> float:
        ea = set([x for x in str(row["eliminated_baseline"]).split(",") if x])
        eb = set([x for x in str(row["eliminated_judgesave"]).split(",") if x])
        return _jaccard(ea, eb)

    m["jaccard_elimset_ab"] = m.apply(_j, axis=1)
    return m.sort_values(["season", "method", "week"])


def build_contestant_effects(baseline: Simulation, judgesave: Simulation) -> pd.DataFrame:
    fr_a = baseline.final_ranks.rename(columns={"final_rank": "final_rank_baseline"})
    fr_b = judgesave.final_ranks.rename(columns={"final_rank": "final_rank_judgesave"})
    fr = fr_a.merge(fr_b, on=["season", "celebrity_name"], how="inner")
    fr["delta_final_rank"] = fr["final_rank_judgesave"] - fr["final_rank_baseline"]

    # judge-leaning index: mean(fan_rank_hat - judge_rank_hat) across weeks (method-independent diagnostic)
    wl = baseline.week_log.copy()
    wl = wl[wl["is_finale_week"] == False].copy()  # noqa: E712
    wl["lean_rank"] = wl["fan_rank_hat"] - wl["judge_rank_hat"]  # >0 means judges rank better than fans
    lean = wl.groupby(["season", "celebrity_name"], as_index=False).agg(judge_leaning_index=("lean_rank", "mean"))

    out = fr.merge(lean, on=["season", "celebrity_name"], how="left")
    out["method"] = baseline.method
    return out[["season", "method", "celebrity_name", "final_rank_baseline", "final_rank_judgesave", "delta_final_rank", "judge_leaning_index"]]


def main() -> None:
    cfg = Config()

    root = _PROJECT_ROOT
    votes_path = os.path.join(root, "fan_vote_estimates.csv")
    processed_path = os.path.join(root, "processed_data.csv")
    q1_week_sim_path = os.path.join(root, "outputs_q1_growth", "week_simulation.csv")

    out_dir = os.path.join(_THIS_DIR, "outputs_q2_3")
    graphic_dir = os.path.join(out_dir, "graphic")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(graphic_dir, exist_ok=True)

    votes_df = q1.load_votes(votes_path)
    elim_counts = q1.infer_elimination_counts(votes_df)
    judge_totals = q1.load_judge_totals(processed_path)

    # Baseline Q1 week table (reference only)
    if os.path.exists(q1_week_sim_path):
        _ = pd.read_csv(q1_week_sim_path)

    seasons = sorted(votes_df["season"].unique().tolist())

    season_rows: list[dict] = []
    week_rows: list[pd.DataFrame] = []
    contestant_rows: list[pd.DataFrame] = []

    # Optional MC aggregation: for each (season, method) track champion-change and controversy deltas distribution
    mc_records: list[dict] = []
    rng = np.random.default_rng(cfg.mc_seed)

    for season in seasons:
        strengths = build_season_strengths(season=season, votes_df=votes_df, judge_totals_df=judge_totals, elim_counts=elim_counts, cfg=cfg)

        for method in ("percent_merge", "rank_merge"):
            base = simulate_from_strengths(strengths=strengths, method=method, judge_save=False, tie_method=cfg.tie_method)
            js = simulate_from_strengths(strengths=strengths, method=method, judge_save=True, tie_method=cfg.tie_method)

            season_rows.append(season_ab_metrics(baseline=base, judgesave=js, tau_abs_d=cfg.tau_abs_d))
            week_rows.append(build_week_ab_table(base, js))
            contestant_rows.append(build_contestant_effects(base, js))

            # Monte Carlo: perturb fan_strength only, reuse judge_strength and predicted curve
            if cfg.mc_runs > 0:
                for r in range(cfg.mc_runs):
                    rrng = np.random.default_rng(rng.integers(0, 2**32 - 1, dtype=np.uint32))
                    b_mc = simulate_from_strengths(
                        strengths=strengths,
                        method=method,
                        judge_save=False,
                        tie_method=cfg.tie_method,
                        fan_noise_log_sigma=cfg.mc_sigma_log,
                        rng=rrng,
                    )
                    j_mc = simulate_from_strengths(
                        strengths=strengths,
                        method=method,
                        judge_save=True,
                        tie_method=cfg.tie_method,
                        fan_noise_log_sigma=cfg.mc_sigma_log,
                        rng=rrng,
                    )
                    m = season_ab_metrics(baseline=b_mc, judgesave=j_mc, tau_abs_d=cfg.tau_abs_d)
                    m["mc_run"] = r
                    mc_records.append(m)

    season_df = pd.DataFrame(season_rows).sort_values(["season", "method"])
    week_df = pd.concat(week_rows, ignore_index=True) if week_rows else pd.DataFrame()
    contestant_df = pd.concat(contestant_rows, ignore_index=True) if contestant_rows else pd.DataFrame()

    _safe_to_csv(season_df, os.path.join(out_dir, "season_summary_judgesave.csv"))
    _safe_to_csv(week_df, os.path.join(out_dir, "week_judgesave.csv"))
    _safe_to_csv(contestant_df, os.path.join(out_dir, "contestant_effects_judgesave.csv"))

    # Global text summary
    lines = []
    lines.append("Q2.3 Judge-save system evaluation (A/B)\n")
    lines.append(f"Seasons covered: {len(season_df['season'].unique())}")
    for method in ("percent_merge", "rank_merge"):
        sub = season_df[season_df["method"] == method].copy()
        if sub.empty:
            continue
        lines.append(f"\n== {method} ==")
        lines.append(f"Champion changed rate: {sub['champion_changed'].mean():.3f}")
        lines.append(f"Mean Jaccard(elim-set) A vs B: {sub['mean_jaccard_elimset_ab'].mean():.3f}")
        lines.append(f"Mean delta mean(|d|) on eliminated: {sub['delta_mean_abs_d_eliminated'].mean():.3f}")
        lines.append(f"Mean delta high-|d| rate (>=tau): {sub['delta_high_abs_d_rate'].mean():.3f}")
    with open(os.path.join(out_dir, "global_stats_judgesave.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # MC summary (optional)
    if mc_records:
        mc = pd.DataFrame(mc_records)
        # aggregate per (season, method)
        agg = (
            mc.groupby(["season", "method"], as_index=False)
            .agg(
                p_champion_changed=("champion_changed", "mean"),
                mean_delta_abs_d=("delta_mean_abs_d_eliminated", "mean"),
                sd_delta_abs_d=("delta_mean_abs_d_eliminated", "std"),
                mean_delta_high_rate=("delta_high_abs_d_rate", "mean"),
                sd_delta_high_rate=("delta_high_abs_d_rate", "std"),
            )
        )
        _safe_to_csv(agg.sort_values(["season", "method"]), os.path.join(out_dir, "mc_summary_judgesave.csv"))

    # Graphics
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; skipping figures.")
        print(f"Done. Outputs in: {out_dir}")
        return

    # 1) Champion-changed rate by method
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    vals = []
    labs = []
    for method in ("percent_merge", "rank_merge"):
        sub = season_df[season_df["method"] == method]
        vals.append(sub["champion_changed"].mean() if len(sub) else 0.0)
        labs.append(method)
    ax.bar(labs, vals, color=["#4e79a7", "#f28e2b"])
    ymax = min(1.0, max(vals) * 1.2 if vals else 1.0)
    ax.set_ylim(0, max(0.05, ymax))
    ax.set_title("Judge-save effect: champion change rate (A vs B)")
    ax.set_ylabel("Rate")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(os.path.join(graphic_dir, "champion_change_rate_by_method.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2) Delta controversy (mean abs d among eliminated) by season and method
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    sub = season_df.pivot(index="season", columns="method", values="delta_mean_abs_d_eliminated").sort_index()
    ax.plot(sub.index, sub.get("percent_merge", pd.Series(index=sub.index, dtype=float)), marker="o", label="percent_merge")
    ax.plot(sub.index, sub.get("rank_merge", pd.Series(index=sub.index, dtype=float)), marker="o", label="rank_merge")
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.set_title("Judge-save effect: Δ mean(|d|) among eliminated (B - A)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Δ mean(|d|)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(os.path.join(graphic_dir, "delta_mean_abs_d_eliminated_by_season.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3) Bias scatter: judge-leaning vs delta_final_rank (global)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    dfb = contestant_df.dropna(subset=["judge_leaning_index", "delta_final_rank"]).copy()
    if len(dfb):
        # Color by judge-leaning group (quantiles) and add light jitter to reduce overlap
        q_lo, q_hi = dfb["judge_leaning_index"].quantile([0.33, 0.66]).to_numpy()
        dfb["lean_group"] = pd.cut(
            dfb["judge_leaning_index"],
            bins=[-np.inf, q_lo, q_hi, np.inf],
            labels=["low", "mid", "high"],
            include_lowest=True,
        )
        rng = np.random.default_rng(7)
        x = dfb["judge_leaning_index"].to_numpy() + rng.normal(0.0, 0.08, size=len(dfb))
        y = dfb["delta_final_rank"].to_numpy() + rng.normal(0.0, 0.08, size=len(dfb))
        colors = {"low": "#4e79a7", "mid": "#59a14f", "high": "#f28e2b"}
        for label in ["low", "mid", "high"]:
            mask = dfb["lean_group"].astype(str) == label
            if mask.any():
                ax.scatter(x[mask], y[mask], s=12, alpha=0.45, color=colors[label], label=f"{label} leaning")
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.axvline(0.0, color="#666666", linewidth=1.0, alpha=0.6)
    ax.set_title("Judge-save bias check: judge-leaning vs Δ final rank (B - A)")
    ax.set_xlabel("Judge-leaning index (fan_rank - judge_rank; >0 => judges like them more)")
    ax.set_ylabel("Δ final rank (positive = worse under judge-save)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(os.path.join(graphic_dir, "bias_scatter_judge_leaning_vs_delta_rank.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Done. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()


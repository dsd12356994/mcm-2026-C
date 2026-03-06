import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import os
import random

import pandas as pd

try:
    # Ensure matplotlib uses a writable cache dir (best-effort)
    os.environ.setdefault("MPLCONFIGDIR", "/Users/liuyubo/Desktop/cursor/Q4/.mplconfig")
    import matplotlib

    matplotlib.use("Agg")  # headless backend
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


def _safe_log(x: float) -> float:
    return math.log(max(x, 1e-12))


def normalized_entropy(shares: List[float]) -> float:
    """
    Normalized Shannon entropy in [0, 1] for a probability vector.
    1 => uniform, 0 => fully concentrated.
    """
    n = len(shares)
    if n <= 1:
        return 0.0
    h = -sum(p * _safe_log(p) for p in shares)
    return h / math.log(n)


def entropy_weight(entropy: float) -> float:
    """
    Entropy-weight method typically uses diversity d = 1 - e.
    Larger diversity => more informative criterion => larger weight.
    """
    return 1.0 - entropy


@dataclass(frozen=True)
class SchemeMetrics:
    scheme: str
    weeks_with_elim: int
    exact_match_rate: float
    avg_elim_recall: float
    avg_margin: float
    upset_rate: float
    avg_elim_judge_percentile: float
    avg_elim_fan_percentile: float


@dataclass(frozen=True)
class FinalWeekRankingRow:
    scheme: str
    season: int
    week: int
    finalist_count: int
    ranking: str


def compute_week_ranks(values: pd.Series, ascending: bool = False) -> pd.Series:
    """
    Rank within week. Rank 1 means best by default (descending values).
    """
    return values.rank(method="average", ascending=ascending)


def scheme_fair_first(dfw: pd.DataFrame) -> pd.Series:
    """
    Fair-first (DCS-like):
    - Base: weighted geometric mean (penalizes "one-dimensional" strength)
    - Soft divergence penalty: exp(-lambda*(j-f)^2)
    - Mild judge-lean via alpha>0.5
    """
    j = dfw["judge_share"].astype(float)
    f = dfw["fan_share"].astype(float)
    alpha = 0.6
    lam = 3.0  # stronger penalty to suppress extreme imbalance
    base = (j.pow(alpha) * f.pow(1 - alpha)).fillna(0.0)
    penalty = (-(lam * (j - f).pow(2))).apply(math.exp)
    return base * penalty


def scheme_exciting_first(dfw: pd.DataFrame) -> pd.Series:
    """
    Exciting-first:
    - Fan-heavy weighted sum
    - Momentum bonus on fan_share growth (campaign dynamics)
    - Compresses judge influence to keep outcomes less predictable
    """
    j = dfw["judge_share"].astype(float)
    f = dfw["fan_share"].astype(float)
    # fan-heavy
    score = 0.35 * j + 0.65 * f

    # momentum (week-over-week fan share change); missing previous treated as 0
    if "fan_share_prev" in dfw.columns:
        momentum = (dfw["fan_share"] - dfw["fan_share_prev"]).clip(lower=0.0)
        score = score + 0.15 * momentum

    return score


def scheme_compromise(dfw: pd.DataFrame) -> pd.Series:
    """
    Compromise (recommended):
    - Adaptive alpha via entropy-weighting each week:
        more dispersed (lower entropy) signal => higher weight
    - Base: geometric mean to discourage extreme imbalance
    - Mild divergence penalty
    """
    j = dfw["judge_share"].astype(float)
    f = dfw["fan_share"].astype(float)

    Hj = normalized_entropy(j.tolist())
    Hf = normalized_entropy(f.tolist())
    wj = entropy_weight(Hj)
    wf = entropy_weight(Hf)
    denom = wj + wf
    alpha = 0.5 if denom <= 1e-12 else (wj / denom)
    alpha = float(min(max(alpha, 0.35), 0.65))  # keep interpretability

    lam = 1.0
    base = (j.pow(alpha) * f.pow(1 - alpha)).fillna(0.0)
    penalty = (-(lam * (j - f).pow(2))).apply(math.exp)
    return base * penalty


def scheme_compromise_alpha(dfw: pd.DataFrame) -> float:
    """
    Expose the adaptive alpha used by scheme_compromise for diagnostics/logging.
    """
    j = dfw["judge_share"].astype(float)
    f = dfw["fan_share"].astype(float)
    Hj = normalized_entropy(j.tolist())
    Hf = normalized_entropy(f.tolist())
    wj = entropy_weight(Hj)
    wf = entropy_weight(Hf)
    denom = wj + wf
    alpha = 0.5 if denom <= 1e-12 else (wj / denom)
    return float(min(max(alpha, 0.35), 0.65))


def pick_eliminated(
    dfw: pd.DataFrame, score: pd.Series, k: int, use_bottom_two_judges_pick: bool
) -> List[str]:
    """
    Pick k eliminated celebrity_name for a given season-week.
    If use_bottom_two_judges_pick, emulate S28-style: select bottom2 by score,
    then eliminate the one with lower judge_share (repeat if k>1).
    """
    remaining = dfw.copy()
    remaining = remaining.assign(_score=score.values)

    eliminated: List[str] = []
    for _ in range(k):
        if len(remaining) == 0:
            break
        if not use_bottom_two_judges_pick or len(remaining) == 1:
            loser = remaining.sort_values("_score", ascending=True).iloc[0]
            eliminated.append(str(loser["celebrity_name"]))
            remaining = remaining[remaining["celebrity_name"] != loser["celebrity_name"]]
            continue

        bottom2 = remaining.sort_values("_score", ascending=True).head(2)
        # judges pick who to eliminate: the worse judge_share among bottom2
        loser = bottom2.sort_values("judge_share", ascending=True).iloc[0]
        eliminated.append(str(loser["celebrity_name"]))
        remaining = remaining[remaining["celebrity_name"] != loser["celebrity_name"]]

    return eliminated


def backtest(est_path: str) -> Tuple[pd.DataFrame, Dict[str, SchemeMetrics]]:
    df = pd.read_csv(est_path)
    # Ensure types
    df["season"] = df["season"].astype(int)
    df["week"] = df["week"].astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)

    # Momentum features for exciting-first
    df = df.sort_values(["season", "celebrity_name", "week"])
    df["fan_share_prev"] = df.groupby(["season", "celebrity_name"])["fan_share"].shift(1)
    df["fan_share_prev"] = df["fan_share_prev"].fillna(df["fan_share"])
    df = df.sort_values(["season", "week", "celebrity_name"])

    schemes = {
        "A_fair_first": (scheme_fair_first, True),  # use judges pick to emphasize fairness
        "B_exciting_first": (scheme_exciting_first, False),
        "C_compromise": (scheme_compromise, True),
    }

    rows = []
    week_groups = df.groupby(["season", "week"], sort=True)

    for (season, week), dfw in week_groups:
        # actual eliminated set this week
        actual = dfw.loc[dfw["eliminated_this_week"] == True, "celebrity_name"].tolist()  # noqa: E712
        k = len(actual)
        if k == 0:
            continue

        # percentiles for fairness stats
        j_rank = compute_week_ranks(dfw["judge_share"], ascending=False)
        f_rank = compute_week_ranks(dfw["fan_share"], ascending=False)
        n = len(dfw)
        j_pct = 1.0 - (j_rank - 1) / max(n - 1, 1)
        f_pct = 1.0 - (f_rank - 1) / max(n - 1, 1)
        dfw2 = dfw.assign(_j_pct=j_pct.values, _f_pct=f_pct.values)

        for name, (fn, use_judge_pick) in schemes.items():
            score = fn(dfw2)
            predicted = pick_eliminated(dfw2, score, k=k, use_bottom_two_judges_pick=use_judge_pick)

            pred_set = set(predicted)
            act_set = set(actual)
            exact = 1.0 if pred_set == act_set else 0.0
            recall = len(pred_set.intersection(act_set)) / max(k, 1)

            # suspense margin: gap between kth and (k+1)th by score (smaller => more suspense)
            sorted_scores = score.sort_values(ascending=True).reset_index(drop=True)
            if len(sorted_scores) >= k + 1:
                margin = float(sorted_scores.iloc[k] - sorted_scores.iloc[k - 1])
            else:
                margin = float("nan")

            # upset: eliminated includes someone with judge percentile >= 0.5 (top half technically)
            elim_df = dfw2[dfw2["celebrity_name"].isin(predicted)]
            upset = 1.0 if (elim_df["_j_pct"] >= 0.5).any() else 0.0

            alpha_used = float("nan")
            if name == "C_compromise":
                alpha_used = scheme_compromise_alpha(dfw2)

            rows.append(
                {
                    "scheme": name,
                    "season": season,
                    "week": week,
                    "k": k,
                    "exact": exact,
                    "recall": recall,
                    "margin": margin,
                    "upset": upset,
                    "elim_judge_pct_mean": float(elim_df["_j_pct"].mean()) if len(elim_df) else float("nan"),
                    "elim_fan_pct_mean": float(elim_df["_f_pct"].mean()) if len(elim_df) else float("nan"),
                    "predicted_eliminated": " | ".join(predicted),
                    "actual_eliminated": " | ".join(actual),
                    "compromise_alpha": alpha_used,
                }
            )

    out = pd.DataFrame(rows)
    metrics: Dict[str, SchemeMetrics] = {}
    for scheme, sdf in out.groupby("scheme"):
        weeks = int(len(sdf))
        metrics[scheme] = SchemeMetrics(
            scheme=scheme,
            weeks_with_elim=weeks,
            exact_match_rate=float(sdf["exact"].mean()) if weeks else 0.0,
            avg_elim_recall=float(sdf["recall"].mean()) if weeks else 0.0,
            avg_margin=float(sdf["margin"].dropna().mean()) if weeks else float("nan"),
            upset_rate=float(sdf["upset"].mean()) if weeks else 0.0,
            avg_elim_judge_percentile=float(sdf["elim_judge_pct_mean"].mean()) if weeks else float("nan"),
            avg_elim_fan_percentile=float(sdf["elim_fan_pct_mean"].mean()) if weeks else float("nan"),
        )

    return out, metrics


def final_week_rankings(est_path: str, processed_path: str) -> pd.DataFrame:
    """
    Rank ONLY the real-world finalists in the real final week (max week with data)
    for each season. This avoids counterfactual missing-week data issues.
    """
    df = pd.read_csv(est_path)
    df["season"] = df["season"].astype(int)
    df["week"] = df["week"].astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)

    proc = pd.read_csv(processed_path)
    proc["season"] = proc["season"].astype(int)
    proc["celebrity_name"] = proc["celebrity_name"].astype(str)

    finalists = proc.loc[proc["placement"] <= 3, ["season", "celebrity_name"]].drop_duplicates()

    # momentum features for exciting-first (not critical in final week, but keep consistent)
    df = df.sort_values(["season", "celebrity_name", "week"])
    df["fan_share_prev"] = df.groupby(["season", "celebrity_name"])["fan_share"].shift(1)
    df["fan_share_prev"] = df["fan_share_prev"].fillna(df["fan_share"])
    df = df.sort_values(["season", "week", "celebrity_name"])

    schemes = {
        "A_fair_first": scheme_fair_first,
        "B_exciting_first": scheme_exciting_first,
        "C_compromise": scheme_compromise,
    }

    rows = []
    for season, fdf in finalists.groupby("season", sort=True):
        season = int(season)
        final_week = int(df.loc[df["season"] == season, "week"].max())
        dfw = df[(df["season"] == season) & (df["week"] == final_week)]
        dfw = dfw[dfw["celebrity_name"].isin(fdf["celebrity_name"])].copy()
        if len(dfw) == 0:
            continue

        for scheme_name, fn in schemes.items():
            score = fn(dfw)
            ranked = (
                dfw.assign(_score=score.values)
                .sort_values("_score", ascending=False)["celebrity_name"]
                .tolist()
            )
            rows.append(
                {
                    "scheme": scheme_name,
                    "season": season,
                    "week": final_week,
                    "finalist_count": int(len(ranked)),
                    "ranking": " > ".join(ranked),
                }
            )

    return pd.DataFrame(rows)


def plot_overall_metrics(metrics: Dict[str, SchemeMetrics], out_path: str) -> None:
    if plt is None:
        return
    schemes = list(metrics.keys())
    exact = [metrics[s].exact_match_rate for s in schemes]
    recall = [metrics[s].avg_elim_recall for s in schemes]
    upset = [metrics[s].upset_rate for s in schemes]
    margin = [metrics[s].avg_margin for s in schemes]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = list(range(len(schemes)))
    w = 0.2
    ax.bar([i - 1.5 * w for i in x], exact, width=w, label="Exact match")
    ax.bar([i - 0.5 * w for i in x], recall, width=w, label="Avg recall")
    ax.bar([i + 0.5 * w for i in x], upset, width=w, label="Upset rate")
    ax.bar([i + 1.5 * w for i in x], margin, width=w, label="Avg margin")
    ax.set_xticks(x)
    ax.set_xticklabels(schemes, rotation=15, ha="right")
    ax.set_title("Overall backtest metrics (all elimination weeks)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncols=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_margin_distribution(week_results: pd.DataFrame, out_path: str) -> None:
    if plt is None:
        return
    df = week_results.dropna(subset=["margin"]).copy()
    schemes = sorted(df["scheme"].unique().tolist())
    data = [df.loc[df["scheme"] == s, "margin"].values for s in schemes]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(data, tick_labels=schemes, showfliers=False)
    ax.set_title("Suspense proxy: margin distribution (lower = closer race)")
    ax.set_ylabel("margin (score[k] - score[k-1])")
    ax.grid(True, axis="y", alpha=0.25)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_season_exact_heatmap(week_results: pd.DataFrame, out_path: str) -> None:
    if plt is None:
        return
    pivot = (
        week_results.groupby(["season", "scheme"])["exact"]
        .mean()
        .reset_index()
        .pivot(index="season", columns="scheme", values="exact")
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("Exact-match rate by season (elimination weeks only)")
    ax.set_yticks(list(range(len(pivot.index))))
    ax.set_yticklabels([str(s) for s in pivot.index])
    ax.set_xticks(list(range(len(pivot.columns))))
    ax.set_xticklabels(pivot.columns, rotation=15, ha="right")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("exact match rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metrics_with_ci(ci_df: pd.DataFrame, out_path: str, title_suffix: str) -> None:
    """
    Plot point estimates with 95% CI error bars from a bootstrap CI table.
    Expected columns: scheme, metric, point, ci95_low, ci95_high
    """
    if plt is None or ci_df is None or len(ci_df) == 0:
        return

    metrics = [
        "exact_match_rate",
        "avg_elim_recall",
        "upset_rate",
        "avg_margin",
    ]
    metric_titles = {
        "exact_match_rate": "Exact match rate",
        "avg_elim_recall": "Avg elimination recall",
        "upset_rate": "Upset rate",
        "avg_margin": "Avg margin (suspense proxy)",
    }

    schemes = sorted(ci_df["scheme"].unique().tolist())
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    axes = axes.flatten()

    for ax, m in zip(axes, metrics):
        sub = ci_df[ci_df["metric"] == m].copy()
        sub = sub.set_index("scheme").reindex(schemes)
        y = sub["point"].values
        yerr_low = (sub["point"] - sub["ci95_low"]).values
        yerr_high = (sub["ci95_high"] - sub["point"]).values
        ax.errorbar(
            schemes,
            y,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            capsize=4,
            color="black",
            ecolor="#444444",
        )
        ax.set_title(metric_titles[m])
        ax.grid(True, axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle(f"Backtest metrics with 95% CI ({title_suffix})", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def metrics_table(week_results: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate by scheme.
    """
    g = week_results.groupby("scheme", as_index=False)
    out = g.agg(
        weeks_with_elim=("exact", "size"),
        exact_match_rate=("exact", "mean"),
        avg_elim_recall=("recall", "mean"),
        avg_margin=("margin", "mean"),
        upset_rate=("upset", "mean"),
        avg_elim_judge_percentile=("elim_judge_pct_mean", "mean"),
        avg_elim_fan_percentile=("elim_fan_pct_mean", "mean"),
    )
    return out


def metrics_by_season(week_results: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate by season and scheme (stability across seasons).
    """
    g = week_results.groupby(["season", "scheme"], as_index=False)
    out = g.agg(
        weeks_with_elim=("exact", "size"),
        exact_match_rate=("exact", "mean"),
        avg_elim_recall=("recall", "mean"),
        avg_margin=("margin", "mean"),
        upset_rate=("upset", "mean"),
        avg_elim_judge_percentile=("elim_judge_pct_mean", "mean"),
        avg_elim_fan_percentile=("elim_fan_pct_mean", "mean"),
    )
    return out.sort_values(["season", "scheme"])


def bootstrap_ci(
    week_results: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 7,
) -> pd.DataFrame:
    """
    Nonparametric bootstrap over elimination-weeks within each scheme.
    Returns mean + 95% CI for core metrics (robustness).
    """
    rnd = random.Random(seed)
    rows = []
    for scheme, sdf in week_results.groupby("scheme", sort=True):
        sdf = sdf.reset_index(drop=True)
        n = len(sdf)
        if n == 0:
            continue

        def stat(sample: pd.DataFrame) -> Dict[str, float]:
            return {
                "exact_match_rate": float(sample["exact"].mean()),
                "avg_elim_recall": float(sample["recall"].mean()),
                "upset_rate": float(sample["upset"].mean()),
                "avg_margin": float(sample["margin"].dropna().mean()),
                "avg_elim_judge_percentile": float(sample["elim_judge_pct_mean"].mean()),
                "avg_elim_fan_percentile": float(sample["elim_fan_pct_mean"].mean()),
            }

        boot_stats: Dict[str, List[float]] = {k: [] for k in stat(sdf).keys()}
        for _ in range(n_boot):
            idx = [rnd.randrange(n) for _ in range(n)]
            sample = sdf.iloc[idx]
            s = stat(sample)
            for k, v in s.items():
                boot_stats[k].append(v)

        # point estimate on full data
        point = stat(sdf)
        for k, vals in boot_stats.items():
            vals_sorted = sorted(vals)
            lo = vals_sorted[int(0.025 * n_boot)]
            hi = vals_sorted[int(0.975 * n_boot)]
            rows.append(
                {
                    "scheme": scheme,
                    "metric": k,
                    "point": point[k],
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_weeks": n,
                    "n_boot": n_boot,
                }
            )

    return pd.DataFrame(rows)


def bootstrap_ci_stratified_by_season(
    week_results: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 13,
) -> pd.DataFrame:
    """
    Stratified bootstrap that preserves season structure:
    for each scheme, within each season we resample elimination-weeks with replacement
    (keeping the same count per season), then aggregate.

    This avoids a few seasons dominating the resample due to random selection of weeks.
    """
    rnd = random.Random(seed)
    rows = []

    def stat(sample: pd.DataFrame) -> Dict[str, float]:
        return {
            "exact_match_rate": float(sample["exact"].mean()),
            "avg_elim_recall": float(sample["recall"].mean()),
            "upset_rate": float(sample["upset"].mean()),
            "avg_margin": float(sample["margin"].dropna().mean()),
            "avg_elim_judge_percentile": float(sample["elim_judge_pct_mean"].mean()),
            "avg_elim_fan_percentile": float(sample["elim_fan_pct_mean"].mean()),
        }

    for scheme, sdf in week_results.groupby("scheme", sort=True):
        sdf = sdf.reset_index(drop=True)
        if len(sdf) == 0:
            continue

        # Pre-split by season for stable resampling
        by_season = {int(s): g.reset_index(drop=True) for s, g in sdf.groupby("season", sort=True)}
        season_counts = {s: len(g) for s, g in by_season.items()}

        point = stat(sdf)
        boot_stats: Dict[str, List[float]] = {k: [] for k in point.keys()}

        for _ in range(n_boot):
            pieces = []
            for s, g in by_season.items():
                n = season_counts[s]
                if n <= 0:
                    continue
                idx = [rnd.randrange(n) for _ in range(n)]
                pieces.append(g.iloc[idx])
            sample = pd.concat(pieces, ignore_index=True) if pieces else sdf
            s = stat(sample)
            for k, v in s.items():
                boot_stats[k].append(v)

        for k, vals in boot_stats.items():
            vals_sorted = sorted(vals)
            lo = vals_sorted[int(0.025 * n_boot)]
            hi = vals_sorted[int(0.975 * n_boot)]
            rows.append(
                {
                    "scheme": scheme,
                    "metric": k,
                    "point": point[k],
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_weeks": int(len(sdf)),
                    "n_seasons": int(len(by_season)),
                    "n_boot": n_boot,
                    "bootstrap": "stratified_by_season",
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    est_path = "/Users/liuyubo/Desktop/cursor/Q4/fan_vote_estimates(1)_副本.csv"
    out_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_scheme_backtest_results.csv"
    processed_path = "/Users/liuyubo/Desktop/cursor/Q4/processed_data_with_weight.csv"
    finals_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_scheme_final_week_rankings.csv"
    by_season_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_scheme_metrics_by_season.csv"
    bootstrap_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_scheme_metrics_bootstrap_ci.csv"
    bootstrap_strat_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_scheme_metrics_bootstrap_ci_stratified.csv"
    plot_metrics_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_plot_overall_metrics.png"
    plot_margin_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_plot_margin_box.png"
    plot_season_heatmap_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_plot_season_exact_heatmap.png"
    plot_ci_strat_path = "/Users/liuyubo/Desktop/cursor/Q4/q4_plot_metrics_ci_stratified.png"

    week_results, metrics = backtest(est_path)
    week_results.to_csv(out_path, index=False)

    print("Wrote:", out_path)
    for k, m in metrics.items():
        print(
            k,
            {
                "weeks_with_elim": m.weeks_with_elim,
                "exact_match_rate": round(m.exact_match_rate, 4),
                "avg_elim_recall": round(m.avg_elim_recall, 4),
                "avg_margin": round(m.avg_margin, 6) if not math.isnan(m.avg_margin) else None,
                "upset_rate": round(m.upset_rate, 4),
                "avg_elim_judge_pct": round(m.avg_elim_judge_percentile, 4),
                "avg_elim_fan_pct": round(m.avg_elim_fan_percentile, 4),
            },
        )

    finals = final_week_rankings(est_path, processed_path)
    finals.to_csv(finals_path, index=False)
    print("Wrote:", finals_path)
    for s in [2, 4, 11, 27]:
        sub = finals[finals["season"] == s]
        if len(sub) == 0:
            continue
        print(f"Season {s} final-week ranking among real finalists:")
        print(sub[["scheme", "ranking"]].to_string(index=False))

    metrics_by_season(week_results).to_csv(by_season_path, index=False)
    print("Wrote:", by_season_path)

    bootstrap_ci(week_results, n_boot=2000, seed=7).to_csv(bootstrap_path, index=False)
    print("Wrote:", bootstrap_path)

    ci_strat = bootstrap_ci_stratified_by_season(week_results, n_boot=2000, seed=13)
    ci_strat.to_csv(bootstrap_strat_path, index=False)
    print("Wrote:", bootstrap_strat_path)

    if plt is None:
        print("matplotlib not available; skipped plots.")
        return

    plot_overall_metrics(metrics, plot_metrics_path)
    plot_margin_distribution(week_results, plot_margin_path)
    plot_season_exact_heatmap(week_results, plot_season_heatmap_path)
    plot_metrics_with_ci(ci_strat, plot_ci_strat_path, "stratified-by-season bootstrap")
    print("Wrote:", plot_metrics_path)
    print("Wrote:", plot_margin_path)
    print("Wrote:", plot_season_heatmap_path)
    print("Wrote:", plot_ci_strat_path)

    # Diagnostics: how often A vs C differ
    a = week_results[week_results["scheme"] == "A_fair_first"][
        ["season", "week", "predicted_eliminated", "actual_eliminated"]
    ].copy()
    c = week_results[week_results["scheme"] == "C_compromise"][
        ["season", "week", "predicted_eliminated", "actual_eliminated", "compromise_alpha"]
    ].copy()
    merged = a.merge(c, on=["season", "week"], suffixes=("_A", "_C"))
    merged["A_vs_C_same"] = merged["predicted_eliminated_A"] == merged["predicted_eliminated_C"]
    same_rate = float(merged["A_vs_C_same"].mean()) if len(merged) else float("nan")
    print(f"A vs C identical-week rate: {same_rate:.4f} (over {len(merged)} elimination weeks)")
    if len(merged):
        print(
            "Compromise alpha summary:",
            {
                "mean": round(float(merged["compromise_alpha"].mean()), 4),
                "std": round(float(merged["compromise_alpha"].std()), 4),
                "min": round(float(merged["compromise_alpha"].min()), 4),
                "max": round(float(merged["compromise_alpha"].max()), 4),
            },
        )


if __name__ == "__main__":
    main()


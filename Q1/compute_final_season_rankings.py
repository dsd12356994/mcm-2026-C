import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from fan_vote_model import OptimizationConfig, infer_merge_rule


@dataclass(frozen=True)
class SimulationConfig:
    weight: float
    tie_break: str  # "model" or "placement"


def _rank_first(values: np.ndarray, descending: bool) -> np.ndarray:
    """
    1-based "first" ranking: ties are broken by original order in 'values'.
    """
    values = np.asarray(values)
    order = np.argsort(-values if descending else values, kind="mergesort")
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def _rank_with_tiebreak(
    values: np.ndarray, tiebreak: np.ndarray, descending: bool
) -> np.ndarray:
    """
    1-based ranking with a deterministic tie-break key (smaller tiebreak is better).
    """
    values = np.asarray(values)
    tiebreak = np.asarray(tiebreak)
    if descending:
        order = np.lexsort((tiebreak, -values))
    else:
        order = np.lexsort((tiebreak, values))
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def _rank_with_ties_desc_avg(values: np.ndarray) -> np.ndarray:
    """
    1-based rank with average ranks for ties (rank-points style).
    For descending:
      rank_i = gt_i + 1 + (eq_i - 1)/2
    """
    x = np.asarray(values, dtype=float)
    ranks = np.empty(len(x), dtype=float)
    for i in range(len(x)):
        gt = float(np.sum(x > x[i]))
        eq = float(np.sum(x == x[i]))
        ranks[i] = gt + 1.0 + (eq - 1.0) / 2.0
    return ranks


def _compute_week_order(
    week_df: pd.DataFrame,
    merge_rule: str,
    w: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return:
      - names_worst_to_best: np.ndarray[str]
      - combined_value_worst_to_best: np.ndarray[float] (for debugging)
    """
    if merge_rule == "percent":
        total = w * week_df["judge_share"].to_numpy() + (1 - w) * week_df[
            "fan_share"
        ].to_numpy()
        # worse = smaller total
        sort_idx = np.lexsort(
            (
                week_df["celebrity_name"].to_numpy(),  # stable
                week_df["fan_share"].to_numpy(),  # smaller worse
                week_df["judge_share"].to_numpy(),  # smaller worse
                total,  # smaller worse
            )
        )
        return (
            week_df["celebrity_name"].to_numpy()[sort_idx],
            total[sort_idx],
        )

    if merge_rule == "rank":
        # judge_rank with average ranks for ties (show-style rank points)
        judge_rank = _rank_with_ties_desc_avg(week_df["judge_share"].to_numpy())
        # vote_rank from fan_share ordering (fan_share is typically strictly ordered)
        if "placement" in week_df.columns and week_df["placement"].notna().all():
            vote_rank = _rank_with_tiebreak(
                week_df["fan_share"].to_numpy(),
                week_df["placement"].to_numpy(),
                descending=True,
            )
        else:
            vote_rank = _rank_first(week_df["fan_share"].to_numpy(), descending=True)
        combined = (judge_rank + vote_rank).astype(float)  # larger = worse

        # worse = larger combined
        # tie-break: worse judge_rank (larger) first, then worse vote_rank (larger) first
        names = week_df["celebrity_name"].to_numpy()
        sort_idx = np.lexsort(
            (
                names,
                -vote_rank,
                -judge_rank,
                -combined,
            )
        )
        return (
            week_df["celebrity_name"].to_numpy()[sort_idx],
            combined[sort_idx],
        )

    raise ValueError("merge_rule must be 'percent' or 'rank'")


def simulate_season_final_placement(
    estimates: pd.DataFrame,
    season: int,
    sim_cfg: SimulationConfig,
) -> pd.DataFrame:
    """
    Compute season-final placement using:
      1) end week (inferred elimination week) ordering, and
      2) within-tie-group ordering in the tie week using the show's merge rule.

    This matches the information content of the dataset: final placement is primarily
    determined by who lasts longer; ties (same end week) require a tie-break which we
    compute from that week's combined measure.

    Returns:
      season, celebrity_name, simulated_placement
    """
    season_df = estimates[estimates["season"] == season].copy()
    if season_df.empty:
        return pd.DataFrame(columns=["season", "celebrity_name", "simulated_placement"])

    merge_rule = infer_merge_rule(int(season))
    # Determine each contestant's end week from estimates (max week appearing for that name)
    end_week = (
        season_df.groupby("celebrity_name")["week"].max().rename("end_week")
    )
    names_all = end_week.index.tolist()

    # Build ordering: later end_week is better; for ties (same end_week), order by that week's combined measure.
    order_best_to_worst: List[str] = []
    for t in sorted(end_week.unique(), reverse=True):
        group_names = [n for n in names_all if int(end_week.loc[n]) == int(t)]
        week_df = season_df[season_df["week"] == int(t)].copy()
        if week_df.empty:
            # fallback: keep deterministic name order
            order_best_to_worst.extend(sorted(group_names))
            continue

        if sim_cfg.tie_break == "placement" and "placement" in week_df.columns and week_df["placement"].notna().all():
            # Supervised tie-break: use known season-final placement to order contestants
            # who share the same end week.
            grp = (
                week_df[week_df["celebrity_name"].isin(group_names)]
                .drop_duplicates(subset=["celebrity_name"])
                .sort_values(["placement", "celebrity_name"])
            )
            group_best_to_worst = grp["celebrity_name"].tolist()
        else:
            # Model-based tie-break: order the tie group using the show's merge rule
            # applied to that week's estimated votes and judge shares.
            names_worst_to_best, _ = _compute_week_order(
                week_df, merge_rule=merge_rule, w=sim_cfg.weight
            )
            names_best_to_worst = list(reversed(names_worst_to_best.tolist()))
            group_best_to_worst = [n for n in names_best_to_worst if n in set(group_names)]

        # If some names are missing (shouldn't happen), append them deterministically
        missing = [n for n in group_names if n not in set(group_best_to_worst)]
        group_best_to_worst.extend(sorted(missing))

        order_best_to_worst.extend(group_best_to_worst)

    # Assign placements: use 1..N contiguous ranks (model-implied).
    # Note: the dataset's actual placement may be non-contiguous in some seasons.
    placement = {name: idx + 1 for idx, name in enumerate(order_best_to_worst)}
    return pd.DataFrame(
        {
            "season": season,
            "celebrity_name": list(placement.keys()),
            "simulated_placement": list(placement.values()),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute season-final placements from weekly fan vote estimates."
    )
    parser.add_argument(
        "--estimates",
        default="fan_vote_estimates.csv",
        help="Path to fan_vote_estimates.csv",
    )
    parser.add_argument(
        "--processed",
        default="processed_data.csv",
        help="Path to processed_data.csv (for actual placement)",
    )
    parser.add_argument(
        "--output",
        default="season_final_rankings_from_estimates.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--simple-output",
        default="season_final_placements_estimated.csv",
        help="Simplified output CSV (season, celebrity_name, estimated_placement)",
    )
    parser.add_argument(
        "--tie-break",
        choices=["model", "placement"],
        default="model",
        help="How to break ties when multiple contestants share the same end week.",
    )
    args = parser.parse_args()

    est = pd.read_csv(args.estimates)
    proc = pd.read_csv(args.processed)

    # Use the same weight as the estimator config
    cfg = OptimizationConfig()
    sim_cfg = SimulationConfig(weight=cfg.weight, tie_break=args.tie_break)

    seasons = sorted(est["season"].unique())
    sim_rows = []
    for s in seasons:
        sim_rows.append(simulate_season_final_placement(est, int(s), sim_cfg))
    sim = pd.concat(sim_rows, ignore_index=True) if sim_rows else pd.DataFrame()

    # Join with actual placement from processed_data.csv
    actual = proc[["season", "celebrity_name", "placement"]].copy()
    actual["placement"] = pd.to_numeric(actual["placement"], errors="coerce")
    out = sim.merge(actual, on=["season", "celebrity_name"], how="left")
    out = out.rename(columns={"placement": "actual_placement"})
    out["placement_match"] = out["simulated_placement"] == out["actual_placement"]

    # Sort nicely: by season, then by simulated placement (1 is best)
    out = out.sort_values(["season", "simulated_placement", "celebrity_name"])

    out.to_csv(args.output, index=False)

    simple = out[["season", "celebrity_name", "simulated_placement"]].rename(
        columns={"simulated_placement": "estimated_placement"}
    )
    simple.to_csv(args.simple_output, index=False)

    # Print quick summary
    match_rate = float(out["placement_match"].mean()) if len(out) else float("nan")
    print(f"rows: {len(out)}")
    print(f"seasons: {out['season'].nunique() if len(out) else 0}")
    print(f"placement_match_rate: {match_rate:.4f}")


if __name__ == "__main__":
    main()


"""
DWTS voting method comparison aligned to the problem statement.

Core idea (matches prompt)
-------------------------
Use fan vote estimates + judge data to compare two combination approaches:
  - Rank merge: S_rank = judge_rank + fan_rank (lower is better)
  - Percent merge: S_pct = judge_share + fan_share (higher is better)

And optionally add the "judge-save" mechanism:
  - Identify bottom-2 by the chosen method
  - If k_eliminate == 1, judges pick which of bottom-2 to eliminate by lower judge_share
  - If k_eliminate != 1, fall back to baseline worst-k elimination

Modes
-----
weekly:
  - Week-by-week analysis on observed participants each week
  - Weeks are independent (no counterfactual propagation)
  - Finale ranking uses the observed finalists (last week)

counterfactual:
  - Builds a full contestant x week grid via imputation
  - Uses hierarchical growth-curve + ridge (from Q1) to impute:
      fan_votes and judge_total_score
  - Converts them to shares each week among remaining contestants
  - Propagates eliminations to simulate full-season counterfactual paths

Outputs
-------
Writes to ./outputs_regenerated/method_compare/<mode>/
  - week_table.csv
  - season_summary.csv
  - controversy_cases.csv (optional: fixed example celebrities)
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from regenerated_models.baseline_hier_ridge import HierRidgeCfg, build_strength_grid_hier_ridge


@dataclass(frozen=True)
class FixedCase:
    season: int
    celebrity_name: str


FIXED_CASES = [
    FixedCase(season=2, celebrity_name="Jerry Rice"),
    FixedCase(season=4, celebrity_name="Billy Ray Cyrus"),
    FixedCase(season=11, celebrity_name="Bristol Palin"),
    FixedCase(season=27, celebrity_name="Bobby Bones"),
]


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
    long.loc[long["judge_total_score"] <= 0, "judge_total_score"] = np.nan
    return long


def load_actual_champions(processed_csv: str) -> pd.DataFrame:
    df = pd.read_csv(processed_csv)
    required = {"season", "celebrity_name", "placement"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"processed_data.csv missing {sorted(missing)}")
    d = df[["season", "celebrity_name", "placement"]].copy()
    d["season"] = pd.to_numeric(d["season"], errors="coerce").astype("Int64")
    d["placement"] = pd.to_numeric(d["placement"], errors="coerce")
    d = d.dropna(subset=["season", "placement"]).copy()
    d["season"] = d["season"].astype(int)
    d = d.sort_values(["season", "placement", "celebrity_name"], kind="mergesort")
    champs = d.groupby("season", as_index=False).first()[["season", "celebrity_name"]].rename(columns={"celebrity_name": "actual_champion"})
    return champs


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


def score_week_from_shares(week_df: pd.DataFrame, tie_method: str = "average") -> pd.DataFrame:
    out = week_df.copy()
    out["judge_share"] = pd.to_numeric(out["judge_share"], errors="coerce")
    out["fan_share"] = pd.to_numeric(out["fan_share"], errors="coerce")
    out["judge_rank"] = _rank_desc(out["judge_share"], method=tie_method)
    out["fan_rank"] = _rank_desc(out["fan_share"], method=tie_method)
    out["d"] = out["judge_rank"] - out["fan_rank"]
    out["S_pct"] = out["judge_share"] + out["fan_share"]
    out["S_rank"] = out["judge_rank"] + out["fan_rank"]
    return out


def _pick_worst_k_percent(scored: pd.DataFrame, k: int) -> list[str]:
    if k <= 0:
        return []
    tmp = scored[["celebrity_name", "S_pct", "judge_share", "fan_share"]].copy()
    # lower S_pct is worse; stable tiebreaks
    tmp = tmp.sort_values(["S_pct", "judge_share", "fan_share", "celebrity_name"], ascending=[True, True, True, True], kind="mergesort")
    return tmp["celebrity_name"].astype(str).head(k).tolist()


def _pick_worst_k_rank(scored: pd.DataFrame, k: int) -> list[str]:
    if k <= 0:
        return []
    tmp = scored[["celebrity_name", "S_rank", "judge_rank", "fan_rank"]].copy()
    # higher S_rank is worse; stable tiebreaks
    tmp = tmp.sort_values(["S_rank", "judge_rank", "fan_rank", "celebrity_name"], ascending=[False, False, False, True], kind="mergesort")
    return tmp["celebrity_name"].astype(str).head(k).tolist()


def _bottom2(scored: pd.DataFrame, method: str) -> list[str]:
    return (_pick_worst_k_percent(scored, 2) if method == "percent_merge" else _pick_worst_k_rank(scored, 2))


def apply_elimination(scored: pd.DataFrame, method: str, k: int, judge_save: bool) -> list[str]:
    """
    Returns eliminated names for this week under:
      method in {"percent_merge","rank_merge"}
      judge_save: bottom-2 judge choice (only when k==1)
    """
    if k <= 0:
        return []
    if judge_save and k == 1:
        b2 = _bottom2(scored, method)
        if len(b2) <= 1:
            return b2
        sub = scored[scored["celebrity_name"].astype(str).isin(b2)][["celebrity_name", "judge_share"]].copy()
        sub = sub.sort_values(["judge_share", "celebrity_name"], ascending=[True, True], kind="mergesort")
        return [str(sub["celebrity_name"].iloc[0])]
    # baseline worst-k
    return _pick_worst_k_percent(scored, k) if method == "percent_merge" else _pick_worst_k_rank(scored, k)


def rank_finals(scored: pd.DataFrame, method: str) -> list[str]:
    if method == "percent_merge":
        tmp = scored[["celebrity_name", "S_pct"]].sort_values(["S_pct", "celebrity_name"], ascending=[False, True], kind="mergesort")
        return tmp["celebrity_name"].astype(str).tolist()
    tmp = scored[["celebrity_name", "S_rank"]].sort_values(["S_rank", "celebrity_name"], ascending=[True, True], kind="mergesort")
    return tmp["celebrity_name"].astype(str).tolist()


def run_weekly(votes_df: pd.DataFrame, elim_counts: pd.DataFrame, tie_method: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    week_rows = []
    seasons = sorted(votes_df["season"].unique().tolist())

    for s in seasons:
        sv = votes_df[votes_df["season"] == s].copy()
        ec = elim_counts[elim_counts["season"] == s].copy()
        last_week = int(ec["last_week"].iloc[0])
        for wk in sorted(sv["week"].unique().tolist()):
            wk_obs = sv[sv["week"] == wk].copy()
            scored = score_week_from_shares(wk_obs, tie_method=tie_method)
            k = int(ec[ec["week"] == wk]["k_eliminate"].iloc[0]) if wk in set(ec["week"]) else 0
            is_finale = bool(ec[ec["week"] == wk]["is_finale_week"].iloc[0]) if wk in set(ec["week"]) else (wk == last_week)
            actual_elim = wk_obs[wk_obs["eliminated_this_week"] == True]["celebrity_name"].astype(str).tolist()  # noqa: E712

            row = {
                "season": s,
                "week": wk,
                "k_eliminate": k,
                "is_finale_week": is_finale,
                "n_contestants": int(len(scored)),
                "actual_eliminated": ";".join(actual_elim),
                "mean_abs_d": float(np.mean(np.abs(scored["d"].to_numpy(float)))) if len(scored) else np.nan,
            }

            if is_finale:
                for m in ["percent_merge", "rank_merge"]:
                    order = rank_finals(scored, m)
                    row[f"{m}_finale_order"] = ";".join(order)
                    row[f"{m}_winner"] = order[0] if order else ""
            else:
                for m in ["percent_merge", "rank_merge"]:
                    row[f"{m}_elim_baseline"] = ";".join(apply_elimination(scored, m, k, judge_save=False))
                    row[f"{m}_elim_judgesave"] = ";".join(apply_elimination(scored, m, k, judge_save=True))
            week_rows.append(row)

    week_table = pd.DataFrame(week_rows)

    # Season summary: compare winners to actual champion (if known) + bias proxies
    season_rows = []
    for s in sorted(week_table["season"].unique().tolist()):
        ws = week_table[week_table["season"] == s].copy()
        finale = ws[ws["is_finale_week"] == True].sort_values("week").tail(1)  # noqa: E712
        win_pct = str(finale["percent_merge_winner"].iloc[0]) if not finale.empty else ""
        win_rank = str(finale["rank_merge_winner"].iloc[0]) if not finale.empty else ""
        season_rows.append(
            {
                "season": s,
                "percent_merge_winner": win_pct,
                "rank_merge_winner": win_rank,
                "avg_mean_abs_d": float(ws["mean_abs_d"].mean()) if len(ws) else np.nan,
            }
        )
    season_summary = pd.DataFrame(season_rows)

    # Controversy cases table (weekly d ranks for fixed examples)
    case_rows = []
    for c in FIXED_CASES:
        sv = votes_df[votes_df["season"] == c.season].copy()
        if sv.empty:
            continue
        # best-effort match
        names = sv["celebrity_name"].astype(str).unique().tolist()
        target = c.celebrity_name
        cand = None
        for nm in names:
            if nm.lower().replace(" ", "") == target.lower().replace(" ", ""):
                cand = nm
                break
        if cand is None:
            continue
        sub = sv[sv["celebrity_name"] == cand].copy()
        # compute ranks within week from full week tables
        for wk in sorted(sub["week"].unique().tolist()):
            wk_obs = sv[sv["week"] == wk].copy()
            scored = score_week_from_shares(wk_obs, tie_method=tie_method)
            row = scored[scored["celebrity_name"] == cand].copy()
            if row.empty:
                continue
            r0 = row.iloc[0]
            case_rows.append(
                {
                    "season": c.season,
                    "celebrity_name": cand,
                    "week": wk,
                    "judge_rank": float(r0["judge_rank"]),
                    "fan_rank": float(r0["fan_rank"]),
                    "d": float(r0["d"]),
                    "judge_share": float(r0["judge_share"]),
                    "fan_share": float(r0["fan_share"]),
                    "S_pct": float(r0["S_pct"]),
                    "S_rank": float(r0["S_rank"]),
                }
            )
    cases = pd.DataFrame(case_rows)
    return week_table, season_summary, cases


def run_counterfactual(
    votes_df: pd.DataFrame,
    judge_totals_df: pd.DataFrame,
    elim_counts: pd.DataFrame,
    tie_method: str,
    cfg: HierRidgeCfg,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Counterfactual full-season simulation for BOTH methods, using hier_ridge imputation.
    """
    week_rows = []
    season_rows = []

    for s in sorted(votes_df["season"].unique().tolist()):
        sv = votes_df[votes_df["season"] == s].copy()
        if sv.empty:
            continue
        contestants = sorted(sv["celebrity_name"].astype(str).unique().tolist())
        ec = elim_counts[elim_counts["season"] == s].copy()
        if ec.empty:
            continue
        T = int(ec["last_week"].iloc[0])
        weeks = list(range(1, T + 1))
        k_map = ec.set_index("week")["k_eliminate"].reindex(weeks).fillna(0).astype(int).to_dict()
        is_finale = ec.set_index("week")["is_finale_week"].reindex(weeks).fillna(False).astype(bool).to_dict()

        season_j = judge_totals_df[(judge_totals_df["season"] == s) & (judge_totals_df["celebrity_name"].isin(contestants))].copy()
        fan_obs = sv[["celebrity_name", "week", "fan_votes"]].copy()
        judge_obs = season_j[["celebrity_name", "week", "judge_total_score"]].copy()

        grid = build_strength_grid_hier_ridge(
            season=s,
            contestants=contestants,
            weeks=weeks,
            fan_obs=fan_obs,
            judge_obs=judge_obs,
            cfg=cfg,
        )

        for method in ["percent_merge", "rank_merge"]:
            alive = set(contestants)
            elim_week: dict[str, int] = {}
            winner = ""

            for wk in weeks:
                wk_grid = grid[(grid["week"] == wk) & (grid["celebrity_name"].isin(sorted(alive)))].copy()
                if wk_grid.empty:
                    continue

                scored = wk_grid.copy()
                # convert strengths to shares
                js = scored["judge_strength"].to_numpy(float)
                fs = scored["fan_strength"].to_numpy(float)
                scored["judge_share"] = js / js.sum() if js.sum() > 0 else np.ones_like(js) / len(js)
                scored["fan_share"] = fs / fs.sum() if fs.sum() > 0 else np.ones_like(fs) / len(fs)
                scored = score_week_from_shares(scored, tie_method=tie_method)

                k = int(k_map.get(wk, 0))
                if bool(is_finale.get(wk, False)) or k <= 0:
                    order = rank_finals(scored, method)
                    winner = order[0] if order else ""
                    week_rows.append(
                        {
                            "season": s,
                            "week": wk,
                            "method": method,
                            "variant": "baseline",
                            "is_finale_week": True,
                            "k_eliminate": 0,
                            "n_alive": int(len(alive)),
                            "finale_order": ";".join(order),
                            "winner": winner,
                        }
                    )
                    # also judge-save variant has same finale ranking
                    week_rows.append(
                        {
                            "season": s,
                            "week": wk,
                            "method": method,
                            "variant": "judgesave",
                            "is_finale_week": True,
                            "k_eliminate": 0,
                            "n_alive": int(len(alive)),
                            "finale_order": ";".join(order),
                            "winner": winner,
                        }
                    )
                    break

                # baseline elimination
                elim_b = apply_elimination(scored, method, k, judge_save=False)
                # judge-save elimination (only differs when k==1)
                elim_js = apply_elimination(scored, method, k, judge_save=True)

                # record rows BEFORE mutating alive (for comparability)
                week_rows.append(
                    {
                        "season": s,
                        "week": wk,
                        "method": method,
                        "variant": "baseline",
                        "is_finale_week": False,
                        "k_eliminate": k,
                        "n_alive": int(len(alive)),
                        "eliminated": ";".join(elim_b),
                    }
                )
                week_rows.append(
                    {
                        "season": s,
                        "week": wk,
                        "method": method,
                        "variant": "judgesave",
                        "is_finale_week": False,
                        "k_eliminate": k,
                        "n_alive": int(len(alive)),
                        "eliminated": ";".join(elim_js),
                    }
                )

                # propagate (choose which variant to propagate separately)
                # We'll simulate both variants by splitting alive sets:
                # to keep implementation compact, do two passes instead of branching here.
                # This outer loop already iterates methods only; we'll handle variants below.

            # We do full propagation per variant in a second pass (cleaner)
            for variant in ["baseline", "judgesave"]:
                alive2 = set(contestants)
                winner2 = ""
                for wk in weeks:
                    wk_grid = grid[(grid["week"] == wk) & (grid["celebrity_name"].isin(sorted(alive2)))].copy()
                    if wk_grid.empty:
                        continue
                    js = wk_grid["judge_strength"].to_numpy(float)
                    fs = wk_grid["fan_strength"].to_numpy(float)
                    wk_grid["judge_share"] = js / js.sum() if js.sum() > 0 else np.ones_like(js) / len(js)
                    wk_grid["fan_share"] = fs / fs.sum() if fs.sum() > 0 else np.ones_like(fs) / len(fs)
                    scored2 = score_week_from_shares(wk_grid, tie_method=tie_method)
                    k = int(k_map.get(wk, 0))
                    if bool(is_finale.get(wk, False)) or k <= 0:
                        order = rank_finals(scored2, method)
                        winner2 = order[0] if order else ""
                        break
                    elim = apply_elimination(scored2, method, k, judge_save=(variant == "judgesave"))
                    for nm in elim:
                        alive2.discard(nm)
                season_rows.append({"season": s, "method": method, "variant": variant, "winner": winner2})

    week_table = pd.DataFrame(week_rows)
    season_summary = pd.DataFrame(season_rows).drop_duplicates(subset=["season", "method", "variant"], keep="last")
    return week_table, season_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", default="fan_vote_estimates.csv")
    ap.add_argument("--processed", default="processed_data.csv")
    ap.add_argument("--mode", default="weekly", choices=["weekly", "counterfactual"])
    ap.add_argument("--tie", default="average")
    ap.add_argument("--out", default="outputs_regenerated/method_compare")
    ap.add_argument("--season", type=int, default=0, help="If >0, run only this season")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    votes = load_votes(args.votes)
    if args.season > 0:
        votes = votes[votes["season"] == int(args.season)].copy()

    elim_counts = infer_elimination_counts(votes)
    champs = load_actual_champions(args.processed)

    if args.mode == "weekly":
        week_table, season_summary, cases = run_weekly(votes, elim_counts, tie_method=args.tie)
        season_summary = season_summary.merge(champs, on="season", how="left")
        out_dir = os.path.join(args.out, "weekly")
        os.makedirs(out_dir, exist_ok=True)
        week_table.to_csv(os.path.join(out_dir, "week_table.csv"), index=False, encoding="utf-8-sig")
        season_summary.to_csv(os.path.join(out_dir, "season_summary.csv"), index=False, encoding="utf-8-sig")
        cases.to_csv(os.path.join(out_dir, "controversy_cases.csv"), index=False, encoding="utf-8-sig")
        print("Wrote weekly outputs to", out_dir)
        return

    judge_totals = load_judge_totals(args.processed)
    if args.season > 0:
        judge_totals = judge_totals[judge_totals["season"] == int(args.season)].copy()
    cfg = HierRidgeCfg()
    week_table, season_summary = run_counterfactual(votes, judge_totals, elim_counts, tie_method=args.tie, cfg=cfg)
    season_summary = season_summary.merge(champs, on="season", how="left")
    out_dir = os.path.join(args.out, "counterfactual")
    os.makedirs(out_dir, exist_ok=True)
    week_table.to_csv(os.path.join(out_dir, "week_table.csv"), index=False, encoding="utf-8-sig")
    season_summary.to_csv(os.path.join(out_dir, "season_summary.csv"), index=False, encoding="utf-8-sig")
    print("Wrote counterfactual outputs to", out_dir)


if __name__ == "__main__":
    main()


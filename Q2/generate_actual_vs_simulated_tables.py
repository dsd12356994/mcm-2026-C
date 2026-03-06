import pandas as pd


def parse_list(s: str) -> list[str]:
    s = str(s).strip()
    if not s:
        return []
    return [x.strip() for x in s.split(";") if x.strip()]


def build_sim_final_ranks(week_sim: pd.DataFrame, season: int, method: str) -> pd.DataFrame:
    """
    Reconstruct simulated final ranks from week_simulation.csv.

    method: 'rank_merge' or 'percent_merge'
    Uses elimination week (earlier => worse) and within-week order from the list (first is worst).
    """
    if method not in {"rank_merge", "percent_merge"}:
        raise ValueError("method must be rank_merge or percent_merge")

    col = "sim_rank_eliminated" if method == "rank_merge" else "sim_percent_eliminated"
    d = week_sim[week_sim["season"] == season].copy()
    if d.empty:
        return pd.DataFrame(columns=["season", "celebrity_name", f"sim_{method}_final_rank"])

    last_week = int(d["week"].max())

    # contestants universe: all names ever appearing in actual or sim elimination lists
    names = set()
    for s in d["actual_eliminated"].tolist():
        names.update(parse_list(s))
    for s in d[col].tolist():
        names.update(parse_list(s))

    elim_week: dict[str, int] = {}
    within_idx: dict[str, int] = {}

    # Iterate weeks in ascending order; elimination list order is worst->less-worst
    for r in d.sort_values("week").itertuples():
        wk = int(r.week)
        if bool(r.is_finale_week):
            continue
        eliminated = parse_list(getattr(r, col))
        for idx, name in enumerate(eliminated):
            if name not in elim_week:
                elim_week[name] = wk
                within_idx[name] = idx

    # finalists (never eliminated before finale)
    for name in names:
        if name not in elim_week:
            elim_week[name] = last_week
            within_idx[name] = 10**9

    recs = []
    for name in sorted(names):
        recs.append({"season": season, "celebrity_name": name, "elim_week": elim_week[name], "within": within_idx[name]})

    fr = pd.DataFrame(recs)
    # best first: later elimination is better; within same week, higher within index is better
    fr = fr.sort_values(["elim_week", "within", "celebrity_name"], ascending=[False, False, True], kind="mergesort")
    fr[f"sim_{method}_final_rank"] = range(1, len(fr) + 1)
    return fr.drop(columns=["elim_week", "within"])


def main() -> None:
    out_dir = "c:/Users/User/Desktop/question2/outputs_q1_growth"
    week_sim = pd.read_csv(f"{out_dir}/week_simulation.csv")
    processed = pd.read_csv("c:/Users/User/Desktop/question2/processed_data.csv")

    # Actual placement table
    actual = processed[["season", "celebrity_name", "placement", "results", "elimination_week"]].copy()
    actual["season"] = pd.to_numeric(actual["season"], errors="coerce").astype("Int64")
    actual["celebrity_name"] = actual["celebrity_name"].astype(str)
    actual["actual_placement"] = pd.to_numeric(actual["placement"], errors="coerce")
    actual["actual_results"] = actual["results"].astype(str)
    actual["actual_elimination_week"] = pd.to_numeric(actual["elimination_week"], errors="coerce")
    actual = actual.drop(columns=["placement", "results", "elimination_week"]).dropna(subset=["season"]).copy()
    actual["season"] = actual["season"].astype(int)

    seasons = sorted(week_sim["season"].unique().tolist())
    sim_rank_all = []
    sim_pct_all = []
    for s in seasons:
        sim_rank_all.append(build_sim_final_ranks(week_sim, s, "rank_merge"))
        sim_pct_all.append(build_sim_final_ranks(week_sim, s, "percent_merge"))
    sim_rank = pd.concat(sim_rank_all, ignore_index=True)
    sim_pct = pd.concat(sim_pct_all, ignore_index=True)

    wide = actual.merge(sim_rank, on=["season", "celebrity_name"], how="left").merge(sim_pct, on=["season", "celebrity_name"], how="left")
    wide.to_csv(f"{out_dir}/contestant_results_actual_vs_simulated.csv", index=False, encoding="utf-8-sig")

    # Long table for plotting both methods in one chart
    plot_rank = wide[["season", "celebrity_name", "actual_placement", "sim_rank_merge_final_rank"]].copy()
    plot_rank = plot_rank.rename(columns={"sim_rank_merge_final_rank": "simulated_final_rank"})
    plot_rank["method"] = "rank_merge"
    plot_pct = wide[["season", "celebrity_name", "actual_placement", "sim_percent_merge_final_rank"]].copy()
    plot_pct = plot_pct.rename(columns={"sim_percent_merge_final_rank": "simulated_final_rank"})
    plot_pct["method"] = "percent_merge"
    plot = pd.concat([plot_rank, plot_pct], ignore_index=True)
    plot.to_csv(f"{out_dir}/plot_actual_vs_simulated_final_rank.csv", index=False, encoding="utf-8-sig")

    # Season-level summary merged with actual champion
    actual_champ = (
        wide.dropna(subset=["actual_placement"])
        .sort_values(["season", "actual_placement", "celebrity_name"], kind="mergesort")
        .groupby("season", as_index=False)
        .first()[["season", "celebrity_name"]]
        .rename(columns={"celebrity_name": "actual_champion"})
    )
    sim_champ = []
    for s in seasons:
        wr = sim_rank[sim_rank["season"] == s].copy()
        wp = sim_pct[sim_pct["season"] == s].copy()
        champ_r = str(wr.sort_values("sim_rank_merge_final_rank")["celebrity_name"].iloc[0]) if len(wr) else ""
        champ_p = str(wp.sort_values("sim_percent_merge_final_rank")["celebrity_name"].iloc[0]) if len(wp) else ""
        sim_champ.append({"season": s, "sim_rank_merge_champion": champ_r, "sim_percent_merge_champion": champ_p})
    sim_champ = pd.DataFrame(sim_champ)
    season_tbl = sim_champ.merge(actual_champ, on="season", how="left")
    season_tbl["champion_different_rank_vs_pct"] = season_tbl["sim_rank_merge_champion"] != season_tbl["sim_percent_merge_champion"]
    season_tbl.to_csv(f"{out_dir}/season_results_actual_vs_simulated.csv", index=False, encoding="utf-8-sig")

    print(
        "Wrote:\n- contestant_results_actual_vs_simulated.csv\n- plot_actual_vs_simulated_final_rank.csv\n- season_results_actual_vs_simulated.csv"
    )


if __name__ == "__main__":
    main()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main() -> None:
    df = pd.read_csv("fan_vote_estimates.csv")

    # 1) 每周 fan_share 分布（箱线图）
    week_stats = (
        df.groupby(["season", "week"])["fan_share"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    week_stats["season_week"] = (
        week_stats["season"].astype(str) + "-W" + week_stats["week"].astype(str)
    )

    plt.figure(figsize=(14, 5))
    plt.plot(week_stats["mean"].values, label="mean")
    plt.fill_between(
        np.arange(len(week_stats)),
        (week_stats["mean"] - week_stats["std"]).values,
        (week_stats["mean"] + week_stats["std"]).values,
        alpha=0.2,
        label="mean ± std",
    )
    plt.title("Weekly fan_share mean and variability")
    plt.xlabel("Week index (sorted by season/week)")
    plt.ylabel("fan_share")
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_week_mean_std.png", dpi=150)
    plt.close()

    # 2) 一致性分布
    plt.figure(figsize=(6, 4))
    plt.hist(df["consistency"].values, bins=30, color="#4C78A8", alpha=0.8)
    plt.title("Consistency distribution")
    plt.xlabel("consistency")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig("chart_consistency_hist.png", dpi=150)
    plt.close()

    # 3) 典型赛季：选一个选手数最多的赛季画 Top5 选手随周变化
    season_counts = df.groupby("season")["celebrity_name"].nunique()
    top_season = season_counts.sort_values(ascending=False).index[0]
    season_df = df[df["season"] == top_season]
    top_names = (
        season_df.groupby("celebrity_name")["fan_share"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
        .index
    )

    plt.figure(figsize=(10, 5))
    for name in top_names:
        g = season_df[season_df["celebrity_name"] == name].sort_values("week")
        plt.plot(g["week"], g["fan_share"], marker="o", label=name)
    plt.title(f"Season {top_season}: Top 5 contestants fan_share over weeks")
    plt.xlabel("week")
    plt.ylabel("fan_share")
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_top5_trend.png", dpi=150)
    plt.close()

    # 4) 每周淘汰人数柱状图
    elim_counts = df[df["eliminated_this_week"]].groupby(["season", "week"]).size()
    plt.figure(figsize=(12, 4))
    plt.plot(elim_counts.values, color="#F58518")
    plt.title("Eliminations per week (sorted by season/week)")
    plt.xlabel("Week index")
    plt.ylabel("Eliminations")
    plt.tight_layout()
    plt.savefig("chart_elim_counts.png", dpi=150)
    plt.close()

    # 5) 选手级确定性 certainty 分布（逐行）
    if "certainty" in df.columns:
        plt.figure(figsize=(6, 4))
        vals = df["certainty"].dropna().values
        plt.hist(vals, bins=30, color="#54A24B", alpha=0.85)
        plt.title("Row-level certainty distribution")
        plt.xlabel("certainty (per contestant-week)")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig("chart_certainty_hist.png", dpi=150)
        plt.close()

    # 6) 周级确定性 week_certainty 分布与趋势
    if "week_certainty" in df.columns:
        week_cert = (
            df.groupby(["season", "week"])["week_certainty"].first().dropna()
        )
        plt.figure(figsize=(6, 4))
        plt.hist(week_cert.values, bins=30, color="#B279A2", alpha=0.85)
        plt.title("Week-level certainty distribution")
        plt.xlabel("week_certainty (boundary clarity)")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig("chart_week_certainty_hist.png", dpi=150)
        plt.close()

        plt.figure(figsize=(12, 4))
        plt.plot(week_cert.values, color="#B279A2")
        plt.title("Week-level certainty over time (sorted by season/week)")
        plt.xlabel("Week index")
        plt.ylabel("week_certainty")
        plt.tight_layout()
        plt.savefig("chart_week_certainty_trend.png", dpi=150)
        plt.close()

    # 7) 严格淘汰一致性 exact_elim_match（按周）
    if "exact_elim_match" in df.columns:
        exact = df.groupby(["season", "week"])["exact_elim_match"].first()
        rate = float(exact.mean()) if len(exact) else float("nan")

        plt.figure(figsize=(12, 2.8))
        plt.plot(exact.astype(int).values, color="#4C78A8")
        plt.ylim(-0.05, 1.05)
        plt.title(f"Exact elimination match by week (mean={rate:.4f})")
        plt.xlabel("Week index")
        plt.ylabel("exact_elim_match")
        plt.tight_layout()
        plt.savefig("chart_exact_elim_match.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()

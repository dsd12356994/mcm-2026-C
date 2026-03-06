import pandas as pd
import numpy as np


def main() -> None:
    path = "fan_vote_estimates.csv"
    df = pd.read_csv(path)

    summary = {
        "rows": len(df),
        "seasons": df["season"].nunique(),
        "weeks": df[["season", "week"]].drop_duplicates().shape[0],
        "celebs": df["celebrity_name"].nunique(),
        "avg_consistency": df["consistency"].mean(),
        "avg_certainty": df["certainty"].mean(),
        "avg_week_certainty": df["week_certainty"].mean()
        if "week_certainty" in df.columns
        else float("nan"),
        "avg_fan_share": df["fan_share"].mean(),
    }

    week_std = (
        df.groupby(["season", "week"])["fan_share"]
        .std()
        .sort_values(ascending=False)
        .head(5)
    )

    sm = []
    for (season, name), g in df.groupby(["season", "celebrity_name"]):
        g = g.sort_values("week")
        if len(g) > 1:
            sm.append(
                (season, name, float(np.mean(np.abs(np.diff(g["fan_share"].values)))))
            )

    sm_df = (
        pd.DataFrame(sm, columns=["season", "celebrity_name", "avg_abs_change"])
        .sort_values("avg_abs_change", ascending=False)
        .head(5)
    )

    elim = df[df["eliminated_this_week"]]
    non_elim = df[~df["eliminated_this_week"]]

    report = []
    report.append("# 观众投票估计结果报告")
    report.append("")
    report.append("## 数据概览")
    report.append(f"- 行数: {summary['rows']}")
    report.append(f"- 赛季数: {summary['seasons']}")
    report.append(f"- 周次: {summary['weeks']}")
    report.append(f"- 选手数: {summary['celebs']}")
    report.append("")
    report.append("## 关键指标")
    report.append(f"- 平均一致性: {summary['avg_consistency']:.4f}")
    report.append(f"- 平均确定性(逐行/选手级): {summary['avg_certainty']:.4f}")
    if not np.isnan(summary["avg_week_certainty"]):
        report.append(f"- 平均确定性(逐周/边界级): {summary['avg_week_certainty']:.4f}")
    report.append(f"- 平均观众份额: {summary['avg_fan_share']:.4f}")
    report.append(f"- 淘汰样本数: {len(elim)}")
    report.append(f"- 未淘汰样本数: {len(non_elim)}")
    report.append("")
    report.append("## 周次内投票分散度（Top 5）")
    report.append("")
    report.append("season,week,fan_share_std")
    for (season, week), val in week_std.items():
        report.append(f"{season},{week},{val:.4f}")
    report.append("")
    report.append("## 跨周波动最大选手（Top 5）")
    report.append("")
    report.append("season,celebrity_name,avg_abs_change")
    for _, row in sm_df.iterrows():
        report.append(f"{int(row['season'])},{row['celebrity_name']},{row['avg_abs_change']:.4f}")
    report.append("")
    report.append("## 说明")
    report.append("- 一致性衡量淘汰约束满足比例")
    report.append("- 确定性来自当前实现的优化解（如需后验方差请用 bayesian 方法）")
    report.append("- 周次内分散度越大表示该周选手投票份额差异更明显")
    report.append("- 跨周波动为选手周际 fan_share 平均绝对变化")

    with open("fan_vote_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report))


if __name__ == "__main__":
    main()

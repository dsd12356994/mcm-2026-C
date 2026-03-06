import pandas as pd


def main() -> None:
    df = pd.read_csv("fan_vote_estimates.csv")

    cons = df["consistency"]
    cert = df["certainty"]
    week_cert = df["week_certainty"] if "week_certainty" in df.columns else None

    lines = []
    lines.append("一致性与可信度检验")
    lines.append("")
    lines.append(f"样本行数: {len(df)}")
    lines.append(f"赛季数: {df['season'].nunique()}")
    lines.append(f"周次数: {df[['season', 'week']].drop_duplicates().shape[0]}")
    lines.append("")
    lines.append("一致性(consistency):")
    lines.append(f"  均值: {cons.mean():.4f}")
    lines.append(f"  中位数: {cons.median():.4f}")
    lines.append(f"  最小/最大: {cons.min():.4f} / {cons.max():.4f}")
    lines.append(f"  10%/90%分位: {cons.quantile(0.1):.4f} / {cons.quantile(0.9):.4f}")
    lines.append("")
    lines.append("可信度(certainty):")
    lines.append("  逐行/选手级 certainty:")
    lines.append(f"    均值: {cert.mean():.4f}")
    lines.append(f"    中位数: {cert.median():.4f}")
    lines.append(f"    最小/最大: {cert.min():.4f} / {cert.max():.4f}")
    lines.append(f"    10%/90%分位: {cert.quantile(0.1):.4f} / {cert.quantile(0.9):.4f}")
    if week_cert is not None:
        lines.append("  逐周/边界级 week_certainty:")
        lines.append(f"    均值: {week_cert.mean():.4f}")
        lines.append(f"    中位数: {week_cert.median():.4f}")
        lines.append(f"    最小/最大: {week_cert.min():.4f} / {week_cert.max():.4f}")
        lines.append(
            f"    10%/90%分位: {week_cert.quantile(0.1):.4f} / {week_cert.quantile(0.9):.4f}"
        )
    lines.append("")

    elim = df[df["eliminated_this_week"]]
    non = df[~df["eliminated_this_week"]]
    lines.append("分组对比:")
    lines.append(
        "  淘汰样本数: "
        f"{len(elim)}; 一致性均值: {elim['consistency'].mean():.4f}; "
        f"可信度(选手级)均值: {elim['certainty'].mean():.4f}"
    )
    lines.append(
        "  未淘汰样本数: "
        f"{len(non)}; 一致性均值: {non['consistency'].mean():.4f}; "
        f"可信度(选手级)均值: {non['certainty'].mean():.4f}"
    )

    with open("consistency_certainty_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Avoid console encoding issues on Windows PowerShell


if __name__ == "__main__":
    main()

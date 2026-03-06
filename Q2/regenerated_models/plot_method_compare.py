"""
Generate figures and a LaTeX table for method comparison outputs.

Inputs (produced by regenerated_models.dwts_method_comparison + evaluate_methods_mcdm):
  - outputs_regenerated/method_compare/weekly/week_table.csv
  - outputs_regenerated/method_compare/weekly/season_summary.csv
  - outputs_regenerated/method_compare/weekly/controversy_cases.csv
  - outputs_regenerated/method_compare/evaluation/method_rank_topsis_entropy.csv

Outputs:
  - outputs_regenerated/method_compare/figures/*.png
  - outputs_regenerated/method_compare/evaluation/method_rank_topsis_entropy.tex
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _escape_tex(s: str) -> str:
    return str(s).replace("_", "\\_")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = os.path.join("outputs_regenerated", "method_compare")
    weekly_dir = os.path.join(base, "weekly")
    eval_dir = os.path.join(base, "evaluation")
    fig_dir = os.path.join(base, "figures")
    _ensure_dir(fig_dir)

    week = pd.read_csv(os.path.join(weekly_dir, "week_table.csv"), encoding="utf-8-sig")
    season = pd.read_csv(os.path.join(weekly_dir, "season_summary.csv"), encoding="utf-8-sig")
    mcdm = pd.read_csv(os.path.join(eval_dir, "method_rank_topsis_entropy.csv"), encoding="utf-8-sig")

    # 1) Champion accuracy
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(mcdm["method"], mcdm["champion_accuracy"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Champion accuracy")
    ax.set_title("Champion accuracy by method variant (weekly observed)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "champion_accuracy_by_method.png"), dpi=220)
    plt.close(fig)

    # 2) Elimination match rate
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(mcdm["method"], mcdm["elim_match_rate"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Elimination match rate")
    ax.set_title("Weekly elimination match vs actual (non-finale weeks)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "elim_match_rate_by_method.png"), dpi=220)
    plt.close(fig)

    # 3) Disagreement proxy
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(mcdm["method"], mcdm["controversy_elim_abs_d"])
    ax.set_ylabel("Mean |d| (proxy)")
    ax.set_title("Disagreement proxy (lower is better)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "disagreement_proxy_by_method.png"), dpi=220)
    plt.close(fig)

    # 4) Judge-save change rate (how often judge-save differs from baseline in weekly table)
    non = week[week["is_finale_week"] == False].copy()  # noqa: E712
    for m in ["percent_merge", "rank_merge"]:
        non[f"{m}_changed"] = (non[f"{m}_elim_baseline"].fillna("") != non[f"{m}_elim_judgesave"].fillna("")).astype(int)
    chg = pd.DataFrame(
        {
            "method": ["percent_merge", "rank_merge"],
            "judge_save_change_rate": [float(non["percent_merge_changed"].mean()), float(non["rank_merge_changed"].mean())],
        }
    )
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(chg["method"], chg["judge_save_change_rate"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Change rate")
    ax.set_title("Judge-save changes elimination (k=1 weeks)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "judgesave_change_rate.png"), dpi=220)
    plt.close(fig)

    # 5) Controversy cases time series (if file exists and non-empty)
    cases_path = os.path.join(weekly_dir, "controversy_cases.csv")
    if os.path.exists(cases_path):
        cases = pd.read_csv(cases_path, encoding="utf-8-sig")
        if not cases.empty:
            cases = cases.sort_values(["season", "week"], kind="mergesort")
            uniq = cases[["season", "celebrity_name"]].drop_duplicates().to_records(index=False)
            n = len(uniq)
            ncols = 2
            nrows = (n + 1) // 2
            fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.2 * nrows), squeeze=False)
            for idx, (s, name) in enumerate(uniq):
                ax = axes[idx // ncols][idx % ncols]
                sub = cases[(cases["season"] == s) & (cases["celebrity_name"] == name)]
                ax.plot(sub["week"], sub["d"], marker="o")
                ax.axhline(0, color="k", linewidth=0.8, alpha=0.5)
                ax.set_title(f"S{s} {name}")
                ax.set_xlabel("Week")
                ax.set_ylabel("d = judge_rank - fan_rank")
            for j in range(n, nrows * ncols):
                axes[j // ncols][j % ncols].axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, "controversy_d_timeseries.png"), dpi=220)
            plt.close(fig)

    # 6) Write LaTeX table from MCDM ranking
    tex_path = os.path.join(eval_dir, "method_rank_topsis_entropy.tex")
    lines: list[str] = []
    lines.append("\\begin{table}[htbp]\n\\centering\n")
    lines.append("\\caption{MCDM (TOPSIS + entropy weights) ranking of method variants (weekly observed).}\n")
    lines.append("\\label{tab:mcdm_rank}\n")
    lines.append("\\begin{tabular}{lrrrr}\n\\toprule\n")
    lines.append("Method & ChampAcc & ElimMatch & DisagreeProxy & TOPSIS \\\\\n\\midrule\n")
    for r in mcdm.itertuples(index=False):
        lines.append(
            f"{_escape_tex(r.method)} & {float(r.champion_accuracy):.3f} & {float(r.elim_match_rate):.3f} & "
            f"{float(r.controversy_elim_abs_d):.3f} & {float(r.mcdm_score):.3f} \\\\\n"
        )
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))

    print("Wrote figures to:", fig_dir)
    print("Wrote LaTeX table:", tex_path)


if __name__ == "__main__":
    main()


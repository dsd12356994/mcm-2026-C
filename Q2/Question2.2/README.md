## Question 2.2 — 4-person controversial case analysis

Run:

```bash
python Question2.2/q2_controversial_case_analysis.py
```

Inputs (from project root):
- `fan_vote_estimates.csv` (uses `judge_share`, `fan_share`, `fan_votes`, `eliminated_this_week`)
- `processed_data.csv` (uses `week*_total_score` to build `judge_total_score` for the growth-curve simulation)

Outputs (generated under `Question2.2/outputs_q2_2/`):

### (A) 固定样本“争议性刻画”（删减版）
- `A_weekly_disagreement_s*_*.csv`: per-week `judge_rank`, `fan_rank`, `d = judge_rank - fan_rank`
- `A_disagreement_summary.csv`: per-player `Ti_weeks_observed`, `mean_abs_d`, `max_abs_d`

### (B) 两种投票结合方式下的命运重建（路径 + 关键轮次）
- `B_path_percent_merge_*.csv`: per-week path under Percent-merge \(S^{(pct)} = J + F\) (higher better)
- `B_path_rank_merge_*.csv`: per-week path under Rank-merge \(S^{(rank)} = r^{(J)} + r^{(F)}\) (lower better)
- Each path CSV includes weekly `in_bottom2` and `eliminated_this_week` (via inferred weekly \(k\)).
- `B_critical_weeks.csv`: weeks where the player’s `in_bottom2` or `eliminated_this_week` differs between the two methods.

### (C) 加“评委从末两位选择淘汰”规则后的影响评估
- `C_path_*_judgesave_*.csv`: same per-week path, but with judge-save enabled.
- `B_C_outcome_summary.csv`: final-rank comparison for baseline vs. judge-save, under both methods.

Assumption for judge-save:
- Only applied when weekly elimination count \(k=1\). For \(k\neq 1\), falls back to the standard “worst-k” elimination rule.


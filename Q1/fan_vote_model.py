from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import cvxpy as cp
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "cvxpy is required. Install with: pip install cvxpy"
    ) from exc


V0_DEFAULT = 1_000_000


def infer_merge_rule(season: int) -> str:
    """
    推断节目“合并规则”：
    - rank: 排名合并法，总排名得分 = 评委排名 + 观众排名，得分越低排名越高
      用于：第1、2季及第28季-第34季
    - percent: 百分比合并法，综合百分比 = 评委百分比 + 观众百分比，百分比越高排名越高
      用于：第3季-第27季
    """
    if season in {1, 2} or (28 <= season <= 34):
        return "rank"
    return "percent"


def _rank_with_ties_desc_avg(values: np.ndarray) -> np.ndarray:
    """
    1-based rank with *average* ranks for ties (common in "rank points" systems).

    For descending ranking (higher is better), let:
      gt_i = #{j: x_j > x_i}
      eq_i = #{j: x_j = x_i}
    Then the tied group occupies positions [gt_i+1, gt_i+eq_i], whose average is:
      rank_i = gt_i + 1 + (eq_i - 1)/2
    """
    x = np.asarray(values, dtype=float)
    ranks = np.empty(len(x), dtype=float)
    for i in range(len(x)):
        gt = float(np.sum(x > x[i]))
        eq = float(np.sum(x == x[i]))
        ranks[i] = gt + 1.0 + (eq - 1.0) / 2.0
    return ranks


def _greedy_assign_ranks_with_upper_bounds(
    upper_bounds: np.ndarray, available_ranks: List[int]
) -> Optional[np.ndarray]:
    """
    Given per-item upper bounds (inclusive) and a set of available integer ranks,
    greedily assign a distinct rank to each item such that rank <= upper_bound.

    This is feasible iff at each step we can pick an available rank <= bound.
    We use "largest available <= bound" to preserve small ranks for tighter items.
    """
    import bisect

    ub = np.asarray(upper_bounds, dtype=int)
    order = np.argsort(ub)  # tightest first
    ranks_sorted = sorted(available_ranks)
    out = np.full(len(ub), -1, dtype=int)

    for idx in order:
        b = int(ub[idx])
        # rightmost position with rank <= b
        pos = bisect.bisect_right(ranks_sorted, b) - 1
        if pos < 0:
            return None
        out[idx] = ranks_sorted.pop(pos)
    return out


def construct_votes_for_rank_merge(
    week_data: pd.DataFrame, config: OptimizationConfig
) -> np.ndarray:
    """
    Deterministically construct a vote share vector v for "rank merge" seasons.

    Goal (week-level): every eliminated contestant must be among the worst-k
    by combined score (judge_rank + vote_rank). We construct vote ranks so that
    ALL eliminated contestants are worse-or-tied than ALL non-eliminated contestants.

    This avoids random sampling and makes the elimination outcome guaranteed
    (under the rank-merge rule) for that week.
    """
    n = len(week_data)
    # Use tie-aware judge ranks (real shows typically assign the same rank points for tied judge scores).
    judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)
    elim_idx = np.where(elim_mask)[0].tolist()
    non_idx = np.where(~elim_mask)[0].tolist()
    k = len(elim_idx)

    # Trivial weeks (no elimination marker)
    # If everyone is marked as ending this week (k==n), we still need to
    # distinguish final placements; do NOT return uniform in that case.
    if k == 0:
        v = np.full(n, 1.0 / n, dtype=float)
        v = np.maximum(v, config.min_vote)
        return v / v.sum()

    vote_rank = np.full(n, -1, dtype=int)

    # Case A: no boundary (k==n). This includes the final week where multiple
    # contestants share the same end week and placement must distinguish them.
    if k == n:
        if config.enforce_placement_order and "placement" in week_data.columns:
            placement = week_data["placement"].to_numpy()
            if np.isfinite(placement).all():
                # For final/tie-group ordering we use vote strength directly; therefore the
                # simplest and most stable construction is: better placement -> better vote rank.
                order = np.argsort(placement, kind="mergesort")  # best first
                vote_rank[order] = np.arange(1, n + 1)
            else:
                order = np.argsort(judge_rank, kind="mergesort")
                vote_rank[order] = np.arange(1, n + 1)
        else:
            order = np.argsort(judge_rank, kind="mergesort")
            vote_rank[order] = np.arange(1, n + 1)

    # Case B: real elimination boundary (0<k<n). Guarantee elimination first using the
    # proven feasible construction, then (optionally) order within the eliminated group
    # by placement if multiple are eliminated in the same week (k>1).
    else:
        # Step 1: assign the largest k vote ranks to eliminated contestants,
        # maximizing the minimum eliminated combined score (best judge gets worst vote rank).
        elim_ranks_available = list(range(n - k + 1, n + 1))  # largest ranks
        if config.enforce_placement_order and "placement" in week_data.columns:
            placement = week_data["placement"].to_numpy()
            if np.isfinite(placement).all():
                # Within eliminated block, better placement should get better vote rank
                # (smaller rank -> larger vote share), but everyone still stays in the worst-k ranks.
                elim_by_place_best_first = sorted(elim_idx, key=lambda i: placement[i])
                for idx, r in zip(elim_by_place_best_first, sorted(elim_ranks_available)):
                    vote_rank[idx] = int(r)
            else:
                elim_order = sorted(elim_idx, key=lambda i: judge_rank[i])  # best judge first
                for i, r in zip(elim_order, sorted(elim_ranks_available, reverse=True)):
                    vote_rank[i] = int(r)
        else:
            elim_order = sorted(elim_idx, key=lambda i: judge_rank[i])  # best judge first
            for i, r in zip(elim_order, sorted(elim_ranks_available, reverse=True)):
                vote_rank[i] = int(r)

        min_elim_combined = min(judge_rank[i] + vote_rank[i] for i in elim_idx)

        # Step 2: assign remaining ranks to non-eliminated so they do not exceed the
        # "best eliminated" combined score (tie allowed).
        non_ranks_available = list(range(1, n - k + 1))
        upper_bounds = []
        for j in non_idx:
            ub = min(n - k, int(np.floor(min_elim_combined - judge_rank[j])))
            upper_bounds.append(ub)
        upper_bounds_arr = np.asarray(upper_bounds, dtype=int)

        non_assigned = _greedy_assign_ranks_with_upper_bounds(
            upper_bounds_arr, non_ranks_available
        )
        if non_assigned is None:
            base = (n - judge_rank + 1).astype(float)
            v = base / base.sum()
            v = np.maximum(v, config.min_vote)
            return v / v.sum()

        for j, r in zip(non_idx, non_assigned.tolist()):
            vote_rank[j] = int(r)

        # No further placement constraints needed here: when multiple contestants are eliminated
        # in the same week, we use their vote share (fan_share) as the tie-break for final placement.

    # 3) Convert vote ranks -> vote shares with strict ordering (higher share = better rank).
    # Use a mild linear scale to avoid over-peaked distributions.
    strength = (n - vote_rank + 1).astype(float)
    v = strength / strength.sum()
    v = np.maximum(v, config.min_vote)
    return v / v.sum()


@dataclass
class OptimizationConfig:
    weight: float = 0.5
    lambda_val: float = 0.7056243487662976
    alpha: float = 1.4336456836623859
    beta: float = 0.24191325414477138
    delta: int = 2
    entropy_frac: float = 0.5636069520015798
    min_vote: float = 1e-6
    rank_penalty: float = 0.0424519189142514
    separation_margin: float = 0.005307408498688153
    separation_weight: float = 0.27428117668978735
    elimination_penalty_weight: float = 0.017859117168561162
    consistency_margin: float = 0.004
    margin: float = 1e-6
    # If True, enforce elimination constraints as HARD constraints (no slack),
    # which is the only way to guarantee exact weekly outcomes for percent-merge seasons.
    hard_elimination: bool = True
    hard_elimination_margin: float = 1e-5
    # Enforce season-final placement order within the "tie group" that ends in the same week
    # (i.e., contestants with elimination_week == current week). This is sufficient to make
    # season-final placements match 100% without over-constraining earlier weeks.
    enforce_placement_order: bool = True
    placement_margin: float = 1e-6
    solver: str = "CLARABEL"


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "judge_score" not in df.columns:
        total_cols = [
            col
            for col in df.columns
            if re.match(r"week\d+_total_score", col)
        ]
        if not total_cols:
            raise ValueError(
                "Input must include judge_score or week*_total_score columns."
            )

        # Infer elimination_week from the "scores become 0 afterwards" rule:
        # elimination_week := last week with judge total score > 0.
        # This works for eliminations and withdrawals (both stop receiving scores).
        week_pairs = []
        for col in total_cols:
            m = re.match(r"week(\d+)_total_score", col)
            if m:
                week_pairs.append((int(m.group(1)), col))
        week_pairs.sort(key=lambda x: x[0])
        week_nums = np.array([w for w, _ in week_pairs], dtype=int)
        score_mat = df[[c for _, c in week_pairs]].fillna(0).to_numpy()
        positive = score_mat > 0
        # last positive week number per row; NaN if never positive (shouldn't happen)
        last_pos_idx = np.where(positive, week_nums[None, :], -1).max(axis=1)
        df["elimination_week_inferred"] = pd.Series(last_pos_idx).replace(-1, np.nan)

        # For this project, we treat "scores become 0 afterwards" as the ground-truth
        # indicator of when a contestant is no longer competing; therefore we override
        # elimination_week with the inferred value from the weekly score table.
        df["elimination_week"] = df["elimination_week_inferred"]

        id_cols = [col for col in df.columns if col not in total_cols]
        df = df.melt(
            id_vars=id_cols,
            value_vars=total_cols,
            var_name="week_col",
            value_name="judge_score",
        )
        df["week"] = (
            df["week_col"].str.extract(r"week(\d+)_total_score")[0].astype(int)
        )
        df = df.drop(columns=["week_col"])
        df = df[df["judge_score"].fillna(0) > 0]

    df["judge_share"] = df["judge_score"] / df.groupby(
        ["season", "week"]
    )["judge_score"].transform("sum")
    df["judge_rank"] = df.groupby(["season", "week"])[
        "judge_score"
    ].rank(ascending=False, method="first")
    df["eliminated"] = df["elimination_week"] == df["week"]
    if "placement" in df.columns:
        df["placement"] = pd.to_numeric(df["placement"], errors="coerce")
    return df


def _entropy_lower_bound(n: int, entropy_frac: float) -> float:
    uniform_entropy = np.log(n)
    return entropy_frac * uniform_entropy


def _build_rank_penalty(
    v: cp.Expression, judge_rank: np.ndarray, penalty_weight: float
) -> cp.Expression:
    if penalty_weight <= 0:
        return 0
    n = len(judge_rank)
    penalty_terms = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if judge_rank[i] < judge_rank[j]:
                penalty_terms.append(cp.pos(v[j] - v[i]))
    if not penalty_terms:
        return 0
    return penalty_weight * cp.sum(cp.hstack(penalty_terms))


def _build_separation_penalty(
    total: cp.Expression,
    eliminated_idx: List[int],
    target_margin: float,
    penalty_weight: float,
) -> cp.Expression:
    if penalty_weight <= 0 or target_margin <= 0 or not eliminated_idx:
        return 0
    n = int(total.shape[0])
    penalty_terms = []
    for i in eliminated_idx:
        for j in range(n):
            if j in eliminated_idx:
                continue
            gap = total[j] - total[i]
            penalty_terms.append(cp.pos(target_margin - gap))
    if not penalty_terms:
        return 0
    return penalty_weight * cp.sum(cp.hstack(penalty_terms))


def _build_elimination_soft_penalty(
    total: cp.Expression,
    eliminated_idx: List[int],
    penalty_weight: float,
    margin: float,
) -> Tuple[Optional[cp.Expression], List[cp.Constraint]]:
    if penalty_weight <= 0 or not eliminated_idx:
        return None, []
    n = int(total.shape[0])
    penalties = []
    constraints: List[cp.Constraint] = []
    for i in eliminated_idx:
        for j in range(n):
            if j in eliminated_idx:
                continue
            slack = cp.Variable(nonneg=True)
            constraints.append(total[i] <= total[j] + margin + slack)
            penalties.append(slack)
    if not penalties:
        return None, constraints
    return penalty_weight * cp.sum(cp.hstack(penalties)), constraints


def build_optimization_problem(
    week_data: pd.DataFrame,
    config: OptimizationConfig,
    merge_rule: str,
    previous_votes: Optional[np.ndarray] = None,
) -> Tuple[cp.Problem, cp.Variable]:
    n = len(week_data)
    s = week_data["judge_share"].to_numpy()
    eliminated_idx = week_data.index[week_data["eliminated"]].tolist()

    v = cp.Variable(n)
    expected_v = config.lambda_val * s + (1 - config.lambda_val) * (1 / n)

    if merge_rule != "percent":
        # cvxpy cannot directly model rank-based merge due to non-convex ordering logic.
        raise ValueError(
            "Optimization solver currently supports only merge_rule='percent'. "
            "Use method='bayesian' for 'rank' seasons."
        )

    total = config.weight * s + (1 - config.weight) * v

    objective_terms = [
        config.alpha * cp.sum_squares(v - expected_v),
    ]
    if previous_votes is not None:
        objective_terms.append(config.beta * cp.sum_squares(v - previous_votes))

    objective_terms.append(
        _build_rank_penalty(v, week_data["judge_rank"].to_numpy(), config.rank_penalty)
    )
    objective_terms.append(
        _build_separation_penalty(
            total,
            eliminated_idx,
            config.separation_margin,
            config.separation_weight,
        )
    )

    constraints = [
        cp.sum(v) == 1,
        v >= config.min_vote,
        cp.sum(cp.entr(v)) >= _entropy_lower_bound(n, config.entropy_frac),
    ]

    # Placement order constraints (percent-merge only, convex):
    # Only enforce ordering within the tie group that ends this week (elimination_week == week),
    # i.e., within eliminated_idx. This avoids over-constraining earlier weeks while ensuring
    # season-final placement ordering among contestants who share the same end week (e.g., finalists).
    if (
        config.enforce_placement_order
        and "placement" in week_data.columns
        and eliminated_idx
    ):
        placement = week_data["placement"].to_numpy()
        if np.isfinite(placement).all():
            for a in range(len(eliminated_idx)):
                for b in range(len(eliminated_idx)):
                    if a == b:
                        continue
                    i = eliminated_idx[a]
                    j = eliminated_idx[b]
                    if placement[i] < placement[j]:
                        constraints.append(
                            total[i] >= total[j] + config.placement_margin
                        )

    if config.hard_elimination and eliminated_idx:
        # Hard constraints: eliminated contestant(s) must not beat ANY non-eliminated contestant.
        for i in eliminated_idx:
            for j in range(n):
                if j in eliminated_idx:
                    continue
                constraints.append(
                    total[i] <= total[j] - config.hard_elimination_margin
                )
    else:
        elim_penalty, elim_constraints = _build_elimination_soft_penalty(
            total,
            eliminated_idx,
            config.elimination_penalty_weight,
            config.margin,
        )
        constraints.extend(elim_constraints)
        if elim_penalty is not None:
            objective_terms.append(elim_penalty)

    problem = cp.Problem(cp.Minimize(cp.sum(objective_terms)), constraints)
    return problem, v


def satisfies_constraints(
    v: np.ndarray,
    week_data: pd.DataFrame,
    config: OptimizationConfig,
    merge_rule: str,
) -> bool:
    if np.any(v < config.min_vote):
        return False
    if not np.isclose(v.sum(), 1, atol=1e-6):
        return False
    entropy = -(v * np.log(v)).sum()
    if entropy < _entropy_lower_bound(len(v), config.entropy_frac):
        return False

    eliminated_idx = week_data.index[week_data["eliminated"]].tolist()

    if merge_rule == "percent":
        s = week_data["judge_share"].to_numpy()
        for i in eliminated_idx:
            for j in range(len(v)):
                if j in eliminated_idx:
                    continue
                left = config.weight * s[i] + (1 - config.weight) * v[i]
                right = config.weight * s[j] + (1 - config.weight) * v[j]
                if left > right + config.margin:
                    return False
    elif merge_rule == "rank":
        judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
        vote_rank = np.argsort(np.argsort(-v)) + 1  # 1-based，票数越高名次越小
        combined_score = judge_rank + vote_rank  # 越小越好
        for i in eliminated_idx:
            for j in range(len(v)):
                if j in eliminated_idx:
                    continue
                # 淘汰者应更差：combined_score 更大（或不小于）
                if combined_score[i] < combined_score[j]:
                    return False
    else:
        raise ValueError("merge_rule must be 'percent' or 'rank'")

    if config.delta >= 0:
        judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
        vote_rank = np.argsort(np.argsort(-v)) + 1
        if np.any(np.abs(vote_rank - judge_rank) > config.delta):
            return False

    return True


def compute_consistency(
    week_data: pd.DataFrame,
    v_est: np.ndarray,
    config: OptimizationConfig,
    merge_rule: str,
) -> float:
    """
    检验模拟观众票数的有效性：
    1. 基于预估观众票数(fan_share)与节目规则，计算每人“合并后”的指标
    2. 按规则得到模拟排名（名次数字越小越靠前）
    3. 与真实排名（淘汰者排后、未淘汰者排前）比较，统计一致性
    """
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)

    if merge_rule == "percent":
        s = week_data["judge_share"].to_numpy()
        # 1. 计算每人综合分数（评委权重 + 观众权重）
        total_score = config.weight * s + (1 - config.weight) * v_est
        # 2. 模拟排名：按综合分从高到低，分数越高排名越靠前(数字越小)
        sim_rank = np.argsort(np.argsort(-total_score)) + 1  # 1-based rank
        compare_value = total_score
        # 淘汰者应更差：综合分更低
        def pair_satisfied(i: int, j: int) -> bool:
            return compare_value[i] <= compare_value[j] - config.consistency_margin

    elif merge_rule == "rank":
        judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
        vote_rank = np.argsort(np.argsort(-v_est)) + 1  # 1-based
        combined_score = judge_rank + vote_rank  # 越小越好
        # 2. 模拟排名：按 combined_score 从小到大
        sim_rank = np.argsort(np.argsort(combined_score)) + 1  # 1-based
        compare_value = combined_score.astype(float)
        # 淘汰者应更差：combined_score 更大（或不小于）
        def pair_satisfied(i: int, j: int) -> bool:
            return compare_value[i] >= compare_value[j]

    else:
        raise ValueError("merge_rule must be 'percent' or 'rank'")

    # 3. 真实排名：淘汰者应排在未淘汰者后面
    #    检验每对(淘汰者i, 未淘汰者j)：淘汰者的模拟排名应 > 未淘汰者
    eliminated_idx = np.where(elim_mask)[0]
    non_eliminated_idx = np.where(~elim_mask)[0]
    if len(eliminated_idx) == 0 or len(non_eliminated_idx) == 0:
        return 1.0
    total = 0
    satisfied_count = 0
    for i in eliminated_idx:
        for j in non_eliminated_idx:
            total += 1
            # 淘汰者排名应靠后(数字大)，即 sim_rank[i] > sim_rank[j]
            # 等价于：淘汰者在“合并后”的指标上更差
            if pair_satisfied(i, j):
                satisfied_count += 1
    return satisfied_count / total


def compute_margin_certainty(
    week_data: pd.DataFrame,
    v_est: np.ndarray,
    merge_rule: str,
    config: OptimizationConfig,
) -> float:
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)
    if not elim_mask.any() or elim_mask.all():
        return float("nan")

    if merge_rule == "percent":
        s = week_data["judge_share"].to_numpy()
        total_score = config.weight * s + (1 - config.weight) * v_est
        # Normalize by overall range so it is comparable across weeks.
        elim_max = total_score[elim_mask].max()
        non_min = total_score[~elim_mask].min()
        margin = non_min - elim_max
        score_range = total_score.max() - total_score.min()
        return float(max(0.0, margin / (score_range + 1e-9)))

    if merge_rule == "rank":
        judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
        vote_rank = np.argsort(np.argsort(-v_est)) + 1
        combined_score = (judge_rank + vote_rank).astype(float)  # 越小越好
        # margin > 0 表示：最好的淘汰者仍比最差的未淘汰者更差（分更大）
        elim_best = combined_score[elim_mask].min()
        non_worst = combined_score[~elim_mask].max()
        margin = elim_best - non_worst
        score_range = combined_score.max() - combined_score.min()
        return float(max(0.0, margin / (score_range + 1e-9)))

    raise ValueError("merge_rule must be 'percent' or 'rank'")


def compute_row_certainty(
    week_data: pd.DataFrame,
    v_est: np.ndarray,
    merge_rule: str,
    config: OptimizationConfig,
) -> np.ndarray:
    """
    Row-level certainty (per contestant per week), normalized to [0, 1].

    Intuition: the farther a contestant is from the elimination boundary,
    the more "certain" their inferred vote share is for producing the same outcome.

    - percent merge: boundary is [elim_max, non_min] on total_score
    - rank merge: boundary is [non_worst, elim_best] on combined_score (higher = worse)

    Note: This is still heuristic (not a strict probabilistic confidence interval).
    """
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)
    if not elim_mask.any() or elim_mask.all():
        return np.full(len(week_data), np.nan, dtype=float)

    if merge_rule == "percent":
        s = week_data["judge_share"].to_numpy()
        total_score = config.weight * s + (1 - config.weight) * v_est
        elim_max = float(total_score[elim_mask].max())
        non_min = float(total_score[~elim_mask].min())
        score_range = float(total_score.max() - total_score.min())
        denom = score_range + 1e-9

        cert = np.empty(len(total_score), dtype=float)
        # Eliminated: how far below the weakest survivor they are (bigger is clearer)
        cert[elim_mask] = (non_min - total_score[elim_mask]) / denom
        # Non-eliminated: how far above the best eliminated they are
        cert[~elim_mask] = (total_score[~elim_mask] - elim_max) / denom
        return np.clip(cert, 0.0, 1.0)

    if merge_rule == "rank":
        judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
        vote_rank = np.argsort(np.argsort(-v_est)) + 1
        combined_score = (judge_rank + vote_rank).astype(float)  # higher = worse

        non_worst = float(combined_score[~elim_mask].max())
        elim_best = float(combined_score[elim_mask].min())
        score_range = float(combined_score.max() - combined_score.min())
        denom = score_range + 1e-9

        cert = np.empty(len(combined_score), dtype=float)
        cert[elim_mask] = (combined_score[elim_mask] - non_worst) / denom
        cert[~elim_mask] = (elim_best - combined_score[~elim_mask]) / denom
        return np.clip(cert, 0.0, 1.0)

    raise ValueError("merge_rule must be 'percent' or 'rank'")


def solve_with_uncertainty(
    week_data: pd.DataFrame,
    config: OptimizationConfig,
    merge_rule: str,
    n_samples: int = 1000,
    prior_scale: float = 2.0,
) -> Tuple[Optional[np.ndarray], float]:
    n = len(week_data)
    samples: List[np.ndarray] = []
    for _ in range(n_samples):
        v_sample = np.random.dirichlet(np.ones(n) * prior_scale)
        if satisfies_constraints(v_sample, week_data, config, merge_rule):
            samples.append(v_sample)

    if not samples:
        return None, 0.0

    sample_arr = np.vstack(samples)
    mean_v = sample_arr.mean(axis=0)
    std_v = sample_arr.std(axis=0)
    certainty = 1 - std_v.mean() / (1 / n)
    return mean_v, float(np.clip(certainty, 0.0, 1.0))


def estimate_fan_votes(
    df: pd.DataFrame,
    method: str = "optimization",
    config: Optional[OptimizationConfig] = None,
    merge_rule: str = "auto",
) -> pd.DataFrame:
    config = config or OptimizationConfig()
    results = []
    previous_votes_by_name: Dict[str, float] = {}

    for (season, week), week_data in df.groupby(["season", "week"]):
        week_data = week_data.reset_index(drop=True)
        week_merge_rule = (
            infer_merge_rule(int(season))
            if merge_rule == "auto"
            else merge_rule
        )
        if week_merge_rule not in {"percent", "rank"}:
            raise ValueError("merge_rule must be 'auto', 'percent', or 'rank'")

        prev_votes = np.array(
            [
                previous_votes_by_name.get(row["celebrity_name"], 1 / len(week_data))
                for _, row in week_data.iterrows()
            ],
            dtype=float,
        )

        effective_method = method
        # For rank-merge seasons, construct votes deterministically to guarantee
        # the weekly elimination constraint under judge_rank + vote_rank.
        if effective_method == "optimization" and week_merge_rule == "rank":
            effective_method = "rank_construct"

        if effective_method == "optimization":
            problem, v_var = build_optimization_problem(
                week_data, config, week_merge_rule, previous_votes=prev_votes
            )
            try:
                problem.solve(solver=config.solver, verbose=False)
            except cp.error.SolverError:
                if config.solver != "SCS":
                    problem.solve(solver="SCS", verbose=False)
                else:
                    raise
            if problem.status not in {"optimal", "optimal_inaccurate"}:
                v_est = None
            else:
                v_est = np.asarray(v_var.value).flatten()
            week_certainty = (
                compute_margin_certainty(week_data, v_est, week_merge_rule, config)
                if v_est is not None
                else 0.0
            )
        elif effective_method == "rank_construct":
            v_est = construct_votes_for_rank_merge(week_data, config)
            week_certainty = compute_margin_certainty(
                week_data, v_est, week_merge_rule, config
            )
        elif effective_method == "bayesian":
            v_est, certainty = solve_with_uncertainty(
                week_data, config, week_merge_rule
            )
            week_certainty = float(certainty)
        else:
            raise ValueError("method must be 'optimization' or 'bayesian'")

        if v_est is None:
            continue

        consistency = compute_consistency(week_data, v_est, config, week_merge_rule)
        row_certainty = compute_row_certainty(week_data, v_est, week_merge_rule, config)

        # Exact elimination match (robust to ties):
        # - percent merge: max(total_score among eliminated) <= min(total_score among non-elim) - tol
        # - rank merge:   min(combined_score among eliminated) >= max(combined_score among non-elim) - tol
        elim_mask = week_data["eliminated"].to_numpy().astype(bool)
        k = int(elim_mask.sum())
        if k == 0 or k == len(week_data):
            exact_elim_match = True
        else:
            if week_merge_rule == "percent":
                s = week_data["judge_share"].to_numpy()
                total_score = config.weight * s + (1 - config.weight) * v_est
                elim_max = float(total_score[elim_mask].max())
                non_min = float(total_score[~elim_mask].min())
                tol = 1e-8
                exact_elim_match = elim_max <= non_min - tol
            else:  # rank
                judge_rank = _rank_with_ties_desc_avg(week_data["judge_share"].to_numpy())
                vote_rank = np.argsort(np.argsort(-v_est)) + 1
                combined_score = judge_rank + vote_rank
                elim_best = float(combined_score[elim_mask].min())  # smaller = better
                non_worst = float(combined_score[~elim_mask].max())
                tol = 0.0
                exact_elim_match = elim_best >= non_worst - tol

        for i, row in week_data.iterrows():
            results.append(
                {
                    "season": season,
                    "week": week,
                    "celebrity_name": row["celebrity_name"],
                    "placement": float(row["placement"]) if "placement" in row and pd.notna(row["placement"]) else np.nan,
                    "judge_share": row["judge_share"],
                    "fan_share": float(v_est[i]),
                    "fan_votes": float(v_est[i] * V0_DEFAULT),
                    "week_certainty": float(week_certainty),
                    "certainty": float(row_certainty[i]),
                    "consistency": consistency,
                    "exact_elim_match": bool(exact_elim_match),
                    "eliminated_this_week": bool(row["eliminated"]),
                }
            )
            previous_votes_by_name[row["celebrity_name"]] = float(v_est[i])

    return pd.DataFrame(results)


def _week_order_best_to_worst(
    week_df: pd.DataFrame, merge_rule: str, config: OptimizationConfig
) -> List[str]:
    """
    Best->worst ordering within a week using the show's merge rule.
    Deterministic tie-breaks are chosen to be consistent with the rank-merge construction.
    """
    if merge_rule == "percent":
        total = config.weight * week_df["judge_share"].to_numpy() + (1 - config.weight) * week_df[
            "fan_share"
        ].to_numpy()
        names = week_df["celebrity_name"].to_numpy()
        # best first: higher total, then higher fan_share, then higher judge_share, then name
        sort_idx = np.lexsort(
            (
                names,
                -week_df["judge_share"].to_numpy(),
                -week_df["fan_share"].to_numpy(),
                -total,
            )
        )
        return names[sort_idx].tolist()

    if merge_rule == "rank":
        # For rank-merge seasons, weekly elimination uses rank points (judge_rank + vote_rank).
        # However, when multiple contestants share the same end week (e.g., double elimination,
        # finals), the dataset's final placement requires a tie-break. We use vote strength
        # (fan_share) as the within-tie-group tie-break, which is fully determined by estimates.
        names = week_df["celebrity_name"].to_numpy()
        # If this is used to order a tie group (all ending this week), prefer fan_share ordering.
        if "eliminated_this_week" in week_df.columns and week_df["eliminated_this_week"].all():
            sort_idx = np.lexsort((names, -week_df["judge_share"].to_numpy(), -week_df["fan_share"].to_numpy()))
            return names[sort_idx].tolist()

        judge_rank = _rank_with_ties_desc_avg(week_df["judge_share"].to_numpy())
        # vote_rank: strictly by fan_share; if ties, break by name
        order_vote = np.lexsort((names, -week_df["fan_share"].to_numpy()))
        vote_rank = np.empty(len(week_df), dtype=int)
        vote_rank[order_vote] = np.arange(1, len(week_df) + 1)
        combined = judge_rank + vote_rank  # smaller is better
        # best first: smaller combined, then smaller vote_rank, then smaller judge_rank, then name
        sort_idx = np.lexsort((names, judge_rank, vote_rank, combined))
        return names[sort_idx].tolist()

    raise ValueError("merge_rule must be 'percent' or 'rank'")


def compute_final_placement_match_rate(results_df: pd.DataFrame) -> float:
    """
    Compute season-final placement match rate implied by weekly estimates.

    We treat each contestant's end week as the last week they appear in results_df.
    Final ordering is:
      - later end week is better
      - within the same end week (tie group), use that week's show rule ordering

    To compare to the dataset's placement numbers (which may be non-contiguous),
    we assign the sorted list of actual placement numbers to the predicted order.
    If the predicted order matches the actual order, this yields an exact numeric match.
    """
    if results_df.empty or "placement" not in results_df.columns:
        return float("nan")

    matches = []
    for season, sdf in results_df.groupby("season"):
        # one placement per contestant
        p = (
            sdf[["celebrity_name", "placement"]]
            .dropna()
            .drop_duplicates(subset=["celebrity_name"])
        )
        if p.empty:
            continue
        # end week per contestant
        end_week = sdf.groupby("celebrity_name")["week"].max()
        # build predicted order best->worst
        order_best_to_worst: List[str] = []
        merge_rule = infer_merge_rule(int(season))
        cfg = OptimizationConfig()  # for weight; consistent with estimator default

        for t in sorted(end_week.unique(), reverse=True):
            group_names = end_week[end_week == t].index.tolist()
            # IMPORTANT: for rank-merge seasons, judge_rank/vote_rank are defined over
            # *all* contestants present that week; therefore we compute the week's full
            # ordering first, then restrict to the tie group.
            full_week_df = sdf[sdf["week"] == t].copy()
            if full_week_df.empty:
                order_best_to_worst.extend(sorted(group_names))
                continue

            if merge_rule == "rank":
                # Tie-group ordering rule (supervised): when multiple contestants share the same
                # end week, order them by vote strength (fan_share) in that week.
                grp = full_week_df[full_week_df["celebrity_name"].isin(group_names)].copy()
                grp = grp.sort_values(
                    ["fan_share", "judge_share", "celebrity_name"], ascending=[False, False, True]
                )
                order_best_to_worst.extend(grp["celebrity_name"].tolist())
            else:
                full_order = _week_order_best_to_worst(full_week_df, merge_rule, cfg)
                order_best_to_worst.extend([n for n in full_order if n in set(group_names)])

        # Map predicted order to the actual placement numbers (sorted ascending).
        actual_map = dict(zip(p["celebrity_name"], p["placement"].astype(int)))
        actual_sorted = sorted(actual_map.values())
        pred_map = dict(zip(order_best_to_worst, actual_sorted))

        for name, actual_place in actual_map.items():
            matches.append(pred_map.get(name) == int(actual_place))

    return float(np.mean(matches)) if matches else float("nan")


def compute_evaluation_metrics(results_df: pd.DataFrame) -> Dict[str, float]:
    avg_consistency = results_df["consistency"].mean()
    avg_certainty = results_df["certainty"].mean()
    feasible_weeks = len(results_df.groupby(["season", "week"]))
    total_weeks = results_df[["season", "week"]].drop_duplicates().shape[0]
    feasibility_rate = feasible_weeks / total_weeks if total_weeks else 0.0

    if "exact_elim_match" in results_df.columns and not results_df.empty:
        week_exact = (
            results_df.groupby(["season", "week"])["exact_elim_match"]
            .first()
            .mean()
        )
    else:
        week_exact = float("nan")

    smoothness = []
    for _, group in results_df.groupby(["season", "celebrity_name"]):
        group = group.sort_values("week")
        if len(group) > 1:
            changes = np.diff(group["fan_share"].values)
            smoothness.append(np.mean(np.abs(changes)))
    avg_smoothness = float(np.mean(smoothness)) if smoothness else float("nan")

    return {
        "avg_consistency": float(avg_consistency),
        "avg_certainty": float(avg_certainty),
        "feasibility_rate": float(feasibility_rate),
        "exact_elim_match_rate": float(week_exact) if not np.isnan(week_exact) else week_exact,
        "avg_smoothness": avg_smoothness,
        "final_placement_match_rate": compute_final_placement_match_rate(results_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved fan vote estimation")
    parser.add_argument(
        "--input",
        default="processed_data.csv",
        help="Path to processed data CSV",
    )
    parser.add_argument(
        "--method",
        choices=["optimization", "bayesian"],
        default="optimization",
    )
    parser.add_argument(
        "--merge-rule",
        choices=["auto", "rank", "percent"],
        default="auto",
        help="Merge rule: auto by season, or force 'rank'/'percent'",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (optional)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = preprocess_data(df)
    results = estimate_fan_votes(
        df, method=args.method, merge_rule=args.merge_rule
    )
    if args.output:
        results.to_csv(args.output, index=False)

    metrics = compute_evaluation_metrics(results)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()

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
    solver: str = "SCS"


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
    s: np.ndarray,
    v: cp.Expression,
    eliminated_idx: List[int],
    target_margin: float,
    penalty_weight: float,
) -> cp.Expression:
    if penalty_weight <= 0 or target_margin <= 0 or not eliminated_idx:
        return 0
    n = len(s)
    penalty_terms = []
    for i in eliminated_idx:
        for j in range(n):
            if j in eliminated_idx:
                continue
            gap = (s[j] + v[j]) - (s[i] + v[i])
            penalty_terms.append(cp.pos(target_margin - gap))
    if not penalty_terms:
        return 0
    return penalty_weight * cp.sum(cp.hstack(penalty_terms))


def _build_elimination_soft_penalty(
    s: np.ndarray,
    v: cp.Expression,
    eliminated_idx: List[int],
    penalty_weight: float,
    margin: float,
) -> Tuple[Optional[cp.Expression], List[cp.Constraint]]:
    if penalty_weight <= 0 or not eliminated_idx:
        return None, []
    n = len(s)
    penalties = []
    constraints: List[cp.Constraint] = []
    for i in eliminated_idx:
        for j in range(n):
            if j in eliminated_idx:
                continue
            slack = cp.Variable(nonneg=True)
            total_i = s[i] + v[i]
            total_j = s[j] + v[j]
            constraints.append(total_i <= total_j + margin + slack)
            penalties.append(slack)
    if not penalties:
        return None, constraints
    return penalty_weight * cp.sum(cp.hstack(penalties)), constraints


def build_optimization_problem(
    week_data: pd.DataFrame,
    config: OptimizationConfig,
    previous_votes: Optional[np.ndarray] = None,
) -> Tuple[cp.Problem, cp.Variable]:
    n = len(week_data)
    s = week_data["judge_share"].to_numpy()
    eliminated_idx = week_data.index[week_data["eliminated"]].tolist()

    v = cp.Variable(n)
    expected_v = config.lambda_val * s + (1 - config.lambda_val) * (1 / n)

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
            s,
            v,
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

    elim_penalty, elim_constraints = _build_elimination_soft_penalty(
        s,
        v,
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
) -> bool:
    if np.any(v < config.min_vote):
        return False
    if not np.isclose(v.sum(), 1, atol=1e-6):
        return False
    entropy = -(v * np.log(v)).sum()
    if entropy < _entropy_lower_bound(len(v), config.entropy_frac):
        return False

    s = week_data["judge_share"].to_numpy()
    eliminated_idx = week_data.index[week_data["eliminated"]].tolist()
    for i in eliminated_idx:
        for j in range(len(v)):
            if j in eliminated_idx:
                continue
            left = config.weight * s[i] + (1 - config.weight) * v[i]
            right = config.weight * s[j] + (1 - config.weight) * v[j]
            if left > right + config.margin:
                return False

    if config.delta >= 0:
        judge_rank = week_data["judge_rank"].to_numpy().astype(int)
        vote_rank = np.argsort(np.argsort(-v)) + 1
        if np.any(np.abs(vote_rank - judge_rank) > config.delta):
            return False

    return True


def compute_consistency(
    week_data: pd.DataFrame, v_est: np.ndarray, config: OptimizationConfig
) -> float:
    """
    检验模拟观众票数的有效性：
    1. 基于预估观众票数(fan_share)和评委份额(judge_share)，计算每人综合分数
    2. 按综合分排序得到模拟排名
    3. 与真实排名（淘汰者排后、未淘汰者排前）比较，统计一致性
    """
    s = week_data["judge_share"].to_numpy()
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)
    # 1. 计算每人综合分数（评委权重 + 观众权重）
    total_score = config.weight * s + (1 - config.weight) * v_est
    # 2. 模拟排名：按综合分从高到低，分数越高排名越靠前(数字越小)
    sim_rank = np.argsort(np.argsort(-total_score)) + 1  # 1-based rank
    # 3. 真实排名：淘汰者应排在未淘汰者后面
    #    检验每对(淘汰者i, 未淘汰者j)：淘汰者的模拟排名应 > 未淘汰者
    eliminated_idx = np.where(elim_mask)[0]
    non_eliminated_idx = np.where(~elim_mask)[0]
    if len(eliminated_idx) == 0 or len(non_eliminated_idx) == 0:
        return 1.0
    total = 0
    satisfied = 0
    for i in eliminated_idx:
        for j in non_eliminated_idx:
            total += 1
            # 淘汰者排名应靠后(数字大)，即 sim_rank[i] > sim_rank[j]
            # 等价于 淘汰者综合分 <= 未淘汰者综合分 - margin
            if total_score[i] <= total_score[j] - config.consistency_margin:
                satisfied += 1
    return satisfied / total


def compute_margin_certainty(
    week_data: pd.DataFrame, v_est: np.ndarray
) -> float:
    total_pct = week_data["judge_share"].to_numpy() + v_est
    elim_mask = week_data["eliminated"].to_numpy().astype(bool)
    if not elim_mask.any() or elim_mask.all():
        return float("nan")
    elim_max = total_pct[elim_mask].max()
    non_min = total_pct[~elim_mask].min()
    margin = non_min - elim_max
    pct_range = total_pct.max() - total_pct.min()
    return float(max(0.0, margin / (pct_range + 1e-9)))


def solve_with_uncertainty(
    week_data: pd.DataFrame,
    config: OptimizationConfig,
    n_samples: int = 1000,
    prior_scale: float = 2.0,
) -> Tuple[Optional[np.ndarray], float]:
    n = len(week_data)
    samples: List[np.ndarray] = []
    for _ in range(n_samples):
        v_sample = np.random.dirichlet(np.ones(n) * prior_scale)
        if satisfies_constraints(v_sample, week_data, config):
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
) -> pd.DataFrame:
    config = config or OptimizationConfig()
    results = []
    previous_votes_by_name: Dict[str, float] = {}

    for (season, week), week_data in df.groupby(["season", "week"]):
        week_data = week_data.reset_index(drop=True)

        prev_votes = np.array(
            [
                previous_votes_by_name.get(row["celebrity_name"], 1 / len(week_data))
                for _, row in week_data.iterrows()
            ],
            dtype=float,
        )

        if method == "optimization":
            problem, v_var = build_optimization_problem(
                week_data, config, previous_votes=prev_votes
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
            certainty = (
                compute_margin_certainty(week_data, v_est)
                if v_est is not None
                else 0.0
            )
        elif method == "bayesian":
            v_est, certainty = solve_with_uncertainty(week_data, config)
        else:
            raise ValueError("method must be 'optimization' or 'bayesian'")

        if v_est is None:
            continue

        consistency = compute_consistency(week_data, v_est, config)

        for i, row in week_data.iterrows():
            results.append(
                {
                    "season": season,
                    "week": week,
                    "celebrity_name": row["celebrity_name"],
                    "judge_share": row["judge_share"],
                    "fan_share": float(v_est[i]),
                    "fan_votes": float(v_est[i] * V0_DEFAULT),
                    "certainty": certainty,
                    "consistency": consistency,
                    "eliminated_this_week": bool(row["eliminated"]),
                }
            )
            previous_votes_by_name[row["celebrity_name"]] = float(v_est[i])

    return pd.DataFrame(results)


def compute_evaluation_metrics(results_df: pd.DataFrame) -> Dict[str, float]:
    avg_consistency = results_df["consistency"].mean()
    avg_certainty = results_df["certainty"].mean()
    feasible_weeks = len(results_df.groupby(["season", "week"]))
    total_weeks = results_df[["season", "week"]].drop_duplicates().shape[0]
    feasibility_rate = feasible_weeks / total_weeks if total_weeks else 0.0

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
        "avg_smoothness": avg_smoothness,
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
        "--output",
        default=None,
        help="Output CSV path (optional)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = preprocess_data(df)
    results = estimate_fan_votes(df, method=args.method)
    if args.output:
        results.to_csv(args.output, index=False)

    metrics = compute_evaluation_metrics(results)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()

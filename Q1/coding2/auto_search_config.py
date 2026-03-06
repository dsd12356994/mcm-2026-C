import json
import random
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from fan_vote_model import (
    OptimizationConfig,
    compute_evaluation_metrics,
    estimate_fan_votes,
    preprocess_data,
)


def score_metrics(metrics: Dict[str, float]) -> float:
    cons = metrics["avg_consistency"]
    cert = metrics["avg_certainty"]
    smooth = metrics["avg_smoothness"]

    # Target bands: consistency ~0.90-0.97, certainty ~0.15-0.35
    target_cons = 0.93
    target_cert = 0.25
    target_smooth = 0.02

    penalty = 0.0
    if cons > 0.985:
        penalty += (cons - 0.985) * 2.0
    if cons < 0.85:
        penalty += (0.85 - cons) * 2.0
    if cert < 0.1:
        penalty += (0.1 - cert) * 3.0
    if cert > 0.5:
        penalty += (cert - 0.5) * 1.5

    return (
        abs(cons - target_cons)
        + abs(cert - target_cert)
        + 0.5 * abs(smooth - target_smooth)
        + penalty
    )


def random_configs(n: int, seed: int = 7) -> List[OptimizationConfig]:
    rng = random.Random(seed)
    configs = []
    for _ in range(n):
        cfg = OptimizationConfig(
            lambda_val=rng.uniform(0.7, 0.85),
            alpha=rng.uniform(1.0, 2.0),
            beta=rng.uniform(0.2, 0.8),
            entropy_frac=rng.uniform(0.55, 0.7),
            rank_penalty=rng.uniform(0.0, 0.1),
            separation_margin=rng.uniform(0.002, 0.006),
            separation_weight=rng.uniform(0.2, 0.8),
            elimination_penalty_weight=rng.uniform(0.0, 0.08),
        )
        configs.append(cfg)
    return configs


def main() -> None:
    df = pd.read_csv("processed_data.csv")
    df = preprocess_data(df)

    configs = random_configs(8, seed=7)
    rows: List[Dict[str, float]] = []

    for idx, cfg in enumerate(configs, start=1):
        estimates = estimate_fan_votes(df, method="optimization", config=cfg)
        metrics = compute_evaluation_metrics(estimates)
        row = {
            "id": idx,
            **asdict(cfg),
            **metrics,
        }
        row["score"] = score_metrics(metrics)
        rows.append(row)
        print(
            f"[{idx}] consistency={metrics['avg_consistency']:.4f}, "
            f"certainty={metrics['avg_certainty']:.4f}, score={row['score']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values("score")
    results.to_csv("config_search_results.csv", index=False)

    best = results.iloc[0].to_dict()
    with open("best_config.json", "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)

    print("Best config saved to best_config.json")


if __name__ == "__main__":
    main()

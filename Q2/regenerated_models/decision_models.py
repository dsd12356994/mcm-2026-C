"""
Multi-criteria decision-making (MCDM) / evaluation models.

Implements methods shown in the provided figure:
- AHP (Analytic Hierarchy Process) for weights + consistency check
- Entropy weight method
- TOPSIS
- Grey relational analysis (GRA)
- Fuzzy comprehensive evaluation (simple membership + weighted score)
- RSR (Rank-Sum Ratio)

All methods operate on a decision matrix X with shape (n_alternatives, n_criteria).
By convention, we treat each criterion as either:
  - benefit (higher is better), or
  - cost (lower is better)

This module is dependency-light (numpy only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


WeightMethod = Literal["equal", "ahp", "entropy"]
ScoreMethod = Literal["topsis", "grey_relational", "fuzzy", "rsr"]


@dataclass(frozen=True)
class AHPResult:
    weights: np.ndarray
    lambda_max: float
    ci: float
    cr: float


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("X must be 2D")
    return x


def _normalize_benefit_cost(X: np.ndarray, benefit_mask: np.ndarray) -> np.ndarray:
    """
    Min-max normalize each criterion into [0,1], with cost criteria reversed.
    """
    X = _as_2d(X)
    benefit_mask = np.asarray(benefit_mask, dtype=bool).reshape(-1)
    if benefit_mask.shape[0] != X.shape[1]:
        raise ValueError("benefit_mask length must equal number of criteria")

    Xn = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j].astype(float)
        if not np.all(np.isfinite(col)):
            col = np.nan_to_num(col, nan=np.nanmedian(col[np.isfinite(col)]) if np.any(np.isfinite(col)) else 0.0)
        mn, mx = float(np.min(col)), float(np.max(col))
        if abs(mx - mn) < 1e-12:
            z = np.full_like(col, 0.5, dtype=float)
        else:
            z = (col - mn) / (mx - mn)
        if not bool(benefit_mask[j]):
            z = 1.0 - z
        Xn[:, j] = z
    return Xn


def ahp_weights(A: np.ndarray) -> AHPResult:
    """
    Compute AHP weights from a pairwise comparison matrix A (n x n),
    using the principal eigenvector method. Returns CR for consistency.
    """
    A = _as_2d(A)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("AHP matrix must be square")
    if n < 2:
        raise ValueError("AHP matrix size must be >= 2")

    # Principal eigenvector
    vals, vecs = np.linalg.eig(A)
    idx = int(np.argmax(np.real(vals)))
    lambda_max = float(np.real(vals[idx]))
    w = np.real(vecs[:, idx]).astype(float)
    w = np.abs(w)
    w = w / (w.sum() if w.sum() > 0 else 1.0)

    # Consistency index / ratio
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    # Random index table (Saaty) for n=1..10
    RI = {
        1: 0.0,
        2: 0.0,
        3: 0.58,
        4: 0.90,
        5: 1.12,
        6: 1.24,
        7: 1.32,
        8: 1.41,
        9: 1.45,
        10: 1.49,
    }.get(n, 1.49)
    cr = ci / RI if RI > 1e-12 else 0.0
    return AHPResult(weights=w, lambda_max=lambda_max, ci=float(ci), cr=float(cr))


def entropy_weights(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Entropy weight method.
    Steps:
      1) Normalize each criterion to proportions p_ij
      2) Compute entropy e_j = -k * sum_i p_ij ln p_ij
      3) d_j = 1 - e_j, weights w_j = d_j / sum d_j
    """
    X = _as_2d(X)
    # Shift to non-negative
    Xs = X - np.min(X, axis=0, keepdims=True)
    Xs = np.clip(Xs, a_min=0.0, a_max=None)
    col_sum = np.sum(Xs, axis=0, keepdims=True)
    P = Xs / np.clip(col_sum, a_min=eps, a_max=None)
    P = np.clip(P, a_min=eps, a_max=1.0)
    n = X.shape[0]
    k = 1.0 / np.log(max(n, 2))
    e = -k * np.sum(P * np.log(P), axis=0)
    d = 1.0 - e
    if float(np.sum(d)) <= eps:
        return np.ones(X.shape[1], dtype=float) / X.shape[1]
    return d / np.sum(d)


def topsis_score(X: np.ndarray, weights: np.ndarray, benefit_mask: np.ndarray) -> np.ndarray:
    """
    TOPSIS closeness coefficient (higher is better).
    Uses vector normalization + weighted distances to ideal best/worst.
    """
    X = _as_2d(X)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.shape[0] != X.shape[1]:
        raise ValueError("weights length must equal number of criteria")
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    benefit_mask = np.asarray(benefit_mask, dtype=bool).reshape(-1)
    if benefit_mask.shape[0] != X.shape[1]:
        raise ValueError("benefit_mask length must equal number of criteria")

    # Convert cost -> benefit by sign flip after min-max normalization for stability
    Xn = _normalize_benefit_cost(X, benefit_mask)

    # Vector normalization
    denom = np.sqrt(np.sum(Xn**2, axis=0, keepdims=True))
    V = Xn / np.clip(denom, a_min=1e-12, a_max=None)
    Vw = V * w.reshape(1, -1)

    ideal_best = np.max(Vw, axis=0)
    ideal_worst = np.min(Vw, axis=0)
    d_pos = np.sqrt(np.sum((Vw - ideal_best) ** 2, axis=1))
    d_neg = np.sqrt(np.sum((Vw - ideal_worst) ** 2, axis=1))
    c = d_neg / np.clip(d_pos + d_neg, a_min=1e-12, a_max=None)
    return c


def grey_relational_score(X: np.ndarray, weights: np.ndarray, benefit_mask: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """
    Grey relational analysis score (higher is better).
    Uses normalized sequences and grey relational coefficients to an ideal reference.
    """
    X = _as_2d(X)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.shape[0] != X.shape[1]:
        raise ValueError("weights length must equal number of criteria")
    w = w / (w.sum() if w.sum() > 0 else 1.0)

    Xn = _normalize_benefit_cost(X, np.asarray(benefit_mask, dtype=bool))
    # Reference sequence: ideal best = 1 for all criteria after normalization
    ref = np.ones(X.shape[1], dtype=float)
    delta = np.abs(Xn - ref.reshape(1, -1))
    dmin = float(np.min(delta))
    dmax = float(np.max(delta))
    denom = delta + rho * dmax
    numer = dmin + rho * dmax
    gamma = numer / np.clip(denom, a_min=1e-12, a_max=None)
    return gamma @ w


def fuzzy_score(
    X: np.ndarray,
    weights: np.ndarray,
    benefit_mask: np.ndarray,
    levels: tuple[str, ...] = ("poor", "mid", "good"),
) -> np.ndarray:
    """
    Simple fuzzy comprehensive evaluation:
      - Normalize to [0,1] with benefit/cost handling
      - Define 3 fuzzy membership functions over [0,1]
      - Aggregate with weights to a scalar score
    Returns a scalar in [0,1], higher is better.
    """
    X = _as_2d(X)
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = w / (w.sum() if w.sum() > 0 else 1.0)
    Xn = _normalize_benefit_cost(X, np.asarray(benefit_mask, dtype=bool))

    # Triangular memberships for 3 levels
    # poor: peak at 0, mid: peak at 0.5, good: peak at 1
    def mu_poor(z: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - 2.0 * z, 0.0, 1.0)

    def mu_mid(z: np.ndarray) -> np.ndarray:
        return 1.0 - np.clip(2.0 * np.abs(z - 0.5), 0.0, 1.0)

    def mu_good(z: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * z - 1.0, 0.0, 1.0)

    mus = {"poor": mu_poor, "mid": mu_mid, "good": mu_good}
    if any(l not in mus for l in levels):
        raise ValueError(f"Unsupported fuzzy levels: {levels}")

    # Map level to crisp utility
    crisp = {"poor": 0.0, "mid": 0.5, "good": 1.0}

    # Compute per-criterion membership and expected utility
    score_per_crit = np.zeros((X.shape[0], X.shape[1]), dtype=float)
    for j in range(X.shape[1]):
        z = Xn[:, j]
        num = np.zeros_like(z, dtype=float)
        den = np.zeros_like(z, dtype=float)
        for lev in levels:
            m = mus[lev](z)
            num += m * crisp[lev]
            den += m
        score_per_crit[:, j] = num / np.clip(den, a_min=1e-12, a_max=None)

    return score_per_crit @ w


def rsr_score(X: np.ndarray, benefit_mask: np.ndarray) -> np.ndarray:
    """
    RSR (Rank-Sum Ratio):
      - Rank each criterion (benefit: ascending rank on -X; cost: ascending on X)
      - RSR_i = sum_j rank_ij / (m*n)
    Lower rank sum ratio implies better rank (if rank=1 best), so we invert to make higher is better.
    """
    X = _as_2d(X)
    benefit_mask = np.asarray(benefit_mask, dtype=bool).reshape(-1)
    n, m = X.shape
    ranks = np.zeros_like(X, dtype=float)
    for j in range(m):
        col = X[:, j].astype(float)
        # rank 1 is best
        key = -col if benefit_mask[j] else col
        order = np.argsort(key, kind="mergesort")
        r = np.empty(n, dtype=float)
        r[order] = np.arange(1, n + 1, dtype=float)
        ranks[:, j] = r
    rsr = np.sum(ranks, axis=1) / (m * n)
    # Convert so higher is better
    return 1.0 - rsr


def compute_weights(
    *,
    X: np.ndarray,
    benefit_mask: np.ndarray,
    method: WeightMethod,
    ahp_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Compute criterion weights.
    Returns (weights, info).
    """
    X = _as_2d(X)
    m = X.shape[1]
    info: dict[str, float] = {}

    if method == "equal":
        return np.ones(m, dtype=float) / m, info
    if method == "entropy":
        # Entropy weights assume "bigger is better" after normalization
        Xn = _normalize_benefit_cost(X, np.asarray(benefit_mask, dtype=bool))
        w = entropy_weights(Xn)
        return w, info
    if method == "ahp":
        if ahp_matrix is None:
            raise ValueError("AHP requires ahp_matrix")
        res = ahp_weights(ahp_matrix)
        info.update({"ahp_lambda_max": res.lambda_max, "ahp_ci": res.ci, "ahp_cr": res.cr})
        return res.weights, info
    raise ValueError(f"Unknown weight method: {method}")


def score_alternatives(
    *,
    X: np.ndarray,
    benefit_mask: np.ndarray,
    score_method: ScoreMethod,
    weight_method: WeightMethod = "equal",
    ahp_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """
    Returns (score, weights_used, info).
    """
    w, info = compute_weights(X=X, benefit_mask=benefit_mask, method=weight_method, ahp_matrix=ahp_matrix)
    if score_method == "topsis":
        s = topsis_score(X, w, benefit_mask)
    elif score_method == "grey_relational":
        s = grey_relational_score(X, w, benefit_mask)
    elif score_method == "fuzzy":
        s = fuzzy_score(X, w, benefit_mask)
    elif score_method == "rsr":
        # RSR doesn't use weights in classic form; we return equal weights used.
        s = rsr_score(X, benefit_mask)
    else:
        raise ValueError(f"Unknown score method: {score_method}")
    return np.asarray(s, dtype=float), np.asarray(w, dtype=float), info


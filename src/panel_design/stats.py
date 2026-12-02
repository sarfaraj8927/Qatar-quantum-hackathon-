"""Statistical analysis for research-grade experiments.

Provides:
- Mean ± standard deviation
- Bootstrap confidence intervals
- Wilcoxon signed-rank test for paired comparisons
- Effect size (Cohen's d)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def mean_std(values: List[float]) -> Tuple[float, float]:
    """Return (mean, std) of a list of values."""
    arr = np.array(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else (float(np.mean(arr)), 0.0)


def bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (0.0, 0.0)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means.append(np.mean(sample))
    alpha = 1.0 - confidence
    lower = np.percentile(boot_means, 100 * alpha / 2)
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return (float(lower), float(upper))


def cohen_d(values_a: List[float], values_b: List[float]) -> float:
    """Cohen's d effect size for two independent samples."""
    a = np.array(values_a, dtype=np.float64)
    b = np.array(values_b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0
    pooled_std = np.sqrt(
        ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
        / (na + nb - 2)
    ) if (na + nb - 2) > 0 else 0.0
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def wilcoxon_signed_rank(
    values_a: List[float], values_b: List[float]
) -> Tuple[float, float]:
    """Wilcoxon signed-rank test for paired samples.

    Returns (statistic, p-value).  Uses scipy if available, otherwise
    returns (nan, nan) with a warning.
    """
    try:
        from scipy.stats import wilcoxon
        a = np.array(values_a, dtype=np.float64)
        b = np.array(values_b, dtype=np.float64)
        # Remove pairs where difference is zero
        diff = a - b
        mask = diff != 0
        if np.sum(mask) < 1:
            return (float("nan"), float("nan"))
        stat, p = wilcoxon(a[mask], b[mask])
        return (float(stat), float(p))
    except ImportError:
        return (float("nan"), float("nan"))


def compare_solvers(
    results_a: List[dict], results_b: List[dict], metric: str = "exact_value"
) -> dict:
    """Compare two lists of solver results on a given metric.

    Returns dict with mean/std for each, Cohen's d, Wilcoxon p-value,
    and which is better.
    """
    vals_a = [r[metric] for r in results_a if metric in r]
    vals_b = [r[metric] for r in results_b if metric in r]

    mean_a, std_a = mean_std(vals_a)
    mean_b, std_b = mean_std(vals_b)
    ci_a = bootstrap_ci(vals_a)
    ci_b = bootstrap_ci(vals_b)
    d = cohen_d(vals_a, vals_b)
    stat, p = wilcoxon_signed_rank(vals_a, vals_b)

    better = "A" if mean_a < mean_b else "B" if mean_b < mean_a else "tie"
    # For exact_value lower is better; for coverage higher is better.
    # Default: lower is better (cost-like metrics)
    if metric in ("weighted_coverage",):
        better = "A" if mean_a > mean_b else "B" if mean_b > mean_a else "tie"

    return {
        "metric": metric,
        "A_mean": mean_a,
        "A_std": std_a,
        "A_ci": ci_a,
        "B_mean": mean_b,
        "B_std": std_b,
        "B_ci": ci_b,
        "cohens_d": d,
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "significant": p < 0.05 if p == p else False,  # p != p checks NaN
        "better": better,
    }
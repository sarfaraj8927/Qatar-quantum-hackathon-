"""QUBO matrix construction for the probe-selection objective.

The QUBO minimizes:

    Q(x) = P_B * (sum_p c_p x_p - B)^2
         + rho * sum_p o_p x_p
         + gamma * sum_p (GC_p - GC_bar)^2 x_p
         + tau   * sum_p (Tm_p  - Tm_bar)^2 x_p
         - alpha * sum_t w_t * min(1, Cov_t)   [QUBO proxy: -alpha * Cov_t]
         + xi    * sum_t (Cov_t - 1)^2

where Cov_t = sum_p A_tp x_p, A_tp = 1 iff probe p overlaps target t.

The positive-part (x)_+ in the budget term is relaxed to the full square
(x)^2 so the objective stays quadratic.  The exact evaluator (objective.py)
computes min(1, Cov_t) and max(0, ...) exactly for reporting.

Expansion (dropping constants that do not affect optimisation):

Diagonal  Q[p,p] = P_B * c_p^2 - 2*P_B*B*c_p
                        + rho * o_p
                        + gamma * (GC_p - GC_bar)^2
                        + tau   * (Tm_p  - Tm_bar)^2
                        - alpha * sum_t w_t * A_tp
                        - xi    * sum_t A_tp

Off-diag  Q[p,q] = 2 * P_B * c_p * c_q
                 + 2 * xi * sum_t A_tp * A_tq     (p < q)

The returned matrix Q is upper-triangular (Q[p,q] for p<=q).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .data import Dataset, probe_means


@dataclass
class QuboConfig:
    """Penalty / reward coefficients for the QUBO."""

    P_B: float = 10.0   # budget feasibility penalty
    rho: float = 1.0    # off-target rate penalty
    gamma: float = 0.1  # GC deviation penalty
    tau: float = 0.1    # Tm deviation penalty
    alpha: float = 5.0  # coverage reward coefficient
    xi: float = 2.0     # over-coverage penalty

    @property
    def as_dict(self) -> Dict[str, float]:
        return {
            "P_B": self.P_B,
            "rho": self.rho,
            "gamma": self.gamma,
            "tau": self.tau,
            "alpha": self.alpha,
            "xi": self.xi,
        }


def build_qubo(
    ds: Dataset,
    A: np.ndarray,
    config: QuboConfig,
    budget: float | None = None,
) -> np.ndarray:
    """Construct the upper-triangular QUBO matrix Q (n_probes x n_probes).

    Parameters
    ----------
    ds : Dataset
        Loaded targets / probes / baseline.
    A : np.ndarray
        Coverage matrix of shape (n_targets, n_probes).
    config : QuboConfig
        Penalty / reward coefficients.
    budget : float, optional
        Sequencing budget B.  If None, uses the baseline cost from cover.csv
        so that the baseline solution is feasible.
    """
    n_probes = len(ds.probes)
    if budget is None:
        from .data import baseline_cost

        budget = baseline_cost(ds)

    gc_mean, tm_mean = probe_means(ds)

    # Per-probe aggregated coverage weights
    # wcov[p] = sum_t w_t * A[t,p]
    wcov = A.T @ np.array([t.clinical_weight for t in ds.targets])
    # ncov[p] = sum_t A[t,p]  (number of targets probe p covers)
    ncov = A.sum(axis=0)

    costs = np.array([p.cost for p in ds.probes])
    off_targets = np.array([p.off_target for p in ds.probes])
    gcs = np.array([p.GC for p in ds.probes])
    tms = np.array([p.Tm for p in ds.probes])

    Q = np.zeros((n_probes, n_probes), dtype=np.float64)

    # --- Diagonal terms ---
    # Budget linear: P_B * (c_p^2 - 2*B*c_p)
    diag = config.P_B * (costs**2 - 2.0 * budget * costs)
    # Off-target linear: rho * o_p
    diag += config.rho * off_targets
    # GC deviation linear: gamma * (GC_p - GC_bar)^2
    diag += config.gamma * (gcs - gc_mean) ** 2
    # Tm deviation linear: tau * (Tm_p - Tm_bar)^2
    diag += config.tau * (tms - tm_mean) ** 2
    # Coverage reward linear: -alpha * sum_t w_t * A[t,p]
    diag -= config.alpha * wcov
    # Over-coverage linear: -xi * sum_t A[t,p]
    diag -= config.xi * ncov

    np.fill_diagonal(Q, diag)

    # --- Off-diagonal terms (upper triangle only) ---
    # Budget quadratic: 2 * P_B * c_p * c_q
    # Over-coverage quadratic: 2 * xi * sum_t A[t,p] * A[t,q]
    cost_outer = np.outer(costs, costs)  # c_p * c_q
    cover_outer = A.T @ A  # sum_t A[t,p] * A[t,q]

    off_diag = 2.0 * config.P_B * cost_outer + 2.0 * config.xi * cover_outer

    # Write only upper triangle (p < q), diagonal already set
    iu = np.triu_indices(n_probes, k=1)
    Q[iu] = off_diag[iu]

    # Symmetrise for convenience: Q[p,q] = Q[q,p] = same value.
    # The quadratic form x^T Q x with symmetric Q gives 2*Q[p,q]*x_p*x_q
    # for p!=q, which double-counts vs our upper-triangular convention.
    # To keep x^T Q x consistent with the upper-triangular Q above, we use
    # the upper-triangular Q directly in x^T Q x (no doubling).
    # Here we store the upper-triangular matrix; callers use qform() below.

    return Q


def qform(Q: np.ndarray, x: np.ndarray) -> float:
    """Evaluate x^T Q x using the upper-triangular convention.

    For binary x, this equals sum_p Q[p,p]*x_p + sum_{p<q} Q[p,q]*x_p*x_q.
    """
    return float(x @ Q @ x)


def qubo_constant(ds: Dataset, A: np.ndarray, config: QuboConfig, budget: float) -> float:
    """Constant terms dropped from the QUBO (for reporting only).

    Returns P_B * B^2 + xi * n_targets.
    """
    n_targets = len(ds.targets)
    return config.P_B * budget**2 + config.xi * n_targets
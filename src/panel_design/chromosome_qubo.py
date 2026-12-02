"""Chromosome-local QUBO builder with Lagrange multiplier.

Builds Q_k(x^(k)) for each chromosome subproblem, including the
Lagrange multiplier term for budget coupling:

    Q_k(x^(k)) = rho * sum o_p x_p
               + gamma * sum (GC_p - GC_bar)^2 x_p
               + tau   * sum (Tm_p  - Tm_bar)^2 x_p
               - alpha * sum_t w_t * Cov_t     [linear proxy for min(1,Cov)]
               + xi    * sum_t (Cov_t - 1)^2
               + lambda * sum_p c_p x_p        [Lagrange multiplier term]

The global budget penalty P_B * (sum_k C_k(x^(k)) - B)_+^2 is handled
at the coordinator level via the Lagrangian lambda update.

Returns upper-triangular Q matrix per chromosome.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .chromosome_partition import ChromosomeData, PartitionedDataset
from .qubo import QuboConfig


@dataclass
class ChromosomeQubo:
    """QUBO matrix and metadata for a single chromosome subproblem."""

    chr: str
    Q: np.ndarray  # shape (n_probes, n_probes), upper triangular
    constant: float  # constant term dropped from QUBO
    probe_ids: list
    target_ids: list
    n_probes: int
    n_targets: int
    lambda_val: float  # Lagrange multiplier used


def build_chromosome_qubo(
    cd: ChromosomeData,
    config: QuboConfig,
    lambda_val: float,
    gc_mean: float,
    tm_mean: float,
) -> ChromosomeQubo:
    """Build the chromosome-local QUBO matrix Q_k.

    Q_k(x^(k)) = rho * sum o_p x_p
               + gamma * sum (GC_p - GC_bar)^2 x_p
               + tau   * sum (Tm_p  - Tm_bar)^2 x_p
               - alpha * sum_t w_t * Cov_t     [linear proxy]
               + xi    * sum_t (Cov_t - 1)^2
               + lambda * sum_p c_p x_p        [Lagrange multiplier term]

    Returns upper-triangular Q matrix.
    """
    n_probes = cd.n_probes
    n_targets = cd.n_targets
    A = cd.coverage_matrix  # (n_targets, n_probes)

    costs = cd.probe_costs
    off_targets = cd.probe_off_targets
    gcs = cd.probe_gcs
    tms = cd.probe_tms
    target_weights = cd.target_weights

    Q = np.zeros((n_probes, n_probes), dtype=np.float64)

    # Per-probe aggregated coverage weights
    wcov = A.T @ target_weights  # sum_t w_t * A[t,p]
    ncov = A.sum(axis=0)         # sum_t A[t,p]

    # --- Diagonal terms ---
    diag = config.rho * off_targets
    diag += config.gamma * (gcs - gc_mean) ** 2
    diag += config.tau * (tms - tm_mean) ** 2
    diag -= config.alpha * wcov
    diag -= config.xi * ncov
    diag += lambda_val * costs  # Lagrange multiplier term for budget coupling

    np.fill_diagonal(Q, diag)

    # --- Off-diagonal terms (upper triangle only) ---
    # Over-coverage quadratic: 2 * xi * sum_t A[t,p] * A[t,q]
    cover_outer = A.T @ A  # sum_t A[t,p] * A[t,q]
    off_diag = 2.0 * config.xi * cover_outer

    iu = np.triu_indices(n_probes, k=1)
    Q[iu] = off_diag[iu]

    # Constant term (dropped from QUBO but tracked for reporting)
    # sum_t 1^2 = n_targets comes from expanding sum_t (Cov_t - 1)^2
    constant = config.xi * n_targets

    return ChromosomeQubo(
        chr=cd.chr,
        Q=Q,
        constant=constant,
        probe_ids=cd.probe_ids,
        target_ids=cd.target_ids,
        n_probes=n_probes,
        n_targets=n_targets,
        lambda_val=lambda_val,
    )


def build_all_chromosome_qubos(
    dataset: PartitionedDataset,
    config: QuboConfig,
    lambda_val: float,
    gc_mean: float,
    tm_mean: float,
) -> Dict[str, ChromosomeQubo]:
    """Build QUBO matrices for all chromosomes with the same lambda."""
    qubos: Dict[str, ChromosomeQubo] = {}
    for chr in dataset.chromosomes:
        cd = dataset.chr_data[chr]
        qubos[chr] = build_chromosome_qubo(
            cd, config, lambda_val, gc_mean, tm_mean,
        )
    return qubos


def qubo_value(Q: np.ndarray, selected_indices: list) -> float:
    """Evaluate x^T Q x for a selection of probe indices (upper-triangular convention)."""
    x = np.zeros(Q.shape[0], dtype=np.float64)
    for i in selected_indices:
        x[i] = 1.0
    return float(x @ Q @ x)

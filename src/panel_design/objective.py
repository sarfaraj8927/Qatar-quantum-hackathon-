"""Exact objective evaluation and metrics for probe-selection solutions.

Computes the QUBO objective *exactly* (with min(1, Cov_t) and max(0, ...))
plus all evaluation metrics required by the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from .data import Dataset, Probe, Target


@dataclass
class Solution:
    """A probe-selection solution."""

    selected_probe_ids: Set[str]
    solver: str
    instance: str  # "full" or "reduced"
    novelty: bool = False
    stage: int = 0
    qubo_value: float = 0.0  # QUBO objective value (quadratic surrogate)
    exact_value: float = 0.0  # Exact objective value (with min(1, Cov_t), (+)^2)

    # Metrics
    weighted_coverage: float = 0.0
    total_cost: float = 0.0
    budget: float = 0.0
    budget_utilization: float = 0.0
    uncovered_target_count: int = 0
    uncovered_weighted_sum: float = 0.0
    uncovered_target_ids: List[str] = field(default_factory=list)
    gc_deviation: float = 0.0
    tm_deviation: float = 0.0
    num_probes: int = 0
    coverage_vector: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict:
        return {
            "solver": self.solver,
            "instance": self.instance,
            "novelty": self.novelty,
            "stage": self.stage,
            "qubo_value": self.qubo_value,
            "exact_value": self.exact_value,
            "weighted_coverage": self.weighted_coverage,
            "total_cost": self.total_cost,
            "budget": self.budget,
            "budget_utilization": self.budget_utilization,
            "uncovered_target_count": self.uncovered_target_count,
            "uncovered_weighted_sum": self.uncovered_weighted_sum,
            "uncovered_target_ids": self.uncovered_target_ids,
            "gc_deviation": self.gc_deviation,
            "tm_deviation": self.tm_deviation,
            "num_probes": self.num_probes,
            "selected_probe_ids": sorted(self.selected_probe_ids),
        }


class ObjectiveEvaluator:
    """Exact objective evaluation and metric computation."""

    def __init__(
        self,
        ds: Dataset,
        A: np.ndarray,
        config,
        budget: float,
    ) -> None:
        self.ds = ds
        self.A = A  # (n_targets, n_probes)
        self.config = config
        self.budget = budget

        self.probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
        self.target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}

        self.costs = np.array([p.cost for p in ds.probes])
        self.off_targets = np.array([p.off_target for p in ds.probes])
        self.gcs = np.array([p.GC for p in ds.probes])
        self.tms = np.array([p.Tm for p in ds.probes])
        self.target_weights = np.array([t.clinical_weight for t in ds.targets])

        self.gc_mean = float(np.mean(self.gcs))
        self.tm_mean = float(np.mean(self.tms))

        self.total_weight = float(np.sum(self.target_weights))

    def _x_vector(self, selected_ids: Set[str]) -> np.ndarray:
        """Convert selected probe IDs to a binary vector."""
        x = np.zeros(len(self.ds.probes), dtype=np.float64)
        for pid in selected_ids:
            if pid in self.probe_id_to_idx:
                x[self.probe_id_to_idx[pid]] = 1.0
        return x

    def evaluate(self, selected_ids: Set[str], solver: str = "unknown",
                 instance: str = "full", novelty: bool = False,
                 stage: int = 0) -> Solution:
        """Evaluate a solution exactly and compute all metrics."""
        x = self._x_vector(selected_ids)
        cov = self.A @ x  # Cov_t for each target

        # --- QUBO value (quadratic surrogate) ---
        # We compute this via the QUBO matrix if available, but here we
        # compute the quadratic surrogate directly:
        #   Q_quad(x) = P_B * (sum c x - B)^2
        #             + rho * sum o x
        #             + gamma * sum (GC-GCbar)^2 x
        #             + tau * sum (Tm-Tmbar)^2 x
        #             - alpha * sum w_t * Cov_t        [proxy for min(1,Cov)]
        #             + xi * sum (Cov_t - 1)^2
        total_cost = float(np.sum(self.costs * x))
        budget_violation = total_cost - self.budget
        budget_term = self.config.P_B * (budget_violation ** 2)

        off_target_term = self.config.rho * float(np.sum(self.off_targets * x))
        gc_dev = float(np.sum((self.gcs - self.gc_mean) ** 2 * x))
        tm_dev = float(np.sum((self.tms - self.tm_mean) ** 2 * x))
        gc_term = self.config.gamma * gc_dev
        tm_term = self.config.tau * tm_dev

        # Coverage proxy (linear in Cov): -alpha * sum w_t * Cov_t
        coverage_proxy = -self.config.alpha * float(np.sum(self.target_weights * cov))

        # Over-coverage: xi * sum (Cov_t - 1)^2
        over_cov = self.config.xi * float(np.sum((cov - 1.0) ** 2))

        qubo_value = (
            budget_term + off_target_term + gc_term + tm_term
            + coverage_proxy + over_cov
        )

        # --- Exact objective ---
        # min(1, Cov_t) exact
        min_cov = np.minimum(1.0, cov)
        exact_coverage_reward = -self.config.alpha * float(
            np.sum(self.target_weights * min_cov)
        )
        # max(0, total_cost - B)^2 exact
        budget_violation_pos = max(0.0, total_cost - self.budget)
        exact_budget_term = self.config.P_B * (budget_violation_pos ** 2)

        exact_value = (
            exact_budget_term + off_target_term + gc_term + tm_term
            + exact_coverage_reward + over_cov
        )

        # --- Metrics ---
        weighted_coverage = float(
            np.sum(self.target_weights * min_cov) / self.total_weight
        )
        uncovered_mask = cov < 1.0  # target not covered by any selected probe
        uncovered_target_ids = [
            self.ds.targets[i].target_id
            for i in np.where(uncovered_mask)[0]
        ]
        uncovered_weighted_sum = float(
            np.sum(self.target_weights[uncovered_mask])
        )

        budget_utilization = total_cost / self.budget if self.budget > 0 else 0.0

        return Solution(
            selected_probe_ids=set(selected_ids),
            solver=solver,
            instance=instance,
            novelty=novelty,
            stage=stage,
            qubo_value=qubo_value,
            exact_value=exact_value,
            weighted_coverage=weighted_coverage,
            total_cost=total_cost,
            budget=self.budget,
            budget_utilization=budget_utilization,
            uncovered_target_count=len(uncovered_target_ids),
            uncovered_weighted_sum=uncovered_weighted_sum,
            uncovered_target_ids=uncovered_target_ids,
            gc_deviation=gc_dev,
            tm_deviation=tm_dev,
            num_probes=int(np.sum(x)),
            coverage_vector=cov,
        )

    def qubo_matrix_value(self, Q: np.ndarray, selected_ids: Set[str]) -> float:
        """Evaluate x^T Q x for a solution."""
        x = self._x_vector(selected_ids)
        return float(x @ Q @ x)
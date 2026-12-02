"""Greedy weighted set cover solver."""

from __future__ import annotations

import time
from typing import Set

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig
from .base import BaseSolver, SolverResult


class GreedySolver(BaseSolver):
    """Greedy weighted set cover.

    Iteratively picks the probe with the best cost-effectiveness ratio:
        sum(weights of newly covered targets) / cost
    Stops when all targets are covered or no affordable probe can cover a new target.
    """

    def __init__(self, seed: int = 42):
        super().__init__("greedy", seed)

    def solve(
        self,
        ds: Dataset,
        A: np.ndarray,
        evaluator: ObjectiveEvaluator,
        config: QuboConfig,
        budget: float,
    ) -> SolverResult:
        t0 = time.time()
        n_targets = len(ds.targets)
        n_probes = len(ds.probes)

        target_weights = np.array([t.clinical_weight for t in ds.targets])
        costs = np.array([p.cost for p in ds.probes])

        covered = np.zeros(n_targets, dtype=bool)
        selected: Set[str] = set()
        remaining = budget

        # Precompute coverage sets per probe
        probe_covers: list[Set[int]] = []
        for pi in range(n_probes):
            probe_covers.append({ti for ti in range(n_targets) if A[ti, pi] > 0.5})

        convergence = []

        while True:
            best_pi = -1
            best_score = -1.0

            for pi in range(n_probes):
                pid = ds.probes[pi].probe_id
                if pid in selected:
                    continue
                if costs[pi] > remaining + 1e-9:
                    continue
                newly = [ti for ti in probe_covers[pi] if not covered[ti]]
                if not newly:
                    continue
                newly_weight = float(np.sum(target_weights[newly]))
                cost = costs[pi]
                score = newly_weight / cost if cost > 0 else float("inf")

                if score > best_score:
                    best_score = score
                    best_pi = pi

            if best_pi < 0:
                break

            pid = ds.probes[best_pi].probe_id
            selected.add(pid)
            remaining -= costs[best_pi]
            for ti in probe_covers[best_pi]:
                covered[ti] = True

            # Record convergence (exact value so far)
            sol_so_far = evaluator.evaluate(selected, solver="greedy", instance="full")
            convergence.append(sol_so_far.exact_value)

        sol = evaluator.evaluate(
            selected, solver="greedy", instance="full", novelty=False, stage=0
        )
        runtime = time.time() - t0

        return SolverResult(
            solution=sol,
            solver_name="greedy",
            instance_type="full",
            n_qubits=n_probes,
            runtime_seconds=runtime,
            convergence_curve=convergence,
        )
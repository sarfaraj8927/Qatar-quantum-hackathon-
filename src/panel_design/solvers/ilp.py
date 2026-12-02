"""ILP optimal baseline solver using scipy.optimize.milp.

Formulates probe selection as a mixed-integer linear program:

    minimize  sum_p cost_p * x_p
    subject to:
        sum_p A_tp * x_p >= 1     for all targets t  (full coverage)
        sum_p cost_p * x_p <= B                                    (budget)
        x_p in {0, 1}                                               (binary)

This provides the optimal cost-constrained coverage solution as a
classical baseline for comparison with QUBO-based solvers.
"""

from __future__ import annotations

import time
from typing import Set

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig
from .base import BaseSolver, SolverResult


class ILPSolver(BaseSolver):
    """Integer Linear Programming optimal baseline via scipy.optimize.milp."""

    def __init__(self, seed: int = 42, time_limit: int = 300):
        super().__init__("ilp", seed)
        self.time_limit = time_limit

    def solve(
        self,
        ds: Dataset,
        A: np.ndarray,
        evaluator: ObjectiveEvaluator,
        config: QuboConfig,
        budget: float,
    ) -> SolverResult:
        t0 = time.time()
        n_probes = len(ds.probes)
        n_targets = len(ds.targets)

        costs = np.array([p.cost for p in ds.probes])

        # Objective: minimize total cost
        c = costs.copy()

        # Constraints matrix (n_targets + 1 rows, n_probes cols)
        # Row 0..n_targets-1: coverage (A_tp * x_p >= 1)
        # Row n_targets: budget (cost_p * x_p <= B)
        A_ub = []
        b_ub = []
        # Coverage: -A * x <= -1  (convert >= to <=)
        A_ub.append(-A)
        b_ub.append(-np.ones(n_targets))
        # Budget: costs * x <= B
        A_ub.append(costs.reshape(1, -1))
        b_ub.append(np.array([budget]))

        A_constraints = np.vstack(A_ub)
        b_constraints = np.concatenate(b_ub)

        constraints = LinearConstraint(
            A_constraints,
            lb=-np.inf * np.ones(len(b_constraints)),
            ub=b_constraints,
        )

        # Bounds: 0 <= x <= 1
        bounds = Bounds(np.zeros(n_probes), np.ones(n_probes))

        # Integrality: all binary
        integrality = np.ones(n_probes)

        options = {
            "time_limit": self.time_limit,
            "mip_rel_gap": 0.0,
        }

        try:
            result = milp(
                c=c,
                constraints=constraints,
                bounds=bounds,
                integrality=integrality,
                options=options,
            )
        except Exception as e:
            sol = evaluator.evaluate(
                set(), solver="ilp", instance="full", novelty=False, stage=0
            )
            return SolverResult(
                solution=sol,
                solver_name="ilp",
                instance_type="full",
                n_qubits=n_probes,
                runtime_seconds=time.time() - t0,
                metadata={"skipped": True, "reason": str(e)},
            )

        status = result.message
        selected: Set[str] = set()

        if result.x is not None:
            for i in range(n_probes):
                if result.x[i] > 0.5:
                    selected.add(ds.probes[i].probe_id)

        sol = evaluator.evaluate(
            selected, solver="ilp", instance="full", novelty=False, stage=0
        )
        runtime = time.time() - t0

        return SolverResult(
            solution=sol,
            solver_name="ilp",
            instance_type="full",
            n_qubits=n_probes,
            runtime_seconds=runtime,
            metadata={
                "status": status,
                "success": bool(result.success),
                "objective": float(result.fun) if result.fun is not None else None,
            },
        )
"""Simulated annealing and quantum-inspired annealing solvers."""

from __future__ import annotations

import math
import random
import time
from typing import Set

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig, qform
from .base import BaseSolver, SolverResult


class AnnealingSolver(BaseSolver):
    """Simulated annealing on the QUBO energy landscape.

    State: binary vector x of length n_probes.
    Move: flip a single bit.
    Acceptance: Metropolis with geometric temperature schedule.
    """

    def __init__(
        self,
        name: str = "simulated_annealing",
        seed: int = 42,
        n_steps: int = 30000,
        t0: float = 10.0,
        t1: float = 0.01,
    ):
        super().__init__(name, seed)
        self.n_steps = n_steps
        self.t0 = t0
        self.t1 = t1

    def _greedy_seed(
        self, ds: Dataset, A: np.ndarray, budget: float
    ) -> tuple[Set[str], np.ndarray]:
        """Build an initial feasible solution via greedy seeding."""
        n_targets = len(ds.targets)
        n_probes = len(ds.probes)
        target_weights = np.array([t.clinical_weight for t in ds.targets])
        costs = np.array([p.cost for p in ds.probes])

        covered = np.zeros(n_targets, dtype=bool)
        selected: Set[str] = set()
        remaining = budget

        probe_covers: list[Set[int]] = []
        for pi in range(n_probes):
            probe_covers.append({ti for ti in range(n_targets) if A[ti, pi] > 0.5})

        while True:
            best_pi = -1
            best_ratio = -1.0
            for pi in range(n_probes):
                pid = ds.probes[pi].probe_id
                if pid in selected:
                    continue
                if costs[pi] > remaining + 1e-9:
                    continue
                newly = [ti for ti in probe_covers[pi] if not covered[ti]]
                if not newly:
                    continue
                ratio = float(np.sum(target_weights[newly])) / costs[pi] if costs[pi] > 0 else float("inf")
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pi = pi
            if best_pi < 0:
                break
            selected.add(ds.probes[best_pi].probe_id)
            remaining -= costs[best_pi]
            for ti in probe_covers[best_pi]:
                covered[ti] = True

        probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
        x = np.zeros(n_probes, dtype=np.float64)
        for pid in selected:
            if pid in probe_id_to_idx:
                x[probe_id_to_idx[pid]] = 1.0
        return selected, x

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
        rng = random.Random(self.seed)
        Q = self._build_qubo(ds, A, config, budget)

        # Greedy seed
        initial_ids, x0 = self._greedy_seed(ds, A, budget)

        cur_x = x0.copy()
        cur_e = qform(Q, cur_x)
        best_x = cur_x.copy()
        best_e = cur_e
        convergence = [cur_e]

        probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
        costs = np.array([p.cost for p in ds.probes])

        for step in range(self.n_steps):
            T = self.t0 * (self.t1 / self.t0) ** (step / max(1, self.n_steps - 1))
            pi = rng.randrange(n_probes)
            new_x = cur_x.copy()
            new_x[pi] = 1.0 - new_x[pi]

            new_e = qform(Q, new_x)
            delta = new_e - cur_e

            if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
                cur_x = new_x
                cur_e = new_e
                if new_e < best_e:
                    best_x = new_x.copy()
                    best_e = new_e

            if step % max(1, self.n_steps // 20) == 0:
                convergence.append(cur_e)

        selected = {
            ds.probes[i].probe_id
            for i in range(n_probes)
            if best_x[i] > 0.5
        }

        sol = evaluator.evaluate(
            selected, solver=self.name, instance="full", novelty=False, stage=0
        )
        runtime = time.time() - t0

        return SolverResult(
            solution=sol,
            solver_name=self.name,
            instance_type="full",
            n_qubits=n_probes,
            runtime_seconds=runtime,
            convergence_curve=convergence,
        )

    def _build_qubo(
        self, ds: Dataset, A: np.ndarray, config: QuboConfig, budget: float
    ) -> np.ndarray:
        from ..qubo import build_qubo
        return build_qubo(ds, A, config, budget)


class QuantumInspiredAnnealingSolver(AnnealingSolver):
    """Quantum-inspired simulated annealing.

    Longer schedule with wider temperature range to simulate
    quantum tunneling via occasional large jumps (bit flips at high T).
    """

    def __init__(self, seed: int = 42, n_steps: int = 60000, t0: float = 20.0, t1: float = 0.001):
        super().__init__("quantum_inspired_sa", seed, n_steps, t0, t1)
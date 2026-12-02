"""QAOA solver using Qiskit 2.x (reduced instance only).

Implements QAOA manually using Qiskit 2.x primitives:
- QAOAAnsatz for the parameterized circuit
- StatevectorEstimator for expectation values
- scipy.optimize.minimize for the classical optimizer

Only feasible for reduced instances (<= ~30 qubits). The full 260-probe
instance is solved by classical solvers; QAOA runs on a problem-specific
reduced instance.
"""

from __future__ import annotations

import time
from typing import Optional, Set

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig, build_qubo, qform, qubo_constant
from .base import BaseSolver, SolverResult


class QAOASolver(BaseSolver):
    """QAOA on Qiskit statevector simulator (reduced instance only)."""

    def __init__(
        self,
        seed: int = 42,
        p_layers: int = 2,
        shots: int = 2048,
        max_qubits: int = 20,
    ):
        super().__init__("qaoa", seed)
        self.p_layers = p_layers
        self.shots = shots
        self.max_qubits = max_qubits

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

        # Build reduced instance
        red_indices = self._select_reduced_probes(ds, A)
        red_n = len(red_indices)

        if red_n < 2 or red_n > self.max_qubits:
            sol = evaluator.evaluate(
                set(), solver="qaoa", instance="reduced", novelty=False, stage=0
            )
            return SolverResult(
                solution=sol,
                solver_name="qaoa",
                instance_type="reduced",
                n_qubits=0,
                runtime_seconds=time.time() - t0,
                metadata={
                    "skipped": True,
                    "reason": f"instance size {red_n} outside [2, {self.max_qubits}]",
                },
            )

        red_Q = build_qubo(ds, A, config, budget)[np.ix_(red_indices, red_indices)]

        # Run QAOA
        result = self._run_qaoa(red_Q, red_n)

        # Map best bitstring back to full probe set
        selected_full = self._bitstring_to_probes(ds, red_indices, result["bitstring"])

        sol = evaluator.evaluate(
            selected_full, solver="qaoa", instance="reduced", novelty=False, stage=0
        )
        runtime = time.time() - t0

        return SolverResult(
            solution=sol,
            solver_name="qaoa",
            instance_type="reduced",
            n_qubits=red_n,
            runtime_seconds=runtime,
            qubo_matrix=red_Q,
            qubo_constant=qubo_constant(ds, A, config, budget),
            convergence_curve=result.get("convergence", []),
            metadata={
                "reduced_indices": red_indices,
                "optimal_value": result.get("optimal_value"),
                "error": result.get("error"),
            },
        )

    # ------------------------------------------------------------------
    # Reduced instance selection
    # ------------------------------------------------------------------
    def _select_reduced_probes(self, ds: Dataset, A: np.ndarray) -> list[int]:
        """Select a reduced probe subset for QAOA.

        For each target, keep the top-3 cheapest covering probes plus the
        top-1 by clinical weight. Union across all targets, cap at max_qubits.
        """
        n_targets = len(ds.targets)
        n_probes = len(ds.probes)
        costs = np.array([p.cost for p in ds.probes])

        selected: set[int] = set()

        for ti in range(n_targets):
            covering = [pi for pi in range(n_probes) if A[ti, pi] > 0.5]
            if not covering:
                continue
            covering_sorted = sorted(covering, key=lambda pi: costs[pi])
            for pi in covering_sorted[:3]:
                selected.add(pi)
            selected.add(covering_sorted[0])

        if len(selected) > self.max_qubits:
            sorted_by_cost = sorted(selected, key=lambda pi: costs[pi])
            selected = set(sorted_by_cost[: self.max_qubits])

        return sorted(selected)

    # ------------------------------------------------------------------
    # QAOA execution (Qiskit 2.x)
    # ------------------------------------------------------------------
    def _run_qaoa(self, Q: np.ndarray, n_qubits: int) -> dict:
        """Run QAOA using Qiskit 2.x primitives."""
        try:
            from qiskit.circuit.library import QAOAAnsatz
            from qiskit.primitives import StatevectorEstimator
        except ImportError as e:
            return {
                "bitstring": [0] * n_qubits,
                "optimal_value": float("inf"),
                "convergence": [],
                "error": f"Qiskit import error: {e}",
            }

        from scipy.optimize import minimize

        # Build cost operator (Pauli sum)
        cost_op = self._qubo_to_pauli(Q)

        estimator = StatevectorEstimator()

        # Initial parameters
        init_params = np.zeros(2 * self.p_layers)
        init_params[: self.p_layers] = 0.5  # betas (mixer)
        init_params[self.p_layers :] = 1.0  # gammas (cost)

        convergence = []

        def objective(params):
            try:
                qc = QAOAAnsatz(cost_op, reps=self.p_layers)
                bound = qc.assign_parameters(params)
                # Qiskit 2.x: EstimatorPub = (circuit, observable)
                pubs = [(bound, cost_op)]
                res = estimator.run(pubs).result()
                val = float(res[0].data.evs)
                convergence.append(val)
                return val
            except Exception as e:
                convergence.append(float("inf"))
                return float("inf")

        try:
            opt_result = minimize(
                objective,
                init_params,
                method="COBYLA",
                options={"maxiter": 50, "disp": False},
            )
            optimal_params = opt_result.x
            optimal_value = opt_result.fun
        except Exception as e:
            optimal_params = init_params
            optimal_value = float("inf")

        # Sample from optimal circuit to get bitstring
        try:
            from qiskit.primitives import StatevectorSampler
            qc = QAOAAnsatz(cost_op, reps=self.p_layers)
            bound = qc.assign_parameters(optimal_params)
            bound.measure_all()
            sampler = StatevectorSampler()
            pubs = [(bound,)]
            sampler_result = sampler.run(pubs, shots=self.shots).result()
            quasi = sampler_result[0].data.meas.get_counts()

            best_bits = [0] * n_qubits
            best_e = float("inf")

            for bitstring, count in quasi.items():
                bits = [int(b) for b in reversed(bitstring)]
                if len(bits) != n_qubits:
                    continue
                xv = np.array(bits, dtype=np.float64)
                e = float(xv @ Q @ xv)
                if e < best_e:
                    best_e = e
                    best_bits = bits
        except Exception:
            best_bits = [0] * n_qubits

        return {
            "bitstring": best_bits,
            "optimal_value": float(optimal_value),
            "convergence": convergence,
        }

    # ------------------------------------------------------------------
    # QUBO -> Pauli operator
    # ------------------------------------------------------------------
    def _qubo_to_pauli(self, Q: np.ndarray):
        """Convert upper-triangular QUBO to Qiskit SparsePauliOp."""
        from qiskit.quantum_info import SparsePauliOp
        from collections import defaultdict

        n = Q.shape[0]
        coeff_map: dict = defaultdict(float)

        # Diagonal: Q_pp * x_p -> Q_pp * (1 - Z_p) / 2
        for i in range(n):
            coeff = Q[i, i] / 2.0
            if abs(coeff) > 1e-12:
                z_str = ["I"] * n
                z_str[i] = "Z"
                coeff_map["".join(z_str)] -= coeff
                coeff_map["I" * n] += coeff

        # Off-diagonal: Q_pq * x_p * x_q -> Q_pq * (1-Z_p)(1-Z_q) / 4
        for i in range(n):
            for j in range(i + 1, n):
                coeff = Q[i, j] / 4.0
                if abs(coeff) > 1e-10:
                    coeff_map["I" * n] += coeff

                    zi = ["I"] * n
                    zi[i] = "Z"
                    coeff_map["".join(zi)] -= coeff

                    zj = ["I"] * n
                    zj[j] = "Z"
                    coeff_map["".join(zj)] -= coeff

                    zij = ["I"] * n
                    zij[i] = "Z"
                    zij[j] = "Z"
                    coeff_map["".join(zij)] += coeff

        labels = []
        coeffs = []
        for label, coeff in coeff_map.items():
            if abs(coeff) > 1e-10:
                labels.append(label)
                coeffs.append(coeff)

        if not labels:
            labels = ["I" * n]
            coeffs = [0.0]

        return SparsePauliOp(labels, np.array(coeffs, dtype=np.float64))

    # ------------------------------------------------------------------
    # Map bitstring back to full probe set
    # ------------------------------------------------------------------
    def _bitstring_to_probes(
        self, ds: Dataset, red_indices: list[int], bitstring: list[int]
    ) -> Set[str]:
        selected = set()
        for i, pi in enumerate(red_indices):
            if i < len(bitstring) and bitstring[i] > 0:
                selected.add(ds.probes[pi].probe_id)
        return selected
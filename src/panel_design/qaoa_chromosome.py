"""QAOA solver for chromosome subproblems (≤15 qubits) with classical fallback.

Solves each chromosome subproblem independently:
- ≤15 qubits: Qiskit 2.x QAOA on StatevectorEstimator with COBYLA optimizer
- >15 qubits (e.g. chr18 with 19 probes): classical ILP fallback via scipy.optimize.milp

Returns bitstring → selected probe mapping per chromosome.
"""

from __future__ import annotations

import time
from typing import List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from .chromosome_partition import ChromosomeData
from .chromosome_qubo import ChromosomeQubo


def _build_pauli_from_qubo(Q: np.ndarray):
    """Convert upper-triangular QUBO to Qiskit SparsePauliOp cost Hamiltonian.

    Mapping: x = (1 - Z) / 2, so x^T Q x -> Pauli sum
    """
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

    # Off-diagonal: Q_pq * x_p * x_q -> Q_pq * (1 - Z_p)(1 - Z_q) / 4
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
            coeffs.append(float(coeff))

    if not labels:
        labels = ["I" * n]
        coeffs = [0.0]

    return SparsePauliOp(labels, np.array(coeffs, dtype=np.float64))


def solve_chromosome_qaoa(
    qubo: ChromosomeQubo,
    p_layers: int = 1,
    shots: int = 256,
    maxiter: int = 20,
    seed: int = 42,
) -> dict:
    """Solve a chromosome QUBO using QAOA on Qiskit statevector simulator.

    Only for n_qubits ≤ 15. For larger problems, callers should use
    solve_chromosome_classical() instead.

    Returns dict with:
        - bitstring: list of 0/1 for each probe
        - selected_probe_ids: list of probe IDs selected
        - qubo_value: x^T Q x value
        - optimal_value: optimizer's best value
        - convergence: list of objective values during optimization
        - n_qubits: number of qubits
        - runtime_seconds: solve time
        - error: error message if any
    """
    t0 = time.time()
    n_qubits = qubo.n_probes

    if n_qubits == 0:
        return {
            "bitstring": [],
            "selected_probe_ids": [],
            "qubo_value": 0.0,
            "optimal_value": 0.0,
            "convergence": [],
            "n_qubits": 0,
            "runtime_seconds": time.time() - t0,
            "error": None,
        }

    if n_qubits > 15:
        return {
            "bitstring": [0] * n_qubits,
            "selected_probe_ids": [],
            "qubo_value": float("inf"),
            "optimal_value": float("inf"),
            "convergence": [],
            "n_qubits": n_qubits,
            "runtime_seconds": time.time() - t0,
            "error": f"Too many qubits: {n_qubits} > 15",
        }

    try:
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    except ImportError as e:
        return {
            "bitstring": [0] * n_qubits,
            "selected_probe_ids": [],
            "qubo_value": float("inf"),
            "optimal_value": float("inf"),
            "convergence": [],
            "n_qubits": n_qubits,
            "runtime_seconds": time.time() - t0,
            "error": f"Qiskit import error: {e}",
        }

    from scipy.optimize import minimize

    # Build cost operator
    cost_op = _build_pauli_from_qubo(qubo.Q)

    # Build QAOA ansatz ONCE - reuse across all COBYLA iterations
    # This is the key optimization: previously QAOAAnsatz was rebuilt
    # on every objective call, which was extremely slow.
    qaoa_ansatz = QAOAAnsatz(cost_op, reps=p_layers)
    estimator = StatevectorEstimator()

    # Initial parameters
    init_params = np.zeros(2 * p_layers)
    init_params[:p_layers] = 0.5  # betas (mixer)
    init_params[p_layers:] = 1.0  # gammas (cost)

    convergence = []

    def objective(params):
        try:
            # Only assign parameters - do NOT rebuild the circuit
            bound = qaoa_ansatz.assign_parameters(params)
            pubs = [(bound, cost_op)]
            res = estimator.run(pubs).result()
            val = float(res[0].data.evs)
            convergence.append(val)
            return val
        except Exception:
            convergence.append(float("inf"))
            return float("inf")

    try:
        opt_result = minimize(
            objective,
            init_params,
            method="COBYLA",
            options={"maxiter": maxiter, "disp": False},
        )
        optimal_params = opt_result.x
        optimal_value = float(opt_result.fun)
    except Exception as e:
        optimal_params = init_params
        optimal_value = float("inf")

    # Sample from optimal circuit to get bitstring
    try:
        # Build sampling circuit once with optimal parameters
        bound = qaoa_ansatz.assign_parameters(optimal_params)
        bound.measure_all()
        sampler = StatevectorSampler()
        pubs = [(bound,)]
        sampler_result = sampler.run(pubs, shots=shots).result()
        quasi = sampler_result[0].data.meas.get_counts()

        best_bits = [0] * n_qubits
        best_e = float("inf")

        for bitstring, count in quasi.items():
            bits = [int(b) for b in reversed(bitstring)]
            if len(bits) != n_qubits:
                continue
            xv = np.array(bits, dtype=np.float64)
            e = float(xv @ qubo.Q @ xv)
            if e < best_e:
                best_e = e
                best_bits = bits
    except Exception:
        best_bits = [0] * n_qubits

    # Map to probe IDs
    selected_ids = [
        qubo.probe_ids[i]
        for i in range(n_qubits)
        if i < len(best_bits) and best_bits[i] > 0
    ]

    # Compute QUBO value for the selected bitstring
    xv = np.array(best_bits, dtype=np.float64)
    qubo_val = float(xv @ qubo.Q @ xv)

    return {
        "bitstring": best_bits,
        "selected_probe_ids": selected_ids,
        "qubo_value": qubo_val,
        "optimal_value": optimal_value,
        "convergence": convergence,
        "n_qubits": n_qubits,
        "runtime_seconds": time.time() - t0,
        "error": None,
    }


def solve_chromosome_classical(
    qubo: ChromosomeQubo,
    cd: ChromosomeData,
    config,
    budget_share: float,
) -> dict:
    """Classical exhaustive-search fallback for chromosomes with >15 qubits.

    Minimizes the chromosome-local QUBO value x^T Q x directly by
    enumerating all 2^n binary assignments (feasible for n ≤ 20).

    The QUBO already encodes the coverage-vs-cost tradeoff via its
    coefficients (coverage reward, cost penalty, off-target, GC, Tm,
    over-coverage, and the Lagrange multiplier lambda * cost term).
    No hard coverage or budget constraints are imposed here — those are
    handled by the Lagrangian coordinator at the global level.
    """
    t0 = time.time()
    n_probes = qubo.n_probes
    Q = qubo.Q

    if n_probes == 0:
        return {
            "bitstring": [],
            "selected_probe_ids": [],
            "qubo_value": 0.0,
            "optimal_value": 0.0,
            "convergence": [],
            "n_qubits": 0,
            "runtime_seconds": time.time() - t0,
            "error": None,
        }

    if n_probes > 20:
        # Too large for exhaustive search; fall back to greedy
        return _solve_chromosome_greedy(qubo, cd, config, budget_share)

    best_bits = None
    best_val = float("inf")

    # Enumerate all 2^n assignments
    for mask in range(1 << n_probes):
        xv = np.array([(mask >> i) & 1 for i in range(n_probes)], dtype=np.float64)
        val = float(xv @ Q @ xv)
        if val < best_val:
            best_val = val
            best_bits = xv.copy()

    selected = [i for i in range(n_probes) if best_bits[i] > 0.5]
    selected_ids = [qubo.probe_ids[i] for i in selected]

    return {
        "bitstring": [int(b) for b in best_bits],
        "selected_probe_ids": selected_ids,
        "qubo_value": best_val,
        "optimal_value": best_val,
        "convergence": [],
        "n_qubits": n_probes,
        "runtime_seconds": time.time() - t0,
        "error": None,
    }


def _solve_chromosome_greedy(
    qubo: ChromosomeQubo,
    cd: ChromosomeData,
    config,
    budget_share: float,
) -> dict:
    """Greedy local search for chromosomes too large for exhaustive search."""
    t0 = time.time()
    n_probes = qubo.n_probes
    Q = qubo.Q

    # Start with empty set, add probes greedily if they improve QUBO value
    x = np.zeros(n_probes, dtype=np.float64)
    best_val = float(x @ Q @ x)
    improved = True

    while improved:
        improved = False
        for i in range(n_probes):
            if x[i] > 0.5:
                continue
            x[i] = 1.0
            val = float(x @ Q @ x)
            if val < best_val:
                best_val = val
                improved = True
            else:
                x[i] = 0.0

    selected = [i for i in range(n_probes) if x[i] > 0.5]
    selected_ids = [qubo.probe_ids[i] for i in selected]

    return {
        "bitstring": [int(b) for b in x],
        "selected_probe_ids": selected_ids,
        "qubo_value": best_val,
        "optimal_value": best_val,
        "convergence": [],
        "n_qubits": n_probes,
        "runtime_seconds": time.time() - t0,
        "error": None,
    }


def solve_all_chromosomes(
    qubos: dict,
    chr_data_map: dict,
    config,
    budget_shares: dict,
    p_layers: int = 1,
    shots: int = 256,
    maxiter: int = 100,
    seed: int = 42,
    qaoa_max_qubits: int = 15,
    qaoa_chromosomes: list | None = None,
) -> dict:
    """Solve all chromosome QUBOs.

    Uses QAOA for chromosomes specified in qaoa_chromosomes (or those
    with ≤ qaoa_max_qubits probes if qaoa_chromosomes is None),
    classical exhaustive-search fallback for all others.

    Returns dict: chr -> solve result
    """
    results = {}
    for chr in sorted(qubos.keys()):
        qubo = qubos[chr]
        cd = chr_data_map[chr]

        use_qaoa = False
        if qaoa_chromosomes is not None:
            # Explicit list: only these chromosomes use QAOA
            use_qaoa = chr in qaoa_chromosomes and qubo.n_probes > 0
        elif qubo.n_probes <= qaoa_max_qubits and qubo.n_probes > 0:
            # Size-based rule: small chromosomes use QAOA
            use_qaoa = True

        if use_qaoa:
            result = solve_chromosome_qaoa(
                qubo,
                p_layers=p_layers,
                shots=shots,
                maxiter=maxiter,
                seed=seed,
            )
            result["method"] = "qaoa"
        else:
            budget_share = budget_shares.get(chr, 0.0)
            result = solve_chromosome_classical(
                qubo, cd, config, budget_share,
            )
            result["method"] = "classical_exhaustive"

        results[chr] = result
        print(
            f"  {chr}: {qubo.n_probes} qubits ({result['method']}), "
            f"QUBO value={result['qubo_value']:.4f}, "
            f"selected={len(result['selected_probe_ids'])} probes, "
            f"time={result['runtime_seconds']:.2f}s"
        )
    return results

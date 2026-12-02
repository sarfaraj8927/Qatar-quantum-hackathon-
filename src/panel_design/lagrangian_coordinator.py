"""Lagrangian coordinator for chromosome-decomposed QAOA.

Outer loop that coordinates chromosome subproblems via Lagrange multiplier
for the global budget constraint. Includes repair operator for feasibility.

Algorithm:
    1. Initialize λ = 0
    2. For each iteration:
       a. Build chromosome QUBOs with current λ
       b. Solve each chromosome (QAOA ≤15 qubits, ILP fallback)
       c. Aggregate selected probes across all chromosomes
       d. Check budget constraint
       e. Update λ ← λ + η * (C_total - B)
    3. Apply repair if best solution is over budget
    4. Return best feasible solution
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from .chromosome_partition import (
    ChromosomeData,
    PartitionedDataset,
    get_chromosome_summary,
    partition_by_chromosome,
    verify_block_diagonal,
)
from .chromosome_qubo import (
    QuboConfig,
    build_all_chromosome_qubos,
    ChromosomeQubo,
)
from .qaoa_chromosome import solve_all_chromosomes
from .data import Dataset
from .objective import ObjectiveEvaluator, Solution


@dataclass
class LagrangianResult:
    """Result from the Lagrangian coordination loop."""

    selected_probe_ids: Set[str]
    total_cost: float
    total_weighted_coverage: float
    budget: float
    budget_utilization: float
    uncovered_target_count: int
    uncovered_weighted_sum: float
    gc_deviation: float
    tm_deviation: float
    num_probes: int
    qubo_value: float
    exact_objective_value: float
    lambda_final: float
    n_iterations: int
    runtime_seconds: float
    per_chromosome_results: Dict[str, dict] = field(default_factory=dict)
    convergence_history: List[dict] = field(default_factory=list)
    method: str = "chromosome_decomposed_qaoa"
    novelty: bool = True


@dataclass
class RepairResult:
    """Result from the repair operator."""

    selected_probe_ids: Set[str]
    dropped_probe_ids: Set[str]
    added_probe_ids: Set[str]
    was_repaired: bool


def repair_solution(
    ds: Dataset,
    A: np.ndarray,
    selected_ids: Set[str],
    budget: float,
    evaluator: ObjectiveEvaluator,
) -> RepairResult:
    """Repair a solution to satisfy budget and coverage constraints.

    Two passes:
    1. Budget repair: if over budget, drop probes with lowest
       clinical-value-per-cost ratio until within budget.
    2. Coverage repair: for uncovered targets, add cheapest covering
       probe if budget allows.
    """
    selected = set(selected_ids)
    dropped: Set[str] = set()
    added: Set[str] = set()

    # ---- Pass 1: Budget repair ----
    probe_by_id = {p.probe_id: p for p in ds.probes}
    target_by_id = {t.target_id: t for t in ds.targets}

    total_cost = sum(
        probe_by_id[pid].cost for pid in selected if pid in probe_by_id
    )

    if total_cost > budget + 1e-9:
        # Compute unique clinical value per selected probe
        probe_unique_value: dict = {}
        for pid in selected:
            if pid not in probe_by_id:
                continue
            p = probe_by_id[pid]
            unique_weight = 0.0
            for t in ds.targets:
                if t.chr == p.chr and p.start <= t.end and p.end >= t.start:
                    # Check if this is the only selected probe covering this target
                    n_covering = sum(
                        1
                        for pid2 in selected
                        if pid2 in probe_by_id
                        and probe_by_id[pid2].chr == t.chr
                        and probe_by_id[pid2].start <= t.end
                        and probe_by_id[pid2].end >= t.start
                    )
                    if n_covering <= 1:
                        unique_weight += t.clinical_weight
            probe_unique_value[pid] = unique_weight

        # Sort by value-per-cost ascending (drop lowest first)
        sorted_by_ratio = sorted(
            selected,
            key=lambda pid: probe_unique_value.get(pid, 0.0)
            / max(probe_by_id[pid].cost, 0.001),
        )

        for pid in sorted_by_ratio:
            if total_cost <= budget + 1e-9:
                break
            if pid in selected:
                selected.discard(pid)
                dropped.add(pid)
                total_cost -= probe_by_id[pid].cost

    # ---- Pass 2: Coverage repair ----
    # Build coverage vector using A matrix
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
    target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}

    cov_vector = np.zeros(len(ds.targets))
    for pid in selected:
        if pid in probe_id_to_idx:
            pi = probe_id_to_idx[pid]
            cov_vector += A[:, pi]

    uncovered = [ti for ti in range(len(ds.targets)) if cov_vector[ti] < 0.5]
    uncovered.sort(
        key=lambda ti: ds.targets[ti].clinical_weight, reverse=True
    )

    remaining_budget = budget - sum(
        probe_by_id[pid].cost for pid in selected if pid in probe_by_id
    )

    for ti in uncovered:
        t = ds.targets[ti]
        covering = [
            pi
            for pi in range(len(ds.probes))
            if ds.probes[pi].chr == t.chr
            and ds.probes[pi].start <= t.end
            and ds.probes[pi].end >= t.start
            and ds.probes[pi].probe_id not in selected
        ]
        covering.sort(key=lambda pi: ds.probes[pi].cost)
        for pi in covering:
            pid = ds.probes[pi].probe_id
            cost = ds.probes[pi].cost
            if cost <= remaining_budget + 1e-9:
                selected.add(pid)
                added.add(pid)
                remaining_budget -= cost
                break

    return RepairResult(
        selected_probe_ids=selected,
        dropped_probe_ids=dropped,
        added_probe_ids=added,
        was_repaired=len(dropped) > 0 or len(added) > 0,
    )


def _compute_global_means(ds: Dataset) -> Tuple[float, float]:
    """Compute mean GC and Tm across all probes."""
    gcs = [p.GC for p in ds.probes]
    tms = [p.Tm for p in ds.probes]
    return float(np.mean(gcs)), float(np.mean(tms))


def lagrangian_coordination(
    ds: Dataset,
    A: np.ndarray,
    config: QuboConfig,
    budget: float,
    lambda_init: float = 0.0,
    lambda_step: float = 2.0,
    max_iterations: int = 30,
    p_layers: int = 1,
    shots: int = 256,
    maxiter_qaoa: int = 100,
    seed: int = 42,
    repair_enabled: bool = True,
    qaoa_max_qubits: int = 15,
    qaoa_chromosomes: list | None = None,
) -> LagrangianResult:
    """Run Lagrangian coordination of chromosome QAOA subproblems.

    Parameters
    ----------
    ds : Dataset
        Loaded dataset.
    A : np.ndarray
        Full coverage matrix (n_targets, n_probes).
    config : QuboConfig
        QUBO penalty/reward coefficients.
    budget : float
        Global sequencing budget B.
    lambda_init : float
        Initial Lagrange multiplier.
    lambda_step : float
        Step size for λ update (subgradient ascent).
    max_iterations : int
        Maximum number of coordination iterations.
    p_layers : int
        QAOA p_layers (number of cost+mixer alternations).
    shots : int
        Number of shots for QAOA sampling.
    maxiter_qaoa : int
        COBYLA max iterations per QAOA solve.
    seed : int
        Random seed.
    repair_enabled : bool
        Whether to apply repair operator if best solution is over budget.
    qaoa_max_qubits : int
        Max qubits for QAOA; larger chromosomes use classical ILP fallback.
    qaoa_chromosomes : list, optional
        Specific chromosome names to run QAOA on. If None, uses qaoa_max_qubits
        rule (chromosomes <= max_qubits use QAOA, others use classical).
        If specified, only those chromosomes use QAOA; all others use classical.

    Returns
    -------
    LagrangianResult
    """
    t0 = time.time()
    gc_mean, tm_mean = _compute_global_means(ds)

    # Partition by chromosome
    dataset = partition_by_chromosome(ds, A)
    is_bd = verify_block_diagonal(ds, A)
    print(f"  Block-diagonal coverage: {is_bd}")
    print(f"  Max probes per chromosome: {dataset.max_probes_per_chr}")
    if dataset.max_probes_per_chr > qaoa_max_qubits:
        over = [
            c
            for c in dataset.chromosomes
            if dataset.chr_data[c].n_probes > qaoa_max_qubits
        ]
        print(f"  Chromosomes > {qaoa_max_qubits} qubits (classical fallback): {over}")

    evaluator = ObjectiveEvaluator(ds, A, config, budget)

    lambda_val = lambda_init
    best_result = None
    best_exact_value = float("inf")
    convergence_history = []
    per_chromosome_results = {}

    # Compute budget share per chromosome (proportional to total probe cost)
    chr_total_costs = {}
    total_cost_all = 0.0
    for chr in dataset.chromosomes:
        cd = dataset.chr_data[chr]
        chr_total_costs[chr] = float(np.sum(cd.probe_costs))
        total_cost_all += chr_total_costs[chr]

    for iteration in range(max_iterations):
        iter_t0 = time.time()

        # Build budget shares proportional to chromosome cost
        budget_shares: Dict[str, float] = {}
        for chr in dataset.chromosomes:
            if total_cost_all > 0:
                budget_shares[chr] = (
                    budget * chr_total_costs[chr] / total_cost_all
                )
            else:
                budget_shares[chr] = budget / len(dataset.chromosomes)

        # Build chromosome QUBOs with current λ
        qubos = build_all_chromosome_qubos(
            dataset, config, lambda_val, gc_mean, tm_mean,
        )

        # Solve each chromosome
        qaoa_results = solve_all_chromosomes(
            qubos, dataset.chr_data, config, budget_shares,
            p_layers=p_layers, shots=shots,
            maxiter=maxiter_qaoa, seed=seed + iteration,
            qaoa_max_qubits=qaoa_max_qubits,
            qaoa_chromosomes=qaoa_chromosomes,
        )

        # Aggregate selected probes
        selected_ids = set()
        total_cost = 0.0

        for chr in dataset.chromosomes:
            qr = qaoa_results[chr]
            for pid in qr["selected_probe_ids"]:
                selected_ids.add(pid)

        probe_by_id = {p.probe_id: p for p in ds.probes}
        total_cost = sum(
            probe_by_id[pid].cost for pid in selected_ids if pid in probe_by_id
        )

        # Evaluate exact objective
        eval_result = evaluator.evaluate(
            selected_ids,
            solver="chromosome_decomposed_qaoa",
            instance="full",
            novelty=True,
            stage=iteration,
        )

        iter_record = {
            "iteration": iteration,
            "lambda": lambda_val,
            "total_cost": total_cost,
            "budget": budget,
            "budget_violation": max(0.0, total_cost - budget),
            "exact_value": eval_result.exact_value,
            "weighted_coverage": eval_result.weighted_coverage,
            "num_probes": eval_result.num_probes,
            "runtime_seconds": time.time() - iter_t0,
        }
        convergence_history.append(iter_record)

        print(
            f"  Iter {iteration}: λ={lambda_val:.2f}, cost={total_cost:.2f}, "
            f"budget={budget:.2f}, violation={max(0.0, total_cost-budget):.2f}, "
            f"coverage={eval_result.weighted_coverage:.4f}, "
            f"exact_value={eval_result.exact_value:.4f}"
        )

        # Track best feasible solution
        if (
            total_cost <= budget + 1e-9
            and eval_result.exact_value < best_exact_value
        ):
            best_exact_value = eval_result.exact_value
            best_result = {
                "selected_ids": set(selected_ids),
                "eval_result": eval_result,
                "lambda": lambda_val,
                "iteration": iteration,
            }

        # Store per-chromosome results from last iteration
        per_chromosome_results = {}
        for chr in dataset.chromosomes:
            qr = qaoa_results[chr]
            cd = dataset.chr_data[chr]
            per_chromosome_results[chr] = {
                "n_probes": cd.n_probes,
                "n_targets": cd.n_targets,
                "selected": len(qr["selected_probe_ids"]),
                "qubo_value": qr["qubo_value"],
                "runtime": qr["runtime_seconds"],
                "method": qr.get("method", "unknown"),
                "error": qr.get("error"),
            }

        # Check convergence: budget satisfied
        if total_cost <= budget + 1e-9:
            print(f"  Budget satisfied at iteration {iteration}")
            break

        # Update λ (subgradient ascent)
        lambda_val = max(0.0, lambda_val + lambda_step * (total_cost - budget))

    # Apply repair if best solution is over budget or no feasible found
    if best_result is None or best_result["eval_result"].total_cost > budget + 1e-9:
        if repair_enabled:
            print("  Applying repair operator...")
            base_ids = (
                best_result["selected_ids"]
                if best_result is not None
                else selected_ids
            )
            repair = repair_solution(ds, A, base_ids, budget, evaluator)
            selected_ids = repair.selected_probe_ids
            eval_result = evaluator.evaluate(
                selected_ids,
                solver="chromosome_decomposed_qaoa",
                instance="full",
                novelty=True,
                stage=max_iterations - 1,
            )
            best_result = {
                "selected_ids": selected_ids,
                "eval_result": eval_result,
                "lambda": lambda_val,
                "iteration": max_iterations - 1,
            }
        else:
            if best_result is None:
                # No feasible solution found at all
                eval_result = evaluator.evaluate(
                    set(),
                    solver="chromosome_decomposed_qaoa",
                    instance="full",
                    novelty=True,
                    stage=0,
                )
                best_result = {
                    "selected_ids": set(),
                    "eval_result": eval_result,
                    "lambda": lambda_val,
                    "iteration": 0,
                }
    else:
        selected_ids = best_result["selected_ids"]
        eval_result = best_result["eval_result"]

    runtime = time.time() - t0

    return LagrangianResult(
        selected_probe_ids=selected_ids,
        total_cost=eval_result.total_cost,
        total_weighted_coverage=eval_result.weighted_coverage,
        budget=budget,
        budget_utilization=eval_result.budget_utilization,
        uncovered_target_count=eval_result.uncovered_target_count,
        uncovered_weighted_sum=eval_result.uncovered_weighted_sum,
        gc_deviation=eval_result.gc_deviation,
        tm_deviation=eval_result.tm_deviation,
        num_probes=eval_result.num_probes,
        qubo_value=eval_result.qubo_value,
        exact_objective_value=eval_result.exact_value,
        lambda_final=lambda_val,
        n_iterations=len(convergence_history),
        runtime_seconds=runtime,
        per_chromosome_results=per_chromosome_results,
        convergence_history=convergence_history,
    )

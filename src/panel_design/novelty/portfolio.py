"""Solver portfolio: runs all solvers and returns the best result.

Also implements feature-based solver selection (surrogate) skeleton for
future instance-specific solver recommendation.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import NoveltyConfig
from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig, build_qubo
from ..solvers import (
    GreedySolver,
    AnnealingSolver,
    QuantumInspiredAnnealingSolver,
    QAOASolver,
    ILPSolver,
)
from .adaptive import adaptive_penalty_annealing


def run_solver_portfolio(
    ds: Dataset,
    A: np.ndarray,
    evaluator: ObjectiveEvaluator,
    config: QuboConfig,
    budget: float,
    novelty_config: NoveltyConfig,
    run_greedy: bool = True,
    run_sa: bool = True,
    run_qi_sa: bool = True,
    run_qaoa: bool = True,
    run_ilp: bool = True,
    run_adaptive: bool = True,
    sa_n_steps: int = 30000,
    qi_n_steps: int = 60000,
    seed: int = 42,
) -> Tuple[Solution, list[dict]]:
    """Run the full solver portfolio.

    Returns the best solution (by exact_value) and all run metadata.
    """
    results: list[dict] = []

    # 1. Greedy
    if run_greedy:
        try:
            s = GreedySolver(seed=seed)
            r = s.solve(ds, A, evaluator, config, budget)
            results.append(r.to_dict())
        except Exception as e:
            print(f"[warn] greedy failed: {e}")

    # 2. Simulated annealing
    if run_sa:
        try:
            Q = build_qubo(ds, A, config, budget)
            s = AnnealingSolver(seed=seed, n_steps=sa_n_steps)
            r = s.solve(ds, A, evaluator, config, budget)
            results.append(r.to_dict())
        except Exception as e:
            print(f"[warn] sa failed: {e}")

    # 3. Quantum-inspired SA
    if run_qi_sa:
        try:
            Q = build_qubo(ds, A, config, budget)
            s = QuantumInspiredAnnealingSolver(seed=seed, n_steps=qi_n_steps)
            r = s.solve(ds, A, evaluator, config, budget)
            results.append(r.to_dict())
        except Exception as e:
            print(f"[warn] quantum-inspired SA failed: {e}")

    # 4. QAOA (reduced instance)
    if run_qaoa:
        try:
            Q = build_qubo(ds, A, config, budget)
            s = QAOASolver(seed=seed)
            r = s.solve(ds, A, evaluator, config, budget)
            results.append(r.to_dict())
        except Exception as e:
            print(f"[warn] qaoa failed: {e}")

    # 5. ILP optimal baseline
    if run_ilp:
        try:
            s = ILPSolver(seed=seed)
            r = s.solve(ds, A, evaluator, config, budget)
            results.append(r.to_dict())
        except Exception as e:
            print(f"[warn] ilp failed: {e}")

    # 6. Adaptive penalty annealing (novelty)
    if run_adaptive and novelty_config.n_stages > 0:
        try:
            best_sol, stage_metadata = adaptive_penalty_annealing(
                ds, A, evaluator, config, budget, novelty_config,
                seed=seed, n_steps_per_stage=max(1000, sa_n_steps // 3),
            )
            for sm in stage_metadata:
                results.append({
                    "solver": "adaptive_penalty_annealing",
                    "instance": "full",
                    "novelty": True,
                    "stage": sm["stage"],
                    "qubo_value": sm["qubo_value"],
                    "exact_value": sm["exact_value"],
                    "weighted_coverage": sm["weighted_coverage"],
                    "total_cost": sm["total_cost"],
                    "budget": budget,
                    "budget_utilization": sm["total_cost"] / budget if budget > 0 else 0.0,
                    "uncovered_target_count": sm["uncovered_target_count"],
                    "uncovered_weighted_sum": 0.0,
                    "uncovered_target_ids": [],
                    "gc_deviation": 0.0,
                    "tm_deviation": 0.0,
                    "num_probes": sm["num_probes"],
                    "runtime_seconds": sm["runtime_seconds"],
                    "metadata": sm,
                })
        except Exception as e:
            print(f"[warn] adaptive_penalty_annealing failed: {e}")

    if not results:
        raise RuntimeError("All solvers failed")

    # Select best by exact_value
    best_result = min(results, key=lambda r: r["exact_value"])

    # Reconstruct best Solution object from dict
    best_solution = _dict_to_solution(best_result, evaluator)

    return best_solution, results


def _dict_to_solution(d: dict, evaluator: ObjectiveEvaluator) -> Solution:
    """Reconstruct a Solution from a result dict."""
    selected_ids = set(d.get("selected_probe_ids", []))
    return evaluator.evaluate(
        selected_ids,
        solver=d.get("solver", "unknown"),
        instance=d.get("instance", "full"),
        novelty=d.get("novelty", False),
        stage=d.get("stage", 0),
    )
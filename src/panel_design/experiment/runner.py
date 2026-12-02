"""Single-configuration experiment runner with multiple seeds.

Runs the full solver portfolio across multiple random seeds, aggregates
results with mean/std, and produces paper-ready statistics.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np

from ..config import ExperimentConfig, QuboConfig, NoveltyConfig
from ..data import Dataset, compute_coverage_matrix, load_dataset, baseline_cost, probe_means
from ..objective import ObjectiveEvaluator
from ..qubo import build_qubo
from ..novelty import run_solver_portfolio
from ..stats import mean_std, wilcoxon_signed_rank


class SingleRunResult:
    """Result from a single (seed, budget) configuration."""

    def __init__(
        self,
        seed: int,
        budget: float,
        config: QuboConfig,
        novelty_config: NoveltyConfig2,
    ):
        self.seed = seed
        self.budget = budget
        self.solver_results: List[dict] = []
        self.best_solver: str = ""
        self.best_exact_value: float = float("inf")
        self.runtime_seconds: float = 0.0


def run_single_config(
    ds: Dataset,
    A: np.ndarray,
    config: ExperimentConfig,
    budget: float,
    seed: int,
) -> dict:
    """Run all solvers for one (budget, seed) combination.

    Returns a dict with per-solver results and aggregate statistics.
    """
    qubo_config = config.qubo
    novelty_config = config.novelty

    evaluator = ObjectiveEvaluator(ds, A, qubo_config, budget)

    t0 = time.time()
    best_solution, all_results = run_solver_portfolio(
        ds, A, evaluator, qubo_config, budget, novelty_config,
        run_greedy=config.run_greedy,
        run_sa=config.run_sa,
        run_qi_sa=config.run_quantum_inspired_sa,
        run_qaoa=config.run_qaoa,
        run_ilp=config.run_ilp,
        run_adaptive=config.run_adaptive_annealing and config.novelty_enabled,
        sa_n_steps=config.solver.sa_n_steps,
        qi_n_steps=config.solver.qi_n_steps,
        seed=seed,
    )
    runtime = time.time() - t0

    # Aggregate per-solver statistics
    solver_stats: Dict[str, dict] = {}
    for r in all_results:
        sname = r["solver"]
        stage = r.get("stage", 0)
        key = f"{sname}" + (f"_stage{stage}" if sname == "adaptive_penalty_annealing" and stage > 0 else "")
        solver_stats[key] = {
            "solver": sname,
            "instance": r["instance"],
            "novelty": r.get("novelty", False),
            "stage": r.get("stage", 0),
            "exact_value": r["exact_value"],
            "qubo_value": r["qubo_value"],
            "weighted_coverage": r["weighted_coverage"],
            "total_cost": r["total_cost"],
            "budget_utilization": r["budget_utilization"],
            "uncovered_target_count": r["uncovered_target_count"],
            "gc_deviation": r["gc_deviation"],
            "tm_deviation": r["tm_deviation"],
            "num_probes": r["num_probes"],
            "runtime_seconds": r.get("runtime_seconds", 0.0),
            "n_qubits": r.get("n_qubits", 0),
        }

    return {
        "seed": seed,
        "budget": budget,
        "runtime_seconds": runtime,
        "best_solver": min(all_results, key=lambda r: r["exact_value"])["solver"],
        "best_exact_value": best_solution.exact_value,
        "solver_results": solver_stats,
        "all_raw_results": all_results,
    }


def run_experiment_suite(
    config: ExperimentConfig,
) -> dict:
    """Run the full experiment suite across seeds and (optionally) budget sweep.

    Returns a nested dict: results[budget][seed] = run_result
    """
    # Load data
    ds = load_dataset(config.targets_path, config.probes_path, config.cover_path)
    A = compute_coverage_matrix(ds)

    if config.budget is not None:
        budget = config.budget
    else:
        budget = baseline_cost(ds)

    seeds = config.seeds[: config.n_seeds]

    results: dict = {}

    if config.budget_sweep:
        budgets = config.budget_sweep_values
    else:
        budgets = [budget]

    for b in budgets:
        results[b] = {}
        for seed in seeds:
            print(f"[info] budget={b}, seed={seed}")
            results[b][seed] = run_single_config(ds, A, config, b, seed)

    return {
        "config": config.to_dict(),
        "n_targets": len(ds.targets),
        "n_probes": len(ds.probes),
        "budgets": budgets,
        "seeds": seeds,
        "results": results,
        "ds_info": {
            "baseline_cost": baseline_cost(ds),
            "probe_means": probe_means(ds),
        },
    }
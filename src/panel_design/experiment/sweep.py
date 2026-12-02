"""Budget sweep experiment.

Runs the full solver portfolio across a range of budget values to produce
coverage-vs-cost trade-off curves (Pareto frontiers) for paper figures.
"""

from __future__ import annotations

from typing import Dict, List

from ..config import ExperimentConfig
from .runner import run_single_config
from ..data import Dataset, compute_coverage_matrix, load_dataset, baseline_cost


def run_budget_sweep(
    config: ExperimentConfig,
    ds: Dataset,
    A: np.ndarray,
) -> Dict[float, dict]:
    """Run the solver portfolio across multiple budget values.

    For each budget, runs all seeds and aggregates. Returns per-budget
    aggregate statistics suitable for plotting coverage-vs-cost curves.
    """
    budgets = config.budget_sweep_values
    seeds = config.seeds[: config.n_seeds]

    sweep_results: Dict[float, dict] = {}

    for b in budgets:
        print(f"[budget sweep] B={b}")
        seed_results = []
        for seed in seeds:
            r = run_single_config(ds, A, config, b, seed)
            seed_results.append(r)

        # Aggregate across seeds
        sweep_results[b] = _aggregate_seed_results(seed_results)

    return sweep_results


def _aggregate_seed_results(seed_results: List[dict]) -> dict:
    """Aggregate results across seeds: mean +/- std for each metric per solver."""
    from ..stats import mean_std

    # Collect per-solver across seeds
    solver_data: dict = {}
    for r in seed_results:
        for key, s in r["solver_results"].items():
            solver_data.setdefault(key, []).append(s)

    aggregated = {}
    for key, runs in solver_data.items():
        agg = {}
        for metric in [
            "exact_value", "weighted_coverage", "total_cost",
            "budget_utilization", "uncovered_target_count",
            "gc_deviation", "tm_deviation", "num_probes", "runtime_seconds",
        ]:
            values = [run[metric] for run in runs]
            m, s = mean_std(values)
            agg[metric] = {"mean": m, "std": s, "values": values}
        aggregated[key] = agg

    return {
        "n_seeds": len(seed_results),
        "solvers": aggregated,
    }
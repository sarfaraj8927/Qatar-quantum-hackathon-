"""Ablation study: novelty on vs. novelty off.

Compares the full pipeline with novelty components enabled vs. disabled
to measure the contribution of each novelty component.
"""

from copy import deepcopy
from typing import Dict, List

import numpy as np

from ..config import ExperimentConfig, NoveltyConfig
from .runner import run_single_config
from ..data import Dataset, compute_coverage_matrix, load_dataset


def run_ablation(
    config: ExperimentConfig,
    ds: Dataset,
    A: np.ndarray,
    budget: float,
) -> Dict[str, dict]:
    """Run ablation: novelty enabled vs disabled.

    Returns results for both configurations across all seeds.
    """
    seeds = config.seeds[: config.n_seeds]

    # Novelty ON
    config_on = config
    config_on.novelty_enabled = True
    config_on.repair_enabled = True

    # Novelty OFF - deep copy with novelty disabled
    from copy import deepcopy
    config_off = deepcopy(config)
    config_off.novelty_enabled = False
    config_off.repair_enabled = False

    results_on: List[dict] = []
    results_off: List[dict] = []

    for seed in seeds:
        print(f"[ablation] seed={seed}")
        r_on = run_single_config(ds, A, config_on, budget, seed)
        r_off = run_single_config(ds, A, config_off, budget, seed)
        results_on.append(r_on)
        results_off.append(r_off)

    return {
        "novelty_on": _aggregate_seed_results(results_on),
        "novelty_off": _aggregate_seed_results(results_off),
        "n_seeds": len(seeds),
    }


def _aggregate_seed_results(seed_results: List[dict]) -> dict:
    """Aggregate across seeds."""
    from ..stats import mean_std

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
            "num_probes",
        ]:
            values = [run[metric] for run in runs]
            m, s = mean_std(values)
            agg[metric] = {"mean": m, "std": s}
        aggregated[key] = agg

    return {
        "n_seeds": len(seed_results),
        "solvers": aggregated,
    }
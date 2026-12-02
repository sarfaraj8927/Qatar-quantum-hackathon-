"""Adaptive multi-stage penalty annealing.

Solves a sequence of QUBO subproblems with gradually tightened budget
penalty P_B and coverage reward alpha, warm-starting each stage from the
previous best solution. Novel for gene-panel QUBO optimization.
"""

from __future__ import annotations

import random
import time
from typing import List, Set, Tuple

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig, build_qubo, qform
from ..config import NoveltyConfig
from .repair import repair_solution


def adaptive_penalty_annealing(
    ds: Dataset,
    A: np.ndarray,
    evaluator: ObjectiveEvaluator,
    config: QuboConfig,
    budget: float,
    novelty_config: NoveltyConfig,
    seed: int = 42,
    n_steps_per_stage: int = 20000,
) -> Tuple[Solution, List[dict]]:
    """Run adaptive multi-stage penalty annealing.

    Stage k uses:
        P_B_k = P_B_start + (P_B_end - P_B_start) * k / (n_stages - 1)
        alpha_k = alpha_start + (alpha_end - alpha_start) * k / (n_stages - 1)

    Each stage: local search from previous best -> repair -> evaluate.
    Warm-start carries the best solution forward.

    Returns the best solution and per-stage metadata.
    """
    rng = random.Random(seed)
    n_probes = len(ds.probes)
    costs = np.array([p.cost for p in ds.probes])
    target_weights = np.array([t.clinical_weight for t in ds.targets])

    # Build initial greedy solution
    current_ids: Set[str] = set()
    covered = np.zeros(len(ds.targets), dtype=bool)
    remaining = budget
    probe_covers: list[Set[int]] = []
    for pi in range(n_probes):
        probe_covers.append({ti for ti in range(len(ds.targets)) if A[ti, pi] > 0.5})

    while True:
        best_pi = -1
        best_ratio = -1.0
        for pi in range(n_probes):
            pid = ds.probes[pi].probe_id
            if pid in current_ids:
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
        current_ids.add(ds.probes[best_pi].probe_id)
        remaining -= costs[best_pi]
        for ti in probe_covers[best_pi]:
            covered[ti] = True

    if novelty_config.repair_enabled:
        current_ids = repair_solution(ds, A, current_ids, budget, evaluator)

    best_solution: Solution | None = None
    stage_metadata: list[dict] = []

    for stage in range(novelty_config.n_stages):
        t_stage = time.time()
        frac = stage / max(1, novelty_config.n_stages - 1)
        P_B_k = novelty_config.P_B_start_ratio * config.P_B + (
            novelty_config.P_B_end_ratio - novelty_config.P_B_start_ratio
        ) * config.P_B * frac
        alpha_k = novelty_config.alpha_start_ratio * config.alpha + (
            novelty_config.alpha_end_ratio - novelty_config.alpha_start_ratio
        ) * config.alpha * frac

        stage_config = QuboConfig(
            P_B=P_B_k,
            rho=config.rho,
            gamma=config.gamma,
            tau=config.tau,
            alpha=alpha_k,
            xi=config.xi,
        )

        Q = build_qubo(ds, A, stage_config, budget)

        # Local search from current solution
        new_ids = _local_search_from(
            ds, A, Q, stage_config, budget, current_ids,
            seed=rng.randrange(100000), n_steps=n_steps_per_stage,
        )

        if novelty_config.repair_enabled:
            new_ids = repair_solution(ds, A, new_ids, budget, evaluator)

        sol = evaluator.evaluate(
            new_ids, solver="adaptive_penalty_annealing",
            instance="full", novelty=True, stage=stage,
        )
        stage_metadata.append({
            "stage": stage,
            "P_B": P_B_k,
            "alpha": alpha_k,
            "exact_value": sol.exact_value,
            "qubo_value": sol.qubo_value,
            "weighted_coverage": sol.weighted_coverage,
            "total_cost": sol.total_cost,
            "num_probes": sol.num_probes,
            "uncovered_target_count": sol.uncovered_target_count,
            "runtime_seconds": time.time() - t_stage,
        })

        if best_solution is None or sol.exact_value < best_solution.exact_value:
            best_solution = sol

        current_ids = new_ids

    if best_solution is None:
        best_solution = evaluator.evaluate(
            current_ids, solver="adaptive_penalty_annealing",
            instance="full", novelty=True, stage=-1,
        )

    return best_solution, stage_metadata


def _local_search_from(
    ds: Dataset,
    A: np.ndarray,
    Q: np.ndarray,
    config: QuboConfig,
    budget: float,
    initial_ids: Set[str],
    seed: int,
    n_steps: int,
) -> Set[str]:
    """Single-bit-flip local search (greedy improvement) from a starting solution."""
    rng = random.Random(seed)
    n_probes = len(ds.probes)
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
    costs = np.array([p.cost for p in ds.probes])

    cur_ids = set(initial_ids)
    cur_x = np.zeros(n_probes, dtype=np.float64)
    for pid in cur_ids:
        if pid in probe_id_to_idx:
            cur_x[probe_id_to_idx[pid]] = 1.0

    cur_e = qform(Q, cur_x)
    best_x = cur_x.copy()
    best_e = cur_e

    for _ in range(n_steps):
        pi = rng.randrange(n_probes)
        new_x = cur_x.copy()
        new_x[pi] = 1.0 - new_x[pi]

        new_cost = float(np.sum(costs * new_x))
        if new_cost > budget * 1.5:
            continue

        new_e = qform(Q, new_x)
        if new_e < cur_e:
            cur_x = new_x
            cur_e = new_e
            if new_e < best_e:
                best_x = new_x.copy()
                best_e = new_e

    return {
        ds.probes[i].probe_id
        for i in range(n_probes)
        if best_x[i] > 0.5
    }
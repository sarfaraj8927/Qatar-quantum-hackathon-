"""Problem-specific repair operator for probe-selection solutions.

Repairs a (possibly infeasible) probe selection to satisfy:
1. Budget constraint: total cost <= B (drop lowest value-per-cost probes)
2. Coverage constraint: every target covered (add cheapest covering probe for uncovered high-weight targets)

This bridges quantum/classical samples to clinically feasible panels.
"""

from __future__ import annotations

from typing import Set

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator


def repair_solution(
    ds: Dataset,
    A: np.ndarray,
    selected_ids: Set[str],
    budget: float,
    evaluator: ObjectiveEvaluator,
) -> Set[str]:
    """Repair a solution to satisfy budget and coverage constraints.

    Two passes:
    1. Budget repair: if over budget, drop probes with the lowest
       clinical-value-per-cost ratio (unique target weight / cost) until
       within budget.
    2. Coverage repair: for uncovered targets (sorted by clinical weight
       descending), add the cheapest covering probe if budget allows.

    Returns a (possibly) modified set of selected probe IDs.
    """
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
    target_weights = np.array([t.clinical_weight for t in ds.targets])
    n_targets = len(ds.targets)

    selected = set(selected_ids)

    # ---- Pass 1: Budget repair ----
    total_cost = sum(
        ds.probes_by_id[pid].cost for pid in selected if pid in ds.probes_by_id
    )
    if total_cost > budget:
        # Compute unique clinical value per selected probe
        probe_unique_value: dict[str, float] = {}
        for pid in selected:
            if pid not in probe_id_to_idx:
                continue
            pi = probe_id_to_idx[pid]
            covered_targets = [ti for ti in range(n_targets) if A[ti, pi] > 0.5]
            unique_weight = 0.0
            for ti in covered_targets:
                n_covering_selected = sum(
                    1
                    for pid2 in selected
                    if pid2 in probe_id_to_idx
                    and A[ti, probe_id_to_idx[pid2]] > 0.5
                )
                if n_covering_selected <= 1:
                    unique_weight += target_weights[ti]
            probe_unique_value[pid] = unique_weight

        # Sort by value-per-cost ascending (drop lowest first)
        sorted_by_ratio = sorted(
            selected,
            key=lambda pid: probe_unique_value.get(pid, 0.0)
            / max(ds.probes_by_id[pid].cost, 0.001),
        )

        for pid in sorted_by_ratio:
            if total_cost <= budget:
                break
            if pid in selected:
                selected.discard(pid)
                total_cost -= ds.probes_by_id[pid].cost

    # ---- Pass 2: Coverage repair for high-weight targets ----
    cov_vector = np.zeros(n_targets)
    for pid in selected:
        if pid in probe_id_to_idx:
            pi = probe_id_to_idx[pid]
            cov_vector += A[:, pi]

    uncovered = [ti for ti in range(n_targets) if cov_vector[ti] < 0.5]
    uncovered.sort(key=lambda ti: target_weights[ti], reverse=True)

    remaining_budget = budget - sum(
        ds.probes_by_id[pid].cost for pid in selected if pid in ds.probes_by_id
    )

    for ti in uncovered:
        covering = [
            pi
            for pi in range(len(ds.probes))
            if A[ti, pi] > 0.5 and ds.probes[pi].probe_id not in selected
        ]
        covering.sort(key=lambda pi: ds.probes[pi].cost)
        for pi in covering:
            pid = ds.probes[pi].probe_id
            cost = ds.probes[pi].cost
            if cost <= remaining_budget + 1e-9:
                selected.add(pid)
                remaining_budget -= cost
                cov_vector += A[:, pi]
                break

    return selected
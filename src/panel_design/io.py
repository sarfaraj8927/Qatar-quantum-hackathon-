"""Output writers for research-grade results.

Produces:
- CSV tables (machine-readable)
- LaTeX tables (paper-ready)
- JSON summary (full detail)
- Selected probes per solver/seed
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def write_selected_probes(
    path: Path, ds, solution_probe_ids: set, A: np.ndarray, solver_name: str,
    seed: int, budget: float,
) -> None:
    """Write selected_probes.csv for a single solver/seed run."""
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}
    target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}

    rows = []
    for pid in sorted(solution_probe_ids):
        if pid not in probe_id_to_idx:
            continue
        pi = probe_id_to_idx[pid]
        probe = ds.probes[pi]
        covered_targets = [
            ds.targets[ti].target_id
            for ti in range(len(ds.targets))
            if A[ti, pi] > 0.5
        ]
        rows.append({
            "solver": solver_name,
            "seed": seed,
            "budget": budget,
            "probe_id": probe.probe_id,
            "chr": probe.chr,
            "start": probe.start,
            "end": probe.end,
            "cost": probe.cost,
            "off_target": probe.off_target,
            "GC": probe.GC,
            "Tm": probe.Tm,
            "targets_covered_count": len(covered_targets),
            "targets_covered_ids": ";".join(sorted(covered_targets)),
        })

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "solver", "seed", "budget", "probe_id", "chr", "start", "end",
                "cost", "off_target", "GC", "Tm",
                "targets_covered_count", "targets_covered_ids",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_csv(
    path: Path, all_results: List[dict],
) -> None:
    """Write panel_metrics.csv with all solver/seed results."""
    fieldnames = [
        "solver", "seed", "budget", "instance", "novelty", "stage",
        "exact_value", "qubo_value", "weighted_coverage",
        "total_cost", "budget_utilization", "uncovered_target_count",
        "gc_deviation", "tm_deviation", "num_probes",
        "n_qubits", "runtime_seconds",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            row = {
                "solver": r.get("solver", ""),
                "seed": r.get("seed", ""),
                "budget": r.get("budget", ""),
                "instance": r.get("instance", ""),
                "novelty": r.get("novelty", False),
                "stage": r.get("stage", 0),
                "exact_value": r.get("exact_value", ""),
                "qubo_value": r.get("qubo_value", ""),
                "weighted_coverage": r.get("weighted_coverage", ""),
                "total_cost": r.get("total_cost", ""),
                "budget_utilization": r.get("budget_utilization", ""),
                "uncovered_target_count": r.get("uncovered_target_count", ""),
                "gc_deviation": r.get("gc_deviation", ""),
                "tm_deviation": r.get("tm_deviation", ""),
                "num_probes": r.get("num_probes", ""),
                "n_qubits": r.get("n_qubits", ""),
                "runtime_seconds": r.get("runtime_seconds", ""),
            }
            writer.writerow(row)


def write_latex_table(
    path: Path,
    aggregated: dict,
    caption: str,
    label: str,
) -> None:
    """Write a LaTeX table from aggregated solver statistics.

    aggregated: dict[solver_name] = {metric: {mean, std, ...}}
    """
    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lrrrrrrr}")
    lines.append("\\toprule")
    lines.append(
        "Solver & Exact Value & Coverage & Cost & Budget \\% & Uncovered & Probes & Time (s) \\\\"
    )
    lines.append("\\midrule")

    for solver_name, metrics in aggregated.items():
        ev = metrics.get("exact_value", {})
        wc = metrics.get("weighted_coverage", {})
        tc = metrics.get("total_cost", {})
        bu = metrics.get("budget_utilization", {})
        uc = metrics.get("uncovered_target_count", {})
        np_ = metrics.get("num_probes", {})
        rt = metrics.get("runtime_seconds", {})

        def fmt(m):
            mean = m.get("mean", 0)
            std = m.get("std", 0)
            return f"{mean:.4f} $\\pm$ {std:.4f}"

        lines.append(
            f"{solver_name} & "
            f"{fmt(ev)} & {fmt(wc)} & {fmt(tc)} & {fmt(bu)} & "
            f"{fmt(uc)} & {fmt(np_)} & {fmt(rt)} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(lines))


def write_summary_json(
    path: Path,
    experiment_summary: dict,
) -> None:
    """Write full experiment summary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(experiment_summary, f, indent=2)


def write_budget_sweep_csv(
    path: Path, sweep_results: dict,
) -> None:
    """Write budget sweep results as CSV for plotting coverage-vs-cost curves."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "budget", "solver", "coverage_mean", "coverage_std",
            "cost_mean", "cost_std", "exact_value_mean", "exact_value_std",
            "num_probes_mean", "num_probes_std",
        ])
        for budget, data in sorted(sweep_results.items()):
            for solver_name, metrics in data.get("solvers", {}).items():
                wc = metrics.get("weighted_coverage", {})
                tc = metrics.get("total_cost", {})
                ev = metrics.get("exact_value", {})
                np_ = metrics.get("num_probes", {})
                writer.writerow([
                    budget, solver_name,
                    wc.get("mean", ""), wc.get("std", ""),
                    tc.get("mean", ""), tc.get("std", ""),
                    ev.get("mean", ""), ev.get("std", ""),
                    np_.get("mean", ""), np_.get("std", ""),
                ])
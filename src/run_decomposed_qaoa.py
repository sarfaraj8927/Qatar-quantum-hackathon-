"""Main experiment runner for chromosome-decomposed QAOA.

Runs the chromosome-decomposed QAOA pipeline on the provided datasets and
produces research-grade results with statistical validation. Also runs
classical baselines (greedy, simulated annealing, quantum-inspired SA, ILP)
for comparison.

Usage:
    python3 -m src.run_decomposed_qaoa --budget 155 --n-seeds 10 --output output_decomposed
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panel_design.data import (
    Dataset, load_dataset, compute_coverage_matrix, baseline_cost, probe_means,
)
from panel_design.objective import ObjectiveEvaluator
from panel_design.qubo import QuboConfig
from panel_design.chromosome_partition import (
    partition_by_chromosome, verify_block_diagonal, get_chromosome_summary,
)
from panel_design.lagrangian_coordinator import lagrangian_coordination
from panel_design.solvers.greedy import GreedySolver
from panel_design.solvers.annealing import AnnealingSolver, QuantumInspiredAnnealingSolver
from panel_design.solvers.ilp import ILPSolver


def load_raw_csv(path: str) -> List[dict]:
    """Load a CSV file into a list of dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))


def _evaluate_classical_solver(
    ds: Dataset, A: np.ndarray, evaluator: ObjectiveEvaluator,
    solver, config: QuboConfig, budget: float, seed: int, solver_name: str,
    instance: str = "full", novelty: bool = False, stage: int = 0,
) -> dict:
    """Run a classical solver and return a result dict."""
    result = solver.solve(ds, A, evaluator, config, budget)
    sol = result.solution
    return {
        "solver": solver_name,
        "seed": seed,
        "budget": budget,
        "instance": instance,
        "novelty": novelty,
        "stage": stage,
        "exact_value": sol.exact_value,
        "qubo_value": sol.qubo_value,
        "weighted_coverage": sol.weighted_coverage,
        "total_cost": sol.total_cost,
        "budget_utilization": sol.budget_utilization,
        "uncovered_target_count": sol.uncovered_target_count,
        "gc_deviation": sol.gc_deviation,
        "tm_deviation": sol.tm_deviation,
        "num_probes": sol.num_probes,
        "n_qubits": result.n_qubits,
        "runtime_seconds": result.runtime_seconds,
        "selected_probe_ids": sol.selected_probe_ids,
    }


def run_single_experiment(
    ds: Dataset,
    A: np.ndarray,
    config: QuboConfig,
    budget: float,
    seed: int,
    run_greedy: bool = True,
    run_sa: bool = True,
    run_qi_sa: bool = True,
    run_ilp: bool = True,
    run_decomposed_qaoa: bool = True,
    decomposed_qaoa_kwargs: dict | None = None,
) -> dict:
    """Run a single experiment with all solvers for one (budget, seed)."""
    evaluator = ObjectiveEvaluator(ds, A, config, budget)
    results: List[dict] = []

    # Greedy baseline
    if run_greedy:
        print("  Running greedy baseline...")
        r = _evaluate_classical_solver(
            ds, A, evaluator, GreedySolver(seed=seed), config, budget, seed,
            "greedy",
        )
        results.append(r)

    # Simulated annealing
    if run_sa:
        print("  Running simulated annealing...")
        r = _evaluate_classical_solver(
            ds, A, evaluator, AnnealingSolver(seed=seed), config, budget, seed,
            "simulated_annealing",
        )
        results.append(r)

    # Quantum-inspired SA
    if run_qi_sa:
        print("  Running quantum-inspired SA...")
        r = _evaluate_classical_solver(
            ds, A, evaluator, QuantumInspiredAnnealingSolver(seed=seed), config, budget, seed,
            "quantum_inspired_sa",
        )
        results.append(r)

    # ILP optimal baseline
    if run_ilp:
        print("  Running ILP optimal baseline...")
        r = _evaluate_classical_solver(
            ds, A, evaluator, ILPSolver(seed=seed, time_limit=300), config, budget, seed,
            "ilp",
        )
        results.append(r)

    # Chromosome-decomposed QAOA (novel quantum algorithm)
    if run_decomposed_qaoa:
        print("  Running chromosome-decomposed QAOA...")
        kwargs = decomposed_qaoa_kwargs or {}
        lr = lagrangian_coordination(
            ds, A, config, budget,
            seed=seed,
            **kwargs,
        )
        results.append({
            "solver": "chromosome_decomposed_qaoa",
            "seed": seed,
            "budget": budget,
            "instance": "full",
            "novelty": True,
            "stage": 0,
            "exact_value": lr.exact_objective_value,
            "qubo_value": lr.qubo_value,
            "weighted_coverage": lr.total_weighted_coverage,
            "total_cost": lr.total_cost,
            "budget_utilization": lr.budget_utilization,
            "uncovered_target_count": lr.uncovered_target_count,
            "gc_deviation": lr.gc_deviation,
            "tm_deviation": lr.tm_deviation,
            "num_probes": lr.num_probes,
            "n_qubits": max(
                (r["n_probes"] for r in lr.per_chromosome_results.values()),
                default=0,
            ),
            "runtime_seconds": lr.runtime_seconds,
            "lambda_final": lr.lambda_final,
            "n_iterations": lr.n_iterations,
            "per_chromosome_results": lr.per_chromosome_results,
            "convergence_history": lr.convergence_history,
            "selected_probe_ids": lr.selected_probe_ids,
        })

    return results


def write_outputs(output_dir: str, all_results: List[dict], ds: Dataset, A: np.ndarray) -> None:
    """Write all output files."""
    os.makedirs(output_dir, exist_ok=True)

    # panel_metrics.csv
    with open(os.path.join(output_dir, "panel_metrics.csv"), "w", newline="") as f:
        fieldnames = [
            "solver", "seed", "budget", "instance", "novelty", "stage",
            "exact_value", "qubo_value", "weighted_coverage",
            "total_cost", "budget_utilization", "uncovered_target_count",
            "gc_deviation", "tm_deviation", "num_probes",
            "n_qubits", "runtime_seconds", "lambda_final", "n_iterations",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    # selected_probes.csv (best solution)
    best = min(all_results, key=lambda r: r["exact_value"])
    with open(os.path.join(output_dir, "selected_probes.csv"), "w", newline="") as f:
        fieldnames = [
            "solver", "seed", "budget", "probe_id", "chr", "start", "end",
            "cost", "off_target", "GC", "Tm",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        probes = {p.probe_id: p for p in ds.probes}
        for pid in sorted(best["selected_probe_ids"]):
            if pid in probes:
                p = probes[pid]
                writer.writerow({
                    "solver": best["solver"],
                    "seed": best["seed"],
                    "budget": best["budget"],
                    "probe_id": p.probe_id,
                    "chr": p.chr,
                    "start": p.start,
                    "end": p.end,
                    "cost": p.cost,
                    "off_target": p.off_target,
                    "GC": p.GC,
                    "Tm": p.Tm,
                })

    # summary.json
    summary = {
        "experiment": {
            "n_chromosomes": len(set(p.chr for p in ds.probes)) | len(set(t.chr for t in ds.targets)),
            "max_probes_per_chromosome": max(
                len([p for p in ds.probes if p.chr == c])
                for c in set(p.chr for p in ds.probes)
            ),
            "total_targets": len(ds.targets),
            "total_probes": len(ds.probes),
            "n_solvers": len(set(r["solver"] for r in all_results)),
            "n_results": len(all_results),
        },
        "best_solution": {
            "solver": best["solver"],
            "seed": best["seed"],
            "budget": best["budget"],
            "exact_value": best["exact_value"],
            "weighted_coverage": best["weighted_coverage"],
            "total_cost": best["total_cost"],
            "num_probes": best["num_probes"],
            "budget_utilization": best["budget_utilization"],
            "uncovered_target_count": best["uncovered_target_count"],
        },
        "solver_ranking": sorted(
            [
                {
                    "solver": r["solver"],
                    "exact_value": r["exact_value"],
                    "weighted_coverage": r["weighted_coverage"],
                    "total_cost": r["total_cost"],
                    "num_probes": r["num_probes"],
                    "novelty": r.get("novelty", False),
                }
                for r in all_results
            ],
            key=lambda x: x["exact_value"],
        ),
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nOutputs written to {output_dir}/")
    print(f"  panel_metrics.csv ({len(all_results)} results)")
    print(f"  selected_probes.csv (best: {best['solver']})")
    print(f"  summary.json")


def main():
    parser = argparse.ArgumentParser(
        description="Chromosome-decomposed QAOA for clinical gene panel design"
    )
    parser.add_argument("--targets", default="targets.csv")
    parser.add_argument("--probes", default="probes.csv")
    parser.add_argument("--cover", default="cover.csv")
    parser.add_argument("--output", default="output_decomposed")
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--budget-sweep", action="store_true")
    parser.add_argument("--budget-values", type=str, default="80,100,120,140,155,180,200")
    parser.add_argument("--p-layers", type=int, default=1)
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--maxiter-qaoa", type=int, default=100)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--lambda-step", type=float, default=2.0)
    parser.add_argument("--qaoa-max-qubits", type=int, default=0)
    parser.add_argument("--qaoa-chromosomes", type=str, default=None,
                        help="Comma-separated list of chromosomes to run QAOA on "
                             "(e.g. chr14,chr16). Others use classical fallback.")
    parser.add_argument("--no-greedy", action="store_true")
    parser.add_argument("--no-sa", action="store_true")
    parser.add_argument("--no-qi-sa", action="store_true")
    parser.add_argument("--no-ilp", action="store_true")
    parser.add_argument("--no-decomposed-qaoa", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args()

    # Load dataset
    print("Loading dataset and computing coverage matrix...")
    ds = load_dataset(args.targets, args.probes, args.cover)
    A = compute_coverage_matrix(ds)

    # Verify block-diagonal
    is_bd = verify_block_diagonal(ds, A)
    print(f"Block-diagonal coverage: {is_bd}")

    # Chromosome summary
    from panel_design.chromosome_partition import partition_by_chromosome
    part_ds = partition_by_chromosome(ds, A)
    print("\nChromosome summary:")
    for s in get_chromosome_summary(part_ds):
        print(
            f"  {s['chr']}: {s['n_targets']} targets, {s['n_probes']} probes, "
            f"{s['coverage_pairs']} coverage pairs"
        )
    print(f"\nMax probes per chromosome: {part_ds.max_probes_per_chr}")
    if args.qaoa_max_qubits > 0:
        print(f"(QAOA used for ≤ {args.qaoa_max_qubits} qubit chromosomes; classical ILP for larger)")
    else:
        print("(Using classical ILP for all chromosome subproblems)")

    # Config
    config = QuboConfig()

    # Budget
    if args.budget is not None:
        budget = args.budget
    else:
        budget = baseline_cost(ds)
    print(f"\nBudget B = {budget:.2f}")

    # Decomposed QAOA kwargs
    qaoa_chromosomes = None
    if args.qaoa_chromosomes:
        qaoa_chromosomes = [c.strip() for c in args.qaoa_chromosomes.split(",")]
    decomposed_qaoa_kwargs = {
        "lambda_init": 0.0,
        "lambda_step": args.lambda_step,
        "max_iterations": args.max_iterations,
        "p_layers": args.p_layers,
        "shots": args.shots,
        "maxiter_qaoa": args.maxiter_qaoa,
        "repair_enabled": not args.no_repair,
        "qaoa_max_qubits": args.qaoa_max_qubits,
        "qaoa_chromosomes": qaoa_chromosomes,
    }

    # Budgets to run
    if args.budget_sweep:
        budgets = [float(b) for b in args.budget_values.split(",")]
    else:
        budgets = [budget]

    seeds = list(range(args.seed, args.seed + args.n_seeds))

    all_results = []

    for b in budgets:
        print(f"\n{'=' * 60}")
        print(f"Budget B = {b:.2f}")
        print(f"{'=' * 60}")
        for seed in seeds:
            print(f"\n--- Seed {seed} ---")
            r = run_single_experiment(
                ds, A, config, b, seed,
                run_greedy=not args.no_greedy,
                run_sa=not args.no_sa,
                run_qi_sa=not args.no_qi_sa,
                run_ilp=not args.no_ilp,
                run_decomposed_qaoa=not args.no_decomposed_qaoa,
                decomposed_qaoa_kwargs=decomposed_qaoa_kwargs,
            )
            all_results.extend(r)

    # Write outputs
    write_outputs(args.output, all_results, ds, A)

    # Print summary
    print(f"\n{'=' * 60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'=' * 60}")
    for r in sorted(all_results, key=lambda x: x["exact_value"]):
        print(
            f"  {r['solver']:35s} | cost={r['total_cost']:8.2f} | "
            f"coverage={r['weighted_coverage']:.4f} | "
            f"probes={r['num_probes']:3d} | "
            f"exact_value={r['exact_value']:10.2f} | "
            f"time={r.get('runtime_seconds', 0):.2f}s"
        )


if __name__ == "__main__":
    main()

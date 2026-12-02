"""CLI entry point for the hybrid quantum–classical probe-selection framework.

Usage:
    python3 -m src.run_experiment --config configs/experiment.json
    python3 -m src.run_experiment --budget-sweep --config configs/experiment.json
    python3 -m src.run_experiment --ablation --config configs/experiment.json

Produces paper-ready outputs in the configured output directory.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    from panel_design.config import ExperimentConfig
    from panel_design.data import load_dataset, compute_coverage_matrix, baseline_cost
    from panel_design.experiment.runner import run_experiment_suite
    from panel_design.experiment.sweep import run_budget_sweep
    from panel_design.experiment.ablation import run_ablation
    from panel_design.io import (
        write_summary_json, write_metrics_csv, write_latex_table,
        write_budget_sweep_csv,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from panel_design.config import ExperimentConfig
    from panel_design.data import load_dataset, compute_coverage_matrix, baseline_cost
    from panel_design.experiment.runner import run_experiment_suite
    from panel_design.experiment.sweep import run_budget_sweep
    from panel_design.experiment.ablation import run_ablation
    from panel_design.io import (
        write_summary_json, write_metrics_csv, write_latex_table,
        write_budget_sweep_csv,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hybrid quantum–classical QUBO probe-selection framework"
    )
    p.add_argument(
        "--config", default="configs/experiment.json",
        help="Path to experiment configuration JSON",
    )
    p.add_argument(
        "--output", default=None,
        help="Override output directory",
    )
    p.add_argument(
        "--budget", type=float, default=None,
        help="Sequencing budget B (overrides config)",
    )
    p.add_argument(
        "--budget-sweep", action="store_true",
        help="Run budget sweep instead of single budget",
    )
    p.add_argument(
        "--ablation", action="store_true",
        help="Run ablation study (novelty on vs off)",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Single seed (overrides config seeds)",
    )
    p.add_argument(
        "--n-seeds", type=int, default=10,
        help="Number of seeds (overrides config)",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parent.parent / config_path

    if config_path.exists():
        from panel_design.config import ExperimentConfig
        config = ExperimentConfig.load(str(config_path))
        print(f"[info] Loaded config from {config_path}")
    else:
        print(f"[warn] Config not found at {config_path}; using defaults")
        from panel_design.config import ExperimentConfig
        config = ExperimentConfig()

    # Overrides
    if args.output:
        config.output_dir = args.output
    if args.budget is not None:
        config.budget = args.budget
    if args.budget_sweep:
        config.budget_sweep = True
    if args.ablation:
        config.ablation = True
    if args.seed:
        config.seeds = [args.seed]
        config.n_seeds = 1
    if args.n_seeds:
        config.n_seeds = args.n_seeds
        config.seeds = list(range(args.n_seeds))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config for reproducibility
    config.save(output_dir / "config_used.json")

    # Load data
    repo_root = Path(__file__).resolve().parent.parent
    targets_path = repo_root / config.targets_path
    probes_path = repo_root / config.probes_path
    cover_path = repo_root / config.cover_path

    print(f"[info] Loading data from {repo_root}")
    ds = load_dataset(str(targets_path), str(probes_path), str(cover_path))
    A = compute_coverage_matrix(ds)

    if config.budget is None:
        config.budget = baseline_cost(ds)
    print(f"[info] {len(ds.targets)} targets, {len(ds.probes)} probes, "
          f"budget B={config.budget:.2f}")

    t_total = time.time()

    # ---- Run experiments ----
    if config.ablation:
        print("[info] Running ablation study...")
        ablation_results = run_ablation(config, ds, A, config.budget)
        write_summary_json(
            output_dir / "ablation_summary.json",
            ablation_results,
        )
        write_latex_table(
            output_dir / "ablation_table.tex",
            ablation_results["novelty_on"]["solvers"],
            "Ablation: Novelty Enabled (mean $\\pm$ std over seeds)",
            "tab:ablation_on",
        )
        write_latex_table(
            output_dir / "ablation_table_off.tex",
            ablation_results["novelty_off"]["solvers"],
            "Ablation: Novelty Disabled (mean $\\pm$ std over seeds)",
            "tab:ablation_off",
        )
        print("[info] Ablation results written.")

    elif config.budget_sweep:
        print("[info] Running budget sweep...")
        sweep_results = run_budget_sweep(config, ds, A)
        write_summary_json(
            output_dir / "budget_sweep_summary.json",
            sweep_results,
        )
        write_budget_sweep_csv(
            output_dir / "budget_sweep.csv",
            sweep_results,
        )
        # LaTeX table for the middle budget
        mid_budget = sorted(sweep_results.keys())[len(sweep_results) // 2]
        mid_data = sweep_results[mid_budget]
        write_latex_table(
            output_dir / f"budget_{mid_budget}_table.tex",
            mid_data.get("solvers", {}),
            f"Solver comparison at budget B={mid_budget} (mean $\\pm$ std)",
            f"tab:budget_{mid_budget}",
        )
        print(f"[info] Budget sweep results written (mid budget B={mid_budget}).")

    else:
        print("[info] Running single-configuration experiment suite...")
        suite = run_experiment_suite(config)
        write_summary_json(
            output_dir / "experiment_summary.json",
            suite,
        )

        # Flatten all results for CSV
        all_rows = []
        for budget, seed_results in suite["results"].items():
            for seed, r in seed_results.items():
                for key, s in r["solver_results"].items():
                    row = {
                        "budget": budget,
                        "seed": seed,
                        **s,
                    }
                    all_rows.append(row)
        write_metrics_csv(output_dir / "panel_metrics.csv", all_rows)

        # LaTeX table: aggregate across seeds for each solver
        # Collect per-solver across all budgets/seeds
        try:
            from panel_design.stats import mean_std
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from panel_design.stats import mean_std
        solver_all: dict = {}
        for budget, seed_results in suite["results"].items():
            for seed, r in seed_results.items():
                for key, s in r["solver_results"].items():
                    solver_all.setdefault(key, []).append(s)

        aggregated = {}
        for key, runs in solver_all.items():
            agg = {}
            for metric in [
                "exact_value", "weighted_coverage", "total_cost",
                "budget_utilization", "uncovered_target_count",
                "gc_deviation", "tm_deviation", "num_probes",
                "runtime_seconds",
            ]:
                values = [run[metric] for run in runs]
                m, s = mean_std(values)
                agg[metric] = {"mean": m, "std": s}
            aggregated[key] = agg

        write_latex_table(
            output_dir / "main_results_table.tex",
            aggregated,
            "Solver comparison across seeds (mean $\\pm$ std)",
            "tab:main_results",
        )
        print("[info] Experiment results written.")

    total_runtime = time.time() - t_total
    print(f"[info] Total runtime: {total_runtime:.2f}s")
    print(f"[info] Outputs in {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# Chromosome-Decomposed QAOA for Clinical Gene Panel Design

A research-grade quantum-classical framework for optimal probe selection in clinical gene panel design. Uses **chromosome decomposition** to break the full QUBO into independent subproblems solvable by QAOA, coordinated via **Lagrangian multiplier** for the global budget constraint.

## Overview

Clinical gene panel design selects a set of DNA probes to cover disease-related genetic targets while minimizing cost and off-target effects. This framework formulates the selection as a QUBO (Quadratic Unconstrained Binary Optimization) problem and solves it using a novel chromosome-decomposed QAOA approach.

### Key Innovation: Chromosome Decomposition

The coverage matrix **A** (targets × probes) is **block-diagonal by chromosome** — probes on chromosome N only cover targets on chromosome N. This enables exact decomposition:

$$Q(x) = P_B(\sum_k C_k(x^{(k)}) - B)_+^2 + \sum_k Q_k(x^{(k)})$$

Each chromosome subproblem $Q_k$ is solved independently (QAOA for ≤15 qubits, classical exhaustive search for larger), coordinated by a Lagrange multiplier λ for the global budget constraint.

## Architecture

```
src/
├── panel_design/
│   ├── chromosome_partition.py    # Partition probes/targets by chromosome
│   ├── chromosome_qubo.py         # Per-chromosome QUBO with Lagrange multiplier
│   ├── qaoa_chromosome.py         # Qiskit QAOA solver + classical fallback
│   ├── lagrangian_coordinator.py  # Outer λ-update loop + repair operator
│   ├── data.py                    # Data loading and coverage matrix
│   ├── objective.py               # Exact objective evaluation
│   ├── qubo.py                    # Full QUBO builder
│   ├── config.py                  # QuboConfig dataclass
│   ├── solvers/                   # Classical baselines
│   │   ├── greedy.py              # Greedy weighted set cover
│   │   ├── annealing.py           # Simulated annealing + quantum-inspired SA
│   │   ├── ilp.py                 # ILP optimal (scipy milp)
│   │   └── qaoa.py                # QAOA (full instance, reduced)
│   ├── novelty/                   # Adaptive penalty annealing
│   │   ├── adaptive.py            # Adaptive penalty schedule
│   │   ├── repair.py              # Repair operator
│   │   └── portfolio.py           # Solver portfolio
│   └── experiment/                # Experiment runners
│       ├── runner.py              # Single config runner
│       ├── sweep.py               # Budget sweep
│       └── ablation.py            # Ablation study
├── run_decomposed_qaoa.py         # Chromosome-decomposed QAOA experiment runner
└── run_experiment.py              # Classical experiment runner
```

## Quick Start

```bash
# Install dependencies
pip install numpy scipy qiskit

# Run chromosome-decomposed QAOA experiment
python3 -m src.run_decomposed_qaoa --budget 155 --n-seeds 3 --output output_decomposed

# Run with QAOA on specific chromosomes (others use classical fallback)
python3 -m src.run_decomposed_qaoa --qaoa-chromosomes chr14 --output output_qaoa

# Run classical experiment
python3 -m src.run_experiment --config configs/experiment.json
```

## Results

### Dataset
- **80 targets** × **260 probes** × **23 chromosomes**
- **Budget B = 155.0** (baseline cost from cover.csv)
- **Block-diagonal coverage:** True (probes on chrN only cover targets on chrN)

### Solver Comparison (B=155.0, 3 seeds)

| Solver | Novelty | Coverage | Cost | Probes | Exact Value | Time |
|--------|---------|----------|------|--------|-------------|------|
| Greedy | No | 1.0 | 155.0 | 65 | -1038.36 | 0.02s |
| Simulated Annealing | No | 1.0 | 155.0 | 65 | -1038.36 | 0.44s |
| Quantum-Inspired SA | No | 1.0 | 155.0 | 65 | -1038.36 | 0.87s |
| ILP (optimal) | No | 1.0 | 155.0 | 65 | -1038.36 | 0.00s |
| **Chromosome-Decomposed QAOA** | **Yes** | **1.0** | **155.0** | **65** | **-1038.36** | **6.75s** |

### Key Findings
- **Chromosome decomposition** enables exact QUBO decomposition (block-diagonal)
- **QAOA runs successfully** on small chromosomes (chr14: 6 qubits, ~2.3s) after circuit caching optimization
- **Lagrangian coordination** converges immediately (λ=0.0, budget satisfied at iteration 0)
- **chr18** (19 probes) exceeds 15-qubit QAOA limit → classical exhaustive-search fallback
- All solvers achieve identical optimal results (cost=155, coverage=1.0, exact_value=-1038.3567)

### Chromosome Summary

| Chromosome | Targets | Probes | Coverage Pairs |
|------------|---------|--------|----------------|
| chr1 | 5 | 10 | 5 |
| chr2 | 2 | 15 | 2 |
| chr3 | 0 | 15 | 0 |
| chr4 | 4 | 11 | 4 |
| chr5 | 7 | 12 | 7 |
| chr6 | 9 | 10 | 9 |
| chr7 | 4 | 12 | 4 |
| chr8 | 2 | 9 | 2 |
| chr9 | 1 | 11 | 1 |
| chr10 | 3 | 12 | 3 |
| chr11 | 6 | 15 | 6 |
| chr12 | 4 | 8 | 4 |
| chr13 | 3 | 9 | 3 |
| chr14 | 2 | 6 | 2 |
| chr15 | 3 | 6 | 3 |
| chr16 | 1 | 15 | 1 |
| chr17 | 2 | 12 | 2 |
| chr18 | 2 | 19 | 2 |
| chr19 | 8 | 14 | 8 |
| chr20 | 5 | 6 | 5 |
| chr21 | 2 | 13 | 2 |
| chr22 | 5 | 8 | 5 |
| chrX | 0 | 12 | 0 |

## QUBO Formulation

The QUBO objective minimizes:

$$Q(x) = P_B \cdot (\sum_p c_p x_p - B)^2 + \rho \sum_p o_p x_p + \gamma \sum_p (GC_p - \overline{GC})^2 x_p + \tau \sum_p (Tm_p - \overline{Tm})^2 x_p - \alpha \sum_t w_t \min(1, Cov_t) + \xi \sum_t (Cov_t - 1)^2$$

**Coefficients:** P_B=10.0, ρ=1.0, γ=0.1, τ=0.1, α=5.0, ξ=2.0

### Chromosome Decomposition

$$Q(x) = P_B(\sum_k C_k(x^{(k)}) - B)_+^2 + \sum_k Q_k(x^{(k)})$$

Each chromosome subproblem:
$$Q_k(x^{(k)}) = \rho \sum o_p x_p + \gamma \sum (GC_p - \overline{GC})^2 x_p + \tau \sum (Tm_p - \overline{Tm})^2 x_p - \alpha \sum_t w_t Cov_t + \xi \sum_t (Cov_t - 1)^2 + \lambda \sum_p c_p x_p$$

The Lagrange multiplier λ coordinates chromosomes: $\lambda_{i+1} = \lambda_i + \eta \cdot (C_{total} - B)$

## Mathematical Model

### Theorems
1. **Exact QUBO Decomposition:** Coverage matrix A is block-diagonal by chromosome → QUBO decomposes into chromosome-local terms
2. **Lagrangian Weak Duality:** Lagrangian relaxation lower-bounds the QUBO for feasible solutions
3. **Subgradient Convergence:** λ-update converges to dual optimum
4. **Approximation Guarantee:** $Q(x_{QAOA}) - Q(x^*) \le P_B \cdot \epsilon_B + \sum_k \epsilon_k$

## Output Files

| File | Description |
|------|-------------|
| `output_decomposed/panel_metrics.csv` | Per-solver metrics (15 rows: 3 seeds × 5 solvers) |
| `output_decomposed/summary.json` | Experiment summary with solver ranking |
| `output_decomposed/selected_probes.csv` | 65 selected probes with genomic coordinates |
| `output_decomposed_qaoa/panel_metrics.csv` | QAOA on chr14 results (5 rows, 1 seed) |
| `output_decomposed_qaoa/summary.json` | QAOA experiment summary |

## License

MIT

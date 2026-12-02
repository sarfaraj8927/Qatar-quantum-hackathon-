# Plan: Hybrid quantum–classical QUBO framework for clinical gene panel design

## Context / what the repo is
Dataset only — no source files.

| File | Rows | Meaning |
|------|------|---------|
| `targets.csv` | 80 (T1000–T1079) | `target_id, chr, start, end, clinical_weight` (w_t ∈ 1–5) |
| `probes.csv` | 260 (P20000–P20259) | `probe_id, chr, start, end, length, GC, Tm, off_target, cost` (c_p ∈ 1–4) |
| `cover.csv` | 80 | Baseline probe→target mapping (one probe per target; ~65 unique probes) |
| `Aqora.pdf`, `Sidra Medicine ... overview.pdf` | — | Clinical context (unreadable by this model) |
| `log_list.ctfb/.pub/.sig` | — | Audit artifacts |

## Task (confirmed by user)
Build a **hybrid quantum–classical optimization framework** that selects an optimal probe subset x_p ∈ {0,1} by minimizing the QUBO:

```
Q(x) = P_B (Σ_p c_p x_p - B)_+²
     + ρ Σ_p o_p x_p
     + γ Σ_p (GC_p - GC̄)² x_p
     + τ Σ_p (Tm_p - Tm̄)² x_p
     - α Σ_t w_t min(1, Cov_t)
     + ξ Σ_t (Cov_t - 1)²
```
where Cov_t = Σ_p A_tp x_p, A_tp = 1 iff probe p covers target t, B = sequencing budget, GC̄/Tm̄ = means over all candidate probes.

Evaluate quantum & quantum-inspired methods against classical baselines on: weighted clinical coverage, total sequencing cost, budget utilization, GC/Tm deviation, # selected probes.

## Design decisions

**D1 — Coverage rule A_tp = coordinate interval overlap.** A_tp = 1 iff same chr and probe.start ≤ target.end and probe.end ≥ target.start. Default; user may override.

**D2 — QUBO linearization (needed to make it a true QUBO).**
- Budget `(·)_+²`: replace with `(Σ c_p x_p - B)²` (penalizes both under- and over-spend) — simpler and fully quadratic. Flag as approximation; note user may want slack-variable exact form.
- Coverage `min(1, Cov_t)`: introduce auxiliary binary y_t ≈ min(1, Cov_t) with penalties `M(Cov_t - y_t)² + M(1 - y_t)Cov_t` ... too heavy. Simpler: keep `-α w_t min(1, Cov_t)` in the **evaluator** (reward is computed exactly), but in the QUBO matrix use the quadratic proxy `-α w_t Cov_t + α w_t (Cov_t - 1)²_+` ... I'll implement the QUBO with the quadratic terms as written and compute `min(1,Cov_t)` exactly in the objective evaluator for reporting; the solver optimizes the quadratic surrogate. Record this clearly.
- Over-coverage `(Cov_t - 1)²` is already quadratic: expands to `Σ_p A_tp² x_p + 2 Σ_{p<q} A_tp A_tq x_p x_q - 2 Σ_p A_tp x_p + 1`. Since A_tp ∈ {0,1}, A_tp² = A_tp.

**D3 — Scale handling (critical risk).** 260 binary variables is infeasible for exact/quantum simulation (2^260 state space; QAOA simulators top out ~20–30 qubits).
- Full instance (260 probes): classical baselines only (greedy, simulated annealing, ILP approximation if solver available).
- Reduced instance for QUBO/quantum: pre-select candidate probes (e.g., for each target keep top-3 cheapest covering probes + top-1 by clinical weight, union them) → cap at ~30–40 probes for QAOA/quantum-inspired solving, then map back. Also allow a reduced target subset (e.g., top-K by clinical weight).
- Document clearly which results are full-instance vs reduced-instance.

**D4 — Solver portfolio.**
- Classical: greedy weighted set cover, simulated annealing, (optional) ILP via PuLP/OR-Tools for comparison on reduced instance.
- Quantum/quantum-inspired: QAOA on statevector simulator (reduced instance only), plus a quantum-inspired classical analogue (e.g., simulated bifurcation / digital-annealer-style) if a library is available; otherwise reuse SA as the quantum-inspired baseline.

**D5 — Novelty package (proposed; to confirm).**
1. **Adaptive multi-stage penalty annealing:** solve a sequence of QUBOs with gradually tightened budget penalty P_B and coverage reward α, warm-starting each stage from the previous solution (best solution carried forward). Novel for gene-panel QUBO; practical for budget feasibility.
2. **Problem-specific repair operator:** after each sample, apply a deterministic feasibility repair — drop lowest clinical-value-per-cost probes to fix budget overrun; add cheapest covering probe for any still-uncovered high-weight target. Bridges quantum sampling to feasible clinical panels.
3. **Solver portfolio with feature-based selection:** run all solvers; train a tiny surrogate selector (e.g., decision tree on instance features: #targets, #probes, budget tightness, cost variance) to predict which solver returns the best objective for a new instance. Reproducible evaluation harness included.

Mark D5 as "proposed; confirm or substitute." Core plan is valid without novelty.

## Implementation tasks (ordered)

T1. Parse & validate CSVs; build coverage matrix A (coordinate overlap); compute GC̄, Tm̄; validate budget B (default: set B = baseline cost from cover.csv so the baseline is feasible; user may override).
T2. Build QUBO matrix Q (probe × probe) from the quadratic terms; record linearization choices.
T3. Implement exact objective evaluator (uses min(1, Cov_t) exactly; reports all metrics).
T4. Implement baseline solvers: greedy, simulated annealing, optional ILP (reduced instance).
T5. Implement quantum/quantum-inspired solver: QAOA simulator (reduced instance, ≤ ~30 qubits); fallback quantum-inspired SA.
T6. Implement novelty: adaptive penalty annealing loop + repair operator + solver portfolio + feature-based selector (skeleton; selector trained on runs across penalty schedules).
T7. Write outputs to `/workspace/app/output/`:
   - `selected_probes.csv` (per solver/run)
   - `panel_metrics.csv` (weighted coverage, total cost, budget utilization, GC/Tm deviation, #probes, QUBO value)
   - `qubo_matrix.csv` (Q, for reproducibility)
   - `summary.json` (solver used, instance size, reduced/full flag, all metrics, novelty flags)
T8. Validate: re-derive all metrics from selected_probes.csv; confirm selected probes exist; confirm deterministic given seed; report reduced vs full-instance gap.
T9. Comparison report: baseline (cover.csv) vs each solver on all metrics; novelty on/off ablation.

## Outputs (in /workspace/app/output/)
- `selected_probes.csv`: probe_id, chr, start, end, cost, off_target, GC, Tm, targets_covered_ids
- `panel_metrics.csv`: run_id, solver, instance(full/reduced), weighted_coverage, total_cost, budget_B, budget_utilization, uncovered_target_count, uncovered_weighted_sum, gc_deviation, tm_deviation, num_probes, qubo_value
- `summary.json`: aggregate across runs; best solver; novelty flags
- `qubo_matrix.csv`: dense Q matrix (reduced instance)

## Evaluation metrics (per user)
1. Weighted clinical coverage = Σ_t w_t · min(1, Cov_t) / Σ_t w_t
2. Total sequencing cost = Σ_p c_p x_p
3. Budget utilization = total_cost / B
4. GC deviation = Σ_p (GC_p - GC̄)² x_p
5. Tm deviation = Σ_p (Tm_p - Tm̄)² x_p
6. # selected probes

## Failure modes / risks
- QAOA infeasible at 260 vars → reduced instance (D3) mandatory for quantum part; clearly labeled.
- Budget B too tight → full coverage infeasible; report uncovered targets with weights; adaptive annealing (novelty 1) mitigates.
- QUBO linearization mismatch vs user's exact formula → document; evaluator computes exact formula for reporting.
- No quantum SDK installed → QAOA unavailable; use quantum-inspired SA fallback; record.

## Out of scope
- Reading/interpreting PDFs (unreadable by this model).
- Real quantum hardware execution (simulator only).
- Git commit/push (no source files exist).
- Exact slack-variable form of `(·)_+²` unless user requests.

## Open questions (confirm)
1. Coverage rule = coordinate overlap (D1)?
2. Budget B value — default = baseline cost from cover.csv (baseline feasible), or user-specified?
3. QUBO linearization: `(Σ c_p x_p - B)²` instead of `(·)_+²` acceptable (D2)?
4. Reduced-instance cap ~30–40 probes for quantum part acceptable (D3)?
5. Novelty package D5 acceptable as proposed, or substitute a different novelty?
6. Preferred Python quantum stack: Qiskit / PennyLane / neither (quantum-inspired only)?

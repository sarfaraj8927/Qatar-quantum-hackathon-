# Plan: Genomic probe selection (minimum-cost set cover)

## Context / what the repo is
Not a codebase — a dataset with no source files.

| File | Rows | Meaning |
|------|------|---------|
| `targets.csv` | 80 (T1000–T1079) | Target regions: `target_id, chr, start, end, clinical_weight` (weight 1–5) |
| `probes.csv` | 260 (P20000–P20259) | Candidate probes: `probe_id, chr, start, end, length, GC, Tm, off_target, cost` (cost 1–4) |
| `cover.csv` | 80 | Baseline probe→target mapping (`probe_id, target_id, covers=1`), exactly one probe per target; ~65 unique probes referenced |
| `Aqora.pdf`, `Sidra Medicine on Aqora.io _ overview.pdf` | — | Clinical/medical context (could not be read by this model) |
| `log_list.ctfb/.pub/.sig` | — | Binary log list + PEM public key + signature (audit artifacts) |
| `LICENSE` | — | MIT, © 2026 SARFARAJ KHAN |

## Determined task (resolved from data evidence)

**Minimum-cost probe selection (full-coverage set cover).**

Select a subset of the 260 candidate probes such that every one of the 80 clinical targets is covered by at least one selected probe, minimizing the sum of selected probe costs.

### Decisions resolved from data evidence

**D1 — Coverage rule = coordinate interval overlap.** A probe covers a target iff `probe.chr == target.chr` and `probe.start <= target.end` and `probe.end >= target.start`. `cover.csv` is a **baseline feasible solution**, not authoritative coverage. Evidence: `cover.csv` is not coordinate-consistent (e.g. P20012→T1000: probe chr1:26,675,349–26,675,491 vs target chr1:27,605,347–27,605,598 are ~1 MB apart). If `cover.csv` were exhaustive/authoritative, every target's only listed probe would be forced (~65 unique probes mandatory), yielding a fixed cost with no optimization — contradicting the presence of 195 unreferenced candidate probes.

**D2 — Objective = minimize total probe cost subject to full coverage.** All 80 targets must be covered. `clinical_weight` is a tiebreaker: among equal-cost candidate probes covering the same target(s), prefer the probe covering the higher aggregate clinical weight; then lower `probe_id` for determinism. Evidence: `clinical_weight` exists per target and would be unused under pure unweighted min-cost; cover.csv gives a feasible baseline to beat, so the optimization is real.

**D3 — `cover.csv` role = baseline for comparison.** Compute the baseline cost from cover.csv's referenced probes; report the delta (savings) of the optimized solution vs. baseline.

**D4 — No QC pre-filter.** No Tm/GC/off_target thresholds appear anywhere in the data or file names. All 260 probes are eligible. Marked out of scope unless user supplies thresholds.

**D5 — Stack = Python 3, standard library only.** CSV parsing, interval overlap, greedy set cover all achievable with stdlib. Optional: use PuLP/OR-Tools for ILP optimal solve if installed; fall back to greedy approximation otherwise. Record which solver was used and the optimality gap.

### Decisions left to user (non-blockers; defaults chosen)
- Output directory: `/workspace/app/output/` (create if missing)
- Output format: two CSV files + one JSON summary

---

## Data model

```
Target:  {target_id, chr, start, end, clinical_weight}
Probe:   {probe_id, chr, start, end, length, GC, Tm, off_target, cost}
Coverage: computed boolean matrix cover[probe_id][target_id] via interval overlap
Baseline: set of unique probe_ids referenced in cover.csv, with cost from probes.csv
```

---

## Implementation tasks (ordered)

### T1 — Parse and validate inputs (Python stdlib `csv`)
- Read `targets.csv`, `probes.csv`, `cover.csv` from repo root.
- Validate required columns present; validate `start <= end` for all intervals; validate `cost` and `clinical_weight` are positive ints; validate `covers == 1` in cover.csv.
- Build index: `probes_by_id`, `targets_by_id`, `probes_by_chr`.
- Deduplicate: if duplicate `probe_id` or `target_id` appears, fail fast.

### T2 — Compute coverage matrix
- For each target, find all probes on same chr with overlapping interval.
- `covers(p, t) := p.chr == t.chr and p.start <= t.end and p.end >= t.start`
- Build `target_to_probes: target_id -> list[probe_id]` sorted by (cost asc, -covered_weight asc, probe_id asc).
- Build `probe_to_targets: probe_id -> list[target_id]`.
- Detect any target with zero covering probes → record as structurally uncovered (feasibility check).

### T3 — Compute baseline cost from cover.csv
- Collect unique `probe_id` values from cover.csv.
- Look up each in `probes.csv` to get `cost`; fail if a referenced probe is missing.
- `baseline_cost = Σ cost` over unique baseline probes.
- `baseline_probe_count = number of unique baseline probes`.

### T4 — Solve minimum-cost set cover
- Input: targets, probes, coverage matrix, costs.
- Preferred: ILP via PuLP (or OR-Tools) if installed:
  - Minimize `Σ cost[p] * x[p]` subject to `Σ_{p covers t} x[p] >= 1` for all targets t, `x[p] ∈ {0,1}`.
  - Tiebreak: secondary objective maximize `Σ clinical_weight[t] * covered[t]`.
- Fallback: greedy weighted set cover:
  - Repeatedly pick the probe with best cost-effectiveness = `cost / (number of newly covered targets)`; ties broken by higher aggregate clinical weight of newly covered targets, then lower probe_id.
  - Continue until all targets covered or no progress possible.
- Record: solver used (`ilp` or `greedy`), optimal (ILP) or approximation gap note (greedy).

### T5 — Produce outputs
Create `/workspace/app/output/` and write:

1. `output/selected_probes.csv` — columns: `probe_id,chr,start,end,cost,targets_covered_count,targets_covered_ids`
   - One row per selected probe, sorted by probe_id.
2. `output/target_assignments.csv` — columns: `target_id,chr,start,end,clinical_weight,assigned_probe_id,assigned_probe_cost`
   - Each target assigned to one selected probe that covers it (prefer lower cost, then lower probe_id). One row per target, sorted by target_id.
3. `output/summary.json` — keys:
   - `solver`: "ilp" or "greedy"
   - `num_targets`: 80
   - `num_probes_candidate`: 260
   - `num_probes_selected`: int
   - `total_cost`: int
   - `baseline_cost`: int (from cover.csv)
   - `cost_savings`: baseline_cost - total_cost
   - `num_targets_covered`: int
   - `num_targets_uncovered`: int
   - `uncovered_target_ids`: list
   - `baseline_probe_count`: int

### T6 — Validate outputs
- Re-derive `total_cost` from `selected_probes.csv` cost column; must equal summary `total_cost`.
- Confirm every covered target has its assigned probe overlapping it (same chr, interval overlap).
- Confirm all selected probe IDs exist in `probes.csv`.
- Confirm no duplicate probe IDs in selected set.
- Confirm deterministic: re-running produces identical output.
- If any target uncovered, it must appear in `uncovered_target_ids` with its `clinical_weight`.

### T7 — Report baseline comparison
- Print to stdout: baseline probe count, baseline cost, selected probe count, total cost, savings, uncovered targets (if any), solver used.

---

## Failure modes and fallback
- **No covering probe for a target** (under coordinate overlap): target marked uncovered, reported in summary; solver continues for remaining targets.
- **ILP solver unavailable**: fall back to greedy; note approximation in summary.
- **Full coverage infeasible**: report max achievable coverage and cost; do not fabricate a solution.
- **Missing columns / bad schema**: fail fast with clear error message.

---

## Out of scope
- Reading/interpreting the PDFs (unreadable by this model); if they contain explicit constraints, user must supply the text.
- QC pre-filtering by Tm/GC/off_target (no thresholds in data).
- Budgeted/partial-coverage objectives (D2 resolved as full-coverage min-cost).
- Git commit/push; no source files exist to modify.
- Any language besides Python 3.

---

## Open questions (confirm only if different from defaults)
1. Output directory `/workspace/app/output/` acceptable?
2. Python 3 stdlib-only acceptable (with optional PuLP/OR-Tools ILP)?
3. clinical_weight as tiebreaker (not primary objective) acceptable?
4. No QC filter acceptable?

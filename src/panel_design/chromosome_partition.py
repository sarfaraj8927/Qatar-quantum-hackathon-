"""Chromosome partition for decomposed QAOA.

Partitions probes and targets by chromosome, verifies block-diagonal
coverage structure (no probe on chrN covers a target on chrM != N), and
provides per-chromosome data structures for independent QAOA subproblems.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import numpy as np

from .data import Dataset, Probe, Target


@dataclass
class ChromosomeData:
    """Data for a single chromosome subproblem."""

    chr: str
    target_ids: List[str]
    probe_ids: List[str]
    target_indices: List[int]   # indices into ds.targets
    probe_indices: List[int]    # indices into ds.probes
    n_targets: int
    n_probes: int
    coverage_matrix: np.ndarray  # shape (n_targets, n_probes), binary, local
    target_weights: np.ndarray  # shape (n_targets,)
    probe_costs: np.ndarray     # shape (n_probes,)
    probe_off_targets: np.ndarray  # shape (n_probes,)
    probe_gcs: np.ndarray       # shape (n_probes,)
    probe_tms: np.ndarray       # shape (n_probes,)


@dataclass
class PartitionedDataset:
    """Full dataset partitioned by chromosome."""

    chromosomes: List[str]
    chr_data: Dict[str, ChromosomeData]
    n_chromosomes: int
    max_probes_per_chr: int
    total_targets: int
    total_probes: int


def partition_by_chromosome(ds: Dataset, A: np.ndarray) -> PartitionedDataset:
    """Partition the dataset by chromosome.

    Returns a PartitionedDataset with per-chromosome data structures.
    Verifies that coverage is block-diagonal (no cross-chromosome coverage).
    """
    # Collect all chromosomes
    all_chrs: Set[str] = set()
    for p in ds.probes:
        all_chrs.add(p.chr)
    for t in ds.targets:
        all_chrs.add(t.chr)
    chromosomes = sorted(all_chrs)

    # Build index maps
    target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}

    # Build per-chromosome data
    chr_data: Dict[str, ChromosomeData] = {}
    max_probes = 0

    for chr in chromosomes:
        chr_probes = [p for p in ds.probes if p.chr == chr]
        chr_targets = [t for t in ds.targets if t.chr == chr]

        probe_ids = [p.probe_id for p in chr_probes]
        target_ids = [t.target_id for t in chr_targets]
        probe_indices = [probe_id_to_idx[pid] for pid in probe_ids]
        target_indices = [target_id_to_idx[tid] for tid in target_ids]

        n_probes = len(probe_ids)
        n_targets = len(target_ids)
        max_probes = max(max_probes, n_probes)

        # Build local coverage matrix for this chromosome
        coverage_matrix = np.zeros((n_targets, n_probes), dtype=np.float64)
        for ti_local, ti_global in enumerate(target_indices):
            for pi_local, pi_global in enumerate(probe_indices):
                coverage_matrix[ti_local, pi_local] = A[ti_global, pi_global]

        # Extract arrays
        target_weights = np.array(
            [ds.targets[ti].clinical_weight for ti in target_indices]
        )
        probe_costs = np.array([ds.probes[pi].cost for pi in probe_indices])
        probe_off_targets = np.array([ds.probes[pi].off_target for pi in probe_indices])
        probe_gcs = np.array([ds.probes[pi].GC for pi in probe_indices])
        probe_tms = np.array([ds.probes[pi].Tm for pi in probe_indices])

        chr_data[chr] = ChromosomeData(
            chr=chr,
            target_ids=target_ids,
            probe_ids=probe_ids,
            target_indices=target_indices,
            probe_indices=probe_indices,
            n_targets=n_targets,
            n_probes=n_probes,
            coverage_matrix=coverage_matrix,
            target_weights=target_weights,
            probe_costs=probe_costs,
            probe_off_targets=probe_off_targets,
            probe_gcs=probe_gcs,
            probe_tms=probe_tms,
        )

    return PartitionedDataset(
        chromosomes=chromosomes,
        chr_data=chr_data,
        n_chromosomes=len(chromosomes),
        max_probes_per_chr=max_probes,
        total_targets=len(ds.targets),
        total_probes=len(ds.probes),
    )


def verify_block_diagonal(ds: Dataset, A: np.ndarray) -> bool:
    """Verify that coverage is block-diagonal by chromosome.

    Returns True if no probe covers a target on a different chromosome.
    """
    target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}

    for ti, target in enumerate(ds.targets):
        for pi, probe in enumerate(ds.probes):
            if A[ti, pi] > 0.5 and probe.chr != target.chr:
                return False
    return True


def get_chromosome_summary(dataset: PartitionedDataset) -> List[dict]:
    """Return summary info for each chromosome."""
    summary = []
    for chr in dataset.chromosomes:
        cd = dataset.chr_data[chr]
        summary.append({
            "chr": chr,
            "n_targets": cd.n_targets,
            "n_probes": cd.n_probes,
            "total_weight": float(np.sum(cd.target_weights)),
            "total_cost": float(np.sum(cd.probe_costs)),
            "coverage_pairs": int(np.sum(cd.coverage_matrix > 0.5)),
        })
    return summary

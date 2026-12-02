"""Data loading, validation, and coverage matrix construction."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np


@dataclass
class Target:
    target_id: str
    chr: str
    start: int
    end: int
    clinical_weight: float


@dataclass
class Probe:
    probe_id: str
    chr: str
    start: int
    end: int
    length: int
    GC: float
    Tm: float
    off_target: float
    cost: float


@dataclass
class CoverageEntry:
    probe_id: str
    target_id: str
    covers: int


class Dataset:
    """Container for targets, probes, and baseline coverage."""

    def __init__(self) -> None:
        self.targets: List[Target] = []
        self.probes: List[Probe] = []
        self.baseline_coverage: List[CoverageEntry] = []
        self.targets_by_id: Dict[str, Target] = {}
        self.probes_by_id: Dict[str, Probe] = {}
        self.probes_by_chr: Dict[str, List[Probe]] = {}

    # -- indexing helpers --

    def probe_index(self, probe_id: str) -> int:
        return {p.probe_id: i for i, p in enumerate(self.probes)}[probe_id]

    def target_index(self, target_id: str) -> int:
        return {t.target_id: i for i, t in enumerate(self.targets)}[target_id]


def load_dataset(
    targets_path: str,
    probes_path: str,
    cover_path: str,
) -> Dataset:
    """Load and validate all three CSV files."""
    ds = Dataset()

    # --- targets ---
    with open(targets_path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"target_id", "chr", "start", "end", "clinical_weight"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"targets.csv missing columns: {missing}")
        for row in reader:
            tid = row["target_id"].strip()
            if not tid:
                continue
            if tid in ds.targets_by_id:
                raise ValueError(f"Duplicate target_id: {tid}")
            t = Target(
                target_id=tid,
                chr=row["chr"].strip(),
                start=int(row["start"]),
                end=int(row["end"]),
                clinical_weight=float(row["clinical_weight"]),
            )
            if t.start > t.end:
                raise ValueError(f"Target {tid}: start > end")
            ds.targets.append(t)
            ds.targets_by_id[tid] = t

    # --- probes ---
    with open(probes_path, newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "probe_id", "chr", "start", "end", "length", "GC", "Tm",
            "off_target", "cost",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"probes.csv missing columns: {missing}")
        for row in reader:
            pid = row["probe_id"].strip()
            if not pid:
                continue
            if pid in ds.probes_by_id:
                raise ValueError(f"Duplicate probe_id: {pid}")
            p = Probe(
                probe_id=pid,
                chr=row["chr"].strip(),
                start=int(row["start"]),
                end=int(row["end"]),
                length=int(row["length"]),
                GC=float(row["GC"]),
                Tm=float(row["Tm"]),
                off_target=float(row["off_target"]),
                cost=float(row["cost"]),
            )
            if p.start > p.end:
                raise ValueError(f"Probe {pid}: start > end")
            ds.probes.append(p)
            ds.probes_by_id[pid] = p
            ds.probes_by_chr.setdefault(p.chr, []).append(p)

    # --- baseline cover ---
    with open(cover_path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"probe_id", "target_id", "covers"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"cover.csv missing columns: {missing}")
        for row in reader:
            entry = CoverageEntry(
                probe_id=row["probe_id"].strip(),
                target_id=row["target_id"].strip(),
                covers=int(row["covers"]),
            )
            if entry.covers != 1:
                raise ValueError(
                    f"cover.csv: covers != 1 for {entry.probe_id}->{entry.target_id}"
                )
            ds.baseline_coverage.append(entry)

    return ds


def compute_coverage_matrix(ds: Dataset) -> np.ndarray:
    """Build binary coverage matrix A of shape (n_targets, n_probes).

    Primary source: cover.csv (authoritative probe->target mapping).
    Supplement: coordinate interval overlap (same chromosome, intervals intersect)
    where cover.csv is silent.

    A[t, p] = 1 iff probe p covers target t per cover.csv OR per coordinate overlap.
    """
    n_targets = len(ds.targets)
    n_probes = len(ds.probes)
    A = np.zeros((n_targets, n_probes), dtype=np.float64)

    target_id_to_idx = {t.target_id: i for i, t in enumerate(ds.targets)}
    probe_id_to_idx = {p.probe_id: i for i, p in enumerate(ds.probes)}

    # --- Primary: cover.csv mapping ---
    for entry in ds.baseline_coverage:
        if entry.probe_id in probe_id_to_idx and entry.target_id in target_id_to_idx:
            ti = target_id_to_idx[entry.target_id]
            pi = probe_id_to_idx[entry.probe_id]
            A[ti, pi] = 1.0

    # --- Supplement: coordinate interval overlap ---
    for ti, target in enumerate(ds.targets):
        same_chr = ds.probes_by_chr.get(target.chr, [])
        for probe in same_chr:
            if probe.start <= target.end and probe.end >= target.start:
                pi = probe_id_to_idx[probe.probe_id]
                A[ti, pi] = 1.0

    return A


def baseline_probe_ids(ds: Dataset) -> Set[str]:
    """Return the set of unique probe_ids referenced in cover.csv."""
    return {e.probe_id for e in ds.baseline_coverage}


def baseline_cost(ds: Dataset) -> float:
    """Total cost of probes referenced in cover.csv (unique probes only)."""
    ids = baseline_probe_ids(ds)
    return sum(ds.probes_by_id[pid].cost for pid in ids if pid in ds.probes_by_id)


def probe_means(ds: Dataset) -> Tuple[float, float]:
    """Mean GC and Tm across all candidate probes."""
    gcs = [p.GC for p in ds.probes]
    tms = [p.Tm for p in ds.probes]
    return float(np.mean(gcs)), float(np.mean(tms))
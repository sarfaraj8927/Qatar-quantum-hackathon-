"""Unit tests for data loading, coverage matrix, QUBO, and objective."""

import sys
import os
import unittest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from panel_design.data import (
    Dataset, Target, Probe, load_dataset, compute_coverage_matrix,
    baseline_cost, probe_means,
)
from panel_design.qubo import QuboConfig, build_qubo, qform, qubo_constant
from panel_design.objective import ObjectiveEvaluator


class TestDataLoading(unittest.TestCase):
    """Test CSV loading and validation."""

    def setUp(self):
        self.ds = load_dataset(
            os.path.join(os.path.dirname(__file__), "..", "targets.csv"),
            os.path.join(os.path.dirname(__file__), "..", "probes.csv"),
            os.path.join(os.path.dirname(__file__), "..", "cover.csv"),
        )

    def test_loads_80_targets(self):
        self.assertEqual(len(self.ds.targets), 80)

    def test_loads_260_probes(self):
        self.assertEqual(len(self.ds.probes), 260)

    def test_loads_80_cover_entries(self):
        self.assertEqual(len(self.ds.baseline_coverage), 80)

    def test_no_duplicate_ids(self):
        target_ids = [t.target_id for t in self.ds.targets]
        probe_ids = [p.probe_id for p in self.ds.probes]
        self.assertEqual(len(target_ids), len(set(target_ids)))
        self.assertEqual(len(probe_ids), len(set(probe_ids)))

    def test_target_fields(self):
        t = self.ds.targets[0]
        self.assertIsInstance(t.target_id, str)
        self.assertIsInstance(t.chr, str)
        self.assertIsInstance(t.start, int)
        self.assertIsInstance(t.end, int)
        self.assertIsInstance(t.clinical_weight, float)
        self.assertTrue(t.start <= t.end)

    def test_probe_fields(self):
        p = self.ds.probes[0]
        self.assertIsInstance(p.probe_id, str)
        self.assertIsInstance(p.cost, float)
        self.assertIsInstance(p.GC, float)
        self.assertIsInstance(p.Tm, float)
        self.assertTrue(p.start <= p.end)


class TestCoverageMatrix(unittest.TestCase):
    """Test coverage matrix computation."""

    def setUp(self):
        self.ds = load_dataset(
            os.path.join(os.path.dirname(__file__), "..", "targets.csv"),
            os.path.join(os.path.dirname(__file__), "..", "probes.csv"),
            os.path.join(os.path.dirname(__file__), "..", "cover.csv"),
        )
        self.A = compute_coverage_matrix(self.ds)

    def test_shape(self):
        self.assertEqual(self.A.shape, (80, 260))

    def test_binary(self):
        self.assertTrue(np.all((self.A == 0) | (self.A == 1)))

    def test_cover_csv_respected(self):
        # Every cover.csv entry should be reflected in A
        for entry in self.ds.baseline_coverage:
            ti = next(i for i, t in enumerate(self.ds.targets) if t.target_id == entry.target_id)
            pi = next(i for i, p in enumerate(self.ds.probes) if p.probe_id == entry.probe_id)
            self.assertEqual(self.A[ti, pi], 1.0)

    def test_every_target_has_at_least_one_cover(self):
        row_sums = self.A.sum(axis=1)
        self.assertTrue(np.all(row_sums >= 1))

    def test_coordinate_overlap_supplements(self):
        # Verify coordinate overlap rule: same chr, intervals intersect
        for ti, t in enumerate(self.ds.targets):
            for pi, p in enumerate(self.ds.probes):
                if p.chr == t.chr and p.start <= t.end and p.end >= t.start:
                    self.assertEqual(self.A[ti, pi], 1.0)


class TestQUBO(unittest.TestCase):
    """Test QUBO matrix construction."""

    def setUp(self):
        self.ds = load_dataset(
            os.path.join(os.path.dirname(__file__), "..", "targets.csv"),
            os.path.join(os.path.dirname(__file__), "..", "probes.csv"),
            os.path.join(os.path.dirname(__file__), "..", "cover.csv"),
        )
        self.A = compute_coverage_matrix(self.ds)
        self.config = QuboConfig(P_B=10.0, rho=1.0, gamma=0.1, tau=0.1, alpha=5.0, xi=2.0)
        self.budget = baseline_cost(self.ds)
        self.Q = build_qubo(self.ds, self.A, self.config, self.budget)

    def test_shape(self):
        self.assertEqual(self.Q.shape, (260, 260))

    def test_upper_triangular(self):
        self.assertTrue(np.allclose(self.Q, np.triu(self.Q)))

    def test_qform_binary(self):
        x = np.zeros(260)
        x[0] = 1.0
        val = qform(self.Q, x)
        self.assertEqual(val, self.Q[0, 0])

    def test_qubo_constant(self):
        c = qubo_constant(self.ds, self.A, self.config, self.budget)
        self.assertIsInstance(c, float)


class TestObjective(unittest.TestCase):
    """Test exact objective evaluation."""

    def setUp(self):
        self.ds = load_dataset(
            os.path.join(os.path.dirname(__file__), "..", "targets.csv"),
            os.path.join(os.path.dirname(__file__), "..", "probes.csv"),
            os.path.join(os.path.dirname(__file__), "..", "cover.csv"),
        )
        self.A = compute_coverage_matrix(self.ds)
        self.config = QuboConfig()
        self.budget = baseline_cost(self.ds)
        self.evaluator = ObjectiveEvaluator(self.ds, self.A, self.config, self.budget)

    def test_evaluate_baseline(self):
        baseline_ids = {e.probe_id for e in self.ds.baseline_coverage}
        sol = self.evaluator.evaluate(
            baseline_ids, solver="test", instance="full", novelty=False, stage=0
        )
        self.assertEqual(sol.weighted_coverage, 1.0)
        self.assertEqual(sol.num_probes, len(baseline_ids))
        self.assertEqual(sol.uncovered_target_count, 0)

    def test_evaluate_empty(self):
        sol = self.evaluator.evaluate(
            set(), solver="test", instance="full", novelty=False, stage=0
        )
        self.assertEqual(sol.weighted_coverage, 0.0)
        self.assertEqual(sol.uncovered_target_count, 80)
        self.assertEqual(sol.num_probes, 0)

    def test_metrics_in_range(self):
        baseline_ids = {e.probe_id for e in self.ds.baseline_coverage}
        sol = self.evaluator.evaluate(
            baseline_ids, solver="test", instance="full", novelty=False, stage=0
        )
        self.assertGreaterEqual(sol.weighted_coverage, 0.0)
        self.assertLessEqual(sol.weighted_coverage, 1.0)
        self.assertGreaterEqual(sol.budget_utilization, 0.0)
        self.assertGreaterEqual(sol.gc_deviation, 0.0)
        self.assertGreaterEqual(sol.tm_deviation, 0.0)


class TestStats(unittest.TestCase):
    """Test statistical functions."""

    def test_mean_std(self):
        from panel_design.stats import mean_std
        m, s = mean_std([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(m, 3.0)
        self.assertAlmostEqual(s, np.std([1,2,3,4,5], ddof=1))

    def test_bootstrap_ci(self):
        from panel_design.stats import bootstrap_ci
        lo, hi = bootstrap_ci([1.0, 2.0, 3.0], n_bootstrap=1000, seed=42)
        self.assertLessEqual(lo, hi)

    def test_cohen_d(self):
        from panel_design.stats import cohen_d
        d = cohen_d([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        self.assertLess(d, 0)  # A < B so negative


if __name__ == "__main__":
    unittest.main()
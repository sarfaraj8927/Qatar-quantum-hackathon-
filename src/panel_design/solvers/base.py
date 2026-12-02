"""Base solver interface and result container.

All solvers implement the same interface:

    result = solver.solve(ds, A, evaluator, config, budget, seed)

Returns a SolverResult with a Solution plus solver-specific metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..data import Dataset
from ..objective import ObjectiveEvaluator, Solution
from ..qubo import QuboConfig


@dataclass
class SolverResult:
    """Result from a single solver run."""

    solution: Solution
    solver_name: str
    instance_type: str = "full"          # "full" or "reduced"
    n_qubits: int = 0
    qubo_matrix: Optional[np.ndarray] = None
    qubo_constant: float = 0.0
    runtime_seconds: float = 0.0
    convergence_curve: list = field(default_factory=list)  # objective vs iteration
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "solver": self.solver_name,
            "instance": self.instance_type,
            "n_qubits": self.n_qubits,
            "runtime_seconds": self.runtime_seconds,
            "qubo_constant": self.qubo_constant,
            "convergence_curve": self.convergence_curve,
            "metadata": self.metadata,
            **self.solution.to_dict(),
        }


class BaseSolver(ABC):
    """Abstract base class for all probe-selection solvers."""

    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.seed = seed

    @abstractmethod
    def solve(
        self,
        ds: Dataset,
        A: np.ndarray,
        evaluator: ObjectiveEvaluator,
        config: QuboConfig,
        budget: float,
    ) -> SolverResult:
        """Run the solver and return a result."""
        ...
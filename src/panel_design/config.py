"""Configuration dataclasses for research-grade experiments.

Defines all hyperparameters, solver settings, and experiment controls
in a single, version-controllable location.  Configs can be serialized
to/from JSON for reproducibility (IEEE/npj Quantum standard).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class QuboConfig:
    """QUBO penalty / reward coefficients."""

    P_B: float = 10.0   # budget feasibility penalty
    rho: float = 1.0    # off-target rate penalty
    gamma: float = 0.1  # GC deviation penalty
    tau: float = 0.1    # Tm deviation penalty
    alpha: float = 5.0  # coverage reward coefficient
    xi: float = 2.0     # over-coverage penalty

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "QuboConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class NoveltyConfig:
    """Novelty component configuration."""

    n_stages: int = 5
    P_B_start_ratio: float = 0.1   # P_B_start = P_B * ratio
    P_B_end_ratio: float = 1.0     # P_B_end = P_B * ratio
    alpha_start_ratio: float = 0.2  # alpha_start = alpha * ratio
    alpha_end_ratio: float = 1.0   # alpha_end = alpha * ratio
    repair_enabled: bool = True
    portfolio_enabled: bool = True


@dataclass
class SolverConfig:
    """Per-solver hyperparameters."""

    # Simulated annealing
    sa_n_steps: int = 30000
    sa_t0: float = 10.0
    sa_t1: float = 0.01

    # Quantum-inspired SA
    qi_n_steps: int = 60000
    qi_t0: float = 20.0
    qi_t1: float = 0.001

    # QAOA (reduced instance only)
    qaoa_p_layers: int = 2
    qaoa_shots: int = 2048
    qaoa_max_qubits: int = 30

    # ILP
    ilp_time_limit: int = 300  # seconds


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    # Data paths
    targets_path: str = "targets.csv"
    probes_path: str = "probes.csv"
    cover_path: str = "cover.csv"

    # Output
    output_dir: str = "output"

    # Budget
    budget: Optional[float] = None  # None -> baseline cost from cover.csv
    budget_sweep: bool = False
    budget_sweep_values: list = field(default_factory=lambda: [80, 100, 120, 140, 155, 180, 200])

    # Reproducibility
    seeds: list = field(default_factory=lambda: [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021])
    n_seeds: int = 10

    # Solver toggles
    run_greedy: bool = True
    run_sa: bool = True
    run_quantum_inspired_sa: bool = True
    run_qaoa: bool = True
    run_ilp: bool = True
    run_adaptive_annealing: bool = True

    # Novelty toggles
    novelty_enabled: bool = True
    repair_enabled: bool = True

    # QUBO coefficients
    qubo: QuboConfig = field(default_factory=QuboConfig)
    novelty: NoveltyConfig = field(default_factory=NoveltyConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    # Ablation
    ablation: bool = False  # run novelty on/off comparison

    def to_dict(self) -> dict:
        return {
            "targets_path": self.targets_path,
            "probes_path": self.probes_path,
            "cover_path": self.cover_path,
            "output_dir": self.output_dir,
            "budget": self.budget,
            "budget_sweep": self.budget_sweep,
            "budget_sweep_values": self.budget_sweep_values,
            "seeds": self.seeds,
            "n_seeds": self.n_seeds,
            "run_greedy": self.run_greedy,
            "run_sa": self.run_sa,
            "run_quantum_inspired_sa": self.run_quantum_inspired_sa,
            "run_qaoa": self.run_qaoa,
            "run_ilp": self.run_ilp,
            "run_adaptive_annealing": self.run_adaptive_annealing,
            "novelty_enabled": self.novelty_enabled,
            "repair_enabled": self.repair_enabled,
            "qubo": self.qubo.to_dict(),
            "novelty": self.novelty.__dict__,
            "solver": asdict(self.solver),
            "ablation": self.ablation,
        }

    def save(self, path: str | Path) -> None:
        """Save configuration to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from JSON."""
        with open(path) as f:
            d = json.load(f)
        return cls(
            targets_path=d.get("targets_path", "targets.csv"),
            probes_path=d.get("probes_path", "probes.csv"),
            cover_path=d.get("cover_path", "cover.csv"),
            output_dir=d.get("output_dir", "output"),
            budget=d.get("budget"),
            budget_sweep=d.get("budget_sweep", False),
            budget_sweep_values=d.get("budget_sweep_values", [80, 100, 120, 140, 155, 180, 200]),
            seeds=d.get("seeds", [42]),
            n_seeds=d.get("n_seeds", 10),
            run_greedy=d.get("run_greedy", True),
            run_sa=d.get("run_sa", True),
            run_quantum_inspired_sa=d.get("run_quantum_inspired_sa", True),
            run_qaoa=d.get("run_qaoa", True),
            run_ilp=d.get("run_ilp", True),
            run_adaptive_annealing=d.get("run_adaptive_annealing", True),
            novelty_enabled=d.get("novelty_enabled", True),
            repair_enabled=d.get("repair_enabled", True),
            qubo=QuboConfig.from_dict(d.get("qubo", {})),
            novelty=NoveltyConfig(**{k: v for k, v in d.get("novelty", {}).items()
                                     if k in NoveltyConfig.__dataclass_fields__}),
            solver=SolverConfig(**{k: v for k, v in d.get("solver", {}).items()
                                   if k in SolverConfig.__dataclass_fields__}),
            ablation=d.get("ablation", False),
        )
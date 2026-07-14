"""A common evaluation harness for neural and classical solvers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from neural_anneal.baselines.greedy import greedy_multistart
from neural_anneal.baselines.sa import simulated_annealing
from neural_anneal.energy import greedy_bit_flip, qubo_energy


@dataclass(frozen=True)
class BenchmarkResult:
    method: str
    energy: float
    quality: float | None
    energy_evaluations: int
    wall_seconds: float
    postprocessed: bool
    bits: list[int]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return mean and percentile bootstrap confidence interval over instances."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a non-empty one-dimensional collection")
    if not 0 < confidence < 1 or resamples < 1:
        raise ValueError("confidence must be in (0,1) and resamples must be positive")
    rng = np.random.default_rng(seed)
    sampled = rng.choice(array, size=(resamples, array.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(sampled, (alpha, 1.0 - alpha))
    return float(array.mean()), float(low), float(high)


def _quality(energy: float, reference_energy: float | None) -> float | None:
    if reference_energy is None:
        return None
    # MaxCut is represented as negative cut value. For a generic minimization
    # QUBO this remains a clearly documented signed objective ratio.
    if reference_energy < 0 and energy <= 0:
        return energy / reference_energy
    scale = max(abs(reference_energy), 1e-12)
    return 1.0 - (energy - reference_energy) / scale


def benchmark_instance(
    q: Tensor,
    *,
    model: nn.Module | None = None,
    methods: tuple[str, ...] = ("greedy", "sa", "neural"),
    budget: int = 10_000,
    reference_energy: float | None = None,
    postprocess: bool = True,
    seed: int = 0,
) -> list[BenchmarkResult]:
    """Evaluate methods using energy evaluations as the primary budget unit."""
    results: list[BenchmarkResult] = []
    for method in methods:
        start = perf_counter()
        if method == "greedy":
            # Approximate restart count so the local-search accounting stays near budget.
            restarts = max(1, budget // max(q.shape[-1] ** 2, 1))
            bits, energy, evaluations = greedy_multistart(q, restarts=restarts, seed=seed)
        elif method == "sa":
            bits, energy, evaluations = simulated_annealing(q, budget=budget, seed=seed)
        elif method == "neural":
            if model is None:
                raise ValueError("model is required for the neural method")
            conditional = model.__class__.__name__ == "ConditionalTransformer"
            bits_batch = model.sample(q, budget) if conditional else model.sample(budget)
            energies = qubo_energy(bits_batch, q)
            index = int(energies.argmin().item())
            bits, energy, evaluations = bits_batch[index], float(energies[index].item()), budget
        else:
            raise ValueError(f"unknown method: {method}")

        if postprocess:
            refined, extra = greedy_bit_flip(bits, q)
            refined_energy = float(qubo_energy(refined, q).item())
            evaluations += extra + 1
            if refined_energy < energy:
                bits, energy = refined, refined_energy
        results.append(
            BenchmarkResult(
                method,
                energy,
                _quality(energy, reference_energy),
                evaluations,
                perf_counter() - start,
                postprocess,
                bits.detach().cpu().int().tolist(),
            )
        )
    return results

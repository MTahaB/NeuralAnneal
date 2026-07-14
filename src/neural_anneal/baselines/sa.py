"""Vectorized, budget-matched simulated annealing."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from neural_anneal.energy import bit_flip_deltas, qubo_energy


def simulated_annealing(
    q: Tensor,
    *,
    budget: int = 10_000,
    chains: int = 32,
    start_temperature: float | None = None,
    end_temperature: float = 0.01,
    seed: int = 0,
) -> tuple[Tensor, float, int]:
    """Run Metropolis bit flips and count one energy evaluation per proposal."""
    if budget < chains or chains < 1:
        raise ValueError("budget must be at least the number of chains")
    device = q.device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = q.shape[-1]
    bits = torch.randint(0, 2, (chains, n), generator=generator, device=device)
    energies = qubo_energy(bits, q)
    best_bits = bits.clone()
    best_energies = energies.clone()
    # A robust instance-scaled default; tuning can override it explicitly.
    if start_temperature is None:
        start_temperature = max(float(q.abs().sum(dim=-1).mean().item()), 1e-3)
    proposals = budget - chains
    steps = math.ceil(proposals / chains)
    used = chains
    for step in range(steps):
        active = min(chains, budget - used)
        if active <= 0:
            break
        fraction = step / max(steps - 1, 1)
        temperature = start_temperature * (end_temperature / start_temperature) ** fraction
        indices = torch.randint(0, n, (active,), generator=generator, device=device)
        deltas_all = bit_flip_deltas(bits[:active], q)
        rows = torch.arange(active, device=device)
        deltas = deltas_all[rows, indices]
        random_values = torch.rand(active, generator=generator, device=device)
        accept = (deltas <= 0) | (random_values < torch.exp(-deltas / temperature))
        accepted_rows = rows[accept]
        bits[accepted_rows, indices[accept]] = 1 - bits[accepted_rows, indices[accept]]
        energies[:active] = energies[:active] + torch.where(accept, deltas, 0.0)
        improved = energies[:active] < best_energies[:active]
        best_energies[:active] = torch.where(improved, energies[:active], best_energies[:active])
        best_bits[:active][improved] = bits[:active][improved]
        used += active
    best = int(best_energies.argmin().item())
    return best_bits[best], float(best_energies[best].item()), used


def simulated_annealing_samples(
    q: Tensor,
    *,
    num_samples: int,
    sweeps: int = 4,
    start_temperature: float | None = None,
    end_temperature: float = 0.01,
    seed: int = 0,
) -> tuple[Tensor, Tensor, int]:
    """Return one best-seen solution from each independent SA restart.

    Every restart receives the same number of sweeps. This is useful for honest
    best-of-K curves: prefixes of the returned population share one fixed
    sampling protocol, so solution quality cannot worsen as K increases.
    """
    if num_samples < 1 or sweeps < 1:
        raise ValueError("num_samples and sweeps must be positive")
    device = q.device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = q.shape[-1]
    bits = torch.randint(0, 2, (num_samples, n), generator=generator, device=device)
    energies = qubo_energy(bits, q)
    best_bits = bits.clone()
    best_energies = energies.clone()
    if start_temperature is None:
        start_temperature = max(float(q.abs().sum(dim=-1).mean().item()), 1e-3)
    steps = sweeps * n
    rows = torch.arange(num_samples, device=device)
    for step in range(steps):
        fraction = step / max(steps - 1, 1)
        temperature = start_temperature * (end_temperature / start_temperature) ** fraction
        indices = torch.randint(0, n, (num_samples,), generator=generator, device=device)
        deltas = bit_flip_deltas(bits, q)[rows, indices]
        random_values = torch.rand(num_samples, generator=generator, device=device)
        accept = (deltas <= 0) | (random_values < torch.exp(-deltas / temperature))
        accepted_rows = rows[accept]
        bits[accepted_rows, indices[accept]] = 1 - bits[accepted_rows, indices[accept]]
        energies = energies + torch.where(accept, deltas, 0.0)
        improved = energies < best_energies
        best_energies = torch.where(improved, energies, best_energies)
        best_bits[improved] = bits[improved]
    evaluations = num_samples * (1 + steps)
    return best_bits, best_energies, evaluations


def tune_simulated_annealing(
    q_instances: Tensor,
    *,
    start_temperatures: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0),
    end_temperatures: tuple[float, ...] = (0.001, 0.01, 0.1),
    budget_per_instance: int = 2_000,
    chains: int = 32,
    seed: int = 0,
) -> dict[str, float]:
    """Tune SA on a separate stack of QUBOs and return the best schedule.

    The tuning evaluations are intentionally external to the final benchmark
    budget, but callers should report them as a separate model-selection cost.
    """
    if q_instances.ndim != 3:
        raise ValueError("q_instances must have shape (instances, n, n)")
    best_score = float("inf")
    best_parameters: dict[str, float] | None = None
    for start in start_temperatures:
        for end in end_temperatures:
            if end >= start:
                continue
            energies = [
                simulated_annealing(
                    q,
                    budget=budget_per_instance,
                    chains=min(chains, budget_per_instance),
                    start_temperature=start,
                    end_temperature=end,
                    seed=seed + index,
                )[1]
                for index, q in enumerate(q_instances)
            ]
            score = sum(energies) / len(energies)
            if score < best_score:
                best_score = score
                best_parameters = {
                    "start_temperature": start,
                    "end_temperature": end,
                    "mean_tuning_energy": score,
                    "tuning_evaluations": float(len(energies) * budget_per_instance),
                }
    if best_parameters is None:
        raise ValueError("temperature grid contains no valid start > end pair")
    return best_parameters

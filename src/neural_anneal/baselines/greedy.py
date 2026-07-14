"""Budget-transparent random-restart greedy search."""

from __future__ import annotations

import torch
from torch import Tensor

from neural_anneal.energy import greedy_bit_flip, qubo_energy


def greedy_multistart(
    q: Tensor,
    *,
    restarts: int = 32,
    seed: int = 0,
    max_passes: int | None = None,
) -> tuple[Tensor, float, int]:
    """Return best bits, energy, and number of energy-equivalent evaluations."""
    generator = torch.Generator(device=q.device).manual_seed(seed)
    initial = torch.randint(
        0, 2, (restarts, q.shape[-1]), generator=generator, device=q.device
    )
    solutions, evaluations = greedy_bit_flip(initial, q, max_passes)
    energies = qubo_energy(solutions, q)
    best = int(energies.argmin().item())
    return solutions[best], float(energies[best].item()), evaluations + restarts


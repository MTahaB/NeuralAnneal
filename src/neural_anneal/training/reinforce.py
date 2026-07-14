"""Direct expected-energy minimization with a moving-average baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import Tensor, nn

from neural_anneal.energy import qubo_energy


@dataclass
class TrainHistory:
    step: list[int] = field(default_factory=list)
    mean_energy: list[float] = field(default_factory=list)
    best_energy: list[float] = field(default_factory=list)
    temperature: list[float] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    energy_evaluations: list[int] = field(default_factory=list)


def _sample_and_log_prob(model: nn.Module, q: Tensor, batch_size: int) -> tuple[Tensor, Tensor]:
    conditional = model.__class__.__name__ == "ConditionalTransformer"
    if conditional:
        bits = model.sample(q, batch_size)
        log_prob = model.log_prob(bits, q)
    else:
        bits = model.sample(batch_size)
        log_prob = model.log_prob(bits)
    return bits, log_prob


def train_score_function(
    model: nn.Module,
    q: Tensor,
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    temperature_at: Callable[[int], float],
    baseline_decay: float = 0.9,
    grad_clip: float = 1.0,
) -> TrainHistory:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    device = next(model.parameters()).device
    q = q.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = TrainHistory()
    baseline: Tensor | None = None
    best = float("inf")
    evaluations = 0
    model.train()
    for step in range(steps):
        bits, log_prob = _sample_and_log_prob(model, q, batch_size)
        energies = qubo_energy(bits, q)
        temperature = float(temperature_at(step))
        # Score estimator for E_q[E + T log q]. The +T term in the exact
        # derivative has zero expectation and is safely absorbed by the baseline.
        costs = energies + temperature * log_prob.detach()
        batch_mean = costs.mean().detach()
        baseline = batch_mean if baseline is None else (
            baseline_decay * baseline + (1.0 - baseline_decay) * batch_mean
        )
        advantages = costs.detach() - baseline
        loss = (advantages * log_prob).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        evaluations += energies.numel()
        best = min(best, float(energies.min().item()))
        history.step.append(step)
        history.mean_energy.append(float(energies.mean().item()))
        history.best_energy.append(best)
        history.temperature.append(temperature)
        history.entropy.append(float((-log_prob).mean().item()))
        history.energy_evaluations.append(evaluations)
    return history


def train_reinforce(
    model: nn.Module,
    q: Tensor,
    *,
    steps: int = 500,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    baseline_decay: float = 0.9,
) -> TrainHistory:
    """Train at T=0, directly minimizing expected energy."""
    return train_score_function(
        model,
        q,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        temperature_at=lambda _: 0.0,
        baseline_decay=baseline_decay,
    )


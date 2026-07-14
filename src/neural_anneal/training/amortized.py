"""Family-level training for the conditional sampler."""

from __future__ import annotations

import torch
from torch import Tensor

from neural_anneal.energy import qubo_energy
from neural_anneal.models.conditioning import ConditionalTransformer
from neural_anneal.training.reinforce import TrainHistory
from neural_anneal.training.schedules import make_schedule


def train_amortized(
    model: ConditionalTransformer,
    q_instances: Tensor,
    *,
    steps: int = 1_000,
    instances_per_step: int = 64,
    learning_rate: float = 3e-4,
    start_temperature: float = 2.0,
    end_temperature: float = 0.01,
    schedule: str = "geometric",
    baseline_decay: float = 0.9,
    seed: int = 0,
) -> TrainHistory:
    """Train across QUBOs by drawing one solution for each sampled instance."""
    if q_instances.ndim != 3 or q_instances.shape[-1] != q_instances.shape[-2]:
        raise ValueError("q_instances must have shape (instances, n, n)")
    device = next(model.parameters()).device
    q_instances = q_instances.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    temperature_at = make_schedule(schedule, steps, start_temperature, end_temperature)
    generator = torch.Generator(device=device).manual_seed(seed)
    history = TrainHistory()
    baseline: Tensor | None = None
    evaluations = 0
    best = float("inf")
    model.train()
    for step in range(steps):
        indices = torch.randint(
            q_instances.shape[0],
            (instances_per_step,),
            generator=generator,
            device=device,
        )
        q_batch = q_instances[indices]
        bits = model.sample(q_batch)
        log_prob = model.log_prob(bits, q_batch)
        energies = qubo_energy(bits, q_batch)
        temperature = float(temperature_at(step))
        costs = energies + temperature * log_prob.detach()
        batch_mean = costs.mean().detach()
        baseline = batch_mean if baseline is None else (
            baseline_decay * baseline + (1.0 - baseline_decay) * batch_mean
        )
        loss = ((costs.detach() - baseline) * log_prob).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        evaluations += instances_per_step
        best = min(best, float(energies.min().item()))
        history.step.append(step)
        history.mean_energy.append(float(energies.mean().item()))
        history.best_energy.append(best)
        history.temperature.append(temperature)
        history.entropy.append(float((-log_prob).mean().item()))
        history.energy_evaluations.append(evaluations)
    return history


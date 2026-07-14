"""Temperature-annealed variational free-energy training."""

from __future__ import annotations

from torch import Tensor, nn

from neural_anneal.training.reinforce import TrainHistory, train_score_function
from neural_anneal.training.schedules import make_schedule


def train_vna(
    model: nn.Module,
    q: Tensor,
    *,
    steps: int = 500,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    start_temperature: float = 2.0,
    end_temperature: float = 0.01,
    schedule: str = "geometric",
    baseline_decay: float = 0.9,
) -> TrainHistory:
    """Minimize F_T = E_q[E] - T H[q] while annealing T toward zero."""
    temperature_at = make_schedule(schedule, steps, start_temperature, end_temperature)
    return train_score_function(
        model,
        q,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        temperature_at=temperature_at,
        baseline_decay=baseline_decay,
    )

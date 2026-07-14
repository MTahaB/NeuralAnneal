"""Temperature schedules for variational neural annealing."""

from __future__ import annotations


def linear_temperature(step: int, total_steps: int, start: float, end: float = 0.01) -> float:
    if total_steps <= 1:
        return end
    fraction = min(max(step / (total_steps - 1), 0.0), 1.0)
    return start + fraction * (end - start)


def geometric_temperature(
    step: int, total_steps: int, start: float, end: float = 0.01
) -> float:
    if start <= 0 or end <= 0:
        raise ValueError("geometric temperatures must be positive")
    if total_steps <= 1:
        return end
    fraction = min(max(step / (total_steps - 1), 0.0), 1.0)
    return start * (end / start) ** fraction


def make_schedule(kind: str, total_steps: int, start: float, end: float):
    schedule = geometric_temperature if kind == "geometric" else linear_temperature
    if kind not in {"geometric", "linear"}:
        raise ValueError(f"unknown schedule: {kind}")
    return lambda step: schedule(step, total_steps, start, end)


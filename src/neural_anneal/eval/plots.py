"""Publication-friendly plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from neural_anneal.training.reinforce import TrainHistory


def plot_training_histories(
    histories: dict[str, TrainHistory], output: str | Path, *, title: str = "Training"
) -> Path:
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    for label, history in histories.items():
        axis.plot(history.energy_evaluations, history.best_energy, label=label)
    axis.set(xlabel="Energy evaluations", ylabel="Best QUBO energy", title=title)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_budget_curve(rows: Iterable[dict], output: str | Path) -> Path:
    frame = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    for method, group in frame.groupby("method"):
        ordered = group.sort_values("energy_evaluations")
        axis.plot(ordered.energy_evaluations, ordered.energy, marker="o", label=method)
    axis.set(xscale="log", xlabel="Energy evaluations", ylabel="Best QUBO energy")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output

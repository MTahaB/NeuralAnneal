"""MaxCut graph families and their exact QUBO representation."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class MaxCutInstance:
    q: Tensor
    graph: nx.Graph
    name: str
    seed: int

    def cut_value(self, bits: Tensor) -> Tensor:
        """Return positive cut weights (the QUBO energy is their negative)."""
        from neural_anneal.energy import qubo_energy

        return -qubo_energy(bits, self.q)


def graph_to_qubo(graph: nx.Graph, dtype: torch.dtype = torch.float32) -> Tensor:
    """Build a symmetric Q such that x^T Q x equals minus the cut weight."""
    n = graph.number_of_nodes()
    q = torch.zeros((n, n), dtype=dtype)
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        q[u, u] -= weight
        q[v, v] -= weight
        q[u, v] += weight
        q[v, u] += weight
    return q


def generate_maxcut(
    n: int,
    family: str = "er",
    *,
    p: float = 0.5,
    weighted: bool = False,
    seed: int = 0,
) -> MaxCutInstance:
    """Generate an ER or 3-regular MaxCut instance deterministically."""
    if n < 2:
        raise ValueError("n must be at least 2")
    family = family.lower().replace("_", "-")
    if family == "er":
        graph = nx.gnp_random_graph(n, p, seed=seed)
    elif family in {"regular", "3-regular"}:
        if n < 4 or (3 * n) % 2:
            raise ValueError("3-regular graphs require even n >= 4")
        graph = nx.random_regular_graph(3, n, seed=seed)
    else:
        raise ValueError(f"unknown MaxCut family: {family}")

    rng = np.random.default_rng(seed)
    for _, _, data in graph.edges(data=True):
        data["weight"] = float(rng.uniform()) if weighted else 1.0
    label = f"maxcut-{family}-n{n}-{'weighted' if weighted else 'unweighted'}"
    return MaxCutInstance(graph_to_qubo(graph), graph, label, seed)


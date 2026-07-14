"""Exact enumeration for small QUBOs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from neural_anneal.energy import qubo_energy


@dataclass(frozen=True)
class SolveResult:
    bits: Tensor
    energy: float
    status: str
    evaluations: int | None


def solve_exact(q: Tensor, *, max_variables: int = 24, chunk_size: int = 1 << 18) -> SolveResult:
    """Enumerate every assignment for n <= ``max_variables`` in bounded chunks."""
    n = q.shape[-1]
    if q.ndim != 2 or q.shape[0] != n:
        raise ValueError("Q must be a square matrix")
    if n > max_variables:
        raise ValueError(
            f"exact enumeration is limited to n <= {max_variables}; got {n}. "
            "Use SA or install an external MIP/CP-SAT solver for larger instances."
        )
    total = 1 << n
    shifts = torch.arange(n, device=q.device, dtype=torch.int64)
    best_energy = float("inf")
    best_bits: Tensor | None = None
    for start in range(0, total, chunk_size):
        integers = torch.arange(start, min(start + chunk_size, total), device=q.device)
        bits = ((integers.unsqueeze(1) >> shifts) & 1).to(torch.long)
        energies = qubo_energy(bits, q)
        value, index = energies.min(dim=0)
        if float(value.item()) < best_energy:
            best_energy = float(value.item())
            best_bits = bits[int(index.item())].clone()
    assert best_bits is not None
    return SolveResult(best_bits, best_energy, "optimal", total)


def solve_cpsat(
    q: Tensor,
    *,
    time_limit: float = 60.0,
    coefficient_scale: int = 1_000_000,
    seed: int = 0,
) -> SolveResult:
    """Solve a floating-point QUBO through an integer-scaled CP-SAT model.

    A proven CP-SAT result is labelled ``optimal``; a time-limited incumbent is
    deliberately labelled ``best-known``. OR-Tools is an optional dependency.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise RuntimeError("CP-SAT requires: pip install 'neural-anneal[solver]'") from error
    q_cpu = q.detach().cpu().double()
    n = q_cpu.shape[-1]
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{i}") for i in range(n)]
    terms = []
    for i in range(n):
        coefficient = int(round(float(q_cpu[i, i]) * coefficient_scale))
        if coefficient:
            terms.append(coefficient * x[i])
        for j in range(i + 1, n):
            pair_coefficient = int(
                round(float(q_cpu[i, j] + q_cpu[j, i]) * coefficient_scale)
            )
            if pair_coefficient:
                product = model.new_bool_var(f"x_{i}_{j}")
                model.add_multiplication_equality(product, (x[i], x[j]))
                terms.append(pair_coefficient * product)
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    if not feasible:
        raise RuntimeError(f"CP-SAT found no feasible assignment (status={solver.status_name(status)})")
    bits = torch.tensor([solver.value(variable) for variable in x], dtype=torch.long, device=q.device)
    energy = float(qubo_energy(bits, q).item())
    label = "optimal" if status == cp_model.OPTIMAL else "best-known"
    return SolveResult(bits, energy, label, None)


def solve_reference(q: Tensor, *, time_limit: float = 60.0, seed: int = 0) -> SolveResult:
    """Use exact enumeration up to 24 variables and CP-SAT above it."""
    if q.shape[-1] <= 24:
        return solve_exact(q)
    return solve_cpsat(q, time_limit=time_limit, seed=seed)

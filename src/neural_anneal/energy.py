"""GPU-friendly QUBO energy and local-search utilities."""

from __future__ import annotations

import torch
from torch import Tensor


def qubo_energy(bits: Tensor, q: Tensor) -> Tensor:
    """Return x^T Q x for a batch of bit vectors.

    ``bits`` may have shape ``(n,)`` or ``(..., n)``. ``q`` may be a single
    ``(n, n)`` matrix or a matching batch ``(..., n, n)``.
    """
    bits = bits.to(dtype=q.dtype, device=q.device)
    if q.ndim == 2:
        return torch.einsum("...i,ij,...j->...", bits, q, bits)
    return torch.einsum("...i,...ij,...j->...", bits, q, bits)


def bit_flip_deltas(bits: Tensor, q: Tensor) -> Tensor:
    """Energy changes for independently flipping every bit.

    QUBOs are symmetrized here, so callers may provide triangular matrices.
    """
    x = bits.to(dtype=q.dtype, device=q.device)
    q_sym = 0.5 * (q + q.transpose(-1, -2))
    field = torch.einsum("...ij,...j->...i", q_sym, x) if q.ndim > 2 else x @ q_sym
    direction = 1.0 - 2.0 * x
    diagonal = torch.diagonal(q_sym, dim1=-2, dim2=-1)
    return 2.0 * direction * field + diagonal


def greedy_bit_flip(bits: Tensor, q: Tensor, max_passes: int | None = None) -> tuple[Tensor, int]:
    """Apply best-improvement bit-flip search; return solutions and eval count."""
    single = bits.ndim == 1
    current = bits.unsqueeze(0).clone() if single else bits.clone()
    n = current.shape[-1]
    limit = max_passes if max_passes is not None else n
    evaluations = 0
    for _ in range(limit):
        deltas = bit_flip_deltas(current, q)
        evaluations += current.shape[0] * n
        best_delta, indices = deltas.min(dim=-1)
        improving = best_delta < -1e-10
        if not bool(improving.any()):
            break
        rows = torch.arange(current.shape[0], device=current.device)[improving]
        current[rows, indices[improving]] = 1 - current[rows, indices[improving]]
    return (current[0] if single else current), evaluations


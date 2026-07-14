"""Synthetic mean-variance portfolio QUBOs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class PortfolioInstance:
    q: Tensor
    mean: Tensor
    covariance: Tensor
    cardinality: int
    penalty: float
    constant: float
    seed: int

    def violations(self, bits: Tensor) -> Tensor:
        return (bits.sum(dim=-1) - self.cardinality).abs()


def portfolio_to_qubo(
    mean: Tensor,
    covariance: Tensor,
    cardinality: int,
    *,
    risk_aversion: float = 1.0,
    return_scale: float = 1.0,
    penalty: float = 5.0,
) -> tuple[Tensor, float]:
    """Encode risk*x'Cov*x - return*mu'x + penalty*(sum(x)-k)^2."""
    n = mean.numel()
    if not 0 <= cardinality <= n:
        raise ValueError("cardinality must lie between 0 and n")
    q = risk_aversion * covariance + penalty * torch.ones_like(covariance)
    diagonal = -return_scale * mean - 2.0 * penalty * cardinality
    q = q + torch.diag(diagonal)
    return q, penalty * float(cardinality**2)


def generate_portfolio(
    n: int,
    *,
    cardinality: int | None = None,
    n_factors: int = 3,
    risk_aversion: float = 1.0,
    return_scale: float = 1.0,
    penalty: float = 5.0,
    seed: int = 0,
) -> PortfolioInstance:
    """Generate a positive-semidefinite factor-model portfolio instance."""
    if n < 2:
        raise ValueError("n must be at least 2")
    k = cardinality if cardinality is not None else max(1, n // 4)
    rng = np.random.default_rng(seed)
    loadings = rng.normal(0.0, 0.25, size=(n, n_factors))
    factor_cov = np.diag(rng.uniform(0.02, 0.12, size=n_factors))
    idiosyncratic = rng.uniform(0.01, 0.08, size=n)
    covariance = loadings @ factor_cov @ loadings.T + np.diag(idiosyncratic)
    mean = rng.normal(0.08, 0.04, size=n)
    mean_t = torch.tensor(mean, dtype=torch.float32)
    covariance_t = torch.tensor(covariance, dtype=torch.float32)
    q, constant = portfolio_to_qubo(
        mean_t,
        covariance_t,
        k,
        risk_aversion=risk_aversion,
        return_scale=return_scale,
        penalty=penalty,
    )
    return PortfolioInstance(q, mean_t, covariance_t, k, penalty, constant, seed)

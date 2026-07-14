"""Seeded QUBO instance generators."""

from neural_anneal.instances.maxcut import MaxCutInstance, generate_maxcut
from neural_anneal.instances.portfolio import PortfolioInstance, generate_portfolio

__all__ = ["MaxCutInstance", "PortfolioInstance", "generate_maxcut", "generate_portfolio"]


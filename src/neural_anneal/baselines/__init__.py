"""Classical QUBO baselines."""

from neural_anneal.baselines.exact import SolveResult, solve_cpsat, solve_exact, solve_reference
from neural_anneal.baselines.greedy import greedy_multistart
from neural_anneal.baselines.sa import simulated_annealing, simulated_annealing_samples

__all__ = [
    "SolveResult",
    "greedy_multistart",
    "simulated_annealing",
    "simulated_annealing_samples",
    "solve_cpsat",
    "solve_exact",
    "solve_reference",
]

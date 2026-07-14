import torch

from neural_anneal.baselines.exact import solve_exact
from neural_anneal.baselines.greedy import greedy_multistart
from neural_anneal.baselines.sa import simulated_annealing, simulated_annealing_samples
from neural_anneal.instances.maxcut import generate_maxcut


def test_exact_solver_finds_known_two_bit_optimum():
    q = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    result = solve_exact(q)
    assert result.energy == -1.0
    assert result.status == "optimal"
    assert result.evaluations == 4


def test_heuristic_budget_accounting_and_reproducibility():
    q = generate_maxcut(8, seed=3).q
    first = simulated_annealing(q, budget=200, chains=8, seed=9)
    second = simulated_annealing(q, budget=200, chains=8, seed=9)
    assert first[1:] == second[1:]
    assert torch.equal(first[0], second[0])
    assert first[2] == 200
    _, _, greedy_evaluations = greedy_multistart(q, restarts=4, seed=9)
    assert greedy_evaluations >= 4


def test_sa_population_supports_monotonic_best_of_k():
    q = generate_maxcut(8, seed=5).q
    _, energies, evaluations = simulated_annealing_samples(
        q, num_samples=16, sweeps=2, seed=1
    )
    prefix_best = torch.cummin(energies, dim=0).values
    assert torch.all(prefix_best[1:] <= prefix_best[:-1])
    assert evaluations == 16 * (1 + 2 * 8)

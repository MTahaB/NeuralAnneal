import torch

from neural_anneal.energy import qubo_energy
from neural_anneal.instances.maxcut import generate_maxcut
from neural_anneal.instances.portfolio import generate_portfolio


def test_maxcut_qubo_is_negative_cut_weight():
    instance = generate_maxcut(8, "3-regular", weighted=True, seed=4)
    bits = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    expected = sum(
        data["weight"]
        for u, v, data in instance.graph.edges(data=True)
        if bits[u] != bits[v]
    )
    assert torch.isclose(qubo_energy(bits, instance.q), torch.tensor(-expected))


def test_portfolio_qubo_matches_original_objective_up_to_constant():
    instance = generate_portfolio(8, cardinality=2, seed=7)
    bits = torch.tensor([1, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
    original = (
        bits @ instance.covariance @ bits
        - instance.mean @ bits
        + instance.penalty * (bits.sum() - instance.cardinality) ** 2
    )
    encoded = qubo_energy(bits, instance.q) + instance.constant
    assert torch.allclose(original, encoded, atol=1e-5)


def test_generators_are_seeded():
    assert torch.equal(generate_maxcut(10, seed=2).q, generate_maxcut(10, seed=2).q)
    assert torch.equal(generate_portfolio(10, seed=2).q, generate_portfolio(10, seed=2).q)


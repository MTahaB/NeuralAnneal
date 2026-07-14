import torch

from neural_anneal.energy import bit_flip_deltas, greedy_bit_flip, qubo_energy


def test_batched_qubo_energy_matches_manual_value():
    q = torch.tensor([[1.0, 2.0], [2.0, -1.0]])
    bits = torch.tensor([[0, 0], [1, 0], [1, 1]])
    assert torch.allclose(qubo_energy(bits, q), torch.tensor([0.0, 1.0, 4.0]))


def test_flip_deltas_match_recomputed_energies():
    q = torch.tensor([[1.0, -0.5], [-0.5, 2.0]])
    bits = torch.tensor([[1, 0], [1, 1]])
    deltas = bit_flip_deltas(bits, q)
    for row in range(bits.shape[0]):
        initial = qubo_energy(bits[row], q)
        for column in range(bits.shape[1]):
            flipped = bits[row].clone()
            flipped[column] = 1 - flipped[column]
            assert torch.allclose(deltas[row, column], qubo_energy(flipped, q) - initial)


def test_greedy_never_worsens_solution():
    q = torch.tensor([[-1.0, 0.75], [0.75, -1.0]])
    bits = torch.tensor([[0, 0], [1, 1]])
    refined, evaluations = greedy_bit_flip(bits, q)
    assert torch.all(qubo_energy(refined, q) <= qubo_energy(bits, q))
    assert evaluations > 0


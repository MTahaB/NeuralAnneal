import torch

from neural_anneal.instances.maxcut import generate_maxcut
from neural_anneal.models.conditioning import ConditionalTransformer, qubo_variable_features
from neural_anneal.models.transformer import AutoregressiveTransformer


def test_autoregressive_logits_are_causal_and_samples_are_binary():
    torch.manual_seed(0)
    model = AutoregressiveTransformer(6, d_model=16, n_heads=2, n_layers=1)
    first = torch.tensor([[0, 0, 0, 0, 0, 0]])
    second = torch.tensor([[0, 0, 0, 1, 1, 1]])
    assert torch.allclose(model(first)[:, :4], model(second)[:, :4], atol=1e-6)
    samples = model.sample(5)
    assert samples.shape == (5, 6)
    assert set(samples.unique().tolist()) <= {0, 1}
    assert model.log_prob(samples).shape == (5,)


def test_conditional_model_accepts_single_and_batched_qubos():
    q = generate_maxcut(6, seed=0).q
    model = ConditionalTransformer(6, d_model=16, n_heads=2, n_layers=1)
    samples = model.sample(q, 3)
    assert model.log_prob(samples, q).shape == (3,)
    batch = torch.stack((q, generate_maxcut(6, seed=1).q))
    assert model.sample(batch).shape == (2, 6)
    assert qubo_variable_features(batch).shape == (2, 6, 6)


import torch

from neural_anneal.instances.maxcut import generate_maxcut
from neural_anneal.models.conditioning import ConditionalTransformer
from neural_anneal.models.transformer import AutoregressiveTransformer
from neural_anneal.training.amortized import train_amortized
from neural_anneal.training.vna import train_vna


def test_vna_training_records_budget_and_temperatures():
    q = generate_maxcut(4, seed=0).q
    model = AutoregressiveTransformer(4, d_model=8, n_heads=2, n_layers=1)
    history = train_vna(model, q, steps=2, batch_size=3, start_temperature=1.0)
    assert history.energy_evaluations == [3, 6]
    assert history.temperature[0] == 1.0
    assert history.temperature[-1] == 0.01


def test_amortized_training_uses_instance_batch():
    qubos = torch.stack([generate_maxcut(4, seed=i).q for i in range(3)])
    model = ConditionalTransformer(4, d_model=8, n_heads=2, n_layers=1)
    history = train_amortized(model, qubos, steps=1, instances_per_step=2)
    assert history.energy_evaluations == [2]


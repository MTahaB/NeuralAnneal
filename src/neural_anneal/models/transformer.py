"""A compact decoder-only Transformer over binary decisions."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class AutoregressiveTransformer(nn.Module):
    """Causal Transformer that exposes exact sample log-probabilities."""

    def __init__(
        self,
        n_variables: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_variables < 1:
            raise ValueError("n_variables must be positive")
        self.n_variables = n_variables
        self.token_embedding = nn.Embedding(3, d_model)  # 0, 1, BOS
        self.position_embedding = nn.Parameter(torch.empty(n_variables, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, 2)
        nn.init.normal_(self.position_embedding, std=0.02)

    def _shifted_tokens(self, bits: Tensor) -> Tensor:
        bos = torch.full((bits.shape[0], 1), 2, dtype=torch.long, device=bits.device)
        return torch.cat((bos, bits[:, :-1].long()), dim=1)

    def forward(self, bits: Tensor) -> Tensor:
        """Teacher-forced logits p(x_i | x_<i), shape (batch, n, 2)."""
        if bits.ndim != 2 or bits.shape[1] != self.n_variables:
            raise ValueError(f"bits must have shape (batch, {self.n_variables})")
        tokens = self._shifted_tokens(bits)
        hidden = self.token_embedding(tokens) + self.position_embedding.unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(
            self.n_variables, device=bits.device
        )
        return self.output(self.transformer(hidden, mask=mask, is_causal=True))

    def log_prob(self, bits: Tensor) -> Tensor:
        log_probs = self(bits).log_softmax(dim=-1)
        return log_probs.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw ancestral samples. Sampling temperature does not affect training."""
        if num_samples < 1 or temperature <= 0:
            raise ValueError("num_samples and temperature must be positive")
        device = self.position_embedding.device
        bits = torch.zeros((num_samples, self.n_variables), dtype=torch.long, device=device)
        for i in range(self.n_variables):
            logits = self(bits)[:, i] / temperature
            probabilities = logits.softmax(dim=-1)
            bits[:, i] = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
        return bits


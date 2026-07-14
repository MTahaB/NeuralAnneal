"""Instance-conditioned autoregressive Transformer for amortized solving."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def qubo_variable_features(q: Tensor) -> Tensor:
    """Extract scale-robust per-variable features from one or more QUBOs."""
    if q.shape[-1] != q.shape[-2]:
        raise ValueError("Q must be square")
    diagonal = torch.diagonal(q, dim1=-2, dim2=-1)
    off_diagonal = q - torch.diag_embed(diagonal)
    nonzero = (off_diagonal.abs() > 1e-12).to(q.dtype)
    features = torch.stack(
        (
            diagonal,
            off_diagonal.sum(dim=-1),
            off_diagonal.abs().sum(dim=-1),
            off_diagonal.mean(dim=-1),
            off_diagonal.std(dim=-1, unbiased=False),
            nonzero.sum(dim=-1),
        ),
        dim=-1,
    )
    scale = features.abs().amax(dim=-2, keepdim=True).clamp_min(1.0)
    return features / scale


class ConditionalTransformer(nn.Module):
    """Decoder with cross-attention over features derived from the instance Q."""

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
        self.n_variables = n_variables
        self.token_embedding = nn.Embedding(3, d_model)
        self.position_embedding = nn.Parameter(torch.empty(n_variables, d_model))
        self.instance_encoder = nn.Sequential(
            nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        layer = nn.TransformerDecoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, 2)
        nn.init.normal_(self.position_embedding, std=0.02)

    def _batched_q(self, q: Tensor, batch_size: int) -> Tensor:
        if q.ndim == 2:
            return q.unsqueeze(0).expand(batch_size, -1, -1)
        if q.ndim != 3 or q.shape[0] != batch_size:
            raise ValueError("Q must be (n,n) or (batch,n,n)")
        return q

    def forward(self, bits: Tensor, q: Tensor) -> Tensor:
        if bits.ndim != 2 or bits.shape[1] != self.n_variables:
            raise ValueError(f"bits must have shape (batch, {self.n_variables})")
        q = self._batched_q(q, bits.shape[0]).to(self.position_embedding.device)
        bos = torch.full((bits.shape[0], 1), 2, dtype=torch.long, device=bits.device)
        tokens = torch.cat((bos, bits[:, :-1].long()), dim=1)
        target = self.token_embedding(tokens) + self.position_embedding.unsqueeze(0)
        memory = self.instance_encoder(qubo_variable_features(q))
        mask = nn.Transformer.generate_square_subsequent_mask(
            self.n_variables, device=bits.device
        )
        hidden = self.decoder(target, memory, tgt_mask=mask, tgt_is_causal=True)
        return self.output(hidden)

    def log_prob(self, bits: Tensor, q: Tensor) -> Tensor:
        log_probs = self(bits, q).log_softmax(dim=-1)
        return log_probs.gather(-1, bits.long().unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    @torch.no_grad()
    def sample(
        self,
        q: Tensor,
        num_samples: int | None = None,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample one per batched Q, or ``num_samples`` from a single Q."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if q.ndim == 2:
            if num_samples is None:
                raise ValueError("num_samples is required for a single Q")
            q_batch = q.unsqueeze(0).expand(num_samples, -1, -1)
        else:
            if num_samples is not None and num_samples != q.shape[0]:
                raise ValueError("num_samples must match a batched Q")
            q_batch = q
        q_batch = q_batch.to(self.position_embedding.device)
        bits = torch.zeros((q_batch.shape[0], self.n_variables), dtype=torch.long, device=q_batch.device)
        for i in range(self.n_variables):
            probabilities = (self(bits, q_batch)[:, i] / temperature).softmax(dim=-1)
            bits[:, i] = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
        return bits


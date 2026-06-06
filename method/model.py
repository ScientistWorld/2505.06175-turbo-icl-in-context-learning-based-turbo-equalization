from __future__ import annotations

import torch
from torch import nn


class ICLEqualizer(nn.Module):
    """Causal Transformer soft equalizer following the Turbo-ICL prompt design."""

    def __init__(self, nt: int = 2, nr: int = 2, modulation: int = 4, dim: int = 96, layers: int = 2, heads: int = 4):
        super().__init__()
        self.nt = nt
        self.nr = nr
        self.modulation = modulation
        self.input_dim = 2 * nr + modulation * nt
        self.embed = nn.Linear(self.input_dim, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.heads = nn.ModuleList([nn.Linear(dim, modulation) for _ in range(nt)])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        seq_len = tokens.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool), diagonal=1)
        emb = self.embed(tokens)
        out = self.encoder(emb, mask=mask)
        logits = torch.stack([head(out) for head in self.heads], dim=2)
        return logits


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

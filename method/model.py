from __future__ import annotations

import torch
from torch import nn


class ICLEqualizer(nn.Module):
    """Causal Transformer soft equalizer following the Turbo-ICL prompt design."""

    def __init__(
        self,
        nt: int = 2,
        nr: int = 2,
        modulation: int = 4,
        dim: int = 96,
        layers: int = 2,
        heads: int = 4,
        max_len: int = 128,
    ):
        super().__init__()
        self.nt = nt
        self.nr = nr
        self.modulation = modulation
        self.max_len = max_len
        self.input_dim = 2 * nr + modulation * nt
        self.embed = nn.Linear(self.input_dim, dim)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.type_embed = nn.Embedding(2, dim)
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

    def forward(self, tokens: torch.Tensor, token_types: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = tokens.shape[1]
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds model max_len {self.max_len}")
        if token_types is None:
            token_types = torch.zeros(tokens.shape[:2], device=tokens.device, dtype=torch.long)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool), diagonal=1)
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(tokens.shape[0], -1)
        emb = self.embed(tokens) + self.pos_embed(positions) + self.type_embed(token_types)
        out = self.encoder(emb, mask=mask)
        logits = torch.stack([head(out) for head in self.heads], dim=2)
        return logits


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

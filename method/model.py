"""Causal Transformer soft equalizer (ICL-T) following the Turbo-ICL prompt design.

Token layout (paper eq. 28), for N = Nt = Nr antennas and M constellation points:
  pilot query  t_{2j-1} = [Re z_j, Im z_j, 1/M * 1_{N M}]
  pilot answer t_{2j}   = [Re phi_j, Im phi_j, 0_{N M}]
  target query t_{2T_P+1} = [Re y_i, Im y_i, p_i]

Each layer is the post-norm decoder block of the paper's Algorithm 1 (masked
multi-head self-attention, residual + LayerNorm, GeLU FFN, residual +
LayerNorm), with learned position embeddings as in GPT-2. ``nt`` per-antenna
softmax heads (eq. 35) give the posterior symbol PMFs.

``predict`` is an exact, faster form of the paper's inference: every data
symbol uses the same pilot prefix, so the prefix keys/values are computed once
per frame and each target query attends to the cached prefix plus itself
(the KV-caching scheme the paper describes in Sec. VI-I).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.dh = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, ff)
        self.ff2 = nn.Linear(ff, dim)
        self.ln2 = nn.LayerNorm(dim)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        return q, k, v  # each [b, h, l, dh]

    def _finish(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b, h, l, dh = a.shape
        a = a.transpose(1, 2).reshape(b, l, h * dh)
        x = self.ln1(x + self.proj(a))
        return self.ln2(x + self.ff2(F.gelu(self.ff1(x))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self._split(x)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._finish(x, a), k, v

    def forward_queries(self, x: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor) -> torch.Tensor:
        """x: [b, Q, d] independent target queries, each appended to the cached prefix (kp, vp)."""
        q, k, v = self._split(x)  # [b, h, Q, dh]
        scale = 1.0 / math.sqrt(self.dh)
        logits_p = torch.matmul(q, kp.transpose(-1, -2)) * scale  # [b, h, Q, L]
        logit_s = (q * k).sum(-1, keepdim=True) * scale  # [b, h, Q, 1]
        w = torch.softmax(torch.cat([logits_p, logit_s], dim=-1), dim=-1)
        a = torch.matmul(w[..., :-1], vp) + w[..., -1:] * v
        return self._finish(x, a)


class ICLEqualizer(nn.Module):
    def __init__(
        self,
        nt: int = 4,
        nr: int = 4,
        modulation: int = 4,
        dim: int = 256,
        layers: int = 4,
        heads: int = 8,
        ff: int = 1024,
        max_len: int = 80,
    ):
        super().__init__()
        if nt != nr:
            raise ValueError("the paper's token layout assumes Nt == Nr")
        self.nt, self.nr, self.modulation, self.max_len = nt, nr, modulation, max_len
        self.input_dim = 2 * nr + modulation * nt
        self.embed = nn.Linear(self.input_dim, dim)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, ff) for _ in range(layers)])
        self.head = nn.Linear(dim, nt * modulation)  # nt parallel heads of size M

    def config(self) -> dict:
        return {
            "nt": self.nt, "nr": self.nr, "modulation": self.modulation,
            "dim": self.embed.out_features, "layers": len(self.blocks),
            "heads": self.blocks[0].heads, "ff": self.blocks[0].ff1.out_features,
            "max_len": self.max_len,
        }

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [b, L, D] -> logits [b, L, nt, M] (causal)."""
        b, l, _ = tokens.shape
        if l > self.max_len:
            raise ValueError(f"sequence length {l} exceeds max_len {self.max_len}")
        x = self.embed(tokens) + self.pos_embed.weight[:l]
        for blk in self.blocks:
            x, _, _ = blk(x)
        return self.head(x).view(b, l, self.nt, self.modulation)

    @torch.no_grad()
    def predict(self, prefix: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """prefix [b, L, D] (pilot context), queries [b, Q, D] -> posterior PMFs [b, Q, nt, M].

        Identical to running ``forward`` on [prefix, query] separately for every query.
        """
        b, l, _ = prefix.shape
        if l + 1 > self.max_len:
            raise ValueError(f"prompt length {l + 1} exceeds max_len {self.max_len}")
        x = self.embed(prefix) + self.pos_embed.weight[:l]
        xq = self.embed(queries) + self.pos_embed.weight[l]
        for blk in self.blocks:
            xq = blk.forward_queries(xq, *blk._split(x)[1:])
            x, _, _ = blk(x)
        logits = self.head(xq).view(b, queries.shape[1], self.nt, self.modulation)
        return torch.softmax(logits.float(), dim=-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

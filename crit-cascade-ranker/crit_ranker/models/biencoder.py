"""Stage 1: dense multimodal bi-encoder heads + InfoNCE with up-sampled hard negatives.

The frozen encoders produce ``text_dim`` / ``image_dim`` features; only the light
projection heads below are trained.  Image candidates fuse their CLIP feature
with the feature of their textual proxy through a learned gate, which keeps the
retriever usable when pixels are unavailable (gate -> 0).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import MODALITIES


class ResidualProjection(nn.Module):
    """``z = W x + MLP(x)`` with the MLP's last layer zero-initialised.

    At initialisation the head is exactly the linear map ``W``; when ``W`` is shared
    between the query and the text head (and orthogonally initialised) the cosine
    geometry of the frozen encoder is preserved, so training starts from the
    zero-shot retriever instead of from random noise.
    """

    def __init__(self, d_in: int, d_out: int, dropout: float, base: nn.Linear = None):
        super().__init__()
        if base is None:
            base = nn.Linear(d_in, d_out, bias=False)
            nn.init.orthogonal_(base.weight)
        self.base = base
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_out),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out, d_out),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.mlp(x)


class BiEncoderHeads(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, proj_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.text_dim, self.image_dim, self.proj_dim = text_dim, image_dim, proj_dim
        shared = nn.Linear(text_dim, proj_dim, bias=False)
        nn.init.orthogonal_(shared.weight)
        self.q_proj = ResidualProjection(text_dim, proj_dim, dropout, base=shared)
        self.t_proj = ResidualProjection(text_dim, proj_dim, dropout, base=shared)
        self.i_proj = ResidualProjection(image_dim, proj_dim, dropout)
        self.gate = nn.Linear(2 * proj_dim, 1)
        self.mod_bias = nn.Embedding(len(MODALITIES), proj_dim)
        nn.init.zeros_(self.mod_bias.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)  # start text-proxy-leaning (g ~ 0.27) and learn to trust pixels

    def encode_query(self, q_feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.q_proj(q_feat), dim=-1)

    def encode_candidates(self, text_feat: torch.Tensor, image_feat: torch.Tensor,
                          has_image: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        zt = self.t_proj(text_feat)
        zi = self.i_proj(image_feat)
        g = torch.sigmoid(self.gate(torch.cat([zt, zi], dim=-1))) * has_image.to(zt.dtype).unsqueeze(-1)
        z = (1.0 - g) * zt + g * zi + self.mod_bias(modality)
        return F.normalize(z, dim=-1)

    @staticmethod
    def similarity(zq: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        """Cosine similarity ``s1(q, c_i) = zq . zc / (|zq||zc|)`` (inputs are already unit-norm)."""
        return zq @ zc.T


def info_nce_loss(sim: torch.Tensor, pos_mask: torch.Tensor, hard_mask: torch.Tensor,
                  ignore_mask: torch.Tensor, temperature: float, hard_neg_upsample: float = 1.0
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-positive InfoNCE.

    ``sim``: (B, M) cosine similarities between B queries and the M candidates of the batch.
    ``pos_mask``: gold candidates of each query.  ``hard_mask``: same-document non-gold
    candidates (hard negatives).  Everything else that is not ignored is an in-batch negative.
    Hard negatives are up-sampled by adding ``log(k)`` to their logits, which is exactly
    equivalent to repeating each of them ``k`` times in the softmax denominator.
    """
    logits = sim / temperature
    if hard_neg_upsample > 1.0:
        logits = logits + hard_mask.to(logits.dtype) * math.log(hard_neg_upsample)
    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(ignore_mask & ~pos_mask, neg_inf)
    neg_logits = logits.masked_fill(pos_mask, neg_inf)
    lse_neg = torch.logsumexp(neg_logits, dim=1, keepdim=True)              # (B, 1)
    lse_pair = torch.logaddexp(logits, lse_neg)                              # (B, M)
    per_pos = torch.where(pos_mask, lse_pair - logits, torch.zeros_like(logits))
    n_pos = pos_mask.sum(dim=1).clamp(min=1).to(logits.dtype)
    loss_per_query = per_pos.sum(dim=1) / n_pos
    valid = pos_mask.any(dim=1)
    loss = loss_per_query[valid].mean() if valid.any() else logits.sum() * 0.0

    with torch.no_grad():
        top1 = logits.argmax(dim=1)
        acc = pos_mask[torch.arange(logits.size(0), device=logits.device), top1].float()
        acc = acc[valid].mean().item() if valid.any() else 0.0
    return loss, {"loss": float(loss.item()), "top1_acc": float(acc)}

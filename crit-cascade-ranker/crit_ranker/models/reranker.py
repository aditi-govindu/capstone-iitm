"""Stage 2: hop-aware, graph-aware cross-hop reranker.

Given the query ``q``, the evidence set ``E_t`` selected so far and a candidate
``c_i``, the model computes the conditional relevance

    s2_t(c_i | q, E_t) = f(z_q, Aggregate(z_e : e in E_t); c_i)

where ``Aggregate`` is a permutation-invariant attention pooling (PMA) and ``f``
is a transformer cross-encoder over the token set
``[q(+hop t), Aggregate(E_t), c_i(+graph features), e_1 .. e_t]``.
A learned virtual ``STOP`` candidate yields a calibrated stopping probability.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..data.graph import N_GRAPH_FEATS
from ..data.schema import MODALITIES

TYPE_QUERY, TYPE_AGG, TYPE_CAND, TYPE_EVIDENCE = 0, 1, 2, 3


class AttentionPool(nn.Module):
    """Permutation-invariant pooling: one learned seed attends over the evidence items."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        any_valid = valid.any(dim=1)
        safe = valid.clone()
        safe[~any_valid, 0] = True  # keep softmax finite for rows without evidence; overridden by caller
        out, _ = self.attn(self.seed.expand(b, -1, -1), x, x, key_padding_mask=~safe, need_weights=False)
        return self.norm(out.squeeze(1)), any_valid


class HopAwareReranker(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, d_model: int = 256, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.1, max_hops: int = 5, include_evidence_tokens: bool = True,
                 use_graph_features: bool = True, n_graph_feats: int = N_GRAPH_FEATS):
        super().__init__()
        self.text_dim, self.image_dim, self.d_model, self.max_hops = text_dim, image_dim, d_model, max_hops
        self.include_evidence_tokens = include_evidence_tokens
        self.use_graph_features = use_graph_features
        self.q_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d_model))
        self.t_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d_model))
        self.i_in = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, d_model))
        self.gate = nn.Linear(2 * d_model, 1)
        self.mod_emb = nn.Embedding(len(MODALITIES), d_model)
        self.type_emb = nn.Embedding(4, d_model)
        self.hop_emb = nn.Embedding(max_hops + 1, d_model)
        self.graph_in = nn.Sequential(nn.Linear(n_graph_feats, d_model), nn.GELU(), nn.Linear(d_model, d_model)) \
            if use_graph_features else None
        self.empty_evidence = nn.Parameter(torch.zeros(d_model))
        self.stop_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.aggregator = AttentionPool(d_model, n_heads, dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.in_norm = nn.LayerNorm(d_model)
        self.score = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(d_model, 1))
        for emb in (self.mod_emb, self.type_emb, self.hop_emb):
            nn.init.normal_(emb.weight, std=0.02)

    # ------------------------------------------------------------------ items
    def embed_items(self, text: torch.Tensor, image: torch.Tensor, has_image: torch.Tensor,
                    modality: torch.Tensor) -> torch.Tensor:
        zt = self.t_in(text)
        zi = self.i_in(image)
        g = torch.sigmoid(self.gate(torch.cat([zt, zi], dim=-1))) * has_image.to(zt.dtype).unsqueeze(-1)
        return (1.0 - g) * zt + g * zi + self.mod_emb(modality)

    # ---------------------------------------------------------------- forward
    def forward(self, q_feat: torch.Tensor,
                cand_text: torch.Tensor, cand_image: torch.Tensor, cand_has_image: torch.Tensor,
                cand_modality: torch.Tensor, cand_mask: torch.Tensor,
                ev_text: torch.Tensor, ev_image: torch.Tensor, ev_has_image: torch.Tensor,
                ev_modality: torch.Tensor, ev_mask: torch.Tensor,
                hop: torch.Tensor, graph_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return logits ``(B, N + 1)``; column ``N`` is the virtual STOP action."""
        b, n = cand_mask.shape
        d = self.d_model
        q_tok = self.q_in(q_feat) + self.type_emb.weight[TYPE_QUERY] + self.hop_emb(hop)           # (B, d)

        cand = self.embed_items(cand_text, cand_image, cand_has_image, cand_modality) + self.type_emb.weight[TYPE_CAND]
        if self.graph_in is not None and graph_feats is not None:
            cand = cand + self.graph_in(graph_feats)
        stop = (self.stop_token + self.type_emb.weight[TYPE_CAND]).view(1, 1, d).expand(b, 1, d)
        cand_all = torch.cat([cand, stop], dim=1)                                                 # (B, K, d)
        mask_all = torch.cat([cand_mask, torch.ones(b, 1, dtype=torch.bool, device=cand_mask.device)], dim=1)
        k = n + 1

        ev = self.embed_items(ev_text, ev_image, ev_has_image, ev_modality) + self.type_emb.weight[TYPE_EVIDENCE]
        agg, any_valid = self.aggregator(ev, ev_mask)
        agg = torch.where(any_valid.unsqueeze(-1), agg, self.empty_evidence.expand(b, d))
        agg = agg + self.type_emb.weight[TYPE_AGG]                                                  # (B, d)

        base = torch.stack([q_tok, agg], dim=1)                                                     # (B, 2, d)
        parts = [base.unsqueeze(1).expand(b, k, 2, d), cand_all.unsqueeze(2)]
        pads = [torch.zeros(b, k, 2, dtype=torch.bool, device=cand_mask.device),
                torch.zeros(b, k, 1, dtype=torch.bool, device=cand_mask.device)]
        if self.include_evidence_tokens:
            t = ev.size(1)
            parts.append(ev.unsqueeze(1).expand(b, k, t, d))
            pads.append((~ev_mask).unsqueeze(1).expand(b, k, t))
        seq = torch.cat(parts, dim=2)
        pad = torch.cat(pads, dim=2)
        length = seq.size(2)
        h = self.encoder(self.in_norm(seq.reshape(b * k, length, d)), src_key_padding_mask=pad.reshape(b * k, length))
        logits = self.score(h[:, 2]).view(b, k)                                                     # read the c_i position
        return logits.masked_fill(~mask_all, torch.finfo(logits.dtype).min)


def save_checkpoint(path, model: nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device) -> Tuple[dict, dict]:
    # weights_only=True refuses arbitrary pickled objects (safe loading of third-party checkpoints).
    payload = torch.load(path, map_location=device, weights_only=True)
    return payload["state_dict"], dict(payload.get("meta", {}))

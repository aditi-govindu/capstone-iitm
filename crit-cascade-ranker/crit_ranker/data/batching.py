"""Collation helpers shared by training and inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .features import SampleFeatures
from .graph import N_GRAPH_FEATS, EvidenceGraph, hop_features


# ------------------------------------------------------------------- stage 1
@dataclass
class Stage1Item:
    feats: SampleFeatures
    positives: np.ndarray  # local candidate indices of the golden chain


def collate_stage1(items: Sequence[Stage1Item], device: torch.device) -> Dict[str, torch.Tensor]:
    b = len(items)
    q = np.stack([it.feats.q for it in items])
    cand_text = np.concatenate([it.feats.cand_text for it in items], axis=0)
    cand_image = np.concatenate([it.feats.cand_image for it in items], axis=0)
    has_image = np.concatenate([it.feats.has_image for it in items], axis=0)
    modality = np.concatenate([it.feats.modality for it in items], axis=0)
    keys = np.array([k for it in items for k in it.feats.keys])
    m = cand_text.shape[0]
    owner = np.concatenate([np.full(len(it.feats.keys), i, dtype=np.int64) for i, it in enumerate(items)])
    pos = np.zeros((b, m), dtype=bool)
    hard = np.zeros((b, m), dtype=bool)
    ignore = np.zeros((b, m), dtype=bool)
    offset = 0
    for i, it in enumerate(items):
        n = len(it.feats.keys)
        if len(it.positives):
            pos[i, offset + it.positives] = True
        hard[i, offset: offset + n] = True
        hard[i] &= ~pos[i]
        if len(it.positives):
            pos_keys = np.unique(keys[offset + it.positives])
            ignore[i] = np.isin(keys, pos_keys) & ~pos[i]  # identical content elsewhere in the batch: not a negative
        offset += n
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return {
        "q": t(q, torch.float32), "cand_text": t(cand_text, torch.float32), "cand_image": t(cand_image, torch.float32),
        "has_image": t(has_image, torch.bool), "modality": t(modality, torch.long), "owner": t(owner, torch.long),
        "pos": t(pos, torch.bool), "hard": t(hard, torch.bool), "ignore": t(ignore, torch.bool),
    }


# ------------------------------------------------------------------- stage 2
@dataclass
class RerankItem:
    feats: SampleFeatures
    cand_idx: np.ndarray            # local indices of the candidates to score (stage-1 top-N [+ gold in training])
    evidence_idx: List[int]         # local indices of E_t (ordered)
    hop: int                        # t
    graph: Optional[EvidenceGraph]
    target: Optional[int] = None    # position inside cand_idx of the next gold hop, or -1 for STOP
    blocked: Optional[np.ndarray] = None  # bool over cand_idx: already selected (masked out)


def collate_rerank(items: Sequence[RerankItem], device: torch.device, max_hops: int,
                   use_graph: bool) -> Dict[str, torch.Tensor]:
    b = len(items)
    dt = items[0].feats.cand_text.shape[1]
    di = items[0].feats.cand_image.shape[1]
    n_pad = max(len(it.cand_idx) for it in items)
    t_pad = max(1, max(len(it.evidence_idx) for it in items))
    q = np.stack([it.feats.q for it in items])
    cand_text = np.zeros((b, n_pad, dt), dtype=np.float32)
    cand_image = np.zeros((b, n_pad, di), dtype=np.float32)
    cand_has = np.zeros((b, n_pad), dtype=bool)
    cand_mod = np.zeros((b, n_pad), dtype=np.int64)
    cand_mask = np.zeros((b, n_pad), dtype=bool)
    ev_text = np.zeros((b, t_pad, dt), dtype=np.float32)
    ev_image = np.zeros((b, t_pad, di), dtype=np.float32)
    ev_has = np.zeros((b, t_pad), dtype=bool)
    ev_mod = np.zeros((b, t_pad), dtype=np.int64)
    ev_mask = np.zeros((b, t_pad), dtype=bool)
    hop = np.zeros(b, dtype=np.int64)
    gfeat = np.zeros((b, n_pad, N_GRAPH_FEATS), dtype=np.float32)
    target = np.full(b, -1, dtype=np.int64)
    for i, it in enumerate(items):
        f = it.feats
        ci = np.asarray(it.cand_idx, dtype=np.int64)
        n = len(ci)
        cand_text[i, :n] = f.cand_text[ci]
        cand_image[i, :n] = f.cand_image[ci]
        cand_has[i, :n] = f.has_image[ci]
        cand_mod[i, :n] = f.modality[ci]
        cand_mask[i, :n] = True
        if it.blocked is not None:
            cand_mask[i, :n] &= ~np.asarray(it.blocked, dtype=bool)
        if it.evidence_idx:
            ei = np.asarray(it.evidence_idx, dtype=np.int64)
            k = len(ei)
            ev_text[i, :k] = f.cand_text[ei]
            ev_image[i, :k] = f.cand_image[ei]
            ev_has[i, :k] = f.has_image[ei]
            ev_mod[i, :k] = f.modality[ei]
            ev_mask[i, :k] = True
        hop[i] = min(it.hop, max_hops)
        if use_graph and it.graph is not None:
            gfeat[i, :n] = hop_features(it.graph, ci, it.evidence_idx, it.hop, max_hops)
        if it.target is not None:
            target[i] = it.target if it.target >= 0 else n_pad  # STOP column sits after the padded candidates
    t = lambda a, dtp: torch.as_tensor(np.ascontiguousarray(a), dtype=dtp, device=device)  # noqa: E731
    return {
        "q": t(q, torch.float32),
        "cand_text": t(cand_text, torch.float32), "cand_image": t(cand_image, torch.float32),
        "cand_has_image": t(cand_has, torch.bool), "cand_modality": t(cand_mod, torch.long), "cand_mask": t(cand_mask, torch.bool),
        "ev_text": t(ev_text, torch.float32), "ev_image": t(ev_image, torch.float32),
        "ev_has_image": t(ev_has, torch.bool), "ev_modality": t(ev_mod, torch.long), "ev_mask": t(ev_mask, torch.bool),
        "hop": t(hop, torch.long), "graph_feats": t(gfeat, torch.float32), "target": t(target, torch.long),
    }


def reranker_inputs(batch: Dict[str, torch.Tensor], use_graph: bool) -> Dict[str, torch.Tensor]:
    keys = ("cand_text", "cand_image", "cand_has_image", "cand_modality", "cand_mask",
            "ev_text", "ev_image", "ev_has_image", "ev_modality", "ev_mask", "hop")
    out = {k: batch[k] for k in keys}
    out["q_feat"] = batch["q"]
    out["graph_feats"] = batch["graph_feats"] if use_graph else None
    return out

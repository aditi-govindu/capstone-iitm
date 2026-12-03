"""Per-sample evidence graph used by the graph-aware Stage 2 reranker.

Nodes are the candidates of one sample; three weighted edge types connect them:

* ``lex``  – TF-IDF cosine between candidate texts (bridging-entity overlap),
* ``ref``  – a paragraph explicitly references an image label (cross-modal link),
* ``adj``  – neighbours in the interleaved document order.

:func:`hop_features` turns the graph into a small per-candidate feature vector
conditioned on the current evidence set ``E_t`` (max/mean edge weight to the
evidence, document distance, question overlap, modality, hop index).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .chain_grounding import label_index, refs_to_cids
from .schema import CRITSample
from .text_utils import Idf, cosine_sparse, tokenize

N_GRAPH_FEATS = 9


@dataclass
class EvidenceGraph:
    n: int
    lex: np.ndarray        # (n, n) float32 in [0, 1]
    ref: np.ndarray        # (n, n) float32 in {0, 1}
    adj: np.ndarray        # (n, n) float32 in {0, 1}
    pos: np.ndarray        # (n,) int32 document positions
    q_lex: np.ndarray      # (n,) float32 overlap with the question
    is_visual: np.ndarray  # (n,) float32


def build_graph(sample: CRITSample) -> EvidenceGraph:
    cands = sample.candidates
    n = len(cands)
    toks = [tokenize(c.text) for c in cands]
    idf = Idf(toks + [tokenize(sample.question)])
    vecs = [idf.vector(t) for t in toks]
    qvec = idf.vector(tokenize(sample.question))

    lex = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            w = cosine_sparse(vecs[i], vecs[j])
            lex[i, j] = lex[j, i] = w

    lab_idx = label_index(cands)
    cid_to_i = {c.cid: i for i, c in enumerate(cands)}
    ref = np.zeros((n, n), dtype=np.float32)
    for i, c in enumerate(cands):
        if c.is_visual:
            continue
        for cid in refs_to_cids(c.text, lab_idx):
            j = cid_to_i.get(cid)
            if j is not None:
                ref[i, j] = ref[j, i] = 1.0

    pos = np.array([c.position for c in cands], dtype=np.int32)
    adj = (np.abs(pos[:, None] - pos[None, :]) == 1).astype(np.float32)
    q_lex = np.array([cosine_sparse(qvec, v) for v in vecs], dtype=np.float32)
    is_visual = np.array([1.0 if c.is_visual else 0.0 for c in cands], dtype=np.float32)
    return EvidenceGraph(n=n, lex=lex, ref=ref, adj=adj, pos=pos, q_lex=q_lex, is_visual=is_visual)


def hop_features(graph: EvidenceGraph, cand_idx: Sequence[int], evidence_idx: Sequence[int],
                 hop: int, max_hops: int) -> np.ndarray:
    """Feature matrix ``(len(cand_idx), N_GRAPH_FEATS)`` for candidates given evidence ``E_t``."""
    ci = np.asarray(list(cand_idx), dtype=np.int64)
    m = len(ci)
    feats = np.zeros((m, N_GRAPH_FEATS), dtype=np.float32)
    if m == 0:
        return feats
    span = float(max(int(graph.pos.max()) - int(graph.pos.min()), 1)) if graph.n > 0 else 1.0
    if len(evidence_idx) > 0:
        ei = np.asarray(list(evidence_idx), dtype=np.int64)
        lex = graph.lex[ci][:, ei]
        feats[:, 0] = lex.max(axis=1)
        feats[:, 1] = lex.mean(axis=1)
        feats[:, 2] = graph.ref[ci][:, ei].max(axis=1)
        feats[:, 3] = graph.adj[ci][:, ei].max(axis=1)
        dist = np.abs(graph.pos[ci][:, None] - graph.pos[ei][None, :]).min(axis=1)
        feats[:, 4] = dist / span
        feats[:, 5] = 1.0
    feats[:, 6] = graph.q_lex[ci]
    feats[:, 7] = graph.is_visual[ci]
    feats[:, 8] = float(hop) / float(max(max_hops, 1))
    return feats


def empty_features(m: int) -> np.ndarray:
    return np.zeros((m, N_GRAPH_FEATS), dtype=np.float32)

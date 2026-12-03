"""Inference: Stage 1 dense pruning -> Stage 2 greedy hop-conditioned selection -> ranked list."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.batching import RerankItem, collate_rerank, reranker_inputs
from ..data.features import FeatureBank, SampleFeatures
from ..data.graph import EvidenceGraph, build_graph
from ..data.schema import CRITSample
from ..models.biencoder import BiEncoderHeads
from ..models.reranker import HopAwareReranker

LOG = logging.getLogger(__name__)


@dataclass
class HopRecord:
    hop: int           # 1-based hop index
    cid: str
    prob: float        # softmax probability of the selected candidate at this hop
    stop_prob: float   # P(STOP) observed at this hop


@dataclass
class RankResult:
    sid: str
    ranking: List[str]
    scores: Dict[str, float]
    hops: List[HopRecord] = field(default_factory=list)
    stage1_ranking: List[str] = field(default_factory=list)
    stage1_scores: Dict[str, float] = field(default_factory=dict)
    stopped_early: bool = False
    final_stop_prob: Optional[float] = None  # P(STOP) at the step that ended the chain (if it stopped early)

    def to_dict(self) -> Dict:
        return {
            "id": self.sid,
            "ranking": [{"cid": cid, "score": self.scores[cid]} for cid in self.ranking],
            "hops": [h.__dict__ for h in self.hops],
            "stopped_early": self.stopped_early,
            "final_stop_prob": self.final_stop_prob,
            "stage1_ranking": self.stage1_ranking,
        }


class CascadeRanker:
    def __init__(self, bank: FeatureBank, heads: Optional[BiEncoderHeads], reranker: Optional[HopAwareReranker],
                 device: torch.device, top_n: int = 20, max_hops: int = 5, stop_threshold: float = 0.5,
                 rank_mode: str = "hop_order", use_graph_features: bool = True, batch_size: int = 64):
        self.bank, self.heads, self.reranker, self.device = bank, heads, reranker, device
        self.top_n, self.max_hops, self.stop_threshold = top_n, max_hops, stop_threshold
        self.rank_mode, self.use_graph, self.batch_size = rank_mode, use_graph_features, batch_size
        if heads is not None:
            heads.to(device).eval()
        if reranker is not None:
            reranker.to(device).eval()

    # ------------------------------------------------------------------ stage 1
    @torch.inference_mode()
    def stage1_scores(self, feats: Sequence[SampleFeatures]) -> List[np.ndarray]:
        """Cosine similarity of every candidate to its query (one forward pass per batch)."""
        if not feats:
            return []
        sizes = [f.cand_text.shape[0] for f in feats]
        q = torch.as_tensor(np.stack([f.q for f in feats]), device=self.device)
        ct = torch.as_tensor(np.concatenate([f.cand_text for f in feats]), device=self.device)
        if self.heads is None:  # zero-shot baseline: frozen text features only
            zq = torch.nn.functional.normalize(q, dim=-1)
            zc = torch.nn.functional.normalize(ct, dim=-1)
        else:
            ci = torch.as_tensor(np.concatenate([f.cand_image for f in feats]), device=self.device)
            hi = torch.as_tensor(np.concatenate([f.has_image for f in feats]), device=self.device)
            mo = torch.as_tensor(np.concatenate([f.modality for f in feats]), device=self.device)
            zq = self.heads.encode_query(q)
            zc = self.heads.encode_candidates(ct, ci, hi, mo)
        out: List[np.ndarray] = []
        offset = 0
        for i, n in enumerate(sizes):
            out.append((zc[offset: offset + n] @ zq[i]).float().cpu().numpy())
            offset += n
        return out

    # ------------------------------------------------------------------ stage 2
    @torch.inference_mode()
    def rank_many(self, samples: Sequence[CRITSample], top_n: Optional[int] = None, max_hops: Optional[int] = None,
                  stop_threshold: Optional[float] = None) -> List[RankResult]:
        top_n = top_n or self.top_n
        max_hops = max_hops or self.max_hops
        stop_threshold = self.stop_threshold if stop_threshold is None else stop_threshold
        results: List[RankResult] = []
        for start in range(0, len(samples), self.batch_size):
            chunk = list(samples[start: start + self.batch_size])
            feats = [self.bank.sample_features(s) for s in chunk]
            s1 = self.stage1_scores(feats)
            results.extend(self._rank_chunk(chunk, feats, s1, top_n, max_hops, stop_threshold))
        return results

    def _rank_chunk(self, samples: List[CRITSample], feats: List[SampleFeatures], s1: List[np.ndarray],
                    top_n: int, max_hops: int, stop_threshold: float) -> List[RankResult]:
        b = len(samples)
        order1 = [np.argsort(-s)[: len(s)] for s in s1]
        tops = [o[:top_n] for o in order1]
        selected: List[List[int]] = [[] for _ in range(b)]
        hops: List[List[HopRecord]] = [[] for _ in range(b)]
        best_probs: List[Optional[np.ndarray]] = [None] * b   # per-candidate max P(c | q, E_t) over all steps
        done = [self.reranker is None] * b
        stopped = [False] * b
        final_stop: List[Optional[float]] = [None] * b
        graphs: List[Optional[EvidenceGraph]] = [build_graph(s) if (self.use_graph and self.reranker is not None) else None
                                                 for s in samples]
        for t in range(max_hops):
            active = [i for i in range(b) if not done[i] and len(selected[i]) < len(tops[i])]
            if not active:
                break
            items = []
            for i in active:
                blocked = np.isin(tops[i], selected[i])
                items.append(RerankItem(feats=feats[i], cand_idx=tops[i], evidence_idx=list(selected[i]), hop=t,
                                        graph=graphs[i], blocked=blocked))
            batch = collate_rerank(items, self.device, self.reranker.max_hops, self.use_graph)  # type: ignore[union-attr]
            logits = self.reranker(**reranker_inputs(batch, self.use_graph))  # type: ignore[misc]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row, i in enumerate(active):
                n = len(tops[i])
                p_c = probs[row, :n]
                p_stop = float(probs[row, -1])
                best_probs[i] = p_c if best_probs[i] is None else np.maximum(best_probs[i], p_c)
                if t >= 1 and p_stop > stop_threshold:
                    done[i] = True
                    stopped[i] = True
                    final_stop[i] = p_stop
                    continue
                best = int(np.argmax(p_c))
                selected[i].append(int(tops[i][best]))
                hops[i].append(HopRecord(hop=t + 1, cid=samples[i].candidates[int(tops[i][best])].cid,
                                         prob=float(p_c[best]), stop_prob=p_stop))
        results = [self._finalize(samples[i], s1[i], order1[i], tops[i], selected[i], best_probs[i], hops[i], stopped[i], max_hops)
                   for i in range(b)]
        for i, r in enumerate(results):
            r.final_stop_prob = final_stop[i]
        return results

    # --------------------------------------------------------------- finalize
    def _finalize(self, sample: CRITSample, s1: np.ndarray, order1: np.ndarray, top: np.ndarray, selected: List[int],
                  best_probs: Optional[np.ndarray], hops: List[HopRecord], stopped: bool, max_hops: int) -> RankResult:
        cids = [c.cid for c in sample.candidates]
        s1_rank = [cids[i] for i in order1]
        s1_scores = {cids[i]: float(s1[i]) for i in range(len(cids))}
        scores: Dict[str, float] = {}
        ranking: List[str] = []
        # 1) hop-selected candidates: relevance is an inverse function of their hop distance from q
        for h_i, idx in enumerate(selected):
            cid = cids[idx]
            if self.rank_mode == "score":
                scores[cid] = 1.0 + hops[h_i].prob
            else:
                scores[cid] = 1.0 / (h_i + 1)
            ranking.append(cid)
        # 2) remaining stage-1 survivors ordered by the best conditional probability they reached at any hop
        floor = 1.0 / (max_hops + 1)
        if best_probs is not None:
            rest = [(float(best_probs[j]), int(top[j])) for j in range(len(top)) if int(top[j]) not in selected]
            rest.sort(key=lambda x: -x[0])
            denom = max((p for p, _ in rest), default=1.0) or 1.0
            for p, idx in rest:
                scores[cids[idx]] = floor * (0.5 + 0.5 * p / denom) * 0.999
                ranking.append(cids[idx])
        else:
            for idx in top:
                if int(idx) not in selected:
                    scores[cids[int(idx)]] = floor * 0.999 * (0.5 + 0.5 * _unit(s1[int(idx)], s1))
                    ranking.append(cids[int(idx)])
        # 3) candidates pruned by stage 1, in stage-1 order, below everything else
        pruned_floor = floor * 0.4
        for idx in order1:
            cid = cids[int(idx)]
            if cid not in scores:
                scores[cid] = pruned_floor * (0.5 + 0.5 * _unit(s1[int(idx)], s1))
                ranking.append(cid)
        return RankResult(sid=sample.sid, ranking=ranking, scores=scores, hops=hops, stage1_ranking=s1_rank,
                          stage1_scores=s1_scores, stopped_early=stopped)


def _unit(x: float, arr: np.ndarray) -> float:
    lo, hi = float(arr.min()), float(arr.max())
    return 0.5 if hi - lo < 1e-9 else (float(x) - lo) / (hi - lo)

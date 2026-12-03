"""Run the cascade over labelled samples and compute ranking metrics with breakdowns."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..data.schema import CRITSample
from ..retrieval.pipeline import CascadeRanker, RankResult
from .metrics import MetricAccumulator, query_metrics


def sample_groups(s: CRITSample) -> List[str]:
    depth = min(max(s.hop_count, len(s.gold_chain)), 5)
    return [f"domain={s.domain}", f"depth={depth}", f"chain_len={len(s.gold_chain)}"]


def evaluate_samples(ranker: CascadeRanker, samples: Sequence[CRITSample], ks: Sequence[int], target: str = "chain",
                     top_n: Optional[int] = None, max_hops: Optional[int] = None, stop_threshold: Optional[float] = None
                     ) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], List[RankResult]]:
    """Rank every sample and score it.

    ``target="chain"``  – every golden-subgraph node is relevant; the full ranking is scored.
    ``target="images"`` – only ``image_to_find`` is relevant; the ranking is restricted to the
    visual candidates (the official CRIT view: *which image* must be identified), so the
    position of bridging paragraphs does not affect the image metrics.
    """
    results = ranker.rank_many(samples, top_n=top_n, max_hops=max_hops, stop_threshold=stop_threshold)
    cascade, stage1 = MetricAccumulator(), MetricAccumulator()
    for s, r in zip(samples, results):
        rel = s.relevant_cids(target)
        if not rel:
            continue
        groups = sample_groups(s)
        ranking, ranking1 = r.ranking, r.stage1_ranking
        if target == "images":
            visual = {c.cid for c in s.candidates if c.is_visual}
            ranking = [cid for cid in ranking if cid in visual]
            ranking1 = [cid for cid in ranking1 if cid in visual]
        cascade.add(query_metrics(ranking, rel, ks), groups)
        stage1.add(query_metrics(ranking1, rel, ks), groups)
    return {"cascade": cascade.summary(), "stage1": stage1.summary()}, results


def headline(summary: Dict[str, Dict[str, Dict[str, float]]], stage: str = "cascade", key: str = "ndcg@5") -> float:
    return float(summary.get(stage, {}).get("all", {}).get(key, 0.0))

"""Ranking metrics: MRR, nDCG@k, Precision@k, Recall@k, Hit@k (+ grouped breakdowns)."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set


def reciprocal_rank(ranked: Sequence[str], relevant: Set[str]) -> float:
    for i, cid in enumerate(ranked):
        if cid in relevant:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """Graded nDCG; *relevant* maps cid -> gain (binary gains when all equal 1)."""
    if not relevant:
        return 0.0
    gains = [float(relevant.get(cid, 0.0)) for cid in ranked]
    ideal = sorted((float(g) for g in relevant.values()), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0


def precision_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for cid in ranked[:k] if cid in relevant) / float(k)


def recall_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for cid in ranked[:k] if cid in relevant) / float(len(relevant))


def hit_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    return 1.0 if any(cid in relevant for cid in ranked[:k]) else 0.0


def query_metrics(ranked: Sequence[str], relevant: Sequence[str], ks: Iterable[int],
                  gains: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    rel_set = set(relevant)
    rel_gain = dict(gains) if gains else {cid: 1.0 for cid in rel_set}
    out: Dict[str, float] = {"mrr": reciprocal_rank(ranked, rel_set)}
    for k in ks:
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, rel_gain, k)
        out[f"p@{k}"] = precision_at_k(ranked, rel_set, k)
        out[f"r@{k}"] = recall_at_k(ranked, rel_set, k)
        out[f"hit@{k}"] = hit_at_k(ranked, rel_set, k)
    return out


class MetricAccumulator:
    """Averages per-query metrics overall and per group (domain, hop depth, ...)."""

    def __init__(self) -> None:
        self._sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._counts: Dict[str, int] = defaultdict(int)

    def add(self, metrics: Mapping[str, float], groups: Iterable[str] = ("all",)) -> None:
        for g in list(groups) + ["all"]:
            self._counts[g] += 1
            for k, v in metrics.items():
                self._sums[g][k] += float(v)

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for g, sums in self._sums.items():
            n = max(self._counts[g], 1)
            out[g] = {k: v / n for k, v in sorted(sums.items())}
            out[g]["n"] = float(self._counts[g])
        return out


def format_summary(summary: Mapping[str, Mapping[str, float]], keys: Sequence[str] = ("mrr", "ndcg@5", "p@1", "p@5", "r@5", "hit@1")) -> str:
    groups = sorted(summary.keys(), key=lambda g: (g != "all", g))
    header = f"{'group':<22}" + "".join(f"{k:>9}" for k in keys) + f"{'n':>7}"
    lines = [header, "-" * len(header)]
    for g in groups:
        row = summary[g]
        lines.append(f"{g:<22}" + "".join(f"{row.get(k, float('nan')):>9.4f}" for k in keys) + f"{int(row.get('n', 0)):>7d}")
    return "\n".join(lines)

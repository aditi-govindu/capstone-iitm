from __future__ import annotations

import math

from crit_ranker.eval.metrics import (MetricAccumulator, hit_at_k, ndcg_at_k, precision_at_k, query_metrics, recall_at_k,
                                      reciprocal_rank)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0
    assert reciprocal_rank(["a", "b", "c"], {"a", "c"}) == 1.0


def test_ndcg_binary():
    ranked = ["x", "rel1", "y", "rel2"]
    rel = {"rel1": 1.0, "rel2": 1.0}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert abs(ndcg_at_k(ranked, rel, 5) - dcg / idcg) < 1e-9
    assert ndcg_at_k(["rel1", "rel2", "x"], rel, 5) == 1.0
    assert ndcg_at_k(["x"], rel, 5) == 0.0


def test_precision_recall_hit():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d", "e"}
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert abs(recall_at_k(ranked, rel, 4) - 2 / 3) < 1e-9
    assert hit_at_k(ranked, rel, 1) == 0.0 and hit_at_k(ranked, rel, 2) == 1.0


def test_query_metrics_and_accumulator():
    m = query_metrics(["a", "b"], ["b"], ks=[1, 2])
    assert m["mrr"] == 0.5 and m["hit@2"] == 1.0 and m["p@1"] == 0.0
    acc = MetricAccumulator()
    acc.add(m, ["domain=x"])
    acc.add(query_metrics(["b", "a"], ["b"], ks=[1, 2]), ["domain=y"])
    s = acc.summary()
    assert s["all"]["n"] == 2 and abs(s["all"]["mrr"] - 0.75) < 1e-9
    assert s["domain=x"]["mrr"] == 0.5 and s["domain=y"]["mrr"] == 1.0

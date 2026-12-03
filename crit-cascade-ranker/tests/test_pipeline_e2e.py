from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from crit_ranker.cli import main
from crit_ranker.config import Config
from crit_ranker.data.crit_loader import split_by_group
from crit_ranker.eval.evaluate import evaluate_samples, headline
from crit_ranker.retrieval.pipeline import CascadeRanker
from crit_ranker.training.train_stage1 import load_stage1, train_stage1
from crit_ranker.training.train_stage2 import load_stage2, train_stage2


def test_end_to_end_cascade(tmp_path, hash_bank, synthetic_samples):
    torch.manual_seed(0)
    parts = split_by_group(synthetic_samples, [0.7, 0.1, 0.2], seed=3)
    train, val, test = parts["train"], parts["val"], parts["test"]
    hash_bank.ensure(synthetic_samples, show_progress=False)
    cfg = Config.load(None, ["encoders.backend=hash", "stage1.epochs=2", "stage2.epochs=2", "stage1.lr=0.003",
                             "stage2.lr=0.002", "stage1.batch_size=16", "stage2.batch_size=32", "stage1.top_n=10",
                             "inference.top_n=10", "stage2.d_model=32", "stage2.n_heads=4", "stage2.n_layers=1"])
    device = torch.device("cpu")
    heads = train_stage1(cfg, train, val, hash_bank, device, tmp_path / "s1.pt", show_progress=False)
    reranker = train_stage2(cfg, train, val, hash_bank, heads, device, tmp_path / "s2.pt", show_progress=False)

    # checkpoints reload safely and carry the training groups for the leakage guard
    heads2, meta1 = load_stage1(tmp_path / "s1.pt", device)
    reranker2, meta2 = load_stage2(tmp_path / "s2.pt", device)
    assert set(meta1["train_groups"]) == {s.group_id for s in train} == set(meta2["train_groups"])
    assert not ({s.group_id for s in test} & set(meta2["train_groups"]))

    ranker = CascadeRanker(hash_bank, heads2, reranker2, device, top_n=10, max_hops=5, stop_threshold=0.5)
    summary, results = evaluate_samples(ranker, test, ks=[1, 3, 5], target="chain")
    for stage in ("cascade", "stage1"):
        row = summary[stage]["all"]
        assert row["n"] == len(test)
        for k in ("mrr", "ndcg@5", "p@1", "r@5", "hit@1"):
            assert 0.0 <= row[k] <= 1.0 and not math.isnan(row[k])
    assert any(k.startswith("depth=") for k in summary["cascade"])
    # every ranking is a permutation of the candidate pool, hops come first in order with score 1/hop
    for s, r in zip(test, results):
        assert sorted(r.ranking) == sorted(c.cid for c in s.candidates)
        assert 1 <= len(r.hops) <= 5
        for i, h in enumerate(r.hops):
            assert r.ranking[i] == h.cid and abs(r.scores[h.cid] - 1.0 / (i + 1)) < 1e-9
        assert all(r.scores[r.ranking[i]] >= r.scores[r.ranking[i + 1]] for i in range(len(r.ranking) - 1))
    # the stage-2 cascade must not be worse than chance on the planted chains
    assert headline(summary, "cascade", "mrr") > 0.2
    # the images-only target also works
    summary_img, _ = evaluate_samples(ranker, test, ks=[1, 5], target="images")
    assert 0.0 <= summary_img["cascade"]["all"]["hit@5"] <= 1.0
    # runtime knobs: fewer hops / stricter stop threshold still produce full rankings
    res = ranker.rank_many(test[:3], max_hops=2, stop_threshold=0.0)
    assert all(len(r.hops) <= 2 for r in res) and all(len(r.ranking) == len(s.candidates) for s, r in zip(test[:3], res))


def test_cli_smoke_and_rank(tmp_path):
    work = tmp_path / "smoke"
    assert main(["-q", "smoke", "--n", "120", "--epochs", "1", "--workdir", str(work)]) == 0
    assert (work / "checkpoints" / "stage1.pt").is_file() and (work / "checkpoints" / "stage2.pt").is_file()
    # rank unseen queries with the trained checkpoints (CRIT schema without gold fields)
    queries = [{
        "id": "q-unseen", "question": "Which image shows the kettle designed by engineer Karo Lin?",
        "images": ["synthetic/images/x_1.jpg", "synthetic/images/x_2.jpg"], "image_labels": ["Image 1", "Image 2"],
        "context": ["The red kettle shown in image 2 was designed by engineer Karo Lin.", "Image 1 shows a blue canoe near a lake."],
    }]
    qfile = work / "queries.json"
    qfile.write_text(json.dumps(queries), encoding="utf-8")
    out = work / "rankings.json"
    rc = main(["-q", "--set", "encoders.backend=hash", "--set", f"data.root={work / 'data'}", "--set", f"data.store_dir={work / 'store'}",
               "--set", f"artifacts_dir={work}", "--set", "inference.top_n=12", "rank", "--queries", str(qfile), "--out", str(out),
               "--domain", "natural_image", "--max-hops", "3", "--stop-threshold", "0.7"])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload[0]["id"] == "q-unseen" and len(payload[0]["ranking"]) == 4
    assert payload[0]["ranking"][0]["hop"] == 1 and 1 <= len(payload[0]["hops"]) <= 3

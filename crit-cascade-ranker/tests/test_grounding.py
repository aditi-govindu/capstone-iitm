from __future__ import annotations

from crit_ranker.data.chain_grounding import truncate_chain
from crit_ranker.data.crit_loader import (build_candidates, image_text_proxy, parse_benchmark_record, parse_train_record,
                                          split_by_group, split_context)
from crit_ranker.data.graph import N_GRAPH_FEATS, build_graph, hop_features
from crit_ranker.data.text_utils import find_label_refs, normalize_label


def test_label_parsing():
    assert normalize_label("Image 3") == ("image", 3)
    assert normalize_label("Figure5") == ("figure", 5)
    assert normalize_label("image 12") == ("image", 12)
    assert normalize_label("Table 2") == ("table", 2)
    assert find_label_refs("the chain in image 4 and Fig. 2, also img 4") == [("image", 4), ("figure", 2)]


def test_split_context_and_interleaving():
    paras = split_context("a\n\nb\n\n\n\nc")
    assert paras == ["a", "b", "c"]
    cands = build_candidates("natural_image", ["p0", "p1"], ["gqa/images/1.jpg", "gqa/images/2.jpg"], ["Image 1", "Image 2"],
                             [1, 0, 1], max_candidates=256)
    assert [c.cid for c in cands] == ["img:0", "txt:0", "txt:1", "img:1"]
    assert [c.position for c in cands] == [0, 1, 2, 3]
    # invalid bins -> all images in front, nothing dropped
    cands = build_candidates("video", ["p0"], ["video_frames/v/f1.png"], ["Image 1"], [7, 7], max_candidates=256)
    assert [c.cid for c in cands] == ["img:0", "txt:0"]
    assert cands[0].image_path == "ActivityNet-Captions/video_frames/v/f1.png" and cands[0].modality == "video"


def test_image_text_proxy():
    proxy = image_text_proxy("Image 2", ["The tree shown in image 2 is bare. Unrelated sentence.", "Image 1 has a dog."])
    assert proxy.startswith("Image 2.") and "tree shown in image 2" in proxy and "dog" not in proxy


def test_video_record_grounding(records):
    s = parse_benchmark_record("video", records["video"], max_hops=5, max_candidates=256)
    assert s is not None
    assert s.group_id == "v_abc" and s.domain == "video"
    assert [c.cid for c in s.candidates][:5] == [f"img:{k}" for k in range(5)]
    assert s.gold_images == ["img:4", "img:2"]
    # stir-fry / cuisine hops -> paragraph 2, chef hop -> paragraph 1, visual hop -> image 3, then image 5 appended
    assert s.gold_chain[0] == "txt:2"
    assert "txt:1" in s.gold_chain
    assert s.gold_chain[-2:] == ["img:2", "img:4"]
    assert len(s.gold_chain) <= 5 and s.hop_count == 4


def test_natural_record_grounding(records):
    s = parse_benchmark_record("natural_image", records["natural_image"], max_hops=5, max_candidates=256)
    assert s is not None
    assert s.gold_images == ["img:1", "img:0"]
    assert s.gold_chain[0] == "img:0"            # visual hop "(Image 1)"
    assert "txt:0" in s.gold_chain               # frisbee invented by the engineer
    assert "txt:1" in s.gold_chain               # street light maintained by the municipality
    assert "img:1" in s.gold_chain and "txt:2" not in s.gold_chain
    assert len(s.gold_chain) <= 5


def test_scientific_record_grounding(records):
    s = parse_benchmark_record("scientific_paper", records["scientific_paper"], max_hops=5, max_candidates=256)
    assert s is not None
    labels = {c.cid: c.label for c in s.candidates}
    assert labels["img:1"] == "Figure5" and s.gold_images == ["img:1"]
    assert s.gold_chain[0] == "img:1"            # hop with figure == Figure5
    assert "txt:2" in s.gold_chain and "txt:3" in s.gold_chain
    assert "txt:0" not in s.gold_chain           # the junk "{" paragraph is never grounded
    assert s.candidates[0].image_path.startswith("spiqa/")


def test_train_record_parsing(records):
    samples = parse_train_record("video", records["train"], max_hops=5, max_candidates=256)
    assert len(samples) == 2
    a, b = samples
    assert a.question.startswith("What action is performed")
    assert [c.cid for c in a.candidates] == ["img:0", "img:1", "img:2", "txt:0", "txt:1"]
    assert a.gold_chain == ["txt:0", "img:2"] and a.gold_images == ["img:2"] and a.answer == "Continues dancing around room"
    assert b.question == "Which family owns the room shown in the image?"
    assert b.gold_chain == ["txt:1", "img:1"]
    assert a.group_id == b.group_id == "v_train01" and a.sid != b.sid


def test_truncate_chain_keeps_terminal():
    assert truncate_chain(["a", "b", "c", "d", "e", "f", "g"], 5) == ["a", "b", "c", "d", "g"]
    assert truncate_chain(["a", "b"], 5) == ["a", "b"]
    assert truncate_chain(["a", "b", "c"], 1) == ["c"]


def test_group_split_is_disjoint(synthetic_samples):
    parts = split_by_group(synthetic_samples, [0.6, 0.2, 0.2], seed=1)
    groups = {k: {s.group_id for s in v} for k, v in parts.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"])
    assert sum(len(v) for v in parts.values()) == len(synthetic_samples)


def test_graph_features(records):
    s = parse_benchmark_record("natural_image", records["natural_image"], max_hops=5, max_candidates=256)
    g = build_graph(s)
    idx = s.cid_index()
    assert g.n == len(s.candidates)
    assert g.ref[idx["txt:1"], idx["img:1"]] == 1.0        # paragraph 2 references image 2
    assert g.ref[idx["txt:2"], idx["img:1"]] == 0.0
    assert g.lex[idx["txt:0"], idx["txt:1"]] > g.lex[idx["txt:0"], idx["txt:2"]]  # shared "municipality" entity
    f0 = hop_features(g, list(range(g.n)), [], hop=0, max_hops=5)
    assert f0.shape == (g.n, N_GRAPH_FEATS) and f0[:, 5].sum() == 0.0
    f1 = hop_features(g, list(range(g.n)), [idx["txt:0"]], hop=1, max_hops=5)
    assert f1[idx["txt:1"], 0] > f1[idx["txt:2"], 0] and f1[:, 5].all()

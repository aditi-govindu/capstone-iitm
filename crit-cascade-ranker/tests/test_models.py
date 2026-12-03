from __future__ import annotations

import math

import numpy as np
import torch

from crit_ranker.data.batching import RerankItem, Stage1Item, collate_rerank, collate_stage1, reranker_inputs
from crit_ranker.data.graph import build_graph
from crit_ranker.models.biencoder import BiEncoderHeads, info_nce_loss
from crit_ranker.models.reranker import HopAwareReranker, load_checkpoint, save_checkpoint
from crit_ranker.training.schedulers import warmup_cosine_schedule


def test_info_nce_hard_negative_upsampling_matches_replication():
    torch.manual_seed(0)
    sim = torch.randn(1, 4)
    pos = torch.tensor([[True, False, False, False]])
    hard = torch.tensor([[False, True, True, False]])
    ignore = torch.zeros_like(pos)
    loss_k, _ = info_nce_loss(sim, pos, hard, ignore, temperature=0.1, hard_neg_upsample=3.0)
    # explicit replication of the two hard negatives three times each
    rep = torch.cat([sim[:, :1], sim[:, 1:3].repeat(1, 3), sim[:, 3:]], dim=1)
    pos_r = torch.zeros_like(rep, dtype=torch.bool)
    pos_r[0, 0] = True
    loss_r, _ = info_nce_loss(rep, pos_r, torch.zeros_like(pos_r), torch.zeros_like(pos_r), temperature=0.1)
    assert abs(loss_k.item() - loss_r.item()) < 1e-5


def test_info_nce_multi_positive_and_ignore():
    sim = torch.tensor([[5.0, 5.0, -5.0, 5.0]])
    pos = torch.tensor([[True, True, False, False]])
    ignore = torch.tensor([[False, False, False, True]])  # duplicate of a positive elsewhere in batch
    loss, stats = info_nce_loss(sim, pos, torch.zeros_like(pos), ignore, temperature=1.0)
    # each positive competes only with the single real negative (-5): loss ~ log(1 + e^-10)
    assert abs(loss.item() - math.log(1 + math.exp(-10))) < 1e-5 and stats["top1_acc"] == 1.0


def test_biencoder_shapes_and_fusion_gate():
    heads = BiEncoderHeads(16, 12, proj_dim=8)
    q = torch.randn(3, 16)
    ct, ci = torch.randn(7, 16), torch.randn(7, 12)
    has = torch.tensor([1, 0, 1, 0, 0, 1, 0], dtype=torch.bool)
    mod = torch.tensor([1, 0, 1, 0, 0, 2, 0])
    zq, zc = heads.encode_query(q), heads.encode_candidates(ct, ci, has, mod)
    assert zq.shape == (3, 8) and zc.shape == (7, 8)
    assert torch.allclose(zq.norm(dim=-1), torch.ones(3), atol=1e-5)
    sim = BiEncoderHeads.similarity(zq, zc)
    assert sim.shape == (3, 7) and sim.abs().max() <= 1.0 + 1e-5
    # without pixels the image branch is fully gated off: changing the image feature changes nothing
    zc2 = heads.encode_candidates(ct, torch.randn(7, 12), has, mod)
    assert torch.allclose(zc[~has], zc2[~has], atol=1e-6) and not torch.allclose(zc[has], zc2[has])


def test_stage1_overfits_toy_task(hash_bank, synthetic_samples):
    torch.manual_seed(0)
    train = synthetic_samples[:40]
    hash_bank.ensure(train, show_progress=False)
    heads = BiEncoderHeads(hash_bank.text_dim, hash_bank.image_dim, proj_dim=32, dropout=0.0)
    opt = torch.optim.AdamW(heads.parameters(), lr=3e-3)
    items = [Stage1Item(hash_bank.sample_features(s), np.array([s.cid_index()[c] for c in s.gold_chain])) for s in train]
    batch = collate_stage1(items, torch.device("cpu"))
    first = None
    for _ in range(60):
        zq = heads.encode_query(batch["q"])
        zc = heads.encode_candidates(batch["cand_text"], batch["cand_image"], batch["has_image"], batch["modality"])
        loss, stats = info_nce_loss(zq @ zc.T, batch["pos"], batch["hard"], batch["ignore"], 0.05, 3.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.7 and stats["top1_acc"] > 0.5


def test_reranker_forward_stop_column_and_masking(hash_bank, synthetic_samples):
    s = synthetic_samples[0]
    hash_bank.ensure([s], show_progress=False)
    feats = hash_bank.sample_features(s)
    g = build_graph(s)
    n = len(s.candidates)
    items = [
        RerankItem(feats, np.arange(n), [], hop=0, graph=g, target=0, blocked=np.zeros(n, dtype=bool)),
        RerankItem(feats, np.arange(n - 1), [0], hop=1, graph=g, target=-1, blocked=np.isin(np.arange(n - 1), [0])),
    ]
    batch = collate_rerank(items, torch.device("cpu"), max_hops=5, use_graph=True)
    model = HopAwareReranker(hash_bank.text_dim, hash_bank.image_dim, d_model=32, n_heads=4, n_layers=1, max_hops=5)
    logits = model(**reranker_inputs(batch, True))
    assert logits.shape == (2, n + 1)
    assert batch["target"].tolist() == [0, n]                 # STOP target sits in the last column
    assert torch.isfinite(logits[0]).all()
    assert logits[1, 0] <= torch.finfo(logits.dtype).min / 2  # already-selected candidate is masked
    assert logits[1, n - 1] <= torch.finfo(logits.dtype).min / 2  # padded slot is masked
    assert torch.isfinite(logits[1, n])                       # STOP is always available
    # permutation invariance of the aggregator w.r.t. the evidence order
    model.eval()
    item_a = RerankItem(feats, np.arange(n), [0, 1], hop=2, graph=g, blocked=np.isin(np.arange(n), [0, 1]))
    item_b = RerankItem(feats, np.arange(n), [1, 0], hop=2, graph=g, blocked=np.isin(np.arange(n), [0, 1]))
    with torch.no_grad():
        la = model(**reranker_inputs(collate_rerank([item_a], torch.device("cpu"), 5, True), True))
        lb = model(**reranker_inputs(collate_rerank([item_b], torch.device("cpu"), 5, True), True))
    assert torch.allclose(la, lb, atol=1e-4)


def test_checkpoint_round_trip_weights_only(tmp_path):
    model = HopAwareReranker(8, 6, d_model=16, n_heads=2, n_layers=1)
    save_checkpoint(tmp_path / "m.pt", model, {"stage": "stage2", "train_groups": ["g1", "g2"], "max_hops": 5})
    state, meta = load_checkpoint(tmp_path / "m.pt", torch.device("cpu"))
    assert meta["train_groups"] == ["g1", "g2"] and set(state) == set(model.state_dict())


def test_warmup_cosine_schedule():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    sched = warmup_cosine_schedule(opt, total_steps=100, warmup_fraction=0.1)
    lrs = []
    for _ in range(100):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[5] < lrs[9] and abs(lrs[9] - 1.0) < 1e-9       # linear warm-up to the peak
    assert lrs[50] < lrs[20] and lrs[-1] < 0.01                        # cosine decay towards zero

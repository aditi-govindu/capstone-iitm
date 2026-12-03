"""Stage 1 training: InfoNCE over hard (same-document) + in-batch negatives."""
from __future__ import annotations

import copy
import logging
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from ..config import Config
from ..data.batching import Stage1Item, collate_stage1
from ..data.features import FeatureBank
from ..data.schema import CRITSample
from ..eval.evaluate import evaluate_samples, headline
from ..models.biencoder import BiEncoderHeads, info_nce_loss
from ..models.reranker import load_checkpoint, save_checkpoint
from ..retrieval.pipeline import CascadeRanker
from .schedulers import warmup_cosine_schedule

LOG = logging.getLogger(__name__)


def gold_local_indices(sample: CRITSample) -> np.ndarray:
    idx = sample.cid_index()
    return np.array([idx[c] for c in sample.gold_chain if c in idx], dtype=np.int64)


def stage1_meta(cfg: Config, bank: FeatureBank, train_groups: Sequence[str]) -> Dict:
    return {
        "stage": "stage1", "text_dim": bank.text_dim, "image_dim": bank.image_dim,
        "proj_dim": cfg.stage1.proj_dim, "dropout": cfg.stage1.dropout, "temperature": cfg.stage1.temperature,
        "text_tag": bank.text_encoder.tag, "image_tag": bank.image_encoder.tag,
        "train_groups": sorted(set(train_groups)),
    }


def build_heads_from_meta(meta: Dict) -> BiEncoderHeads:
    return BiEncoderHeads(int(meta["text_dim"]), int(meta["image_dim"]), int(meta["proj_dim"]), float(meta.get("dropout", 0.1)))


def load_stage1(path: Path, device: torch.device) -> "tuple[BiEncoderHeads, Dict]":
    state, meta = load_checkpoint(path, device)
    heads = build_heads_from_meta(meta)
    heads.load_state_dict(state)
    return heads.to(device).eval(), meta


def train_stage1(cfg: Config, train: Sequence[CRITSample], val: Sequence[CRITSample], bank: FeatureBank,
                 device: torch.device, out_path: Path, show_progress: bool = True) -> BiEncoderHeads:
    s1 = cfg.stage1
    heads = BiEncoderHeads(bank.text_dim, bank.image_dim, s1.proj_dim, s1.dropout).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=s1.lr, weight_decay=s1.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train) / s1.batch_size))
    sched = warmup_cosine_schedule(opt, steps_per_epoch * max(1, s1.epochs), s1.warmup_fraction)
    rng = random.Random(cfg.seed)
    order = list(range(len(train)))
    best_metric, best_state = -1.0, copy.deepcopy(heads.state_dict())
    meta = stage1_meta(cfg, bank, [s.group_id for s in train])

    for epoch in range(s1.epochs):
        heads.train()
        rng.shuffle(order)
        running: List[float] = []
        accs: List[float] = []
        bar = tqdm(range(0, len(order), s1.batch_size), desc=f"stage1 epoch {epoch + 1}/{s1.epochs}", disable=not show_progress)
        for start in bar:
            idx = order[start: start + s1.batch_size]
            items = [Stage1Item(feats=bank.sample_features(train[i]), positives=gold_local_indices(train[i])) for i in idx]
            batch = collate_stage1(items, device)
            zq = heads.encode_query(batch["q"])
            zc = heads.encode_candidates(batch["cand_text"], batch["cand_image"], batch["has_image"], batch["modality"])
            sim = BiEncoderHeads.similarity(zq, zc)
            loss, stats = info_nce_loss(sim, batch["pos"], batch["hard"], batch["ignore"], s1.temperature, s1.hard_neg_upsample)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if s1.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(heads.parameters(), s1.grad_clip)
            opt.step()
            sched.step()
            running.append(stats["loss"])
            accs.append(stats["top1_acc"])
            if show_progress:
                bar.set_postfix(loss=f"{np.mean(running[-50:]):.4f}", top1=f"{np.mean(accs[-50:]):.3f}", lr=f"{sched.get_last_lr()[0]:.2e}")
        msg = f"stage1 epoch {epoch + 1}: train loss {np.mean(running):.4f} top1 {np.mean(accs):.3f}"
        if val:
            metric = _validate(heads, bank, val, cfg, device)
            msg += f" | val stage-1 nDCG@5 {metric:.4f}"
            if metric > best_metric:
                best_metric, best_state = metric, copy.deepcopy(heads.state_dict())
                msg += " *"
        else:
            best_state = copy.deepcopy(heads.state_dict())
        LOG.info(msg)

    heads.load_state_dict(best_state)
    heads.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta["val_ndcg@5"] = float(best_metric)
    save_checkpoint(out_path, heads, meta)
    LOG.info("saved stage-1 heads to %s (best val nDCG@5 = %.4f)", out_path, best_metric)
    return heads


def _validate(heads: BiEncoderHeads, bank: FeatureBank, val: Sequence[CRITSample], cfg: Config, device: torch.device) -> float:
    heads.eval()
    ranker = CascadeRanker(bank, heads, None, device, top_n=cfg.stage1.top_n, max_hops=cfg.stage2.max_hops,
                           batch_size=cfg.encoders.batch_size)
    summary, _ = evaluate_samples(ranker, val, cfg.eval.ks, cfg.eval.target)
    heads.train()
    return headline(summary, "stage1", "ndcg@5")

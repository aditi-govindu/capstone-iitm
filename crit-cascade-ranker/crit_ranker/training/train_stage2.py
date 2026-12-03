"""Stage 2 training: next-hop cross-entropy along the golden chain (teacher forcing)."""
from __future__ import annotations

import copy
import logging
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..config import Config
from ..data.batching import RerankItem, collate_rerank, reranker_inputs
from ..data.features import FeatureBank, SampleFeatures
from ..data.graph import EvidenceGraph, build_graph
from ..data.schema import CRITSample
from ..eval.evaluate import evaluate_samples, headline
from ..models.biencoder import BiEncoderHeads
from ..models.reranker import HopAwareReranker, load_checkpoint, save_checkpoint
from ..retrieval.pipeline import CascadeRanker
from .schedulers import warmup_cosine_schedule

LOG = logging.getLogger(__name__)


@dataclass
class HopInstance:
    sample_i: int
    cand_idx: np.ndarray     # stage-1 top-N  U  gold chain (local indices)
    evidence: List[int]      # gold prefix E_t
    hop: int                 # t
    target: int              # position inside cand_idx, or -1 for STOP


class _LRU:
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self.d: "OrderedDict[int, SampleFeatures]" = OrderedDict()

    def get(self, key: int, loader) -> SampleFeatures:
        v = self.d.get(key)
        if v is None:
            v = loader()
            self.d[key] = v
            while len(self.d) > self.maxsize:
                self.d.popitem(last=False)
        else:
            self.d.move_to_end(key)
        return v


def stage2_meta(cfg: Config, bank: FeatureBank, train_groups: Sequence[str]) -> Dict:
    s2 = cfg.stage2
    return {
        "stage": "stage2", "text_dim": bank.text_dim, "image_dim": bank.image_dim, "d_model": s2.d_model,
        "n_heads": s2.n_heads, "n_layers": s2.n_layers, "dropout": s2.dropout, "max_hops": s2.max_hops,
        "include_evidence_tokens": s2.include_evidence_tokens, "use_graph_features": s2.use_graph_features,
        "text_tag": bank.text_encoder.tag, "image_tag": bank.image_encoder.tag, "train_groups": sorted(set(train_groups)),
    }


def build_reranker_from_meta(meta: Dict) -> HopAwareReranker:
    return HopAwareReranker(int(meta["text_dim"]), int(meta["image_dim"]), int(meta["d_model"]), int(meta["n_heads"]),
                            int(meta["n_layers"]), float(meta.get("dropout", 0.1)), int(meta["max_hops"]),
                            bool(meta.get("include_evidence_tokens", True)), bool(meta.get("use_graph_features", True)))


def load_stage2(path: Path, device: torch.device) -> Tuple[HopAwareReranker, Dict]:
    state, meta = load_checkpoint(path, device)
    model = build_reranker_from_meta(meta)
    model.load_state_dict(state)
    return model.to(device).eval(), meta


def build_instances(samples: Sequence[CRITSample], bank: FeatureBank, heads: BiEncoderHeads, device: torch.device,
                    top_n: int, max_hops: int, batch_size: int = 64) -> List[HopInstance]:
    """Teacher-forced (q, E_t, candidates) -> next-hop instances for every prefix of each golden chain."""
    ranker = CascadeRanker(bank, heads, None, device, top_n=top_n, max_hops=max_hops, batch_size=batch_size)
    out: List[HopInstance] = []
    for start in range(0, len(samples), batch_size):
        chunk = list(samples[start: start + batch_size])
        feats = [bank.sample_features(s) for s in chunk]
        scores = ranker.stage1_scores(feats)
        for j, s in enumerate(chunk):
            idx = s.cid_index()
            gold = [idx[c] for c in s.gold_chain if c in idx][:max_hops]
            if not gold:
                continue
            top = list(np.argsort(-scores[j])[:top_n])
            cand = top + [g for g in gold if g not in top]
            cand_arr = np.asarray(cand, dtype=np.int64)
            local = {int(c): k for k, c in enumerate(cand_arr)}
            for t in range(len(gold) + 1):
                target = local[gold[t]] if t < len(gold) else -1
                out.append(HopInstance(sample_i=start + j, cand_idx=cand_arr, evidence=gold[:t], hop=t, target=target))
    return out


def train_stage2(cfg: Config, train: Sequence[CRITSample], val: Sequence[CRITSample], bank: FeatureBank,
                 heads: BiEncoderHeads, device: torch.device, out_path: Path, show_progress: bool = True) -> HopAwareReranker:
    s2 = cfg.stage2
    heads.eval()
    for p in heads.parameters():  # stage 1 is frozen while the reranker trains
        p.requires_grad_(False)
    model = HopAwareReranker(bank.text_dim, bank.image_dim, s2.d_model, s2.n_heads, s2.n_layers, s2.dropout,
                             s2.max_hops, s2.include_evidence_tokens, s2.use_graph_features).to(device)
    LOG.info("building teacher-forced hop instances from stage-1 top-%d ...", cfg.stage1.top_n)
    instances = build_instances(train, bank, heads, device, cfg.stage1.top_n, s2.max_hops, cfg.encoders.batch_size)
    LOG.info("%d hop instances from %d samples", len(instances), len(train))
    graphs = _LRU(20000)
    feats_cache = _LRU(4096)

    opt = torch.optim.AdamW(model.parameters(), lr=s2.lr, weight_decay=s2.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(instances) / s2.batch_size))
    sched = warmup_cosine_schedule(opt, steps_per_epoch * max(1, s2.epochs), s2.warmup_fraction)
    rng = random.Random(cfg.seed + 1)
    order = list(range(len(instances)))
    best_metric, best_state, bad_epochs = -1.0, copy.deepcopy(model.state_dict()), 0
    meta = stage2_meta(cfg, bank, [s.group_id for s in train])

    def graph_of(i: int) -> Optional[EvidenceGraph]:
        if not s2.use_graph_features:
            return None
        return graphs.get(i, lambda i=i: build_graph(train[i]))

    for epoch in range(s2.epochs):
        model.train()
        rng.shuffle(order)
        losses: List[float] = []
        correct, total = 0, 0
        bar = tqdm(range(0, len(order), s2.batch_size), desc=f"stage2 epoch {epoch + 1}/{s2.epochs}", disable=not show_progress)
        for start in bar:
            items: List[RerankItem] = []
            for k in order[start: start + s2.batch_size]:
                inst = instances[k]
                feats = feats_cache.get(inst.sample_i, lambda i=inst.sample_i: bank.sample_features(train[i]))
                blocked = np.isin(inst.cand_idx, inst.evidence)
                items.append(RerankItem(feats=feats, cand_idx=inst.cand_idx, evidence_idx=list(inst.evidence), hop=inst.hop,
                                        graph=graph_of(inst.sample_i), target=inst.target, blocked=blocked))
            batch = collate_rerank(items, device, s2.max_hops, s2.use_graph_features)
            logits = model(**reranker_inputs(batch, s2.use_graph_features))
            target = batch["target"]
            per = F.cross_entropy(logits, target, reduction="none")
            is_stop = target == (logits.size(1) - 1)
            w = torch.where(is_stop, torch.full_like(per, s2.stop_loss_weight), torch.ones_like(per))
            loss = (per * w).sum() / w.sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if s2.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), s2.grad_clip)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            with torch.no_grad():
                correct += int((logits.argmax(dim=1) == target).sum().item())
                total += int(target.numel())
            if show_progress:
                bar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}", acc=f"{correct / max(total, 1):.3f}", lr=f"{sched.get_last_lr()[0]:.2e}")
        msg = f"stage2 epoch {epoch + 1}: train CE {np.mean(losses):.4f} next-hop acc {correct / max(total, 1):.3f}"
        if val:
            metric = _validate(model, heads, bank, val, cfg, device)
            msg += f" | val cascade nDCG@5 {metric:.4f}"
            if metric > best_metric + 1e-6:
                best_metric, best_state, bad_epochs = metric, copy.deepcopy(model.state_dict()), 0
                msg += " *"
            else:
                bad_epochs += 1
            LOG.info(msg)
            if bad_epochs >= s2.early_stopping_patience:
                LOG.info("early stopping: no val improvement for %d epochs", bad_epochs)
                break
        else:
            best_state = copy.deepcopy(model.state_dict())
            LOG.info(msg)

    model.load_state_dict(best_state)
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta["val_ndcg@5"] = float(best_metric)
    save_checkpoint(out_path, model, meta)
    LOG.info("saved stage-2 reranker to %s (best val nDCG@5 = %.4f)", out_path, best_metric)
    return model


def _validate(model: HopAwareReranker, heads: BiEncoderHeads, bank: FeatureBank, val: Sequence[CRITSample],
              cfg: Config, device: torch.device) -> float:
    model.eval()
    ranker = CascadeRanker(bank, heads, model, device, top_n=cfg.inference.top_n, max_hops=cfg.inference.max_hops,
                           stop_threshold=cfg.inference.stop_threshold, rank_mode=cfg.inference.rank_mode,
                           use_graph_features=cfg.stage2.use_graph_features, batch_size=cfg.encoders.batch_size)
    summary, _ = evaluate_samples(ranker, val, cfg.eval.ks, cfg.eval.target)
    model.train()
    return headline(summary, "cascade", "ndcg@5")

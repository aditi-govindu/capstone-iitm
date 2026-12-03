"""Command-line interface: ``crit-ranker <command>``.

Commands
--------
download      fetch CRIT JSON files (and optionally the ActivityNet frames) from the Hub
prepare       parse raw JSON -> normalised samples with grounded golden chains (JSONL)
encode        compute frozen features into the paged feature store
train-stage1  train the bi-encoder projection heads (InfoNCE)
train-stage2  train the hop-aware graph reranker (next-hop CE)
evaluate      run the cascade on a labelled split and report MRR / nDCG / P@k / R@k
rank          rank candidate pools for unseen queries (JSON in -> JSON out)
smoke         offline end-to-end self-test on synthetic data (hash encoders)
synth         write a synthetic benchmark file
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import ALLOWED_DOMAINS, ALLOWED_EVAL_TARGETS, ALLOWED_TRAIN_SOURCES, Config, ConfigError, default_config_path
from .utils import ensure_dir, get_device, set_seed, setup_logging, sha256_text

LOG = logging.getLogger("crit_ranker.cli")
_MAX_QUERY_FILE_BYTES = 200 * 1024 * 1024
_MAX_QUESTION_CHARS = 4000
_MAX_CONTEXT_CHARS = 2_000_000


# ----------------------------------------------------------------------- utils
def _cfg(args: argparse.Namespace) -> Config:
    return Config.load(args.config or default_config_path(), args.set)


def _bank(cfg: Config, device):
    from .data.features import FeatureBank
    from .encoders.frozen import build_encoders

    text, image = build_encoders(cfg.encoders, cfg.data_root, str(device))
    root = Path(cfg.data.store_dir) / sha256_text(text.tag + "|" + image.tag)[:12]
    return FeatureBank(root, text, image, cfg.inference.page_size, cfg.inference.max_resident_pages)


def _prepared(cfg: Config, split: str) -> Path:
    return Path(cfg.data.prepared_dir) / f"{split}.jsonl"


def _load_split(cfg: Config, split: str, limit: Optional[int] = None, required: bool = True):
    from .data.crit_loader import read_jsonl

    path = _prepared(cfg, split)
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"prepared split not found: {path} (run `crit-ranker prepare` first)")
        return []
    samples = read_jsonl(path, limit=limit)
    LOG.info("loaded %d %s samples from %s", len(samples), split, path)
    return samples


def _ckpt(cfg: Config, name: str, explicit: Optional[str]) -> Path:
    return Path(explicit) if explicit else Path(cfg.artifacts_dir) / "checkpoints" / f"{name}.pt"


def _check_encoder_tags(meta: Dict[str, Any], bank, what: str) -> None:
    if meta.get("text_tag") != bank.text_encoder.tag or meta.get("image_tag") != bank.image_encoder.tag:
        raise ConfigError(f"{what} was trained with encoders {meta.get('text_tag')!r}/{meta.get('image_tag')!r} "
                          f"but the current config uses {bank.text_encoder.tag!r}/{bank.image_encoder.tag!r}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


# -------------------------------------------------------------------- download
def cmd_download(args: argparse.Namespace) -> int:
    from .data.download import download_activitynet_frames, download_files, json_filenames

    cfg = _cfg(args)
    domains = args.domains or cfg.data.domains
    files = json_filenames(domains, with_train=not args.no_train)
    download_files(cfg.data.hf_repo, cfg.data.hf_revision, files, cfg.data_root)
    if args.with_images:
        if "video" in domains:
            download_activitynet_frames(cfg.data.hf_repo, cfg.data.hf_revision, cfg.data_root)
        if "natural_image" in domains:
            LOG.warning("GQA images are not hosted in the CRIT repo: download them from the official GQA site into %s",
                        cfg.data_root / "gqa" / "images")
        if "scientific_paper" in domains:
            LOG.warning("SPIQA figures are not hosted in the CRIT repo: download google/spiqa images into %s",
                        cfg.data_root / "spiqa")
    LOG.info("done. data root: %s", cfg.data_root.resolve())
    return 0


# --------------------------------------------------------------------- prepare
def cmd_prepare(args: argparse.Namespace) -> int:
    from .data.crit_loader import BENCHMARK_FILES, TRAIN_FILES, load_benchmark, load_train, split_by_group, write_jsonl

    cfg = _cfg(args)
    domains = args.domains or cfg.data.domains
    source = args.train_source or cfg.data.train_source
    root = cfg.data_root
    max_hops, maxc = cfg.stage2.max_hops, cfg.data.max_candidates
    splits: Dict[str, list] = {"train": [], "val": [], "test": []}
    if source == "official":
        train_all = []
        for d in domains:
            path = root / TRAIN_FILES[d]
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}; run `crit-ranker download --domains {d}`")
            train_all.extend(load_train(d, path, max_hops, maxc, limit=cfg.data.max_train_samples))
        if cfg.data.val_fraction > 0 and train_all:
            parts = split_by_group(train_all, [1.0 - cfg.data.val_fraction, cfg.data.val_fraction], cfg.seed, names=("train", "val"))
            splits["train"], splits["val"] = parts["train"], parts["val"]
        else:
            for s in train_all:
                s.split = "train"
            splits["train"] = train_all
        for d in domains:
            path = root / BENCHMARK_FILES[d]
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}; run `crit-ranker download --domains {d}`")
            test = load_benchmark(d, path, max_hops, maxc, limit=cfg.data.max_eval_samples)
            for s in test:
                s.split = "test"
            splits["test"].extend(test)
    else:
        LOG.warning("train_source=benchmark: group-aware split of the *benchmark* files (not the official protocol)")
        all_b = []
        for d in domains:
            path = root / BENCHMARK_FILES[d]
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}; run `crit-ranker download --domains {d} --no-train`")
            all_b.extend(load_benchmark(d, path, max_hops, maxc, limit=cfg.data.max_eval_samples))
        splits = split_by_group(all_b, cfg.data.benchmark_split, cfg.seed)
        if cfg.data.max_train_samples:
            splits["train"] = splits["train"][: cfg.data.max_train_samples]

    out_dir = ensure_dir(Path(cfg.data.prepared_dir))
    stats: Dict[str, Any] = {"source": source, "domains": domains, "splits": {}}
    for name, samples in splits.items():
        n = write_jsonl(samples, out_dir / f"{name}.jsonl")
        stats["splits"][name] = _split_stats(samples)
        LOG.info("wrote %d %s samples -> %s", n, name, out_dir / f"{name}.jsonl")
    _write_json(out_dir / "stats.json", stats)
    print(json.dumps(stats, indent=2))
    return 0


def _split_stats(samples: Sequence) -> Dict[str, Any]:
    from collections import Counter

    by_domain: Counter = Counter(s.domain for s in samples)
    chain_len: Counter = Counter(len(s.gold_chain) for s in samples)
    depth: Counter = Counter(min(s.hop_count, 5) for s in samples)
    n_vis = sum(1 for s in samples if any(c in {x.cid for x in s.candidates if x.is_visual} for c in s.gold_chain))
    n_cand = [len(s.candidates) for s in samples]
    return {
        "n": len(samples), "by_domain": dict(by_domain), "chain_length_hist": {str(k): v for k, v in sorted(chain_len.items())},
        "subgraph_depth_hist": {str(k): v for k, v in sorted(depth.items())},
        "frac_chain_with_visual_node": (n_vis / len(samples)) if samples else 0.0,
        "mean_candidates": (sum(n_cand) / len(n_cand)) if n_cand else 0.0,
        "groups": len({s.group_id for s in samples}),
    }


# ---------------------------------------------------------------------- encode
def cmd_encode(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    device = get_device(cfg.encoders.device)
    bank = _bank(cfg, device)
    for split in args.splits:
        samples = _load_split(cfg, split, required=False)
        if samples:
            bank.ensure(samples, show_progress=not args.quiet)
    LOG.info("feature store %s: %d text vectors, %d image vectors", bank.root, len(bank.text_store), len(bank.image_store))
    return 0


# ---------------------------------------------------------------------- train 1
def cmd_train_stage1(args: argparse.Namespace) -> int:
    from .training.train_stage1 import train_stage1

    cfg = _cfg(args)
    set_seed(cfg.seed)
    device = get_device(cfg.encoders.device)
    train = _load_split(cfg, "train", limit=cfg.data.max_train_samples)
    val = _load_split(cfg, "val", required=False)
    bank = _bank(cfg, device)
    bank.ensure(list(train) + list(val), show_progress=not args.quiet)
    out = _ckpt(cfg, "stage1", args.out)
    train_stage1(cfg, train, val, bank, device, out, show_progress=not args.quiet)
    return 0


# ---------------------------------------------------------------------- train 2
def cmd_train_stage2(args: argparse.Namespace) -> int:
    from .training.train_stage1 import load_stage1
    from .training.train_stage2 import train_stage2

    cfg = _cfg(args)
    set_seed(cfg.seed)
    device = get_device(cfg.encoders.device)
    train = _load_split(cfg, "train", limit=cfg.data.max_train_samples)
    val = _load_split(cfg, "val", required=False)
    bank = _bank(cfg, device)
    bank.ensure(list(train) + list(val), show_progress=not args.quiet)
    heads, meta = load_stage1(_ckpt(cfg, "stage1", args.stage1), device)
    _check_encoder_tags(meta, bank, "stage-1 checkpoint")
    out = _ckpt(cfg, "stage2", args.out)
    train_stage2(cfg, train, val, bank, heads, device, out, show_progress=not args.quiet)
    return 0


# -------------------------------------------------------------------- evaluate
def _build_ranker(cfg: Config, bank, device, stage1: Optional[str], stage2: Optional[str],
                  top_n: Optional[int], max_hops: Optional[int], stop_threshold: Optional[float]):
    from .retrieval.pipeline import CascadeRanker
    from .training.train_stage1 import load_stage1
    from .training.train_stage2 import load_stage2

    p1, p2 = _ckpt(cfg, "stage1", stage1), _ckpt(cfg, "stage2", stage2)
    heads, meta1 = (None, {})
    reranker, meta2 = (None, {})
    if p1.is_file():
        heads, meta1 = load_stage1(p1, device)
        _check_encoder_tags(meta1, bank, "stage-1 checkpoint")
    else:
        LOG.warning("no stage-1 checkpoint at %s: using zero-shot frozen text similarity", p1)
    if p2.is_file():
        if heads is None:
            raise ConfigError("a stage-2 checkpoint requires the stage-1 checkpoint it was trained with")
        reranker, meta2 = load_stage2(p2, device)
        _check_encoder_tags(meta2, bank, "stage-2 checkpoint")
    else:
        LOG.warning("no stage-2 checkpoint at %s: reporting stage-1 ranking only", p2)
    inf = cfg.inference
    mh = max_hops or inf.max_hops
    if reranker is not None:
        mh = min(mh, reranker.max_hops)
    ranker = CascadeRanker(bank, heads, reranker, device, top_n=top_n or inf.top_n, max_hops=mh,
                           stop_threshold=inf.stop_threshold if stop_threshold is None else stop_threshold,
                           rank_mode=inf.rank_mode, use_graph_features=bool(meta2.get("use_graph_features", cfg.stage2.use_graph_features)),
                           batch_size=cfg.encoders.batch_size)
    train_groups = set(meta1.get("train_groups", [])) | set(meta2.get("train_groups", []))
    return ranker, train_groups


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .eval.evaluate import evaluate_samples
    from .eval.metrics import format_summary

    cfg = _cfg(args)
    set_seed(cfg.seed)
    device = get_device(cfg.encoders.device)
    samples = _load_split(cfg, args.split, limit=cfg.data.max_eval_samples)
    bank = _bank(cfg, device)
    bank.ensure(samples, show_progress=not args.quiet)
    ranker, train_groups = _build_ranker(cfg, bank, device, args.stage1, args.stage2, args.top_n, args.max_hops, args.stop_threshold)
    overlap = {s.group_id for s in samples} & train_groups
    if overlap and not args.allow_overlap:
        LOG.error("leakage guard: %d evaluation groups (e.g. %s) were seen during training. "
                  "Use a disjoint split or pass --allow-overlap to proceed knowingly.", len(overlap), sorted(overlap)[:3])
        return 2
    target = args.target or cfg.eval.target
    t0 = time.time()
    summary, results = evaluate_samples(ranker, samples, cfg.eval.ks, target, top_n=args.top_n, max_hops=args.max_hops,
                                        stop_threshold=args.stop_threshold)
    elapsed = time.time() - t0
    print(f"\n== Cascade (stage 1 + stage 2), target={target}, {len(samples)} queries, {elapsed:.1f}s ==")
    print(format_summary(summary["cascade"]))
    print("\n== Stage 1 only ==")
    print(format_summary(summary["stage1"]))
    payload = {"split": args.split, "target": target, "n_queries": len(samples), "seconds": elapsed,
               "top_n": ranker.top_n, "max_hops": ranker.max_hops, "stop_threshold": ranker.stop_threshold,
               "metrics": summary, "config": cfg.to_dict()}
    out = Path(args.out) if args.out else Path(cfg.artifacts_dir) / "metrics" / f"{args.split}_{target}.json"
    _write_json(out, payload)
    LOG.info("metrics written to %s", out)
    if args.dump_rankings:
        _write_json(Path(args.dump_rankings), [r.to_dict() for r in results])
    return 0


# ------------------------------------------------------------------------ rank
def _validate_query(rec: Any, i: int, max_candidates: int) -> Dict[str, Any]:
    if not isinstance(rec, dict):
        raise ValueError(f"query #{i} is not an object")
    q = rec.get("question")
    if not isinstance(q, str) or not q.strip() or len(q) > _MAX_QUESTION_CHARS:
        raise ValueError(f"query #{i}: 'question' must be a non-empty string (<= {_MAX_QUESTION_CHARS} chars)")
    images = rec.get("images") or []
    labels = rec.get("image_labels") or [f"Image {k + 1}" for k in range(len(images))]
    context = rec.get("context") or []
    if not isinstance(images, list) or not all(isinstance(p, str) and 0 < len(p) <= 1024 for p in images):
        raise ValueError(f"query #{i}: 'images' must be a list of path strings")
    if not isinstance(labels, list) or not all(isinstance(l, str) and len(l) <= 64 for l in labels):
        raise ValueError(f"query #{i}: 'image_labels' must be a list of short strings")
    if isinstance(context, str):
        total = len(context)
    elif isinstance(context, list) and all(isinstance(c, str) for c in context):
        total = sum(len(c) for c in context)
    else:
        raise ValueError(f"query #{i}: 'context' must be a string or a list of strings")
    if total > _MAX_CONTEXT_CHARS:
        raise ValueError(f"query #{i}: context too large ({total} chars)")
    n_items = len(images) + (len(context) if isinstance(context, list) else context.count("\n\n") + 1)
    if n_items > max_candidates:
        raise ValueError(f"query #{i}: {n_items} candidates exceed data.max_candidates={max_candidates}")
    bins = rec.get("image_num_per_bin")
    if bins is not None and not (isinstance(bins, list) and all(isinstance(b, int) and b >= 0 for b in bins)):
        raise ValueError(f"query #{i}: 'image_num_per_bin' must be a list of non-negative ints")
    rid = rec.get("id", f"query-{i}")
    if not isinstance(rid, str) or len(rid) > 128:
        rid = f"query-{i}"
    return {"id": rid, "question": q, "images": images, "image_labels": labels, "context": context,
            "image_num_per_bin": bins, "subgraph": [], "image_to_find": []}


def cmd_rank(args: argparse.Namespace) -> int:
    from .data.crit_loader import parse_benchmark_record

    cfg = _cfg(args)
    set_seed(cfg.seed)
    device = get_device(cfg.encoders.device)
    qpath = Path(args.queries)
    if not qpath.is_file() or qpath.stat().st_size > _MAX_QUERY_FILE_BYTES:
        raise ValueError(f"queries file missing or larger than {_MAX_QUERY_FILE_BYTES} bytes: {qpath}")
    with qpath.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("queries file must contain a JSON array of query objects")
    domain = args.domain
    samples = []
    for i, rec in enumerate(raw):
        clean = _validate_query(rec, i, cfg.data.max_candidates)
        s = parse_benchmark_record(domain, clean, cfg.stage2.max_hops, cfg.data.max_candidates)
        if s is not None:
            s.group_id = clean["id"]
            samples.append(s)
    LOG.info("ranking %d queries (domain=%s)", len(samples), domain)
    bank = _bank(cfg, device)
    bank.ensure(samples, show_progress=not args.quiet)  # encode + cache the candidate pools in the paged store
    ranker, _ = _build_ranker(cfg, bank, device, args.stage1, args.stage2, args.top_n, args.max_hops, args.stop_threshold)
    results = ranker.rank_many(samples, top_n=args.top_n, max_hops=args.max_hops, stop_threshold=args.stop_threshold)
    out: List[Dict[str, Any]] = []
    for s, r in zip(samples, results):
        by_cid = {c.cid: c for c in s.candidates}
        hop_of = {h.cid: h.hop for h in r.hops}
        out.append({
            "id": s.sid, "question": s.question, "stopped_early": r.stopped_early,
            "hops": [h.__dict__ for h in r.hops],
            "ranking": [{
                "rank": k + 1, "cid": cid, "modality": by_cid[cid].modality, "label": by_cid[cid].label,
                "image_path": by_cid[cid].image_path, "preview": by_cid[cid].text[:160], "score": round(r.scores[cid], 6),
                "hop": hop_of.get(cid),
            } for k, cid in enumerate(r.ranking)],
        })
    _write_json(Path(args.out), out)
    LOG.info("rankings written to %s", args.out)
    return 0


# ----------------------------------------------------------------------- smoke
def cmd_synth(args: argparse.Namespace) -> int:
    from .data.synthetic import write_synthetic

    cfg = _cfg(args)
    path = write_synthetic(Path(args.out), args.n, cfg.seed)
    LOG.info("wrote %d synthetic records to %s", args.n, path)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from .data.crit_loader import BENCHMARK_FILES
    from .data.synthetic import write_synthetic
    from .eval.evaluate import evaluate_samples, headline
    from .eval.metrics import format_summary
    from .training.train_stage1 import train_stage1
    from .training.train_stage2 import train_stage2

    work = Path(args.workdir)
    if work.exists():
        shutil.rmtree(work)
    overrides = [
        "encoders.backend=hash", "encoders.device=cpu", f"data.root={work / 'data'}", f"data.prepared_dir={work / 'prepared'}",
        f"data.store_dir={work / 'store'}", "data.domains=[natural_image]", "data.train_source=benchmark",
        f"stage1.epochs={args.epochs}", f"stage2.epochs={args.epochs}", "stage1.lr=0.002", "stage2.lr=0.001",
        "stage1.batch_size=32", "stage2.batch_size=64", "stage1.top_n=12", "inference.top_n=12",
        "stage2.early_stopping_patience=2", f"artifacts_dir={work}",
    ] + list(args.set)
    cfg = Config.load(None, overrides)
    set_seed(cfg.seed)
    write_synthetic(work / "data" / BENCHMARK_FILES["natural_image"], args.n, cfg.seed)
    ns = argparse.Namespace(config=None, set=overrides, domains=["natural_image"], train_source="benchmark", quiet=args.quiet)
    cmd_prepare(ns)
    device = get_device("cpu")
    train, val, test = _load_split(cfg, "train"), _load_split(cfg, "val"), _load_split(cfg, "test")
    bank = _bank(cfg, device)
    bank.ensure(train + val + test, show_progress=not args.quiet)
    heads = train_stage1(cfg, train, val, bank, device, work / "checkpoints" / "stage1.pt", show_progress=not args.quiet)
    reranker = train_stage2(cfg, train, val, bank, heads, device, work / "checkpoints" / "stage2.pt", show_progress=not args.quiet)
    from .retrieval.pipeline import CascadeRanker

    zero_shot = CascadeRanker(bank, None, None, device, top_n=cfg.inference.top_n, max_hops=cfg.inference.max_hops)
    zs_summary, _ = evaluate_samples(zero_shot, test, cfg.eval.ks, cfg.eval.target)
    ranker = CascadeRanker(bank, heads, reranker, device, top_n=cfg.inference.top_n, max_hops=cfg.inference.max_hops,
                           stop_threshold=cfg.inference.stop_threshold, use_graph_features=cfg.stage2.use_graph_features)
    summary, _ = evaluate_samples(ranker, test, cfg.eval.ks, cfg.eval.target)
    zs, s1, s2 = headline(zs_summary, "stage1"), headline(summary, "stage1"), headline(summary, "cascade")
    print("\n== smoke: cascade ==")
    print(format_summary(summary["cascade"]))
    print(f"\nnDCG@5  zero-shot={zs:.4f}  stage1={s1:.4f}  cascade={s2:.4f}")
    ok = all(x == x for x in (zs, s1, s2)) and s2 > 0.0
    print("SMOKE", "OK" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="crit-ranker", description="Dual-cascade multimodal hop-aware ranker for CRIT.")
    p.add_argument("--config", default=None, help="YAML config (default: $CRIT_CONFIG or configs/default.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value (dotted key)")
    p.add_argument("-q", "--quiet", action="store_true", help="less logging / no progress bars")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download CRIT JSON files (and optionally ActivityNet frames)")
    d.add_argument("--domains", nargs="+", choices=ALLOWED_DOMAINS)
    d.add_argument("--no-train", action="store_true", help="skip the (large) official train files")
    d.add_argument("--with-images", action="store_true", help="also fetch + extract activitynet.zip (7.7 GB)")
    d.set_defaults(func=cmd_download)

    pr = sub.add_parser("prepare", help="parse raw JSON into prepared JSONL splits")
    pr.add_argument("--domains", nargs="+", choices=ALLOWED_DOMAINS)
    pr.add_argument("--train-source", choices=ALLOWED_TRAIN_SOURCES)
    pr.set_defaults(func=cmd_prepare)

    en = sub.add_parser("encode", help="compute frozen features into the paged feature store")
    en.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    en.set_defaults(func=cmd_encode)

    t1 = sub.add_parser("train-stage1", help="train the bi-encoder projection heads")
    t1.add_argument("--out")
    t1.set_defaults(func=cmd_train_stage1)

    t2 = sub.add_parser("train-stage2", help="train the hop-aware graph reranker")
    t2.add_argument("--stage1")
    t2.add_argument("--out")
    t2.set_defaults(func=cmd_train_stage2)

    ev = sub.add_parser("evaluate", help="evaluate the cascade on a labelled split")
    ev.add_argument("--split", default="test")
    ev.add_argument("--stage1")
    ev.add_argument("--stage2")
    ev.add_argument("--top-n", type=int)
    ev.add_argument("--max-hops", type=int)
    ev.add_argument("--stop-threshold", type=float)
    ev.add_argument("--target", choices=ALLOWED_EVAL_TARGETS)
    ev.add_argument("--allow-overlap", action="store_true", help="bypass the train/test group leakage guard")
    ev.add_argument("--out")
    ev.add_argument("--dump-rankings")
    ev.set_defaults(func=cmd_evaluate)

    rk = sub.add_parser("rank", help="rank candidate pools for unseen queries")
    rk.add_argument("--queries", required=True, help="JSON array of {id, question, images, image_labels, context, image_num_per_bin}")
    rk.add_argument("--out", required=True)
    rk.add_argument("--domain", default="natural_image", choices=ALLOWED_DOMAINS)
    rk.add_argument("--stage1")
    rk.add_argument("--stage2")
    rk.add_argument("--top-n", type=int)
    rk.add_argument("--max-hops", type=int)
    rk.add_argument("--stop-threshold", type=float, help="calibrated P(STOP) threshold (runtime override)")
    rk.set_defaults(func=cmd_rank)

    sm = sub.add_parser("smoke", help="offline end-to-end self-test on synthetic data")
    sm.add_argument("--n", type=int, default=400)
    sm.add_argument("--epochs", type=int, default=4)
    sm.add_argument("--workdir", default="artifacts/smoke")
    sm.set_defaults(func=cmd_smoke)

    sy = sub.add_parser("synth", help="write a synthetic CRIT-format benchmark file")
    sy.add_argument("--out", required=True)
    sy.add_argument("--n", type=int, default=500)
    sy.set_defaults(func=cmd_synth)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(verbose=not args.quiet)
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        # Generic, actionable message for the user; full details only at debug level.
        LOG.error("%s", exc)
        LOG.debug("details", exc_info=True)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

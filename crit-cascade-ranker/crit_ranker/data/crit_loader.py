"""Parse the raw CRIT JSON files into :class:`CRITSample` objects.

Two sources are supported:

* **benchmark** files (``*_benchmark_total_for_eval_refined.json``) — explicit
  ``subgraph`` + ``image_to_find`` supervision;
* **official train** files (``*_train_final_data_cot.json``) — multi-turn
  conversations whose GPT turns contain a CoT trace that is parsed into a chain.

Large files are streamed with ``ijson`` so the 700 MB train files never have
to be materialised twice in memory.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .chain_grounding import ground_cot, ground_subgraph, label_index, resolve_label
from .schema import MODALITY_IMAGE, MODALITY_TEXT, MODALITY_VIDEO, Candidate, CRITSample
from .text_utils import find_label_refs, normalize_label, split_sentences

LOG = logging.getLogger(__name__)

BENCHMARK_FILES: Dict[str, str] = {
    "natural_image": "natural_image_benchmark_total_for_eval_refined.json",
    "video": "video_benchmark_total_for_eval_refined.json",
    "scientific_paper": "scientific_paper_benchmark_total_for_eval_refined.json",
}
TRAIN_FILES: Dict[str, str] = {
    "natural_image": "gqa_train_final_data_cot.json",
    "video": "video_train_final_data_cot.json",
    "scientific_paper": "scientific_paper_train_final_data_cot.json",
}
# Benchmark image paths are relative to these sub-directories of the data root (see dataset README).
IMAGE_PREFIX: Dict[str, str] = {"natural_image": "", "video": "ActivityNet-Captions", "scientific_paper": "spiqa"}
DOMAIN_MODALITY: Dict[str, str] = {"natural_image": MODALITY_IMAGE, "video": MODALITY_VIDEO, "scientific_paper": MODALITY_IMAGE}
GROUP_KEYS = ("graph_id", "video_id", "paper_id")

_TRAIN_INSTRUCTION_MARKER = "Based on the provided images and text context"
_IMAGE_TOKEN = "<image>"
_MAX_PROXY_SENTENCES = 6


# ------------------------------------------------------------------ streaming
def iter_json_array(path: Path) -> Iterator[Dict[str, Any]]:
    """Yield top-level array items; streams with ijson when available."""
    try:
        import ijson  # type: ignore
    except ImportError:  # pragma: no cover
        ijson = None
    if ijson is not None:
        with path.open("rb") as fh:
            for item in ijson.items(fh, "item"):
                yield item
        return
    with path.open("r", encoding="utf-8") as fh:  # pragma: no cover - fallback path
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path} does not contain a JSON array")
    for item in data:
        yield item


# ------------------------------------------------------------------ candidates
def normalize_image_path(domain: str, path: str) -> str:
    path = str(path).replace("\\", "/").lstrip("./")
    prefix = IMAGE_PREFIX.get(domain, "")
    if prefix and not path.startswith(prefix + "/"):
        path = f"{prefix}/{path}"
    return path


def split_context(context: Any) -> List[str]:
    if context is None:
        return []
    if isinstance(context, str):
        parts = [p.strip() for p in context.replace("\r\n", "\n").split("\n\n")]
    elif isinstance(context, (list, tuple)):
        parts = [str(p).strip() for p in context]
    else:
        parts = [str(context).strip()]
    return [p for p in parts if p]


def image_text_proxy(label: str, paragraphs: Sequence[str]) -> str:
    """Textual stand-in for an image: its label plus the sentences that reference it."""
    key = normalize_label(label)
    hits: List[str] = []
    if key is not None:
        for para in paragraphs:
            for sent in split_sentences(para):
                if key in find_label_refs(sent):
                    hits.append(sent)
                    if len(hits) >= _MAX_PROXY_SENTENCES:
                        break
            if len(hits) >= _MAX_PROXY_SENTENCES:
                break
    return (label.strip() + ". " + " ".join(hits)).strip()


def build_candidates(domain: str, paragraphs: Sequence[str], image_paths: Sequence[str],
                     image_labels: Sequence[str], image_num_per_bin: Optional[Sequence[int]],
                     max_candidates: int) -> List[Candidate]:
    """Interleave paragraphs and images following ``image_num_per_bin`` (bins sit between paragraphs)."""
    modality = DOMAIN_MODALITY.get(domain, MODALITY_IMAGE)
    n_img = min(len(image_paths), len(image_labels)) if image_labels else len(image_paths)
    labels = [str(image_labels[i]) if i < len(image_labels) else f"Image {i + 1}" for i in range(n_img)]
    bins: Optional[List[int]] = None
    if image_num_per_bin and len(image_num_per_bin) == len(paragraphs) + 1 \
            and all(isinstance(b, int) and b >= 0 for b in image_num_per_bin) and sum(image_num_per_bin) == n_img:
        bins = list(image_num_per_bin)
    if bins is None:  # default: all images in front of the text (``in_the_front``)
        bins = [n_img] + [0] * len(paragraphs)

    cands: List[Candidate] = []
    img_i = 0
    pos = 0

    def add_images(k: int) -> None:
        nonlocal img_i, pos
        for _ in range(k):
            if img_i >= n_img:
                return
            cands.append(Candidate(cid=f"img:{img_i}", modality=modality,
                                   text=image_text_proxy(labels[img_i], paragraphs), position=pos,
                                   image_path=normalize_image_path(domain, image_paths[img_i]), label=labels[img_i]))
            img_i += 1
            pos += 1

    add_images(bins[0])
    for p_i, para in enumerate(paragraphs):
        cands.append(Candidate(cid=f"txt:{p_i}", modality=MODALITY_TEXT, text=para, position=pos))
        pos += 1
        add_images(bins[p_i + 1])
    add_images(n_img - img_i)  # safety: never drop images
    if len(cands) > max_candidates:
        LOG.warning("candidate pool truncated from %d to %d items", len(cands), max_candidates)
        cands = cands[:max_candidates]
    return cands


# ------------------------------------------------------------------- benchmark
def parse_benchmark_record(domain: str, rec: Dict[str, Any], max_hops: int, max_candidates: int) -> Optional[CRITSample]:
    question = str(rec.get("question", "")).strip()
    if not question:
        return None
    paragraphs = split_context(rec.get("context"))
    images = [str(p) for p in rec.get("images", []) or []]
    labels = [str(l) for l in rec.get("image_labels", []) or []]
    cands = build_candidates(domain, paragraphs, images, labels, rec.get("image_num_per_bin"), max_candidates)
    lab_idx = label_index(cands)
    gold_images: List[str] = []
    for lab in rec.get("image_to_find", []) or []:
        cid = resolve_label(str(lab), lab_idx)
        if cid and cid not in gold_images:
            gold_images.append(cid)
    chain, n_hops = ground_subgraph(cands, rec.get("subgraph") or [], gold_images, max_hops)
    group = next((str(rec[k]) for k in GROUP_KEYS if rec.get(k)), str(rec.get("id", "")))
    return CRITSample(
        sid=str(rec.get("id", "")), domain=domain, group_id=group, question=question, candidates=cands,
        gold_chain=chain, gold_images=gold_images, answer=rec.get("answer"), hop_count=n_hops,
        meta={"interleave_type": rec.get("interleave_type"), "source": "benchmark"},
    )


def load_benchmark(domain: str, path: Path, max_hops: int, max_candidates: int,
                   limit: Optional[int] = None) -> List[CRITSample]:
    out: List[CRITSample] = []
    skipped = 0
    for rec in iter_json_array(path):
        s = parse_benchmark_record(domain, rec, max_hops, max_candidates)
        if s is None or not s.gold_chain:
            skipped += 1
            continue
        out.append(s)
        if limit and len(out) >= limit:
            break
    LOG.info("benchmark[%s]: %d samples loaded, %d skipped (no question / ungroundable chain)", domain, len(out), skipped)
    return out


# ----------------------------------------------------------------------- train
def _split_first_turn(value: str) -> Tuple[str, Optional[str]]:
    """Return ``(context_with_image_tokens, question)`` from the first human turn."""
    idx = value.find(_TRAIN_INSTRUCTION_MARKER)
    if idx >= 0:
        context, tail = value[:idx], value[idx:]
    else:
        context, tail = value, ""
    question: Optional[str] = None
    src = tail if "Question:" in tail else value
    if "Question:" in src:
        question = src.rsplit("Question:", 1)[1].strip()
        if idx < 0:
            context = src.rsplit("Question:", 1)[0]
    return context, question


def _interleaved_from_tokens(domain: str, context: str, image_paths: Sequence[str], max_candidates: int) -> List[Candidate]:
    segments = context.split(_IMAGE_TOKEN)
    n_tokens = len(segments) - 1
    n_img = min(n_tokens, len(image_paths))
    if n_tokens != len(image_paths):
        LOG.debug("train record: %d <image> tokens vs %d image paths; using %d", n_tokens, len(image_paths), n_img)
    paragraphs_all: List[str] = []
    layout: List[Tuple[str, int]] = []  # ("img", k) or ("txt", paragraph_index)
    for k, seg in enumerate(segments):
        if k > 0 and k - 1 < n_img:
            layout.append(("img", k - 1))
        for para in split_context(seg):
            layout.append(("txt", len(paragraphs_all)))
            paragraphs_all.append(para)
    modality = DOMAIN_MODALITY.get(domain, MODALITY_IMAGE)
    cands: List[Candidate] = []
    for pos, (kind, idx) in enumerate(layout):
        if kind == "img":
            label = f"Image {idx + 1}"
            cands.append(Candidate(cid=f"img:{idx}", modality=modality, text=image_text_proxy(label, paragraphs_all),
                                   position=pos, image_path=normalize_image_path(domain, image_paths[idx]), label=label))
        else:
            cands.append(Candidate(cid=f"txt:{idx}", modality=MODALITY_TEXT, text=paragraphs_all[idx], position=pos))
    if len(cands) > max_candidates:
        LOG.warning("candidate pool truncated from %d to %d items", len(cands), max_candidates)
        cands = cands[:max_candidates]
    return cands


def parse_train_record(domain: str, rec: Dict[str, Any], max_hops: int, max_candidates: int) -> List[CRITSample]:
    convs = rec.get("conversations") or []
    if len(convs) < 2:
        return []
    images = [str(p) for p in rec.get("image", []) or []]
    first = str(convs[0].get("value", ""))
    context, first_question = _split_first_turn(first)
    cands = _interleaved_from_tokens(domain, context, images, max_candidates)
    if not cands:
        return []
    out: List[CRITSample] = []
    rid = str(rec.get("id", ""))
    turn = 0
    i = 0
    while i + 1 < len(convs):
        human, gpt = convs[i], convs[i + 1]
        i += 2
        if human.get("from") != "human" or gpt.get("from") != "gpt":
            continue
        question = first_question if turn == 0 else str(human.get("value", "")).strip()
        turn += 1
        if not question:
            continue
        cot = str(gpt.get("value", ""))
        chain, n_hops = ground_cot(cands, cot, max_hops)
        if not chain:
            continue
        answer = cot.rsplit("Final Answer:", 1)[1].strip() if "Final Answer:" in cot else None
        visual = {c.cid for c in cands if c.is_visual}
        out.append(CRITSample(
            sid=f"{rid}#{turn - 1}", domain=domain, group_id=rid, question=question, candidates=cands,
            gold_chain=chain, gold_images=[c for c in chain if c in visual], answer=answer, hop_count=n_hops,
            meta={"source": "train_cot"},
        ))
    return out


def load_train(domain: str, path: Path, max_hops: int, max_candidates: int,
               limit: Optional[int] = None) -> List[CRITSample]:
    out: List[CRITSample] = []
    n_rec = 0
    for rec in iter_json_array(path):
        n_rec += 1
        out.extend(parse_train_record(domain, rec, max_hops, max_candidates))
        if limit and len(out) >= limit:
            out = out[:limit]
            break
    LOG.info("train[%s]: %d records -> %d (question, chain) samples", domain, n_rec, len(out))
    return out


# -------------------------------------------------------------------- splits
def split_by_group(samples: Sequence[CRITSample], fractions: Sequence[float], seed: int,
                   names: Sequence[str] = ("train", "val", "test")) -> Dict[str, List[CRITSample]]:
    """Deterministic group-aware split: all queries sharing a ``group_id`` land in one split."""
    import random

    groups = sorted({s.group_id for s in samples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    bounds: List[int] = []
    acc = 0.0
    for f in fractions[:-1]:
        acc += f
        bounds.append(int(round(acc * n)))
    assignment: Dict[str, str] = {}
    start = 0
    for name, end in zip(names, bounds + [n]):
        for g in groups[start:end]:
            assignment[g] = name
        start = end
    out: Dict[str, List[CRITSample]] = {name: [] for name in names}
    for s in samples:
        name = assignment[s.group_id]
        s.split = name
        out[name].append(s)
    return out


# --------------------------------------------------------------------- jsonl
def write_jsonl(samples: Iterable[CRITSample], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[CRITSample]:
    out: List[CRITSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(CRITSample.from_dict(json.loads(line)))
            if limit and len(out) >= limit:
                break
    return out

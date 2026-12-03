"""Ground golden-subgraph hops (benchmark) and CoT traces (train) to candidate ids.

Both sources describe a *walk* through the evidence: text hops are bridged by
context paragraphs, visual hops by images / frames / figures.  The output is an
ordered, de-duplicated list of candidate ids ``[c_1, ..., c_T]`` (``T <= max_hops``)
that serves as supervision for Stage 2 (next-hop cross-entropy) and as the
positive set for Stage 1 (InfoNCE).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .schema import Candidate
from .text_utils import Idf, coverage, find_label_refs, normalize_label, tokenize

MIN_TEXT_HOP_COVERAGE = 0.25
_TEXT_HOP_PREFIXES = (
    "from the text context",
    "from the context",
    "from the text",
    "from the provided text",
    "from the passage",
    "according to the text",
    "according to the context",
    "based on the text",
    "the text context",
    "the context states",
    "the context mentions",
    "in the text",
)
_PREFIX_STRIP_RE = re.compile(r"^(from|according to|based on|in)\s+(the\s+)?(provided\s+)?(text\s+)?(context|text|passage)[,:]?\s*", re.IGNORECASE)
_NAN_VALUES = {None, "", "nan", "none", "null", "n/a"}


# --------------------------------------------------------------------- helpers
def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def hop_text(hop: Dict[str, Any]) -> str:
    return " ".join(_as_text(hop.get(k)) for k in ("subject", "relation", "object")).strip()


def hop_image_field(hop: Dict[str, Any]) -> Optional[str]:
    for key in ("image", "figure", "table", "frame"):
        v = hop.get(key)
        if isinstance(v, str) and v.strip().lower() not in _NAN_VALUES:
            return v
    return None


def label_index(candidates: Sequence[Candidate]) -> Dict[Tuple[str, int], str]:
    """Map normalised ``(kind, number)`` labels to visual candidate ids."""
    out: Dict[Tuple[str, int], str] = {}
    for c in candidates:
        if not c.is_visual or not c.label:
            continue
        key = normalize_label(c.label)
        if key and key not in out:
            out[key] = c.cid
    return out


def resolve_label(label: str, lab_idx: Dict[Tuple[str, int], str]) -> Optional[str]:
    key = normalize_label(label)
    if key is None:
        return None
    if key in lab_idx:
        return lab_idx[key]
    # ``image N`` written for a dataset whose labels are ``Figure N`` (or vice versa): fall back on number only
    kind, num = key
    same_num = [cid for (k, n), cid in lab_idx.items() if n == num]
    if len(same_num) == 1:
        return same_num[0]
    return None


def refs_to_cids(text: str, lab_idx: Dict[Tuple[str, int], str]) -> List[str]:
    out: List[str] = []
    for kind, num in find_label_refs(text):
        cid = lab_idx.get((kind, num))
        if cid is None:
            cid = resolve_label(f"{kind} {num}", lab_idx)
        if cid and cid not in out:
            out.append(cid)
    return out


class TextGrounder:
    """Grounds a short hop description to the best-covering context paragraph."""

    def __init__(self, candidates: Sequence[Candidate], min_coverage: float = MIN_TEXT_HOP_COVERAGE):
        self.text_cands = [c for c in candidates if not c.is_visual]
        self.tokens: List[Set[str]] = [set(tokenize(c.text)) for c in self.text_cands]
        self.idf = Idf([tokenize(c.text) for c in candidates])
        self.min_coverage = min_coverage

    def ground(self, text: str, prefer_near: Optional[int] = None) -> Optional[str]:
        q = tokenize(text)
        if not q or not self.text_cands:
            return None
        best_cid, best_score = None, -1.0
        for i, (cand, toks) in enumerate(zip(self.text_cands, self.tokens)):
            score = coverage(q, toks, self.idf)
            if prefer_near is not None:  # tiny tie-break toward paragraphs near the previous hop
                score -= 1e-4 * abs(cand.position - prefer_near)
            if score > best_score:
                best_cid, best_score = cand.cid, score
        return best_cid if best_score >= self.min_coverage else None


def dedupe_keep_first(seq: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def truncate_chain(chain: List[str], max_hops: int) -> List[str]:
    """Keep at most *max_hops* nodes, preserving the terminal node (the answer evidence)."""
    if len(chain) <= max_hops:
        return chain
    if max_hops <= 1:
        return chain[-1:]
    return chain[: max_hops - 1] + chain[-1:]


def finalize_chain(chain: List[str], gold_images: Sequence[str], max_hops: int) -> List[str]:
    chain = dedupe_keep_first(chain)
    for cid in gold_images:  # the images to find terminate the walk
        if cid not in chain:
            chain.append(cid)
    return truncate_chain(chain, max_hops)


# ------------------------------------------------------------------ benchmark
def ground_subgraph(candidates: Sequence[Candidate], subgraph: Sequence[Dict[str, Any]],
                    gold_images: Sequence[str], max_hops: int) -> Tuple[List[str], int]:
    """Benchmark ``subgraph`` -> ordered candidate ids. Returns ``(chain, n_hops_in_subgraph)``."""
    lab_idx = label_index(candidates)
    grounder = TextGrounder(candidates)
    pos_of = {c.cid: c.position for c in candidates}
    chain: List[str] = []
    prev_pos: Optional[int] = None
    for hop in subgraph or []:
        if not isinstance(hop, dict):
            continue
        text = hop_text(hop)
        img = hop_image_field(hop)
        img_cid = resolve_label(img, lab_idx) if img else None
        if img_cid is None:
            refs = refs_to_cids(text, lab_idx)
            img_cid = refs[0] if refs else None
        if img_cid is not None:
            chain.append(img_cid)
            prev_pos = pos_of.get(img_cid, prev_pos)
            continue
        txt_cid = grounder.ground(text, prefer_near=prev_pos)
        if txt_cid is not None:
            chain.append(txt_cid)
            prev_pos = pos_of.get(txt_cid, prev_pos)
    return finalize_chain(chain, gold_images, max_hops), len(subgraph or [])


# ---------------------------------------------------------------------- train
def _is_text_hop_line(low: str) -> bool:
    return low.startswith(_TEXT_HOP_PREFIXES) or "text context" in low


def ground_cot(candidates: Sequence[Candidate], cot: str, max_hops: int) -> Tuple[List[str], int]:
    """Parse a CoT trace (``From the text context, ...`` / ``From image 3, ...``) into a chain."""
    lab_idx = label_index(candidates)
    grounder = TextGrounder(candidates)
    pos_of = {c.cid: c.position for c in candidates}
    chain: List[str] = []
    n_hops = 0
    prev_pos: Optional[int] = None
    for raw in (cot or "").split("\n"):
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("final answer"):
            break
        img_cids = refs_to_cids(line, lab_idx)
        if _is_text_hop_line(low):
            n_hops += 1
            cid = grounder.ground(_PREFIX_STRIP_RE.sub("", line), prefer_near=prev_pos)
            if cid is not None:
                chain.append(cid)
                prev_pos = pos_of.get(cid, prev_pos)
        if img_cids:
            n_hops += 1
            for cid in img_cids:
                chain.append(cid)
                prev_pos = pos_of.get(cid, prev_pos)
    visual = {c.cid for c in candidates if c.is_visual}
    gold_images = [cid for cid in dedupe_keep_first(chain) if cid in visual]
    return finalize_chain(chain, gold_images, max_hops), n_hops

"""Lightweight lexical tooling (no scikit-learn dependency).

Used for (1) grounding golden-subgraph hops / CoT sentences to context
paragraphs, (2) building the per-sample evidence graph and (3) image label
reference detection (``image 3``, ``Figure5``, ``Table 2`` ...).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# ``image 3`` / ``Image3`` / ``img 3`` / ``figure 5`` / ``Fig. 5`` / ``table 2`` / ``frame 4``
_LABEL_REF_RE = re.compile(r"\b(image|img|figure|fig|table|tab|frame)\.?\s*#?\s*(\d{1,3})\b", re.IGNORECASE)
_LABEL_KIND_ALIASES = {"img": "image", "fig": "figure", "tab": "table"}

STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those", "there",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as", "into", "like", "through",
    "after", "over", "between", "out", "against", "during", "without", "before", "under", "around", "among",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "doing", "have", "has",
    "had", "having", "it", "its", "it's", "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
    "she", "her", "they", "them", "their", "what", "which", "who", "whom", "whose", "where", "when", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "too", "very", "can", "will", "just", "should", "now", "also", "while",
    "image", "images", "shown", "seen", "visible", "picture", "context", "text", "one", "two", "three",
    "s", "t", "yes", "based", "question", "answer", "step", "final",
}


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]


def normalize_label(label: str) -> Optional[Tuple[str, int]]:
    """``"Image 3"`` -> ``("image", 3)``; ``"Figure5"`` -> ``("figure", 5)``; else ``None``."""
    if not label:
        return None
    m = _LABEL_REF_RE.search(label)
    if not m:
        return None
    kind = m.group(1).lower()
    kind = _LABEL_KIND_ALIASES.get(kind, kind)
    return kind, int(m.group(2))


def find_label_refs(text: str) -> List[Tuple[str, int]]:
    """All ``(kind, number)`` label references in *text*, in order, de-duplicated."""
    out: List[Tuple[str, int]] = []
    for m in _LABEL_REF_RE.finditer(text or ""):
        kind = _LABEL_KIND_ALIASES.get(m.group(1).lower(), m.group(1).lower())
        ref = (kind, int(m.group(2)))
        if ref not in out:
            out.append(ref)
    return out


class Idf:
    """Inverse document frequency over a small corpus (one CRIT sample)."""

    def __init__(self, docs: Iterable[Sequence[str]]):
        df: Counter = Counter()
        n = 0
        for d in docs:
            n += 1
            df.update(set(d))
        self.n = n
        self._idf: Dict[str, float] = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._default = math.log(1 + n) + 1.0

    def __call__(self, token: str) -> float:
        return self._idf.get(token, self._default)

    def vector(self, tokens: Sequence[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        if not tf:
            return {}
        vec = {t: (1.0 + math.log(c)) * self(t) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}


def coverage(query_tokens: Sequence[str], doc_tokens: Set[str], idf: Idf) -> float:
    """IDF-weighted fraction of *query_tokens* that occur in *doc_tokens* (asymmetric)."""
    if not query_tokens:
        return 0.0
    total = 0.0
    hit = 0.0
    for t in set(query_tokens):
        w = idf(t)
        total += w
        if t in doc_tokens:
            hit += w
    return hit / total if total > 0 else 0.0


def cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b.get(t, 0.0) for t, v in a.items()))

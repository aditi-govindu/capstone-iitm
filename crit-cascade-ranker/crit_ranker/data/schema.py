"""Normalised data model shared by every stage of the pipeline.

A :class:`CRITSample` is one query ``q`` together with its candidate pool ``C``
(text paragraphs and images/video frames, in interleaved document order), the
golden reasoning chain (ordered candidate ids, one per hop) and the official
``image_to_find`` targets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

MODALITY_TEXT = "text"
MODALITY_IMAGE = "image"
MODALITY_VIDEO = "video"
MODALITIES = (MODALITY_TEXT, MODALITY_IMAGE, MODALITY_VIDEO)
MODALITY_IDS = {m: i for i, m in enumerate(MODALITIES)}


@dataclass
class Candidate:
    cid: str                    # unique within the sample, e.g. "txt:2" or "img:0"
    modality: str               # one of MODALITIES
    text: str                   # paragraph text, or the textual proxy of an image
    position: int               # index in the interleaved document order
    image_path: Optional[str] = None  # path relative to the data root (images only)
    label: Optional[str] = None       # "Image 3", "Figure5", ... (images only)

    @property
    def is_visual(self) -> bool:
        return self.modality != MODALITY_TEXT

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Candidate":
        return cls(**d)


@dataclass
class CRITSample:
    sid: str
    domain: str
    group_id: str               # graph_id / video_id / paper_id: leakage-free splitting key
    question: str
    candidates: List[Candidate]
    gold_chain: List[str] = field(default_factory=list)   # ordered cids of the golden subgraph walk
    gold_images: List[str] = field(default_factory=list)  # cids of `image_to_find`
    answer: Optional[str] = None
    hop_count: int = 0          # number of hops in the original subgraph / CoT (reasoning depth)
    split: str = ""             # train / val / test (filled by the loader)
    meta: Dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------- helpers
    def cid_index(self) -> Dict[str, int]:
        return {c.cid: i for i, c in enumerate(self.candidates)}

    def relevant_cids(self, target: str = "chain") -> List[str]:
        """Relevant candidates for evaluation.

        ``chain``  -> every node of the golden subgraph plus the images to find.
        ``images`` -> only the official ``image_to_find`` labels.
        """
        if target == "images":
            rel = list(self.gold_images)
            if not rel:  # fall back to the visual nodes of the chain
                visual = {c.cid for c in self.candidates if c.is_visual}
                rel = [cid for cid in self.gold_chain if cid in visual]
            return rel
        seen: List[str] = []
        for cid in list(self.gold_chain) + list(self.gold_images):
            if cid not in seen:
                seen.append(cid)
        return seen

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CRITSample":
        d = dict(d)
        d["candidates"] = [Candidate.from_dict(c) for c in d.get("candidates", [])]
        return cls(**d)

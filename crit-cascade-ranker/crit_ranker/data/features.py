"""Feature bank: frozen features for every query / candidate, cached in paged stores.

Encoding is the expensive step (transformers / CLIP forward passes); it happens
once per unique text or image (content-addressed by SHA-256) and is reused by
Stage 1 training, Stage 2 training and inference.  Reads go through the
:class:`PagedVectorStore` so the resident memory stays bounded.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from tqdm import tqdm

from ..encoders.frozen import ImageEncoder, TextEncoder
from ..encoders.store import PagedVectorStore
from ..utils import batched, sha256_text
from .schema import MODALITY_IDS, CRITSample

LOG = logging.getLogger(__name__)


@dataclass
class SampleFeatures:
    q: np.ndarray            # (Dt,)
    cand_text: np.ndarray    # (n, Dt) text feature of paragraph / textual proxy of image
    cand_image: np.ndarray   # (n, Di) CLIP feature (zeros if not visual / missing)
    has_image: np.ndarray    # (n,) bool
    modality: np.ndarray     # (n,) int64 ids into MODALITIES
    keys: List[str]          # (n,) content keys (for in-batch false-negative masking)


def text_key(text: str) -> str:
    return sha256_text(text, "t")


def image_key(path: str) -> str:
    return sha256_text(path, "i")


class FeatureBank:
    def __init__(self, root: Path, text_encoder: TextEncoder, image_encoder: ImageEncoder,
                 page_size: int = 4096, max_resident_pages: int = 8):
        self.root = Path(root)
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.root.mkdir(parents=True, exist_ok=True)
        self._check_tags()
        self.text_store = PagedVectorStore(self.root / "text", text_encoder.dim, page_size, max_resident_pages)
        self.image_store = PagedVectorStore(self.root / "image", image_encoder.dim, page_size, max_resident_pages)

    # --------------------------------------------------------------- metadata
    def _check_tags(self) -> None:
        meta_path = self.root / "meta.json"
        tags = {"text": self.text_encoder.tag, "image": self.image_encoder.tag,
                "text_dim": self.text_encoder.dim, "image_dim": self.image_encoder.dim}
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if existing != tags:
                raise ValueError(f"feature store at {self.root} was built with different encoders: {existing} != {tags}")
        else:
            with meta_path.open("w", encoding="utf-8") as fh:
                json.dump(tags, fh)

    @property
    def text_dim(self) -> int:
        return self.text_encoder.dim

    @property
    def image_dim(self) -> int:
        return self.image_encoder.dim

    def flush(self) -> None:
        self.text_store.flush()
        self.image_store.flush()

    # ---------------------------------------------------------------- encoding
    def ensure(self, samples: Sequence[CRITSample], batch: int = 256, show_progress: bool = True) -> None:
        """Encode every unique text / image of *samples* not yet present in the stores."""
        texts: Dict[str, str] = {}
        images: Dict[str, str] = {}
        for s in samples:
            k = text_key(s.question)
            if k not in self.text_store:
                texts[k] = s.question
            for c in s.candidates:
                k = text_key(c.text)
                if k not in self.text_store:
                    texts[k] = c.text
                if c.is_visual and c.image_path:
                    ik = image_key(c.image_path)
                    if ik not in self.image_store:
                        images[ik] = c.image_path
        if texts:
            items = list(texts.items())
            for chunk in tqdm(list(batched(items, batch)), desc="encode text", disable=not show_progress):
                vecs = self.text_encoder.encode([t for _, t in chunk])
                self.text_store.add_many([k for k, _ in chunk], vecs)
        if images:
            items = list(images.items())
            n_missing = 0
            for chunk in tqdm(list(batched(items, batch)), desc="encode image", disable=not show_progress):
                vecs, present = self.image_encoder.encode([p for _, p in chunk])
                n_missing += int((~present).sum())
                self.image_store.add_many([k for k, _ in chunk], vecs, present)
            if n_missing:
                LOG.warning("%d/%d images were missing or unreadable; their candidates rely on textual proxies",
                            n_missing, len(items))
        self.flush()

    # ------------------------------------------------------------------ reads
    def sample_features(self, s: CRITSample) -> SampleFeatures:
        n = len(s.candidates)
        q_row = self.text_store.keys.get(text_key(s.question))
        if q_row is None:
            raise KeyError(f"question of sample {s.sid} is not encoded; run `ensure` first")
        text_rows: List[int] = []
        keys: List[str] = []
        img_rows: List[Optional[int]] = []
        for c in s.candidates:
            tk = text_key(c.text)
            r = self.text_store.keys.get(tk)
            if r is None:
                raise KeyError(f"candidate {c.cid} of sample {s.sid} is not encoded; run `ensure` first")
            text_rows.append(r)
            if c.is_visual and c.image_path:
                ik = image_key(c.image_path)
                img_rows.append(self.image_store.keys.get(ik))
                keys.append(ik)
            else:
                img_rows.append(None)
                keys.append(tk)
        q = self.text_store.get_rows([q_row])[0]
        cand_text = self.text_store.get_rows(text_rows)
        cand_image = np.zeros((n, self.image_dim), dtype=np.float32)
        has_image = np.zeros(n, dtype=bool)
        valid = [(i, r) for i, r in enumerate(img_rows) if r is not None]
        if valid:
            idx = [i for i, _ in valid]
            rows = [r for _, r in valid]
            cand_image[idx] = self.image_store.get_rows(rows)
            has_image[idx] = self.image_store.present_mask(rows)
        modality = np.array([MODALITY_IDS.get(c.modality, 0) for c in s.candidates], dtype=np.int64)
        return SampleFeatures(q=q, cand_text=cand_text, cand_image=cand_image, has_image=has_image,
                              modality=modality, keys=keys)

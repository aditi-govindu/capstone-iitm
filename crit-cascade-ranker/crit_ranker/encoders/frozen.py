"""Frozen (static) text and image encoders.

* :class:`HFTextEncoder`   – any Hugging Face sentence encoder (default MiniLM) with mean/CLS pooling.
* :class:`CLIPImageEncoder` – CLIP vision tower; missing / unreadable images yield a zero vector
  and ``present=False`` so the pipeline degrades gracefully without pixels.
* :class:`HashTextEncoder` / :class:`HashImageEncoder` – deterministic, offline stand-ins
  (hashed bag-of-words random projections) for tests, CI and the Docker health check.

All encoders return L2-normalised ``float32`` arrays and are never trained.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from ..config import EncoderConfig
from ..data.text_utils import tokenize
from ..utils import UnsafePathError, batched, l2_normalize, resolve_under_root

LOG = logging.getLogger(__name__)


class TextEncoder(Protocol):
    dim: int
    tag: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class ImageEncoder(Protocol):
    dim: int
    tag: str

    def encode(self, rel_paths: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]: ...


# ------------------------------------------------------------------ HF text
class HFTextEncoder:
    def __init__(self, model_name: str, pooling: str = "mean", max_length: int = 256,
                 device: str = "cpu", batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        for p in self.model.parameters():  # static encoder: no gradients, ever
            p.requires_grad_(False)
        self.pooling = pooling
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self.dim = int(self.model.config.hidden_size)
        self.tag = f"text={model_name}|pool={pooling}|len={max_length}"
        self._torch = torch

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        out: List[np.ndarray] = []
        with torch.inference_mode():
            for chunk in batched(list(texts), self.batch_size):
                enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                hidden = self.model(**enc).last_hidden_state
                if self.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                out.append(pooled.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.concatenate(out, axis=0))


# ---------------------------------------------------------------- CLIP image
class CLIPImageEncoder:
    def __init__(self, model_name: str, data_root: Path, device: str = "cpu", batch_size: int = 32):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.device = device
        self.batch_size = batch_size
        self.data_root = data_root
        self.dim = int(self.model.config.projection_dim)
        self.tag = f"image={model_name}"
        self._torch = torch
        self._missing_logged = 0

    def _load(self, rel: Optional[str]):
        from PIL import Image

        if not rel:
            return None
        try:
            path = resolve_under_root(self.data_root, rel)
        except UnsafePathError as exc:
            LOG.warning("rejected unsafe image path: %s", exc)
            return None
        if not path.is_file():
            if self._missing_logged < 5:
                LOG.warning("image not found (using textual proxy only): %s", path)
                self._missing_logged += 1
            return None
        try:
            with Image.open(path) as im:  # Pillow's decompression-bomb guard stays enabled
                return im.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - corrupt file: treat as missing
            LOG.warning("unreadable image %s (%s)", path, type(exc).__name__)
            return None

    def encode(self, rel_paths: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        n = len(rel_paths)
        feats = np.zeros((n, self.dim), dtype=np.float32)
        present = np.zeros(n, dtype=bool)
        images = [self._load(p) for p in rel_paths]
        idx = [i for i, im in enumerate(images) if im is not None]
        with torch.inference_mode():
            for chunk in batched(idx, self.batch_size):
                pixel = self.processor(images=[images[i] for i in chunk], return_tensors="pt")["pixel_values"].to(self.device)
                emb = self.model.get_image_features(pixel_values=pixel).float().cpu().numpy()
                feats[chunk] = l2_normalize(emb)
                present[chunk] = True
        for im in images:
            if im is not None:
                im.close()
        return feats, present


# ------------------------------------------------------------------- hashing
class _HashedProjector:
    """Deterministic hashed bag-of-tokens -> dense vector (offline stub)."""

    def __init__(self, dim: int, seed: int, buckets: int = 1 << 16):
        rng = np.random.default_rng(seed)
        self.table = rng.standard_normal((buckets, dim), dtype=np.float32) / np.sqrt(dim)
        self.buckets = buckets
        self.dim = dim

    def __call__(self, tokens: Sequence[str]) -> np.ndarray:
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)
        import zlib

        idx = [zlib.crc32(t.encode("utf-8")) % self.buckets for t in tokens]
        return self.table[idx].sum(axis=0)


class HashTextEncoder:
    def __init__(self, dim: int = 128, seed: int = 1234):
        self.proj = _HashedProjector(dim, seed)
        self.dim = dim
        self.tag = f"text=hash{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self.proj(tokenize(t)) for t in texts]))


class HashImageEncoder:
    """Pretends every image exists; embeds the path tokens (so chains stay learnable offline)."""

    def __init__(self, dim: int = 128, seed: int = 4321):
        self.proj = _HashedProjector(dim, seed)
        self.dim = dim
        self.tag = f"image=hash{dim}"

    def encode(self, rel_paths: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(rel_paths)
        feats = np.zeros((n, self.dim), dtype=np.float32)
        present = np.zeros(n, dtype=bool)
        for i, p in enumerate(rel_paths):
            if p:
                feats[i] = self.proj(tokenize(str(p).replace("/", " ").replace("_", " ")))
                present[i] = True
        return l2_normalize(feats) if n else feats, present


# ------------------------------------------------------------------- factory
def build_encoders(cfg: EncoderConfig, data_root: Path, device: str) -> Tuple[TextEncoder, ImageEncoder]:
    if cfg.backend == "hash":
        return HashTextEncoder(cfg.hash_dim), HashImageEncoder(cfg.hash_dim)
    text = HFTextEncoder(cfg.text_model, cfg.text_pooling, cfg.text_max_length, device, cfg.batch_size)
    image = CLIPImageEncoder(cfg.image_model, data_root, device, max(1, cfg.batch_size // 2))
    return text, image

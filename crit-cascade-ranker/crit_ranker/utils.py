"""Small shared helpers: seeding, device selection, safe paths, hashing, logging."""
from __future__ import annotations

import hashlib
import logging
import os
import random
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, TypeVar

import numpy as np

T = TypeVar("T")
LOG = logging.getLogger("crit_ranker")


def setup_logging(verbose: bool = True) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Third-party libraries can be chatty; keep our own logger at the chosen level.
    for noisy in ("transformers", "huggingface_hub", "PIL", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency, but keep utils importable
        pass


def get_device(preference: str = "auto") -> "torch.device":  # type: ignore[name-defined]
    import torch

    if preference == "auto":
        # MPS is deliberately *not* auto-selected: masked multi-head attention has known
        # MPS assertion failures. Apple-silicon users can opt in with encoders.device=mps
        # (it works well for the frozen encoding step).
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference.startswith("cuda") and not torch.cuda.is_available():
        LOG.warning("CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    if preference == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        LOG.warning("MPS requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return torch.device(preference)


class UnsafePathError(ValueError):
    """Raised when a dataset-supplied relative path escapes the data root."""


def resolve_under_root(root: Path, relative: str) -> Path:
    """Resolve *relative* strictly inside *root* (defends against ``../`` traversal).

    Dataset JSON files are third-party input; image paths they contain must never
    be allowed to point outside the configured data directory.
    """
    if not isinstance(relative, str) or not relative or len(relative) > 1024 or "\x00" in relative or "\\" in relative:
        raise UnsafePathError("invalid relative path")
    rel = Path(relative)
    if rel.is_absolute() or any(part == ".." for part in rel.parts):
        raise UnsafePathError(f"path escapes data root: {relative!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:  # pragma: no cover - defensive double check
        raise UnsafePathError(f"path escapes data root: {relative!r}") from exc
    return candidate


def sha256_text(text: str, prefix: str = "") -> str:
    h = hashlib.sha256()
    if prefix:
        h.update(prefix.encode("utf-8"))
        h.update(b"\x00")
    h.update(text.encode("utf-8", errors="replace"))
    return h.hexdigest()


def batched(items: Sequence[T], size: int) -> Iterator[List[T]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def first_not_none(*values: Optional[T]) -> Optional[T]:
    for v in values:
        if v is not None:
            return v
    return None


def stable_shuffle(items: List[T], seed: int) -> List[T]:
    rng = random.Random(seed)
    out = list(items)
    rng.shuffle(out)
    return out


def chunks_of(iterable: Iterable[T], size: int) -> Iterator[List[T]]:
    buf: List[T] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf

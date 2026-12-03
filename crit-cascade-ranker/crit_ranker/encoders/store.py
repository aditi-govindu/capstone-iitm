"""Disk-backed, paged vector store (the "semantic vector database" of the pipeline).

Frozen encoder features are written once into fixed-size ``float16`` pages
(``pages/page_XXXXX.npy``).  At read time pages are memory-mapped lazily and
kept in a small LRU of resident pages - the same idea as OS demand paging: the
working set stays bounded (``max_resident_pages * page_size * dim * 2`` bytes)
no matter how large the encoded corpus grows, which is what keeps inference
free of out-of-memory failures.

Only ``np.save`` / ``np.load(allow_pickle=False)`` and JSON are used on disk
(no pickle, no arbitrary code execution on load).
"""
from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

LOG = logging.getLogger(__name__)
_INDEX = "index.json"
_PAGES = "pages"


class PagedVectorStore:
    def __init__(self, root: Path, dim: int, page_size: int = 4096, max_resident_pages: int = 8,
                 dtype: str = "float16"):
        if dim <= 0 or page_size <= 0 or max_resident_pages <= 0:
            raise ValueError("dim, page_size and max_resident_pages must be positive")
        self.root = Path(root)
        self.pages_dir = self.root / _PAGES
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.page_size = int(page_size)
        self.max_resident_pages = int(max_resident_pages)
        self.dtype = np.dtype(dtype)
        self.keys: Dict[str, int] = {}
        self.absent: Set[int] = set()
        self.count = 0
        self._resident: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._tail: Optional[np.ndarray] = None  # in-memory buffer for the last (possibly partial) page
        self._tail_dirty = False
        self.page_faults = 0
        self._load_index()

    # ------------------------------------------------------------ persistence
    def _load_index(self) -> None:
        idx_path = self.root / _INDEX
        if not idx_path.is_file():
            return
        with idx_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if int(meta.get("dim", -1)) != self.dim or int(meta.get("page_size", -1)) != self.page_size:
            raise ValueError(f"store at {self.root} has incompatible dim/page_size "
                             f"({meta.get('dim')}/{meta.get('page_size')} vs {self.dim}/{self.page_size})")
        self.keys = {str(k): int(v) for k, v in meta.get("keys", {}).items()}
        self.absent = {int(r) for r in meta.get("absent", [])}
        self.count = int(meta.get("count", len(self.keys)))
        tail_pid = (self.count - 1) // self.page_size if self.count else 0
        tail_rows = self.count - tail_pid * self.page_size
        if self.count and tail_rows < self.page_size:
            # Re-open a partial tail page for appends.
            arr = self._read_page_file(tail_pid)
            self._tail = np.zeros((self.page_size, self.dim), dtype=self.dtype)
            self._tail[: arr.shape[0]] = arr
        elif self.count == 0:
            self._tail = None

    def flush(self) -> None:
        if self._tail is not None and self._tail_dirty:
            pid = (self.count - 1) // self.page_size
            rows = self.count - pid * self.page_size
            np.save(self._page_path(pid), self._tail[:rows])
            self._tail_dirty = False
            self._resident.pop(pid, None)
        meta = {"dim": self.dim, "page_size": self.page_size, "count": self.count,
                "dtype": str(self.dtype), "keys": self.keys, "absent": sorted(self.absent)}
        tmp = self.root / (_INDEX + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        tmp.replace(self.root / _INDEX)

    def _page_path(self, pid: int) -> Path:
        return self.pages_dir / f"page_{pid:05d}.npy"

    def _read_page_file(self, pid: int) -> np.ndarray:
        return np.load(self._page_path(pid), mmap_mode="r", allow_pickle=False)

    # ------------------------------------------------------------------ write
    def __contains__(self, key: str) -> bool:
        return key in self.keys

    def __len__(self) -> int:
        return self.count

    def add_many(self, keys: Sequence[str], vecs: np.ndarray, present: Optional[np.ndarray] = None) -> List[int]:
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(keys) or vecs.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape ({len(keys)}, {self.dim}), got {vecs.shape}")
        rows: List[int] = []
        for i, key in enumerate(keys):
            row = self.keys.get(key)
            if row is None:
                row = self._append(vecs[i])
                self.keys[key] = row
                if present is not None and not bool(present[i]):
                    self.absent.add(row)
            rows.append(row)
        return rows

    def _append(self, vec: np.ndarray) -> int:
        row = self.count
        pid, off = divmod(row, self.page_size)
        if off == 0:
            if self._tail is not None and self._tail_dirty:
                self.flush()
            self._tail = np.zeros((self.page_size, self.dim), dtype=self.dtype)
        assert self._tail is not None
        self._tail[off] = vec.astype(self.dtype)
        self._tail_dirty = True
        self.count += 1
        return row

    # ------------------------------------------------------------------- read
    def _page(self, pid: int) -> np.ndarray:
        tail_pid = (self.count - 1) // self.page_size if self.count else -1
        if pid == tail_pid and self._tail is not None:
            return self._tail
        page = self._resident.get(pid)
        if page is None:
            self.page_faults += 1
            page = self._read_page_file(pid)
            self._resident[pid] = page
            while len(self._resident) > self.max_resident_pages:  # evict least-recently-used page
                old_pid, old = self._resident.popitem(last=False)
                del old
        else:
            self._resident.move_to_end(pid)
        return page

    def get_rows(self, rows: Sequence[int]) -> np.ndarray:
        rows_arr = np.asarray(list(rows), dtype=np.int64)
        out = np.zeros((len(rows_arr), self.dim), dtype=np.float32)
        if len(rows_arr) == 0:
            return out
        if rows_arr.min() < 0 or rows_arr.max() >= self.count:
            raise IndexError("row id out of range")
        pids = rows_arr // self.page_size
        offs = rows_arr % self.page_size
        for pid in np.unique(pids):
            sel = pids == pid
            page = self._page(int(pid))
            out[sel] = np.asarray(page[offs[sel]], dtype=np.float32)
        return out

    def present_mask(self, rows: Sequence[int]) -> np.ndarray:
        return np.array([r not in self.absent for r in rows], dtype=bool)

    def resident_pages(self) -> List[int]:
        return list(self._resident.keys())

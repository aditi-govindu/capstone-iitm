"""Download CRIT files from the Hugging Face Hub and extract image archives safely."""
from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, List, Sequence

from ..utils import UnsafePathError, resolve_under_root
from .crit_loader import BENCHMARK_FILES, TRAIN_FILES

LOG = logging.getLogger(__name__)

ACTIVITYNET_ZIP = "activitynet.zip"
MAX_ZIP_MEMBERS = 500_000
MAX_ZIP_TOTAL_BYTES = 60 * 1024 ** 3  # 60 GiB uncompressed ceiling (zip-bomb guard)


def download_files(repo_id: str, revision: str, filenames: Sequence[str], root: Path) -> List[Path]:
    """Fetch *filenames* of a dataset repo into *root* (resumable, checksum-verified by the Hub client)."""
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for name in filenames:
        LOG.info("downloading %s@%s:%s", repo_id, revision, name)
        # Token (if any) is picked up by huggingface_hub from HF_TOKEN; it is never logged here.
        local = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=name, revision=revision, local_dir=str(root))
        out.append(Path(local))
    return out


def json_filenames(domains: Iterable[str], with_train: bool) -> List[str]:
    names: List[str] = []
    for d in domains:
        names.append(BENCHMARK_FILES[d])
        if with_train:
            names.append(TRAIN_FILES[d])
    return names


def safe_extract_zip(zip_path: Path, dest: Path, max_members: int = MAX_ZIP_MEMBERS,
                     max_total_bytes: int = MAX_ZIP_TOTAL_BYTES) -> int:
    """Extract *zip_path* into *dest* refusing traversal, absolute paths, links and oversized archives."""
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        if len(members) > max_members:
            raise ValueError(f"archive has too many members ({len(members)} > {max_members})")
        total = sum(m.file_size for m in members)
        if total > max_total_bytes:
            raise ValueError(f"archive too large when extracted ({total} bytes > {max_total_bytes})")
        for m in members:
            if m.is_dir():
                continue
            name = m.filename.replace("\\", "/")
            mode = (m.external_attr >> 16) & 0o170000
            if mode == 0o120000:  # symlink entries are never materialised
                LOG.warning("skipping symlink member %s", name)
                continue
            try:
                target = resolve_under_root(dest, name)
            except UnsafePathError:
                LOG.warning("skipping unsafe archive member %s", name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            n += 1
    return n


def download_activitynet_frames(repo_id: str, revision: str, root: Path) -> Path:
    """Download and extract the ActivityNet frame archive under ``<root>/ActivityNet-Captions``."""
    zip_path = download_files(repo_id, revision, [ACTIVITYNET_ZIP], root)[0]
    dest = root / "ActivityNet-Captions"
    LOG.info("extracting %s -> %s (this is a 7.7 GB archive; it may take a while)", zip_path, dest)
    n = safe_extract_zip(zip_path, dest)
    LOG.info("extracted %d files", n)
    if not (dest / "video_frames").is_dir():
        hits = [p for p in dest.rglob("video_frames") if p.is_dir()]
        if hits:
            LOG.warning("frames were extracted to %s; expected %s. Move/symlink them so that "
                        "<data_root>/ActivityNet-Captions/video_frames/<video_id>/frame_XXX.png exists.", hits[0], dest / "video_frames")
    return dest

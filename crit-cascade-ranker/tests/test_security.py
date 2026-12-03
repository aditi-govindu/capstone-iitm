from __future__ import annotations

import io
import json
import zipfile

import pytest

from crit_ranker.cli import _validate_query
from crit_ranker.config import Config, ConfigError
from crit_ranker.data.download import safe_extract_zip
from crit_ranker.utils import UnsafePathError, resolve_under_root


def test_resolve_under_root_blocks_traversal(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "ok.png").write_bytes(b"x")
    assert resolve_under_root(root, "ok.png") == (root / "ok.png").resolve()
    for bad in ["../secret", "a/../../secret", "/etc/passwd", "", "x\x00y", "..\\win"]:
        with pytest.raises(UnsafePathError):
            resolve_under_root(root, bad)
    # a sibling directory sharing the prefix must not pass the boundary check
    (tmp_path / "data-evil").mkdir()
    with pytest.raises(UnsafePathError):
        resolve_under_root(root, "../data-evil/x")


def test_safe_extract_zip_skips_unsafe_members(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("video_frames/v1/frame_001.png", b"png")
        zf.writestr("../escape.txt", b"evil")
        zf.writestr("/abs.txt", b"evil")
    zpath = tmp_path / "a.zip"
    zpath.write_bytes(buf.getvalue())
    dest = tmp_path / "out"
    n = safe_extract_zip(zpath, dest)
    assert n == 1 and (dest / "video_frames" / "v1" / "frame_001.png").read_bytes() == b"png"
    assert not (tmp_path / "escape.txt").exists() and not (dest / "abs.txt").exists()
    with pytest.raises(ValueError):
        safe_extract_zip(zpath, dest, max_total_bytes=1)


def test_config_validation_fails_closed():
    cfg = Config.load(None, [])
    cfg.validate()
    for bad in ["stage2.max_hops=9", "stage1.temperature=0", "inference.stop_threshold=1.5", "encoders.backend=evil",
                "data.domains=[nope]", "stage1.hard_neg_upsample=0.5", "data.hf_repo=../x"]:
        with pytest.raises(ConfigError):
            Config.load(None, [bad])
    with pytest.raises(ConfigError):
        Config.load(None, ["unknown.key=1"])


def test_query_validation():
    ok = _validate_query({"id": "q1", "question": "Which image?", "images": ["a.jpg"], "context": ["p1", "p2"]}, 0, 256)
    assert ok["image_labels"] == ["Image 1"] and ok["subgraph"] == []
    with pytest.raises(ValueError):
        _validate_query({"question": ""}, 0, 256)
    with pytest.raises(ValueError):
        _validate_query({"question": "x", "images": [1, 2]}, 0, 256)
    with pytest.raises(ValueError):
        _validate_query({"question": "x", "images": ["a"] * 10, "context": ["p"] * 10}, 0, 5)
    with pytest.raises(ValueError):
        _validate_query({"question": "x", "context": "p", "image_num_per_bin": [-1]}, 0, 256)
    with pytest.raises(ValueError):
        _validate_query("not an object", 0, 256)

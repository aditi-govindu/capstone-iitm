"""Typed configuration with validation.

The configuration is loaded from YAML (``yaml.safe_load`` only) into nested
dataclasses, optionally overridden with ``--set dotted.key=value`` CLI flags,
and validated before anything else runs (fail closed on bad values).
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

ALLOWED_DOMAINS = ("video", "natural_image", "scientific_paper")
ALLOWED_BACKENDS = ("hf", "hash")
ALLOWED_TRAIN_SOURCES = ("official", "benchmark")
ALLOWED_EVAL_TARGETS = ("chain", "images")
ALLOWED_RANK_MODES = ("hop_order", "score")
ALLOWED_POOLING = ("mean", "cls")


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


@dataclass
class DataConfig:
    root: str = "data"
    hf_repo: str = "KU-MIIL/CRIT"
    hf_revision: str = "main"
    domains: List[str] = field(default_factory=lambda: list(ALLOWED_DOMAINS))
    train_source: str = "official"
    benchmark_split: List[float] = field(default_factory=lambda: [0.7, 0.1, 0.2])
    val_fraction: float = 0.05
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    max_candidates: int = 256
    prepared_dir: str = "artifacts/prepared"
    store_dir: str = "artifacts/store"


@dataclass
class EncoderConfig:
    backend: str = "hf"
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_pooling: str = "mean"
    text_max_length: int = 256
    image_model: str = "openai/clip-vit-base-patch32"
    device: str = "auto"
    batch_size: int = 64
    hash_dim: int = 128


@dataclass
class Stage1Config:
    proj_dim: int = 256
    dropout: float = 0.1
    temperature: float = 0.05
    hard_neg_upsample: float = 3.0
    lr: float = 2.0e-5
    weight_decay: float = 0.01
    epochs: int = 10
    batch_size: int = 64
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    top_n: int = 20


@dataclass
class Stage2Config:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    max_hops: int = 5
    include_evidence_tokens: bool = True
    use_graph_features: bool = True
    stop_loss_weight: float = 0.5
    lr: float = 1.0e-4
    weight_decay: float = 0.01
    epochs: int = 15
    batch_size: int = 64
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    early_stopping_patience: int = 3


@dataclass
class InferenceConfig:
    top_n: int = 20
    max_hops: int = 5
    stop_threshold: float = 0.5
    page_size: int = 4096
    max_resident_pages: int = 8
    rank_mode: str = "hop_order"


@dataclass
class EvalConfig:
    ks: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    target: str = "chain"


@dataclass
class Config:
    seed: int = 42
    artifacts_dir: str = "artifacts"
    data: DataConfig = field(default_factory=DataConfig)
    encoders: EncoderConfig = field(default_factory=EncoderConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        return _from_dict(cls, raw or {})

    @classmethod
    def load(cls, path: Optional[str] = None, overrides: Sequence[str] = ()) -> "Config":
        """Load YAML config (or defaults when *path* is None) and apply overrides."""
        raw: Dict[str, Any] = {}
        if path:
            p = Path(path)
            if not p.is_file():
                raise ConfigError(f"config file not found: {p}")
            with p.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                raise ConfigError("top-level config must be a mapping")
            raw = loaded
        cfg = cls.from_dict(raw)
        for ov in overrides:
            cfg.apply_override(ov)
        cfg.validate()
        return cfg

    def apply_override(self, expr: str) -> None:
        """Apply ``dotted.key=value``; values are parsed with YAML scalar rules."""
        if "=" not in expr:
            raise ConfigError(f"override must look like key=value, got {expr!r}")
        key, value = expr.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"empty override key in {expr!r}")
        target: Any = self
        for part in parts[:-1]:
            if not is_dataclass(target) or not hasattr(target, part):
                raise ConfigError(f"unknown config section {part!r} in {key!r}")
            target = getattr(target, part)
        leaf = parts[-1]
        if not is_dataclass(target) or leaf not in {f.name for f in fields(target)}:
            raise ConfigError(f"unknown config key {key!r}")
        parsed = yaml.safe_load(value) if value.strip() != "" else None
        setattr(target, leaf, _coerce(getattr(target, leaf), parsed, key))

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        d, e, s1, s2, inf, ev = self.data, self.encoders, self.stage1, self.stage2, self.inference, self.eval
        _check(isinstance(self.seed, int) and self.seed >= 0, "seed must be a non-negative int")
        _check(bool(d.domains), "data.domains must not be empty")
        for dom in d.domains:
            _check(dom in ALLOWED_DOMAINS, f"unknown domain {dom!r}; allowed: {ALLOWED_DOMAINS}")
        _check(d.train_source in ALLOWED_TRAIN_SOURCES, f"data.train_source must be one of {ALLOWED_TRAIN_SOURCES}")
        _check(len(d.benchmark_split) == 3 and abs(sum(d.benchmark_split) - 1.0) < 1e-6
               and all(0 < x < 1 for x in d.benchmark_split), "data.benchmark_split must be 3 fractions summing to 1")
        _check(0.0 <= d.val_fraction < 0.5, "data.val_fraction must be in [0, 0.5)")
        _check(d.max_train_samples is None or d.max_train_samples > 0, "data.max_train_samples must be > 0 or null")
        _check(d.max_eval_samples is None or d.max_eval_samples > 0, "data.max_eval_samples must be > 0 or null")
        _check(2 <= d.max_candidates <= 10000, "data.max_candidates must be in [2, 10000]")
        _check(_safe_name(d.hf_repo), "data.hf_repo has an unexpected format")
        _check(_safe_name(d.hf_revision), "data.hf_revision has an unexpected format")

        _check(e.backend in ALLOWED_BACKENDS, f"encoders.backend must be one of {ALLOWED_BACKENDS}")
        _check(e.text_pooling in ALLOWED_POOLING, f"encoders.text_pooling must be one of {ALLOWED_POOLING}")
        _check(8 <= e.text_max_length <= 4096, "encoders.text_max_length out of range")
        _check(e.batch_size > 0, "encoders.batch_size must be > 0")
        _check(e.hash_dim >= 16, "encoders.hash_dim must be >= 16")
        _check(e.device in ("auto", "cpu", "cuda", "mps") or e.device.startswith("cuda:"), "encoders.device invalid")

        _check(s1.proj_dim >= 8, "stage1.proj_dim must be >= 8")
        _check(0.0 <= s1.dropout < 1.0, "stage1.dropout must be in [0,1)")
        _check(s1.temperature > 0, "stage1.temperature must be > 0")
        _check(s1.hard_neg_upsample >= 1.0, "stage1.hard_neg_upsample must be >= 1")
        _check(s1.lr > 0 and s1.weight_decay >= 0, "stage1 lr/weight_decay invalid")
        _check(s1.epochs >= 0 and s1.batch_size > 0, "stage1 epochs/batch_size invalid")
        _check(0.0 <= s1.warmup_fraction < 1.0, "stage1.warmup_fraction must be in [0,1)")
        _check(s1.top_n >= 1, "stage1.top_n must be >= 1")

        _check(s2.d_model >= 8 and s2.d_model % s2.n_heads == 0, "stage2.d_model must be divisible by n_heads")
        _check(s2.n_layers >= 1, "stage2.n_layers must be >= 1")
        _check(0.0 <= s2.dropout < 1.0, "stage2.dropout must be in [0,1)")
        _check(1 <= s2.max_hops <= 5, "stage2.max_hops must be in [1, 5] (CRIT chains have <= 5 hops)")
        _check(s2.stop_loss_weight >= 0, "stage2.stop_loss_weight must be >= 0")
        _check(s2.lr > 0 and s2.weight_decay >= 0, "stage2 lr/weight_decay invalid")
        _check(s2.epochs >= 0 and s2.batch_size > 0, "stage2 epochs/batch_size invalid")
        _check(0.0 <= s2.warmup_fraction < 1.0, "stage2.warmup_fraction must be in [0,1)")
        _check(s2.early_stopping_patience >= 1, "stage2.early_stopping_patience must be >= 1")

        _check(inf.top_n >= inf.max_hops >= 1, "inference.top_n must be >= inference.max_hops >= 1")
        _check(inf.max_hops <= s2.max_hops, "inference.max_hops cannot exceed stage2.max_hops")
        _check(0.0 <= inf.stop_threshold <= 1.0, "inference.stop_threshold must be in [0,1]")
        _check(inf.page_size >= 16, "inference.page_size must be >= 16")
        _check(inf.max_resident_pages >= 1, "inference.max_resident_pages must be >= 1")
        _check(inf.rank_mode in ALLOWED_RANK_MODES, f"inference.rank_mode must be one of {ALLOWED_RANK_MODES}")

        _check(bool(ev.ks) and all(isinstance(k, int) and k >= 1 for k in ev.ks), "eval.ks must be positive ints")
        _check(ev.target in ALLOWED_EVAL_TARGETS, f"eval.target must be one of {ALLOWED_EVAL_TARGETS}")

    # ----------------------------------------------------------------- helpers
    @property
    def data_root(self) -> Path:
        return Path(self.data.root)


def default_config_path() -> Optional[str]:
    """Config path from ``CRIT_CONFIG`` env var or ``configs/default.yaml`` if present."""
    env = os.environ.get("CRIT_CONFIG")
    if env and Path(env).is_file():
        return env
    here = Path("configs/default.yaml")
    return str(here) if here.is_file() else None


# ---------------------------------------------------------------------- private
def _from_dict(cls: Any, raw: Dict[str, Any]) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"expected mapping for {cls.__name__}, got {type(raw).__name__}")
    kwargs: Dict[str, Any] = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in raw.items():
        if key not in known:
            raise ConfigError(f"unknown config key {key!r} for section {cls.__name__}")
        f = known[key]
        # Nested sections are declared with ``field(default_factory=<DataclassType>)``;
        # annotations are plain strings here (PEP 563), so inspect the factory instead.
        factory = f.default_factory
        if isinstance(factory, type) and is_dataclass(factory):
            kwargs[key] = _from_dict(factory, value or {})
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _coerce(current: Any, parsed: Any, key: str) -> Any:
    """Coerce an override to the type of the existing value (e.g. ``1e-4`` arrives as a string)."""
    if parsed is None or current is None or isinstance(parsed, (list, dict)):
        return parsed
    try:
        if isinstance(current, bool):
            if isinstance(parsed, bool):
                return parsed
            if isinstance(parsed, str) and parsed.lower() in ("true", "false", "yes", "no", "on", "off"):
                return parsed.lower() in ("true", "yes", "on")
            raise ConfigError(f"{key} expects a boolean")
        if isinstance(current, int) and not isinstance(parsed, bool):
            if isinstance(parsed, float) and parsed.is_integer():
                return int(parsed)
            if isinstance(parsed, int):
                return parsed
            if isinstance(parsed, str):
                return int(parsed)
        if isinstance(current, float):
            return float(parsed)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid value for {key}: {parsed!r}") from exc
    return parsed


def _safe_name(value: str) -> bool:
    if not isinstance(value, str) or not value or len(value) > 200:
        return False
    return all(ch.isalnum() or ch in "-_./" for ch in value) and ".." not in value

"""Synthetic CRIT-format corpus with planted multi-hop chains (offline smoke tests / CI).

Each record follows the benchmark schema (``images``, ``image_labels``, ``context``,
``question``, ``subgraph``, ``image_num_per_bin``, ``image_to_find``).  A chain of
2-4 bridging entities links the question to a paragraph that names the target
image; distractor paragraphs describe the other images with unrelated entities,
which makes them realistic *hard negatives*.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

_SYLLABLES = ["ka", "ro", "mi", "ten", "val", "or", "sha", "lin", "dor", "quen", "ta", "bri", "nex", "ul", "fer", "ios"]
_OBJECTS = ["frisbee", "lantern", "bicycle", "umbrella", "kettle", "scarf", "ladder", "violin", "helmet", "canoe",
            "tractor", "compass", "teapot", "surfboard", "backpack", "telescope"]
_COLORS = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple"]
_RELATIONS = [("mentored", "was mentored by"), ("founded", "was founded by"), ("advised", "is advised by"),
              ("sponsors", "is sponsored by"), ("commissioned", "was commissioned by"), ("trained", "was trained by")]
_ROLES = ["engineer", "artist", "chef", "scientist", "architect", "pilot", "gardener", "composer"]


def _name(rng: random.Random) -> str:
    return "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def _entity(rng: random.Random) -> str:
    return f"{rng.choice(_ROLES)} {_name(rng)} {_name(rng)}"


def _filler(rng: random.Random, k: int = 2) -> str:
    bits = []
    for _ in range(k):
        bits.append(f"{_entity(rng)} {rng.choice(_RELATIONS)[0]} {_entity(rng)} in {rng.randint(1890, 2024)}.")
    return " ".join(bits)


def make_record(rng: random.Random, idx: int, domain_prefix: str = "natural-image") -> Dict[str, Any]:
    n_img = rng.randint(3, 6)
    n_hops = rng.randint(2, 4)             # text hops; the final visual hop is added on top
    target_img = rng.randrange(n_img)
    objects = rng.sample(_OBJECTS, n_img)
    colors = [rng.choice(_COLORS) for _ in range(n_img)]

    # Bridging entity chain E_0 -> E_1 -> ... -> E_{n_hops-1} -> (object in target image)
    chain = [_entity(rng) for _ in range(n_hops)]
    rels = [rng.choice(_RELATIONS) for _ in range(n_hops - 1)]
    paragraphs: List[str] = []
    subgraph: List[Dict[str, Any]] = []
    # one descriptive paragraph per image: identical templates, only the designer entity differs,
    # so the target can only be found by following the entity chain (no phrasing shortcut).
    for k in range(n_img):
        designer = chain[-1] if k == target_img else _entity(rng)
        sent = (f"The {colors[k]} {objects[k]} shown in image {k + 1} was designed by {designer}. "
                f"{_filler(rng, 1)} As seen in image {k + 1}, the {objects[k]} rests near a {rng.choice(_OBJECTS)}.")
        paragraphs.append(sent)
    # bridging paragraphs (one per text hop except the last, which lives in the target paragraph)
    hop_paras: List[int] = []
    for h in range(n_hops - 1):
        verb, passive = rels[h]
        para = f"{chain[h]} {verb} {chain[h + 1]}. {_filler(rng, 2)}"
        paragraphs.append(para)
        hop_paras.append(len(paragraphs) - 1)
        subgraph.append({"subject": chain[h], "relation": verb, "object": chain[h + 1], "image": "nan"})
    subgraph.append({"subject": chain[-1], "relation": "designed", "object": f"{objects[target_img]} (Image {target_img + 1})",
                     "image": f"image {target_img + 1}"})
    # a few pure distractor paragraphs
    for _ in range(rng.randint(1, 3)):
        paragraphs.append(_filler(rng, 3))
    # shuffle paragraph order but keep track of nothing else (grounding relies on content, not position)
    order = list(range(len(paragraphs)))
    rng.shuffle(order)
    paragraphs = [paragraphs[i] for i in order]

    question = f"What is the color of the object in the image that was designed by the person connected to {chain[0]}?"
    n_bins = len(paragraphs) + 1
    bins = [0] * n_bins
    for _ in range(n_img):
        bins[rng.randrange(n_bins)] += 1
    return {
        "id": f"{domain_prefix}-{idx:05d}",
        "graph_id": f"graph_{idx}",
        "images": [f"synthetic/images/{idx:05d}_{k + 1}.jpg" for k in range(n_img)],
        "image_labels": [f"Image {k + 1}" for k in range(n_img)],
        "context": paragraphs,
        "question": question,
        "answer": f"{colors[target_img]} (Image {target_img + 1})",
        "subgraph": subgraph,
        "interleave_type": "interleaved_random",
        "image_num_per_bin": bins,
        "image_to_find": [f"Image {target_img + 1}"],
    }


def generate(n: int, seed: int = 0) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    return [make_record(rng, i) for i in range(n)]


def write_synthetic(path: Path, n: int, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(generate(n, seed), fh, ensure_ascii=False, indent=1)
    return path

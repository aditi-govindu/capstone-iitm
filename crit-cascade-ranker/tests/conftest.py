from __future__ import annotations

import json
from pathlib import Path

import pytest

VIDEO_RECORD = {
    "id": "video-00001",
    "video_id": "v_abc",
    "images": [f"video_frames/v_abc/frame_00{k}.png" for k in range(1, 6)],
    "image_labels": [f"Image {k}" for k in range(1, 6)],
    "context": (
        "Step into the Island Culinary Challenge, broadcast from the television production stage (Image). "
        "The title screen (Image) was designed by artist Lena Marrow of PrimeFrame Studios.\n\n"
        "The chef (Image), a living embodiment of tradition (culinary lineage), moves with grace.\n\n"
        "The stir fry (Image) is a dish born from the ancient cuisine tradition (Han Dynasty Wok Techniques), "
        "which influences the very core of modern culinary lineage.\n\n"
        "Behind the scenes, the HarvestGate Processing Hub processes ingredients from Greenhollow Organic Holdings."
    ),
    "question": "What item is being cut by the person who symbolizes a tradition influenced by a culinary practice from a dish in the image?",
    "answer": "herb",
    "subgraph": [
        {"subject": "stir fry", "object": "cuisine tradition (Han Dynasty Wok Techniques)", "relation": "originated from", "image": "nan"},
        {"subject": "cuisine tradition (Han Dynasty Wok Techniques)", "object": "tradition (culinary lineage)", "relation": "influences", "image": "nan"},
        {"subject": "tradition (culinary lineage)", "object": "chef", "relation": "chef is a symbol of tradition (culinary lineage)", "image": "nan"},
        {"subject": "chef", "object": "food", "relation": "cuts food", "image": "image 3"},
    ],
    "interleave_type": "in_the_front",
    "image_num_per_bin": [5, 0, 0, 0, 0],
    "image_to_find": ["image 5", "image 3"],
}

NATURAL_RECORD = {
    "id": "natural-image-00002",
    "graph_id": "graph_42",
    "images": ["gqa/images/1.jpg", "gqa/images/2.jpg", "gqa/images/3.jpg"],
    "image_labels": ["Image 1", "Image 2", "Image 3"],
    "context": [
        "A figure stands on grass, as seen in image 1. His frisbee, the one in image 1, was invented by engineer Elmer Brandon, "
        "who works for the municipality (City of Westbridge Utilities Department).",
        "Beneath the winter sky, the street light visible in image 2 is maintained by the municipality (City of Westbridge Utilities Department). "
        "Next to it a bare tree, shown in image 2, leans toward the park.",
        "In image 3 a couple laughs near a building while a dog sleeps on the porch, unrelated to any tournament.",
    ],
    "question": "What bare object is to the right of a structure maintained by the municipality where the engineer who invented the white object works?",
    "answer": "tree (Image 2)",
    "subgraph": [
        {"subject": ["white", "shorts"], "relation": "frisbee (Image 1) is white. frisbee (Image 1) to the right of shorts.", "object": "frisbee (Image 1)"},
        {"subject": "frisbee", "relation": "invented by", "object": "engineer (Elmer Brandon)"},
        {"subject": "engineer (Elmer Brandon)", "relation": "works for", "object": "municipality (City of Westbridge Utilities Department)"},
        {"subject": "municipality (City of Westbridge Utilities Department)", "relation": "street light maintained by municipality", "object": "street light"},
        {"subject": ["bare", "street light"], "relation": "tree (Image 2) is bare. tree (Image 2) to the right of street light.", "object": "tree (Image 2)"},
    ],
    "interleave_type": "interleaved_corresponding",
    "image_num_per_bin": [1, 1, 1, 0],
    "image_to_find": ["Image 2", "Image 1"],
}

SCI_RECORD = {
    "id": "scientific-paper-00003",
    "paper_id": "2312.00001v1",
    "images": ["SPIQA_train_val_Images/2312.00001v1/Figure1-1.png", "SPIQA_train_val_Images/2312.00001v1/Figure5-1.png",
               "SPIQA_train_val_Images/2312.00001v1/Table1-1.png"],
    "image_labels": ["Figure1", "Figure5", "Table1"],
    "context": [
        "{",
        "We reconstruct the output of LMD when SVHN is the in-distribution dataset; LMD outputs the highest abnormality score on original SVHN images (Figure 5).",
        "The ensemble size hyperparameter is set to n=40 for the SVHN experiment and n=100 for the CIFAR-100 experiment.",
        "The baseline EDM model is trained for 390k iterations on the CIFAR-100 dataset, see Table 1.",
    ],
    "question": "Which model is trained for 390k iterations using the hyperparameter setting first tested on the dataset where LMD outputs the highest abnormality score?",
    "answer": "EDM model",
    "subgraph": [
        {"subject": "LMD", "relation": "LMD outputs the highest abnormality score on original SVHN images", "object": "SVHN", "figure": "Figure5"},
        {"subject": "ensemble size hyperparameter", "relation": "The ensemble size hyperparameter is set to n=40 for the SVHN experiment.", "object": "SVHN", "figure": "nan"},
        {"subject": "EDM model", "relation": "The baseline EDM model is trained for 390k iterations on the CIFAR-100 dataset.", "object": "CIFAR-100", "figure": "nan"},
    ],
    "interleave_type": "interleaved_random",
    "image_num_per_bin": [2, 0, 1, 0, 0],
    "image_to_find": ["Figure5"],
}

TRAIN_RECORD = {
    "id": "v_train01",
    "conversations": [
        {"from": "human", "value": (
            "<image><image><image>As seen in the image, the young woman stands at the center of the room. "
            "She was trained at the Central Academy of Contemporary Movement.\n\n"
            "The room, visible in the image, belongs to the Havelock family, founded in 1924.\n\n"
            "Based on the provided images and text context, answer the question step by step. After explaining your reasoning, "
            "output the final answer in the format 'Final Answer: <your answer>' where <your answer> is a single word or phrase.\n"
            "Question: What action is performed by the individual trained at the institution in the image?")},
        {"from": "gpt", "value": (
            "The question asks about the action performed by the individual trained at the institution.  \n"
            "From the text context, the institution is the Central Academy of Contemporary Movement, and a young woman was trained there.  \n"
            "From image 3, I can see the young woman is depicted in the act of dancing around the room.  \n"
            "Therefore, the action is continues dancing around room.\nFinal Answer: Continues dancing around room")},
        {"from": "human", "value": "Which family owns the room shown in the image?"},
        {"from": "gpt", "value": (
            "From the text context, the room belongs to the Havelock family founded in 1924.  \n"
            "From image 2, I observe the room with its worn wooden counter.  \nFinal Answer: Havelock family")},
    ],
    "image": [f"ActivityNet-Captions/video_frames/v_train01/frame_00{k}.png" for k in range(1, 4)],
}


@pytest.fixture
def records():
    return {"video": VIDEO_RECORD, "natural_image": NATURAL_RECORD, "scientific_paper": SCI_RECORD, "train": TRAIN_RECORD}


@pytest.fixture
def hash_bank(tmp_path: Path):
    from crit_ranker.data.features import FeatureBank
    from crit_ranker.encoders.frozen import HashImageEncoder, HashTextEncoder

    return FeatureBank(tmp_path / "store", HashTextEncoder(64), HashImageEncoder(48), page_size=32, max_resident_pages=2)


@pytest.fixture
def synthetic_samples():
    from crit_ranker.data.crit_loader import parse_benchmark_record
    from crit_ranker.data.synthetic import generate

    out = []
    for rec in generate(60, seed=7):
        s = parse_benchmark_record("natural_image", rec, max_hops=5, max_candidates=256)
        assert s is not None and s.gold_chain
        out.append(s)
    return out

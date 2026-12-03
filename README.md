# CRIT Cascade Ranker

A dual-cascade, multimodal, **hop-aware** ranking pipeline for the
[KU-MIIL/CRIT](https://huggingface.co/datasets/KU-MIIL/CRIT) benchmark.

Given a question `q` and a candidate pool `C = {c_1 … c_n}` of multimodal
evidence items (context paragraphs, images, video frames, paper figures), the
system ranks the candidates so that the evidence needed to answer `q` is at the
top — following the *chain of evidence* across modalities instead of scoring
each candidate in isolation.

```
q ──► Stage 1: frozen encoders + trainable heads ──► cosine top-N ──► Stage 2: hop-aware graph reranker
                                                                      E_0 = {}  →  E_1  →  …  →  E_5 / STOP
                                                                      ranked list (hop order = 1 / distance)
```

| Stage | What it does | Training signal |
|---|---|---|
| **1 – dense bi-encoder** | Frozen text encoder (MiniLM) + frozen CLIP image tower; trainable projection heads with a gated text/image fusion; `s1(q,c) = cos(z_q, z_c)`; keeps the top-N | InfoNCE with *hard* negatives (same document, off-chain — up-sampled by `k`) and *in-batch* negatives |
| **2 – cross-hop reranker** | Transformer cross-encoder over `[q(+hop t), Aggregate(E_t), c_i, e ∈ E_t]`; `Aggregate` = permutation-invariant attention pooling; per-candidate **graph features** (lexical / image-reference / adjacency edges to `E_t`); learned `STOP` action | Cross-entropy on the next golden hop at every step (teacher forcing), early stopping on validation nDCG@5 |

Everything runs inside Docker; no GPU is required (a CUDA image is one build-arg away).

---

## 1. Quick start (Docker)

```bash
docker compose build                     # CPU image
docker compose run --rm ranker smoke     # offline self-test on synthetic data (~1-2 min)
```

Real data (the video domain is the smallest: 1.8 MB benchmark + 42 MB train file):

```bash
# 1) download CRIT JSON files (add --with-images to also fetch the 7.7 GB ActivityNet frames)
docker compose run --rm ranker download --domains video

# 2) parse -> grounded samples   (official protocol: train files -> train/val, benchmark -> test)
docker compose run --rm ranker prepare --domains video

# 3) encode with the frozen encoders (cached in the paged feature store)
docker compose run --rm ranker encode

# 4) train both stages
docker compose run --rm ranker train-stage1
docker compose run --rm ranker train-stage2

# 5) evaluate on the benchmark split
docker compose run --rm ranker evaluate --target chain      # all golden-subgraph nodes are relevant
docker compose run --rm ranker evaluate --target images     # only `image_to_find` is relevant

# 6) rank unseen queries (CRIT benchmark schema without gold fields)
docker compose run --rm ranker rank --queries data/queries.json --out artifacts/rankings.json \
    --domain video --max-hops 5 --stop-threshold 0.6
```

> **Quick experiments without the large train files:** `prepare --train-source benchmark`
> performs a *group-aware* 70/10/20 split of the benchmark files (all queries of one
> graph / video / paper stay in one split). This is **not** the official protocol, and
> `evaluate` enforces a leakage guard: it refuses to score any group that appears in the
> checkpoints' training groups unless `--allow-overlap` is given.

GPU: `docker compose --profile gpu build && docker compose --profile gpu run --rm ranker-gpu train-stage2`.

## 2. Local installation (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # add --extra-index-url https://download.pytorch.org/whl/cpu for CPU wheels
pytest                             # offline test-suite
crit-ranker smoke                  # offline end-to-end self-test
```

## 3. Data layout

```
data/
├── natural_image_benchmark_total_for_eval_refined.json
├── video_benchmark_total_for_eval_refined.json
├── scientific_paper_benchmark_total_for_eval_refined.json
├── gqa_train_final_data_cot.json              (official train, 682 MB)
├── video_train_final_data_cot.json            (official train,  42 MB)
├── scientific_paper_train_final_data_cot.json (official train, 781 MB)
├── gqa/images/*.jpg                           (optional: official GQA download)
├── ActivityNet-Captions/video_frames/<video_id>/frame_XXX.png   (optional: activitynet.zip)
└── spiqa/SPIQA_train_val_Images/…             (optional: google/spiqa)
```

Image pixels are optional. Every image candidate also carries a **textual proxy**
(its label plus the context sentences that reference it, e.g. *"… as seen in image 3"*);
when a file is missing the CLIP branch is gated off and the proxy is used.

## 4. How the pieces map to the specification

* **Candidate pool** — paragraphs + images, interleaved via `image_num_per_bin`
  (`crit_ranker/data/crit_loader.py`).
* **Golden subgraph** — benchmark `subgraph` hops are grounded to paragraphs
  (IDF-weighted coverage) and images (`image`/`figure` fields or `(Image N)` mentions);
  train CoT traces (`From the text context…`, `From image 3…`) are parsed the same way
  (`crit_ranker/data/chain_grounding.py`). Chains are de-duplicated and capped at 5 hops.
* **Stage 1** — `crit_ranker/models/biencoder.py`: cosine similarity, InfoNCE with temperature τ,
  hard negatives up-sampled by adding `log k` to their logits (≡ repeating them `k` times).
* **Stage 2** — `crit_ranker/models/reranker.py`: `s2_t(c_i | q, E_t) = f(z_q, Aggregate(E_t); c_i)`,
  greedy `c_{t+1} = argmax`, `E_{t+1} = E_t ∪ {c_{t+1}}`, ≤ 5 hops or `P(STOP) > threshold`.
  Graph features come from `crit_ranker/data/graph.py`.
* **Training** — AdamW (`2e-5` heads / `1e-4` reranker), weight decay `0.01`, 5 % linear warm-up +
  cosine decay, batch 64, 15 epochs with early stopping on validation nDCG@5; encoders frozen.
* **Inference** — `crit_ranker/retrieval/pipeline.py` + `crit_ranker/encoders/store.py`: features are
  cached in memory-mapped pages with an LRU of resident pages (OS-paging analogy) so large pools
  never exhaust RAM; the final list places hop-selected candidates first with score `1/hop`.
* **Metrics** — MRR, nDCG@k, P@k, R@k, Hit@k overall and broken down by domain and by
  reasoning depth (`depth=k`), for the cascade *and* for stage 1 alone (`crit_ranker/eval`).

## 5. Configuration

All hyper-parameters live in `configs/default.yaml`; override any of them on the command line:

```bash
crit-ranker --set stage1.top_n=30 --set stage2.n_layers=3 --set encoders.device=cuda train-stage2
```

Notable knobs: `stage1.hard_neg_upsample` (k), `stage1.temperature` (τ), `stage2.max_hops`,
`inference.stop_threshold`, `inference.rank_mode` (`hop_order` | `score`), `eval.target`
(`chain` | `images`), `data.train_source` (`official` | `benchmark`).

## 6. Output of `rank`

```json
{
  "id": "video-05756",
  "hops": [{"hop": 1, "cid": "txt:4", "prob": 0.71, "stop_prob": 0.02}, {"hop": 2, "cid": "img:2", "prob": 0.64, "stop_prob": 0.11}],
  "stopped_early": true,
  "ranking": [{"rank": 1, "cid": "txt:4", "modality": "text", "score": 1.0, "hop": 1, "preview": "…"}, …]
}
```

## 7. Security notes

* Dataset / query supplied file paths are resolved strictly inside the data root
  (`resolve_under_root`), archives are extracted with zip-slip / zip-bomb guards.
* Only JSON, `yaml.safe_load`, `np.load(allow_pickle=False)` and `torch.load(weights_only=True)`
  are used for deserialisation.
* No secrets in code or image; an optional `HF_TOKEN` is read from the environment only.
* The container runs as an unprivileged user, has no network listeners, and compose applies
  `no-new-privileges`, memory and PID limits.
* Query files are schema-validated and size-bounded before processing.

## License

MIT (the CRIT dataset itself is distributed under its own MIT license by KU-MIIL).

# CRIT Cascade Ranker — Implementation Plan

Dual-cascade, multimodal, hop-aware ranking pipeline for the
[KU-MIIL/CRIT](https://huggingface.co/datasets/KU-MIIL/CRIT) benchmark, packaged
to run inside Docker.

## Dataset facts that drive the design

| Field | Benchmark JSON | Train JSON (CoT) |
|---|---|---|
| Query `q` | `question` | `Question: …` tail of the first human turn / later human turns |
| Candidate pool `C` | `images` + `context` paragraphs (interleaved by `image_num_per_bin`) | `<image>` tokens + paragraphs of the first human turn |
| Golden subgraph | `subgraph` (≤5 hops, `image`/`figure`/`(Image N)` marks image hops) | parsed from GPT CoT: `From the text context…`, `From image N…` |
| Targets | `image_to_find` | last image hop(s) of the CoT |
| Domains | natural_image (GQA), video (ActivityNet frames), scientific_paper (SPIQA) | same |

> [!NOTE]
> Video `context` is a single string (split on blank lines); natural/sci `context` is a list.
> Image pixels are optional downloads (GQA / SPIQA / 7.7 GB `activitynet.zip`). Every image
> candidate therefore also gets a **textual proxy** (its label + the sentences that reference it),
> so the pipeline degrades gracefully when pixels are missing.

## Architecture

```mermaid
flowchart LR
  Q[question q] --> TE[Frozen text encoder]
  C[(Candidate pool C)] --> TE
  C --> IE[Frozen CLIP image encoder]
  TE --> FB[(Paged feature store\nmemmap pages + LRU)]
  IE --> FB
  FB --> S1[Stage 1\nBi-encoder heads\ncosine top-N]
  S1 --> S2[Stage 2\nHop-aware graph reranker\nE0={} … E5]
  S2 --> R[Ranked list\nhop order = 1/distance]
```

### Stage 1 — dense bi-encoder (`crit_ranker/models/biencoder.py`)
- Frozen `all-MiniLM-L6-v2` (text) + frozen `clip-vit-base-patch32` (image); trainable
  projection heads + gated text/image fusion for image candidates; cosine `s1(q, c)`.
- InfoNCE loss, multi-positive, temperature τ; **hard negatives** = same-document
  non-chain candidates, **in-batch negatives** = other samples' candidates; hard negatives
  up-sampled by adding `log(k)` to their logits (≡ replicating them `k` times).
- AdamW lr `2e-5`, wd `0.01`, 5 % linear warm-up + cosine decay, batch 64.

### Stage 2 — cross-hop multimodal reranker (`crit_ranker/models/reranker.py`)
- Evidence set `E_t`; `Aggregate` = permutation-invariant attention pooling (PMA);
  cross-encoder = transformer over `[q, Aggregate(E_t), c_i, e∈E_t]` tokens + hop embedding.
- **Graph awareness**: per-sample evidence graph (lexical TF-IDF edges, image-reference
  edges, adjacency) → per-candidate hop features (max/mean edge weight to `E_t`, …).
- Learned `STOP` action gives a calibrated stopping threshold (user-set at runtime).
- Teacher-forced CE on the next gold hop at every step; AdamW lr `1e-4`, wd `0.01`,
  5 % warm-up + cosine, batch 64, 15 epochs, early stopping on val nDCG@5.

### Inference (`crit_ranker/retrieval/pipeline.py`)
- Frozen features cached in a **paged vector store** (`np.memmap` pages, LRU of resident
  pages — OS-paging analogy) to avoid OOM; stage 1 picks top-N; stage 2 greedily selects
  ≤5 hops or until `p(STOP) > threshold`; final list = hops in order (score `1/hop`) then the
  remaining candidates by last-step score.
- Leakage guard: checkpoints record training `group_id`s; `evaluate` fails closed if any
  test group was seen in training.

## Proposed file layout (`~/.gemini/jetski/scratch/crit-cascade-ranker`)

```
Dockerfile · docker-compose.yml · Makefile · pyproject.toml · requirements.txt · README.md
configs/default.yaml
crit_ranker/
  config.py  utils.py  cli.py
  data/{schema,text_utils,chain_grounding,crit_loader,graph,features,synthetic,download}.py
  encoders/{frozen,store}.py
  models/{biencoder,reranker}.py
  training/{schedulers,train_stage1,train_stage2}.py
  retrieval/pipeline.py
  eval/{metrics,evaluate}.py
tests/…  (offline, deterministic "hash" encoders — no network needed)
```

CLI: `crit-ranker download | prepare | encode | train-stage1 | train-stage2 | evaluate | rank | smoke`.

## Verification Plan

### Functional
- `pytest` (offline): metrics against hand-computed values, chain grounding on fixtures in
  the exact CRIT formats, graph features, model shapes, InfoNCE/CE overfit checks, paged
  store round-trip + eviction, path-traversal guard, end-to-end smoke on synthetic data.
- `crit-ranker smoke`: synthetic CRIT-format corpus → train both stages → evaluate; metrics
  must beat the random/stage-1 baselines.
- If network allows: real run on the video benchmark (1.8 MB JSON) with real encoders.

### Automated Security Check
- **Security Scanner**: the SecureCoder extension is not running in this session
  (`~/.securecoder/api.json` absent, `SECURECODER_API_PORT` unset) — per the skill, the
  scanner and the dependency scanner are skipped; this is recorded in the walkthrough.
- **Security Audit** (manual, documented in `walkthrough.md`):
  - Path traversal: all dataset-supplied image paths resolved under the data root with a
    strict boundary check; zip extraction guarded against zip-slip / zip bombs.
  - Deserialization: JSON + `yaml.safe_load` only; `torch.load(weights_only=True)`;
    `np.load(allow_pickle=False)`.
  - Secrets: none in code; HF token only from the environment, never logged.
  - Resource limits: bounded candidate pool size, bounded page cache, bounded extraction size.
  - Container: pinned slim base image, non-root user, no network listeners.
  - Input validation: config ranges and `rank` query schema validated; fail closed.

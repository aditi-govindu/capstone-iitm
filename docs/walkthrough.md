# CRIT Cascade Ranker — Walkthrough

Project directory: [crit-cascade-ranker](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker)
(≈ 4.1 k lines of Python across 33 files; 29 offline tests; Docker-first).

> [!TIP]
> Open the folder as your workspace to get code navigation:
> `/Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker`

## 1. What was built

```mermaid
flowchart LR
  subgraph Data
    A[CRIT JSON\nbenchmark + train CoT] --> B[crit_loader\ninterleave images & paragraphs\ntextual proxies for images]
    B --> C[chain_grounding\nsubgraph / CoT → golden chain]
  end
  C --> D[FeatureBank\nfrozen MiniLM + CLIP\npaged memmap store]
  D --> E[Stage 1\nBiEncoderHeads\ncosine · InfoNCE\nhard-neg ×k + in-batch]
  E -->|top-N| F[Stage 2\nHopAwareReranker\nq, Aggregate(E_t), c_i\ngraph feats · STOP]
  F --> G[Ranked list\nhops first, score 1/hop]
```

| Spec requirement | Where it lives |
|---|---|
| Candidate pool `C` from text + image/video/figure items | [crit_loader.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/data/crit_loader.py) (`build_candidates`, `image_text_proxy`) |
| Golden subgraph (train CoT + benchmark `subgraph`) | [chain_grounding.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/data/chain_grounding.py) |
| Stage 1 cosine `s1(q,c)`, top-N, InfoNCE with τ, hard negatives up-sampled | [biencoder.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/models/biencoder.py) (`info_nce_loss`: `log k` logit shift ≡ replicating each hard negative `k` times — verified by a test) |
| Stage 2 `s2_t(c_i | q, E_t) = f(z_q, Aggregate(E_t); c_i)`, PMA aggregator, greedy `argmax`, ≤ 5 hops, STOP threshold | [reranker.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/models/reranker.py), [pipeline.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/retrieval/pipeline.py) |
| Graph-aware connected sub-graph (lexical / image-reference / adjacency edges to `E_t`) | [graph.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/data/graph.py) |
| Next-hop cross-entropy at every CoT step; AdamW 2e-5 / 1e-4, wd 0.01, 5 % warm-up + cosine, batch 64, 15 epochs, early stop on val nDCG@5, frozen encoders | [train_stage1.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/training/train_stage1.py), [train_stage2.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/training/train_stage2.py), [default.yaml](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/configs/default.yaml) |
| Encode + cache pools, OS-paging-style vector store to avoid OOM | [store.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/encoders/store.py), [features.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/data/features.py) |
| Final list: hop-selected candidates ranked by inverse hop distance | `CascadeRanker._finalize` in [pipeline.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/retrieval/pipeline.py) |
| MRR / nDCG / P@k / R@k, breakdown by reasoning depth & domain | [metrics.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/eval/metrics.py), [evaluate.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/eval/evaluate.py) |
| Train/test independence | checkpoints store training `group_id`s; `evaluate` fails closed on overlap ([cli.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/cli.py)) |
| Docker execution | [Dockerfile](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/Dockerfile), [docker-compose.yml](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/docker-compose.yml), [Makefile](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/Makefile) |

Design decisions worth knowing:

* **Dataset reality check.** The benchmark records carry an explicit `subgraph` (≤ 5 hops with `image` / `figure` / `(Image N)` markers) and `image_to_find`; the train files carry CoT text (`From the text context…`, `From image 3…`). Both are grounded to candidate ids with the same IDF-weighted coverage matcher, so Stage 1 positives and Stage 2 next-hop targets come from one consistent chain representation.
* **Textual proxies for images.** Every image candidate gets *label + sentences that reference it*; the CLIP branch is gated in only when pixels exist. The pipeline therefore runs without the 7.7 GB / GQA / SPIQA image downloads and improves when they are added.
* **Stage 1 starts at the zero-shot operating point.** Heads are `W x + MLP(x)` with a shared orthogonal `W` and a zero-initialised MLP, so the spec's small lr (2e-5) can only improve on the frozen encoder instead of destroying it.
* **Calibrated stopping.** A learned virtual `STOP` candidate is trained as the target after the last gold hop; `--stop-threshold` and `--max-hops` are runtime knobs of `rank` / `evaluate`.
* **MPS is opt-in.** Apple's MPS backend asserts inside masked multi-head attention; `auto` resolves to CUDA/CPU (use `--set encoders.device=mps` for the fast frozen `encode` step only).

## 2. Verification

### 2.1 Offline test-suite (no network, deterministic hash encoders)

`pytest` → **29 passed in ~3 s** ([tests/](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/tests)):
metrics vs hand-computed values · grounding on fixtures in the exact video / natural-image / scientific-paper / train-CoT formats · interleaving via `image_num_per_bin` · group-disjoint splits · graph features · InfoNCE up-sampling ≡ replication · multi-positive + duplicate masking · fusion gate · toy over-fit · reranker STOP column, masking and evidence-permutation invariance · `weights_only` checkpoints · warm-up/cosine schedule · paged store round-trip, LRU bound, re-open/append · path-traversal, zip-slip, config and query validation · end-to-end training + ranking invariants · CLI `smoke` and `rank`.

### 2.2 Synthetic smoke (`crit-ranker smoke`, planted 2–4-hop entity chains, 400 queries)

| nDCG@5 | zero-shot frozen cosine | Stage 1 | **Cascade** |
|---|---|---|---|
| test split | 0.53 | 0.67 | **0.83** |

Stage 2 reaches 0.92 next-hop accuracy in 6 epochs; the gain over Stage 1 is largest on 3–4-hop chains.

### 2.3 Real CRIT data — video domain, official protocol

`download --domains video` → `prepare` → `encode` (MiniLM + CLIP, 81 k texts cached in 20 memmap pages) → `train-stage1` (6 ep.) → `train-stage2` (6 ep.) → `evaluate`, all on CPU.

* Train: **15 141** (question, chain) samples from 7 608 videos (CoT parsed; 98 % of chains contain a visual node); val 850; **test = 366 official benchmark queries**.
* Leakage guard: train video ids ∩ benchmark video ids = ∅ (evaluation proceeded without `--allow-overlap`).
* Stage 1 val nDCG@5 0.670 → 0.688; Stage 2 val cascade nDCG@5 0.763 → **0.789**.

Held-out benchmark, `--target chain` (all golden-subgraph nodes relevant):

| | MRR | nDCG@5 | P@1 | P@5 | R@5 |
|---|---|---|---|---|---|
| Stage 1 only | 0.787 | 0.609 | 0.656 | 0.355 | 0.656 |
| **Cascade** | **0.839** | **0.707** | **0.746** | **0.413** | **0.764** |

By reasoning depth (cascade nDCG@5): depth 2 = 0.729 · depth 3 = 0.706 · depth 4 = 0.742 · depth 5 = 0.602 — the cascade beats Stage 1 at every depth (Stage 1: 0.650 / 0.565 / 0.674 / 0.594).

`--target images` (official `image_to_find`, ranking restricted to visual candidates): cascade MRR 0.577 / nDCG@5 0.645 vs Stage 1 0.582 / 0.648. Without the ActivityNet frames the five frames of a video are indistinguishable (their proxies are just `"Image k."`), so neither stage can separate them yet; this is precisely the signal the CLIP branch adds once frames are present.

Stop-threshold sweep (chain nDCG@5): 0.3 → 0.709, 0.5 → 0.707, 0.7 → 0.707, 0.9 → 0.705 — stable.

Example trace (`video-05756`, *"What item is being cut by the person who symbolizes a tradition influenced by a culinary practice from a dish in the image?"*): hop 1 = the *stir-fry* paragraph, hop 2 = the *chef / culinary-lineage* paragraph, then frames — the same path as the dataset's golden subgraph.

> [!NOTE]
> These numbers come from a short CPU run (6 + 6 epochs, no images). The defaults in
> `configs/default.yaml` (10 + 15 epochs, early stopping) and the image downloads are expected to
> raise them further; a GPU makes the full three-domain run practical.

## 3. Security review

The SecureCoder extension was not running in this session (`~/.securecoder/api.json` absent,
`SECURECODER_API_PORT` unset), so — as its skills instruct — the automated scanner and dependency
scanner were skipped. A manual review was performed instead:

| Area | Control |
|---|---|
| Untrusted file paths (dataset / query JSON) | `resolve_under_root` rejects absolute paths, `..`, backslashes, NUL and sibling-prefix escapes; applied before every image open ([utils.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/utils.py)) |
| Archive extraction | zip-slip, symlink members, member-count and 60 GiB uncompressed caps ([download.py](file:///Users/aditigovindu/.gemini/jetski/scratch/crit-cascade-ranker/crit_ranker/data/download.py)) |
| Deserialisation | JSON / `yaml.safe_load` / `np.load(allow_pickle=False)` / `torch.load(weights_only=True)` only |
| Secrets | none in code or image; optional `HF_TOKEN` read from the environment by `huggingface_hub`, never logged |
| Input validation | config ranges validated (fail closed); `rank` query files schema- and size-checked (200 MB file, 4 k-char question, 2 M-char context, `max_candidates`) |
| Resource bounds | paged feature store LRU, bounded graph/feature caches, candidate-pool cap, compose `mem_limit` / `pids_limit` |
| Container | pinned `python:3.11-slim-bookworm`, non-root uid 10001, `tini`, `no-new-privileges`, no network listeners, read-only config mount |
| Error handling | user-facing messages are generic; stack traces only at debug level |
| Images | Pillow decompression-bomb guard left enabled; unreadable files degrade to text proxies |

Open items (documented, not blocking):
* `data.hf_revision` defaults to `main`; pin a commit hash for byte-reproducible downloads.
* Dependency versions are ranges in `requirements.txt`; generate a lock file for production builds.

## 4. How to run (Docker)

```bash
docker compose build
docker compose run --rm ranker smoke                       # offline self-test
docker compose run --rm ranker download --domains video    # add --with-images for the frames
docker compose run --rm ranker prepare  --domains video
docker compose run --rm ranker encode
docker compose run --rm ranker train-stage1
docker compose run --rm ranker train-stage2
docker compose run --rm ranker evaluate --target chain
docker compose run --rm ranker rank --queries data/queries.json --out artifacts/rankings.json \
       --domain video --max-hops 5 --stop-threshold 0.5
```

All three domains: `--domains video natural_image scientific_paper` (the GQA and SPIQA train files are
0.7–0.8 GB each; they are streamed with `ijson`).

## 5. Known limitations / next steps

* Images are optional downloads; the scientific-paper benchmark context is sometimes only a
  snippet of the paper, so some text hops are ungroundable there (chains then reduce to the figure).
* Stage 1 at the spec's lr 2e-5 improves slowly; `--set stage1.lr=1e-3` is a reasonable experiment.
* Possible extensions: beam search over hops instead of greedy, listwise (nDCG) loss on the final
  list, and fine-tuning the encoders when compute allows.

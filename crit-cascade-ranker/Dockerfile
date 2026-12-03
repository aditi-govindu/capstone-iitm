# syntax=docker/dockerfile:1.7
#
# CRIT Cascade Ranker — reproducible runtime image.
#
#   CPU (default):  docker build -t crit-ranker .
#   CUDA 12.1:      docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 -t crit-ranker:cuda .
#
# The image runs as an unprivileged user, has no network listeners, and keeps
# data / artifacts / HF cache on mounted volumes (see docker-compose.yml).

ARG PYTHON_IMAGE=python:3.11-slim-bookworm
FROM ${PYTHON_IMAGE} AS base

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/crit/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4

# Minimal OS deps (libgomp for torch CPU kernels, tini as PID 1).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Unprivileged runtime user.
RUN groupadd --gid 10001 crit && useradd --uid 10001 --gid crit --create-home --shell /usr/sbin/nologin crit

WORKDIR /app

# Install dependencies first for better layer caching (torch from the chosen wheel index).
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --index-url ${TORCH_INDEX_URL} "torch>=2.2" \
    && pip install -r requirements.txt

# Copy the project and install it.
COPY pyproject.toml README.md ./
COPY configs ./configs
COPY crit_ranker ./crit_ranker
COPY tests ./tests
RUN pip install --no-deps -e . \
    && mkdir -p /app/data /app/artifacts /home/crit/.cache/huggingface \
    && chown -R crit:crit /app /home/crit

USER crit

VOLUME ["/app/data", "/app/artifacts", "/home/crit/.cache/huggingface"]

# Offline, deterministic end-to-end self-test (no model downloads needed):
#   docker compose run --rm ranker smoke

ENTRYPOINT ["/usr/bin/tini", "--", "crit-ranker"]
CMD ["--help"]

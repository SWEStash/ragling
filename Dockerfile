# ── Stage 1: install deps ─────────────────────────────────────────────────
# The digest of the index, which has every platform, and not that of one of them.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /uvx /bin/

WORKDIR /app

ENV UV_LINK_MODE=copy
ENV UV_COMPILE_BYTECODE=1
# The default, 60 seconds, is too short on a slow or busy computer.
ENV UV_COMPILE_BYTECODE_TIMEOUT=600

# Provider packages to include, e.g. --build-arg EXTRAS="anthropic ollama"
ARG EXTRAS=""

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev $(for e in $EXTRAS; do printf -- "--extra %s " "$e"; done)

# ── Stage 2: runtime ──────────────────────────────────────────────────────
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS runtime

# Languages of scanned text, as in the setting of the same name: "eng+fra"
ARG OCR_LANGUAGES="eng"

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr $(echo "$OCR_LANGUAGES" | tr '+_' '\n-' | sed 's/^/tesseract-ocr-/') \
    libarchive-tools libpq5 \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r app && useradd -r -g app app

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"
# Docling/HF normally cache models under the *home directory* (~/.cache/docling and
# ~/.cache/huggingface). The non-root `app` user (created via `useradd -r`) has no
# home dir, so that cache is unwritable. Instead of relying on a writable runtime
# cache, we bake the models into a fixed image path and point docling at it via
# DOCLING_ARTIFACTS_PATH — the runtime then loads models straight from disk with no
# HuggingFace download at all (see docs/developers/indexing.md).
ENV DOCLING_ARTIFACTS_PATH=/app/.cache/docling/models
ENV HF_HOME=/app/.cache/huggingface

# The venv and the docling model download are the two expensive layers, and both
# depend only on dependencies (not application source). Keep them BEFORE the source
# COPYs so editing rag_api/ or alembic/ doesn't bust the 900s+ model-download cache.
COPY --from=builder /app/.venv /app/.venv

# Entrypoint requires root to write /usr/local/bin + chmod; it rarely changes, so
# placing it here keeps it out of the way of the frequently-changing source layers.
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Cache root must be owned by the app user so the build-time download (run as `app`)
# can populate it.
RUN mkdir -p /app/.cache /app/data/uploads && chown -R app:app /app/.cache /app/data

USER app

# Bake docling's layout + tableformer models into DOCLING_ARTIFACTS_PATH so PDF/image
# indexing needs no runtime download. OCR uses the Tesseract CLI, so rapidocr and the
# enrichment models are skipped to keep the image small.
# This layer only re-runs when the venv changes (i.e. a dependency bump), NOT on every
# source edit — it sits before the COPY rag_api/ layers below.
# CAVEAT: this step requires network access to huggingface.co AT BUILD TIME, so the
# CI/build host must be able to reach it. See docs/developers/indexing.md.
RUN python -c "from pathlib import Path; from docling.utils.model_downloader import download_models; download_models(output_dir=Path('/app/.cache/docling/models'), with_layout=True, with_tableformer=True, with_code_formula=False, with_picture_classifier=False, with_rapidocr=False)"

# Application source — copied LAST so day-to-day code edits only re-run these cheap
# layers and reuse every cached layer above (venv + model download).
# Owned by root: the app must not be able to change its own code.
COPY rag_api/ ./rag_api/
COPY alembic/ ./alembic/
COPY scripts/ ./scripts/
COPY alembic.ini LICENSE ./

VOLUME /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')"

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["uvicorn", "rag_api.main:app", "--host", "0.0.0.0", "--port", "8000"]

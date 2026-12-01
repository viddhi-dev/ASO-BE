# syntax=docker/dockerfile:1

# Targets:
#   dev         - api for local dev: prod + dev dependencies (pytest, ruff); code is bind-mounted by docker compose
#   worker-dev  - dev + the OCR engine (uv group "ocr": RapidOCR, ONNX Runtime, OpenCV) with its models baked in
#   worker      - production worker: runtime + OCR dependencies, models baked in, non-root user
#   prod        - production api: runtime dependencies only, non-root user (default target, so it stays last)
# The api images never contain the OCR libraries (about 300 MB): only the worker runs OCR (decision 19).
# Docker compose sets the command for each service (api, worker).

FROM ghcr.io/astral-sh/uv:0.9.30 AS uv

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"
COPY --from=uv /uv /uvx /usr/local/bin/
WORKDIR /app

# The virtualenv lives in /opt/venv (outside /app) so the dev bind mount of ./backend never hides it.

FROM base AS dev
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# OCR runtime settings shared by both worker targets. ONNX Runtime runs its own thread pool (OCR_THREADS, set
# in app/ocr/rapid.py); the OpenMP / BLAS pools of numpy and OpenCV stay at one thread so they never compete
# with it. OCR_ENGINE=rapid makes the real engine the default wherever this image runs.
FROM base AS worker-dev
ENV OCR_ENGINE=rapid \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
# FriBiDi lets Pillow shape Arabic and Devanagari when the OCR tests draw the synthetic test set (tests only: OCR
# itself needs no system library beyond python:3.12-slim, the wheels bundle theirs).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libfribidi0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
# The rapidocr wheel ships three models the engine never loads (PP-OCRv6 small det/rec, the angle classifier,
# about 31 MB): delete them in this same layer so they never reach the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --group ocr \
    && rm -f /opt/venv/lib/python3.12/site-packages/rapidocr/models/*.onnx
# Bake the models into the venv (RapidOCR keeps them in its package folder) with the engine code itself, so the
# image holds exactly the models the engine loads and nothing downloads at run time. Only app/ocr is copied
# here, so code changes elsewhere do not download the models again.
COPY app/__init__.py app/__init__.py
COPY app/ocr app/ocr
COPY scripts/bake_ocr_models.py scripts/bake_ocr_models.py
RUN python scripts/bake_ocr_models.py
COPY . .
CMD ["arq", "app.workers.worker.WorkerSettings"]

FROM base AS prod-deps
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev

FROM base AS worker-deps
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev --group ocr \
    && rm -f /opt/venv/lib/python3.12/site-packages/rapidocr/models/*.onnx
COPY app/__init__.py app/__init__.py
COPY app/ocr app/ocr
COPY scripts/bake_ocr_models.py scripts/bake_ocr_models.py
RUN python scripts/bake_ocr_models.py

# Shared production runtime: no uv, no build cache, a non-root user.
# APP_ENV=production keeps /api/docs and /api/openapi.json off even if the deployment forgets to set it.
# Client IP for the per-IP rate limits (app/core/rate_limit.py): the Next.js server is the api's only client
# in the planned deployment (the api port is not published), and its rewrite passes the incoming
# X-Forwarded-For through unchanged, so that header is never trusted and uvicorn's own proxy-header handling
# is off (--no-proxy-headers below). The app instead reads TRUSTED_CLIENT_IP_HEADER (Cloudflare's
# CF-Connecting-IP), and only when the TCP peer is in TRUSTED_PROXY_IPS (default: Docker's private range).
# Set the real proxy address/CIDR at deploy time and firewall the origin to Cloudflare's ranges. Without the
# header every request shares the proxy's bucket, which shows up at once as 429s instead of a silent bypass.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:${PATH}" \
    APP_ENV=production \
    TRUSTED_PROXY_IPS=172.16.0.0/12 \
    TRUSTED_CLIENT_IP_HEADER=cf-connecting-ip
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app

FROM runtime AS worker
ENV OCR_ENGINE=rapid \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
# The venv (models included) and the code stay root-owned: the runtime user can read them but never rewrite them.
COPY --from=worker-deps /opt/venv /opt/venv
COPY app ./app
USER app
CMD ["arq", "app.workers.worker.WorkerSettings"]

FROM runtime AS prod
COPY --from=prod-deps /opt/venv /opt/venv
# Code and migrations stay root-owned: the runtime user can read them but never rewrite them.
COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
USER app
EXPOSE 8000
# One worker: the language data (about 850 MB, loaded at startup) is per process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]

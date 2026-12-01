# ASO Toolkit

Free public ASO tools: an **ASO Keyword Density Checker** and an **App Screenshot Text Extractor (AI OCR)**. Paste an app link (or search by app name) and get a keyword audit of the store metadata and screenshot text, compared with top competitors. The stack is a Next.js (App Router) frontend, a FastAPI backend with an arq worker, PostgreSQL, Redis and MinIO (local S3), all run locally with Docker Compose.

> The `docs/` folder is kept on the team's machines only and is not pushed to GitHub, so the links below work only in a local copy.

- Full spec and roadmap: [docs/implementation-plan.md](docs/implementation-plan.md)
- Step-by-step setup guide (Windows, written for frontend developers): [docs/setup-guide.md](docs/setup-guide.md)
- Coding standards (naming, structure, tests, Git, security): [docs/coding-standards.md](docs/coding-standards.md)

## Status

| Tool | Status |
|---|---|
| ASO Keyword Density Checker (`/tools/aso-keyword-density-checker`) | **Phase 1 built: Fields and Paste modes.** Play Store and App Store fields with live character counters and store limits, 1/2/3-word density tables (stop words removed, sorting, filter), click-to-highlight, keyword stuffing and target under-use warnings, 12 languages. The **App search** tab is visible but disabled ("Coming soon", Phase 3). |
| App Screenshot Text Extractor (`/tools/app-screenshot-text-extractor`) | **Phase 2 built: Find app and Upload.** Find an app by name or store link (App Store or Google Play, any country, iPhone / iPad / Android phone) and read its store screenshots, or upload up to 10 images. An OCR worker (RapidOCR) splits each screenshot into headline, subheadline and UI text with confidence, then shows caption keyword tables (the Phase 1 engine), a target keyword check per screenshot and warnings. 12 languages. |

Phases (plan section 10): Phase 2 = Tool 2 MVP (done), Phase 3 = Tool 1 app audit + score, Phase 4 = coverage map + AI.

Next steps:
- **Phase 3 (Tool 1 app audit + score):** app search and app link in Tool 1 (reusing the Phase 2 store fetchers), country, placement matrix, App Store waste check, ASO Text Score, competitor compare.
- **Phase 4 (coverage map + AI):** keyword coverage map, caption score, competitor screenshot text, AI vision fallback for low-confidence screenshots, AI rewrite, PDF/CSV export, Japanese/Korean/Chinese.
- **Phase 5 (SEO launch):** page content, schema, blogs, analytics, lead form.

How to try them: [Tool 1, setup guide section 7](docs/setup-guide.md#7-keyword-density-tool-tool-1) and
[Tool 2, setup guide section 8](docs/setup-guide.md#8-screenshot-text-extractor-tool-2).

## Prerequisites

| Tool | Version | Check |
|---|---|---|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | 4.x with Compose v2+ (WSL 2 backend on Windows) | `docker compose version` |
| [Node.js](https://nodejs.org/) | 24 | `node -v` |
| [pnpm](https://pnpm.io/) | 11: `npm i -g pnpm@11.9.0` (or `corepack enable` in an **Administrator** PowerShell) | `pnpm -v` |
| [Git](https://git-scm.com/) | any recent | `git --version` |

You do **not** need Python installed. The backend runs only inside Docker.

If PowerShell says "running scripts is disabled on this system" when you run `pnpm`, run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Repositories

The code lives in two GitHub repos:

| Repo | Contents |
|---|---|
| [ASO-BE](https://github.com/viddhi-dev/ASO-BE) (this repo) | `backend/`, `docker-compose.yml`, `.env.example`, `docs/`, backend CI |
| [ASO-FE](https://github.com/viddhi-dev/ASO-FE) | The Next.js frontend. Clone it into `frontend/` inside this repo (this repo ignores that folder) |

```bash
git clone https://github.com/viddhi-dev/ASO-BE.git aso-toolkit
cd aso-toolkit
git clone https://github.com/viddhi-dev/ASO-FE.git frontend
```

## Quick start

Run from the repo root (Git Bash; PowerShell equivalents in comments):

```bash
# 1. Create your local env file (DEV-ONLY values)
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env

# 2. Start Postgres, Redis, MinIO, the API and the OCR worker (the first build takes several minutes)
docker compose up -d --build

# 3. Apply database migrations
docker compose exec api alembic upgrade head

# 4. Start the frontend on your machine
cd frontend
cp .env.example .env.local                # PowerShell: Copy-Item .env.example .env.local
pnpm install
pnpm dev
```

Then open http://localhost:3100. The footer badge shows **API connected v0.1.0** when everything works.
Open http://localhost:3100/tools/aso-keyword-density-checker, click **Try an example**, then **Analyze**.
Open http://localhost:3100/tools/app-screenshot-text-extractor, go to **Upload screenshots**, click **Try an example**, then **Extract text**.

Optional: run the frontend in Docker too with `docker compose --profile web up -d --build` (stop `pnpm dev` first: both use port 3100).

Something failed (port already allocated, `pull access denied for minio/minio`, API stops reloading, Docker hangs on low memory)?
See [Troubleshooting in the setup guide](docs/setup-guide.md#10-troubleshooting).

## Local URLs

| What | URL / address |
|---|---|
| Frontend (Next.js) | http://localhost:3100 |
| Keyword density tool | http://localhost:3100/tools/aso-keyword-density-checker |
| Screenshot text extractor | http://localhost:3100/tools/app-screenshot-text-extractor |
| API | http://localhost:8100 (use `127.0.0.1` in scripts: `localhost` adds a delay per connection on Windows) |
| API docs (Swagger) | http://localhost:8100/api/docs |
| Health (liveness) | http://localhost:8100/api/v1/health |
| Health (readiness: DB, Redis, storage) | http://localhost:8100/api/v1/health/ready (API port only; the public site returns 404) |
| MinIO console | http://localhost:9101 (user `aso_minio`, password `aso_minio_dev_password`) |
| MinIO S3 API | http://localhost:9100 |
| PostgreSQL | `localhost:5442`, database `aso`, user `aso`, password `aso_dev_password` |
| Redis | `localhost:6389` |

All credentials above are DEV-ONLY defaults from `.env.example`. Ports are set in `.env`, avoid ones already used on the dev machine, and are published on `127.0.0.1` only (not reachable from your LAN).

## Everyday commands

```bash
docker compose ps                         # what is running and healthy
docker compose logs -f api worker         # follow backend logs (OCR jobs show in the worker log)
docker compose restart worker             # after editing worker or OCR code (the API hot-reloads itself)
docker compose restart api                # if API edits stop reloading (e.g. after "WatchfilesRustInternalError" in the logs)
docker compose exec api pytest -q         # backend tests
docker compose exec api pytest -q tests/test_engine_text.py tests/test_engine_density.py   # keyword engine only
docker compose run --rm --no-deps worker pytest -q -m ocr   # real OCR engine tests (worker image only)
docker compose exec api ruff check .      # backend lint
docker compose exec api uv add <package>  # add a backend dependency (--dev for dev tools); updates pyproject.toml + uv.lock
docker compose up -d --build api worker   # then rebuild, so the worker image gets the new package too
docker compose --profile web up -d --build --renew-anon-volumes web   # after changing frontend deps (Docker web only)
docker compose down                       # stop (data is kept in named volumes)
docker compose down -v                    # stop AND delete all local data
```

Never edit `backend/pyproject.toml` dependencies by hand: without a matching `uv.lock`, the Docker build and CI
(`uv sync --locked`) fail. Always go through `uv add` / `uv remove` inside the `api` container as shown above.

Frontend checks (inside `frontend/`): `pnpm lint`, `pnpm typecheck`, `pnpm test`, `pnpm build`, `pnpm test:e2e --workers=1`.

Memory is tight on the dev machine: run one heavy step (Docker build, tests, `pnpm build`, Playwright) at a time.
See [Low memory in the setup guide](docs/setup-guide.md#low-memory-docker-slows-down-or-hangs).

## Repository layout

```
backend/              FastAPI app, arq OCR worker, Alembic migrations, pytest tests, OCR benchmark
frontend/             Next.js App Router app: the separate ASO-FE repo, cloned here (ignored by this repo)
docs/                 Implementation plan, setup guide, coding standards, architecture and user guide
docker-compose.yml    Local stack (project name: aso-toolkit)
.env.example          Every environment variable, with DEV-ONLY defaults
.github/workflows/    CI: backend lint + tests, compose config check; OCR worker tests (ocr.yml). Frontend CI lives in ASO-FE
```

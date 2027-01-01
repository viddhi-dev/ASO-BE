# ASO Toolkit

Free public ASO tools: an **ASO Keyword Density Checker**, an **App Screenshot Text Extractor (AI OCR)**, a **Screenshot Resizer**, a **Screenshot Compressor**, a **Screenshot Device Frame Generator**, a **Screenshot Background Generator**, a **Screenshot Localization Helper** and a **Screenshot Sequence Analyzer**. Paste an app link (or search by app name) and get a keyword audit of the store metadata and screenshot text, compared with top competitors. The stack is a Next.js (App Router) frontend, a FastAPI backend with an arq worker, PostgreSQL, Redis and MinIO (local S3), all run locally with Docker Compose.

> The `docs/` folder is kept on the team's machines only and is not pushed to GitHub, so the links below work only in a local copy.

- Full spec and roadmap: [docs/implementation-plan.md](docs/implementation-plan.md)
- Step-by-step setup guide (Windows, written for frontend developers): [docs/setup-guide.md](docs/setup-guide.md)
- Coding standards (naming, structure, tests, Git, security): [docs/coding-standards.md](docs/coding-standards.md)
- Going online (settings, checks, Search Console, Analytics, texts for the directories): [docs/launch-kit.md](docs/launch-kit.md)

## Status

| Tool | Status |
|---|---|
| ASO Keyword Density Checker (`/tools/aso-keyword-density-checker`) | **Phases 1, 3 and 4 built.** Three input modes:<br>• **App search:** name or store link, App Store or Google Play, any country.<br>• **Fields:** separate boxes with live character counters.<br>• **Paste.**<br>Results:<br>• ASO Text Score 0–100 with a fix list, placement matrix and App Store waste check.<br>• Competitor compare (top 5 apps, keyword gaps).<br>• **Keyword Coverage Map:** listing fields plus each screenshot.<br>• AI rewrite (Gemini, shown when a key is set).<br>• 1/2/3-word density tables, highlights and warnings.<br>• CSV/PDF export and share links.<br>12 languages. |
| App Screenshot Text Extractor (`/tools/app-screenshot-text-extractor`) | **Phases 2 and 4 built.** Find an app by name or store link and read its store screenshots, or upload up to 10 images.<br>• An OCR worker (RapidOCR) splits each screenshot into headline, subheadline and UI text, with confidence. AI re-reads captions that OCR reads poorly.<br>• Caption score per screenshot.<br>• Caption keyword tables and a target keyword check per screenshot.<br>• Top 5 competitors' screenshot text.<br>• CSV/PDF export and share links.<br>12 languages. |
| Screenshot Resizer (`/tools/screenshot-resizer`) | **Phase 5 built.** Runs only in the browser: no upload, no login, nothing saved.<br>• Drop up to 30 screenshots and get files for both stores at once.<br>• Every App Store and Google Play size, and custom sizes.<br>• Fit (edge color, blurred or one color), crop with drag, or stretch.<br>• 24-bit PNG without transparency, or JPEG. Every file is checked against the store rules.<br>• ZIP with a folder per store and device. |
| Screenshot Compressor (`/tools/screenshot-compressor`) | **Phase 6 built.** Runs only in the browser, like the Resizer.<br>• Automatic: the smallest file that still looks the same, as a PNG without quality loss or a JPEG with full color detail.<br>• Target size (8 MB, 2 MB, 500 kB or your own), and WebP or 8-bit PNG for websites.<br>• Before / after slider with zoom, and the likeness in plain words.<br>• Up to 60 screenshots. Takes the finished files of the Resizer with their folders. |
| Screenshot Device Frame Generator (`/tools/screenshot-device-frame-generator`) | **Phase 7 built.** Runs only in the browser, like the Resizer.<br>• Drop up to 10 app screens: each gets its device (phone, tablet, foldable or laptop) and the store sizes for it.<br>• Six ready looks. Frame, color, position, tilt, shadow and background can all be changed.<br>• Your own frame PNG: the tool finds the screen.<br>• Exact store sizes, or a transparent PNG or WebP for websites.<br>• Notes where a store does not like a frame. |
| Screenshot Background Generator (`/tools/screenshot-background-generator`) | **Phase 8 built.** Runs only in the browser, like the Resizer.<br>• Drop up to 10 app screens and get finished store pictures at once, with a background in the colors of the app.<br>• 24 ready backgrounds, or your own colors, gradient, pattern or picture. One background can run on through the whole set.<br>• A headline and a subheadline per screenshot, in five fonts or your own, with checks for length, contrast and the words the stores refuse.<br>• The 1024×500 feature graphic for Google Play, and pictures for websites. |
| Screenshot Localization Helper (`/tools/screenshot-localization-helper`) | **Phase 11 built.** Runs only in the browser, like the Resizer.<br>• One design, up to 20 of the 87 store languages next to each other. Takes the whole set from the Background Generator.<br>• Translate in the browser (Chrome and Edge), in an AI chat or in a spreadsheet, and paste the table back.<br>• Each language gets its own text size, line breaks and direction. Notes for texts that are missing, too long, outdated, or lost a number or the name of the app.<br>• Screenshots of the translated app, matched by file name.<br>• ZIP with a folder per store and language, also in the folders of fastlane. |
| Screenshot Sequence Analyzer (`/tools/screenshot-sequence-analyzer`) | **Phase 12 built.** Runs only in the browser, like the Resizer.<br>• Drop up to 10 finished store screenshots: see them like in the App Store search, on the App Store page and on Google Play.<br>• A list of what to fix, tips and what is good, and a suggested order with a reason for every place. Fixed rules, no score.<br>• The browser reads the texts itself, with the models of the text extractor (13 MB on the first visit). Every text can be corrected.<br>• Move by mouse, arrows or keyboard, and save the same files with numbers as one ZIP. |

**The pages around the tools (Phase 9):** a guide below every tool, a blog with six articles based on our own measurements (`/blog`), an expert audit form (`/expert-audit`), a privacy page (`/privacy`), structured data, a share picture for every page, and Google Analytics that asks first (off until an ID is set).

Phases (plan section 10): Phases 0–8 are done. In **Phase 9**, the SEO launch, everything that can be built is done (2026-12-29). Going online needs the owner: a domain, a server and the accounts, see [the launch kit](docs/launch-kit.md). **Phase 11**, the Screenshot Localization Helper, and **Phase 12**, the Screenshot Sequence Analyzer, are done (2027-01-01). Phase 10 adds Japanese, Korean and Chinese to the first two tools, and AI caption suggestions.

AI features stay hidden until `GEMINI_API_KEY` is set in `.env` (see [the setup guide](docs/setup-guide.md#ai-features-gemini-key)).

How to try them: [Tool 1, setup guide section 7](docs/setup-guide.md#7-keyword-density-tool-tool-1) and
[Tool 2, setup guide section 8](docs/setup-guide.md#8-screenshot-text-extractor-tool-2). All other tools (Resizer, Compressor, Device Frame Generator, Background Generator, Localization Helper and Sequence Analyzer) need only `pnpm dev`, not the backend.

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
| Screenshot resizer | http://localhost:3100/tools/screenshot-resizer |
| Screenshot compressor | http://localhost:3100/tools/screenshot-compressor |
| Device frame generator | http://localhost:3100/tools/screenshot-device-frame-generator |
| Background generator | http://localhost:3100/tools/screenshot-background-generator |
| Localization helper | http://localhost:3100/tools/screenshot-localization-helper |
| Sequence analyzer | http://localhost:3100/tools/screenshot-sequence-analyzer |
| Shared report | http://localhost:3100/tools/r/{shareId} (made with **Share link**; not indexed) |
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
docs/                 Implementation plan, setup guide, coding standards, architecture, user guide and launch kit
docker-compose.yml    Local stack (project name: aso-toolkit)
.env.example          Every environment variable, with DEV-ONLY defaults
.github/workflows/    CI: backend lint + tests, compose config check; OCR worker tests (ocr.yml). Frontend CI lives in ASO-FE
```

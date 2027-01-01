# germany-real-estate-api

[![CI](https://github.com/oganbayril/germany-real-estate-api/actions/workflows/ci.yml/badge.svg)](https://github.com/oganbayril/germany-real-estate-api/actions/workflows/ci.yml)

A German real-estate price predictor, end to end — scrape → store → train → serve.

Portfolio project demonstrating a full ML deployment: periodic data collection,
a trained regression model, and a served prediction API — deployed on a Hetzner
VPS with plain systemd, native Postgres, Caddy/TLS.

**Live:** <https://germany-real-estate.oganbayril.com> — a no-code demo page (fill
in a flat's details, get a price). Also `/docs`, `/predict`, `/model`, `/stats`.
See [/model-card](https://germany-real-estate.oganbayril.com/model-card) for a
plain-language summary, or [MODEL_CARD.md](MODEL_CARD.md) for the technical one.

The scraper collects listings gently (70 search pages a run across 10 cities,
120-240s between requests, a 2-week URL-discovery cache). Immowelt's DataDome
bot-protection cut most runs short at faster paces; at this one, no run since
mid-October has hit an IP-wide block. (Late-November runs did end early, on
Immowelt's new-build search pages: those show a captcha to every visitor, so
they're now skipped, and one blocked page no longer ends a run. Two early
December runs stopped on niche searches that listed only units of one new-build
project; the layout-change check no longer counts those, and every run since
has fetched all 70 pages, apart from one a server update restarted.) The model
retrains automatically once enough real data has accumulated, otherwise it
serves a bundled 180-row sample bootstrap.

```mermaid
flowchart LR
    subgraph vps["Hetzner VPS"]
        direction TB
        scrape["realestate-scrape<br/>(Mon/Wed/Fri timer, gentle)"]
        pg[("Postgres")]
        train["realestate-train<br/>(Sat timer, guarded)"]
        models[["models/&lt;ts&gt;/<br/>model.joblib"]]
        api["FastAPI / uvicorn"]
        caddy["Caddy · TLS"]
        backup["pg_dump<br/>(nightly)"]
    end
    immowelt["immowelt.de<br/>sitemaps + search pages"] -->|"httpx, rate-limited,<br/>robots-aware"| scrape
    scrape --> pg
    pg --> train
    train --> models
    train -.->|"restart on success"| api
    models --> api
    pg --> api
    pg --> backup
    api --> caddy
    caddy -->|"HTTPS"| client(["client<br/>browser / POST /predict"])
```

## Status

| Phase | Scope | State |
|------|-------|-------|
| 0 | Package layout, tooling, config | done |
| 1 | Schema, SQLAlchemy models, Alembic, upsert repository | done |
| 2 | Immowelt scraper (sitemap discovery, rate-limited, robots-aware) | done |
| 3 | Cleaning + feature engineering | done |
| 4 | Training + eval + artifact registry; weekly automatic model-type selection | done |
| 5 | FastAPI serving (`/predict`, `/model`, `/stats`, `/health`) | done |
| 6 | systemd units, Caddy, backups, run-summary emails, local scraper | done |
| 7 | CI, dependabot, architecture diagram, model card | done |

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                       # create .venv, install deps + dev group
cp .env.example .env          # adjust as needed

uv run pytest                 # run tests
uv run ruff check .           # lint
uv run ruff format .          # format

uv run alembic upgrade head        # create / migrate the database
uv run alembic revision --autogenerate -m "..."   # after changing models

uv run realestate-scrape run --cities berlin --max-searches 5   # scrape
uv run realestate-scrape run --dry-run                          # fetch + parse, no writes
uv run realestate-scrape fetch-fixture <url>                    # save HTML for a parser test
uv run realestate-train --help
uv run realestate-compare-models --help   # all candidate model types on one hold-out
uv run uvicorn realestate.api.main:app --reload
```

## Data model

| Table | Purpose |
|-------|---------|
| `listings` | current state of each expose, keyed by `expose_id` |
| `listing_price_history` | append-only price observations (first sight + every change) |
| `scrape_runs` | one row per scrape invocation — counts, status, errors |

Migrations live in [alembic/versions/](alembic/versions/); the connection URL is
supplied by `realestate.config` (env `RE_DATABASE_URL`), not `alembic.ini`.

## Scraping policy

The scraper is the primary data source, run periodically via a systemd timer.
It is deliberately low-volume and non-evasive: single-threaded, 120-240s jittered
delay, three runs a week, honest descriptive User-Agent, respects `robots.txt`,
scoped to 10 cities, no proxy rotation or browser emulation. Listing URLs come from Immowelt's own
published XML sitemaps rather than from reverse-engineering its internal API.
About 70% of a run's pages visit single quarters in turn, so that all 564 with a
page of their own come round at least every two months or so, and more often the fewer
listings are stored for the ads a quarter has; the rest are citywide searches
([rotation.py](src/realestate/scraper/rotation.py)).
Raw scraped data and DB dumps are never committed; the repo ships code plus a
small sanitized sample fixture only.

Only search-results pages are fetched, not per-listing detail pages: Immowelt (and
ImmoScout24) guard detail pages with DataDome. Everything stored comes from the
results cards — price, area, rooms, floor, district, postal code, energy class,
and, where the card or the search filter it was found under says so, condition,
building year, rented or vacant, balcony, garden, parking and commission
(`scraper/card_details.py`; collected since 21 December 2026, not yet used by the
model). The advert text itself is never stored: it can contain names and phone
numbers. For private sellers' ads the street isn't stored either.

Only real quarters count as one: the name in an address is checked against the
city's official list (`data/quarters.json`), and other names for the same quarter
are merged into it. The names come from OpenStreetMap (© OpenStreetMap
contributors, ODbL) and, for Leipzig, the city's open data.
`scraper/immoscout.py` is a dormant placeholder (IS24 blocks plain HTTP entirely).

Both portals do have official APIs, but neither is a free/self-serve option: IS24's
developer portal gates access behind an approved business partnership, and
Immowelt's API requires an existing (paid) Immowelt partnership and is meant for
agencies pushing their own listings, not for pulling market-wide data. Scraping
search-result cards was the only viable path for this project.

## Feature pipeline

`data/clean.py` loads listings and drops the unmodellable (no price / no area)
and those from towns outside the city, clips outliers (price, area, €/m², rooms,
floor), and de-dupes relistings.

`data/features.py` is a **pure transform** — no fitting, no DB — so training and
the prediction API run identical feature code. It produces a fixed column
contract (`FEATURE_COLUMNS`): numeric (`living_area_sqm`, `rooms`, `floor`,
`area_per_room`, `energy_class_ordinal`), missing-value flags, and category-dtype
columns (`city`, `district`, `quarter`, `postal_prefix`). Target is `price_log = ln(price)`;
`target_to_price` inverts it.

## Model

`realestate-train` loads listings (or `--from-sample`), cleans, builds features,
and fits an sklearn `Pipeline` → a regressor on `price_log`. XGBoost reads the
location columns as categories (it splits on sets of districts directly) and
learns log price per m², with size multiplied back in; the other candidates get
ordinal-encoded location codes. In December 2026 that change cut XGBoost's error
on listings with a district or postcode from ~15% to ~13% (see
[MODEL_CARD.md](MODEL_CARD.md#location-handling-december-2026)).

The regressor is chosen each run from the candidates in `model/candidates.py` (XGBoost, HistGradientBoosting, random
forest, linear regression) by cross-validation on the training split, ranked by
city-only error, keeping the live type unless another wins by a clear margin —
see [MODEL_CARD.md](MODEL_CARD.md#model-selection).

Metrics are reported in euros (predictions exponentiated back from log). The
published error covers every listing, each priced once by a model that saw
nothing from the day it was scraped; it also sets an 80 % price range per kind
of request. The newest 20 % are graded separately, by a model of the older ones,
to notice when the market moves. 5-fold CV on the older 80 % picks the model
type. All three keep each flat's relistings on one side, and the saved artifact
is refit on every row.

`model/registry.py` versions artifacts under `models/<UTC-timestamp>/`
(`model.joblib` + `metrics.json` + `metadata.json`), with a `latest.txt` pointer.
`model/predict.py`'s `PricePredictor` loads the latest and scores a listing
through the same `build_feature_frame`.

The model retrains weekly. The paragraph below is refreshed from the live API
after each retrain (`scripts/update_docs.py`, run by a GitHub Action);
[/model-card](https://germany-real-estate.oganbayril.com/model-card) always
shows the current numbers.

<!-- live:summary -->
As of the 29 December 2026 retrain: 7,367 listings across 10 cities, model type XGBoost.
Pricing each by a model that saw nothing from the day it was scraped, half of
estimates are within ~15% of the asking price when the neighbourhood, floor and
energy class are known, and ~22% from city, size and rooms alone, the least the
demo accepts. 8 in 10 asking prices fall within −28% to +36% of the estimate in
the first case and −34% to +52% in the second; the demo shows the range for the
details it was given.
<!-- /live:summary -->

The test used to be a random 20% of listings, which made the model look better
than it is: the 19 December 2026 model quoted 12.5% and then scored 15.4% on the
1,135 listings that appeared after it was trained. As a baseline, multiplying
the area by the postcode's median price per m² is off by ~18% where the model is
off by ~13% (both on random folds). More of the same listings
no longer helps much and tuning doesn't either (see
[MODEL_CARD.md](MODEL_CARD.md#what-would-make-it-better-23-december-2026)), so
the next gain is features: condition (new build, renovated, needs work) and
whether a flat is rented out. The scraper reads those off the cards, and each
retrain tests them and starts using them only once they measurably help.

## API

`uvicorn realestate.api.main:app` — the model is loaded once at startup onto
`app.state`; if none is trained yet the app still serves and `/predict` returns
503.

**`GET /` is a small no-code demo page** (`api/static/index.html`) — a form for
city/area/rooms/etc. that calls `/predict` and shows the price. That's the
link to hand a non-technical visitor (recruiter, LinkedIn); `/docs` is FastAPI's
auto-generated interactive schema, for anyone who wants to see the raw API.

| Route | Purpose |
|-------|---------|
| `GET /` | interactive demo page (fill a form, get a price) |
| `POST /predict` | listing attributes → predicted price, €/m², an 80% price range, the typical % error for that kind of request, and any place it doesn't know in that city |
| `GET /model-card` | plain-language model card page (filled in live from `/model`) |
| `GET /model` | version, metrics, feature list, training row count, as JSON |
| `GET /stats` | listing counts by city, price percentiles, last scrape — straight from the DB, without flats in other towns |
| `GET /health` | liveness + whether a model is loaded |
| `GET /docs` | interactive OpenAPI/Swagger UI |

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"city":"berlin","living_area_sqm":75,"rooms":3,"district":"Pankow","quarter":"Prenzlauer Berg"}'
```

## Deployment

Single Hetzner VPS, plain systemd (no Docker). `bash deploy/setup.sh` on a fresh
Debian/Ubuntu box provisions Caddy (auto-HTTPS), native Postgres, the API service,
and timers for scraping (Mon/Wed/Fri, gentle), retraining (Sat, restarts the API on
success), and nightly `pg_dump`. `deploy/update.sh` ships a new `main`.

A PC-side fallback scraper (`deploy/scrape_local.ps1`, tunnels to the VPS
Postgres over SSH) exists in case the VPS ever gets IP-throttled by DataDome —
see [deploy/README.md](deploy/README.md) for when and how to switch to it, the
full runbook, schedules, and the Caddy-over-nginx rationale.

Hardening: API runs sandboxed (`ProtectSystem=strict`, scoped `ReadWritePaths`,
syscall filter) because the model artifact is `joblib`/pickle; `slowapi` rate
limits; `.env` is `chmod 600` via `EnvironmentFile=`; Postgres is localhost-only
with a non-superuser role; the scraper is pinned to one host (no SSRF).

## Layout

```
src/realestate/
  config.py      central settings (env / .env, RE_ prefix)
  db/            SQLAlchemy models, session, upsert repository
  scraper/       httpx client, HTML parsing, pipeline, CLI
  data/          cleaning + feature engineering (shared by training and API)
  model/         training, prediction, artifact registry
  api/           FastAPI app + schemas
tests/           pytest; parser tests run against tests/fixtures/immowelt/
sample/          sanitized CSV sample (committed)
deploy/          systemd units + runbook
```

"""FastAPI app. Run: ``uvicorn realestate.api.main:app``.

The trained model is loaded once at startup and held on ``app.state``. If no
model has been trained yet the app still starts (and ``/health`` reports it), but
``/predict`` returns 503.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from realestate import __version__
from realestate.api.deps import get_predictor
from realestate.api.schemas import (
    CityLocations,
    HealthResponse,
    LastScrape,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    PriceRange,
    PriceSummary,
    StatsResponse,
)
from realestate.cities import city_name, is_outside
from realestate.config import get_settings
from realestate.data.clean import DEFAULT_BOUNDS
from realestate.data.features import ENERGY_CLASSES, is_city_name, quarter_from_address
from realestate.db.models import Listing, ScrapeRun
from realestate.db.session import session_scope
from realestate.model.predict import PricePredictor

log = logging.getLogger(__name__)

PredictorDep = Annotated[PricePredictor, Depends(get_predictor)]

# Per client IP (uvicorn takes it from Caddy's X-Forwarded-For). Routes with
# their own @limiter.limit use that; every other route gets the default, which
# only the middleware below applies -- without it the default did nothing.
limiter = Limiter(key_func=get_remote_address, default_limits=["240/minute"])


def _load_predictor() -> PricePredictor | None:
    """The live model, or None -- never an exception.

    A model that can't be loaded (no artifact yet, a truncated file, or one
    pickled by a scikit-learn/xgboost too far from the installed one after a
    dependency bump) must not take the demo page and /health down with it:
    the app serves everything else and /predict answers 503.
    """
    try:
        predictor = PricePredictor.load()
    except FileNotFoundError:
        log.warning("no trained model found; /predict will return 503")
        return None
    except Exception:
        log.exception("model artifact failed to load; /predict will return 503")
        return None
    for lib, trained_with in predictor.library_mismatches().items():
        log.warning(
            "model %s was trained with %s %s but %s is installed; retrain to be safe",
            predictor.version,
            lib,
            trained_with[0],
            trained_with[1],
        )
    log.info("loaded model version %s", predictor.version)
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.predictor = _load_predictor()
    yield


# FastAPI's own docs pages load their scripts from outside hosts; see /docs below
app = FastAPI(
    title="Germany Real-Estate Price API",
    version=__version__,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)
# oganbayril.com shows the live model's figures, read from /model in the
# visitor's browser. Everything here is public; this only lets that page read it.
app.add_middleware(CORSMiddleware, allow_origins=["https://oganbayril.com"], allow_methods=["GET"])

_STATIC = Path(__file__).parent / "static"
# LinkedIn and other crawlers cache og:image by URL and don't re-fetch it even
# when the page itself is re-scraped, so the URL carries a hash of the file:
# a re-rendered image gets a new URL and previews pick it up.
_OG_IMAGE_VERSION = hashlib.sha256((_STATIC / "og-image.png").read_bytes()).hexdigest()[:10]
_INDEX_HTML = (
    (_STATIC / "index.html")
    .read_text(encoding="utf-8")
    .replace("/og-image.png", f"/og-image.png?v={_OG_IMAGE_VERSION}")
)
_MODEL_CARD_HTML = (_STATIC / "model_card.html").read_text(encoding="utf-8")


# HEAD too, like /health: link checkers and monitors pointed at the homepage
# send HEAD, and a GET-only route answers 405.
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
def root() -> str:
    return _INDEX_HTML


# The plain-language counterpart to GET /model (which stays JSON for API
# clients). The page fills in its numbers from /model in the browser.
@app.api_route(
    "/model-card", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False
)
def model_card() -> str:
    return _MODEL_CARD_HTML


# Explicit media types rather than guessing from the extension: Caddy sends
# X-Content-Type-Options: nosniff, so a wrong type means the browser drops it.
_STATIC_ASSET_CACHE = {"Cache-Control": "public, max-age=86400"}


@app.api_route(
    "/favicon.svg", methods=["GET", "HEAD"], response_class=FileResponse, include_in_schema=False
)
def favicon() -> FileResponse:
    return FileResponse(
        _STATIC / "favicon.svg", media_type="image/svg+xml", headers=_STATIC_ASSET_CACHE
    )


# Everything here may be crawled; without the file crawlers just log a 404.
@app.api_route(
    "/robots.txt",
    methods=["GET", "HEAD"],
    response_class=PlainTextResponse,
    include_in_schema=False,
)
def robots() -> str:
    return "User-agent: *\nAllow: /\n"


# Link-preview image for the og:image tag on the demo page (LinkedIn etc.).
@app.api_route(
    "/og-image.png", methods=["GET", "HEAD"], response_class=FileResponse, include_in_schema=False
)
def og_image() -> FileResponse:
    return FileResponse(
        _STATIC / "og-image.png", media_type="image/png", headers=_STATIC_ASSET_CACHE
    )


# Self-hosted so the pages make no third-party requests, licence texts served
# alongside: Fraunces and Inter (SIL OFL 1.1) for the pages, Swagger UI
# (Apache 2.0) for /docs. Only files actually in these folders are served;
# anything else is a 404.
_ASSET_TYPES = {
    ".woff2": "font/woff2",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}
_ASSETS = {
    (folder, p.name): p
    for folder in ("fonts", "swagger-ui")
    for p in (_STATIC / folder).iterdir()
    if p.suffix in _ASSET_TYPES
}


def _asset(folder: str, name: str) -> FileResponse:
    path = _ASSETS.get((folder, name))
    if path is None:
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type=_ASSET_TYPES[path.suffix], headers=_STATIC_ASSET_CACHE)


@app.api_route(
    "/fonts/{name}", methods=["GET", "HEAD"], response_class=FileResponse, include_in_schema=False
)
def font(name: str) -> FileResponse:
    return _asset("fonts", name)


@app.api_route(
    "/swagger-ui/{name}",
    methods=["GET", "HEAD"],
    response_class=FileResponse,
    include_in_schema=False,
)
def swagger_ui_file(name: str) -> FileResponse:
    return _asset("swagger-ui", name)


# static/swagger-ui holds two files of the npm package swagger-ui-dist, unchanged,
# and its licences. To update: replace them from the package and set the version,
# which is in the URLs so browsers don't keep the old files.
_SWAGGER_UI_VERSION = "5.36.0"


@app.api_route(
    "/docs", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False
)
def api_docs() -> HTMLResponse:
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title=f"{app.title} - Swagger UI",
        swagger_js_url=f"/swagger-ui/swagger-ui-bundle.js?v={_SWAGGER_UI_VERSION}",
        swagger_css_url=f"/swagger-ui/swagger-ui.css?v={_SWAGGER_UI_VERSION}",
        swagger_favicon_url="/favicon.svg",
    )


# FastAPI's second docs page showed the same thing; old links still work.
@app.api_route("/redoc", methods=["GET", "HEAD"], include_in_schema=False)
def redoc() -> RedirectResponse:
    return RedirectResponse("/docs")


# HEAD too: uptime monitors (e.g. UptimeRobot) check with HEAD by default, and a
# GET-only route answers 405. The server drops the body for HEAD responses.
@app.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: PricePredictor | None = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        model_version=predictor.version if predictor else None,
    )


def _grade_name(record: dict, metrics: dict, *, few_listings: bool = False) -> str:
    """The hold-out grade matching how much the request tells the model.

    ``record`` is what the model actually uses -- fields naming a place it has
    never seen are already gone. The demo page asks for a quarter only, so a
    quarter alone gets the quarter grade (postal code removed), not the as-
    scraped one. A district alone says little more than the city, so a model
    without that grade (older, or too few such listings) quotes the city-only
    one. ``few_listings`` says the model knows the quarter from a listing or two
    only; that has its own, worse grade, and a postal code doesn't change it.
    Without an energy class -- a much stronger clue than the floor -- the
    ``_no_details`` grade applies, where the model has it.
    """
    if record.get("postal_code"):
        names = ["holdout"]
    elif record.get("quarter"):
        names = ["holdout_quarter", "holdout"]
    elif record.get("district"):
        names = ["holdout_district_only", "holdout_city_only", "holdout"]
    else:
        names = ["holdout_city_only", "holdout"]
    if few_listings:
        names.insert(0, "holdout_quarter_few")
    name = next((n for n in names if metrics.get(n)), "holdout")
    if record.get("energy_efficiency_class") in ENERGY_CLASSES:
        return name
    detailed = f"{name}_no_details"
    return detailed if metrics.get(detailed) else name


def _price_range(price: float, grade: str, metrics: dict) -> PriceRange | None:
    """``price`` widened to the range that held the hold-out's asking prices
    for requests like this one (models from before ranges have none)."""
    band = (metrics.get("ranges") or {}).get(grade)
    if not band:
        return None
    return PriceRange(
        low_eur=round(price * math.exp(band["log_low"]), -3),
        high_eur=round(price * math.exp(band["log_high"]), -3),
        level=band["level"],
    )


def _unknown_city(city: str, known: frozenset[str]) -> HTTPException:
    # same shape as FastAPI's own validation errors, so clients (the demo
    # page included) can show it on the field
    return HTTPException(
        status_code=422,
        detail=[
            {
                "type": "value_error",
                "loc": ["body", "city"],
                "msg": f"no listings from {city!r}; known cities: {', '.join(sorted(known))}",
                "input": city,
            }
        ],
    )


@app.post("/predict", response_model=PredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, body: PredictRequest, predictor: PredictorDep) -> PredictResponse:
    record = body.model_dump(exclude_none=True)
    known = predictor.cities
    if known and record["city"] not in known:
        # A city the model never saw has no fallback: city is never left out
        # in training, so it would be priced off an arbitrary branch.
        raise _unknown_city(record["city"], known)
    ignored = predictor.unrecognised_fields(record)
    for field in ignored:
        del record[field]

    result = predictor.predict_one(record)
    few_listings = predictor.has_few_listings(record["city"], record.get("quarter"))
    grade = _grade_name(record, predictor.metrics, few_listings=few_listings)
    return PredictResponse(
        predicted_price_eur=result.price_eur,
        predicted_price_per_sqm_eur=result.price_per_sqm_eur,
        model_version=result.model_version,
        price_range=_price_range(result.price_eur, grade, predictor.metrics),
        typical_error_pct=(predictor.metrics.get(grade) or {}).get("median_ape_pct"),
        ignored=ignored,
    )


def _min_city_rows() -> int:
    return get_settings().min_city_rows


def _offered_cities(predictor: PricePredictor | None, rows_in_db: dict[str, int]) -> list[str]:
    """Cities the demo page offers, most listings first.

    A newly scraped city only appears once the live model has learned from at
    least ``RE_MIN_CITY_ROWS`` of its listings. Models trained before per-city
    counts were recorded offer every city they saw; with no model loaded,
    every city with data is listed (predictions 503 anyway).
    """
    if predictor is None:
        counts = rows_in_db
    else:
        meta = predictor.metadata
        if "city_rows" in meta:
            threshold = _min_city_rows()
            counts = {c: n for c, n in meta["city_rows"].items() if n >= threshold}
        else:
            counts = {c: rows_in_db.get(c, 0) for c in meta.get("cities", [])}
    return sorted(counts, key=lambda c: (-counts[c], c))


# The place lists change only when a scrape lands or a new model loads, but
# building them reads every listing: build once per model and keep it a while.
_LOCATIONS_TTL_S = 600.0
_locations_cache: dict[str | None, tuple[float, dict[str, CityLocations]]] = {}


def _build_locations(predictor: PricePredictor | None) -> dict[str, CityLocations]:
    with session_scope() as session:
        rows = session.execute(select(Listing.city, Listing.district, Listing.address)).all()

    # Only places the live model has listings from in that city: anything else
    # would be ignored, and the demo would offer a detail that does nothing.
    known = {c: predictor.known_places(c) for c in {row.city for row in rows}} if predictor else {}

    districts: dict[str, set[str]] = defaultdict(set)
    quarters: dict[str, set[str]] = defaultdict(set)
    rows_in_db: dict[str, int] = defaultdict(int)
    for city, district, address in rows:
        rows_in_db[city] += 1
        known_districts = known.get(city, {}).get("district")
        known_quarters = known.get(city, {}).get("quarter")
        # rows stored before the scraper dropped city-name "districts" still
        # carry them; never offer "Berlin" as a district of Berlin
        if (
            district
            and not is_city_name(district, city)
            and (known_districts is None or district in known_districts)
        ):
            districts[city].add(district)
        quarter = quarter_from_address(address, city)
        if quarter and (known_quarters is None or quarter in known_quarters):
            quarters[city].add(quarter)

    return {
        city: CityLocations(
            name=city_name(city),
            districts=sorted(districts[city]),
            quarters=sorted(quarters[city]),
        )
        for city in _offered_cities(predictor, rows_in_db)
    }


@app.get("/locations", response_model=dict[str, CityLocations])
@limiter.limit("60/minute")
def locations(request: Request) -> dict[str, CityLocations]:
    """The cities the demo page offers, with the real district/quarter values
    the live model learned from in each -- so a request can only ever name a
    place the model actually knows about, instead of free text."""
    predictor: PricePredictor | None = getattr(request.app.state, "predictor", None)
    key = predictor.version if predictor else None
    cached = _locations_cache.get(key)
    now = time.monotonic()
    if cached is None or now - cached[0] > _LOCATIONS_TTL_S:
        _locations_cache.clear()
        cached = (now, _build_locations(predictor))
        _locations_cache[key] = cached
    return cached[1]


@app.get("/model", response_model=ModelInfoResponse)
def model_info(predictor: PredictorDep) -> ModelInfoResponse:
    meta = predictor.metadata
    return ModelInfoResponse(
        version=predictor.version,
        trained_at=meta.get("trained_at"),
        n_rows_total=meta.get("n_rows_total"),
        feature_columns=meta.get("feature_columns", []),
        cities=meta.get("cities", []),
        city_rows=meta.get("city_rows", {}),
        model_type=meta.get("model_type", "xgboost" if meta else None),
        model_label=meta.get("model_label", "XGBoost" if meta else None),
        selection_reason=(meta.get("selection") or {}).get("reason"),
        holdout_method=meta.get("holdout_method", "random" if meta else None),
        card_facts=meta.get("card_facts"),
        metrics=predictor.metrics,
    )


@app.get("/stats", response_model=StatsResponse)
@limiter.limit("60/minute")
def stats(request: Request) -> StatsResponse:
    recent = datetime.now(UTC) - timedelta(days=30)
    with session_scope() as session:
        in_city = _in_its_city(session)
        total = session.scalar(select(func.count()).select_from(Listing).where(in_city)) or 0
        seen_recently = (
            session.scalar(
                select(func.count())
                .select_from(Listing)
                .where(in_city, Listing.last_seen_at >= recent)
            )
            or 0
        )
        by_city = dict(
            session.execute(
                select(Listing.city, func.count())
                .where(in_city)
                .group_by(Listing.city)
                .order_by(func.count().desc())
            ).all()
        )
        price_eur = _price_summary(session, in_city)
        last = session.scalars(
            select(ScrapeRun)
            .where(ScrapeRun.finished_at.is_not(None), ScrapeRun.dry_run.is_(False))
            .order_by(ScrapeRun.id.desc())
        ).first()
        last_scrape = (
            LastScrape(
                finished_at=last.finished_at.isoformat() if last.finished_at else None,
                status=last.status,
                listings_new=last.listings_new,
                exposes_seen=last.exposes_seen,
            )
            if last
            else None
        )

    return StatsResponse(
        listings_total=total,
        listings_seen_last_30_days=seen_recently,
        by_city={str(k): int(v) for k, v in by_city.items()},
        price_eur=price_eur,
        last_scrape=last_scrape,
    )


def _in_its_city(session: Session) -> ColumnElement[bool]:
    """Condition leaving out listings from other towns, by the rule cleaning uses.

    The scraper no longer collects them, but the ones from before are still
    stored. Only a listing that names a district can be one (see ``is_outside``).
    """
    named = select(Listing.id, Listing.city, Listing.district, Listing.postal_code).where(
        Listing.district.is_not(None)
    )
    outside = [i for i, *place in session.execute(named) if is_outside(*place)]
    return Listing.id.not_in(outside)


def _price_summary(session: Session, included: ColumnElement[bool]) -> PriceSummary | None:
    """Percentiles in SQL on Postgres; fall back to pulling the column on SQLite.

    Over the same price bounds training cleans to, so a placeholder "1 EUR"
    listing or a mistyped 50-million one doesn't become the published min/max.
    """
    col = Listing.price_eur
    low, high = DEFAULT_BOUNDS.price_eur
    present = included & col.is_not(None) & col.between(low, high)

    if session.bind is not None and session.bind.dialect.name == "postgresql":
        row = session.execute(
            select(
                func.min(col),
                func.percentile_cont(0.25).within_group(col),
                func.percentile_cont(0.5).within_group(col),
                func.percentile_cont(0.75).within_group(col),
                func.max(col),
            ).where(present)
        ).one()
        if row[0] is None:
            return None
        return PriceSummary(min=row[0], p25=row[1], median=row[2], p75=row[3], max=row[4])

    prices = [p for (p,) in session.execute(select(col).where(present)).all()]
    if not prices:
        return None
    arr = np.asarray(prices, dtype="float64")
    p25, p50, p75 = (float(v) for v in np.percentile(arr, [25, 50, 75]))
    return PriceSummary(min=float(arr.min()), p25=p25, median=p50, p75=p75, max=float(arr.max()))

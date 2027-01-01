"""API endpoints: /health, /predict, /model, /stats."""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from realestate.api import main as api_main
from realestate.db.models import Base, Listing, ScrapeRun, utcnow
from realestate.model import registry
from realestate.model.train import train_model

# Places the synthetic model learns, per city -- the same names the seeded
# database rows below use, so /locations and grading see known places.
_PLACES = {
    "berlin": (
        ["Pankow", "Mitte"],
        ["Prenzlauer Berg", "Tiergarten", "Moabit"],
        ["10437", "10785"],
    ),
    "hamburg": (["Nord", "Altona"], ["Winterhude", "Ottensen"], ["20095", "22765"]),
    "leipzig": (["Nord", "Süd"], ["Gohlis", "Connewitz"], ["04155", "04277"]),
}


def _synthetic_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    cities = rng.choice(list(_PLACES), n)
    area = rng.uniform(35, 150, n)
    rates = {"berlin": 6400, "hamburg": 5200, "leipzig": 3100}
    price = area * pd.Series(cities).map(rates).to_numpy() * rng.normal(1, 0.07, n)

    def pick(slot: int) -> list[str]:
        return [str(rng.choice(_PLACES[c][slot])) for c in cities]

    return pd.DataFrame(
        {
            "expose_id": [f"e{i}" for i in range(n)],
            "city": cities,
            "district": pick(0),
            "quarter": pick(1),
            "postal_code": pick(2),
            "address": None,
            "price_eur": price,
            "living_area_sqm": area,
            "rooms": np.clip((area / 30).round(), 1, 5),
            "floor": rng.integers(0, 6, n).astype(float),
            "energy_efficiency_class": rng.choice(["A", "C", "E", None], n),
            "property_type": "apartment",
        }
    )


@pytest.fixture(autouse=True)
def _rate_limit_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main.limiter, "enabled", False)
    api_main._locations_cache.clear()  # model versions are per-second: never reuse across tests


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(registry, "_models_root", lambda: tmp_path)
    # the synthetic model sees ~100 listings per city; offer them all
    monkeypatch.setattr(api_main, "_min_city_rows", lambda: 1)
    result = train_model(_synthetic_df(), seed=1)
    registry.save(result.pipeline, metrics=result.metrics, metadata=result.metadata)

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as seed:
        for i, city in enumerate(["berlin"] * 6 + ["hamburg"] * 3 + ["leipzig"] * 2):
            seed.add(
                Listing(
                    expose_id=f"x{i}",
                    city=city,
                    price_eur=300_000 + i * 25_000,
                    living_area_sqm=60 + i,
                    listing_status="active",
                    district="Pankow" if city == "berlin" else "Nord",
                    address=(
                        "Str. 1, Prenzlauer Berg, Pankow (10437)"
                        if city == "berlin"
                        else "Nord (20095)"
                    ),
                )
            )
        seed.add(
            ScrapeRun(
                status="success",
                finished_at=utcnow(),
                listings_new=11,
                exposes_seen=11,
                cities=["berlin"],
            )
        )
        # a later dry run saved nothing, so it isn't "the last scrape"
        seed.flush()
        seed.add(ScrapeRun(status="blocked", finished_at=utcnow(), dry_run=True))
        seed.commit()

    class _Scope:
        def __enter__(self) -> Session:
            self._s = factory()
            return self._s

        def __exit__(self, *exc: object) -> None:
            self._s.close()

    monkeypatch.setattr(api_main, "session_scope", _Scope)

    with TestClient(api_main.app) as c:
        yield c
    engine.dispose()


def test_root_serves_demo_page(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Estimate price" in resp.text
    # a real form with a submit button, so that Enter sends it
    assert '<form class="card" id="form"' in resp.text
    assert '<button id="go" type="submit">' in resp.text
    # screen readers are told about the result and about errors
    assert 'id="announce" role="status"' in resp.text
    assert 'id="error" role="alert"' in resp.text
    assert "/predict" in resp.text


def test_root_accepts_head(client: TestClient) -> None:
    # Link checkers and monitors send HEAD; it must not be 405.
    resp = client.head("/")
    assert resp.status_code == 200
    assert resp.content == b""


def test_root_links_plain_language_model_card(client: TestClient) -> None:
    assert 'href="/model-card"' in client.get("/").text


class _HeadTags(HTMLParser):
    """Collects <meta> content by property/name and <link rel> hrefs."""

    def __init__(self) -> None:
        super().__init__()
        self.meta: dict[str, str] = {}
        self.links: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag == "meta" and "content" in a:
            self.meta[a.get("property") or a.get("name", "")] = a["content"]
        elif tag == "link" and "rel" in a:
            self.links[a["rel"]] = a["href"]


def _head_tags(html: str) -> _HeadTags:
    parser = _HeadTags()
    parser.feed(html)
    return parser


def test_root_has_link_preview_tags(client: TestClient) -> None:
    meta = _head_tags(client.get("/").text).meta
    for key in ("og:title", "og:description", "og:image:alt", "description"):
        assert meta.get(key), key
    assert meta["og:type"] == "website"
    assert meta["twitter:card"] == "summary_large_image"
    # Crawlers don't resolve relative URLs: these must be absolute https.
    for key in ("og:url", "og:image"):
        url = urlsplit(meta[key])
        assert url.scheme == "https" and url.netloc, f"{key} is not absolute: {meta[key]}"
    # 1200x630 (LinkedIn's recommended size) rendered at 2x for sharper text.
    assert (meta["og:image:width"], meta["og:image:height"]) == ("2400", "1260")


def test_og_image_is_served_at_the_advertised_size(client: TestClient) -> None:
    meta = _head_tags(client.get("/").text).meta
    url = urlsplit(meta["og:image"])
    resp = client.get(f"{url.path}?{url.query}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    # Crawlers cache og:image by URL: the URL must change whenever the image does.
    assert url.query == "v=" + hashlib.sha256(resp.content).hexdigest()[:10]
    png = resp.content
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])  # IHDR follows the signature
    assert (width, height) == (int(meta["og:image:width"]), int(meta["og:image:height"]))
    assert len(png) < 1_000_000  # LinkedIn's limit is 5 MB; keep previews quick
    assert client.head("/og-image.png").status_code == 200


def test_favicon_is_linked_and_served(client: TestClient) -> None:
    href = _head_tags(client.get("/").text).links["icon"]
    assert href == _head_tags(client.get("/model-card").text).links["icon"]
    resp = client.get(href)
    assert resp.status_code == 200
    # Must be exact: Caddy sends nosniff, so a wrong type means no icon.
    assert resp.headers["content-type"] == "image/svg+xml"
    assert ElementTree.fromstring(resp.content).tag == "{http://www.w3.org/2000/svg}svg"
    assert client.head(href).status_code == 200


_FONT_URL = re.compile(r"url\((/fonts/[^)]+)\)")


def test_pages_self_host_their_fonts(client: TestClient) -> None:
    # Every @font-face on both pages points at a font this app serves itself,
    # with the exact type (Caddy sends nosniff); no third-party font hosts.
    for page in ("/", "/model-card"):
        html = client.get(page).text
        urls = set(_FONT_URL.findall(html))
        assert urls, page
        assert "fonts.googleapis" not in html and "fonts.gstatic" not in html
        for url in urls:
            resp = client.get(url)
            assert resp.status_code == 200, url
            assert resp.headers["content-type"] == "font/woff2"
            assert resp.content[:4] == b"wOF2"
    for licence in ("/fonts/OFL-Fraunces.txt", "/fonts/OFL-Inter.txt"):
        resp = client.get(licence)
        assert resp.status_code == 200
        assert "SIL Open Font License" in resp.text


def test_robots_txt_allows_crawling(client: TestClient) -> None:
    resp = client.get("/robots.txt")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert resp.text == "User-agent: *\nAllow: /\n"
    assert client.head("/robots.txt").status_code == 200


def test_font_route_serves_only_bundled_files(client: TestClient) -> None:
    assert client.get("/fonts/nope.woff2").status_code == 404
    assert client.get("/fonts/..%2Fmain.py").status_code == 404
    assert client.head("/fonts/inter-latin-wght-normal.woff2").status_code == 200


def test_api_docs_load_nothing_from_other_hosts(client: TestClient) -> None:
    html = client.get("/docs").text
    assert "SwaggerUIBundle" in html
    links = re.findall(r'(?:src|href)="([^"]+)"', html)
    assert {urlsplit(link).path for link in links} == {
        "/swagger-ui/swagger-ui-bundle.js",
        "/swagger-ui/swagger-ui.css",
        "/favicon.svg",
    }
    assert not any(urlsplit(link).netloc for link in links)
    # exact types: Caddy sends nosniff
    types = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
    for link in links:
        resp = client.get(link)
        assert resp.status_code == 200, link
        assert resp.headers["content-type"].startswith(types[Path(urlsplit(link).path).suffix])
    assert client.get("/openapi.json").json()["info"]["title"] in html
    assert client.head("/docs").status_code == 200


def test_swagger_ui_is_the_published_file_with_its_licence(client: TestClient) -> None:
    # swagger-ui-dist 5.36.0 from npm; git must not touch the line endings
    published = {
        "swagger-ui-bundle.js": "b164c5a22535e40dae08c00271674a67e437ec195098c55fcedf8ffac7ac3c88",
        "swagger-ui.css": "7eb9f5a125e4bc9b3f0b71869b66d1a3d7c501f972f53d44ef91c2ae6c5bda5e",
    }
    assert api_main._SWAGGER_UI_VERSION == "5.36.0"
    for name, digest in published.items():
        assert hashlib.sha256(client.get(f"/swagger-ui/{name}").content).hexdigest() == digest
    assert "Apache License" in client.get("/swagger-ui/LICENSE.txt").text
    for name in ("NOTICE.txt", "swagger-ui-bundle.js.LICENSE.txt"):
        assert client.get(f"/swagger-ui/{name}").status_code == 200
    assert client.get("/swagger-ui/inter-latin-wght-normal.woff2").status_code == 404


def test_redoc_leads_to_the_docs(client: TestClient) -> None:
    resp = client.get("/redoc", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/docs"


def test_model_card_page(client: TestClient) -> None:
    resp = client.get("/model-card")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "How the price model works" in resp.text
    # Numbers are filled in from the live model, not hard-coded.
    assert "fetch('/model')" in resp.text
    # the range for the least a visitor can fill in, not only the narrowest one
    assert "ranges?.holdout_city_only_no_details" in resp.text
    assert client.head("/model-card").status_code == 200


def test_health_reports_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_health_accepts_head(client: TestClient) -> None:
    # Uptime monitors send HEAD; it must not be 405.
    resp = client.head("/health")
    assert resp.status_code == 200
    assert resp.content == b""


def test_predict_happy_path(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={
            "city": "berlin",
            "living_area_sqm": 90,
            "rooms": 3,
            "district": "Pankow",
            "quarter": "Prenzlauer Berg",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 150_000 < body["predicted_price_eur"] < 2_000_000
    assert body["predicted_price_per_sqm_eur"] == pytest.approx(
        body["predicted_price_eur"] / 90, rel=1e-6
    )
    assert body["typical_error_pct"] is not None
    assert body["ignored"] == []


@pytest.mark.parametrize(
    ("location", "grade"),
    [
        ({}, "holdout_city_only"),
        ({"district": "Pankow"}, "holdout_district_only"),
        # the demo page has no postal-code field: a quarter is graded without one
        ({"district": "Pankow", "quarter": "Prenzlauer Berg"}, "holdout_quarter"),
        ({"postal_code": "10405"}, "holdout"),
    ],
)
def test_typical_error_reflects_how_much_the_request_says(
    client: TestClient, location: dict, grade: str
) -> None:
    metrics = api_main.app.state.predictor.metrics
    base = {"city": "berlin", "living_area_sqm": 70, "rooms": 3, **location}

    def quoted(**details: object) -> float:
        return client.post("/predict", json={**base, **details}).json()["typical_error_pct"]

    assert quoted(energy_efficiency_class="C") == metrics[grade]["median_ape_pct"]
    assert quoted() == metrics[f"{grade}_no_details"]["median_ape_pct"]
    assert quoted(floor=2) == quoted()  # the floor alone hardly helps


def test_a_quarter_with_few_listings_quotes_its_own_error_and_range(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictor = api_main.app.state.predictor
    # as if the model had seen one or two flats in Moabit
    monkeypatch.setitem(predictor.metadata, "quarters_with_few", {"berlin": ["Moabit"]})
    base = {"city": "berlin", "living_area_sqm": 70}

    def ask(**details: object) -> dict:
        return client.post("/predict", json={**base, **details}).json()

    usual = ask(quarter="Moabit")  # no such grade in this model: the usual figure
    assert usual["typical_error_pct"] == ask(quarter="Tiergarten")["typical_error_pct"]

    band = {"level": 0.8, "n": 100, "log_low": -2.0, "log_high": 2.0}
    for grade, error in (("holdout_quarter_few", 41.0), ("holdout_quarter_few_no_details", 43.0)):
        monkeypatch.setitem(predictor.metrics, grade, {"median_ape_pct": error})
        monkeypatch.setitem(predictor.metrics["ranges"], grade, band)

    few = ask(quarter="Moabit")
    assert few["typical_error_pct"] == 43.0
    assert few["predicted_price_eur"] == usual["predicted_price_eur"]
    assert few["price_range"]["high_eur"] > 2 * usual["price_range"]["high_eur"]
    assert ask(quarter="Moabit", energy_efficiency_class="C")["typical_error_pct"] == 41.0
    # a postal code doesn't add listings to the quarter
    assert ask(quarter="Moabit", postal_code="10437")["typical_error_pct"] == 43.0
    for other in ({}, {"quarter": "Tiergarten"}, {"postal_code": "10437"}):
        assert ask(**other)["typical_error_pct"] < 40
    # one of that name elsewhere is another quarter: here, not one the model knows
    assert ask(city="hamburg", quarter="Moabit")["typical_error_pct"] < 40


def test_typical_error_falls_back_for_models_without_the_newer_grades() -> None:
    # models trained before 2026-12-21, or with too few district listings
    metrics = {"holdout": {"median_ape_pct": 12.5}, "holdout_city_only": {"median_ape_pct": 18.9}}

    def grade(**location: str) -> float:
        record = {"city": "berlin", "living_area_sqm": 70, **location}
        return metrics[api_main._grade_name(record, metrics)]["median_ape_pct"]

    assert grade(district="Pankow") == 18.9
    assert grade(quarter="Prenzlauer Berg") == 12.5
    assert grade(postal_code="10405") == 12.5
    assert grade() == 18.9


def test_price_range_brackets_the_estimate(client: TestClient) -> None:
    body = client.post("/predict", json={"city": "berlin", "living_area_sqm": 70}).json()
    band = body["price_range"]
    assert band["low_eur"] < body["predicted_price_eur"] < band["high_eur"]
    assert band["level"] == 0.8


@pytest.mark.parametrize(
    ("place", "grade"),
    [({}, "holdout_city_only_no_details"), ({"quarter": "Moabit"}, "holdout_quarter_no_details")],
)
def test_price_range_is_the_one_measured_for_that_kind_of_request(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, place: dict, grade: str
) -> None:
    # fixed widths: on synthetic data the measured ones nearly tie
    band = {"level": 0.8, "n": 100, "log_low": -0.2, "log_high": 0.3}
    other = {"level": 0.8, "n": 100, "log_low": -2.0, "log_high": 2.0}
    metrics = api_main.app.state.predictor.metrics
    monkeypatch.setitem(metrics, "ranges", dict.fromkeys(metrics["ranges"], other) | {grade: band})
    body = client.post("/predict", json={"city": "berlin", "living_area_sqm": 70, **place}).json()
    price = body["predicted_price_eur"]
    assert body["price_range"]["low_eur"] == pytest.approx(price * np.exp(-0.2), abs=501)
    assert body["price_range"]["high_eur"] == pytest.approx(price * np.exp(0.3), abs=501)


def test_models_without_ranges_still_answer() -> None:
    metrics = {"holdout": {"median_ape_pct": 12.5}}
    assert api_main._price_range(300_000, "holdout", metrics) is None


def test_only_my_website_may_read_the_api_from_a_browser(client: TestClient) -> None:
    mine = client.get("/model", headers={"Origin": "https://oganbayril.com"})
    assert mine.headers["access-control-allow-origin"] == "https://oganbayril.com"
    other = client.get("/model", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in other.headers


def test_condition_is_ignored_until_the_model_uses_it(client: TestClient) -> None:
    # accepted from day one, but reported as unused rather than silently dropped
    flat = {"city": "berlin", "living_area_sqm": 80, "rooms": 3}
    plain = client.post("/predict", json=flat).json()
    told = client.post("/predict", json={**flat, "condition": "new_build", "is_rented": False})
    assert told.status_code == 200
    assert sorted(told.json()["ignored"]) == ["condition", "is_rented"]
    assert told.json()["predicted_price_eur"] == plain["predicted_price_eur"]
    assert client.get("/model").json()["card_facts"]["used"] is False
    assert client.post("/predict", json={**flat, "condition": "shiny"}).status_code == 422


def test_demo_only_asks_for_condition_when_the_model_uses_it(client: TestClient) -> None:
    page = client.get("/").text
    assert 'id="cardFacts" hidden' in page
    assert "m.card_facts?.used" in page


def test_predict_validation_error(client: TestClient) -> None:
    resp = client.post("/predict", json={"city": "berlin", "living_area_sqm": 5000})
    assert resp.status_code == 422


@pytest.mark.parametrize("area", [1, 2, 5, 14])
def test_predict_rejects_unrealistically_small_area(client: TestClient, area: float) -> None:
    resp = client.post("/predict", json={"city": "berlin", "living_area_sqm": area})
    assert resp.status_code == 422


@pytest.mark.parametrize("area", [15, 400])
def test_predict_accepts_boundary_area(client: TestClient, area: float) -> None:
    resp = client.post("/predict", json={"city": "berlin", "living_area_sqm": area})
    assert resp.status_code == 200


@pytest.mark.parametrize("rooms", [0, 0.5, 13, 20])
def test_predict_rejects_unrealistic_room_count(client: TestClient, rooms: float) -> None:
    resp = client.post("/predict", json={"city": "berlin", "living_area_sqm": 70, "rooms": rooms})
    assert resp.status_code == 422


def test_predict_rejects_absurd_floor(client: TestClient) -> None:
    resp = client.post("/predict", json={"city": "berlin", "living_area_sqm": 70, "floor": 500})
    assert resp.status_code == 422


def test_predict_rejects_overlong_string(client: TestClient) -> None:
    resp = client.post("/predict", json={"city": "x" * 5000, "living_area_sqm": 70})
    assert resp.status_code == 422


@pytest.mark.parametrize("spelling", ["Berlin", " BERLIN ", "berlin"])
def test_predict_reads_the_city_however_it_is_written(client: TestClient, spelling: str) -> None:
    # "Berlin" used to reach the model as an unseen city and came back 67% dearer
    def price(city: str) -> float:
        body = client.post("/predict", json={"city": city, "living_area_sqm": 80}).json()
        return body["predicted_price_eur"]

    assert price(spelling) == price("berlin")


@pytest.mark.parametrize("city", ["Atlantis", "muenchen", "München"])
def test_predict_refuses_a_city_the_model_never_saw(client: TestClient, city: str) -> None:
    # Munich is a known city, but this model has no listings from it
    resp = client.post("/predict", json={"city": city, "living_area_sqm": 80})
    assert resp.status_code == 422
    error = resp.json()["detail"][0]
    assert error["loc"] == ["body", "city"]
    assert "berlin" in error["msg"]


def test_energy_class_is_read_case_insensitively(client: TestClient) -> None:
    def post(energy: str) -> object:
        return client.post(
            "/predict",
            json={"city": "berlin", "living_area_sqm": 70, "energy_efficiency_class": energy},
        )

    assert post("c").json() == post("C").json()
    assert post("a+").status_code == 200
    assert post("?").status_code == 422  # not a class: say so instead of ignoring it


def test_unknown_place_is_reported_and_not_graded_as_known(client: TestClient) -> None:
    base = {"city": "berlin", "living_area_sqm": 70}
    city_only = client.post("/predict", json=base).json()
    body = client.post("/predict", json={**base, "quarter": "Atlantis"}).json()
    assert body["ignored"] == ["quarter"]
    # priced and graded as the city-only request it effectively is
    assert body["predicted_price_eur"] == city_only["predicted_price_eur"]
    assert body["typical_error_pct"] == city_only["typical_error_pct"]
    assert body["price_range"] == city_only["price_range"]


@pytest.mark.parametrize(
    ("field", "elsewhere"),
    [("quarter", "Winterhude"), ("district", "Altona"), ("postal_code", "20095")],
)
def test_a_place_in_another_city_is_not_used(
    client: TestClient, field: str, elsewhere: str
) -> None:
    # the model knows the name, but from Hamburg
    base = {"city": "berlin", "living_area_sqm": 70}
    city_only = client.post("/predict", json=base).json()
    body = client.post("/predict", json={**base, field: elsewhere}).json()
    assert body == {**city_only, "ignored": [field]}
    in_hamburg = client.post("/predict", json={**base, "city": "hamburg", field: elsewhere})
    assert in_hamburg.json()["ignored"] == []


def test_models_without_places_per_city_still_know_their_names(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # artifacts trained before late December 2026
    monkeypatch.delitem(api_main.app.state.predictor.metadata, "places")
    base = {"city": "berlin", "living_area_sqm": 70}

    def ignored(quarter: str) -> list[str]:
        return client.post("/predict", json={**base, "quarter": quarter}).json()["ignored"]

    assert ignored("Moabit") == []
    assert ignored("Atlantis") == ["quarter"]
    assert "Prenzlauer Berg" in client.get("/locations").json()["berlin"]["quarters"]


def test_an_unloadable_model_keeps_the_site_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e.g. a model pickled by an older scikit-learn after a dependency bump
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / "model.joblib").write_bytes(b"not a pickle")
    (tmp_path / "latest.txt").write_text("v1")
    monkeypatch.setattr(registry, "_models_root", lambda: tmp_path)
    with TestClient(api_main.app) as c:
        assert c.get("/").status_code == 200
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"city": "berlin", "living_area_sqm": 70}).status_code == 503


def test_predict_is_rate_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main.limiter, "enabled", True)
    api_main.limiter.reset()
    payload = {"city": "berlin", "living_area_sqm": 70}
    codes = {client.post("/predict", json=payload).status_code for _ in range(35)}
    assert 429 in codes
    api_main.limiter.reset()


def test_routes_without_their_own_limit_get_the_default(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # default_limits only apply through SlowAPIMiddleware; /model was unlimited
    monkeypatch.setattr(api_main.limiter, "enabled", True)
    api_main.limiter.reset()
    codes = [client.get("/model").status_code for _ in range(245)]
    assert codes[0] == 200
    assert codes[-1] == 429
    api_main.limiter.reset()


def test_model_endpoint(client: TestClient) -> None:
    body = client.get("/model").json()
    assert body["feature_columns"]
    assert "holdout" in body["metrics"]
    assert set(body["cities"]) <= {"berlin", "hamburg", "leipzig"}
    assert body["model_type"] == "xgboost"
    assert body["model_label"] == "XGBoost"
    assert body["selection_reason"]
    assert body["holdout_method"] == "group"  # the synthetic rows have no first-seen dates
    assert sum(body["city_rows"].values()) == body["n_rows_total"]


def test_stats_endpoint(client: TestClient) -> None:
    body = client.get("/stats").json()
    assert body["listings_total"] == 11
    assert body["listings_seen_last_30_days"] == 11
    assert body["by_city"]["berlin"] == 6
    assert body["price_eur"]["min"] == 300_000
    assert body["last_scrape"]["status"] == "success"


def test_stats_leave_out_other_towns(client: TestClient) -> None:
    before = client.get("/stats").json()
    with api_main.session_scope() as session:
        for expose_id, district, postal_code in (
            ("other-town", "Markkleeberg", "04416"),
            ("mistyped", None, "04416"),  # the address names Leipzig: still counted
        ):
            session.add(
                Listing(
                    expose_id=expose_id,
                    city="leipzig",
                    price_eur=900_000,
                    living_area_sqm=80,
                    district=district,
                    postal_code=postal_code,
                )
            )
        session.commit()

    body = client.get("/stats").json()
    assert body["listings_total"] == before["listings_total"] + 1
    assert body["listings_seen_last_30_days"] == before["listings_seen_last_30_days"] + 1
    assert body["by_city"]["leipzig"] == before["by_city"]["leipzig"] + 1
    prices = [300_000 + i * 25_000 for i in range(11)] + [900_000]
    assert body["price_eur"]["p75"] == np.percentile(prices, 75)


def test_locations_grouped_per_city_from_real_data(client: TestClient) -> None:
    body = client.get("/locations").json()

    assert body["berlin"]["districts"] == ["Pankow"]
    assert body["berlin"]["quarters"] == ["Prenzlauer Berg"]
    # "Nord (20095)" has no street/quarter segment to parse out
    assert body["hamburg"]["districts"] == ["Nord"]
    assert body["hamburg"]["quarters"] == []
    assert body["leipzig"]["districts"] == ["Nord"]
    assert body["berlin"]["name"] == "Berlin"


def test_locations_lists_cities_by_size_with_display_names(client: TestClient) -> None:
    body = client.get("/locations").json()
    rows = client.get("/model").json()["city_rows"]
    assert list(body) == sorted(rows, key=lambda c: -rows[c])


def test_locations_hides_cities_the_model_barely_knows(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = client.get("/model").json()["city_rows"]
    # a threshold between the smallest and the largest city's count
    cutoff = max(rows.values())
    monkeypatch.setattr(api_main, "_min_city_rows", lambda: cutoff)
    body = client.get("/locations").json()
    assert list(body) == [c for c, n in rows.items() if n >= cutoff]


def test_locations_never_offer_the_city_as_its_own_district(client: TestClient) -> None:
    # a row stored before the scraper started dropping city-name "districts"
    with api_main.session_scope() as session:
        session.add(
            Listing(
                expose_id="old-row",
                city="berlin",
                price_eur=400_000,
                living_area_sqm=70,
                listing_status="active",
                district="Berlin",
                address="Tiergarten, Berlin (10785)",
            )
        )
        session.commit()

    berlin = client.get("/locations").json()["berlin"]
    assert "Berlin" not in berlin["districts"]
    assert "Tiergarten" in berlin["quarters"]


def test_locations_only_offer_places_the_model_learned(client: TestClient) -> None:
    # scraped after the model was trained: the model would ignore it
    with api_main.session_scope() as session:
        session.add(
            Listing(
                expose_id="new-row",
                city="berlin",
                price_eur=400_000,
                living_area_sqm=70,
                district="Spandau",
                address="Haselhorst, Spandau (13599)",
            )
        )
        session.commit()

    berlin = client.get("/locations").json()["berlin"]
    assert "Spandau" not in berlin["districts"]
    assert "Haselhorst" not in berlin["quarters"]
    assert "Prenzlauer Berg" in berlin["quarters"]


def test_locations_do_not_offer_a_quarter_of_another_city(client: TestClient) -> None:
    with api_main.session_scope() as session:
        session.add(
            Listing(
                expose_id="wrong-city",
                city="berlin",
                price_eur=400_000,
                living_area_sqm=70,
                address="Winterhude, Berlin (10785)",
            )
        )
        session.commit()
    assert "Winterhude" not in client.get("/locations").json()["berlin"]["quarters"]


@pytest.mark.parametrize(
    "address", ["Musterstraße 13, Berlin (13357)", "Ruhige Lage, Unter den Linden, Mitte (14055)"]
)
def test_locations_offer_real_quarters_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    # even with a model from before January 2027, which learned such names
    places = api_main.app.state.predictor.metadata["places"]["berlin"]
    wrong = address.split(", ")[-2]
    monkeypatch.setitem(places, "quarter", [*places["quarter"], wrong])
    with api_main.session_scope() as session:
        session.add(
            Listing(
                expose_id="street",
                city="berlin",
                price_eur=400_000,
                living_area_sqm=70,
                address=address,
            )
        )
        session.commit()
    assert client.get("/locations").json()["berlin"]["quarters"] == ["Prenzlauer Berg"]


def test_predict_takes_other_names_of_a_quarter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    places = api_main.app.state.predictor.metadata["places"]["berlin"]
    monkeypatch.setitem(places, "quarter", [*places["quarter"], "Schmöckwitz"])
    base = {"city": "berlin", "living_area_sqm": 70}

    def ignored(quarter: str) -> list[str]:
        return client.post("/predict", json={**base, "quarter": quarter}).json()["ignored"]

    assert ignored("Karolinenhof") == []
    assert ignored("prenzlauer berg") == []
    assert ignored("Unter den Linden") == ["quarter"]


def test_predict_503_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_models_root", lambda: tmp_path)  # empty -> no model
    with TestClient(api_main.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"city": "berlin", "living_area_sqm": 70}).status_code == 503

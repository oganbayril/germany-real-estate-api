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


def _synthetic_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    cities = rng.choice(["berlin", "hamburg", "leipzig"], n)
    area = rng.uniform(35, 150, n)
    rates = {"berlin": 6400, "hamburg": 5200, "leipzig": 3100}
    price = area * pd.Series(cities).map(rates).to_numpy() * rng.normal(1, 0.07, n)
    return pd.DataFrame(
        {
            "expose_id": [f"e{i}" for i in range(n)],
            "city": cities,
            "district": rng.choice(["A", "B", "C"], n),
            "quarter": rng.choice(["q1", "q2", "q3"], n),
            "postal_code": rng.choice(["10115", "20095", "04103"], n),
            "address": None,
            "price_eur": price,
            "living_area_sqm": area,
            "rooms": np.clip((area / 30).round(), 1, 5),
            "floor": rng.integers(0, 6, n).astype(float),
            "energy_efficiency_class": rng.choice(["A", "C", "E", None], n),
            "property_type": "apartment",
            "listing_status": "active",
        }
    )


@pytest.fixture(autouse=True)
def _rate_limit_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main.limiter, "enabled", False)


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


def test_font_route_serves_only_bundled_files(client: TestClient) -> None:
    assert client.get("/fonts/nope.woff2").status_code == 404
    assert client.get("/fonts/..%2Fmain.py").status_code == 404
    assert client.head("/fonts/inter-latin-wght-normal.woff2").status_code == 200


def test_model_card_page(client: TestClient) -> None:
    resp = client.get("/model-card")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "How the price model works" in resp.text
    # Numbers are filled in from the live model, not hard-coded.
    assert "fetch('/model')" in resp.text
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
            "district": "A",
            "quarter": "q1",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 150_000 < body["predicted_price_eur"] < 2_000_000
    assert body["predicted_price_per_sqm_eur"] == pytest.approx(
        body["predicted_price_eur"] / 90, rel=1e-6
    )
    assert body["typical_error_pct"] is not None


@pytest.mark.parametrize(
    ("location", "grade"),
    [
        ({}, "holdout_city_only"),
        ({"district": "Pankow"}, "holdout_district_only"),
        ({"district": "Pankow", "quarter": "Prenzlauer Berg"}, "holdout"),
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
    assert quoted(energy_efficiency_class="?") == quoted()  # not a class: same as unknown


def test_typical_error_falls_back_for_models_without_the_newer_grades() -> None:
    # models trained before 2026-12-21, or with too few district listings
    metrics = {"holdout": {"median_ape_pct": 12.5}, "holdout_city_only": {"median_ape_pct": 18.9}}
    base = {"city": "berlin", "living_area_sqm": 70}

    def grade(**location: str) -> float:
        body = api_main.PredictRequest(**base, **location)
        return api_main._grade_for(body, metrics)["median_ape_pct"]

    assert grade(district="Pankow") == 18.9
    assert grade(quarter="Prenzlauer Berg") == 12.5
    assert grade(postal_code="10405") == 12.5
    assert grade() == 18.9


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


def test_predict_unknown_city_still_predicts(client: TestClient) -> None:
    resp = client.post("/predict", json={"city": "Atlantis", "living_area_sqm": 80})
    assert resp.status_code == 200
    assert resp.json()["predicted_price_eur"] > 0


def test_predict_is_rate_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main.limiter, "enabled", True)
    api_main.limiter.reset()
    payload = {"city": "berlin", "living_area_sqm": 70}
    codes = {client.post("/predict", json=payload).status_code for _ in range(35)}
    assert 429 in codes
    api_main.limiter.reset()


def test_model_endpoint(client: TestClient) -> None:
    body = client.get("/model").json()
    assert body["feature_columns"]
    assert "holdout" in body["metrics"]
    assert set(body["cities"]) <= {"berlin", "hamburg", "leipzig"}
    assert body["model_type"] == "xgboost"
    assert body["model_label"] == "XGBoost"
    assert body["selection_reason"]
    assert sum(body["city_rows"].values()) == body["n_rows_total"]


def test_stats_endpoint(client: TestClient) -> None:
    body = client.get("/stats").json()
    assert body["listings_total"] == 11
    assert body["by_city"]["berlin"] == 6
    assert body["price_eur"]["min"] == 300_000
    assert body["last_scrape"]["status"] == "success"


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


def test_predict_503_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_models_root", lambda: tmp_path)  # empty -> no model
    with TestClient(api_main.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"city": "berlin", "living_area_sqm": 70}).status_code == 503

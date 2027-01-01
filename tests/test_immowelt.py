"""Immowelt parsing, verified against a saved (trimmed) search-results fixture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from realestate.scraper.base import SearchTask
from realestate.scraper.immowelt import ImmoweltSource, _num

FIXTURES = Path(__file__).parent / "fixtures" / "immowelt"


@pytest.fixture
def source(tmp_path: Path) -> ImmoweltSource:
    return ImmoweltSource(cache_path=tmp_path / "cache.json")


def _search_html() -> str:
    return (FIXTURES / "search_berlin_p1.html").read_text(encoding="utf-8")


def _sitemaps(city_slugs: list[str], per: int = 4) -> dict[str, str]:
    subs = [f"https://www.immowelt.de/sitemaps/BUY_APARTMENT_{n}/s_1.xml" for n in range(6)]
    index = (
        "<sitemapindex>"
        + "".join(f"<sitemap><loc>{s}</loc></sitemap>" for s in subs)
        + "<sitemap><loc>https://www.immowelt.de/sitemaps/RENT_APARTMENT_R/r_1.xml</loc></sitemap>"
        + "</sitemapindex>"
    )
    pages = {"https://www.immowelt.de/sitemaps/sitemap_index.xml": index}
    for j, s in enumerate(subs):
        urls = [
            f"https://www.immowelt.de/suche/kaufen/wohnung/{slug}-10115/q{j}{i}-2000{i}/nbh{j}{i}"
            for slug in city_slugs
            for i in range(per)
        ]
        pages[s] = "<urlset>" + "".join(f"<url><loc>{u}</loc></url>" for u in urls) + "</urlset>"
    return pages


# -- discovery -------------------------------------------------------------
def test_discover_filters_to_target_cities(tmp_path: Path) -> None:
    src = ImmoweltSource(cache_path=tmp_path / "c.json")
    pages = _sitemaps(["berlin", "koln", "erfurt"])
    tasks = list(src.discover(lambda url: pages[url]))
    assert {t.city for t in tasks} == {"berlin", "koeln"}  # erfurt not a target


def test_discover_respects_per_city_cap(tmp_path: Path) -> None:
    src = ImmoweltSource(
        cities=["berlin"], max_search_urls_per_city=3, cache_path=tmp_path / "c.json"
    )
    pages = _sitemaps(["berlin"], per=10)
    tasks = list(src.discover(lambda url: pages[url]))
    assert len(tasks) == 3
    assert all(t.city == "berlin" for t in tasks)


def test_discover_uses_cache_on_second_run(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    pages = _sitemaps(["berlin"], per=8)
    calls: list[str] = []

    def fetch(url: str) -> str:
        calls.append(url)
        return pages[url]

    src = ImmoweltSource(cities=["berlin"], max_search_urls_per_city=3, cache_path=cache)
    list(src.discover(fetch))
    assert calls  # walked the sitemaps
    assert cache.exists()

    calls.clear()
    src2 = ImmoweltSource(cities=["berlin"], max_search_urls_per_city=3, cache_path=cache)
    tasks = list(src2.discover(fetch))
    assert calls == []  # served entirely from cache, zero network
    assert len(tasks) == 3


def test_discover_rebuilds_when_cache_stale(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    cache.write_text(
        json.dumps({"built_at": "2000-01-01T00:00:00+00:00", "urls": [["berlin", "x"]]}), "utf-8"
    )
    pages = _sitemaps(["berlin"], per=4)
    calls: list[str] = []
    src = ImmoweltSource(cities=["berlin"], max_search_urls_per_city=3, cache_path=cache)
    list(src.discover(lambda u: (calls.append(u), pages[u])[1]))
    assert calls  # stale -> re-walked


def test_a_walk_cut_short_is_kept_for_a_day_not_the_full_cache_age(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from realestate.scraper.client import BlockedError

    cache = tmp_path / "c.json"
    pages = _sitemaps(["berlin"], per=8)
    broken = "https://www.immowelt.de/sitemaps/BUY_APARTMENT_3/s_1.xml"

    def fetch(url: str) -> str:
        if url == broken:
            raise BlockedError("403")
        return pages[url]

    src = ImmoweltSource(cities=["berlin"], cache_path=cache, cache_max_age_days=30)
    assert list(src.discover(fetch))  # still scrapes what it found
    data = json.loads(cache.read_text("utf-8"))
    assert data["complete"] is False

    # a few hours later the thin pool is reused ...
    data["built_at"] = (datetime.now(UTC) - timedelta(hours=6)).isoformat()
    cache.write_text(json.dumps(data), "utf-8")
    calls: list[str] = []
    list(src.discover(lambda u: (calls.append(u), pages[u])[1]))
    assert calls == []
    # ... but after a day it is re-walked, not kept for the 30-day cache age
    data["built_at"] = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    cache.write_text(json.dumps(data), "utf-8")
    list(src.discover(lambda u: (calls.append(u), pages[u])[1]))
    assert broken in calls
    assert json.loads(cache.read_text("utf-8"))["complete"] is True


def test_a_blocked_sitemap_index_is_not_cached(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"

    def fetch(url: str) -> str:
        raise RuntimeError("403")

    assert list(ImmoweltSource(cities=["berlin"], cache_path=cache).discover(fetch)) == []
    assert not cache.exists()  # the next run tries again instead of reading an empty pool


def test_discover_handles_multi_word_city_slugs(tmp_path: Path) -> None:
    src = ImmoweltSource(cities=["frankfurt"], cache_path=tmp_path / "c.json")
    pages = _sitemaps(["frankfurt-am-main", "frankfurt-oder"])
    tasks = list(src.discover(lambda url: pages[url]))
    assert tasks
    assert all("/frankfurt-am-main-" in t.url and t.city == "frankfurt" for t in tasks)


def test_discover_skips_new_build_search_urls(tmp_path: Path) -> None:
    # immowelt captchas /neubau/ result pages for every visitor
    cache = tmp_path / "c.json"
    neubau = "https://www.immowelt.de/suche/kaufen/wohnung/neubau/berlin-10115/mitte-10117/nbh1"
    normal = "https://www.immowelt.de/suche/kaufen/wohnung/zimmer-3/berlin-10115/mitte-10117/nbh2"
    pages = {
        "https://www.immowelt.de/sitemaps/sitemap_index.xml": (
            "<sitemapindex><sitemap><loc>https://www.immowelt.de/sitemaps/BUY_APARTMENT_X/x_1.xml"
            "</loc></sitemap></sitemapindex>"
        ),
        "https://www.immowelt.de/sitemaps/BUY_APARTMENT_X/x_1.xml": (
            f"<urlset><url><loc>{neubau}</loc></url><url><loc>{normal}</loc></url></urlset>"
        ),
    }
    src = ImmoweltSource(cities=["berlin"], cache_path=cache)
    assert [t.url for t in src.discover(lambda u: pages[u])] == [normal]

    # and a cache built before the rule drops them too, without a rebuild
    cache.write_text(
        json.dumps(
            {
                "built_at": "2999-01-01T00:00:00+00:00",
                "cities": ["berlin"],
                "urls": [["berlin", neubau], ["berlin", normal]],
            }
        ),
        "utf-8",
    )
    src = ImmoweltSource(cities=["berlin"], cache_path=cache)
    assert [t.url for t in src.discover(lambda u: pytest.fail("no network"))] == [normal]


def test_discover_skips_the_counties_around_a_city(tmp_path: Path) -> None:
    # named like the city, but the number is the key of the county around it
    base = "https://www.immowelt.de/suche/kaufen/wohnung"
    county = [
        ["leipzig", f"{base}/mit-garten/sachsen/leipzig-14729/ad06de364"],
        ["muenchen", f"{base}/zimmer-2/bayern/munchen-09184/ad06de240"],
    ]
    city = [
        ["leipzig", f"{base}/mit-garten/sachsen/leipzig-14713/ad08de1"],
        ["muenchen", f"{base}/munchen-80331/laim-80686/nbh1"],
    ]
    cache = tmp_path / "c.json"
    cache.write_text(
        json.dumps(
            {
                "built_at": "2999-01-01T00:00:00+00:00",
                "cities": ["leipzig", "muenchen"],
                "urls": county + city,
            }
        ),
        "utf-8",
    )
    src = ImmoweltSource(cities=["leipzig", "muenchen"], cache_path=cache)
    tasks = src.discover(lambda u: pytest.fail("no network"))
    assert [[t.city, t.url] for t in tasks] == city


def test_discover_rebuilds_fresh_cache_when_a_city_is_added(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    pages = _sitemaps(["berlin", "dresden"], per=4)
    list(ImmoweltSource(cities=["berlin"], cache_path=cache).discover(lambda u: pages[u]))

    calls: list[str] = []
    src = ImmoweltSource(cities=["berlin", "dresden"], cache_path=cache)
    tasks = list(src.discover(lambda u: (calls.append(u), pages[u])[1]))
    assert calls  # cache is fresh, but was never built for dresden
    assert {t.city for t in tasks} == {"berlin", "dresden"}


def test_discover_does_not_rebuild_for_a_city_with_no_urls(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    pages = _sitemaps(["berlin"], per=4)  # no hannover urls anywhere
    list(
        ImmoweltSource(cities=["berlin", "hannover"], cache_path=cache).discover(lambda u: pages[u])
    )

    calls: list[str] = []
    src = ImmoweltSource(cities=["berlin", "hannover"], cache_path=cache)
    list(src.discover(lambda u: (calls.append(u), pages[u])[1]))
    assert calls == []  # asked for already; re-walking every run would waste requests


# -- listing cards ------------------------------------------------------
def test_parse_listings_shape(source: ImmoweltSource) -> None:
    task = SearchTask(url="https://www.immowelt.de/suche/...", city="berlin")
    records = source.parse_listings(_search_html(), task)

    assert len(records) >= 5
    for r in records:
        assert len(r["expose_id"]) == 36
        assert r["url"].startswith("https://www.immowelt.de/expose/")
        assert r["city"] == "berlin"
        assert r["price_eur"] > 10_000
        assert 10 < r["living_area_sqm"] < 1000
        assert r["property_type"] == "apartment"


def test_parse_listings_first_card_values(source: ImmoweltSource) -> None:
    task = SearchTask(url="u", city="berlin")
    records = source.parse_listings(_search_html(), task)
    by_id = {r["expose_id"]: r for r in records}

    first = by_id["00000000-0000-4000-8000-000000000001"]
    assert first["price_eur"] == 170_000
    assert first["living_area_sqm"] == 45
    assert first["rooms"] == 2
    assert first["postal_code"] == "12557"
    assert first["district"] == "Treptow-Köpenick"
    assert first["energy_efficiency_class"] == "D"
    assert first["raw"]["price_per_sqm"] == pytest.approx(3777.78, abs=0.5)

    second = by_id["00000000-0000-4000-8000-000000000002"]
    assert second["price_eur"] == 310_200
    assert second["living_area_sqm"] == pytest.approx(57.4)
    assert second["floor"] == 2
    assert second["postal_code"] == "10437"


# -- private sellers ------------------------------------------------------
def _ad(listing_id: str, address: str, label: str = "") -> str:
    return (
        '<div data-testid="serp-core-classified-card-testid">'
        f'<a href="https://www.immowelt.de/expose/{listing_id}">x</a><div>{label}</div>'
        '<div data-testid="cardmfe-price-testid" aria-label="498000 €">498.000 €</div>'
        '<div data-testid="cardmfe-description-box-text-test-id">'
        "<div>Wohnung zum Kauf · provisionsfrei</div>"
        "<div>3 Zimmer · 74 m² · Geschoss 8/9</div></div>"
        f'<div data-testid="cardmfe-description-box-address">{address}</div></div>'
    )


SHORT_ID, UUID = "26example001", "00000000-0000-4000-8000-000000000201"


@pytest.mark.parametrize(
    ("address", "stored"),
    [
        ("Musterstraße 15, Laim, München (80687)", "Laim, München (80687)"),
        ("Laim, München (80687)", "Laim, München (80687)"),
        ("Musterstraße 15, München (80687)", "München (80687)"),
        ("Erika Mustermann, Tel. 0123 456789, München (80687)", "München (80687)"),
        ("München (80687)", "München (80687)"),
    ],
)
def test_private_sellers_ads_are_stored_without_the_street(
    source: ImmoweltSource, address: str, stored: str
) -> None:
    # every ad of a private-seller search was skipped for its short id, which
    # also made the page look like a layout change (1 January 2027)
    task = SearchTask(url="u", city="muenchen")
    (record,) = source.parse_listings(_ad(SHORT_ID, address), task)
    assert record["expose_id"] == SHORT_ID
    assert record["url"] == f"https://www.immowelt.de/expose/{SHORT_ID}"
    assert (record["price_eur"], record["living_area_sqm"]) == (498_000, 74)
    assert (record["floor"], record["total_floors"]) == (8, 9)
    assert record["address"] == stored
    assert record["postal_code"] == "80687"

    # some private sellers' ads have a long id and say so on the card instead
    (labelled,) = source.parse_listings(_ad(UUID, address, "Privat vom Eigentümer"), task)
    assert labelled["address"] == stored


def test_agents_ads_keep_their_address(source: ImmoweltSource) -> None:
    address = "Musterstraße 15, Laim, München (80687)"
    (record,) = source.parse_listings(
        _ad(UUID, address, "Anbieter"), SearchTask(url="u", city="muenchen")
    )
    assert record["address"] == address


# -- Oct 2026 layout ------------------------------------------------------
def test_parse_listings_2026_10_layout(source: ImmoweltSource) -> None:
    # the rooms/area/floor line lost its cardmfe-keyfacts-testid; every run
    # parsed 0 listings until the parser fell back to the unlabeled line
    html = (FIXTURES / "search_berlin_2026-10.html").read_text(encoding="utf-8")
    records = source.parse_listings(html, SearchTask(url="u", city="berlin"))
    assert len(records) == 5
    by_id = {r["expose_id"]: r for r in records}

    first = by_id["00000000-0000-4000-8000-000000000101"]
    assert first["price_eur"] == 275_000
    assert first["living_area_sqm"] == 63
    assert first["rooms"] == 3
    assert first["floor"] == 3
    assert first["postal_code"] == "10785"
    # "Tiergarten, Berlin (10785)": no district segment, so no district; unknown
    # fields are left out of the record rather than sent as None
    assert "district" not in first
    assert "energy_efficiency_class" not in first

    second = by_id["00000000-0000-4000-8000-000000000102"]
    assert second["living_area_sqm"] == pytest.approx(92.5)
    assert second["energy_efficiency_class"] == "D"


def test_seeing_a_listing_again_keeps_what_an_earlier_card_showed(
    source: ImmoweltSource, db_session: Session
) -> None:
    from realestate.db.models import Listing
    from realestate.db.repository import upsert_listing

    html = (FIXTURES / "search_berlin_2026-10.html").read_text(encoding="utf-8")
    task = SearchTask(url="u", city="berlin")
    full = {r["expose_id"]: r for r in source.parse_listings(html, task)}
    listing_id = "00000000-0000-4000-8000-000000000102"
    upsert_listing(db_session, full[listing_id])

    # the same card, seen later, shows no energy class
    later = source.parse_listings(
        html.replace('font-weight="bold">D</text>', 'font-weight="bold"></text>'), task
    )
    again = next(r for r in later if r["expose_id"] == listing_id)
    assert "energy_efficiency_class" not in again
    upsert_listing(db_session, again)

    assert db_session.query(Listing).one().energy_efficiency_class == "D"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A+", "A+"),  # was parsed as "A": the best class merged into the next one
        ("A", "A"),
        ("D", "D"),
        ("Energieeffizienzklasse A+", "A+"),
        ("Klasse: B (Bedarf)", "B"),
        ("Bedarf", None),
        (None, None),
    ],
)
def test_energy_class_parsing(text: str | None, expected: str | None) -> None:
    from realestate.scraper.immowelt import _energy_class

    assert _energy_class(text) == expected


def test_card_details_are_stored_but_not_the_advert_text(source: ImmoweltSource) -> None:
    html = (FIXTURES / "search_berlin_2026-10.html").read_text(encoding="utf-8")
    url = "https://www.immowelt.de/suche/kaufen/wohnung/balkon-terrasse/berlin-10115/x"
    records = source.parse_listings(html, SearchTask(url=url, city="berlin"))
    assert all(r["has_balcony"] is True for r in records)

    rented, sixties, first = records[:3]
    assert rented["is_rented"] is True
    assert rented["raw"]["headline"] == "Wohnung zum Kauf"
    assert sixties["year_built"] == 1965
    assert first["condition"] == "first_occupancy"
    assert "condition" not in rented  # unknown stays out, so it can't erase a known value
    assert "Gelegenheit" not in json.dumps(rented, ensure_ascii=False)  # snippet wording


def test_unparseable_cards_raise_layout_changed(source: ImmoweltSource) -> None:
    from realestate.scraper.base import LayoutChanged

    card = (
        '<div data-testid="serp-core-classified-card-testid">'
        '<a href="/expose/00000000-0000-4000-8000-000000000101">x</a>'
        '<div data-testid="cardmfe-price-testid" aria-label="275000 €">275.000 €</div>'
        "<div>no key facts anywhere</div></div>"
    )
    with pytest.raises(LayoutChanged, match="5 listing cards"):
        source.parse_listings(card * 5, SearchTask(url="u", city="berlin"))
    # a couple of odd cards on their own are normal, not a layout change
    assert source.parse_listings(card * 2, SearchTask(url="u", city="berlin")) == []


def test_page_of_project_units_is_not_a_layout_change(source: ImmoweltSource) -> None:
    # Nov/Dec 2026: niche searches (e.g. Hannover-Bemerode, ground floor) came
    # back as nothing but units of one new-build project, all linking to the
    # same /projekte/expose/ page. Skipped, and not a reason to stop the run.
    card = (
        '<div data-testid="serp-core-classified-card-testid">'
        '<a href="https://www.immowelt.de/projekte/expose/26p2v7m13ay3">x</a>'
        '<div data-testid="cardmfe-price-testid" aria-label="684000 €">684.000 €</div>'
        '<div data-testid="cardmfe-description-box-text-test-id">'
        "<div>Wohnung zum Kauf - Neubau</div><div>4 Zimmer · 126,7 m² · 3 Geschosse</div>"
        "</div></div>"
    )
    assert source.parse_listings(card * 5, SearchTask(url="u", city="hannover")) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("170000 €", 170_000.0),
        ("170.000 €", 170_000.0),
        ("1.995.000\xa0€", 1_995_000.0),
        ("271.316,85 €", 271_316.85),
        ("271316.85 €", 271_316.85),  # was read as 27,131,685
        ("271316.5 €", 271_316.5),
        ("77,6", 77.6),
        ("77.6", 77.6),
        ("1.234,5", 1234.5),
        ("auf Anfrage", None),
        (None, None),
    ],
)
def test_num_tells_decimal_points_from_thousands_dots(
    text: str | None, expected: float | None
) -> None:
    assert _num(text) == expected


@pytest.mark.parametrize(
    ("keyfacts", "rooms"), [("3,5 Zimmer · 77,6 m²", 3.5), ("3.5 Zimmer · 77.6 m²", 3.5)]
)
def test_a_price_with_cents_is_not_a_hundred_times_too_large(
    source: ImmoweltSource, keyfacts: str, rooms: float
) -> None:
    # Aug 2026: a 77.6 m² flat in Leipzig was stored at 27,131,685 €. By December
    # production had 11 like it, 10x or 100x too large.
    card = (
        '<div data-testid="serp-core-classified-card-testid">'
        '<a href="/expose/00000000-0000-4000-8000-000000000101">x</a>'
        '<div data-testid="cardmfe-price-testid" aria-label="271316.85 €">271.316,85 €</div>'
        f'<div data-testid="cardmfe-keyfacts-testid">{keyfacts}</div></div>'
    )
    [record] = source.parse_listings(card, SearchTask(url="u", city="leipzig"))
    assert record["price_eur"] == 271_316.85
    assert record["living_area_sqm"] == 77.6
    assert record["rooms"] == rooms


@pytest.mark.parametrize(
    ("address", "city", "district", "postal"),
    [
        ("Sülldorf, Hamburg (2258)", "hamburg", None, None),
        ("Schlegelstraße, Südvorstadt, Leipzig (04275 )", "leipzig", None, "04275"),
        ("Prenzlauer Berg, Pankow (10405 )", "berlin", "Pankow", "10405"),
        ("Kalbach-Riedberg, Frankfurt am Main (60438)", "frankfurt", None, "60438"),
        ("Moabit, Mitte (10553)", "berlin", "Mitte", "10553"),
    ],
)
def test_neither_the_city_nor_a_mistyped_postcode_is_a_district(
    source: ImmoweltSource, address: str, city: str, district: str | None, postal: str | None
) -> None:
    card = (
        '<div data-testid="serp-core-classified-card-testid">'
        '<a href="/expose/00000000-0000-4000-8000-000000000101">x</a>'
        '<div data-testid="cardmfe-price-testid" aria-label="300000 €">300.000 €</div>'
        '<div data-testid="cardmfe-keyfacts-testid">3 Zimmer · 70 m²</div>'
        f'<div data-testid="cardmfe-description-box-address">{address}</div></div>'
    )
    [record] = source.parse_listings(card, SearchTask(url="u", city=city))
    assert record.get("district") == district
    assert record.get("postal_code") == postal

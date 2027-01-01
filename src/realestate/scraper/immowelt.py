"""Immowelt source.

Discovery walks the site's published XML sitemaps: the sitemap index links to
per-category sub-sitemaps, and the buy/apartment ones list district- and
filter-scoped search URLs (each its own page-1 result set of ~30 listings).
The city-matching URLs are cached to a JSON file and reused for
``scrape_discovery_cache_days`` -- so most runs spend their (rate-limited,
DataDome-watched) requests only on real search pages. Each run scrapes a fresh
random slice of the pool.

We do not fetch expose pages -- Immowelt guards them with DataDome. Everything is
parsed from the search-results cards (server-rendered ``data-testid`` blocks);
verified against ``tests/fixtures/immowelt/search_berlin_p1.html``.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser, LexborNode

from realestate.cities import CITIES
from realestate.config import get_settings
from realestate.data.features import is_city_name, split_postcode
from realestate.data.quarters import official_quarter
from realestate.scraper.base import Fetcher, LayoutChanged, Record, SearchTask
from realestate.scraper.card_details import card_details, parse_floor, property_type

log = logging.getLogger(__name__)

BASE_URL = "https://www.immowelt.de"
SITEMAP_INDEX = f"{BASE_URL}/sitemaps/sitemap_index.xml"
_POOL_PER_CITY = 80  # search URLs kept per city in the discovery cache
_INCOMPLETE_CACHE_AGE = timedelta(days=1)  # see _load_pool

# our canonical city slug -> the slug Immowelt uses in URLs (see realestate.cities)
CITY_TO_IMMOWELT = {c.slug: c.immowelt_slug for c in CITIES.values()}
_IMMOWELT_TO_CITY = {v: k for k, v in CITY_TO_IMMOWELT.items()}

_LOC_RE = re.compile(r"<loc>([^<]+)</loc>")
# A listing's id in its link: a UUID, or 12 letters and digits for ads placed by
# private sellers (until January 2027 those were skipped). /projekte/expose/ links
# have ids like the short ones, but for a whole new-build project: _is_project_card
_UUID_LENGTH = 36
_EXPOSE_RE = re.compile(r"(?<!/projekte)/expose/([0-9a-f-]{36}|[0-9a-z]{12})(?![0-9a-z-])")
_PRIVATE_LABEL = "Privat vom Eigentümer"
# the city segment of a search URL, e.g. "/koln-50769/" or "/frankfurt-am-main-60308/"
_CITY_SEG_RE = re.compile(r"/([a-z]+(?:-[a-z]+)*)-\d{4,5}/")
# Search-URL path segments never worth fetching. "/neubau/" (new-build) result
# pages sit behind a DataDome captcha for every visitor, home connections
# included (checked 2026-11-29): each one cost three blocked attempts, and
# until a single blocked URL stopped being fatal, it ended the whole run.
# The other two are named like the city but cover the county around it (the
# number is the official county key, not a postal code). Listings from
# Markkleeberg, Grünwald and the like came in through them.
_SKIP_SEGMENTS = ("/neubau/", "/leipzig-14729/", "/munchen-09184/")


def _fetchable(url: str) -> bool:
    return not any(seg in url for seg in _SKIP_SEGMENTS)


_NUM_RE = re.compile(r"-?\d[\d.]*(?:,\d+)?")
_THOUSANDS_RE = re.compile(r"-?[1-9]\d{0,2}(?:\.\d{3})+")  # "271.316", "1.995.000"
_MIN_CARDS_FOR_LAYOUT_CHECK = 5
_KEYFACTS_RE = re.compile(r"\d\s*(?:Zimmer|m²)")


class ImmoweltSource:
    name = "immowelt"
    allowed_hosts = frozenset({"www.immowelt.de"})

    def __init__(
        self,
        *,
        cities: list[str] | None = None,
        max_search_urls_per_city: int = 40,
        cache_path: Path | None = None,
        cache_max_age_days: float | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.cities = [c for c in (cities or list(CITY_TO_IMMOWELT)) if c in CITY_TO_IMMOWELT]
        self.max_search_urls_per_city = max_search_urls_per_city
        settings = get_settings()
        self._cache_path = cache_path or (settings.data_dir / "immowelt_search_urls.json")
        if cache_max_age_days is None:
            cache_max_age_days = settings.scrape_discovery_cache_days
        self._cache_max_age = timedelta(days=cache_max_age_days)
        self._rng = rng or random.Random()

    # -- discovery ----------------------------------------------------------
    def discover(self, fetch: Fetcher) -> Iterator[SearchTask]:
        """Yield a fresh random slice of the cached search-URL pool.

        The pool is (re)built from the sitemaps only when the cache is missing or
        older than ``cache_max_age_days``.
        """
        pool = self._load_pool()
        if pool is None:
            pool, complete = self._build_pool(fetch)
            if pool:
                self._save_pool(pool, complete=complete)

        by_city: dict[str, list[str]] = {}
        for city, url in pool:
            by_city.setdefault(city, []).append(url)
        for city, urls in sorted(by_city.items()):
            self._rng.shuffle(urls)
            for url in urls[: self.max_search_urls_per_city]:
                yield SearchTask(url=url, city=city)

    # -- discovery cache -------------------------------------------------
    def _load_pool(self) -> list[tuple[str, str]] | None:
        try:
            data = json.loads(self._cache_path.read_text("utf-8"))
            built_at = datetime.fromisoformat(data["built_at"])
        except (OSError, KeyError, ValueError):
            return None
        # A walk that a failed fetch cut short is only kept for a day: long
        # enough not to re-walk on every run, short enough that a blocked
        # sitemap doesn't thin the pool for the whole cache age.
        max_age = self._cache_max_age if data.get("complete", True) else _INCOMPLETE_CACHE_AGE
        if datetime.now(UTC) - built_at > max_age:
            log.info("discovery cache is stale; rebuilding from sitemaps")
            return None
        # _fetchable also filters caches built before a segment was skipped
        pool = [(c, u) for c, u in data.get("urls", []) if c in self.cities and _fetchable(u)]
        # Caches from before this was recorded: the cities they have urls for.
        built_for = set(data.get("cities") or {c for c, _ in data.get("urls", [])})
        missing = set(self.cities) - built_for
        if missing:
            # a city was just added to RE_SCRAPE_CITIES: don't wait out the cache age.
            # (One that was asked for but found no urls doesn't trigger this again.)
            log.info("discovery cache was not built for %s; rebuilding", ", ".join(sorted(missing)))
            return None
        if pool:
            log.info("discovery cache hit: %d urls (built %s)", len(pool), data["built_at"][:10])
        return pool or None

    def _save_pool(self, pool: list[tuple[str, str]], *, complete: bool = True) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(
                    {
                        "built_at": datetime.now(UTC).isoformat(),
                        "cities": sorted(self.cities),
                        "complete": complete,
                        "urls": [list(p) for p in pool],
                    }
                ),
                "utf-8",
            )
        except OSError as exc:
            log.warning("could not write discovery cache %s: %s", self._cache_path, exc)

    def _build_pool(self, fetch: Fetcher) -> tuple[list[tuple[str, str]], bool]:
        """Walk the sitemaps, spreading the pool across the filter slices they
        expose. Returns the pool and whether every sitemap it needed loaded."""
        wanted = {CITY_TO_IMMOWELT[c] for c in self.cities}
        try:
            index_xml = fetch(SITEMAP_INDEX)
        except Exception as exc:  # noqa: BLE001 - discovery failure is non-fatal
            log.error("could not fetch sitemap index: %s", exc)
            return [], False

        sub_sitemaps = [
            loc for loc in _LOC_RE.findall(index_xml) if "_APARTMENT_" in loc and "RENT" not in loc
        ]
        quota = max(1, _POOL_PER_CITY // 10)
        per_city = dict.fromkeys(wanted, 0)
        seen: set[str] = set()
        pool: list[tuple[str, str]] = []
        complete = True
        for sub_url in sub_sitemaps:
            if all(n >= _POOL_PER_CITY for n in per_city.values()):
                break
            try:
                sub_xml = fetch(sub_url)
            except Exception as exc:  # noqa: BLE001
                log.warning("skipping sub-sitemap %s: %s", sub_url, exc)
                complete = False
                continue
            taken = dict.fromkeys(wanted, 0)
            for url in _LOC_RE.findall(sub_xml):
                match = _CITY_SEG_RE.search(url)
                if not match or url in seen or not _fetchable(url):
                    continue
                slug = match.group(1)
                if slug not in wanted or per_city[slug] >= _POOL_PER_CITY or taken[slug] >= quota:
                    continue
                seen.add(url)
                per_city[slug] += 1
                taken[slug] += 1
                pool.append((_IMMOWELT_TO_CITY[slug], url))
        log.info("built discovery pool: %d urls across %d cities", len(pool), len(per_city))
        for slug, n in sorted(per_city.items()):
            if n == 0:
                log.warning(
                    "no search urls found for %s (immowelt slug %r) -- check realestate/cities.py",
                    _IMMOWELT_TO_CITY[slug],
                    slug,
                )
        return pool, complete

    # -- parsing ----------------------------------------------------------
    def parse_listings(self, html: str, task: SearchTask) -> list[Record]:
        tree = LexborHTMLParser(html)
        records: dict[str, Record] = {}
        cards = tree.css("[data-testid='serp-core-classified-card-testid']")
        for card in cards:
            record = _card_record(card, task)
            if record is not None:
                records.setdefault(record["expose_id"], record)
        # A few odd cards (no price) are normal; a full page of listing cards
        # with nothing usable is the markup changing under the parser. New-build
        # project teasers (/projekte/expose/...) are skipped on purpose and don't
        # count: a niche search can be nothing but units of one project.
        listing_cards = [card for card in cards if not _is_project_card(card)]
        if len(listing_cards) >= _MIN_CARDS_FOR_LAYOUT_CHECK and not records:
            raise LayoutChanged(
                f"{len(listing_cards)} listing cards on {task.url} but none parsed -- "
                "immowelt's card markup has probably changed"
            )
        return list(records.values())


# --------------------------------------------------------------------------
# card parsing
# --------------------------------------------------------------------------
def _card_record(card: LexborNode, task: SearchTask) -> Record | None:
    link = card.css_first("a[href*='/expose/']")
    match = _EXPOSE_RE.search(link.attributes.get("href") or "") if link else None
    if match is None:
        return None
    expose_id = match.group(1)

    price = _price(card)
    keyfacts = _keyfacts_text(card)
    rooms, area = _keyfacts(keyfacts)
    floor, total_floors = parse_floor(keyfacts)
    headline = _headline(card)
    if price is None or area is None:
        return None

    address = _tid_text(card, "cardmfe-description-box-address")
    if address and (len(expose_id) != _UUID_LENGTH or _PRIVATE_LABEL in card.text()):
        address = _without_street(address, task.city)
    district, postal = _split_address(address)
    if is_city_name(district, task.city):
        district = None  # "Quarter, City (plz)" address: there is no district segment

    record = {
        "expose_id": expose_id,
        "url": f"{BASE_URL}/expose/{expose_id}",
        "city": task.city,
        "price_eur": price,
        "living_area_sqm": area,
        "rooms": rooms,
        "floor": floor,
        "total_floors": total_floors,
        "address": address,
        "district": district,
        "postal_code": postal,
        "energy_efficiency_class": _energy_class(
            _tid_text(card, "card-mfe-energy-performance-class")
        ),
        "property_type": property_type(headline),
        "raw": {
            "source": "immowelt-card",
            "price_per_sqm": round(price / area, 2) if area else None,
            "keyfacts": keyfacts,
            "headline": headline,
        },
        **card_details(
            search_url=task.url,
            headline=headline,
            keyfacts=keyfacts,
            snippet=_tid_text(card, "cardmfe-description-text-test-id"),
        ),
    }
    # A field this card doesn't show is unknown, not empty: leave it out, so
    # seeing the listing again can't erase a floor or energy class an earlier
    # card showed (the upsert writes every key it is given).
    return {key: value for key, value in record.items() if value is not None}


def _is_project_card(card: LexborNode) -> bool:
    """A unit of a new-build project: links to /projekte/expose/<project id>,
    shared by every unit of the project, so it has no listing id of its own."""
    link = card.css_first("a[href*='/expose/']")
    return link is not None and "/projekte/" in (link.attributes.get("href") or "")


def _tid_text(node: LexborNode, testid: str) -> str | None:
    found = node.css_first(f"[data-testid='{testid}']")
    if found is None:
        return None
    return re.sub(r"\s+", " ", found.text(separator=" ", strip=True)) or None


def _keyfacts_text(card: LexborNode) -> str | None:
    """The "3 Zimmer · 63 m² · 3. Geschoss" line.

    Until Oct 2026 it had its own testid; now it's an unlabeled div (hashed CSS
    class) in the description box, so fall back to the innermost element there
    that reads like key facts and isn't the price.
    """
    text = _tid_text(card, "cardmfe-keyfacts-testid")
    if text:
        return text
    box = card.css_first("[data-testid='cardmfe-description-box-text-test-id']")
    if box is None:
        return None
    for node in box.css("div, span"):
        if next(node.iter(include_text=False), None) is not None:
            continue  # not innermost
        text = re.sub(r"\s+", " ", node.text(separator=" ", strip=True))
        if "€" not in text and _KEYFACTS_RE.search(text):
            return text
    return None


def _headline(card: LexborNode) -> str | None:
    """ "Wohnung zum Kauf - Erstbezug · provisionsfrei": an unlabeled element in
    the description box, so matched on its wording."""
    box = card.css_first("[data-testid='cardmfe-description-box-text-test-id']")
    for node in box.css("div, span") if box else ():
        if next(node.iter(include_text=False), None) is None:
            text = re.sub(r"\s+", " ", node.text(separator=" ", strip=True))
            if " zum Kauf" in text:
                return text[:200]
    return None


def _price(card: LexborNode) -> float | None:
    node = card.css_first("[data-testid='cardmfe-price-testid']")
    if node is None:
        return None
    # aria-label is the plain number, e.g. "170000 €" (or "271316.85 €": see _num)
    return _num(node.attributes.get("aria-label")) or _num(node.text())


def _keyfacts(text: str | None) -> tuple[float | None, float | None]:
    if not text:
        return None, None
    rooms = _num(_search1(r"([\d.,]+)\s*Zimmer", text))
    area = _num(_search1(r"([\d.,]+)\s*m", text))
    return rooms, area


def _split_address(text: str | None) -> tuple[str | None, str | None]:
    if not text:
        return None, None
    without_postal, postal = split_postcode(text)
    # district = last comma-separated segment (the others are street / quarter)
    district = without_postal.strip(" ,").split(",")[-1].strip() or None
    return district, postal


def _without_street(address: str, city: str) -> str:
    """A private seller's address cut down to "Quarter, City (plz)".

    The street is often the seller's own home, and the part before the city is
    theirs to fill in, so nothing of it is stored but a real quarter's name.
    """
    places, postal = split_postcode(address)
    *typed, place = [part.strip() for part in places.split(",")]
    if typed and official_quarter(city, typed[-1]):
        place = f"{typed[-1]}, {place}"
    return f"{place} ({postal})" if postal else place


def _energy_class(text: str | None) -> str | None:
    if not text:
        return None
    # Not a trailing \b: after "+" there is no word boundary, so "A+" would
    # backtrack and come out as "A".
    match = re.search(r"\b([A-H]\+?)(?!\w)", text)
    return match.group(1) if match else None


# --------------------------------------------------------------------------
# scalar parsing
# --------------------------------------------------------------------------
def _search1(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None


def _num(raw: object) -> float | None:
    """The first number in ``raw``, written the German way or the plain way.

    A dot is a thousands separator in the visible text ("271.316,85 €") but a
    decimal point in a machine-written label ("271316.85 €"). Dropping it there
    makes a price with cents 100x too large. It separates thousands only if a
    decimal comma follows or every group after it has exactly three digits.
    """
    if raw is None:
        return None
    if isinstance(raw, int | float):
        return float(raw)
    match = _NUM_RE.search(str(raw))
    if not match:
        return None
    token = match.group(0)
    if "," in token or _THOUSANDS_RE.fullmatch(token):
        token = token.replace(".", "").replace(",", ".")
    try:
        return float(token)
    except ValueError:
        return None

"""Immowelt source.

Discovery walks the site's published XML sitemaps: the sitemap index links to
per-category sub-sitemaps, and the buy/apartment ones list search URLs, one per
place and filter ("3 rooms in Neukölln"), each its own page of ~30 listings. The
ones for a real quarter of our cities, or for a whole city, are cached to a JSON
file and reused for ``scrape_discovery_cache_days``, so most runs spend their
(rate-limited, DataDome-watched) requests only on real search pages. Which of
them a run opens is decided in ``realestate.scraper.rotation``.

We do not fetch expose pages -- Immowelt guards them with DataDome. Everything is
parsed from the search-results cards (server-rendered ``data-testid`` blocks);
verified against ``tests/fixtures/immowelt/search_berlin_p1.html``.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser, LexborNode

from realestate.cities import CITIES
from realestate.config import get_settings
from realestate.data.features import is_city_name, quarter_from_address, split_postcode
from realestate.data.quarters import official_quarter, quarter_from_link
from realestate.scraper.base import Fetcher, LayoutChanged, Record, SearchTask
from realestate.scraper.card_details import card_details, parse_floor, property_type
from realestate.scraper.rotation import PageLog, SearchPage, choose_pages, count_quarters

log = logging.getLogger(__name__)

BASE_URL = "https://www.immowelt.de"
SITEMAP_INDEX = f"{BASE_URL}/sitemaps/sitemap_index.xml"
_INCOMPLETE_CACHE_AGE = timedelta(days=1)  # see _is_current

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
# A search URL: filters (and sometimes the state), the city, the quarter if it is
# for one, and an id whose letters say what kind of place it is, e.g.
# ".../wohnung/zimmer-3/berlin-10115/karlshorst-10318/nbh2de123" or
# ".../wohnung/mit-garten/sachsen/leipzig-04103/ad08de1".
_SEARCH_URL_RE = re.compile(
    r"/suche/kaufen/wohnung/(?P<filters>(?:[^/]+/)*?)(?P<city>[a-z]+(?:-[a-z]+)*)-\d{4,5}/"
    r"(?:(?P<place>[^/]+)-\d{4,5}/)?(?P<kind>[a-z]+\d*)de\d+/?$"
)
# Searches never worth fetching. "neubau" (new-build) result pages sit behind a
# DataDome captcha for every visitor, home connections included (checked
# 2026-11-29): each one cost three blocked attempts, and until a single blocked
# URL stopped being fatal, it ended the whole run. The others show few flats, and
# unusual ones: a fifth of the pages opened until January 2027, for 6% of the
# new listings.
_SKIP_FILTERS = frozenset({"neubau", "penthouse", "loft", "zimmer-5"})
_COUNTY = "ad06"  # named like the city, but for the county around it
_QUARTER = "nbh"  # the other pages with a place are for boroughs

# The apartment sub-sitemaps, in the order they are walked: unfiltered, then
# those with a page per quarter, then those that only cover boroughs and cities.
# Any others come last, so a renamed one is still found.
_SITEMAP_ORDER = (
    "_APARTMENT_INVESTMENT-NEW-BUILD-PROJECTED-RESALE/",
    "_ROOMS-MIN3-",
    "_ROOMS-MIN2-",
    "_ROOMS-MIN1-",
    "_ROOMS-MIN4-",
    "_WITH-BALCONY",
    "_WITH-PARKING",
    "_YEARCONSTRUC",
    "_NEED-OF-RENOVATION",
    "_WITH-COMMISSION-FREE",
    "_WITH-GARDEN",
    "_PRIVATE",
)
_SKIP_SITEMAPS = ("RENT", "_PENTHOUSE", "_LOFT", "_ROOMS-MIN5-", "_APARTMENT_NEW-BUILD/")
# At 2-4 minutes each, about 40 minutes on top of a run's own 3-4 hours (the
# systemd unit stops a run after 5).
_MAX_SITEMAPS = 14


def _sitemap_rank(url: str) -> tuple[int, int]:
    known = (i for i, part in enumerate(_SITEMAP_ORDER) if part in url)
    return next(known, len(_SITEMAP_ORDER)), len(url)


def _search_pages(urls: Iterable[str], cities: Iterable[str]) -> list[SearchPage]:
    """The pages worth opening: of one of ``cities``, for all of it or for one
    of its real quarters."""
    wanted = set(cities)
    pages: dict[str, tuple[SearchPage, bool]] = {}
    for url in urls:
        match = _SEARCH_URL_RE.search(url)
        city = _IMMOWELT_TO_CITY.get(match["city"]) if match else None
        if match is None or city not in wanted or match["kind"] == _COUNTY:
            continue
        filters = match["filters"].split("/")[:-1]
        if not _SKIP_FILTERS.isdisjoint(filters):
            continue
        quarter = quarter_from_link(city, match["place"]) if match["place"] else None
        if match["place"] and quarter is None:
            continue  # a borough, or a name that isn't a quarter's
        page = SearchPage(url, city, quarter, filtered=bool(filters))
        pages[url] = page, match["kind"].startswith(_QUARTER)
    # A borough named after one of its quarters ("Neukölln") is the wider area:
    # only used where the quarter has no page of its own.
    own = {(page.city, page.quarter) for page, for_quarter in pages.values() if for_quarter}
    return [
        page
        for page, for_quarter in pages.values()
        if page.quarter is None or for_quarter or (page.city, page.quarter) not in own
    ]


_NUM_RE = re.compile(r"-?\d[\d.]*(?:,\d+)?")
_THOUSANDS_RE = re.compile(r"-?[1-9]\d{0,2}(?:\.\d{3})+")  # "271.316", "1.995.000"
_MIN_CARDS_FOR_LAYOUT_CHECK = 5
_KEYFACTS_RE = re.compile(r"\d\s*(?:Zimmer|m²)")
# "Wohnung kaufen in Berlin - 10.028 Angebote ab 1.200 Euro | immowelt"; a
# quarter with only a few ads has no number there
_TITLE_COUNT_RE = re.compile(r"(\d[\d.]*) Angebot")
_FULL_PAGE = 25  # cards; a full page has 30


class ImmoweltSource:
    name = "immowelt"
    allowed_hosts = frozenset({"www.immowelt.de"})

    def __init__(
        self,
        *,
        cities: list[str] | None = None,
        max_search_urls_per_city: int = 40,
        listings: Mapping[tuple[str, str], int] | None = None,
        cache_path: Path | None = None,
        cache_max_age_days: float | None = None,
        page_log_path: Path | None = None,
        dry_run: bool = False,
        rng: random.Random | None = None,
    ) -> None:
        """``max_search_urls_per_city`` is an average: cities with more quarters
        get more pages. ``listings`` says how many listings are stored per
        (city, quarter). A dry run stores none, so it doesn't use up the pages'
        turns either."""
        self.cities = [c for c in (cities or list(CITY_TO_IMMOWELT)) if c in CITY_TO_IMMOWELT]
        self.max_search_urls_per_city = max_search_urls_per_city
        self._listings = listings or {}
        settings = get_settings()
        self._cache_path = cache_path or (settings.data_dir / "immowelt_search_urls.json")
        if cache_max_age_days is None:
            cache_max_age_days = settings.scrape_discovery_cache_days
        self._cache_max_age = timedelta(days=cache_max_age_days)
        self._page_log = PageLog(
            page_log_path or self._cache_path.with_name("immowelt_page_log.json"),
            read_only=dry_run,
        )
        self._rng = rng or random.Random()
        self._pages: dict[str, SearchPage] = {}

    # -- discovery ----------------------------------------------------------
    def discover(self, fetch: Fetcher) -> Iterator[SearchTask]:
        """Yield this run's search pages.

        The sitemaps are only walked when the cache of search pages is missing
        or older than ``cache_max_age_days``.
        """
        pages = self._known_pages(fetch)
        self._pages = {page.url: page for page in pages}
        chosen = choose_pages(
            pages,
            self._page_log,
            pages_per_city=self.max_search_urls_per_city,
            listings=self._listings,
            rng=self._rng,
            now=datetime.now(UTC),
        )
        log.info("opening %d search pages; %s", len(chosen), self.progress())
        for page in chosen:
            self._page_log.mark_opened(page, datetime.now(UTC))
            yield SearchTask(url=page.url, city=page.city)

    def progress(self) -> str:
        """For the run's log and mail: how far the first round has come."""
        counted, every = count_quarters(self._pages.values(), self._page_log)
        return f"quarters visited so far: {counted} of {every}"

    # -- discovery cache -------------------------------------------------
    def _known_pages(self, fetch: Fetcher) -> list[SearchPage]:
        cache = self._read_cache()
        known = _search_pages(cache["pages"], self.cities) if cache else []
        if cache and known and self._is_current(cache):
            log.info("discovery cache hit: %d pages (built %s)", len(known), cache["built_at"][:10])
            return known
        found, complete = self._walk_sitemaps(fetch)
        # Pages from the last walk stand in for what didn't load this time.
        pages = (
            found
            if complete and found
            else list({page.url: page for page in [*known, *found]}.values())
        )
        if found:  # otherwise the next run tries again
            self._save_cache(pages, complete=complete)
        for city in self.cities:
            if not any(page.city == city for page in pages):
                log.warning(
                    "no search pages found for %s (immowelt slug %r) -- check realestate/cities.py",
                    city,
                    CITY_TO_IMMOWELT[city],
                )
        return pages

    def _read_cache(self) -> dict | None:
        """None if there is none, or it is from before January 2027, when it
        held only a few pages per city (under another key)."""
        try:
            data = json.loads(self._cache_path.read_text("utf-8"))
            datetime.fromisoformat(data["built_at"])
            return data if isinstance(data["pages"], list) else None
        except (OSError, KeyError, ValueError, TypeError):
            return None

    def _is_current(self, cache: dict) -> bool:
        # A walk that a failed fetch cut short is only kept for a day: long
        # enough not to re-walk on every run, short enough that a blocked
        # sitemap doesn't thin the pool for the whole cache age.
        max_age = self._cache_max_age if cache["complete"] else _INCOMPLETE_CACHE_AGE
        if datetime.now(UTC) - datetime.fromisoformat(cache["built_at"]) > max_age:
            log.info("discovery cache is stale; rebuilding from sitemaps")
            return False
        missing = set(self.cities) - set(cache["cities"])
        if missing:
            # a city was just added to RE_SCRAPE_CITIES: don't wait out the cache age.
            # (One that was asked for but found no urls doesn't trigger this again.)
            log.info("discovery cache was not built for %s; rebuilding", ", ".join(sorted(missing)))
            return False
        return True

    def _save_cache(self, pages: list[SearchPage], *, complete: bool) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(
                    {
                        "built_at": datetime.now(UTC).isoformat(),
                        "cities": sorted(self.cities),
                        "complete": complete,
                        "pages": [page.url for page in pages],
                    }
                ),
                "utf-8",
            )
        except OSError as exc:
            log.warning("could not write discovery cache %s: %s", self._cache_path, exc)

    def _walk_sitemaps(self, fetch: Fetcher) -> tuple[list[SearchPage], bool]:
        """The search pages the sitemaps list, and whether every sitemap loaded."""
        try:
            index_xml = fetch(SITEMAP_INDEX)
        except Exception as exc:  # noqa: BLE001 - discovery failure is non-fatal
            log.error("could not fetch sitemap index: %s", exc)
            return [], False
        sub_sitemaps = [
            loc
            for loc in _LOC_RE.findall(index_xml)
            if "_APARTMENT_" in loc and not any(part in loc for part in _SKIP_SITEMAPS)
        ]
        urls: list[str] = []
        complete = True
        for sub_url in sorted(sub_sitemaps, key=_sitemap_rank)[:_MAX_SITEMAPS]:
            try:
                urls += _LOC_RE.findall(fetch(sub_url))
            except Exception as exc:  # noqa: BLE001
                log.warning("skipping sub-sitemap %s: %s", sub_url, exc)
                complete = False
        pages = _search_pages(urls, self.cities)
        log.info("found %d search pages in the sitemaps", len(pages))
        return pages, complete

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
        self._count_offers(task, tree, cards, records.values())
        return list(records.values())

    def _count_offers(
        self,
        task: SearchTask,
        tree: LexborHTMLParser,
        cards: list[LexborNode],
        records: Iterable[Record],
    ) -> None:
        """Note how many ads the page's quarter has that we could store.

        The title counts all ads of the search, also units of new-build projects,
        which are skipped, and ads of other quarters (on a borough's page). So
        that number is scaled by the share of cards that are neither.
        """
        page = self._pages.get(task.url)
        title = tree.css_first("title")
        if page is None or page.quarter is None or page.filtered or title is None:
            return
        if "kaufen" not in title.text():
            return  # not a results page
        usable = sum(
            quarter_from_address(record.get("address"), page.city) == page.quarter
            for record in records
        )
        match = _TITLE_COUNT_RE.search(title.text())
        total = _num(match[1]) if match else None
        if total and total > len(cards) >= _FULL_PAGE:
            # never 0: the ads beyond the first page may well be usable
            usable = max(1, round(total * usable / len(cards)))
        self._page_log.note_offers(page, usable, datetime.now(UTC))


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

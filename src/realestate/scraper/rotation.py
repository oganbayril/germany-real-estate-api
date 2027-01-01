"""Which search pages a run opens.

A search page shows only the first ~30 ads of its search, so what is learned
about a city depends on which pages get opened. Each run mixes two kinds:

- Most pages go to single quarters, in turn. The cities share them by their
  number of quarters, so that every quarter comes round equally often.
- The rest are citywide searches ("with parking", "3 rooms"), which bring in new
  ads from anywhere in the city.

Within a city, the next quarter is the first of:

1. one never looked at, those with the fewest stored listings first
2. one whose ads were last counted more than ``RECOUNT_AFTER`` ago
3. the one most under-represented in the database: the smallest ratio of stored
   listings to ads on offer. (Dividing both by the city's totals, to compare the
   quarter's share of our listings with its share of the ads, gives the same order.)

Small quarters fit on one page, so they drop to the end of 3. after a visit and
wait for their recount; the large ones move up until they have caught up.

What a run needs to remember is in ``PageLog``, a small JSON file. Losing it
only means that the quarters are counted again from the start.
"""

from __future__ import annotations

import json
import logging
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

CITYWIDE_SHARE = 0.3
# A page opened again within a week had about 1 new ad on it, after 1-2 weeks 2,
# after 3 weeks or more 4; a page opened for the first time had 6-7.
PAGE_REST = timedelta(days=14)
# For a large quarter's other pages ("3 rooms in Neukölln"), and so that a
# quarter that never catches up can't take a place in every run.
QUARTER_REST = timedelta(days=7)
RECOUNT_AFTER = timedelta(days=56)


@dataclass(frozen=True)
class SearchPage:
    url: str
    city: str
    quarter: str | None = None  # None: the whole city
    filtered: bool = False  # shows only some of the ads, e.g. those with parking


@dataclass
class _Entry:
    opened: datetime
    offers: int | None = None  # ads the page's quarter had when last counted
    counted: datetime | None = None


class PageLog:
    """When each page was last opened, and how many ads its quarter had."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._path = path
        self._read_only = read_only
        self._entries = _read_entries(path)

    def opened(self, page: SearchPage) -> datetime | None:
        entry = self._entries.get(page.url)
        return entry.opened if entry else None

    def offers(self, page: SearchPage) -> int | None:
        entry = self._entries.get(page.url)
        return entry.offers if entry else None

    def counted(self, page: SearchPage) -> datetime | None:
        entry = self._entries.get(page.url)
        return entry.counted if entry else None

    def mark_opened(self, page: SearchPage, now: datetime) -> None:
        """Called before the page is fetched: one that fails has had its turn
        too, or it would come first in every run."""
        entry = self._entries.setdefault(page.url, _Entry(opened=now))
        entry.opened = now
        self._save()

    def note_offers(self, page: SearchPage, offers: int, now: datetime) -> None:
        entry = self._entries.setdefault(page.url, _Entry(opened=now))
        entry.offers, entry.counted = offers, now
        self._save()

    def _save(self) -> None:
        if self._read_only:
            return
        data = {
            url: {
                "opened": e.opened.isoformat(),
                "offers": e.offers,
                "counted": e.counted.isoformat() if e.counted else None,
            }
            for url, e in self._entries.items()
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # a run killed while writing must not leave half a file behind
            partial = self._path.with_suffix(".tmp")
            partial.write_text(json.dumps(data), "utf-8")
            os.replace(partial, self._path)
        except OSError as exc:
            log.warning("could not write %s: %s", self._path, exc)


def _read_entries(path: Path) -> dict[str, _Entry]:
    try:
        return {
            url: _Entry(
                opened=datetime.fromisoformat(e["opened"]),
                offers=e["offers"],
                counted=datetime.fromisoformat(e["counted"]) if e["counted"] else None,
            )
            for url, e in json.loads(path.read_text("utf-8")).items()
        }
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        log.warning("could not read %s, starting over: %r", path, exc)
        return {}


def choose_pages(
    pages: Iterable[SearchPage],
    page_log: PageLog,
    *,
    pages_per_city: int,
    listings: Mapping[tuple[str, str], int],
    rng: random.Random,
    now: datetime,
) -> list[SearchPage]:
    """The pages of one run: ``pages_per_city`` on average over the cities.

    ``listings`` is how many listings are stored per (city, quarter).
    """
    citywide: dict[str, list[SearchPage]] = defaultdict(list)
    quarters: dict[str, dict[str, list[SearchPage]]] = defaultdict(lambda: defaultdict(list))
    for page in pages:
        if page.quarter is None:
            citywide[page.city].append(page)
        else:
            quarters[page.city][page.quarter].append(page)

    cities = sorted({*citywide, *quarters})
    for_citywide = round(pages_per_city * CITYWIDE_SHARE)
    for_quarters = _share_out(
        (pages_per_city - for_citywide) * len(cities), {c: len(quarters[c]) for c in cities}
    )

    chosen: list[SearchPage] = []
    for city in cities:
        in_turn = _quarters_in_turn(quarters[city], page_log, listings, rng, now)
        wide = _longest_unopened_first(citywide[city], page_log, rng)
        n = for_quarters[city]
        picked = in_turn[:n] + wide[:for_citywide]
        # one kind may have too few pages to open; the other makes up for it
        spare = wide[for_citywide:] + in_turn[n:]
        chosen += picked + spare[: n + for_citywide - len(picked)]
    # mixed, so that a run cut short doesn't always miss the same cities
    rng.shuffle(chosen)
    return chosen


def count_quarters(pages: Iterable[SearchPage], page_log: PageLog) -> tuple[int, int]:
    """How many quarters have had their ads counted, and how many there are."""
    every = {(p.city, p.quarter) for p in pages if p.quarter}
    counted = {(p.city, p.quarter) for p in pages if p.quarter and page_log.counted(p)}
    return len(counted), len(every)


def _quarters_in_turn(
    quarters: Mapping[str, list[SearchPage]],
    page_log: PageLog,
    listings: Mapping[tuple[str, str], int],
    rng: random.Random,
    now: datetime,
) -> list[SearchPage]:
    """The next page of every quarter that may be opened, most urgent first."""
    turns: list[tuple[tuple[int, float, float], SearchPage]] = []
    for quarter, pages in quarters.items():
        opened = [t for p in pages if (t := page_log.opened(p))]
        if opened and now - max(opened) < QUARTER_REST:
            continue
        rested = [
            p
            for p in _longest_unopened_first(pages, page_log, rng)
            if (t := page_log.opened(p)) is None or now - t >= PAGE_REST
        ]
        # Only an unfiltered page counts the quarter's ads. A quarter can have
        # several, when Immowelt lists parts of it separately.
        countable = [p for p in rested if not p.filtered]
        never = [p for p in countable if page_log.counted(p) is None]
        outdated = [p for p in countable if (t := page_log.counted(p)) and now - t >= RECOUNT_AFTER]
        stored = listings.get((pages[0].city, quarter), 0)
        offers = sum(page_log.offers(p) or 0 for p in pages)
        if never:
            turns.append(((1, stored, rng.random()), never[0]))
        elif outdated:
            oldest = min(page_log.counted(p).timestamp() for p in outdated)
            turns.append(((2, oldest, rng.random()), outdated[0]))
        elif rested and all(p.filtered for p in pages):
            # Can't be counted, so simply in turn. No quarter is like this now;
            # it keeps them all visited if Immowelt changes its links.
            turns.append(((2, max(t.timestamp() for t in opened) if opened else 0, 0), rested[0]))
        elif rested and offers:
            turns.append(((3, stored / offers, rng.random()), rested[0]))
        # else: nothing to open yet, or no ads there; the recount will tell
    return [page for _, page in sorted(turns, key=lambda turn: turn[0])]


def _longest_unopened_first(
    pages: Iterable[SearchPage], page_log: PageLog, rng: random.Random
) -> list[SearchPage]:
    """Never opened ones first, in random order."""

    def key(page: SearchPage) -> tuple[float, float]:
        opened = page_log.opened(page)
        return (opened.timestamp() if opened else 0.0, rng.random())

    return sorted(pages, key=key)


def _share_out(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` in proportion to ``weights``, in whole numbers."""
    whole = sum(weights.values())
    if not whole:  # no quarter pages at all: evenly
        weights, whole = dict.fromkeys(weights, 1), len(weights)
    exact = {key: total * weight / whole for key, weight in weights.items()}
    shares = {key: int(value) for key, value in exact.items()}
    by_remainder = sorted(exact, key=lambda key: shares[key] - exact[key])
    for key in by_remainder[: total - sum(shares.values())]:
        shares[key] += 1
    return shares

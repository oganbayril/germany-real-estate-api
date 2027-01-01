"""Which search pages a run opens (realestate.scraper.rotation)."""

from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from realestate.scraper.rotation import (
    PAGE_REST,
    QUARTER_REST,
    RECOUNT_AFTER,
    PageLog,
    SearchPage,
    choose_pages,
    count_quarters,
)

NOW = datetime(2027, 1, 4, 6, tzinfo=UTC)
LONG_AGO = NOW - timedelta(days=30)


def _page(quarter: str | None, search: str = "", city: str = "berlin") -> SearchPage:
    return SearchPage(f"{city}/{quarter}/{search}", city, quarter, filtered=bool(search))


@pytest.fixture
def page_log(tmp_path: Path) -> PageLog:
    return PageLog(tmp_path / "log.json")


def _visited(page_log: PageLog, page: SearchPage, when: datetime, offers: int | None) -> None:
    page_log.mark_opened(page, when)
    if offers is not None:
        page_log.note_offers(page, offers, when)


def _choose(pages: list[SearchPage], page_log: PageLog, n: int, **kwargs) -> list[SearchPage]:
    defaults = {"listings": {}, "rng": random.Random(0), "now": NOW}
    return choose_pages(pages, page_log, pages_per_city=n, **(defaults | kwargs))


def _first(pages: list[SearchPage], page_log: PageLog, **kwargs) -> str | None:
    """The quarter whose turn is next."""
    chosen = _choose(pages, page_log, 1, **kwargs)
    return chosen[0].quarter if chosen else None


def test_quarters_never_looked_at_come_first_fewest_listings_first(page_log: PageLog) -> None:
    wedding, mitte, buch = _page("Wedding"), _page("Mitte"), _page("Buch")
    _visited(page_log, wedding, LONG_AGO, offers=500)  # hardly any of them stored
    listings = {("berlin", "Mitte"): 40, ("berlin", "Buch"): 2}

    assert _first([wedding, mitte, buch], page_log, listings=listings) == "Buch"
    assert _first([wedding, mitte], page_log, listings=listings) == "Mitte"


def test_the_most_under_represented_quarter_comes_first(page_log: PageLog) -> None:
    # not the one with the fewest listings: what counts is how many it has for
    # the number of ads there
    pages = {name: _page(name) for name in ("Mitte", "Buch", "Wedding")}
    for name, offers in {"Mitte": 400, "Buch": 10, "Wedding": 100}.items():
        _visited(page_log, pages[name], LONG_AGO, offers)
    listings = {("berlin", "Mitte"): 80, ("berlin", "Buch"): 9, ("berlin", "Wedding"): 50}

    chosen = []
    while pages:
        chosen.append(_first(list(pages.values()), page_log, listings=listings))
        del pages[chosen[-1]]
    assert chosen == ["Mitte", "Wedding", "Buch"]  # 0.2, 0.5, 0.9


def test_an_old_count_is_redone_before_the_ratio_decides(page_log: PageLog) -> None:
    full, empty = _page("Mitte"), _page("Buch")
    _visited(page_log, full, LONG_AGO, offers=400)
    _visited(page_log, empty, NOW - RECOUNT_AFTER, offers=0)
    assert _first([full, empty], page_log) == "Buch"


def test_a_quarter_without_ads_waits_for_its_recount(page_log: PageLog) -> None:
    empty = _page("Buch")
    _visited(page_log, empty, LONG_AGO, offers=0)
    assert _first([empty], page_log) is None


def test_a_page_that_failed_has_had_its_turn(page_log: PageLog) -> None:
    broken = _page("Buch")
    page_log.mark_opened(broken, NOW)  # and no count came of it
    later = NOW + PAGE_REST
    assert _first([broken], page_log, now=later - timedelta(hours=1)) is None
    assert _first([broken], page_log, now=later) == "Buch"


def test_a_large_quarter_goes_on_with_its_other_pages(page_log: PageLog) -> None:
    every, three_rooms = _page("Mitte"), _page("Mitte", "zimmer-3")
    _visited(page_log, every, NOW, offers=400)

    soon = NOW + QUARTER_REST
    assert _choose([every, three_rooms], page_log, 1, now=soon - timedelta(hours=1)) == []
    assert _choose([every, three_rooms], page_log, 1, now=soon) == [three_rooms]


def test_a_quarter_listed_in_parts_has_each_part_counted(page_log: PageLog) -> None:
    north, south = _page("Sachsenhausen"), SearchPage("south", "berlin", "Sachsenhausen")
    _visited(page_log, north, LONG_AGO, offers=10)
    assert _choose([north, south], page_log, 1) == [south]

    other = _page("Mitte")
    _visited(page_log, south, LONG_AGO, offers=90)
    _visited(page_log, other, LONG_AGO, offers=100)
    listings = {("berlin", "Sachsenhausen"): 20, ("berlin", "Mitte"): 30}
    # 20 of 100, not 20 of 10
    assert _first([north, south, other], page_log, listings=listings) == "Sachsenhausen"


def test_quarters_that_cant_be_counted_take_turns(page_log: PageLog) -> None:
    pages = [_page(f"q{i}", search) for i in range(6) for search in ("zimmer-2", "zimmer-3")]
    opened = []
    for run in range(3):
        now = NOW + timedelta(days=run * 7)
        for page in _choose(pages, page_log, 2, now=now):
            page_log.mark_opened(page, now)
            opened.append(page.quarter)
    assert len(set(opened)) == 6


def test_cities_share_the_pages_by_their_number_of_quarters(page_log: PageLog) -> None:
    sizes = {"berlin": 60, "hamburg": 30, "muenchen": 10}
    pages = [_page(f"q{i}", city=city) for city, n in sizes.items() for i in range(n)]
    pages += [_page(None, f"filter-{i}", city=city) for city in sizes for i in range(8)]

    chosen = _choose(pages, page_log, 10)
    assert len(chosen) == 30
    assert Counter(p.city for p in chosen if p.quarter is None) == dict.fromkeys(sizes, 3)
    # 21 pages for 100 quarters
    assert Counter(p.city for p in chosen if p.quarter) == {"berlin": 13, "hamburg": 6} | {
        "muenchen": 2
    }


def test_one_kind_of_page_makes_up_for_too_few_of_the_other(page_log: PageLog) -> None:
    citywide = [_page(None, f"filter-{i}") for i in range(10)]
    quarters = [_page(f"q{i}") for i in range(10)]
    assert len(_choose(citywide, page_log, 7)) == 7
    assert len(_choose(quarters, page_log, 7)) == 7
    assert len(_choose(citywide + quarters[:2], page_log, 7)) == 7
    assert _choose([], page_log, 7) == []


def test_citywide_pages_take_turns(page_log: PageLog) -> None:
    pages = [_page(None, f"filter-{i}") for i in range(6)]
    opened: list[SearchPage] = []
    for run in range(3):
        for page in _choose(pages, page_log, 2, now=NOW + timedelta(days=run)):
            page_log.mark_opened(page, NOW + timedelta(days=run))
            opened.append(page)
    assert set(opened) == set(pages)


def test_every_quarter_keeps_coming_round(tmp_path: Path) -> None:
    """Half a year unattended: no run comes up short and no quarter is forgotten,
    with some that never catch up, some without ads and some that always fail."""
    quarters = [f"q{i}" for i in range(60)]
    pages = [_page(q, search) for q in quarters for search in ("", "zimmer-2", "zimmer-3")]
    pages += [_page(None, f"filter-{i}") for i in range(12)]
    log = PageLog(tmp_path / "log.json", read_only=True)
    last = dict.fromkeys(quarters, NOW)
    longest = timedelta(0)
    for run in range(78):
        now = NOW + timedelta(days=run * 7 / 3)
        chosen = _choose(pages, log, 7, now=now, rng=random.Random(run))
        assert len(chosen) == 7
        for page in chosen:
            log.mark_opened(page, now)
            if page.quarter is None:
                continue
            number = int(page.quarter[1:])
            if not page.filtered and number % 10 != 9:
                log.note_offers(page, 0 if number % 10 == 8 else number * 10, now)
            longest = max(longest, now - last[page.quarter])
            last[page.quarter] = now
    assert longest < timedelta(weeks=10)
    assert all(NOW + timedelta(days=182) - t < timedelta(weeks=10) for t in last.values())


def test_the_log_is_kept_between_runs(tmp_path: Path) -> None:
    path = tmp_path / "data" / "log.json"
    page, failed = _page("Mitte"), _page("Buch")
    _visited(PageLog(path), page, NOW, offers=12)
    PageLog(path).mark_opened(failed, NOW)

    again = PageLog(path)
    assert (again.opened(page), again.offers(page), again.counted(page)) == (NOW, 12, NOW)
    assert (again.opened(failed), again.offers(failed), again.counted(failed)) == (NOW, None, None)
    assert count_quarters([page, failed, _page("Mitte", "zimmer-3"), _page(None)], again) == (1, 2)


def test_opening_a_page_again_keeps_its_count(page_log: PageLog) -> None:
    page = _page("Mitte")
    _visited(page_log, page, LONG_AGO, offers=12)
    page_log.mark_opened(page, NOW)
    assert page_log.opened(page) == NOW
    assert page_log.offers(page) == 12
    assert page_log.counted(page) == LONG_AGO


@pytest.mark.parametrize("content", ["", "{", "[]", '{"url": {}}', '{"url": {"opened": "soon"}}'])
def test_an_unreadable_log_starts_over(tmp_path: Path, content: str) -> None:
    path = tmp_path / "log.json"
    path.write_text(content, "utf-8")
    page_log = PageLog(path)
    page_log.mark_opened(_page("Mitte"), NOW)
    assert PageLog(path).opened(_page("Mitte")) == NOW


def test_a_dry_run_leaves_the_log_alone(tmp_path: Path) -> None:
    path = tmp_path / "log.json"
    _visited(PageLog(path, read_only=True), _page("Mitte"), NOW, offers=12)
    assert not path.exists()

"""Pipeline orchestration: DB writes, stats, and scrape-run bookkeeping."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from pytest_httpx import HTTPXMock
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from realestate.config import Settings
from realestate.db.models import Base, Listing, ScrapeRun
from realestate.scraper import pipeline
from realestate.scraper.base import SearchTask


class FakeSource:
    name = "fake"

    def __init__(self, n_listings: int = 3) -> None:
        self.n_listings = n_listings

    def discover(self, fetch):  # noqa: ARG002
        yield SearchTask(url="https://example.test/search/1", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:  # noqa: ARG002
        return [
            {
                "expose_id": f"id-{i}",
                "url": f"https://example.test/expose/{i}",
                "city": task.city,
                "price_eur": 300_000.0,
                "living_area_sqm": 70.0,
                "rooms": 3.0,
            }
            for i in range(self.n_listings)
        ]


class SoftBlockedSource(FakeSource):
    """Search pages load (200) but yield no listings -- what DataDome does to a
    flagged datacenter IP."""

    def discover(self, fetch):  # noqa: ARG002
        for i in range(4):
            yield SearchTask(url=f"https://example.test/search/{i}", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:  # noqa: ARG002
        return []


class LayoutChangedSource(FakeSource):
    """Pages load fine, but the parser no longer understands the cards."""

    def discover(self, fetch):  # noqa: ARG002
        for i in range(3):
            yield SearchTask(url=f"https://example.test/search/{i}", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:  # noqa: ARG002
        from realestate.scraper.base import LayoutChanged

        raise LayoutChanged(f"24 listing cards on {task.url} but none parsed")


class BlockedAfterProgressSource(FakeSource):
    """First page succeeds (real listings land), then two different URLs in a
    row are blocked -- the IP itself being challenged."""

    def discover(self, fetch):  # noqa: ARG002
        yield SearchTask(url="https://example.test/search/ok", city="berlin")
        yield SearchTask(url="https://example.test/search/blocked", city="berlin")
        yield SearchTask(url="https://example.test/search/blocked-2", city="berlin")
        yield SearchTask(url="https://example.test/search/never-reached", city="berlin")


class OneBlockedUrlSource(FakeSource):
    """One URL is always captcha'd (like immowelt's /neubau/ pages), the ones
    around it load fine."""

    def discover(self, fetch):  # noqa: ARG002
        yield SearchTask(url="https://example.test/search/ok", city="berlin")
        yield SearchTask(url="https://example.test/search/blocked", city="berlin")
        yield SearchTask(url="https://example.test/search/ok-2", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:
        records = super().parse_listings(html, task)
        if task.url.endswith("ok-2"):
            for r in records:
                r["expose_id"] += "-b"
        return records


@pytest.fixture
def wired_db(monkeypatch: pytest.MonkeyPatch) -> Iterator[sessionmaker[Session]]:
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    class _Scope:
        def __enter__(self) -> Session:
            self._s = factory()
            return self._s

        def __exit__(self, *exc: object) -> None:
            if exc[0] is None:
                self._s.commit()
            else:
                self._s.rollback()
            self._s.close()

    monkeypatch.setattr(pipeline, "session_scope", _Scope)
    yield factory
    engine.dispose()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, scrape_delay_min_s=0, scrape_delay_max_s=0)


def test_run_scrape_persists_listings_and_run(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    stats = pipeline.run_scrape(
        cities=["berlin"], source=FakeSource(n_listings=3), settings=settings
    )

    assert stats.exposes_seen == 3
    assert stats.listings_new == 3

    session = wired_db()
    assert session.query(Listing).count() == 3
    run = session.query(ScrapeRun).one()
    assert run.status == "success"
    assert run.listings_new == 3
    assert run.finished_at is not None
    session.close()


def test_second_run_updates_not_inserts(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    pipeline.run_scrape(cities=["berlin"], source=FakeSource(n_listings=2), settings=settings)
    stats = pipeline.run_scrape(
        cities=["berlin"], source=FakeSource(n_listings=2), settings=settings
    )

    assert stats.listings_new == 0
    assert stats.listings_updated == 2
    session = wired_db()
    assert session.query(Listing).count() == 2
    session.close()


def test_soft_block_marks_run_blocked(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    pipeline.run_scrape(cities=["berlin"], source=SoftBlockedSource(), settings=settings)

    session = wired_db()
    run = session.query(ScrapeRun).one()
    assert run.status == "blocked"


def test_block_after_partial_progress_marks_run_partial(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # skip the real client's blocked-retry backoff (up to 60s) -- we only care
    # that BlockedError still ends up raised after retries are exhausted.
    monkeypatch.setattr("realestate.scraper.client.time.sleep", lambda *_: None)

    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/ok", text="<html>ok</html>")
    for path in ("blocked", "blocked-2"):
        httpx_mock.add_response(
            url=f"https://example.test/search/{path}", status_code=403, is_reusable=True
        )

    pipeline.run_scrape(cities=["berlin"], source=BlockedAfterProgressSource(), settings=settings)

    session = wired_db()
    run = session.query(ScrapeRun).one()
    assert run.status == "partial"
    assert run.listings_new == 3
    assert "blocked partway through" in run.error
    assert "blocked-2" in run.error  # gave up on the second blocked URL in a row
    assert not httpx_mock.get_requests(url="https://example.test/search/never-reached")
    assert session.query(Listing).count() == 3
    assert run.pages_fetched == 1
    assert run.exposes_seen == 3

    diag = run.diagnostics
    assert diag["delay_s"] == [0, 0]
    assert [e["status"] for e in diag["requests"]][:3] == [200, 200, 403]
    assert diag["first_block"] == {
        "request_n": 3,
        "minutes_in": 0.0,
        "ok_requests_before": 2,  # robots.txt + the first search page
        "kind": "page",
        "path": "/search/blocked",
        "status": 403,
        "marker": None,
    }
    session.close()


def test_a_single_blocked_url_is_skipped_not_fatal(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("realestate.scraper.client.time.sleep", lambda *_: None)
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/ok", text="<html>ok</html>")
    httpx_mock.add_response(
        url="https://example.test/search/blocked", status_code=403, is_reusable=True
    )
    httpx_mock.add_response(url="https://example.test/search/ok-2", text="<html>ok</html>")

    pipeline.run_scrape(cities=["berlin"], source=OneBlockedUrlSource(), settings=settings)

    session = wired_db()
    run = session.query(ScrapeRun).one()
    assert run.pages_fetched == 2  # carried on past the blocked URL
    assert run.listings_new == 6
    # finished, but not cleanly: the skipped URL is reported
    assert run.status == "partial"
    assert "/search/blocked" in run.error
    assert "(skipped)" in run.error
    session.close()


def test_block_report_lists_runs(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from realestate.scraper import cli

    monkeypatch.setattr("realestate.scraper.client.time.sleep", lambda *_: None)
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/ok", text="<html>ok</html>")
    for path in ("blocked", "blocked-2"):
        httpx_mock.add_response(
            url=f"https://example.test/search/{path}", status_code=403, is_reusable=True
        )
    pipeline.run_scrape(cities=["berlin"], source=BlockedAfterProgressSource(), settings=settings)

    monkeypatch.setattr("realestate.db.session.session_scope", pipeline.session_scope)
    assert cli.main(["block-report"]) == 0
    out = capsys.readouterr().out
    assert "partial" in out
    assert "403" in out


def test_layout_change_stops_run_and_marks_failed(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/0", text="<html>cards</html>")
    httpx_mock.add_response(url="https://example.test/search/1", text="<html>cards</html>")

    stats = pipeline.run_scrape(cities=["berlin"], source=LayoutChangedSource(), settings=settings)

    session = wired_db()
    run = session.query(ScrapeRun).one()
    assert run.status == "failed"
    assert run.error.startswith("layout changed:")
    assert stats.errors  # so the email subject says the scrape had errors
    assert stats.status == "failed"
    # two unparseable pages in a row: stopped instead of fetching the rest
    assert len(httpx_mock.get_requests(url="https://example.test/search/2")) == 0
    session.close()


class OneOddPageSource(FakeSource):
    """One niche search page whose cards don't parse, between normal ones --
    what cost runs #31 and #33 a third of their pages."""

    def discover(self, fetch):  # noqa: ARG002
        for name in ("ok", "odd", "ok-2"):
            yield SearchTask(url=f"https://example.test/search/{name}", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:
        from realestate.scraper.base import LayoutChanged

        if task.url.endswith("odd"):
            raise LayoutChanged(f"5 listing cards on {task.url} but none parsed")
        records = super().parse_listings(html, task)
        for r in records:
            r["expose_id"] += task.url[-4:]
        return records


def test_one_unparseable_page_is_skipped_not_fatal(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    stats = pipeline.run_scrape(cities=["berlin"], source=OneOddPageSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "partial"  # finished, with the odd page reported
    assert run.pages_fetched == 3
    assert run.listings_new == 6
    assert "/search/odd" in run.error and "(skipped)" in run.error
    assert stats.status == "partial"


class NothingToScrapeSource(FakeSource):
    def discover(self, fetch):  # noqa: ARG002
        return iter(())


def test_a_run_that_fetches_no_search_page_is_not_a_success(
    wired_db: sessionmaker[Session], settings: Settings
) -> None:
    source = NothingToScrapeSource()
    stats = pipeline.run_scrape(cities=["berlin"], source=source, settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "failed"
    assert "no search pages fetched" in run.error
    assert stats.status == "failed"


def test_a_blocked_sitemap_is_reported_as_blocked(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    # discovery swallows the sitemap error; the run used to be recorded
    # "success" with 0 pages and email "scrape ok"
    from realestate.scraper.immowelt import ImmoweltSource

    monkeypatch.setattr("realestate.scraper.client.time.sleep", lambda *_: None)
    httpx_mock.add_response(
        url="https://www.immowelt.de/robots.txt", text="User-agent: *\nAllow: /"
    )
    httpx_mock.add_response(status_code=403, text="blocked", is_reusable=True)
    source = ImmoweltSource(cities=["berlin"], cache_path=tmp_path / "pool.json")

    stats = pipeline.run_scrape(cities=["berlin"], source=source, settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "blocked"
    assert stats.status == "blocked"
    assert not (tmp_path / "pool.json").exists()  # nothing worth caching


def test_a_run_remembers_what_it_opened_and_reports_progress(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fixtures_dir: Path,
) -> None:
    base = "https://www.immowelt.de"
    search = f"{base}/suche/kaufen/wohnung/berlin-10115"
    mitte, koepenick = f"{search}/mitte-10117/nbh2de1", f"{search}/kopenick-12555/nbh2de2"
    sub = f"{base}/sitemaps/BUY_APARTMENT_X/x_1.xml"
    for url, text in {
        f"{base}/robots.txt": "User-agent: *\nAllow: /",
        f"{base}/sitemaps/sitemap_index.xml": f"<loc>{sub}</loc>",
        sub: f"<loc>{mitte}</loc><loc>{koepenick}</loc>",
    }.items():
        httpx_mock.add_response(url=url, text=text, is_reusable=True)
    # only the page of the quarter with fewer stored listings may be asked for
    html = (fixtures_dir / "immowelt" / "search_berlin_p1.html").read_text("utf-8")
    httpx_mock.add_response(url=koepenick, text=html)
    session = wired_db()
    session.add(
        Listing(
            expose_id="a", city="berlin", address="Mitte, Mitte (10117)", url="u", price_eur=1e5
        )
    )
    session.commit()
    monkeypatch.setattr(
        "realestate.scraper.immowelt.get_settings",
        lambda: settings.model_copy(update={"data_dir": tmp_path}),
    )

    stats = pipeline.run_scrape(cities=["berlin"], max_search_urls_per_city=1, settings=settings)

    assert stats.status == "success"
    assert stats.listings_new == 6
    assert stats.progress == "quarters visited so far: 1 of 2"
    opened = json.loads((tmp_path / "immowelt_page_log.json").read_text("utf-8"))
    assert opened[koepenick]["offers"] == 1


class InterruptedSource(FakeSource):
    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:  # noqa: ARG002
        raise KeyboardInterrupt


def test_an_interrupted_run_is_recorded_as_interrupted(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    with pytest.raises(KeyboardInterrupt):
        pipeline.run_scrape(cities=["berlin"], source=InterruptedSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "interrupted"  # was "success"


def test_runs_killed_mid_way_are_marked_aborted(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    from datetime import timedelta

    from realestate.db.models import utcnow

    session = wired_db()
    session.add(ScrapeRun(status="running", started_at=utcnow() - timedelta(days=2)))
    session.add(ScrapeRun(status="running", started_at=utcnow() - timedelta(minutes=5)))
    session.commit()
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(text="<html>ok</html>", is_reusable=True)

    pipeline.run_scrape(cities=["berlin"], source=FakeSource(), settings=settings)

    statuses = [r.status for r in wired_db().query(ScrapeRun).order_by(ScrapeRun.id)]
    # the two-day-old one was killed; the recent one may still be going
    assert statuses == ["aborted", "running", "success"]


@pytest.mark.parametrize(("status", "code"), [("success", 0), ("partial", 0), ("blocked", 1)])
def test_scrape_command_exit_code_follows_the_run(
    monkeypatch: pytest.MonkeyPatch, status: str, code: int
) -> None:
    from realestate.scraper import cli

    def fake_run_scrape(**kwargs: object) -> pipeline.ScrapeStats:  # noqa: ARG001
        return pipeline.ScrapeStats(status=status)

    monkeypatch.setattr(pipeline, "run_scrape", fake_run_scrape)
    monkeypatch.setattr(cli, "_stop_on_sigterm", lambda: None)  # not in the test process
    assert cli.main(["run", "--cities", "berlin"]) == code


class ThreePagesSource(FakeSource):
    def discover(self, fetch):  # noqa: ARG002
        for name in ("ok", "gone", "ok-2"):
            yield SearchTask(url=f"https://example.test/search/{name}", city="berlin")

    def parse_listings(self, html: str, task: SearchTask) -> list[dict]:
        records = super().parse_listings(html, task)
        for r in records:
            r["expose_id"] += task.url[-4:]
        return records


def test_a_missing_page_is_skipped_not_fatal(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/ok", text="<html>ok</html>")
    httpx_mock.add_response(url="https://example.test/search/gone", status_code=404)
    httpx_mock.add_response(url="https://example.test/search/ok-2", text="<html>ok</html>")

    stats = pipeline.run_scrape(cities=["berlin"], source=ThreePagesSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == stats.status == "partial"  # "failed" would stop the retrain
    assert run.pages_fetched == 2
    assert run.listings_new == 6
    assert "HTTP 404" in run.error and "/search/gone" in run.error


def test_a_run_whose_pages_are_all_gone_failed_and_says_why(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(status_code=404, is_reusable=True)

    pipeline.run_scrape(cities=["berlin"], source=ThreePagesSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "failed"
    assert "no search pages fetched" in run.error and "HTTP 404" in run.error


def test_no_page_is_fetched_when_robots_cannot_be_read(
    wired_db: sessionmaker[Session],
    settings: Settings,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("realestate.scraper.client.time.sleep", lambda *_: None)
    httpx_mock.add_response(
        url="https://example.test/robots.txt", status_code=503, is_reusable=True
    )

    stats = pipeline.run_scrape(cities=["berlin"], source=ThreePagesSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "failed"
    assert "robots.txt" in run.error
    assert len(stats.errors) == 1  # stopped, not once per page
    assert {r.url.path for r in httpx_mock.get_requests()} == {"/robots.txt"}


def test_a_long_retry_after_ends_the_run_and_keeps_its_listings(
    wired_db: sessionmaker[Session], settings: Settings, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url="https://example.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://example.test/search/ok", text="<html>ok</html>")
    httpx_mock.add_response(
        url="https://example.test/search/gone", status_code=429, headers={"retry-after": "7200"}
    )

    pipeline.run_scrape(cities=["berlin"], source=ThreePagesSource(), settings=settings)

    run = wired_db().query(ScrapeRun).one()
    assert run.status == "partial"
    assert run.listings_new == 3
    assert "asked for a pause" in run.error
    assert run.diagnostics["first_block"]["status"] == 429

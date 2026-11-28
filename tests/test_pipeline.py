"""Pipeline orchestration: DB writes, stats, and scrape-run bookkeeping."""

from __future__ import annotations

from collections.abc import Iterator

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

    stats = pipeline.run_scrape(cities=["berlin"], source=LayoutChangedSource(), settings=settings)

    session = wired_db()
    run = session.query(ScrapeRun).one()
    assert run.status == "failed"
    assert run.error.startswith("layout changed:")
    assert stats.errors  # so the email subject says the scrape had errors
    # stopped after the first page instead of fetching the rest
    assert len(httpx_mock.get_requests(url="https://example.test/search/1")) == 0
    session.close()

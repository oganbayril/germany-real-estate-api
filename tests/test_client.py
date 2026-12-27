"""ScrapeClient: robots.txt enforcement, block detection, retry on transient errors."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
from pytest_httpx import HTTPXMock

from realestate.scraper.client import (
    BlockedError,
    RobotsDisallowed,
    ScrapeClient,
    ScrapeError,
)

UA = "test-agent/1.0"


def _client(**kw: object) -> ScrapeClient:
    kw.setdefault("delay_min_s", 0)
    kw.setdefault("delay_max_s", 0)
    kw.setdefault("max_retries", 3)
    kw.setdefault("backoff_base_s", 0)
    kw.setdefault("blocked_backoff_s", 0)
    return ScrapeClient(user_agent=UA, **kw)


def test_robots_disallow_blocks_fetch(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://site.test/robots.txt",
        text="User-agent: *\nDisallow: /private/",
    )
    with _client() as client, pytest.raises(RobotsDisallowed):
        client.get("https://site.test/private/x")


def test_robots_allow_permits_fetch(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", text="User-agent: *\nAllow: /")
    httpx_mock.add_response(url="https://site.test/ok", text="hi")
    with _client() as client:
        assert client.get("https://site.test/ok").text == "hi"


def test_missing_robots_is_permissive(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/ok", text="hi")
    with _client() as client:
        assert client.get("https://site.test/ok").status_code == 200


def test_403_retries_then_raises_blocked(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x", status_code=403, text="nope", is_reusable=True
    )
    with _client(max_retries=2) as client, pytest.raises(BlockedError):
        client.get("https://site.test/x")
    assert len(httpx_mock.get_requests(url="https://site.test/x")) == 2


def test_403_then_success(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=403, text="nope")
    httpx_mock.add_response(url="https://site.test/x", status_code=200, text="ok now")
    with _client() as client:
        assert client.get("https://site.test/x").text == "ok now"


def test_challenge_body_raises_blocked(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x",
        status_code=200,
        html="<html><body>Please enable JavaScript and cookies to continue</body></html>",
        is_reusable=True,
    )
    with _client(max_retries=2) as client, pytest.raises(BlockedError):
        client.get("https://site.test/x")


def test_retries_then_succeeds(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=503)
    httpx_mock.add_response(url="https://site.test/x", status_code=200, text="finally")
    with _client() as client:
        assert client.get("https://site.test/x").text == "finally"


def test_gives_up_after_max_retries(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=503, is_reusable=True)
    with _client(max_retries=2) as client, pytest.raises(ScrapeError):
        client.get("https://site.test/x")


def test_transport_error_is_retried(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_exception(httpx.ConnectError("boom"), url="https://site.test/x")
    httpx_mock.add_response(url="https://site.test/x", status_code=200, text="ok")
    with _client() as client:
        assert client.get("https://site.test/x").text == "ok"


def test_allowed_hosts_rejects_off_allowlist_url() -> None:
    with (
        _client(allowed_hosts=frozenset({"site.test"})) as client,
        pytest.raises(ScrapeError, match="off-allowlist"),
    ):
        client.get("http://169.254.169.254/latest/meta-data/")


def test_allowed_hosts_rejects_cross_host_redirect(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x",
        status_code=302,
        headers={"location": "http://169.254.169.254/"},
    )
    with (
        _client(allowed_hosts=frozenset({"site.test"})) as client,
        pytest.raises(ScrapeError, match="off-allowlist"),
    ):
        client.get("https://site.test/x")
    # refused before it was sent, not after the response came back
    assert httpx_mock.get_requests(url="http://169.254.169.254/") == []


def test_allowed_hosts_covers_a_redirected_robots_fetch(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://site.test/robots.txt",
        status_code=301,
        headers={"location": "http://169.254.169.254/robots.txt"},
    )
    with (
        _client(allowed_hosts=frozenset({"site.test"})) as client,
        pytest.raises(ScrapeError, match="off-allowlist"),
    ):
        client.get("https://site.test/x")
    assert httpx_mock.get_requests(url="http://169.254.169.254/robots.txt") == []


def test_request_log_records_block_details(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/ok", text="fine")
    httpx_mock.add_response(
        url="https://site.test/x?page=2",
        status_code=403,
        html="<html>DataDome captcha</html>",
        headers={
            "server": "nginx",
            "x-datadome": "protected",
            "set-cookie": "datadome=abc; Path=/",
        },
        is_reusable=True,
    )
    with _client(max_retries=2) as client:
        client.get("https://site.test/ok")
        with pytest.raises(BlockedError):
            client.get("https://site.test/x?page=2")

    log = client.request_log
    assert [e["kind"] for e in log] == ["robots", "page", "page", "page"]
    assert [e["status"] for e in log] == [404, 200, 403, 403]
    assert [e["n"] for e in log] == [1, 2, 3, 4]
    block = log[2]
    assert block["blocked"] is True
    assert block["path"] == "/x?page=2"
    assert block["marker"] == "datadome"
    assert block["headers"] == {"server": "nginx"}
    assert block["datadome_headers"] == ["x-datadome"]
    assert block["set_cookie_names"] == ["datadome"]
    assert "abc" not in str(block)  # cookie values are not kept
    assert "blocked" not in log[1]


# -- pages that can't be had -----------------------------------------------------
def test_a_missing_page_is_a_scrape_error_and_not_retried(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=404)
    with _client() as client, pytest.raises(ScrapeError, match="HTTP 404"):
        client.get("https://site.test/x")
    assert len(httpx_mock.get_requests(url="https://site.test/x")) == 1


def test_a_redirect_loop_is_a_scrape_error(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x", status_code=302, headers={"location": "/x"}, is_reusable=True
    )
    with _client() as client, pytest.raises(ScrapeError, match="TooManyRedirects"):
        client.get("https://site.test/x")


# -- pacing of retries -------------------------------------------------------------
@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Sleeping takes no time but moves the client's clock; returns the sleeps."""
    slept: list[float] = []
    monkeypatch.setattr("realestate.scraper.client.time.sleep", slept.append)
    monkeypatch.setattr("realestate.scraper.client.time.monotonic", lambda: 1000.0 + sum(slept))
    return slept


def _paced(**kw: object) -> ScrapeClient:
    return _client(delay_min_s=120, delay_max_s=240, backoff_base_s=2, blocked_backoff_s=60, **kw)


@pytest.mark.parametrize("status", [403, 429, 503])
def test_retries_are_no_faster_than_the_normal_pacing(
    httpx_mock: HTTPXMock, clock: list[float], status: int
) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=status, is_reusable=True)
    with _paced() as client, pytest.raises(ScrapeError):
        client.get("https://site.test/x")
    assert len(clock) == 2
    assert all(120 <= s <= 240 for s in clock)


def test_429_is_a_block_and_pauses_as_long(httpx_mock: HTTPXMock, clock: list[float]) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://site.test/x", status_code=429, is_reusable=True)
    with _client(blocked_backoff_s=60) as client, pytest.raises(BlockedError):
        client.get("https://site.test/x")
    assert clock == [60, 60]
    assert client.request_log[1]["blocked"] is True


@pytest.mark.parametrize("as_date", [False, True])
def test_retry_after_is_honoured(httpx_mock: HTTPXMock, clock: list[float], as_date: bool) -> None:
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=600), usegmt=True)
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x",
        status_code=429,
        headers={"retry-after": when if as_date else "600"},
    )
    httpx_mock.add_response(url="https://site.test/x", text="ok")
    with _paced() as client:
        assert client.get("https://site.test/x").text == "ok"
    assert clock == [pytest.approx(600, abs=30)]


def test_retry_after_also_holds_back_the_next_page(
    httpx_mock: HTTPXMock, clock: list[float]
) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x", status_code=503, headers={"retry-after": "600"}
    )
    httpx_mock.add_response(url="https://site.test/y", text="ok")
    with _paced(max_retries=1) as client:
        with pytest.raises(ScrapeError):
            client.get("https://site.test/x")
        client.get("https://site.test/y")
    assert clock == [pytest.approx(600)]


def test_a_pause_too_long_for_a_run_ends_it_without_more_requests(
    httpx_mock: HTTPXMock, clock: list[float]
) -> None:
    from realestate.scraper.client import RateLimited

    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x", status_code=429, headers={"retry-after": "7200"}
    )
    with _paced() as client:
        for path in ("x", "y"):
            with pytest.raises(RateLimited, match="120 more minutes"):
                client.get(f"https://site.test/{path}")
    assert clock == []
    assert len(httpx_mock.get_requests()) == 2


@pytest.mark.parametrize("value", ["", "soon", "-5", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_an_unusable_retry_after_is_ignored(
    httpx_mock: HTTPXMock, clock: list[float], value: str
) -> None:
    httpx_mock.add_response(url="https://site.test/robots.txt", status_code=404)
    httpx_mock.add_response(
        url="https://site.test/x", status_code=503, headers={"retry-after": value}
    )
    httpx_mock.add_response(url="https://site.test/x", text="ok")
    with _paced() as client:
        assert client.get("https://site.test/x").text == "ok"
    assert len(clock) == 1 and 120 <= clock[0] <= 240


# -- robots.txt that can't be read ----------------------------------------------------
@pytest.mark.parametrize("failure", ["503", "429", "network", "bot check"])
def test_unreadable_robots_allows_nothing_and_is_not_hammered(
    httpx_mock: HTTPXMock, clock: list[float], failure: str
) -> None:
    from realestate.scraper.client import RobotsUnavailable

    robots = "https://site.test/robots.txt"
    if failure == "network":
        httpx_mock.add_exception(httpx.ConnectError("boom"), url=robots, is_reusable=True)
    elif failure == "bot check":
        httpx_mock.add_response(url=robots, html="<html>captcha</html>", is_reusable=True)
    else:
        httpx_mock.add_response(url=robots, status_code=int(failure), is_reusable=True)

    with _paced() as client:
        for path in ("x", "y", "z"):
            with pytest.raises(RobotsUnavailable):
                client.get(f"https://site.test/{path}")
    # tried three times at the normal pace, then not again for the other pages
    assert [r.url.path for r in httpx_mock.get_requests()] == ["/robots.txt"] * 3
    assert len(clock) == 2
    assert all(120 <= s <= 240 for s in clock)


def test_robots_rules_apply_once_it_answers(httpx_mock: HTTPXMock, clock: list[float]) -> None:
    robots = "https://site.test/robots.txt"
    httpx_mock.add_response(url=robots, status_code=503)
    # naming a captcha path doesn't make a real robots.txt a bot check
    httpx_mock.add_response(url=robots, text="User-agent: *\nDisallow: /captcha/")
    httpx_mock.add_response(url="https://site.test/ok", text="hi")
    with _paced() as client:
        with pytest.raises(RobotsDisallowed):
            client.get("https://site.test/captcha/x")
        assert client.get("https://site.test/ok").text == "hi"
    assert len(clock) == 2  # before the retry, and before the page after it

"""Rate-limited, robots-aware HTTP client for scraping.

Deliberately simple and non-evasive: one request at a time, a jittered delay
between requests (retries included), ``Retry-After`` honoured, an honest
descriptive User-Agent, and robots.txt enforcement.
No proxy rotation, no header spoofing, no browser emulation.
"""

from __future__ import annotations

import logging
import random
import time
import urllib.robotparser
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

log = logging.getLogger(__name__)

_RETRY_STATUS = frozenset({500, 502, 503, 504})
# 403 is how Immowelt's bot check answers, 429 the standard "slow down"
_BLOCKED_STATUS = frozenset({403, 429})

# The longest pause a server can ask for (Retry-After) that a run waits out.
MAX_RETRY_AFTER_S = 900.0

# Substrings that, in an HTML body, indicate a bot-check / challenge page rather
# than real content.
_BLOCK_MARKERS = (
    "datadome",
    "captcha",
    "px-captcha",
    "access denied",
    "are you a human",
    "bitte bestätigen sie",
    "unusual traffic",
    "enable javascript and cookies to continue",
)


class ScrapeError(RuntimeError):
    """A request could not be completed."""


class RobotsDisallowed(ScrapeError):
    """The target URL is disallowed by the site's robots.txt."""


class RobotsUnavailable(ScrapeError):
    """robots.txt couldn't be read, so what may be fetched isn't known."""


class BlockedError(ScrapeError):
    """The server responded with something that looks like bot-blocking."""


class RateLimited(BlockedError):
    """The server asked for a longer pause than a run can wait out."""


# Response headers worth keeping when a request is blocked -- they say which
# layer answered (DataDome vs. the CDN vs. the origin) and whether it asked us to
# back off for a specific time.
_DIAG_HEADERS = ("server", "retry-after", "cache-control", "via", "cf-ray", "x-cache")


def _block_marker(response: httpx.Response) -> str | None:
    """The bot-check marker found in an HTML/text body, if any."""
    ctype = response.headers.get("content-type", "")
    if "html" not in ctype and "text" not in ctype:
        return None
    body = response.text[:20_000].lower()
    return next((marker for marker in _BLOCK_MARKERS if marker in body), None)


def _block_details(response: httpx.Response) -> dict[str, Any]:
    """What a blocked response looked like, for working out what triggers blocks.

    Header and cookie *names* only for anything DataDome-specific: values are
    opaque session tokens, not useful to keep.
    """
    headers = {k: response.headers[k] for k in _DIAG_HEADERS if k in response.headers}
    dd_headers = sorted(k for k in response.headers if k.lower().startswith(("x-datadome", "x-dd")))
    set_cookies = sorted(
        {c.split("=", 1)[0].strip() for c in response.headers.get_list("set-cookie")}
    )
    return {
        "headers": headers,
        "datadome_headers": dd_headers,
        "set_cookie_names": set_cookies,
        "body_start": " ".join(response.text[:300].split()),
    }


def _retry_after_s(response: httpx.Response) -> float:
    """Seconds the server asks to wait: a number or an HTTP date; 0 if neither."""
    value = response.headers.get("retry-after", "").strip()
    if value.isdecimal():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except ValueError:
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _site_root(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


class ScrapeClient:
    def __init__(
        self,
        *,
        user_agent: str,
        delay_min_s: float = 5.0,
        delay_max_s: float = 10.0,
        timeout_s: float = 30.0,
        respect_robots: bool = True,
        max_retries: int = 3,
        backoff_base_s: float = 2.0,
        blocked_backoff_s: float = 60.0,
        allowed_hosts: frozenset[str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._user_agent = user_agent
        self._delay = (delay_min_s, delay_max_s)
        self._respect_robots = respect_robots
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._blocked_backoff_s = blocked_backoff_s
        # When set, every request URL and every redirect hop must be on one of
        # these hosts -- stops a redirect (from the site or a MITM) sending the
        # scraper to a link-local / cloud-metadata address. Checked in a request
        # hook, so an off-list hop (robots.txt included) is never sent at all.
        self._allowed_hosts = allowed_hosts
        self._client = httpx.Client(
            event_hooks={"request": [self._guard_request]},
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "de-DE,de;q=0.9,en;q=0.6",
            },
            timeout=timeout_s,
            follow_redirects=True,
            transport=transport,
        )
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._robots_failed: dict[str, str] = {}
        self._last_request_at = 0.0
        self._resume_at = 0.0  # no request before this: the latest Retry-After
        # One entry per HTTP request (robots.txt and retries included), so a run
        # that gets blocked records exactly how far in, and on what, it happened.
        self.request_log: list[dict[str, Any]] = []
        self._opened_at = time.monotonic()

    # -- lifecycle -------------------------------------------------------------
    def __enter__(self) -> ScrapeClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -- robots -------------------------------------------------------------
    def _robots_parser(self, url: str) -> urllib.robotparser.RobotFileParser:
        root = _site_root(url)
        if root in self._robots_failed:  # asked often enough for one run
            raise RobotsUnavailable(self._robots_failed[root])
        parser = self._robots.get(root)
        if parser is None:
            parser = urllib.robotparser.RobotFileParser()
            try:
                parser.parse(self._fetch_robots(urljoin(root, "/robots.txt")))
            except RobotsUnavailable as exc:
                self._robots_failed[root] = str(exc)
                raise
            self._robots[root] = parser
        return parser

    def _fetch_robots(self, robots_url: str) -> list[str]:
        """The lines of robots.txt; none if the site has no such file.

        As in RFC 9309: a 4xx means there are no rules, but a server error or no
        answer means the rules are unknown and nothing may be fetched. Those are
        retried at the pages' pace, then raise ``RobotsUnavailable``.
        """
        backoff = self._backoff_base_s
        problem = ""
        for attempt in range(1, self._max_retries + 1):
            if attempt == 1:
                self._wait(0)
            else:
                self._pause(backoff)
                backoff = min(backoff * 2, self._blocked_backoff_s)
            try:
                resp = self._client.get(robots_url)
            except httpx.RequestError as exc:
                self._record(robots_url, kind="robots", attempt=attempt, error=exc)
                problem = f"{type(exc).__name__}: {exc}"
            else:
                self._record(robots_url, kind="robots", attempt=attempt, response=resp)
                self._note_retry_after(resp)
                if resp.status_code == 200:
                    # only an HTML body: a real robots.txt may well name a captcha path
                    is_html = "html" in resp.headers.get("content-type", "")
                    if not (is_html and _block_marker(resp)):
                        return resp.text.splitlines()
                    problem = "a bot check instead of the file"
                elif resp.status_code != 429 and resp.status_code < 500:
                    return []
                else:
                    problem = f"HTTP {resp.status_code}"
            log.warning("could not read %s (try %d): %s", robots_url, attempt, problem)
        raise RobotsUnavailable(
            f"could not read {robots_url} after {self._max_retries} attempts ({problem})"
        )

    def allowed(self, url: str) -> bool:
        if not self._respect_robots:
            return True
        return self._robots_parser(url).can_fetch(self._user_agent, url)

    # -- throttle -------------------------------------------------------------
    def _throttle(self) -> None:
        target = random.uniform(*self._delay)
        elapsed = time.monotonic() - self._last_request_at
        # the first request goes straight out
        self._wait(target - elapsed if self._last_request_at else 0)
        self._last_request_at = time.monotonic()

    def _pause(self, at_least: float) -> None:
        """Before a retry: ``at_least`` this long, and never sooner than the
        normal pacing -- a struggling server shouldn't get requests faster."""
        self._wait(max(at_least, random.uniform(*self._delay)))
        self._last_request_at = time.monotonic()

    def _wait(self, seconds: float) -> None:
        """Sleep, longer if the server asked for it."""
        asked = self._resume_at - time.monotonic()
        if asked > MAX_RETRY_AFTER_S:
            raise RateLimited(f"the server asked for a pause of {asked / 60:.0f} more minutes")
        seconds = max(seconds, asked)
        if seconds > 0:
            time.sleep(seconds)

    def _note_retry_after(self, response: httpx.Response) -> None:
        if not response.is_success and (asked := _retry_after_s(response)):
            self._resume_at = max(self._resume_at, time.monotonic() + asked)

    # -- diagnostics ---------------------------------------------------------
    def _record(
        self,
        url: str,
        *,
        kind: str = "page",
        attempt: int = 1,
        response: httpx.Response | None = None,
        error: BaseException | None = None,
        blocked: bool = False,
        marker: str | None = None,
    ) -> None:
        parts = urlsplit(url)
        entry: dict[str, Any] = {
            "n": len(self.request_log) + 1,
            "t_s": round(time.monotonic() - self._opened_at, 1),
            "kind": kind,
            "path": parts.path + (f"?{parts.query}" if parts.query else ""),
            "attempt": attempt,
        }
        if response is not None:
            entry["status"] = response.status_code
            entry["bytes"] = len(response.content)
        if error is not None:
            entry["error"] = f"{type(error).__name__}: {error}"
        if blocked:
            entry["blocked"] = True
            entry["marker"] = marker
            entry["cookies_held"] = sorted(self._client.cookies.keys())
            if response is not None:
                entry.update(_block_details(response))
        self.request_log.append(entry)

    def _check_host(self, url: str) -> None:
        if self._allowed_hosts is not None and urlsplit(url).netloc not in self._allowed_hosts:
            raise ScrapeError(f"refusing to fetch off-allowlist host: {url}")

    def _guard_request(self, request: httpx.Request) -> None:
        # httpx runs request hooks for every redirect hop too
        self._check_host(str(request.url))

    # -- fetch -------------------------------------------------------------
    def get(self, url: str, *, referer: str | None = None) -> httpx.Response:
        self._check_host(url)
        if not self.allowed(url):
            raise RobotsDisallowed(url)
        self._throttle()

        headers = {"Referer": referer} if referer else None
        backoff = self._backoff_base_s
        blocked = False
        last_error: BaseException | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._client.get(url, headers=headers)
            except httpx.TransportError as exc:
                last_error = exc
                self._record(url, attempt=attempt, error=exc)
                log.warning("transport error on %s (attempt %d): %s", url, attempt, exc)
            except httpx.RequestError as exc:  # a redirect loop, an undecodable body
                self._record(url, attempt=attempt, error=exc)
                raise ScrapeError(f"{type(exc).__name__} for {url}: {exc}") from exc
            else:
                self._note_retry_after(resp)
                marker = _block_marker(resp)
                is_blocked = resp.status_code in _BLOCKED_STATUS or marker is not None
                self._record(url, attempt=attempt, response=resp, blocked=is_blocked, marker=marker)
                if is_blocked:
                    # Immowelt rate-limits with a 403 challenge; a longer pause
                    # usually clears it, so retry hard before giving up.
                    blocked = True
                    last_error = BlockedError(f"{url} (status {resp.status_code})")
                    backoff = max(backoff, self._blocked_backoff_s)
                    log.warning("blocked on %s (try %d)", url, attempt)
                elif resp.status_code in _RETRY_STATUS:
                    last_error = ScrapeError(f"HTTP {resp.status_code} for {url}")
                    log.warning("retryable %d on %s (try %d)", resp.status_code, url, attempt)
                elif not resp.is_success:  # e.g. 404: asking again won't help
                    raise ScrapeError(f"HTTP {resp.status_code} for {url}")
                else:
                    return resp

            if attempt < self._max_retries:
                self._pause(backoff)
                backoff = min(backoff * 2, self._blocked_backoff_s)

        if blocked:
            raise BlockedError(f"still blocked on {url} after {self._max_retries} attempts")
        raise ScrapeError(f"gave up on {url} after {self._max_retries} attempts") from last_error

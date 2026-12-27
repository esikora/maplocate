"""Polite tile downloads: rate limit, error classification, backoff.

Every download path (preload, search/render/benchmark ``--download``, the capture tool's
registration) goes through :class:`TileStore`, which uses one :class:`Downloader` per process.

- **Token bucket** per process: ``rate`` requests/s with a small burst. Every request counts,
  including blank responses and failures. Worker pools split the provider rate between them
  (``share``), so the total stays at the provider rate.
- **Classification:** 2xx = ok; 400/401/403/404/410 = permanent (not retried, recorded); 408, 425,
  429, 5xx, timeouts and connection errors = transient (retried with exponential backoff and
  jitter, honouring ``Retry-After``).
- **Adaptive:** on 429/503 the rate is halved (down to ``min_rate``) and recovers by 10% after every
  50 clean responses. After ``max_consecutive_failures`` failed tiles in a row, :class:`DownloadAborted`
  is raised, so a preload stops instead of hammering a struggling server; it can be resumed.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import requests

log = logging.getLogger(__name__)

PERMANENT_STATUS = {400, 401, 403, 404, 410}
TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
PUSHBACK_STATUS = {429, 503}


@dataclass(frozen=True)
class ProviderPolicy:
    """Download policy of one tile provider. Defaults are conservative, for providers that document no limit.
    The per-provider values live in the provider registry (``data/providers.toml``, :mod:`maplocate.registry`)."""

    name: str
    rate: float = 3.0  # requests per second (all processes together)
    burst: int = 5
    min_rate: float = 0.25
    retries: int = 4  # attempts per tile for transient failures
    backoff_base: float = 2.0  # s; doubled per attempt, with jitter
    backoff_max: float = 120.0
    max_consecutive_failures: int = 20
    timeout: float = 30.0
    user_agent: str = field(default_factory=lambda: default_user_agent())


def default_user_agent() -> str:
    """``maplocate/<major.minor> (...)``, derived from the git-tag version; never personal data."""
    from .version import short_version

    return f"maplocate/{short_version()} (map fragment matching; python-requests)"


class DownloadAborted(RuntimeError):
    """Too many consecutive failures; the server is probably down or pushing back."""


@dataclass
class FetchResult:
    kind: str  # ok | permanent | transient
    content: bytes = b""
    content_type: str = ""
    status: int | None = None
    error: str = ""
    attempts: int = 0


@dataclass
class DownloadStats:
    requests: int = 0
    ok: int = 0
    permanent: int = 0
    transient: int = 0  # tiles that still failed after all retries
    retries: int = 0
    pushbacks: int = 0
    bytes: int = 0
    started: float = field(default_factory=time.monotonic)

    def summary(self) -> str:
        dt = max(time.monotonic() - self.started, 1e-9)
        return (
            f"{self.requests} requests in {dt:.0f} s ({self.requests / dt:.2f}/s): {self.ok} ok, "
            f"{self.permanent} permanent errors, {self.transient} failed after retries, {self.retries} retries, "
            f"{self.pushbacks} pushbacks, {self.bytes / 1e6:.1f} MB"
        )


class TokenBucket:
    """Thread-safe token bucket. ``acquire`` blocks until a token is available."""

    def __init__(self, rate: float, burst: int, clock=time.monotonic, sleep=time.sleep):
        self.rate = rate
        self.burst = max(1, burst)
        self._tokens = float(self.burst)
        self._clock, self._sleep = clock, sleep
        self._last = clock()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                self._tokens = min(self.burst, self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= 1.0 - 1e-9:  # tolerance: float rounding after an exact sleep
                    self._tokens = max(0.0, self._tokens - 1.0)
                    return
                wait = (1.0 - self._tokens) / self.rate
            self._sleep(wait)


def _retry_after(resp: requests.Response | None) -> float | None:
    if resp is None:
        return None
    v = resp.headers.get("Retry-After")
    if not v:
        return None
    try:
        return max(0.0, float(v))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class Downloader:
    """Rate-limited, classifying HTTP fetcher for one provider (one instance per process)."""

    def __init__(
        self,
        policy: ProviderPolicy,
        share: float = 1.0,
        session=None,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.policy = policy
        self.base_rate = max(policy.min_rate, policy.rate * share)
        self.bucket = TokenBucket(self.base_rate, policy.burst, clock=clock, sleep=sleep)
        self.stats = DownloadStats()
        self._sleep = sleep
        self._session = session
        self._consecutive_failures = 0
        self._clean_since_pushback = 0
        self._lock = threading.Lock()

    @property
    def session(self):
        if self._session is None:
            self._session = requests.Session()
            self._session.headers["User-Agent"] = self.policy.user_agent
        return self._session

    @property
    def rate(self) -> float:
        return self.bucket.rate

    def _pushback(self) -> None:
        with self._lock:
            self.stats.pushbacks += 1
            self._clean_since_pushback = 0
            new = max(self.policy.min_rate, self.bucket.rate / 2)
            if new < self.bucket.rate:
                log.warning("Server pushback: rate %.2f -> %.2f requests/s", self.bucket.rate, new)
            self.bucket.rate = new

    def _clean(self) -> None:
        with self._lock:
            self._clean_since_pushback += 1
            if self.bucket.rate < self.base_rate and self._clean_since_pushback >= 50:
                self.bucket.rate = min(self.base_rate, self.bucket.rate * 1.1)
                self._clean_since_pushback = 0

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.policy.backoff_max)
        d = min(self.policy.backoff_base * 2**attempt, self.policy.backoff_max)
        return d * random.uniform(0.5, 1.0)

    def fetch(self, url: str) -> FetchResult:
        """GET ``url`` politely. Never raises for HTTP or network errors (only :class:`DownloadAborted`)."""
        res = FetchResult("transient")
        for attempt in range(self.policy.retries):
            self.bucket.acquire()
            self.stats.requests += 1
            res.attempts = attempt + 1
            resp = None
            try:
                resp = self.session.get(url, timeout=self.policy.timeout)
                code = resp.status_code
            except requests.RequestException as e:
                code = None
                res.error = f"{type(e).__name__}: {e}"[:300]
            if code is not None and 200 <= code < 300:
                self.stats.ok += 1
                self.stats.bytes += len(resp.content)
                self._consecutive_failures = 0
                self._clean()
                return FetchResult("ok", resp.content, resp.headers.get("Content-Type", ""), code, "", attempt + 1)
            if code is not None:
                res.status, res.error = code, f"HTTP {code}"
                if code in PERMANENT_STATUS or code not in TRANSIENT_STATUS and 400 <= code < 500:
                    self.stats.permanent += 1
                    self._consecutive_failures = 0  # the server answered; this tile just does not exist
                    res.kind = "permanent"
                    return res
                if code in PUSHBACK_STATUS:
                    self._pushback()
            if attempt + 1 < self.policy.retries:
                self.stats.retries += 1
                wait = self._backoff(attempt, _retry_after(resp))
                log.warning(
                    "%s for %s; retry %d/%d in %.1f s", res.error, url, attempt + 1, self.policy.retries - 1, wait
                )
                self._sleep(wait)
        self.stats.transient += 1
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.policy.max_consecutive_failures:
            raise DownloadAborted(
                f"{self._consecutive_failures} tiles in a row failed (last: {res.error}); stopping. "
                "The run can be resumed later."
            )
        return res

"""Download management: token bucket, error classification, backoff and pushback, abort, preload. Offline."""

import io

import numpy as np
import pytest
from PIL import Image

from maplocate import geo
from maplocate.cache_index import CacheIndex
from maplocate.downloader import DownloadAborted, Downloader, ProviderPolicy, TokenBucket


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class Resp:
    def __init__(self, code, content=b"x", headers=None):
        self.status_code, self.content = code, content
        self.headers = headers or {}


class Session:
    """Returns the queued responses in order (an exception instance is raised)."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        r = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        if isinstance(r, Exception):
            raise r
        return r


def _dl(*responses, **policy_kw):
    clock = Clock()
    kw = {"rate": 1000, "burst": 1000, "retries": 3, "backoff_base": 1.0} | policy_kw
    d = Downloader(ProviderPolicy("t", **kw), session=Session(*responses), sleep=clock.sleep, clock=clock)
    return d, clock


def test_token_bucket_paces_requests():
    clock = Clock()
    b = TokenBucket(rate=2.0, burst=3, clock=clock, sleep=clock.sleep)
    for _ in range(9):
        b.acquire()
    # 3 from the burst, then 6 more at 2/s -> 3 s
    assert clock.t == pytest.approx(3.0, abs=1e-6)


def test_classification_and_retries():
    import requests

    d, clock = _dl(Resp(200, b"tile", {"Content-Type": "image/jpeg"}))
    r = d.fetch("u")
    assert (r.kind, r.content, r.attempts) == ("ok", b"tile", 1) and clock.slept == []

    d, clock = _dl(Resp(404))
    r = d.fetch("u")
    assert (r.kind, r.status, r.attempts) == ("permanent", 404, 1)  # never retried

    d, clock = _dl(requests.ConnectionError("down"), Resp(500), Resp(200))
    r = d.fetch("u")
    assert (r.kind, r.attempts) == ("ok", 3) and len(clock.slept) == 2 and d.stats.retries == 2
    assert 0.5 <= clock.slept[0] <= 1.0 and 1.0 <= clock.slept[1] <= 2.0  # exponential backoff with jitter

    d, clock = _dl(Resp(504))
    r = d.fetch("u")
    assert (r.kind, r.status, r.attempts, d.stats.transient) == ("transient", 504, 3, 1)


def test_pushback_honours_retry_after_and_halves_rate():
    d, clock = _dl(Resp(429, headers={"Retry-After": "7"}), Resp(200), rate=4.0, burst=1)
    assert d.fetch("u").kind == "ok"
    assert 7.0 in clock.slept and d.rate == pytest.approx(2.0) and d.stats.pushbacks == 1
    for _ in range(50):  # recovers slowly after clean responses
        d.fetch("u")
    assert 2.0 < d.rate <= 4.0


def test_share_splits_the_rate():
    d = Downloader(ProviderPolicy("t", rate=3.0), share=1 / 3)
    assert d.rate == pytest.approx(1.0)


def test_abort_after_consecutive_failures():
    d, _ = _dl(Resp(503), retries=1, max_consecutive_failures=3)
    d.fetch("a")
    d.fetch("b")
    with pytest.raises(DownloadAborted):
        d.fetch("c")
    d, _ = _dl(Resp(404), retries=1, max_consecutive_failures=3)
    for _ in range(5):  # permanent errors are answers, not failures of the server
        d.fetch("x")


def _jpg() -> bytes:
    arr = np.full((256, 256, 3), 90, np.uint8)
    arr[::7, ::5] = 200
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG")
    return buf.getvalue()


def test_preload_requests_only_missing_needed_tiles(tmp_path, monkeypatch, capsys):
    from maplocate.cli import main

    z = 10
    d = tmp_path / "tc" / "by_dop" / str(z)
    d.mkdir(parents=True)
    (d / "541_351.jpg").write_bytes(_jpg())
    (d / "_empty.txt").write_text("541_352\n")
    lon0, lat0 = geo.tile_to_lonlat(540, 350, z)
    lon1, lat1 = geo.tile_to_lonlat(543, 353, z)
    bbox = [str(v) for v in (lon0 + 1e-6, lat1 + 1e-6, lon1 - 1e-6, lat0 - 1e-6)]
    # needed: 3x3 inside (2 known) + 16 ring = 23 tiles -> 23 requests (see test_cache_index for the mask)
    base = ["--cache", str(tmp_path / "tc"), "preload", "--layer", "by_dop", "--zoom", str(z), "--bbox", *bbox]
    main([*base, "--dry-run"])
    assert "23 tiles to request (7 inside, 16 ring" in capsys.readouterr().out

    seen = []

    def fake_get(self, url, timeout):
        seen.append(url)
        x = int(url.split("/")[-2])
        if x == 539:
            return Resp(404)
        return Resp(200, _jpg(), {"Content-Type": "image/jpeg"})

    monkeypatch.setattr("requests.Session.get", fake_get)
    main([*base, "--rate", "1000", "--confirm-above", "10", "--yes"])
    out = capsys.readouterr().out
    assert len(seen) == 23 and "Done: 18 downloaded, 0 empty, 5 failed" in out
    main([*base, "--dry-run"])  # resumable: only the permanent errors are left, and they are skipped
    assert "0 tiles to request" in capsys.readouterr().out
    with CacheIndex(tmp_path / "tc") as idx:
        assert len(idx.permanent_errors("by_dop", z)) == 5
        assert idx.sync("by_dop", z, apply=False).in_sync

    # more requests than --confirm-above, no --yes and no terminal: refused before any request
    seen.clear()
    with pytest.raises(SystemExit, match="confirm with --yes"):
        main([*base, "--retry-errors", "--confirm-above", "1"])
    assert seen == []

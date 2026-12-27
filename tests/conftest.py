"""Shared test fixtures: a synthetic tile cache, and guards that keep offline tests off the real cache and network.

The synthetic cache replaces the local tile cache in the tests: a seeded, field-like landscape
is cut into 256 px JPEG tiles at real z15 tile coordinates (around Munich, Marienplatz), so code that converts between
lon/lat and tiles works unchanged. It is generated once per session in a temp
dir (≈ 2 s); no imagery is committed, so there is no licence question and no repo growth.
"""

import socket
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from maplocate import geo

TILE = 256


def synthetic_landscape(width: int, height: int, seed: int = 0) -> np.ndarray:
    """RGB uint8 image that looks enough like farmland for the edge matchers: fields, roads, a river, houses, noise.

    The structure is local (fields 40–260 px), so every window of a few tiles is distinct, like real imagery.
    """
    rng = np.random.default_rng(seed)
    img = np.empty((height, width, 3), np.uint8)
    img[:] = (95, 120, 80)
    n_fields = width * height // 9000
    for _ in range(n_fields):
        c = rng.uniform((0, 0), (width, height))
        r = rng.uniform(40, 260)
        ang = np.sort(rng.uniform(0, 2 * np.pi, 5))
        pts = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang) * rng.uniform(0.4, 1.0)], 1).astype(np.int32)
        base = rng.integers(50, 210)
        color = (int(base * rng.uniform(0.7, 1.0)), int(base), int(base * rng.uniform(0.6, 0.9)))
        cv2.fillConvexPoly(img, cv2.convexHull(pts), color)
    for _ in range(width * height // 400_000):  # roads: polylines with a few bends
        p = rng.uniform((0, 0), (width, height))
        heading = rng.uniform(0, 2 * np.pi)
        pts = [p.copy()]
        for _ in range(6):
            heading += rng.normal(0, 0.35)
            p = p + rng.uniform(200, 600) * np.array([np.cos(heading), np.sin(heading)])
            pts.append(p.copy())
        cv2.polylines(img, [np.array(pts, np.int32)], False, (200, 200, 195), int(rng.integers(3, 7)))
    river = np.convolve(np.cumsum(rng.normal(0, 6, height + 200)), np.ones(201) / 201, "valid") + width * 0.4
    for y in range(height):
        x = int(river[y])
        img[y, max(0, x - 9) : max(0, x + 9)] = (60, 80, 95)
    for _ in range(width * height // 30_000):  # houses: small bright rectangles
        x, y = rng.integers(0, width - 20), rng.integers(0, height - 20)
        w, h = rng.integers(6, 18, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (170, 90, 80), -1)
    noise = rng.standard_normal(img.shape, dtype=np.float32) * 6
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def write_tile_cache(root: Path, image: np.ndarray, layer: str, zoom: int, x0: int, y0: int) -> Path:
    """Cut ``image`` (RGB) into tiles ``<root>/<layer>/<zoom>/<x>_<y>.jpg`` starting at tile (x0, y0)."""
    d = Path(root) / layer / str(zoom)
    d.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for j in range(image.shape[0] // TILE):
        for i in range(image.shape[1] // TILE):
            tile = bgr[j * TILE : (j + 1) * TILE, i * TILE : (i + 1) * TILE]
            cv2.imwrite(str(d / f"{x0 + i}_{y0 + j}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Path(root)


@dataclass(frozen=True)
class SyntheticCache:
    root: Path  # pass as cache_dir / --cache
    layer: str
    zoom: int
    x0: int
    y0: int
    w: int
    h: int
    lat: float  # a reference location well inside the covered area (Munich, Marienplatz)
    lon: float

    def covers(self, x: int, y: int) -> bool:
        return self.x0 <= x < self.x0 + self.w and self.y0 <= y < self.y0 + self.h


@pytest.fixture(scope="session")
def tile_cache(tmp_path_factory) -> SyntheticCache:
    """24×24 z15 tiles of 'by_dop' around 48.13743 N / 11.57549 E (tile 17437/11371), offsets -8..+15."""
    lat, lon = 48.13743, 11.57549
    cx, cy = (int(v) for v in geo.lonlat_to_tile(lon, lat, 15))
    x0, y0, n = cx - 8, cy - 8, 24
    root = tmp_path_factory.mktemp("tile_cache")
    write_tile_cache(root, synthetic_landscape(n * TILE, n * TILE, seed=15), "by_dop", 15, x0, y0)
    return SyntheticCache(root, "by_dop", 15, x0, y0, n, n, lat, lon)


# -- guards ----------------------------------------------------------------------------------------------------------
_real_connect = socket.socket.connect


@pytest.fixture(autouse=True)
def _offline_and_isolated(request, monkeypatch, tmp_path):
    """Offline tests get no network (loopback stays allowed) and no access to the real cache or config.

    - Socket connections to anything but localhost raise, so a forgotten ``download=True`` fails loudly.
    - The working directory is a temp dir and MAPLOCATE_* point there, so the repo's ``.tile_cache`` (relative
      library defaults) and ``maplocate.toml`` are out of reach.
    """
    if request.node.get_closest_marker("network"):
        return

    def guarded(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(f"offline test tried to connect to {address!r}; mark it with @pytest.mark.network")
        return _real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    work = tmp_path / "_cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    (work / "maplocate.toml").write_text("# empty: tests run without the repo config\n")
    monkeypatch.setenv("MAPLOCATE_CONFIG", str(work / "maplocate.toml"))
    monkeypatch.setenv("MAPLOCATE_CACHE", str(work / "no_cache"))
    monkeypatch.setenv("MAPLOCATE_RUNS", str(work / "runs"))
    monkeypatch.setenv("MAPLOCATE_LOCKS", str(work / "locks"))  # never the real user directory
    monkeypatch.delenv("MAPLOCATE_PROVIDERS", raising=False)
    monkeypatch.delenv("MAPLOCATE_TESTCASES", raising=False)
    for var in ("CONFIG", "CACHE", "RUNS", "PROVIDERS", "TESTCASES"):  # the legacy names (up to v0.7.0) from a shell
        monkeypatch.delenv(f"MAPMATCH_{var}", raising=False)


@pytest.fixture(autouse=True)
def _no_run_log_left_behind():
    """A test that runs a heavy command through cli.main starts a run log (runlog.start): detach it afterwards, so
    the next test's logging, faulthandler and spawned workers are not tied to this test's temp directory."""
    yield
    from maplocate import progress, runlog

    progress.end()  # a run's progress ends with it
    runlog.stop()

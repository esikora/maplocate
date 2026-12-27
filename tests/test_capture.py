"""Fragment capture tool: JS geometry (via Node, if available) and automatic registration."""

import math
import shutil
import subprocess
from pathlib import Path

import cv2
import pytest

from maplocate import geo

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_capture_geometry_js():
    r = subprocess.run(["node", str(ROOT / "tools/fragment_capture/test_geometry.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FAIL" not in r.stdout


def test_capture_scale_range_matches_engine():
    """The page's built-in scale range (fallback for file://) equals the one the server serves from the engine."""
    import json
    import re

    from maplocate.capture_server import matcher_range

    html = (ROOT / "tools/fragment_capture/index.html").read_text(encoding="utf-8")
    m = re.search(r"const MATCHER_SCALES = (\{[^}]*\});", html)
    assert m, "MATCHER_SCALES not found in index.html"
    built_in = json.loads(re.sub(r"(\w+):", r'"\1":', m.group(1)))
    assert built_in == matcher_range(), "update MATCHER_SCALES in tools/fragment_capture/index.html"


def test_capture_server_serves_matcher_range(tmp_path):
    """GET /api/matcher on the local server (loopback only)."""
    import functools
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from maplocate import capture_server

    handler = functools.partial(capture_server._Handler, directory=str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        port = httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/matcher", timeout=10) as r:
            got = json.loads(r.read())
        assert got == capture_server.matcher_range()
        assert got["lo"] < 1.0 < got["hi"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_search_grid_hints():
    from maplocate.register import search_grid

    zoom, scales, angles = search_grid(None, None)
    assert zoom == 15 and scales[0] == pytest.approx(0.5) and scales[-1] == pytest.approx(2.0) and len(angles) == 36
    zoom, scales, angles = search_grid(0.25, 90.0)  # screenshot at ~z17 -> searched on z16 tiles
    assert zoom == 16 and min(scales) < 0.5 < max(scales)
    assert sorted(angles) == [80.0, 90.0, 100.0]


def test_register_fragment_recovers_pose(tile_cache):
    """Cut a rotated, rescaled fragment from z15 tiles; registration from 600 m away must recover it."""
    from maplocate.register import register_fragment
    from maplocate.tiles import TileStore, build_mosaic

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 7)
    mosaic = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box)
    gray = mosaic.gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    angle, scale = 25.0, 1.2  # fragment = map rotated 25 deg CCW, 1.2 map px per fragment px
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 160 - cy
    frag = cv2.warpAffine(gray, m, (400, 320))
    r = register_fragment(
        frag, lat + 0.004, lon - 0.005, scale_hint_z15=1.2, angle_hint=20.0, cache_dir=tile_cache.root, download=False
    )
    assert r.ok
    flon, flat = geo.tile_to_lonlat(r.cx / 256, r.cy / 256, r.zoom)
    err_m = math.hypot((flon - lon) * 111320 * math.cos(math.radians(lat)), (flat - lat) * 110574)
    assert err_m < 25
    assert abs((r.angle - angle + 180) % 360 - 180) <= 1.0
    assert r.s * 2 ** (15 - r.zoom) == pytest.approx(scale, rel=0.03)

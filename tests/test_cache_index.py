"""Tile cache index: sync with the zoom folders, incremental updates from TileStore, region relation,
status, coverage map, verify/decode and clean-cache. All offline, on a small fake cache."""

import io
import os

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box as shp_box

from maplocate import geo
from maplocate.cache_index import INSIDE, OUTSIDE, RING, CacheIndex, compute_region_mask, coverage_image, zoom_status
from maplocate.cli import main
from maplocate.downloader import Downloader, ProviderPolicy
from maplocate.tiles import TileStore

Z = 10


def _jpg(color=(90, 120, 60), black_cols=0) -> bytes:
    arr = np.zeros((256, 256, 3), np.uint8)
    arr[:] = color
    arr[:, :black_cols] = 0
    arr[::7, ::5] = 200  # some texture, so it is not a blank image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _blank() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def cache(tmp_path):
    d = tmp_path / "tc" / "by_dop" / str(Z)
    d.mkdir(parents=True)
    for x in range(540, 544):
        for y in range(350, 353):
            (d / f"{x}_{y}.jpg").write_bytes(_jpg(black_cols=200 if x == 543 else 0))
    (d / "_empty.txt").write_text("544_350\n544_351\n")
    (d / "notes.txt").write_text("x")
    return tmp_path / "tc"


def test_sync_builds_and_updates_index(cache):
    with CacheIndex(cache) as idx:
        assert idx.layers_and_zooms_on_disk() == [("by_dop", Z)]
        r = idx.sync("by_dop", Z)
        assert (r.n_files, r.n_empty_listed, r.added, r.changed, r.removed) == (12, 2, 14, 0, 0)
        assert r.skipped == ["notes.txt"] and idx.is_scanned("by_dop", Z)
        assert idx.sync("by_dop", Z).in_sync

        d = cache / "by_dop" / str(Z)
        (d / "540_350.jpg").unlink()
        (d / "541_350.jpg").write_bytes(_jpg((10, 200, 10)))
        os.utime(d / "541_350.jpg", (1e9, 1e9))
        (d / "545_352.png").write_bytes(b"\x89PNG")
        dry = idx.sync("by_dop", Z, apply=False)
        assert (dry.added, dry.changed, dry.removed, dry.applied) == (1, 1, 1, False)
        assert not idx.sync("by_dop", Z, apply=False).in_sync  # a dry run changes nothing
        idx.sync("by_dop", Z)
        st = zoom_status(idx, "by_dop", Z)
        assert st.counts == {"present": 12, "empty": 2}


def test_tilestore_records_downloads_empties_and_errors(cache):
    with CacheIndex(cache) as idx:
        idx.sync("by_dop", Z)
    responses = {
        (600, 400): (200, _jpg()),
        (601, 400): (200, _blank()),
        (602, 400): (404, b""),
        (603, 400): (503, b""),
    }

    class Resp:
        def __init__(self, code, content):
            self.status_code, self.content = code, content
            self.headers = {"Content-Type": "image/jpeg"}

    class Session:
        def get(self, url, timeout):
            x, y = (int(v) for v in url.rstrip("/").split("/")[-2:])
            return Resp(*responses[(x, y)])

    def store_for(path, **kw):
        policy = ProviderPolicy("test", rate=1000, burst=1000, retries=2, backoff_base=0)
        dl = Downloader(policy, session=Session(), sleep=lambda s: None)
        return TileStore("by_dop", path, download=True, downloader=dl, **kw)

    store = store_for(cache)
    assert store.get_path(600, 400, Z) is not None
    assert store.get_path(601, 400, Z) is None and store.is_known_empty(601, 400, Z)
    assert store.get_path(602, 400, Z) is None and store.get_path(603, 400, Z) is None
    assert store.downloader.stats.requests == 1 + 1 + 1 + 2  # 404: no retry; 503: retried
    with CacheIndex(cache) as idx:
        t = idx.tiles("by_dop", Z)
        got = {(int(x), int(y)): s for x, y, s in zip(t["x"], t["y"], t["status"], strict=True)}
        assert got[(600, 400)] == "present" and got[(601, 400)] == "empty" and got[(602, 400)] == "error"
        i = next(k for k, (x, y) in enumerate(zip(t["x"], t["y"], strict=True)) if (x, y) == (600, 400))
        assert t["black"][i] == pytest.approx(0.0, abs=0.01) and t["corrupt"][i] == 0  # decoded at download
        rows = dict(
            idx._db.execute("SELECT x, err || ' ' || err_kind || ' ' || attempts FROM tiles WHERE status='error'")
        )
        assert rows == {602: "HTTP 404 permanent 1", 603: "HTTP 503 transient 2"}
        assert idx.permanent_errors("by_dop", Z) == {(602, 400)}
        assert idx.sync("by_dop", Z, apply=False).in_sync  # incremental updates match the disk

    # a new store skips the permanent error, but retries the transient one; retry_errors retries both
    s = store_for(cache)
    assert s.get_path(602, 400, Z) is None and s.get_path(603, 400, Z) is None
    assert s.downloader.stats.requests == 2
    s = store_for(cache, retry_errors=True)
    s.get_path(602, 400, Z)
    assert s.downloader.stats.requests == 1

    # without an index file, TileStore never creates one (index=None)
    other = cache.parent / "other"
    store_for(other).get_path(600, 400, Z)
    assert not (other / "_index.sqlite").exists()


def test_region_mask_inside_ring_outside():
    # a small polygon: tile corners at z10 near (10.0 E, 49.5 N)
    lon0, lat0 = geo.tile_to_lonlat(540, 350, Z)
    lon1, lat1 = geo.tile_to_lonlat(543, 353, Z)
    region = geo.Region(shp_box(lon0 + 1e-6, lat1 + 1e-6, lon1 - 1e-6, lat0 - 1e-6), "test")
    m = compute_region_mask(region, Z)
    rel = {(x, y): int(m.lookup(np.array([x]), np.array([y]))[0]) for x in range(537, 547) for y in range(347, 357)}
    # The box is shrunk by 1e-6 deg, so only the corners x 541..542, y 351..352 are inside. Tiles touching
    # one of them (x 540..542, y 350..352) are INSIDE, their neighbors RING, the rest OUTSIDE.
    inside = {(x, y) for x in range(540, 543) for y in range(350, 353)}
    ring = {(x, y) for x in range(539, 544) for y in range(349, 354)} - inside
    assert {k for k, v in rel.items() if v == INSIDE} == inside
    assert {k for k, v in rel.items() if v == RING} == ring
    assert rel[(538, 351)] == OUTSIDE and rel[(546, 356)] == OUTSIDE


def test_region_mask_with_a_hole():
    # a 9x9-tile box with a 5x5-tile hole: tiles touching an inside corner are INSIDE, the hole's centre tiles
    # (more than one tile from any inside corner) OUTSIDE, the tiles between RING
    lon0, lat0 = geo.tile_to_lonlat(540, 350, Z)
    lon1, lat1 = geo.tile_to_lonlat(549, 359, Z)
    hlon0, hlat0 = geo.tile_to_lonlat(542, 352, Z)
    hlon1, hlat1 = geo.tile_to_lonlat(547, 357, Z)
    eps = 1e-6
    poly = shp_box(lon0 + eps, lat1 + eps, lon1 - eps, lat0 - eps).difference(
        shp_box(hlon0 - eps, hlat1 - eps, hlon1 + eps, hlat0 + eps)
    )
    m = compute_region_mask(geo.Region(poly, "holey"), Z)
    rel = lambda x, y: int(m.lookup(np.array([x]), np.array([y]))[0])  # noqa: E731
    assert rel(541, 351) == INSIDE  # touches the inside corners around the hole
    assert rel(542, 352) == RING and rel(546, 356) == RING  # hole tiles next to inside tiles: still needed
    assert rel(544, 354) == OUTSIDE  # the hole's centre
    assert not m.needed[354 - m.y0, 544 - m.x0]


def test_status_with_region_map_decode_and_cli(cache, tmp_path, capsys):
    lon0, lat0 = geo.tile_to_lonlat(540, 350, Z)
    lon1, lat1 = geo.tile_to_lonlat(545, 353, Z)
    region = geo.Region(shp_box(lon0 + 1e-6, lat1 + 1e-6, lon1 - 1e-6, lat0 - 1e-6), "test")
    with CacheIndex(cache) as idx:
        idx.sync("by_dop", Z)
        s = zoom_status(idx, "by_dop", Z, region)
        assert s.n_partial is None  # nothing decoded yet
        assert s.by_relation["inside"]["present"] == 12 and s.by_relation["inside"]["empty"] == 2
        assert s.missing() == s.needed["inside"] + s.needed["ring"] - 14
        n, bad = idx.decode_check("by_dop", Z)
        assert (n, bad) == (12, 0)
        s = zoom_status(idx, "by_dop", Z, region)
        assert s.n_partial == 3 and s.n_decoded == 12  # column x=543 is 78% black
        img = coverage_image(idx, "by_dop", Z, region)
        m = idx.region_mask(region, Z)
        assert tuple(img[350 - m.y0, 540 - m.x0]) == (80, 170, 60)  # present
        assert tuple(img[350 - m.y0, 543 - m.x0]) == (40, 200, 230)  # partial
        assert tuple(img[350 - m.y0, 544 - m.x0]) == (190, 190, 190)  # empty
        assert tuple(img[0, 0]) == (255, 255, 255)  # outside

    (cache / "by_dop" / str(Z) / "542_352.jpg").write_bytes(b"not a jpeg")
    main(["--cache", str(cache), "cache", "verify", "--repair", "--decode"])
    out = capsys.readouterr().out
    assert "1 changed" in out and "1 corrupt" in out
    main(["--cache", str(cache), "cache", "status", "--bbox", str(lon0), str(lat1), str(lon1), str(lat0)])
    out = capsys.readouterr().out
    assert "by_dop" in out and "present" in out and "edge maps: none" in out
    main(["--cache", str(cache), "cache", "status", "--layer", "by_dop", "--zoom", str(Z), "--region", ""])
    out = capsys.readouterr().out
    assert "12 present" in out and "1 corrupt" in out
    png = tmp_path / "cov.png"
    main(["--cache", str(cache), "cache", "map", "--layer", "by_dop", "--zoom", str(Z), "--region", "", "-o", str(png)])
    assert png.exists()


def test_clean_cache_uses_index(cache, capsys):
    d = cache / "by_dop" / str(Z)
    (d / "546_350.jpg").write_bytes(_blank())
    (d / "546_351.jpg").write_bytes(b"")
    with CacheIndex(cache) as idx:
        idx.sync("by_dop", Z)
    main(["--cache", str(cache), "clean-cache"])
    assert "2 empty tiles deleted" in capsys.readouterr().out
    assert not (d / "546_350.jpg").exists() and "546_350" in (d / "_empty.txt").read_text()
    with CacheIndex(cache) as idx:
        assert idx.sync("by_dop", Z, apply=False).in_sync
        assert zoom_status(idx, "by_dop", Z).counts["empty"] == 4

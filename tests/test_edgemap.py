"""Precomputed edge map (edgemap.py): block representation, window source, matcher on precomputed representations."""

import math

import cv2
import numpy as np
import pytest
from test_matchers import _field_pattern

from maplocate.edgemap import RepSource, represent_block


def test_represent_block_levels_and_validity():
    img = cv2.cvtColor(_field_pattern(1024), cv2.COLOR_GRAY2RGB)
    img[:, :256] = 0  # a missing tile column (or the provider's no-data fill)
    valid = np.ones(img.shape[:2], bool)
    reps = represent_block(img, valid)
    assert set(reps) == {0.125, 0.25}
    for ws, (rep, v) in reps.items():
        assert rep.dtype == np.uint8 and v.dtype == np.uint8 and rep.shape == (round(1024 * ws),) * 2
        n = round(256 * ws)
        assert not v[:, : n - 1].any() and v[:, n + 1 :].all()  # the black area is invalid (exact zeros)
        assert rep[:, n + 1 : n + 3].mean() < rep[:, 2 * n :].mean()  # no artificial edge along the fill border


def test_rep_source_grid_and_slicing():
    rep = np.arange(64, dtype=np.uint8).reshape(8, 8)
    src = RepSource({0.25: (rep, np.ones_like(rep))}, shape=(24, 24), origin=(-4, -8))
    r, v = src.get(0.25, 0, 0, 8, 8)
    assert r.shape == (2, 2) and r[0, 0] == rep[2, 1] and v.all()
    assert RepSource.align(0.25, 7) == 4 and RepSource.align(0.125, 23) == 16
    with pytest.raises(ValueError, match="pixel grid"):
        src.get(0.25, 2, 0, 8, 8)
    with pytest.raises(ValueError, match="pixel grid"):
        RepSource({0.125: (rep, rep)}, shape=(8, 8), origin=(-4, 0))


def test_match_source_finds_what_match_finds():
    """The matcher on the block representation (with context around the window) finds the same pose as the matcher
    on the window's mosaic; scores differ only by context near crop borders and the uint8 rounding."""
    from maplocate.matchers import CoarseToFineMatcher

    big = _field_pattern(1792, seed=3)
    cx, cy, angle, scale = 800 + 256, 700 + 256, 177.5, 1.3
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    ref = cv2.warpAffine(big, m, (400, 400))
    matcher = CoarseToFineMatcher(
        ref, angles=range(0, 360, 10), scales=(1.15, 1.3, 1.45), coarse="circle", ecc=True, pixel_validity=True
    )
    window = big[256:-256, 256:-256]
    a = matcher.match(window, np.ones(window.shape, bool))
    reps = represent_block(big, np.ones(big.shape, bool))
    b = matcher.match_source(RepSource(reps, window.shape, origin=(-256, -256)))
    assert a is not None and b is not None
    assert math.hypot(b.x - a.x, b.y - a.y) < 3 and abs(b.angle - a.angle) < 0.3 and abs(b.scale / a.scale - 1) < 0.005
    assert b.score == pytest.approx(a.score, abs=0.02)
    assert math.hypot(b.x - (cx - 256), b.y - (cy - 256)) < 10


def test_a_block_of_windows_matches_like_each_window_alone():
    """CoarseToFineMatcher.match_sources / coarse_sources (blocks, search.WINDOW_BLOCK) = one window at a time, exactly,
    with the mirrored fragment and windows of different sizes in the block."""
    from maplocate.matchers import CoarseToFineMatcher

    big = _field_pattern(1792, seed=3)
    cx, cy = 900, 800
    m = cv2.getRotationMatrix2D((cx, cy), 177.5, 1.0 / 1.3)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    ref = cv2.flip(cv2.warpAffine(big, m, (400, 400)), 1)
    matcher = CoarseToFineMatcher(ref, angles=range(0, 360, 20), scales=(1.15, 1.3), coarse="circle", mirror=True)
    reps = represent_block(big, np.ones(big.shape, bool))
    sources = [
        RepSource(reps, (1280, 1280), origin=(-256, -256)),
        RepSource(reps, (1024, 1024), origin=(-512, -256)),
        RepSource(reps, (1024, 1280), origin=(0, -512)),
    ]

    def key(r):
        return None if r is None else (r.score, r.x, r.y, r.angle, r.scale, r.margin, r.extra)

    block = matcher.match_sources(sources)
    assert [key(r) for r in block] == [key(matcher.match_source(s)) for s in sources]
    assert block[0].extra["mirrored"] and math.hypot(block[0].x - (cx - 256), block[0].y - (cy - 256)) < 10
    coarse = matcher.coarse_sources(sources, 3)
    assert [[key(c) for c in cs] for cs in coarse] == [[key(c) for c in matcher.coarse_source(s, 3)] for s in sources]


def test_build_and_read_the_edge_map(tile_cache, tmp_path):
    """Builder (blocks of 16 tiles with a 1-tile margin) and store: a window read from the map equals the block
    representation of that window computed with the same context, and the build resumes."""
    from maplocate import edgemap
    from maplocate.geo import TileBox
    from maplocate.tiles import TileStore, build_mosaic

    c = tile_cache
    ext = TileBox(c.x0 + 1, c.y0 + 1, 20, 18, c.zoom)  # 2 x 2 blocks, the last ones partial
    seen = []
    d = edgemap.build_edgemap(tmp_path / "em", c.layer, c.root, ext, on_progress=lambda n, t: seen.append((n, t)))
    assert seen[-1] == (4, 4)
    store = edgemap.EdgeMapStore(d)
    assert store.meta["complete"] and store.extent == ext

    win = TileBox(ext.x0 + 3, ext.y0 + 2, 6, 6, c.zoom)  # inside block (0, 0): context = the block's margin
    blk = TileBox(ext.x0 - 1, ext.y0 - 1, 18, 18, c.zoom)
    mos = build_mosaic(TileStore(c.layer, c.root, download=False), blk, min_coverage=0)
    reps = represent_block(mos.image, mos.valid)
    src = store.source(win)
    for ws in (0.125, 0.25):
        px = round(256 * ws)
        r, v = src.reps[ws]
        ref = reps[ws][0][3 * px : 9 * px, 4 * px : 10 * px]
        assert np.array_equal(np.asarray(r), ref[: r.shape[0], : r.shape[1]]) and np.asarray(v).all()

    outside = TileBox(ext.x0 - 2, ext.y0, 4, 4, c.zoom)  # half outside the map: invalid there
    _r, v = store.source(outside).reps[0.125]
    assert not v[:, :64].any() and v[:, 64:].all()

    (d / "blocks_done.txt").write_text("0,0\n1,0\n")  # resume: only the two missing blocks
    seen.clear()
    edgemap.build_edgemap(d, c.layer, c.root, ext, on_progress=lambda n, t: seen.append((n, t)))
    assert [n for n, _t in seen] == [3, 4]
    with pytest.raises(ValueError, match="other parameters or extent"):
        edgemap.build_edgemap(d, c.layer, c.root, TileBox(ext.x0, ext.y0, 16, 16, c.zoom))

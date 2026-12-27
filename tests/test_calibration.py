"""hybrid v6: the wide scale range with two renderings, and the coarse scores
calibrated per scale (calibration.py)."""

import math

import cv2
import numpy as np
import pytest
from conftest import synthetic_landscape

from maplocate.calibration import calibrate_spec, needs_calibration
from maplocate.engines import SCALES_15PCT, SCALES_WIDE, get_engine
from maplocate.geo import TileBox
from maplocate.matchers.circle import CircleCoarseMatcher
from maplocate.matchers.template import Rendering, render_scale_of, render_scales_of
from maplocate.preprocess import get_representation
from maplocate.tiles import TileStore, build_mosaic


def test_render_scales_split_at_one():
    assert render_scales_of(SCALES_15PCT) == render_scale_of(SCALES_15PCT) == 1.265  # v5's single rendering
    assert render_scales_of((0.6, 0.8)) == render_scale_of((0.6, 0.8))
    lo, hi = render_scales_of(SCALES_WIDE)
    assert lo == render_scale_of((0.6, 0.69, 0.79, 0.9)) and hi == 1.265


def test_the_upper_range_renders_as_before():
    """With a second rendering for the small scales, every scale from 1.0 up (incl. the refinement's ±0.1) is
    resampled from the same rendering as in v5, so in-range results do not change."""
    img = cv2.cvtColor(synthetic_landscape(400, 300, seed=3), cv2.COLOR_RGB2GRAY)
    rep = get_representation("edges")
    one = Rendering(img, rep, 0.5, render_scale_of(SCALES_15PCT))
    two = Rendering(img, rep, 0.5, render_scales_of(SCALES_WIDE))
    for s in (0.98, 1.0, 1.15, 1.3, 1.6, 1.7):
        assert np.array_equal(one.at(s, 0.125), two.at(s, 0.125))
    small = Rendering(img, rep, 0.5, render_scale_of((0.6, 0.69, 0.79, 0.9)))
    assert np.array_equal(small.at(0.7, 0.125), two.at(0.7, 0.125))


def _windows(n=6, size=512, seed=0):
    rng = np.random.default_rng(seed)
    big = cv2.cvtColor(synthetic_landscape(1600, 1600, seed=11), cv2.COLOR_RGB2GRAY)
    out = []
    for _ in range(n):
        x, y = rng.integers(0, 1600 - size, 2)
        out.append(big[y : y + size, x : x + size])
    return big, out


def test_null_stats_and_calibrated_peaks():
    big, wins = _windows()
    ref = big[300:600, 500:800]
    kw = {"angles": range(0, 360, 30), "scales": (0.7, 1.0, 1.4), "work_scale": 0.25}
    raw = CircleCoarseMatcher(ref, **kw)
    prepared = []
    for w in wins:
        r = raw._represent(w)
        prepared.append((r, np.ones(r.shape, np.float32)))
    stats = raw.null_stats(prepared)
    assert set(stats) == {0.7, 1.0, 1.4} and all(sd > 0 for _mu, sd in stats.values())
    # small templates spread wider: the reason for the calibration
    assert stats[0.7][1] > stats[1.4][1]

    cal = CircleCoarseMatcher(ref, scale_norm=stats, **kw)
    p_raw = raw.peaks(None, None, per_map=2, prepared=prepared[0])
    p_cal = cal.peaks(None, None, per_map=2, prepared=prepared[0])
    assert [p[1:] for p in p_raw] == [p[1:] for p in p_cal]  # same places and poses, scores converted
    for pr, pc in zip(p_raw, p_cal, strict=True):
        mu, sd = stats[pr[4]]
        assert pc[0] == pytest.approx((pr[0] - mu) / sd, rel=1e-5)
    with pytest.raises(ValueError, match="no scale calibration"):
        CircleCoarseMatcher(ref, scale_norm={1.0: stats[1.0]}, **kw).peaks(None, None, prepared=prepared[0])


def test_calibrate_spec_on_the_search_windows(tile_cache, tmp_path):
    c = tile_cache
    store = TileStore(c.layer, c.root, download=False)
    mos = build_mosaic(store, TileBox(c.x0 + 4, c.y0 + 4, 4, 4, c.zoom))
    img = tmp_path / "frag.png"
    cv2.imwrite(str(img), cv2.cvtColor(mos.image[100:400, 200:500], cv2.COLOR_RGB2BGR))
    engine = get_engine("hybrid")
    assert engine.params["scale_norm"] == "calibrated" and tuple(engine.params["scales"]) == SCALES_WIDE
    spec = engine.spec(str(img), {"scales": (0.8, 1.0, 1.25), "angles": (0, 90, 180, 270)})
    assert needs_calibration(spec)
    windows = [TileBox(c.x0 + i, c.y0 + j, 8, 8, c.zoom) for i in (0, 8, 16) for j in (0, 8, 16)]

    cal, rec = calibrate_spec(spec, c.layer, str(c.root), None, windows, n=4)
    table = cal.params["scale_calibration"]
    assert [row[0] for row in table] == [0.8, 1.0, 1.25] and all(row[2] > 0 for row in table)
    assert rec["source"] == "tiles" and rec["windows"] == 4 and rec["scales"] == table
    assert not needs_calibration(cal) and calibrate_spec(cal, c.layer, str(c.root), None, windows) == (cal, None)
    again, _ = calibrate_spec(spec, c.layer, str(c.root), None, windows, n=4)
    assert again.params["scale_calibration"] == table  # deterministic: the same sample of the plan
    m = cal.build()
    assert m.coarse.scale_norm == {s: (mu, sd) for s, mu, sd in table}
    assert m._mirrored is None or m._mirrored.coarse.scale_norm == m.coarse.scale_norm

    base = get_engine("base").spec(str(img))
    assert calibrate_spec(base, c.layer, str(c.root), None, windows) == (base, None)
    # the circle stage without a calibration keeps raw NCC scores (the matcher that measures the calibration)
    assert spec.build().coarse.scale_norm is None
    assert math.isfinite(rec["seconds"])


def test_auto_keeps_the_better_stage():
    """auto v2: the first "found"; else the better verdict, then the larger gap, then the earlier stage (a detailed run
    that misses the place must not replace a right but ambiguous smart result)."""
    from maplocate.strategies import SCALES_4PCT_WIDE, auto_pick, get_strategy

    def v(verdict, gap):
        return {"verdict": verdict, "gap_1_2": gap}

    assert auto_pick({"smart": v("found", 0.2)}) == "smart"
    assert auto_pick({"smart": v("ambiguous", 0.04), "detailed": v("found", 0.07)}) == "detailed"
    assert auto_pick({"smart": v("ambiguous", 0.04), "detailed": v("not found", 0.01)}) == "smart"
    assert auto_pick({"smart": v("not found", 0.01), "detailed": v("ambiguous", 0.03)}) == "detailed"
    assert auto_pick({"smart": v("ambiguous", 0.05), "detailed": v("ambiguous", 0.03)}) == "smart"
    assert auto_pick({"smart": v("not found", 0.01), "detailed": v("not found", 0.01)}) == "smart"
    assert auto_pick({"smart": None, "detailed": v("not found", None)}) == "detailed"
    with pytest.raises(ValueError):
        auto_pick({})
    # detailed v3 reaches the scales of hybrid v6
    s = get_strategy("detailed").params["matcher"]["scales"]
    assert s == SCALES_4PCT_WIDE and len(s) == 26 and 0.6 <= min(s) < 0.61 and max(s) == 1.6


def test_small_scale_penalty():
    """hybrid v6 (§6.8): a refined match below scale 1.0 scores NCC - k ln(1/scale); poses unchanged."""
    from maplocate.matchers.template import CoarseToFineMatcher

    big = synthetic_landscape(900, 900, seed=5)
    ref = cv2.resize(big[300:600, 250:550], None, fx=1 / 0.8, fy=1 / 0.8, interpolation=cv2.INTER_LINEAR)
    kw = {"coarse": "circle", "angles": range(0, 360, 30), "scales": (0.7, 0.8, 0.9), "ecc": True}
    plain = CoarseToFineMatcher(ref, **kw).match(big)
    pen = CoarseToFineMatcher(ref, small_scale_penalty=0.2, **kw).match(big)
    assert plain.scale < 1.0 and (pen.x, pen.y, pen.scale) == (plain.x, plain.y, plain.scale)
    assert pen.extra["ncc"] == plain.score
    assert pen.score == pytest.approx(plain.score - 0.2 * math.log(1 / plain.scale))
    assert "ncc" not in plain.extra

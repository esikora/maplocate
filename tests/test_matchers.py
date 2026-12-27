"""Synthetic tests: a crop of a structured image, rotated and rescaled, must be found again."""

import math

import cv2
import numpy as np
import pytest

from maplocate.matchers import RotScaleTemplateMatcher


def _field_pattern(size=1024, seed=0):
    """Random polygonal 'fields' with different brightness, plus some lines ('roads')."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 120, np.uint8)
    for _ in range(140):
        pts = rng.integers(0, size, (4, 2)).astype(np.int32)
        cv2.fillConvexPoly(img, cv2.convexHull(pts), int(rng.integers(40, 220)))
    for _ in range(25):
        p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
        cv2.line(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), 230, 3)
    return img


@pytest.mark.parametrize(("angle", "scale"), [(0, 1.0), (180, 1.0), (90, 1.25)])
def test_rotscale_template_finds_crop(angle, scale):
    mosaic = _field_pattern()
    cx, cy = 600, 450
    # reference = map rotated by `angle` around (cx, cy), downscaled by `scale`, cropped
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 150 - cx
    m[1, 2] += 150 - cy
    ref = cv2.warpAffine(mosaic, m, (300, 300))
    matcher = RotScaleTemplateMatcher(
        ref, representation="edges", angles=range(0, 360, 10), scales=(1.0, 1.25), work_scale=0.5
    )
    res = matcher.match(mosaic)
    assert res is not None
    assert math.hypot(res.x - cx, res.y - cy) < 15
    assert res.angle % 360 == pytest.approx(angle % 360, abs=1)
    assert res.scale == pytest.approx(scale)
    assert res.margin > 0.05


@pytest.mark.parametrize(("angle", "scale"), [(90, 1.3), (180, 1.0), (30, 1.15)])
def test_circle_coarse_finds_crop(angle, scale):
    from maplocate.matchers.circle import CircleCoarseMatcher

    mosaic = _field_pattern(1536, seed=3)
    cx, cy = 780, 720
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    ref = cv2.warpAffine(mosaic, m, (400, 400))
    matcher = CircleCoarseMatcher(ref, angles=range(0, 360, 10), scales=(1.0, 1.15, 1.3), work_scale=0.25)
    res = matcher.match(mosaic)
    assert res is not None and res.score > 0.8
    assert math.hypot(res.x - cx, res.y - cy) < 15
    assert res.angle % 360 == pytest.approx(angle % 360, abs=1) and res.scale == pytest.approx(scale)
    assert matcher.footprint_px() == math.ceil(400 * 1.3)  # the disk: short side x max scale


@pytest.mark.parametrize("angle", [0.0, 30.0])
def test_circle_ncc_equals_masked_cv2_match_template(angle):
    """Cross-check of the FFT implementation: the score map equals OpenCV's masked TM_CCOEFF_NORMED with the
    disk template and mask (independent, direct computation)."""
    from maplocate.matchers.circle import CircleCoarseMatcher

    mosaic = _field_pattern(400, seed=5)
    ref = mosaic[100:220, 140:270]
    m = CircleCoarseMatcher(ref, "gray", angles=(angle,), scales=(1.0,), work_scale=1.0, rep_scale=1.0, min_valid=0)
    (scale, a, d, res) = next(m.score_maps(mosaic))
    t0 = m._templates[1.0][2][(1.0, angle)][0]  # zero-mean disk template (level 1); the mask is the disk
    rep = m._represent(mosaic)
    ref_map = cv2.matchTemplate(rep, t0, cv2.TM_CCOEFF_NORMED, mask=m._masks[1.0])
    assert res.shape == ref_map.shape and d == min(ref.shape)
    ok = res > -1  # placements the flat-area rule rejects are compared only where both are defined
    assert ok.mean() > 0.95
    assert np.abs(res[ok] - ref_map[ok]).max() < 2e-3
    if angle == 0.0:  # the crop scores highest at its own position (not exactly 1: the representation is per image)
        y, x = np.unravel_index(np.argmax(res), res.shape)
        assert res[y, x] > 0.99 and (x, y) == (140 + (130 - d) // 2, 100)


@pytest.mark.parametrize("coarse", ["rect", "circle"])
def test_coarse_to_fine_refines_off_grid_pose(coarse):
    from maplocate.matchers import CoarseToFineMatcher

    mosaic = _field_pattern(1536, seed=3)
    cx, cy, angle, scale = 800, 700, 177.5, 1.3
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    ref = cv2.warpAffine(mosaic, m, (400, 400))
    matcher = CoarseToFineMatcher(
        ref, angles=range(0, 360, 10), scales=(1.0, 1.15, 1.3, 1.45), fine_work_scale=0.5, coarse=coarse
    )
    res = matcher.match(mosaic)
    assert res is not None
    assert math.hypot(res.x - cx, res.y - cy) < 15
    assert abs((res.angle - angle + 180) % 360 - 180) <= 2.5
    assert res.scale == pytest.approx(scale, abs=0.051)
    assert matcher.footprint_px() == math.ceil(math.hypot(400, 400) * 1.55)  # refinement uses the full rectangle


def test_circle_max_maps_equal_max_over_hypotheses_and_pose_is_recovered():
    """The fused running max equals the max over the per-hypothesis maps (all levels), and pose_at returns the
    hypothesis that attains it at a peak."""
    from maplocate.matchers.circle import CircleCoarseMatcher

    mosaic = _field_pattern(600, seed=7)
    ref = cv2.warpAffine(mosaic, cv2.getRotationMatrix2D((300, 300), 40, 1.0), (600, 600))[220:380, 230:370]
    m = CircleCoarseMatcher(ref, angles=range(0, 360, 20), scales=(1.0, 1.2), work_scale=0.25, levels=(1.0, 1.6))
    fused = {s: (res, img) for s, _d, res, img in m.max_maps(mosaic)}
    for s, (res, img) in fused.items():
        per = np.stack(
            [r for lv in m.levels for sc, _a, _d, r in m.score_maps(mosaic, level=lv) if sc == s]
        )  # (hypotheses, ny, nx)
        assert np.abs(res - per.max(0)).max() < 1e-4
        y, x = np.unravel_index(np.argmax(res), res.shape)
        (lv, a), _c = m.pose_at(s, img, int(x), int(y))
        i = m.levels.index(lv) * len(m.angles) + m.angles.index(a)
        assert per[i, y, x] == pytest.approx(res[y, x], abs=1e-4)


def test_contrast_gate_and_levels_find_a_low_contrast_fragment():
    """A fragment with a quarter of the map's contrast gates in, is found, and reports a level above 1; the same
    fragment at full contrast stays at level 1 alone (no extra cost)."""
    from maplocate.matchers import CoarseToFineMatcher

    mosaic = cv2.GaussianBlur(_field_pattern(1536, seed=3), (0, 0), 1.0)
    cx, cy, angle, scale = 800, 700, 30.0, 1.15
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    ref = cv2.warpAffine(mosaic, m, (400, 400))
    flat = (ref.astype(np.float32) - ref.mean()) / 4 + ref.mean()
    flat = np.clip(flat, 0, 255).astype(np.uint8)
    kw = {"angles": range(0, 360, 10), "scales": (1.0, 1.15, 1.3), "fine_work_scale": 0.5, "coarse": "circle"}
    gate = {"contrast_levels": (1.0, 1.6, 2.5), "contrast_gate": 118.0}
    normal = CoarseToFineMatcher(ref, **kw, **gate)
    low = CoarseToFineMatcher(flat, **kw, **gate)
    assert normal.contrast >= 118 > low.contrast
    assert normal.levels == (1.0,) and low.levels == (1.0, 1.6, 2.5)
    assert low.describe()["contrast_levels"] == [1.0, 1.6, 2.5]
    res = low.match(mosaic)
    assert res is not None and math.hypot(res.x - cx, res.y - cy) < 15
    assert res.extra["level"] > 1.0


def test_contrast_levels_need_edges_and_the_circle_stage():
    from maplocate.matchers import CoarseToFineMatcher
    from maplocate.preprocess import get_representation

    with pytest.raises(ValueError, match="edge or ridge"):
        get_representation("gray", 1.6)
    with pytest.raises(ValueError, match="circle"):
        CoarseToFineMatcher(_field_pattern(200), coarse="rect", contrast_levels=(1.0, 1.6))


def test_flat_fragment_does_not_crash_the_circle_stage():
    """A fragment without edges at level 1 (very low contrast) must give no match or a match at a higher level, not
    a division by zero (found by the contrast sweep, 2026-11-12)."""
    from maplocate.matchers.template import CoarseToFineMatcher

    rng = np.random.default_rng(0)
    mosaic = cv2.GaussianBlur(rng.integers(0, 255, (512, 512), np.uint8), (0, 0), 2)
    flat = np.full((100, 120), 128, np.uint8)
    faint = (128 + (cv2.GaussianBlur(rng.integers(0, 255, (100, 120), np.uint8), (0, 0), 2) - 128) // 8).astype(
        np.uint8
    )
    for ref in (flat, faint):
        m = CoarseToFineMatcher(
            ref, scales=(1.0,), angles=(0.0, 90.0), coarse="circle", contrast_levels=(1.0, 1.6, 2.5), ecc=True
        )
        r = m.match(mosaic, np.ones(mosaic.shape, bool))
        assert r is None or r.extra["level"] in (1.0, 1.6, 2.5)


@pytest.mark.parametrize("coarse", ["rect", "circle"])
def test_mirror_finds_a_mirrored_fragment_and_keeps_the_pose_convention(coarse):
    """A fragment = the map rotated by ``angle``, then flipped (validation.fragment_corners): without ``mirror`` it is
    not found; with it, at the true place and angle, marked as mirrored."""
    from maplocate.matchers import CoarseToFineMatcher

    mosaic = _field_pattern(1536, seed=3)
    cx, cy, angle, scale = 800, 700, 130.0, 1.15
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / scale)
    m[0, 2] += 200 - cx
    m[1, 2] += 200 - cy
    plain = cv2.warpAffine(mosaic, m, (400, 400))
    ref = cv2.flip(plain, 1)
    kw = {"angles": range(0, 360, 10), "scales": (1.0, 1.15, 1.3), "fine_work_scale": 0.5, "coarse": coarse}
    off = CoarseToFineMatcher(ref, **kw).match(mosaic)
    on = CoarseToFineMatcher(ref, mirror=True, **kw).match(mosaic)
    assert on is not None and on.extra["mirrored"] is True
    assert math.hypot(on.x - cx, on.y - cy) < 15
    assert abs((on.angle - angle + 180) % 360 - 180) <= 2.5
    assert on.scale == pytest.approx(scale, abs=0.051)
    assert off is None or off.score < on.score - 0.2
    # an unmirrored fragment stays unmirrored with the option on
    res = CoarseToFineMatcher(plain, mirror=True, **kw).match(mosaic)
    assert not res.extra.get("mirrored") and math.hypot(res.x - cx, res.y - cy) < 15


def test_circle_block_of_windows_gives_each_window_its_own_maps():
    """max_maps_many (each template spectrum applied to a block of windows) = max_maps of each window alone, bit for
    bit, also for windows of different sizes in one block."""
    from maplocate.matchers.circle import CircleCoarseMatcher

    mosaic = _field_pattern(1024, seed=5)
    ref = mosaic[200:440, 300:520]
    m = CircleCoarseMatcher(ref, angles=range(0, 360, 30), scales=(1.0, 1.2), work_scale=0.25)
    wins = [mosaic[:768, :768], mosaic[256:, 256:], mosaic[100:868, 200:968], mosaic[:640, :896]]
    block = m.max_maps_many([m._prepare(w, None) for w in wins])
    for w, maps in zip(wins, block, strict=True):
        alone = list(m.max_maps(w))
        assert [(s, d) for s, d, _b, _i in maps] == [(s, d) for s, d, _b, _i in alone]
        for (_s, _d, b1, _i1), (_s2, _d2, b2, _i2) in zip(maps, alone, strict=True):
            np.testing.assert_array_equal(b1, b2)


def test_circle_matcher_is_freed_without_the_cyclic_gc():
    """The lazily computed spectra must not reference the matcher: a cycle kept each benchmark case's matcher (with
    its then cached spectra, 1-2 GB with the 'detailed' grid) alive until a GC run, 10 GB after six cases."""
    import gc
    import weakref

    from maplocate.matchers.circle import CircleCoarseMatcher

    rng = np.random.default_rng(0)
    ref = (rng.random((120, 120)) * 255).astype(np.uint8)
    mosaic = (rng.random((600, 600)) * 255).astype(np.uint8)
    gc.disable()
    try:
        m = CircleCoarseMatcher(ref, angles=[0.0, 90.0], scales=[1.0], work_scale=0.5)
        m.candidates(mosaic, None, k=1)
        alive = weakref.ref(m)
        del m
        assert alive() is None
    finally:
        gc.enable()


def test_memory_estimate_grows_with_the_block_and_the_mirror_not_with_a_cache():
    from maplocate.matchers import CoarseToFineMatcher

    ref = _field_pattern(400, seed=2)[:300, :360]
    kw = {"angles": range(0, 360, 10), "scales": (1.0, 1.3), "coarse": "circle"}
    plain, mirrored = CoarseToFineMatcher(ref, **kw), CoarseToFineMatcher(ref, mirror=True, **kw)
    one, eight = plain.memory_mb(16, 1, mosaic=False), plain.memory_mb(16, 8, mosaic=False)
    assert 50 < one < eight < 400  # 512 px spectra: ~1 MiB each; no cache of 72 template spectra per window size
    assert one < mirrored.memory_mb(16, 1, mosaic=False) < one + 30  # the mirrored stage adds its templates only
    assert plain.memory_mb(16, 1) > one + 100  # an RGB mosaic of 4096 px from tiles


def test_rendering_once_is_smooth_in_scale_and_runs_the_detector_once():
    """render_once (hybrid v5): the representation is computed once and resampled, so neighbouring scales give
    nearly the same template; rendered anew per scale, Canny's thresholds change it from scale to scale."""
    from maplocate.matchers.template import Rendering, render_scale_of
    from maplocate.preprocess import edges

    calls = []

    def rep(img, **kw):
        calls.append(img.shape)
        return edges(img, **kw)

    ref = _field_pattern(500, seed=4)[:330, :340]
    assert render_scale_of([1.0, 1.15, 1.6]) == 1.265
    once, per_scale = Rendering(ref, rep, 0.5, 1.265), Rendering(ref, rep, 0.5)
    assert len(calls) == 1

    def change(r):  # mean decorrelation of templates 1 % apart, at a common size (0.013 vs 0.043 when written)
        out = []
        for s in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
            a, b = r.at(s, 0.25), r.at(s * 1.01, 0.25)
            b = cv2.resize(b, a.shape[::-1], interpolation=cv2.INTER_LINEAR)
            out.append(1 - np.corrcoef(a.ravel(), b.ravel())[0, 1])
        return float(np.mean(out))

    smooth, noisy = change(once), change(per_scale)
    assert len(calls) == 1 + 12  # the per-scale rendering ran the detector for every scale, the other one not again
    assert smooth < noisy / 2


def test_render_once_is_recorded_and_shared_by_coarse_fine_and_mirrored_stages():
    from maplocate.matchers import CoarseToFineMatcher

    ref = _field_pattern(400, seed=2)[:300, :360]
    m = CoarseToFineMatcher(ref, scales=(1.0, 1.6), coarse="circle", render_once=True, mirror=True)
    assert m.describe()["render_scale"] == 1.265 and m.coarse.render_scale == 1.265
    assert m._mirrored.render_scale == 1.265 and m._fine_matcher(1.3).render_scale == 1.265
    assert CoarseToFineMatcher(ref, coarse="circle").render_scale is None  # off by default ('base' unchanged)

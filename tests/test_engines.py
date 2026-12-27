"""Search engines: registry contract, frozen 'base' = round 0, overrides; regression benchmark on real cases with
the real tile cache (marker 'regression', opt-in)."""

import json
import math
from pathlib import Path

import pytest

from maplocate import geo
from maplocate.engines import DEFAULT_ENGINE, ENGINES, get_engine
from maplocate.matchers.circle import CircleCoarseMatcher
from maplocate.matchers.template import RotScaleTemplateMatcher

ROOT = Path(__file__).resolve().parents[1]


def test_registry_contract():
    assert DEFAULT_ENGINE in ENGINES and 1 <= len([e for e in ENGINES.values() if e.status != "deprecated"]) <= 4
    for name, e in ENGINES.items():
        assert e.name == name and e.version >= 1 and e.status in ("experimental", "stable", "frozen", "deprecated")
        assert e.purpose
        rec = e.record()
        assert rec["name"] == name and rec["version"] == e.version and rec["overrides"] == {}
        json.dumps(rec)  # recorded as is
    with pytest.raises(KeyError, match="known: base"):
        get_engine("nope")


# the matcher settings validation round 0 ran with (recorded in its settings.json, 2026-11-10)
R0_MATCHER = {
    "kind": "c2f",
    "params": {
        "representation": "edges",
        "angles": [float(a) for a in range(0, 360, 10)],
        "scales": [1.0, 1.15, 1.3, 1.45, 1.6],
        "coarse_work_scale": 0.125,
        "coarse_rep_scale": 0.5,
        "fine_work_scale": 0.25,
        "top_k": 3,
    },
}


def test_base_is_the_frozen_round0_engine():
    """'base' must keep the matcher settings round 0 ran with."""
    r0 = R0_MATCHER
    base = get_engine("base")
    assert base.status == "frozen" and base.matcher == r0["kind"]
    params = base.record()["params"]
    assert params.pop("coarse") == "rect"  # the default of CoarseToFineMatcher in r0
    assert params == r0["params"]


def test_overrides_are_recorded_and_checked(tmp_path):
    e = get_engine("hybrid")
    rec = e.record({"top_k": 5, "scales": (1.2, 1.3), "fine_work_scale": None})
    assert rec["overrides"] == {"top_k": 5, "scales": [1.2, 1.3]} and rec["params"]["top_k"] == 5
    assert rec["params"]["coarse"] == "circle"
    with pytest.raises(ValueError, match="no parameters"):
        e.record({"method": "SIFT"})


@pytest.mark.parametrize(("name", "coarse_cls"), [("base", RotScaleTemplateMatcher), ("hybrid", CircleCoarseMatcher)])
def test_engines_build_their_matchers(tmp_path, name, coarse_cls):
    import cv2
    import numpy as np

    img = tmp_path / "ref.png"
    cv2.imwrite(str(img), np.random.default_rng(0).integers(0, 255, (120, 100), np.uint8))
    m = get_engine(name).spec(str(img), {"scales": (1.0,), "angles": (0.0, 90.0)}).build()
    assert isinstance(m.coarse, coarse_cls) and m.footprint_px() == math.ceil(math.hypot(100, 120) * 1.1)


# -- regression benchmark on the real cache (opt-in: uv run pytest -m regression) -------------------------------------
# Every case of the configured test-case file (maplocate.toml 'testcases' or $MAPLOCATE_TESTCASES) with a 'regression'
# table ({engine = [score, angle, scale]}) is matched in the 7x7-tile window around its ground truth with that engine:
# score within 0.01, angle within 2.5 deg, scale within 0.05, position within 60 px. The expected values live in the
# test-case file, not here. Resolved at import, before the test guards isolate the environment.
def _real_setup():
    from maplocate.config import load_config

    try:
        cfg = load_config(ROOT)
    except (OSError, ValueError):
        return None, None
    return cfg["cache_dir"], cfg["testcases"]


_CACHE, _CASES = _real_setup()


def _regression_params():
    from maplocate.benchmark import load_testcases

    if not _CASES or not Path(_CASES).is_file():
        return [pytest.param(None, None, marks=pytest.mark.skip(reason="no test-case file configured"))]
    out = [
        pytest.param(name, engine, id=f"{name}-{engine}")
        for name, case in load_testcases(_CASES).items()
        for engine in case.regression
    ]
    return out or [pytest.param(None, None, marks=pytest.mark.skip(reason="no case with a 'regression' table"))]


@pytest.mark.regression
@pytest.mark.parametrize(("case_name", "engine"), _regression_params())
def test_engine_regression(case_name, engine):
    from maplocate.benchmark import load_testcases, random_windows
    from maplocate.calibration import calibrate_spec
    from maplocate.search import match_window
    from maplocate.tiles import TileStore

    case = load_testcases(_CASES)[case_name]
    if not _CACHE or not (Path(_CACHE) / case.layer / "15").is_dir():
        pytest.skip("real tile cache not available")
    box = geo.TileBox.centered_on(case.lon, case.lat, 15, 7)
    store = TileStore(case.layer, _CACHE)
    # hybrid v6: the coarse scores calibrated on random cached windows, as in a benchmark (no-op for base)
    area = geo.TileBox.from_lonlat_bbox(geo.BAVARIA_BBOX, 15)
    windows = random_windows(area, 7, 24, geo.lonlat_to_tile(case.lon, case.lat, 15), store, seed=0)
    spec, _cal = calibrate_spec(get_engine(engine).spec(str(case.image)), case.layer, str(_CACHE), None, windows)
    r = match_window(store, spec.build(), box)
    score, angle, scale = case.regression[engine]
    assert r.score == pytest.approx(score, abs=0.01)
    assert r.angle == pytest.approx(angle, abs=2.5) and r.scale == pytest.approx(scale, abs=0.05)
    gx, gy = box.lonlat_to_pixel(case.lon, case.lat)
    lx, ly = box.lonlat_to_pixel(r.lon, r.lat)
    assert math.hypot(lx - gx, ly - gy) < 60  # px at z15 (≈ 3 m/px)

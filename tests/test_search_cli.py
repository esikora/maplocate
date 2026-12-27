"""End to end on the synthetic tile cache: 'maplocate search' (worker processes, CSV, run.json), 'top' and 'rank'."""

import json
import math

import cv2
import numpy as np
import pytest

from maplocate import geo
from maplocate.cli import main
from maplocate.results import read_csv_results
from maplocate.tiles import TileStore, build_mosaic


@pytest.mark.parametrize("engine", ["base", "hybrid"])
def test_search_top_rank_on_the_fixture(tile_cache, tmp_path, capsys, engine):
    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 7)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    angle, s, w, h = 180.0, 1.3, 400, 360  # upside down, coarser than z15
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / s)
    m[0, 2] += w / 2 - cx
    m[1, 2] += h / 2 - cy
    img = tmp_path / "frag.png"
    cv2.imwrite(str(img), cv2.warpAffine(gray, m, (w, h)))
    cases = tmp_path / "cases.toml"
    cases.write_text(f'[fx]\nimage = "frag.png"\nlayer = "by_dop"\nlat = {lat}\nlon = {lon}\n')

    # no --out: the run goes to runs_dir (MAPLOCATE_RUNS, set by the conftest guard)
    bbox = [lon - 0.04, lat - 0.025, lon + 0.04, lat + 0.025]
    args = ["--cache", str(tile_cache.root), "search", str(img), "--region", "", "--bbox", *map(str, bbox)]
    main([*args, "--engine", engine, "--window", "8", "--scales", "1.0:1.6:0.15", "--workers", "2"])
    runs = [p for p in (tmp_path / "_cwd" / "runs").iterdir() if p.is_dir() and p.name != "logs"]
    assert len(runs) == 1
    assert list((tmp_path / "_cwd" / "runs" / "logs").glob("*_search_*/main-*.log"))  # the run log
    csv = runs[0] / "results.csv"
    meta = json.loads((runs[0] / "run.json").read_text(encoding="utf-8"))
    assert meta["engine"]["name"] == engine and meta["engine"]["overrides"] == {"scales": [1.0, 1.15, 1.3, 1.45]}
    assert meta["tool"]["version"]
    assert meta["workers"]["requested"] == 2 and meta["workers"]["n"] == 2 and meta["workers"]["per_worker_mb"] > 0
    assert meta["paths"]["cache_dir"] == {"value": str(tile_cache.root), "source": "command line"}

    recs = read_csv_results(csv)
    assert len(recs) >= 4
    best = max(recs, key=lambda r: r.score)
    err_m = math.hypot((best.lon - lon) * 111320 * math.cos(math.radians(lat)), (best.lat - lat) * 110574)
    assert err_m < 40
    assert abs((best.angle - angle + 180) % 360 - 180) <= 10 and abs(best.scale - s) < 0.1

    capsys.readouterr()
    main(["top", str(csv), "-n", "3"])
    assert capsys.readouterr().out.startswith(f"  1) score={best.score:.3f}")
    main(["rank", "fx", str(csv), "--testcases", str(cases)])
    assert "rank=1 of" in capsys.readouterr().out

    # resume: the same --out again scores no window twice
    n = len(recs)
    main([*args, "--engine", engine, "--window", "8", "--scales", "1.0:1.6:0.15", "--workers", "1", "--out", str(csv)])
    assert len(read_csv_results(csv)) == n


def test_edgemap_build_status_and_search(tile_cache, tmp_path, capsys, monkeypatch):
    """'maplocate edgemap build|status' on the fixture, then 'search --edgemap' finds the fragment from the edge map."""
    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 7)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 180.0, 1.0 / 1.3)
    m[0, 2] += 200 - cx
    m[1, 2] += 180 - cy
    img = tmp_path / "frag.png"
    cv2.imwrite(str(img), cv2.warpAffine(gray, m, (400, 360)))

    bbox = [lon - 0.04, lat - 0.025, lon + 0.04, lat + 0.025]
    cache = ["--cache", str(tile_cache.root)]
    main([*cache, "edgemap", "build", "--bbox", *map(str, bbox), "--workers", "1"])
    capsys.readouterr()
    main([*cache, "edgemap", "status"])
    out = capsys.readouterr().out
    assert "by_dop_z15_edges_r0.5_c30-90_b2_pv1" in out and "complete True" in out

    csv = tmp_path / "em.csv"
    args = [*cache, "search", str(img), "--region", "", "--bbox", *map(str, bbox), "--out", str(csv)]
    main([*args, "--engine", "hybrid", "--window", "8", "--scales", "1.15:1.45:0.15", "--workers", "1", "--edgemap"])
    best = max(read_csv_results(csv), key=lambda r: r.score)
    err_m = math.hypot((best.lon - lon) * 111320 * math.cos(math.radians(lat)), (best.lat - lat) * 110574)
    assert err_m < 40 and abs((best.angle - 180 + 180) % 360 - 180) <= 3 and abs(best.scale - 1.3) < 0.05

    # the smart strategy on the same edge map: S1-S4, the pool refined, a verdict; top/rank read its results.csv
    run = tmp_path / "smart" / "results.csv"
    smart = [*cache, "search", str(img), "--region", "", "--bbox", *map(str, bbox), "--out", str(run)]
    smart += ["--engine", "hybrid", "--window", "8", "--scales", "1.15:1.45:0.15", "--workers", "2"]
    capsys.readouterr()
    main([*smart, "--strategy", "smart", "--pool", "20"])
    assert capsys.readouterr().out.startswith("Verdict: found")
    meta = json.loads((run.parent / "run.json").read_text(encoding="utf-8"))
    assert meta["strategy"]["name"] == "smart" and meta["strategy"]["overrides"] == {"pool": 20}
    v = json.loads((run.parent / "verdict.json").read_text(encoding="utf-8"))
    assert v["n_pool"] <= 20 and v["n_refined"] == v["n_pool"] and v["gap_1_2"] >= 0.05
    recs = read_csv_results(run)
    top = max(recs, key=lambda r: r.score)
    err_m = math.hypot((top.lon - lon) * 111320 * math.cos(math.radians(lat)), (top.lat - lat) * 110574)
    assert err_m < 40 and abs(top.score - best.score) < 0.02  # the same match as the scan of every window
    main(["rank", "fx", str(run), "--testcases", str(_cases(tmp_path, lat, lon))])
    assert "rank=1 of" in capsys.readouterr().out
    main([*smart, "--strategy", "smart", "--pool", "20"])  # done: S4 is read back, nothing recomputed
    assert len(read_csv_results(run)) == len(recs)
    with pytest.raises(SystemExit, match="strategy 'smart'"):  # another strategy into the same run directory
        main([*smart, "--strategy", "scan"])
    with pytest.raises(SystemExit, match="circle coarse stage"):
        main([*smart[:-8], "--engine", "base", "--strategy", "smart"])

    # the detailed strategy finds the mirrored fragment (its 5° grid and the mirror flag as matcher settings; the
    # expert --scales override wins over the strategy's 13 scales, to keep the test short)
    mir = tmp_path / "frag_mirrored.png"
    cv2.imwrite(str(mir), cv2.flip(cv2.imread(str(img), cv2.IMREAD_GRAYSCALE), 1))
    det = tmp_path / "detailed" / "results.csv"
    main(
        [*cache, "search", str(mir), "--region", "", "--bbox", *map(str, bbox), "--out", str(det), "--engine"]
        + ["hybrid", "--window", "8", "--scales", "1.15:1.45:0.15", "--workers", "2", "--strategy", "detailed"]
    )
    meta = json.loads((det.parent / "run.json").read_text(encoding="utf-8"))
    assert meta["strategy"]["name"] == "detailed" and meta["engine"]["overrides"]["mirror"] is True
    assert len(meta["engine"]["overrides"]["angles"]) == 72 and meta["engine"]["params"]["scales"] == [1.15, 1.3]
    top = max(read_csv_results(det), key=lambda r: r.score)
    err_m = math.hypot((top.lon - lon) * 111320 * math.cos(math.radians(lat)), (top.lat - lat) * 110574)
    assert top.mirrored and err_m < 40 and abs((top.angle - 180 + 180) % 360 - 180) <= 3
    assert abs(top.score - best.score) < 0.03
    v = json.loads((det.parent / "verdict.json").read_text(encoding="utf-8"))  # detailed has its S4 too
    assert v["verdict"] == "found" and v["rule"]["name"] == "gap+shear" and v["best"]["mirrored"] is True
    assert v["best"]["shear"] <= v["rule"]["shear_max"]

    # auto: smart says "found", so detailed does not run
    run = tmp_path / "auto" / "results.csv"
    common = [*cache, "search", str(img), "--region", "", "--bbox", *map(str, bbox), "--out", str(run), "--engine"]
    common += ["hybrid", "--window", "8", "--scales", "1.15:1.45:0.15", "--workers", "2", "--strategy", "auto"]
    capsys.readouterr()
    main(common)
    assert "auto: found (from smart)" in capsys.readouterr().out
    v = json.loads((run.parent / "verdict.json").read_text(encoding="utf-8"))
    assert v["from"] == "smart" and list(v["stages"]) == ["smart"] and not (run.parent / "detailed").exists()

    # auto: smart not sure (its threshold raised for the test), so detailed runs and gives the verdict
    from maplocate.strategies import get_strategy

    monkeypatch.setitem(get_strategy("smart").params, "verdict_gap_found", 9.0)
    run2 = tmp_path / "auto2" / "results.csv"
    main([a if a != str(run) else str(run2) for a in common])
    v = json.loads((run2.parent / "verdict.json").read_text(encoding="utf-8"))
    assert v["from"] == "detailed" and v["stages"]["smart"]["verdict"] != "found" and v["verdict"] == "found"
    assert (run2.parent / "smart" / "verdict.json").exists() and (run2.parent / "detailed" / "verdict.json").exists()


def _cases(tmp_path, lat, lon):
    cases = tmp_path / "cases.toml"
    cases.write_text(f'[fx]\nimage = "frag.png"\nlayer = "by_dop"\nlat = {lat}\nlon = {lon}\n')
    return cases


def test_strategy_registry_contract():
    from maplocate.strategies import DEFAULT_STRATEGY, STRATEGIES, get_strategy

    assert DEFAULT_STRATEGY in STRATEGIES and len([s for s in STRATEGIES.values() if s.status != "deprecated"]) <= 4
    for name, s in STRATEGIES.items():
        rec = s.record()
        assert rec["name"] == name and rec["version"] >= 1 and rec["overrides"] == {} and s.purpose
        json.dumps(rec)
    assert get_strategy("smart").record({"pool": 50})["params"]["pool"] == 50
    det = get_strategy("detailed").record()["params"]["matcher"]
    assert len(det["angles"]) == 72 and len(det["scales"]) == 26 and det["mirror"] is True
    assert det["scales"][0] == 0.601 and 1.0 in det["scales"] and det["scales"][-1] == 1.6  # detailed v3
    with pytest.raises(ValueError, match="no parameters"):
        get_strategy("scan").resolve({"pool": 5})


def test_window_min_coverage_scan_keeps_half_smart_admits_any_window_with_one_disk():
    from types import SimpleNamespace

    from maplocate.strategies import SCAN_MIN_COVERAGE, get_strategy, window_min_coverage

    coarse = SimpleNamespace(reference=np.zeros((200, 300)), scales=[1.0, 1.3], min_valid=0.9)
    m = SimpleNamespace(coarse=coarse)
    assert window_min_coverage(get_strategy("scan").record(), m, 16) == SCAN_MIN_COVERAGE
    cov = window_min_coverage(get_strategy("smart").record(), m, 16)
    # the smallest disk (diameter 200 px) at 90 % valid, in a 4096 px square window
    assert cov == pytest.approx(0.9 * math.pi * 100**2 / 4096**2)
    assert cov < 0.01
    with pytest.raises(KeyError, match="known: scan"):
        get_strategy("nope")


def test_every_subcommand_help_renders(capsys):
    """Registry texts go into help strings; a bare '%' in them (e.g. '4 % grid') broke argparse's help."""
    from maplocate.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    for name in sub.choices:
        with pytest.raises(SystemExit) as e:
            main([name, "--help"])
        assert e.value.code == 0, name
    assert "detailed:" in capsys.readouterr().out


def test_search_in_blocks_of_windows_equals_window_by_window(tile_cache, tmp_path, monkeypatch):
    """'search' on the edge map works in blocks of windows (search.window_block); every window's record is the one
    it gets alone."""
    from maplocate import search

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 7)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 180.0, 1.0 / 1.3)
    m[0, 2] += 200 - cx
    m[1, 2] += 180 - cy
    img = tmp_path / "frag.png"
    cv2.imwrite(str(img), cv2.warpAffine(gray, m, (400, 360)))
    bbox = [str(v) for v in (lon - 0.04, lat - 0.025, lon + 0.04, lat + 0.025)]
    cache = ["--cache", str(tile_cache.root)]
    main([*cache, "edgemap", "build", "--bbox", *bbox, "--workers", "1"])
    blocks = []
    real = search.window_block
    monkeypatch.setattr(search, "window_block", lambda n, w: blocks.append(real(n, w)) or blocks[-1])
    runs = {}
    for name in ("blocks", "single"):
        if name == "single":
            monkeypatch.setattr(search, "window_block", lambda n, w: 1)
        out = tmp_path / name / "results.csv"
        args = [*cache, "search", str(img), "--region", "", "--bbox", *bbox, "--out", str(out), "--engine", "hybrid"]
        main(
            [
                *args,
                "--window",
                "8",
                "--step",
                "1",
                "--scales",
                "1.15:1.45:0.15",
                "--workers",
                "1",
                "--edgemap",
                "--gpu",
                "off",
            ]
        )
        runs[name] = sorted(read_csv_results(out), key=lambda r: (r.x0, r.y0))
    assert blocks and blocks[0] > 1
    assert len(runs["blocks"]) > blocks[0] and runs["blocks"] == runs["single"]


def _rec(score, lon, scale=1.3, shear=float("nan")):
    from maplocate.results import ResultRecord

    return ResultRecord(0, 0, 8, 8, 15, score, 0.0, lon, 48.0, 0.0, scale, shear=shear)


@pytest.mark.parametrize(("second", "expected"), [(0.70, "found"), (0.77, "ambiguous"), (0.79, "not found")])
def test_verdict_by_the_gap_between_distinct_places(second, expected):
    """S4: the best two distinct places; a near duplicate of the winner does not count."""
    from maplocate.strategies import get_strategy, verdict

    params = get_strategy("detailed").params
    recs = [_rec(0.80, 11.0, shear=0.004), _rec(0.799, 11.00001), _rec(second, 11.5), _rec(0.5, 12.0)]
    v = verdict(recs, radius_px=100, params=params, scales=(1.0, 1.15, 1.3, 1.45, 1.6))
    assert v["verdict"] == expected and v["gap_1_2"] == pytest.approx(0.80 - second)
    assert v["n_distinct"] == 3 and v["best"]["shear"] == 0.004 and v["scale_at_edge"] is False
    assert v["rule"] == {
        "name": "gap+shear",
        "found": params["verdict_gap_found"],
        "ambiguous": params["verdict_gap_ambiguous"],
        "calibrated": "2026-11-15",
        "shear_max": 0.05,
        "shear_calibrated": "2026-12-11",
    }
    assert "reason" not in v


@pytest.mark.parametrize("strategy", ["smart", "detailed"])
@pytest.mark.parametrize(
    ("shear", "expected", "reason"),
    [(0.05, "found", None), (0.051, "ambiguous", "shear 0.051 > 0.05"), (float("nan"), "found", "no ECC")],
)
def test_verdict_shear_guard(strategy, shear, expected, reason):
    """The shear guard (smart v4, detailed v4): a "found" gap needs the winner's shear <= 0.05, else "ambiguous";
    an unknown shear (no ECC) leaves the gap to decide. The guard never touches a gap below "found"."""
    from maplocate.strategies import get_strategy, verdict

    params = get_strategy(strategy).params
    v = verdict([_rec(0.80, 11.0, shear=shear), _rec(0.70, 11.5)], radius_px=100, params=params)
    assert v["verdict"] == expected
    assert (reason is None and "reason" not in v) or reason in v["reason"]
    low = verdict([_rec(0.80, 11.0, shear=0.3), _rec(0.77, 11.5)], radius_px=100, params=params)
    assert low["verdict"] == "ambiguous" and "reason" not in low
    old = {k: params[k] for k in ("verdict_gap_found", "verdict_gap_ambiguous")}  # smart v3: the gap only
    v3 = verdict([_rec(0.80, 11.0, shear=0.3), _rec(0.70, 11.5)], radius_px=100, params=old)
    assert v3["verdict"] == "found" and v3["rule"]["name"] == "gap" and "shear_max" not in v3["rule"]


def test_scale_at_edge_of_the_searched_range():
    from maplocate.strategies import scale_at_edge, verdict

    grid = (1.0, 1.15, 1.3, 1.45, 1.6)
    assert scale_at_edge(1.05, grid) and scale_at_edge(1.58, grid) and not scale_at_edge(1.3, grid)
    assert scale_at_edge(1.3, None) is None
    v = verdict([], 100, {"verdict_gap_found": 0.05, "verdict_gap_ambiguous": 0.02})
    assert v["verdict"] == "not found" and v["n_distinct"] == 0


def test_input_check_flags_a_structureless_fragment(tile_cache, tmp_path):
    """Input check: a flat or noise fragment gets the low-structure warning, a map crop does not."""
    import numpy as np

    from maplocate.engines import get_engine
    from maplocate.inputcheck import check_fragment
    from maplocate.matchers.spec import MatcherSpec

    box = geo.TileBox.centered_on(tile_cache.lon, tile_cache.lat, 15, 4)
    crop = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()[200:600, 200:640]
    noise = np.random.default_rng(1).normal(128, 6, (400, 440)).clip(0, 255).astype(np.uint8)
    engine = get_engine("hybrid")
    for i, (img, low) in enumerate(((crop, False), (noise, True), (np.full((400, 440), 120, np.uint8), True))):
        path = tmp_path / f"f{i}.png"
        cv2.imwrite(str(path), img)
        c = check_fragment(MatcherSpec(engine.matcher, str(path), engine.resolve({})).build())
        assert c["low_structure"] is low and set(c) == {"structure", "contrast", "low_structure", "low_structure_below"}

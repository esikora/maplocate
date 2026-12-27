"""Blind validation harness: manifest, candidates, metrics, commitment check, scoring, and a small end-to-end run."""

import json
import math

import cv2
import numpy as np
import pytest

from maplocate import geo
from maplocate.results import ResultRecord
from maplocate.validation import (
    GT_BUNDLE_SCHEMA,
    PREDICTIONS_SCHEMA,
    angle_diff,
    check_commitment,
    choose_window,
    distance_m,
    fragment_corners,
    load_manifest,
    score,
    sha256_file,
    success_radius_m,
    top_candidates,
    wilson_ci,
)


def test_manifest(tmp_path):
    m = tmp_path / "manifest_rx.toml"
    m.write_text(
        'round = "rx"\n[[case]]\nid = "a"\nimage = "a.png"\n'
        '[[case]]\nid = "b"\nimage = "b.png"\nlayer = "by_amtl_karte"\n'
    )
    man = load_manifest(m)
    assert man.round == "rx" and [c.id for c in man.cases] == ["a", "b"]
    assert man.cases[0].image == tmp_path / "a.png" and man.cases[1].layer == "by_amtl_karte"
    assert man.sha256 == sha256_file(m)
    m.write_text('round = "rx"\n[[case]]\nid = "a"\nimage = "a.png"\n[[case]]\nid = "a"\nimage = "b.png"\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(m)


def test_metric_helpers():
    lo, hi = wilson_ci(8, 10)
    assert lo == pytest.approx(0.49, abs=0.01) and hi == pytest.approx(0.943, abs=0.01)
    assert angle_diff(359.0, 1.0) == pytest.approx(-2.0) and angle_diff(10.0, 350.0) == pytest.approx(20.0)
    assert distance_m(49.0, 10.0, 49.001, 10.0) == pytest.approx(111.2, abs=0.5)
    assert success_radius_m(500, 488, 4.0) == pytest.approx(279.5, abs=0.5)  # 280 m
    assert success_radius_m(200, 200, 1.0) == 150.0
    assert choose_window(1500) == (16, 10) and choose_window(3800) == (30, 15)


def test_fragment_corners_match_opencv_convention():
    """A fragment cut with cv2 (rotation ``angle`` CCW, ``scale`` map px per fragment px) has its corners
    where ``fragment_corners`` says."""
    lat, lon, angle, s, w, h = 48.14, 11.58, 37.0, 1.3, 400, 300
    fx, fy = geo.lonlat_to_tile(lon, lat, 15)
    cx, cy = fx * 256, fy * 256
    # cv2.getRotationMatrix2D's convention (map -> fragment, as in test_capture), built in float64:
    # OpenCV takes the center as float32, which loses ~0.5 px at world coordinates of ~4e6.
    t = math.radians(angle)
    rot = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) / s
    assert np.allclose(rot, cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0 / s)[:, :2])
    inv_rot = np.linalg.inv(rot)
    for (u, v), (clat, clon) in zip(
        ((0, 0), (w, 0), (w, h), (0, h)), fragment_corners(lat, lon, angle, s, w, h), strict=True
    ):
        x, y = np.array([cx, cy]) + inv_rot @ np.array([u - w / 2, v - h / 2])
        elon, elat = geo.tile_to_lonlat(x / 256, y / 256, 15)
        assert distance_m(clat, clon, elat, elon) < 0.01


def test_top_candidates_suppresses_overlapping_windows():
    recs = [
        ResultRecord(0, 0, 16, 16, 15, 0.60, 0.3, 11.5800, 48.1400, 178, 1.3),
        ResultRecord(10, 0, 16, 16, 15, 0.58, 0.2, 11.5802, 48.1401, 178, 1.3),  # same place, overlapping window
        ResultRecord(20, 0, 16, 16, 15, 0.40, 0.1, 12.0, 48.0, 20, 1.45),
        ResultRecord(30, 0, 16, 16, 15, math.nan, 0.0),
    ]
    recs[3].score = 0.9  # a record without position must be ignored
    top = top_candidates(recs, k=10, min_separation_m=300)
    assert [t["score"] for t in top] == [0.60, 0.40] and [t["rank"] for t in top] == [1, 2]


def _bundle(cases, round_="rx"):
    return {"schema": GT_BUNDLE_SCHEMA, "round": round_, "created": "x", "cases": cases}


def _gt(cid, lat, lon, angle=0.0, s=1.3, decoy=False, size=(500, 488)):
    return {
        "case_id": cid,
        "round": "rx",
        "image": f"{cid}.png",
        "image_sha256": None,
        "image_size": list(size),
        "mode": "screenshot",
        "decoy": decoy,
        "source": {"provider": "google_maps"},
        "center": {"lat": lat, "lon": lon},
        "pose": {"angle_deg": angle, "mirrored": False, "scale_z15": s, "m_per_px": s * geo.meters_per_pixel(lat, 15)},
        "capture": {"registration": {"method": "manual"}},
        "attributes": {"overlays": "labels", "land_cover": None},
    }


def _pred(cid, tops, status="done"):
    top = [
        {"rank": i + 1, "lat": la, "lon": lo, "score": sc, "margin": 0.1, "angle": 0.0, "scale": 1.3, "zoom": 15}
        for i, (la, lo, sc) in enumerate(tops)
    ]
    return {"id": cid, "image": f"{cid}.png", "status": status, "top": top, "stats": {"p99": 0.35}, "gap_1_2": 0.1}


def _predictions(cases, manifest_path):
    return {
        "schema": PREDICTIONS_SCHEMA,
        "round": "rx",
        "created": "x",
        "manifest": {"path": str(manifest_path), "sha256": "0", "n_cases": len(cases)},
        "tool": {"version": "t", "git_commit": "c", "git_dirty": False},
        "settings": {"level": "detailed", "matcher": {"kind": "c2f", "params": {}}},
        "cases": cases,
    }


def test_score_metrics_commitment_and_overrides(tmp_path):
    gts = [
        _gt("hit1", 48.14, 11.58),
        _gt("hit3", 48.50, 11.00),
        _gt("miss", 47.80, 12.40),
        _gt("decoy", 50.80, 8.00, decoy=True),
    ]
    preds = [
        _pred("hit1", [(48.1405, 11.5805, 0.6), (48.0, 11.0, 0.4)]),  # ~67 m off -> rank 1
        _pred("hit3", [(48.0, 11.0, 0.5), (47.0, 12.0, 0.45), (48.5005, 11.0, 0.44)]),  # rank 3
        _pred("miss", [(49.0, 10.0, 0.5)]),
        _pred("decoy", [(49.0, 10.0, 0.3)]),
    ]
    bundle = tmp_path / "gt_rx.json"
    bundle.write_text(json.dumps(_bundle(gts)))
    pp = tmp_path / "predictions.json"
    pp.write_text(json.dumps(_predictions(preds, tmp_path / "manifest_rx.toml")))
    digest = sha256_file(bundle)
    (tmp_path / "gt_rx.sha256.txt").write_text(f"{digest}  gt_rx.json\n")

    assert check_commitment(bundle, str(tmp_path / "gt_rx.sha256.txt"))["ok"] is True
    with pytest.raises(RuntimeError, match="commitment"):
        score(pp, bundle, commitment="0" * 64, analysis=False, figures=False)

    report, res = score(pp, bundle, commitment=digest, overrides={"overlays": "none"}, analysis=False, figures=False)
    agg = res["aggregate"]
    assert agg["n"] == 3 and agg["n_decoys"] == 1
    assert agg["success@1"][:2] == (1, 3) and agg["success@5"][:2] == (2, 3) and agg["success@10"][:2] == (2, 3)
    rows = {r["id"]: r for r in res["rows"]}
    assert rows["hit1"]["error_m"] == pytest.approx(67, abs=3) and rows["hit3"]["hit_rank"] == 3
    assert all(r["overlays"] == "none" for r in res["rows"])
    text = report.read_text(encoding="utf-8")
    assert "**verified**" in text and "Success@1: 1/3" in text and "decoy" in text


def test_score_reads_auto_predictions_with_settings_per_stage(tmp_path):
    """'--strategy auto' records the matcher per stage (settings["stages"]), no top-level matcher; score reads both."""
    bundle = tmp_path / "gt_rx.json"
    bundle.write_text(json.dumps(_bundle([_gt("a", 48.14, 11.58)])))
    preds = _predictions([{**_pred("a", [(48.1405, 11.5805, 0.6)]), "strategy_used": "smart"}], tmp_path / "m.toml")
    stage = {"matcher": {"kind": "c2f", "params": {"angles": [0.0, 10.0]}}}
    preds["settings"] = {"strategy": {"name": "auto", "version": 1}, "stages": {"smart": stage, "detailed": stage}}
    pp = tmp_path / "predictions.json"
    pp.write_text(json.dumps(preds))
    report, res = score(pp, bundle, analysis=False, figures=False)
    assert res["aggregate"]["success@1"][:2] == (1, 1)
    text = report.read_text(encoding="utf-8")
    assert "strategy `auto` v1" in text and "smart: matcher `c2f`" in text and "detailed: matcher `c2f`" in text


def test_score_rejects_wrong_round(tmp_path):
    bundle = tmp_path / "gt.json"
    bundle.write_text(json.dumps(_bundle([_gt("a", 49.0, 10.0)], round_="other")))
    pp = tmp_path / "predictions.json"
    pp.write_text(json.dumps(_predictions([_pred("a", [(49.0, 10.0, 0.5)])], tmp_path / "m.toml")))
    with pytest.raises(ValueError, match="round mismatch"):
        score(pp, bundle, analysis=False, figures=False)


def test_validate_and_score_end_to_end(tmp_path, tile_cache):
    """Cut a rotated fragment from the tiles, run 'validate' on a small bbox around it, then 'score' it."""
    from maplocate.tiles import TileStore, build_mosaic
    from maplocate.validation import ValidateConfig, validate

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 9)
    mosaic = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box)
    gray = mosaic.gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    angle, s, w, h = 40.0, 1.3, 480, 400
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0 / s)
    m[0, 2] += w / 2 - cx
    m[1, 2] += h / 2 - cy
    cv2.imwrite(str(tmp_path / "c1.png"), cv2.warpAffine(gray, m, (w, h)))
    (tmp_path / "manifest_rx.toml").write_text(
        'round = "rx"\n[[case]]\nid = "c1"\nimage = "c1.png"\nlayer = "by_dop"\n'
    )

    cfg = ValidateConfig(
        out_dir=tmp_path / "run",
        cache_dir=str(tile_cache.root),
        spec_kind="c2f",
        spec_params={
            "representation": "edges",
            "angles": tuple(float(a) for a in range(0, 360, 10)),
            "scales": (1.0, 1.15, 1.3, 1.45, 1.6),
            "coarse_work_scale": 0.125,
            "coarse_rep_scale": 0.5,
            "fine_work_scale": 0.25,
            "top_k": 3,
        },
        region=None,
        bbox=(lon - 0.05, lat - 0.03, lon + 0.05, lat + 0.03),
        allow_dirty=True,
    )
    pp = validate(tmp_path / "manifest_rx.toml", cfg)
    preds = json.loads(pp.read_text())
    assert preds["complete"] and preds["cases"][0]["status"] == "done"
    assert (tmp_path / "run" / "predictions.sha256.txt").read_text().split()[0] == sha256_file(pp)

    # resume: the finished case is reused; changed settings are refused
    validate(tmp_path / "manifest_rx.toml", cfg)
    cfg.min_window = 20
    with pytest.raises(RuntimeError, match="frozen"):
        validate(tmp_path / "manifest_rx.toml", cfg)

    gt = _gt("c1", lat, lon, angle=angle, s=s, size=(w, h))
    gt["round"] = "rx"
    gt["image_sha256"] = sha256_file(tmp_path / "c1.png")
    bundle = tmp_path / "gt_rx.json"
    bundle.write_text(json.dumps(_bundle([gt])))
    report, res = score(
        pp, bundle, commitment=sha256_file(bundle), analysis=True, figures=True, cache_dir=str(tile_cache.root)
    )
    r = res["rows"][0]
    assert r["image_ok"] is True and r["hit_rank"] == 1 and r["error_m"] < 30
    assert abs(r["angle_err"]) <= 2.5 and abs(r["scale_err"]) < 0.05
    assert (report.parent / r["figure"]).exists()


def test_figure_for_decoy_outside_coverage(tmp_path):
    """A decoy outside the cache gets a labeled gray truth panel plus a top-1 panel (no black panel)."""
    from maplocate.validation import render_case_figure

    cv2.imwrite(str(tmp_path / "d.png"), np.full((300, 320, 3), 90, np.uint8))
    gt = _gt("d", 50.148, 8.877, decoy=True, size=(320, 300))
    pred = _pred("d", [(49.0, 10.0, 0.44)])
    out = tmp_path / "fig" / "d.png"
    ok = render_case_figure(
        {"hit_rank": None, "decoy": True}, pred, gt, tmp_path / "d.png", out, str(tmp_path / "nocache")
    )
    fig = cv2.imread(str(out))
    assert ok and fig is not None and fig.shape[0] == 360
    frag_w = round(320 * 360 / 300)
    assert fig.shape[1] > frag_w + 2 * 6 + 2 * 300  # fragment | truth panel | top-1 panel
    maps = fig[:, frag_w + 6 :, :]
    assert (maps == 128).all(axis=2).mean() > 0.5  # gray "no tiles", not black
    assert (maps == 0).all(axis=2).mean() < 0.2


def test_validate_smart_records_strategy_edgemap_and_verdict(tmp_path, tile_cache):
    """'validate' with the smart strategy on an edge map of the fixture: the strategy and the edge map are part of the
    frozen settings, the case gets the S4 verdict, and the hit is the fragment's place."""
    from maplocate.edgemap import build_edgemap
    from maplocate.engines import get_engine
    from maplocate.strategies import get_strategy
    from maplocate.tiles import TileStore, build_mosaic
    from maplocate.validation import ValidateConfig, validate

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 9)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 40.0, 1.0 / 1.3)
    m[0, 2] += 240 - cx
    m[1, 2] += 200 - cy
    cv2.imwrite(str(tmp_path / "c1.png"), cv2.warpAffine(gray, m, (480, 400)))
    manifest = 'round = "rx"\n[[case]]\nid = "c1"\nimage = "c1.png"\nlayer = "by_dop"\n'
    (tmp_path / "manifest_rx.toml").write_text(manifest)
    bbox = (lon - 0.05, lat - 0.03, lon + 0.05, lat + 0.03)
    c = tile_cache
    em = build_edgemap(tmp_path / "em", "by_dop", c.root, geo.TileBox(c.x0, c.y0, c.w, c.h, 15))  # the whole fixture

    engine = get_engine("hybrid")
    params = engine.resolve({"scales": (1.15, 1.3, 1.45)})
    strat = get_strategy("smart").record({"pool": 20})
    cfg = ValidateConfig(
        out_dir=tmp_path / "run",
        cache_dir=str(tile_cache.root),
        spec_kind=engine.matcher,
        spec_params=params,
        strategy={k: strat[k] for k in ("name", "version", "params", "overrides")},
        edgemap=str(em),
        region=None,
        bbox=bbox,
        allow_dirty=True,
    )
    preds = json.loads(validate(tmp_path / "manifest_rx.toml", cfg).read_text())
    assert preds["settings"]["strategy"]["name"] == "smart"
    assert preds["settings"]["edgemap"]["name"] == "em" and preds["settings"]["edgemap"]["built_with"]
    case = preds["cases"][0]
    assert case["status"] == "done" and case["verdict"]["verdict"] == "found"
    top = case["top"][0]
    assert distance_m(top["lat"], top["lon"], lat, lon) < 30 and abs(angle_diff(top["angle"], 40.0)) <= 2


def test_verdict_metrics_count_found_precision_recall_and_decoys():
    """score: "found" is correct only on a rank-1 hit, a decoy must not be "found"."""
    from maplocate.validation import verdict_metrics

    def row(verdict, hit_rank, decoy=False):
        return {"verdict": verdict, "hit_rank": hit_rank, "decoy": decoy}

    rows = [
        row("found", 1),
        row("found", 1),
        row("found", 3),  # a wrong "found"
        row("ambiguous", 1),
        row("not found", 1),
        row("not found", None),
        row("found", None, decoy=True),
        row("ambiguous", None, decoy=True),
    ]
    m = verdict_metrics(rows)
    assert m["found_precision"][:2] == (2, 4) and m["found_recall"] == (2, 4)
    assert m["hits_ambiguous"] == 1 and m["hits_not_found"] == 1 and m["decoys_found"] == (1, 2)
    assert m["counts"] == {"found": 4, "ambiguous": 2, "not found": 2}
    assert verdict_metrics([row(None, 1)]) is None  # scan: no verdict


def test_validate_auto_falls_back_to_detailed(tmp_path, tile_cache, monkeypatch):
    """'validate --strategy auto': smart not sure (its threshold raised for the test), so the case
    runs again with detailed, whose verdict is the prediction; every stage's verdict and settings are recorded."""
    from maplocate.edgemap import build_edgemap
    from maplocate.engines import get_engine
    from maplocate.strategies import get_strategy
    from maplocate.tiles import TileStore, build_mosaic
    from maplocate.validation import ValidateConfig, validate

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 9)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 40.0, 1.0 / 1.3)
    m[0, 2] += 240 - cx
    m[1, 2] += 200 - cy
    cv2.imwrite(str(tmp_path / "c1.png"), cv2.warpAffine(gray, m, (480, 400)))
    (tmp_path / "manifest_rx.toml").write_text(
        'round = "rx"\n[[case]]\nid = "c1"\nimage = "c1.png"\nlayer = "by_dop"\n'
    )
    c = tile_cache
    em = build_edgemap(tmp_path / "em", "by_dop", c.root, geo.TileBox(c.x0, c.y0, c.w, c.h, 15))
    engine = get_engine("hybrid")
    params = engine.resolve({"scales": (1.15, 1.3, 1.45)})
    monkeypatch.setitem(get_strategy("smart").params, "verdict_gap_found", 9.0)
    cfgs = []
    for name, over in (("smart", {"pool": 20}), ("detailed", None)):
        st = get_strategy(name).record(over)
        cfgs.append(
            ValidateConfig(
                out_dir=tmp_path / "run" / "stages" / name,
                cache_dir=str(tile_cache.root),
                spec_kind=engine.matcher,
                spec_params=params,
                strategy={k: st[k] for k in ("name", "version", "params", "overrides")},
                edgemap=str(em),
                region=None,
                bbox=(lon - 0.05, lat - 0.03, lon + 0.05, lat + 0.03),
                allow_dirty=True,
            )
        )
    path = validate(tmp_path / "manifest_rx.toml", cfgs[0], fallback=cfgs[1:], auto=get_strategy("auto").record())
    assert path == tmp_path / "run" / "predictions.json"
    preds = json.loads(path.read_text())
    assert preds["settings"]["strategy"]["name"] == "auto" and set(preds["settings"]["stages"]) == {"smart", "detailed"}
    case = preds["cases"][0]
    assert case["strategy_used"] == "detailed" and case["stages"]["smart"]["verdict"] != "found"
    assert case["verdict"]["verdict"] == "found" and "structure" in case["input_check"]
    top = case["top"][0]
    assert distance_m(top["lat"], top["lon"], lat, lon) < 30


def test_validate_edge_map_per_layer_and_partial_reruns(tmp_path, tile_cache):
    """Round 1's lesson: edge maps per layer, checked for every case before anything runs; a rerun
    of selected cases (--cases) writes the whole round, the other cases from their stored results."""
    import shutil

    from maplocate.edgemap import build_edgemap
    from maplocate.engines import get_engine
    from maplocate.strategies import get_strategy
    from maplocate.tiles import TileStore, build_mosaic
    from maplocate.validation import ValidateConfig, validate

    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 9)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 40.0, 1.0 / 1.3)
    m[0, 2] += 240 - cx
    m[1, 2] += 200 - cy
    cv2.imwrite(str(tmp_path / "c1.png"), cv2.warpAffine(gray, m, (480, 400)))
    shutil.copy(tmp_path / "c1.png", tmp_path / "c2.png")
    cases = "".join(
        f'[[case]]\nid = "{i}"\nimage = "{i}.png"\nlayer = "{lay}"\n' for i, lay in (("c1", "by_dop"), ("c2", "by_dop"))
    )
    (tmp_path / "manifest_rx.toml").write_text('round = "rx"\n' + cases)
    c = tile_cache
    em = build_edgemap(tmp_path / "em", "by_dop", c.root, geo.TileBox(c.x0, c.y0, c.w, c.h, 15))
    engine = get_engine("hybrid")
    strat = get_strategy("smart").record({"pool": 20})

    def config(edgemap):
        return ValidateConfig(
            out_dir=tmp_path / "run",
            cache_dir=str(c.root),
            spec_kind=engine.matcher,
            spec_params=engine.resolve({"scales": (1.15, 1.3, 1.45)}),
            strategy={k: strat[k] for k in ("name", "version", "params", "overrides")},
            edgemap=edgemap,
            region=None,
            bbox=(lon - 0.05, lat - 0.03, lon + 0.05, lat + 0.03),
            allow_dirty=True,
        )

    # no edge map for the cases' layer, or one of another layer: refused before the round starts
    with pytest.raises(ValueError, match=r"2 case\(s\).*no edge map for layer 'by_dop'"):
        validate(tmp_path / "manifest_rx.toml", config({"by_amtl_karte": str(em)}))
    assert not (tmp_path / "run" / "settings.json").exists()
    from maplocate.validation import ManifestCase, check_edgemaps

    with pytest.raises(ValueError, match="of layer 'by_dop', the case on 'by_amtl_karte'"):
        check_edgemaps(config(str(em)), [ManifestCase("cx", tmp_path / "c1.png", "by_amtl_karte")])

    cfg = config({"by_dop": str(em)})
    assert cfg.edgemap_for("by_dop") == str(em) and cfg.edgemap_for("by_amtl_karte") is None
    preds = json.loads(validate(tmp_path / "manifest_rx.toml", cfg, only=["c1"]).read_text())
    assert preds["settings"]["edgemap"]["by_dop"]["name"] == "em"
    st = {p["id"]: p["status"] for p in preds["cases"]}
    assert st == {"c1": "done", "c2": "not run"} and preds["complete"] is False
    # rerun of c2 alone (here: its image is gone): c1 comes from its stored result, the file covers the round
    (tmp_path / "c2.png").unlink()
    preds = json.loads(validate(tmp_path / "manifest_rx.toml", cfg, only=["c2"]).read_text())
    by_id = {p["id"]: p for p in preds["cases"]}
    assert by_id["c1"]["status"] == "done" and by_id["c1"]["verdict"]["verdict"] == "found"
    assert by_id["c2"]["status"] == "missing" and preds["complete"] is False

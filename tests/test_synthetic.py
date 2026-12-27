"""Synthetic case builder on the synthetic tile fixture."""

import json

import cv2
import numpy as np
import pytest

from maplocate import geo
from maplocate.cli import main
from maplocate.synthetic import SynthCase, SynthSet, degrade, render_case, render_set, sample_set, structure
from maplocate.tiles import TileStore
from maplocate.validation import load_gt_bundle, load_manifest, score_at_pose, sha256_file

PARAMS = {"representation": "edges", "fine_work_scale": 0.25, "coarse_rep_scale": 0.5}


def _inner_bbox(tc, margin=5):
    lon0, lat0 = geo.tile_to_lonlat(tc.x0 + margin, tc.y0 + tc.h - margin, tc.zoom)
    lon1, lat1 = geo.tile_to_lonlat(tc.x0 + tc.w - margin, tc.y0 + margin, tc.zoom)
    return lon0, lat0, lon1, lat1


@pytest.mark.parametrize(("angle", "scale", "mirrored"), [(37.5, 1.2, False), (212.0, 1.45, True)])
def test_rendered_pose_matches_the_scoring_convention(tile_cache, angle, scale, mirrored):
    """A fragment rendered at a pose scores high at exactly that pose (score_at_pose = the truth score of 'score')
    and low with the opposite mirror flag, so renderer, GT and scorer share one convention."""
    case = SynthCase("t1", tile_cache.lat, tile_cache.lon, angle, scale, 360, 280, mirrored=mirrored)
    img = render_case(TileStore(tile_cache.layer, tile_cache.root), case)
    assert img.shape == (280, 360, 3)
    root = str(tile_cache.root)
    good = score_at_pose(img, "by_dop", case.lat, case.lon, angle, scale, mirrored, PARAMS, root)
    wrong = score_at_pose(img, "by_dop", case.lat, case.lon, angle, scale, not mirrored, PARAMS, root)
    assert good > 0.8 and (wrong if wrong is not None else -1.0) < 0.5  # None: nothing near the truth at all


def test_render_outside_the_cache_returns_none(tile_cache):
    case = SynthCase("t2", 48.0, 11.0, 0.0, 1.0, 300, 300)
    assert render_case(TileStore(tile_cache.layer, tile_cache.root), case) is None


def test_degrade_is_deterministic_and_changes_the_image(tile_cache):
    img = render_case(
        TileStore(tile_cache.layer, tile_cache.root), SynthCase("t3", tile_cache.lat, tile_cache.lon, 0, 1, 200, 200)
    )
    c = SynthCase("t3", 0, 0, 0, 1, 200, 200, blur=1.0, jpeg=60, contrast=0.8, brightness=10, noise=4)
    a, b = degrade(img, c), degrade(img, c)
    assert (a == b).all() and abs(a.astype(int) - img.astype(int)).mean() > 2


def test_sample_spec_round_trip_and_render_outputs(tile_cache, tmp_path):
    store = TileStore(tile_cache.layer, tile_cache.root)
    sset = sample_set("sx", 4, store, bbox=_inner_bbox(tile_cache), seed=3, sizes=(200, 280), mirror_rate=0.5)
    assert len(sset.cases) == 4 and len({c.id for c in sset.cases}) == 4
    assert all(1.0 <= c.scale <= 1.6 and 0 <= c.angle < 360 for c in sset.cases)
    spec = tmp_path / "sx.cases.toml"
    spec.write_text(sset.to_toml(), encoding="utf-8")
    again = SynthSet.load(spec)
    assert again.cases == sset.cases and again.sampling["seed"] == 3

    r = render_set(again, tmp_path / "out", tile_cache.root)
    assert r["rendered"] == 4 and not r["missing"]
    out = tmp_path / "out"
    man = load_manifest(out / "manifest_sx.toml")
    gt = load_gt_bundle(out / "gt_sx.json")
    assert man.round == gt["round"] == "sx" and [c.id for c in man.cases] == [g["case_id"] for g in gt["cases"]]
    assert (out / "gt_sx.sha256.txt").read_text().split()[0] == sha256_file(out / "gt_sx.json")
    g = gt["cases"][0]
    assert g["image_sha256"] == sha256_file(out / g["image"]) and g["mode"] == "synthetic"
    assert g["pose"]["scale_z15"] == sset.cases[0].scale
    # re-rendering from the spec reproduces the images bit for bit
    render_set(again, tmp_path / "out2", tile_cache.root)
    assert sha256_file(tmp_path / "out2" / g["image"]) == g["image_sha256"]


def test_synth_cli(tile_cache, tmp_path, capsys):
    out = tmp_path / "syn"
    bbox = [str(v) for v in _inner_bbox(tile_cache)]
    main(
        [
            "--cache",
            str(tile_cache.root),
            "synth",
            "sample",
            "sy",
            "--n",
            "2",
            "--region",
            "",
            "--bbox",
            *bbox,
            "--sizes",
            "200",
            "240",
            "--degrade",
            "strong",
            "--out",
            str(out),
        ]
    )
    assert "rendered 2 images" in capsys.readouterr().out
    spec = out / "sy.cases.toml"
    first = json.loads((out / "gt_sy.json").read_text())["cases"][0]["image_sha256"]
    (out / "sy_001.png").unlink()
    main(["--cache", str(tile_cache.root), "synth", "render", str(spec)])
    assert sha256_file(out / "sy_001.png") == first
    img = cv2.imread(str(out / "sy_001.png"))
    assert img is not None and max(img.shape[:2]) <= 240


def test_structure_separates_texture_from_lines(tile_cache):
    """Fine texture (blurred noise, like closed forest) has almost no long lines; the fixture landscape has many."""

    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.normal(128, 40, (400, 400)).astype(np.float32), (0, 0), 1.5)
    tex = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    img = render_case(
        TileStore(tile_cache.layer, tile_cache.root), SynthCase("t4", tile_cache.lat, tile_cache.lon, 30, 1.2, 400, 400)
    )
    assert structure(tex, 1.2) < 0.3 < structure(img, 1.2)

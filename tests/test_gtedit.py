"""maplocate gt correct|remove: ground-truth corrections before a round's run."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from maplocate import gtedit
from maplocate.validation import GT_BUNDLE_SCHEMA, load_manifest

ROOT = Path(__file__).resolve().parents[1]
LAT, LON = 48.13743, 11.57549  # Munich, Marienplatz (test fixture place)


def _case(cid: str, **kw) -> dict:
    c = {
        "schema": "mapmatch-validation-gt/1",
        "round": "rt",
        "case_id": cid,
        "image": f"{cid}.png",
        "mode": "screenshot",
        "layer": "by_dop",
        "decoy": False,
        "source": {"name": "Google Maps (satellite)", "provider": "google_maps", "imagery_date": None},
        "license": [{"applies_to": "imagery (screenshot)", "provider": "google_maps", "name": "x", "url": "y"}],
        "center": {"lat": LAT, "lon": LON},
        "pose": {"angle_deg": 12.5, "scale_z15": 0.8},
        "attributes": {"land_cover": None, "season": None, "overlays": "none", "notes": "near the town hall"},
    }
    c.update(kw)
    return c


def _round(tmp_path: Path) -> Path:
    d = tmp_path / "round"
    d.mkdir()
    bundle = {"schema": GT_BUNDLE_SCHEMA, "round": "rt", "created": "2026-12-11", "cases": [_case("a"), _case("b")]}
    text = gtedit.dump(bundle)
    (d / "gt_rt.json").write_text(text, encoding="utf-8", newline="")
    (d / "gt_rt.sha256.txt").write_text(f"{hashlib.sha256(text.encode()).hexdigest()}  gt_rt.json\n", encoding="utf-8")
    (d / "a.gt.json").write_text(gtedit.dump(bundle["cases"][0]), encoding="utf-8")
    (d / "manifest_rt.toml").write_text(
        'round = "rt"\n\n[[case]]\nid = "a"\nimage = "a.png"\nlayer = "by_dop"\n\n'
        '[[case]]\nid = "b"\nimage = "b.png"\nlayer = "by_dop"\nscale_hint_z15 = 0.8\n',
        encoding="utf-8",
    )
    return d / "gt_rt.json"


def _committed(bundle: Path) -> bool:
    sha = (bundle.with_name("gt_rt.sha256.txt")).read_text(encoding="utf-8").split()[0]
    return hashlib.sha256(bundle.read_bytes()).hexdigest() == sha


def test_correct_logs_changes_and_recomputes_commitment(tmp_path):
    b = _round(tmp_path)
    old = hashlib.sha256(b.read_bytes()).hexdigest()
    res = gtedit.correct(
        b, "a", sets={"season": "summer", "notes": "other text"}, decoy=True, source="apple", reason="link was Apple's"
    )
    data = json.loads(b.read_text(encoding="utf-8"))
    a = data["cases"][0]
    assert a["decoy"] is True and a["attributes"]["season"] == "summer" and a["source"]["provider"] == "apple"
    assert a["source"]["name"] == "Apple Maps (satellite)" and a["license"][0]["provider"] == "apple"
    log = a["corrections"][0]
    assert log["reason"] == "link was Apple's" and {"field": "decoy", "old": False, "new": True} in log["changes"]
    assert data["revisions"][-1]["previous_sha256"] == old == res.old_sha256
    assert _committed(b) and res.new_sha256 == hashlib.sha256(b.read_bytes()).hexdigest()
    assert b.with_suffix(".json.bak").exists()
    assert json.loads((b.parent / "a.gt.json").read_text(encoding="utf-8")) == a  # per-case file follows
    out = "\n".join(c.line() for c in res.changes)
    assert "48.1" not in out and "11.5" not in out and "town hall" not in out and "other text" not in out
    assert "attributes.notes: (text changed)" in out
    # pose and position are not settable; values are checked
    with pytest.raises(gtedit.GtEditError, match="unknown field"):
        gtedit.correct(b, "a", sets={"center": "1,2"})
    with pytest.raises(gtedit.GtEditError, match="not one of"):
        gtedit.correct(b, "a", sets={"season": "monsoon"})
    assert gtedit.correct(b, "a", sets={"season": "summer"}).changes == []  # no-op: nothing written


def test_corrections_refused_after_the_run_or_on_a_changed_bundle(tmp_path):
    b = _round(tmp_path)
    before = b.read_bytes()
    run = tmp_path / "runs" / "rt"
    (run / "stages" / "smart" / "cases" / "a").mkdir(parents=True)
    gtedit.check_not_run([run])  # empty case dirs: not run yet
    (run / "stages" / "smart" / "cases" / "a" / "case.json").write_text("{}", encoding="utf-8")
    with pytest.raises(gtedit.GtEditError, match="has been run"):
        gtedit.correct(b, "a", decoy=True, round_dirs=[run])
    with pytest.raises(gtedit.GtEditError, match="has been run"):
        gtedit.remove(b, ["a"], "blurred", round_dirs=[run])
    assert b.read_bytes() == before
    b.write_text(b.read_text(encoding="utf-8").replace('"rt"', '"rt" ', 1), encoding="utf-8")
    with pytest.raises(gtedit.GtEditError, match="does not match"):
        gtedit.correct(b, "a", decoy=True)


def test_remove_drops_case_from_bundle_and_manifest(tmp_path):
    b = _round(tmp_path)
    with pytest.raises(gtedit.GtEditError, match="reason"):
        gtedit.remove(b, ["b"], " ")
    dry = gtedit.remove(b, ["b"], "screenshot shows a UI overlay", dry_run=True)
    assert dry.removed == ["b"] and not dry.written and _committed(b)
    gtedit.remove(b, ["b"], "screenshot shows a UI overlay", today="2026-12-11")
    data = json.loads(b.read_text(encoding="utf-8"))
    assert [c["case_id"] for c in data["cases"]] == ["a"]
    r = data["removed"][0]
    assert r["case_id"] == "b" and r["reason"] == "screenshot shows a UI overlay" and r["record"]["case_id"] == "b"
    assert _committed(b)
    man = load_manifest(b.parent / "manifest_rt.toml")
    assert [c.id for c in man.cases] == ["a"] and man.round == "rt"
    with pytest.raises(gtedit.GtEditError, match="empty"):
        gtedit.remove(b, ["a"], "x")


def test_manifest_toml_keeps_extra_keys(tmp_path):
    import tomllib

    m = {"round": "rt", "note": "x", "case": []}
    cases = [{"id": "b", "image": "b.png", "layer": "by_dop", "scale_hint_z15": 0.8, "mirror_hint": False}]
    assert tomllib.loads(gtedit.manifest_toml(m, cases)) == {"round": "rt", "note": "x", "case": cases}


def test_shot_sources_match_the_capture_page():
    html = (ROOT / "tools/fragment_capture/index.html").read_text(encoding="utf-8")
    block = html[html.index("const SHOT_SOURCES = {") : html.index("};", html.index("const SHOT_SOURCES = {"))]
    keys = re.findall(r"^\s+(\w+): \{ name: \"([^\"]+)\"", block, re.M)
    assert dict(keys) == {k: v[0] for k, v in gtedit.SHOT_SOURCES.items()}


def test_gt_cli(tmp_path, capsys):
    from maplocate.cli import main

    b = _round(tmp_path)
    run = tmp_path / "out"
    main(["gt", "correct", str(b), "a", "--set", "land_cover=forest", "--decoy", "yes", "--round-dir", str(run)])
    out = capsys.readouterr().out
    assert "a: attributes.land_cover: None -> 'forest'" in out and "new commitment:" in out and _committed(b)
    main(["gt", "remove", str(b), "b", "--reason", "duplicate", "--round-dir", str(run), "--dry-run"])
    assert "b: removed" in capsys.readouterr().out and len(json.loads(b.read_text(encoding="utf-8"))["cases"]) == 2
    (run / "predictions.json").parent.mkdir(parents=True)
    (run / "predictions.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="has been run"):
        main(["gt", "correct", str(b), "a", "--decoy", "no", "--round-dir", str(run)])

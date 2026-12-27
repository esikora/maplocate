"""Correct a validation round's ground truth before its run (``maplocate gt correct|remove``).

Two commands:

- ``correct``: change attributes of a case (decoy, source, licence, imagery date, land cover, season, overlays,
  notes). Pose and position are out of scope: a wrong pose means capturing the case again.
- ``remove``: drop an invalid case from the bundle and the manifest, recorded in the bundle's ``removed`` list, so
  the round is not silently smaller (``score`` lists it).

Every change is logged in the case's ``corrections`` list (or ``removed``), the bundle's ``revisions`` list keeps the
commitment it replaced, and ``gt_<round>.sha256.txt`` is rewritten. ``.bak`` copies are written once. Corrections are
refused once the round has predictions or case results (blind rule: after that, corrections belong to scoring, never
into the committed bundle). Run by the user: output names case ids, fields and attribute values, never coordinates,
poses or free text (notes, names) that could hint at a place.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .validation import GT_BUNDLE_SCHEMA

# the screenshot sources of the capture tool (tools/fragment_capture/index.html SHOT_SOURCES; same keys, checked by
# tests/test_gtedit.py): display name and the imagery licence entry
_GOOGLE_LIC = (
    "Google Maps/Earth terms; screenshot use per Google's Geo Guidelines (keep attribution)",
    "https://about.google/brand-resource-center/products-and-services/geo-guidelines/",
)
SHOT_SOURCES: dict[str, tuple[str, str, str | None]] = {
    "google_maps": ("Google Maps (satellite)", *_GOOGLE_LIC),
    "google_earth": ("Google Earth", *_GOOGLE_LIC),
    "apple": ("Apple Maps (satellite)", "Apple Maps terms (check Apple's terms for screenshot use)", None),
    "bing": ("Bing Maps (aerial)", "Microsoft Bing Maps terms (check terms for screenshot use)", None),
    "esri": (
        "Esri / ArcGIS imagery",
        "Esri terms of use (World Imagery basemap); attribution required",
        "https://www.esri.com/en-us/legal/terms/full-master-agreement",
    ),
    "mapbox": ("Mapbox Satellite", "Mapbox terms of service", "https://www.mapbox.com/legal/tos"),
    "other": ("Other", "(enter in notes)", None),
}
# attribute fields that can be set: name -> (path in the case record, allowed values or None for free text)
FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...] | None]] = {
    "land_cover": (("attributes", "land_cover"), ("fields", "forest", "settlement", "mixed", "alpine", "water")),
    "season": (("attributes", "season"), ("spring", "summer", "autumn", "winter")),
    "overlays": (("attributes", "overlays"), ("none", "labels", "roads", "labels+roads", "markers")),
    "notes": (("attributes", "notes"), None),
    "imagery_date": (("source", "imagery_date"), None),
    "source_name": (("source", "name"), None),
    "attribution": (("source", "attribution"), None),
}
FREE_TEXT = {"notes", "source_name", "attribution"}  # not echoed: may name a place


class GtEditError(ValueError):
    """A refused or invalid correction (nothing was written)."""


@dataclass
class Change:
    case_id: str
    field: str
    old: object
    new: object

    def line(self) -> str:
        if self.field.split(".")[-1] in {"notes", "name", "attribution"}:
            return f"{self.case_id}: {self.field}: (text changed)"
        return f"{self.case_id}: {self.field}: {self.old!r} -> {self.new!r}"


@dataclass
class Result:
    changes: list[Change] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    old_sha256: str = ""
    new_sha256: str = ""
    written: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def dump(obj) -> str:
    """The layout of the capture tool's export (JSON.stringify(obj, null, 2))."""
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def commitment_path(bundle: Path) -> Path:
    return bundle.with_name(bundle.stem + ".sha256.txt")


def check_not_run(round_dirs: list[Path]) -> None:
    """Refuse when any of the round's output directories holds predictions or a case result."""
    for d in round_dirs:
        if not d.is_dir():
            continue
        for root, _dirs, files in os.walk(d):  # a round directory: a few hundred files at most
            hit = {"predictions.json", "case.json"} & set(files)
            if hit:
                raise GtEditError(
                    f"{Path(root) / sorted(hit)[0]} exists: the round has been run, so its ground truth is frozen. "
                    "Corrections after the run go to scoring (score --set), never into the committed bundle."
                )


def _load(bundle_path: Path) -> tuple[dict, str]:
    text = bundle_path.read_text(encoding="utf-8")
    data = json.loads(text)
    if data.get("schema") != GT_BUNDLE_SCHEMA:
        raise GtEditError(f"{bundle_path}: not a ground-truth bundle (schema {data.get('schema')!r})")
    sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    cp = commitment_path(bundle_path)
    if cp.exists():
        expected = cp.read_text(encoding="utf-8").split()[0].lower()
        if expected != sha:
            raise GtEditError(
                f"{bundle_path.name} does not match {cp.name} (sha256 {sha[:16]}… vs {expected[:16]}…): it was changed "
                "outside this command; check it before correcting"
            )
    return data, sha


def _write(path: Path, text: str, res: Result) -> None:
    bak = path.with_suffix(path.suffix + ".bak")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)
    path.write_text(text, encoding="utf-8", newline="")
    res.written.append(path)


def _case_files(bundle_path: Path, case_dir: Path | None) -> Path:
    return case_dir or bundle_path.parent


def _get(rec: dict, path: tuple[str, ...]):
    for k in path[:-1]:
        rec = rec.get(k) or {}
    return rec.get(path[-1])


def _set(rec: dict, path: tuple[str, ...], value) -> None:
    for k in path[:-1]:
        rec = rec.setdefault(k, {})
    rec[path[-1]] = value


def _source_changes(case: dict, key: str) -> list[tuple[str, object, object]]:
    if key not in SHOT_SOURCES:
        raise GtEditError(f"unknown source {key!r}; one of {', '.join(SHOT_SOURCES)}")
    if case.get("mode") != "screenshot":
        raise GtEditError(f"{case['case_id']}: mode {case.get('mode')!r}; a source change is only for screenshots")
    name, lic_name, lic_url = SHOT_SOURCES[key]
    src, out = case.setdefault("source", {}), []

    def chg(obj: dict, k: str, new, label: str) -> None:
        if obj.get(k) != new:
            out.append((label, obj.get(k), new))
            obj[k] = new

    chg(src, "provider", key, "source.provider")
    default_names = {v[0] for v in SHOT_SOURCES.values()}
    if not src.get("name") or src.get("name") in default_names:
        chg(src, "name", name, "source.name")
    for i, lic in enumerate(case.get("license", [])):
        if str(lic.get("applies_to", "")).startswith("imagery"):
            chg(lic, "provider", key, f"license[{i}].provider")
            chg(lic, "name", lic_name, f"license[{i}].name")
            chg(lic, "url", lic_url, f"license[{i}].url")
            lic["checked"] = False
    return out


def _parse_value(name: str, raw: str):
    if name not in FIELDS:
        raise GtEditError(f"unknown field {name!r}; one of decoy, source, {', '.join(FIELDS)}")
    allowed = FIELDS[name][1]
    value = None if raw in ("", "null", "none") and name != "overlays" else raw
    if allowed is not None and value is not None and value not in allowed:
        raise GtEditError(f"{name}: {raw!r} not one of {', '.join(allowed)} (or empty)")
    return value


def correct(
    bundle_path: str | Path,
    case_id: str,
    sets: dict[str, str] | None = None,
    decoy: bool | None = None,
    source: str | None = None,
    reason: str | None = None,
    round_dirs: list[Path] | None = None,
    case_dir: Path | None = None,
    dry_run: bool = False,
    today: str | None = None,
) -> Result:
    """Correct attributes of one case. ``sets``: field name (``FIELDS``) -> new value ('' clears it)."""
    bundle_path = Path(bundle_path)
    check_not_run(round_dirs or [])
    data, old_sha = _load(bundle_path)
    by_id = {c["case_id"]: c for c in data["cases"]}
    if case_id not in by_id:
        raise GtEditError(f"case {case_id!r} not in {bundle_path.name}")
    case = by_id[case_id]
    raw: list[tuple[str, object, object]] = []
    if decoy is not None and bool(case.get("decoy")) != decoy:
        raw.append(("decoy", bool(case.get("decoy")), decoy))
        case["decoy"] = decoy
    if source is not None:
        raw += _source_changes(case, source)
    for name, value in (sets or {}).items():
        new = _parse_value(name, value)
        path = FIELDS[name][0]
        old = _get(case, path)
        if old != new:
            raw.append((".".join(path), old, new))
            _set(case, path, new)
    res = Result(old_sha256=old_sha)
    if not raw:
        res.new_sha256 = old_sha
        res.notes.append(f"{case_id}: nothing to change")
        return res
    day = today or dt.date.today().isoformat()
    entry = {"date": day, "changes": [{"field": f, "old": o, "new": n} for f, o, n in raw]}
    if reason:
        entry["reason"] = reason
    case.setdefault("corrections", []).append(entry)
    res.changes = [Change(case_id, f, o, n) for f, o, n in raw]
    data.setdefault("revisions", []).append(
        {"date": day, "action": "correct", "case_id": case_id, "previous_sha256": old_sha}
    )
    _finish(bundle_path, data, res, dry_run, case_dir, [case_id], removed=[])
    return res


def remove(
    bundle_path: str | Path,
    case_ids: list[str],
    reason: str,
    manifest_path: str | Path | None = None,
    round_dirs: list[Path] | None = None,
    case_dir: Path | None = None,
    dry_run: bool = False,
    today: str | None = None,
) -> Result:
    """Drop invalid cases from the bundle (recorded in ``removed``) and from the manifest."""
    if not reason or not reason.strip():
        raise GtEditError("a removal needs a reason (--reason)")
    bundle_path = Path(bundle_path)
    check_not_run(round_dirs or [])
    data, old_sha = _load(bundle_path)
    ids = {c["case_id"] for c in data["cases"]}
    if missing := sorted(set(case_ids) - ids):
        raise GtEditError(f"case(s) not in {bundle_path.name}: {', '.join(missing)}")
    if manifest_path is None:
        manifest_path = bundle_path.with_name(f"manifest_{data.get('round')}.toml")
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise GtEditError(f"{manifest_path} not found (pass --manifest)")
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("round")) != str(data.get("round")):
        raise GtEditError(f"round mismatch: manifest {manifest.get('round')!r}, bundle {data.get('round')!r}")
    day = today or dt.date.today().isoformat()
    res = Result(old_sha256=old_sha, removed=sorted(case_ids))
    keep = []
    for c in data["cases"]:
        if c["case_id"] in case_ids:
            data.setdefault("removed", []).append(
                {"date": day, "case_id": c["case_id"], "image": c.get("image"), "reason": reason.strip(), "record": c}
            )
        else:
            keep.append(c)
    data["cases"] = keep
    data.setdefault("revisions", []).append(
        {"date": day, "action": "remove", "case_ids": sorted(case_ids), "previous_sha256": old_sha}
    )
    m_cases = [c for c in manifest.get("case", []) if str(c.get("id")) not in case_ids]
    if not m_cases:
        raise GtEditError("removing these would leave the round empty")
    _finish(bundle_path, data, res, dry_run, case_dir, [], removed=case_ids)
    if not dry_run:
        _write(manifest_path, manifest_toml(manifest, m_cases), res)
    return res


def _toml_str(s) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return _toml_str(v)


def manifest_toml(manifest: dict, cases: list[dict]) -> str:
    """The manifest in the capture tool's layout; extra keys of a case are kept."""
    out = f"# maplocate validation manifest, round {manifest['round']}. Contains NO ground truth.\n"
    out += f"round = {_toml_str(manifest['round'])}\n"
    for k, v in manifest.items():
        if k not in ("round", "case"):
            out += f"{k} = {_toml_val(v)}\n"
    for c in cases:
        out += "\n[[case]]\n"
        for k in ("id", "image", "layer"):
            if k in c:
                out += f"{k} = {_toml_val(c[k])}\n"
        for k, v in c.items():
            if k not in ("id", "image", "layer"):
                out += f"{k} = {_toml_val(v)}\n"
    return out


def _finish(
    bundle_path: Path, data: dict, res: Result, dry_run: bool, case_dir: Path | None, changed: list[str], removed
) -> None:
    text = dump(data)
    res.new_sha256 = _sha(text)
    if dry_run:
        return
    folder = _case_files(bundle_path, case_dir)
    for cid in changed:  # the per-case files stay identical to the bundle's records
        p = folder / f"{cid}.gt.json"
        if p.exists():
            _write(p, dump(next(c for c in data["cases"] if c["case_id"] == cid)), res)
    for cid in removed:
        p = folder / f"{cid}.gt.json"
        if p.exists():
            res.notes.append(f"{p.name} kept (the case is recorded as removed in the bundle)")
    _write(bundle_path, text, res)
    if hashlib.sha256(bundle_path.read_bytes()).hexdigest() != res.new_sha256:
        raise GtEditError("hash check of the written bundle failed")
    _write(commitment_path(bundle_path), f"{res.new_sha256}  {bundle_path.name}\n", res)

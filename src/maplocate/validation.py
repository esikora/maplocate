"""Blind validation harness.

* ``validate``: run every case of a round's manifest with a frozen tool version and write
  ``predictions.json`` (top-10 candidates per case) plus its SHA-256. It never reads ground
  truth. Runs are resumable: per-case scan results live in ``cases/<id>/results.csv``.
* ``score``: after the reveal, check the ground-truth bundle against its commitment, compute
  the metrics of §3, classify failures, and write a Markdown report with an overlay figure
  per case.

Pose convention (same as ``Match`` and the capture tool): ``angle`` = CCW rotation that turns
the north-up map into the fragment; ``scale`` = map px per fragment px (at z15 for
``scale_z15``); ``mirrored`` = horizontal flip after the rotation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import geo
from .config import DEFAULT_REGIONS, package_data
from .tiles import DEFAULT_CACHE_DIR
from .version import git_state, tool_info

log = logging.getLogger(__name__)

PREDICTIONS_SCHEMA = "mapmatch-validation-predictions/1"
GT_BUNDLE_SCHEMA = "mapmatch-validation-gt-bundle/1"
TOP_K = 10


# -- small helpers -------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (haversine)."""
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference a - b in degrees, in (-180, 180]."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def fragment_corners(
    lat: float, lon: float, angle: float, scale_z15: float, w: int, h: int, mirrored: bool = False
) -> list[tuple[float, float]]:
    """(lat, lon) of the fragment corners tl, tr, br, bl (port of ``fragToWorld`` in geometry.js)."""
    fx, fy = geo.lonlat_to_tile(lon, lat, 15)
    cx, cy = fx * geo.TILE_SIZE, fy * geo.TILE_SIZE
    t = math.radians(angle)
    ca, sa = math.cos(t), math.sin(t)
    out = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        gx, gy = (-1 if mirrored else 1) * (u - w / 2), v - h / 2
        x, y = cx + scale_z15 * (ca * gx - sa * gy), cy + scale_z15 * (sa * gx + ca * gy)
        clon, clat = geo.tile_to_lonlat(x / geo.TILE_SIZE, y / geo.TILE_SIZE, 15)
        out.append((clat, clon))
    return out


def success_radius_m(w: int, h: int, m_per_px: float) -> float:
    """max(150 m, 10% of the fragment's ground diagonal) (§3)."""
    return max(150.0, 0.1 * math.hypot(w, h) * m_per_px)


# -- manifest --------------------------------------------------------------------------------
@dataclass(frozen=True)
class ManifestCase:
    id: str
    image: Path
    layer: str = "by_dop"
    scale_hint_z15: float | None = None
    mirror_hint: bool | None = None


@dataclass
class Manifest:
    round: str
    path: Path
    sha256: str
    cases: list[ManifestCase] = field(default_factory=list)


def load_manifest(path: str | Path) -> Manifest:
    path = Path(path)
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    cases = []
    seen = set()
    for c in data.get("case", []):
        cid = str(c["id"])
        if cid in seen:
            raise ValueError(f"duplicate case id {cid!r} in {path}")
        seen.add(cid)
        cases.append(
            ManifestCase(
                id=cid,
                image=path.parent / c["image"],
                layer=c.get("layer", "by_dop"),
                scale_hint_z15=c.get("scale_hint_z15"),
                mirror_hint=c.get("mirror_hint"),
            )
        )
    if not cases:
        raise ValueError(f"no [[case]] entries in {path}")
    return Manifest(round=str(data.get("round", path.stem)), path=path, sha256=sha256_bytes(raw), cases=cases)


# -- candidates from a scan ------------------------------------------------------------------
def top_candidates(records, k: int = TOP_K, min_separation_m: float = 300.0) -> list[dict]:
    """Best ``k`` distinct places: per-window bests sorted by score, places closer than
    ``min_separation_m`` to a better one dropped (overlapping windows report the same place)."""
    from .results import best_per_window

    recs = sorted((r for r in best_per_window(records) if not math.isnan(r.lat)), key=lambda r: r.score, reverse=True)
    out: list[dict] = []
    for r in recs:
        if any(distance_m(r.lat, r.lon, c["lat"], c["lon"]) < min_separation_m for c in out):
            continue
        out.append(
            {
                "rank": len(out) + 1,
                "lat": round(r.lat, 7),
                "lon": round(r.lon, 7),
                "score": round(r.score, 5),
                "margin": round(r.margin, 5),
                "angle": round(r.angle % 360, 3),
                "scale": round(r.scale, 4),
                "level": r.level,
                **({} if math.isnan(r.shear) else {"shear": round(r.shear, 4)}),
                "zoom": r.zoom,
                "mirrored": bool(r.mirrored),
                "window": [r.x0, r.y0, r.w, r.h],
            }
        )
        if len(out) >= k:
            break
    return out


def score_stats(records) -> dict:
    from .results import best_per_window

    s = np.array([r.score for r in best_per_window(records)], dtype=float)
    if s.size == 0:
        return {"n": 0}
    q = np.percentile(s, [50, 90, 99])
    return {"n": int(s.size), "p50": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": float(s.max())}


# -- validate ---------------------------------------------------------------------------------
@dataclass
class ValidateConfig:
    out_dir: Path
    spec_kind: str
    spec_params: dict
    engine: dict | None = None  # {"name", "version", "overrides"} (engines.py); None = matcher given directly
    # {"name", "version", "params", "overrides"} (strategies.py); replaces round 0's level "detailed" (= scan)
    strategy: dict = field(default_factory=lambda: {"name": "scan", "version": 1, "params": {}, "overrides": {}})
    # the precomputed edge map (smart needs it; scan reads tiles without): one directory, or one per layer
    # ({layer: directory}; `validate --edgemap` without a path gives one for every layer of the manifest)
    edgemap: str | dict[str, str] | None = None
    zoom: int = 15
    min_window: int = 16
    region: str | None = "Bayern"
    geojson: str = field(default_factory=lambda: str(package_data(DEFAULT_REGIONS)))
    bbox: tuple[float, float, float, float] | None = None
    cache_dir: str = DEFAULT_CACHE_DIR
    download: bool = False
    workers: int | None = 1  # None: chosen per case by cores and memory (search.plan_search_workers)
    gpu: str = "off"  # auto | on | off: coarse stage on the GPU (edge map only; not a frozen setting, gpu.py)
    allow_dirty: bool = False
    runs_dir: str | None = None  # where the timing history lives; not a frozen setting

    def frozen_settings(self) -> dict:
        """Everything that must not change during a round (§2 rule 2), JSON-normalized (tuples -> lists)."""
        return _jsonable(
            {
                "strategy": self.strategy,
                "engine": self.engine,
                "edgemap": edgemap_identity(self.edgemap)
                if not isinstance(self.edgemap, dict)
                else {layer: edgemap_identity(d) for layer, d in sorted(self.edgemap.items())},
                "matcher": {"kind": self.spec_kind, "params": self.spec_params},
                "zoom": self.zoom,
                "window_rule": f"max({self.min_window}, 2 * ceil(footprint / 256)) tiles, step = window - overlap",
                "min_window": self.min_window,
                "region": self.region,
                "bbox": list(self.bbox) if self.bbox else None,
                "download": self.download,
            }
        )

    def edgemap_for(self, layer: str) -> str | None:
        """The edge-map directory for a case on ``layer`` (None without edge maps, or none for that layer)."""
        if isinstance(self.edgemap, dict):
            return self.edgemap.get(layer)
        return self.edgemap


def check_edgemaps(cfg: ValidateConfig, cases: list[ManifestCase]) -> None:
    """Before a round starts: every case has an edge map of its own layer (when the config uses edge maps), so a
    round does not fail mid-run on a case of another layer (round 1's map case)."""
    if cfg.edgemap is None:
        return
    problems = []
    for case in cases:
        d = cfg.edgemap_for(case.layer)
        if d is None:
            problems.append(f"{case.id}: no edge map for layer {case.layer!r}")
            continue
        meta = Path(d) / "meta.json"
        if not meta.exists():
            problems.append(f"{case.id}: no edge map in {d}")
            continue
        em_layer = json.loads(meta.read_text(encoding="utf-8"))["layer"]
        if em_layer != case.layer:
            problems.append(
                f"{case.id}: the edge map {Path(d).name} is of layer {em_layer!r}, the case on {case.layer!r}"
            )
    if problems:
        raise ValueError(
            f"{cfg.strategy['name']}: edge maps do not fit {len(problems)} case(s): "
            + "; ".join(problems)
            + " (build them with 'maplocate edgemap build --layer <layer>', or use --edgemap without a path)"
        )


def edgemap_identity(path: str | None) -> dict | None:
    """What identifies an edge map in the frozen settings: its name and the tool version that built it."""
    if path is None:
        return None
    meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
    return {"name": Path(path).name, "format": meta.get("format"), "built_with": meta.get("tool", {}).get("version")}


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


def choose_window(footprint_px: int, min_window: int = 16) -> tuple[int, int]:
    """Window size and step (tiles): the step leaves an overlap of one footprint between windows."""
    overlap = math.ceil(footprint_px / geo.TILE_SIZE)
    window = max(min_window, 2 * overlap)
    return window, window - overlap


def _json_dump(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _device(cfg: ValidateConfig) -> str | None:
    """The GPU device for the coarse stage (``cfg.gpu`` resolved once; edge map and circle coarse stage only)."""
    if cfg.gpu == "off" or not cfg.edgemap or cfg.spec_params.get("coarse") != "circle":
        return None
    if not hasattr(cfg, "_gpu_device"):
        from . import gpu, locks

        # resolved once per run; another process on the GPU: auto runs on the CPU
        cfg._gpu_device = gpu.resolve(cfg.gpu) if locks.gpu(cfg.gpu) else None
    return cfg._gpu_device


def stored_prediction(case: ManifestCase, cfg: ValidateConfig) -> dict | None:
    """The case's finished prediction under these frozen settings and this image, without running anything."""
    done_path = cfg.out_dir / "cases" / case.id / "case.json"
    if not done_path.exists() or not case.image.exists():
        return None
    rec = json.loads(done_path.read_text(encoding="utf-8"))
    if rec.get("settings") != cfg.frozen_settings() or rec.get("image_sha256") != sha256_file(case.image):
        return None
    return rec["prediction"]


def _stored_stages(case: ManifestCase, cfg: ValidateConfig, fallback: list[ValidateConfig]) -> dict | None:
    """``auto``'s prediction from the stages' stored results (as :func:`_run_stages` would combine them), or None if
    a stage the case needs has not run."""
    from .strategies import auto_pick

    stages: dict[str, dict | None] = {}
    preds: dict[str, dict] = {}
    for c in (cfg, *fallback):
        name = c.strategy["name"]
        p = stored_prediction(case, c)
        if p is None:
            return None
        preds[name], stages[name] = p, p.get("verdict")
        if (stages[name] or {}).get("verdict") == "found":
            break
    used = auto_pick(stages)
    return {**preds[used], "strategy_used": used, "stages": stages}


def run_case(case: ManifestCase, cfg: ValidateConfig) -> dict:
    """Full scan for one case (resumable). Returns the case's prediction record."""
    from .matchers.spec import MatcherSpec
    from .results import CsvResultWriter, read_csv_results
    from .search import SearchJob, plan_search_workers, plan_windows, run_search
    from .strategies import window_footprint, window_min_coverage

    case_dir = cfg.out_dir / "cases" / case.id
    case_dir.mkdir(parents=True, exist_ok=True)
    done_path = case_dir / "case.json"
    stored = stored_prediction(case, cfg)
    if stored is not None:
        log.info("[%s] already done", case.id)
        return stored
    if done_path.exists():
        log.warning("[%s] stale result (settings or image changed): rerunning", case.id)
        done_path.unlink()

    image_sha = sha256_file(case.image)
    check_edgemaps(cfg, [case])  # checked for all cases before the round starts; again here for a direct call
    edgemap = cfg.edgemap_for(case.layer)
    spec = MatcherSpec(cfg.spec_kind, str(case.image), cfg.spec_params)
    matcher = spec.build()
    footprint = matcher.footprint_px()
    from .inputcheck import check_fragment

    input_check = check_fragment(matcher, case.id)
    window, step = choose_window(window_footprint(cfg.strategy["name"], matcher), cfg.min_window)
    region = geo.Region.from_geojson(cfg.geojson, cfg.region) if cfg.region else None
    bbox = cfg.bbox or (region.bbox if region else geo.BAVARIA_BBOX)
    windows = plan_windows(geo.TileBox.from_lonlat_bbox(bbox, cfg.zoom), window, step, region)
    n_total = len(windows)
    planned = list(windows)  # the full plan (before resuming): the calibration's sample

    csv_path = case_dir / "results.csv"
    timing_path = case_dir / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"sessions": []}
    smart = cfg.strategy["name"] == "smart"
    if csv_path.exists() and not smart:
        done = {(r.x0, r.y0) for r in read_csv_results(csv_path)}
        windows = [w for w in windows if (w.x0, w.y0) not in done]
        log.info("[%s] resuming: %d of %d windows already scored", case.id, len(done), n_total)
    log.info(
        "[%s] %dx%d px, footprint %d px -> window %d tiles, step %d: %d windows",
        case.id,
        *matcher.reference.shape[1::-1],
        footprint,
        window,
        step,
        len(windows),
    )
    t0 = time.time()
    from .calibration import calibrate_spec

    spec, calibration = calibrate_spec(spec, case.layer, cfg.cache_dir, edgemap, planned)
    min_cov = window_min_coverage(cfg.strategy, matcher, window)
    job = SearchJob(case.layer, cfg.cache_dir, cfg.download, spec, min_cov, edgemap, gpu=_device(cfg) is not None)
    plan = plan_search_workers(cfg.workers, matcher, window, edgemap is not None, _device(cfg))
    verdict = None
    if smart:
        from .strategies import run_smart

        sep_px = max(300.0 / geo.meters_per_pixel(48.9, cfg.zoom), footprint / 2)
        verdict = run_smart(
            job,
            windows,
            csv_path,
            cfg.strategy["params"],
            matcher.peak_radius_px,
            sep_px,
            workers=plan.n,
            scales=getattr(matcher.coarse, "scales", None) if hasattr(matcher, "coarse") else None,
        )
    else:
        with CsvResultWriter(csv_path) as w:
            run_search(job, windows, w.write, workers=plan.n)
        if "verdict_gap_found" in cfg.strategy["params"]:  # detailed
            from .strategies import write_verdict

            sep_px = max(300.0 / geo.meters_per_pixel(48.9, cfg.zoom), footprint / 2)
            scales = getattr(matcher.coarse, "scales", None) if hasattr(matcher, "coarse") else None
            verdict = write_verdict(csv_path, sep_px, cfg.strategy["params"], scales)
    timing["sessions"].append(
        {
            "started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
            "s": time.time() - t0,
            "workers": plan.record(),
        }
    )
    if windows:
        from . import progress

        progress.record_timing(
            cfg.runs_dir,
            command="validate",
            strategy=cfg.strategy["name"],
            strategy_version=cfg.strategy["version"],
            backend="gpu" if _device(cfg) else "cpu",
            workers=plan.n,
            windows=len(windows),
            seconds=round(time.time() - t0, 1),
            tool=tool_info()["version"],
        )
    _json_dump(timing_path, timing)

    records = read_csv_results(csv_path)
    h, w_ = matcher.reference.shape[:2]
    sep_m = max(300.0, footprint / 2 * geo.meters_per_pixel(48.9, cfg.zoom))
    pred = {
        "id": case.id,
        "image": case.image.name,
        "image_sha256": image_sha,
        "image_size": [w_, h],
        "layer": case.layer,
        "status": "done",
        "window_tiles": window,
        "step_tiles": step,
        "footprint_px": footprint,
        "matcher": matcher.describe(),
        "n_windows_planned": n_total,
        "stats": score_stats(records),
        "candidate_separation_m": round(sep_m, 1),
        "top": top_candidates(records, TOP_K, sep_m),
        "verdict": verdict,
        "input_check": input_check,
        "scale_calibration": calibration,
        "elapsed_s": round(sum(s["s"] for s in timing["sessions"]), 1),
        "sessions": len(timing["sessions"]),
        "hints_ignored": {
            k: v
            for k, v in (("scale_hint_z15", case.scale_hint_z15), ("mirror_hint", case.mirror_hint))
            if v is not None
        },
    }
    top = pred["top"]
    pred["gap_1_2"] = round(top[0]["score"] - top[1]["score"], 5) if len(top) > 1 else None
    _json_dump(done_path, {"settings": cfg.frozen_settings(), "image_sha256": image_sha, "prediction": pred})
    return pred


def _frozen(cfg: ValidateConfig, fallback: list[ValidateConfig], auto: dict | None) -> dict:
    """The round's frozen settings: one strategy's, or ``auto``'s with every stage's."""
    if auto is None:
        return cfg.frozen_settings()
    return _jsonable({"strategy": auto, "stages": {c.strategy["name"]: c.frozen_settings() for c in (cfg, *fallback)}})


def validate(
    manifest_path: str | Path,
    cfg: ValidateConfig,
    only: list[str] | None = None,
    fallback: list[ValidateConfig] | None = None,
    auto: dict | None = None,
) -> Path:
    """Run a round. Writes ``predictions.json`` and ``predictions.sha256.txt`` into the round directory:
    ``cfg.out_dir``, or with ``auto`` (the strategy record of ``auto``) the parent of the stages' directories
    ``<round>/stages/<stage>``.
    ``fallback``: the configs of the later stages, each run for a case only if the stage before did not say "found"."""
    fallback = fallback or []
    for c in (cfg, *fallback):
        if c.strategy["name"] == "smart" and not c.edgemap:
            raise ValueError("the smart strategy needs the edge map (--edgemap)")
    man = load_manifest(manifest_path)
    for c in (cfg, *fallback):  # every case's edge map before anything runs or is written
        check_edgemaps(c, [case for case in man.cases if (not only or case.id in only) and case.image.exists()])
    git = git_state()  # of the checkout the package runs from, not of the working directory
    if git["dirty"] and not cfg.allow_dirty:
        raise RuntimeError("working tree has uncommitted changes: commit first (frozen tool version) or --allow-dirty")
    round_dir = cfg.out_dir.parent.parent if auto else cfg.out_dir
    round_dir.mkdir(parents=True, exist_ok=True)

    settings_path = round_dir / "settings.json"
    frozen = {
        "round": man.round,
        "manifest_sha256": man.sha256,
        "git_commit": git["commit"],
        **_frozen(cfg, fallback, auto),
    }
    if settings_path.exists():
        old = json.loads(settings_path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(old) | set(frozen) if k != "started" and old.get(k) != frozen.get(k))
        if changed:
            raise RuntimeError(
                f"round settings differ from the first run ({', '.join(changed)}); a round runs with frozen settings. "
                f"Use a new --out-dir to start over."
            )
    else:
        _json_dump(settings_path, {**frozen, "started": datetime.now().isoformat(timespec="seconds")})

    from . import progress

    todo = [c for c in man.cases if not only or c.id in only]
    done_before = sum(1 for c in todo if (cfg.out_dir / "cases" / c.id / "case.json").exists())
    progress.begin(
        "validate",
        len(todo) - done_before if not auto else len(todo),
        auto["name"] if auto else cfg.strategy["name"],
        "gpu" if _device(cfg) else "cpu",
        cfg.runs_dir,
        [
            f"Run: validate {man.round}, {len(todo)} case(s) ({done_before} done before), strategy "
            + (f"auto ({', '.join(c.strategy['name'] for c in (cfg, *fallback))})" if auto else cfg.strategy["name"])
        ],
    )
    preds = []
    for i, case in enumerate(man.cases, 1):
        if only and case.id not in only:  # not selected: its stored result, so the file always covers the round
            p = _stored_stages(case, cfg, fallback) if auto else stored_prediction(case, cfg)
            preds.append(
                p or {"id": case.id, "image": case.image.name, "status": "not run", "top": [], "verdict": None}
            )
            continue
        progress.case(case.id)
        log.info("=== case %d/%d: %s", i, len(man.cases), case.id)
        if not case.image.exists():
            log.error("[%s] image missing: %s", case.id, case.image)
            preds.append({"id": case.id, "image": case.image.name, "status": "missing", "top": [], "verdict": None})
            continue
        try:
            preds.append(_run_stages(case, cfg, fallback) if auto else run_case(case, cfg))
        except Exception as e:  # one broken case must not stop an overnight round
            log.exception("[%s] failed", case.id)
            progress.warn(f"case {case.id} failed: {type(e).__name__}")
            preds.append({"id": case.id, "image": case.image.name, "status": f"error: {e}", "top": [], "verdict": None})
        progress.case_done()

    out = {
        "schema": PREDICTIONS_SCHEMA,
        "round": man.round,
        "created": datetime.now().isoformat(timespec="seconds"),
        "manifest": {"path": man.path.as_posix(), "sha256": man.sha256, "n_cases": len(man.cases)},
        "tool": tool_info(),
        "settings": _frozen(cfg, fallback, auto),
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "workers": cfg.workers,
            "coarse_backend": _device(cfg) or "cpu",
        },
        "verdict_note": "scan: no verdict (null); smart, detailed, auto: S4 verdict (calibrated 2026-11-15)",
        "complete": all(p["status"] == "done" for p in preds),
        "cases": preds,
    }
    path = round_dir / "predictions.json"
    _json_dump(path, out)
    digest = sha256_file(path)
    (round_dir / "predictions.sha256.txt").write_text(f"{digest}  predictions.json\n", encoding="utf-8")
    log.info("predictions: %s  sha256 %s", path, digest)
    return path


def _run_stages(case: ManifestCase, cfg: ValidateConfig, fallback: list[ValidateConfig]) -> dict:
    """``auto`` for one case: the stages in order until one says "found"; the prediction is that stage's, else the
    one of the stage with the better verdict (``strategies.auto_pick``), with every stage's verdict under ``stages``."""
    from . import progress
    from .strategies import auto_pick

    stages: dict[str, dict | None] = {}
    preds: dict[str, dict] = {}
    for c in (cfg, *fallback):
        progress.stage(c.strategy["name"])
        name = c.strategy["name"]
        preds[name] = run_case(case, c)
        stages[name] = preds[name].get("verdict")
        if (stages[name] or {}).get("verdict") == "found":
            break
    progress.record_timing(cfg.runs_dir, command="validate", strategy="auto", auto_detailed=len(stages) > 1)
    used = auto_pick(stages)
    return {**preds[used], "strategy_used": used, "stages": stages}


# -- score ------------------------------------------------------------------------------------
def check_commitment(bundle_path: str | Path, commitment: str | None) -> dict:
    """Compare the bundle's SHA-256 with a hex digest or a ``.sha256.txt`` file."""
    actual = sha256_file(bundle_path)
    if commitment is None:
        return {"actual": actual, "expected": None, "ok": None}
    expected = commitment.strip()
    if Path(expected).is_file():
        expected = Path(expected).read_text(encoding="utf-8").split()[0]
    return {"actual": actual, "expected": expected.lower(), "ok": actual == expected.lower()}


def load_gt_bundle(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != GT_BUNDLE_SCHEMA:
        raise ValueError(f"{path}: not a ground-truth bundle (schema {data.get('schema')!r})")
    return data


def scale_group(scale_z15: float, lo: float = 1.0, hi: float = 1.6, fine: float = 0.1) -> str:
    """Relative to the search range of the round-0 matcher (same bands as the capture tool)."""
    if scale_z15 < lo - fine:
        return "finer than range"
    if scale_z15 > hi + fine:
        return "coarser than range"
    return "in range"


def score_at_pose(
    image: np.ndarray,
    layer: str,
    lat: float,
    lon: float,
    angle: float,
    scale_z15: float,
    mirrored: bool,
    params: dict,
    cache_dir: str = DEFAULT_CACHE_DIR,
    radius_m: float = 150.0,
) -> float | None:
    """Best score of the matcher's fine stage near the true pose (±2.5°, ±4%, within ``radius_m``)."""
    import cv2

    from .matchers.template import RotScaleTemplateMatcher
    from .tiles import TileStore, build_mosaic

    ref = cv2.flip(image, 1) if mirrored else image
    h, w = ref.shape[:2]
    n = math.ceil(math.hypot(w, h) * scale_z15 * 1.1 / geo.TILE_SIZE) + 3
    box = geo.TileBox.centered_on(lon, lat, 15, n)
    mosaic = build_mosaic(TileStore(layer, cache_dir, download=False), box, min_coverage=0.3)
    if mosaic is None:
        return None
    m = RotScaleTemplateMatcher(
        ref,
        representation=params.get("representation", "edges"),
        angles=[(angle + d) % 360 for d in np.arange(-2.5, 2.51, 1.25)],
        scales=[scale_z15 * (1 + k) for k in (-0.04, -0.02, 0.0, 0.02, 0.04)],
        work_scale=params.get("fine_work_scale", 0.25),
        rep_scale=params.get("coarse_rep_scale", 0.5),
    )
    tx, ty = box.lonlat_to_pixel(lon, lat)
    r_px = radius_m / geo.meters_per_pixel(lat, 15)
    near = [p[0] for p in m.peaks(mosaic.image, mosaic.valid, per_map=3) if math.hypot(p[1] - tx, p[2] - ty) <= r_px]
    return max(near) if near else None


def score_case(pred: dict | None, gt: dict, overrides: dict, analysis: bool, ctx: dict) -> dict:
    """Metrics for one case (§3)."""
    pose = gt["pose"]
    w, h = gt["image_size"]
    radius = success_radius_m(w, h, pose["m_per_px"])
    attrs = {**gt.get("attributes", {}), **overrides}
    reg = (gt.get("capture") or {}).get("registration") or {}
    row = {
        "id": gt["case_id"],
        "decoy": bool(gt.get("decoy")),
        "mode": gt.get("mode"),
        "source": (gt.get("source") or {}).get("provider"),
        "registration": reg.get("method", "render" if gt.get("mode") == "render" else None),
        "overlays": attrs.get("overlays"),
        "land_cover": attrs.get("land_cover"),
        "scale_z15": pose["scale_z15"],
        "scale_group": scale_group(pose["scale_z15"]),
        "angle_gt": pose["angle_deg"],
        "mirrored_gt": bool(pose.get("mirrored")),
        "extent_km": (w * pose["m_per_px"] / 1000, h * pose["m_per_px"] / 1000),
        "radius_m": radius,
        "status": pred["status"] if pred else "no prediction",
        "image_ok": None,
        "hit_rank": None,
        "error_m": None,
        "angle_err": None,
        "scale_err": None,
        "truth_score": None,
        "failure": None,
    }
    if not pred or pred["status"] != "done":
        row["failure"] = "not run"
        return row
    if pred.get("image_sha256") and gt.get("image_sha256"):
        row["image_ok"] = pred["image_sha256"] == gt["image_sha256"]
    c = gt["center"]
    dists = [distance_m(t["lat"], t["lon"], c["lat"], c["lon"]) for t in pred["top"]]
    row["dists"] = dists
    row["error_m"] = dists[0] if dists else None
    row["top1_score"] = pred["top"][0]["score"] if pred["top"] else None
    row["gap_1_2"] = pred.get("gap_1_2")
    row["elapsed_s"] = pred.get("elapsed_s")
    row["verdict"] = (pred.get("verdict") or {}).get("verdict")
    row["verdict_from"] = pred.get("strategy_used")
    hits = [i + 1 for i, d in enumerate(dists) if d <= radius]
    row["hit_rank"] = hits[0] if hits else None
    if row["hit_rank"]:
        t = pred["top"][row["hit_rank"] - 1]
        sc15 = t["scale"] * 2 ** (15 - t.get("zoom", 15))
        # the angle is comparable when the prediction has the truth's orientation (both plain or both mirrored)
        same = bool(t.get("mirrored", False)) == row["mirrored_gt"]
        row["angle_err"] = angle_diff(t["angle"], pose["angle_deg"]) if same else None
        row["scale_err"] = sc15 / pose["scale_z15"] - 1
    if row["decoy"]:  # the right answer for a decoy is not "found" (§3)
        v = row["verdict"]
        row["failure"] = "decoy (no verdict)" if v is None else f"decoy {'wrong' if v == 'found' else 'correct'} ({v})"
        return row
    if row["hit_rank"] == 1:
        row["failure"] = "success"
        return row
    if analysis:
        try:
            import cv2

            img = cv2.imread(str(ctx["image_dir"] / pred["image"]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                row["truth_score"] = score_at_pose(
                    img,
                    pred.get("layer", "by_dop"),
                    c["lat"],
                    c["lon"],
                    pose["angle_deg"],
                    pose["scale_z15"],
                    row["mirrored_gt"],
                    ctx["params"].get(pred.get("strategy_used"), ctx["params"][None]),
                    ctx["cache_dir"],
                    radius,
                )
        except Exception as e:  # analysis is a diagnostic, never fatal
            log.warning("[%s] truth-pose analysis failed: %s", row["id"], e)
    ts, top1, p99 = row["truth_score"], row["top1_score"], (pred.get("stats") or {}).get("p99")
    if ts is None:
        row["failure"] = "unclassified (no truth score)"
    elif top1 is not None and ts > top1:
        row["failure"] = "search"
    elif p99 is not None and ts > p99:
        row["failure"] = "discrimination"
    else:
        row["failure"] = "representation"
    return row


def _verdict_cell(r: dict) -> str:
    v = r.get("verdict")
    if v is None:
        return "–"
    return v + (f" ({r['verdict_from']})" if r.get("verdict_from") else "")


def aggregate(rows: list[dict]) -> dict:
    cases = [r for r in rows if not r["decoy"]]
    n = len(cases)
    out = {"n": n, "n_decoys": len(rows) - n}
    for k in (1, 5, 10):
        s = sum(1 for r in cases if r["hit_rank"] and r["hit_rank"] <= k)
        out[f"success@{k}"] = (s, n, wilson_ci(s, n))
    errs = [r["error_m"] for r in cases if r["hit_rank"] == 1 and r["error_m"] is not None]
    out["error_success_median_m"] = float(np.median(errs)) if errs else None
    out["error_success_max_m"] = max(errs) if errs else None
    out["verdict"] = verdict_metrics(rows)
    return out


def verdict_metrics(rows: list[dict]) -> dict | None:
    """§3 "verdict calibration": precision of "found" (a correct "found" = the top-1 is the true place, never a
    decoy), its recall over the cases with the true place at rank 1, the rank-1 cases called otherwise, and the
    decoys called "found". None if no case has a verdict (``scan``)."""
    judged = [r for r in rows if r.get("verdict") is not None]
    if not judged:
        return None
    found = [r for r in judged if r["verdict"] == "found"]
    correct = [r for r in found if not r["decoy"] and r["hit_rank"] == 1]
    hits = [r for r in judged if not r["decoy"] and r["hit_rank"] == 1]
    decoys = [r for r in judged if r["decoy"]]
    return {
        "found_precision": (len(correct), len(found), wilson_ci(len(correct), len(found))),
        "found_recall": (sum(1 for r in hits if r["verdict"] == "found"), len(hits)),
        "hits_not_found": sum(1 for r in hits if r["verdict"] == "not found"),
        "hits_ambiguous": sum(1 for r in hits if r["verdict"] == "ambiguous"),
        "decoys_found": (sum(1 for r in decoys if r["verdict"] == "found"), len(decoys)),
        "counts": {v: sum(1 for r in judged if r["verdict"] == v) for v in ("found", "ambiguous", "not found")},
    }


def render_case_figure(row: dict, pred: dict, gt: dict, image_path: Path, out_path: Path, cache_dir: str) -> bool:
    """Fragment | map around the truth (GT footprint green, top-1 footprint red) | map around the top-1.

    Areas without reference tiles are drawn gray; a panel without any tiles says so. The map around the
    top-1 is added for misses and decoys (a decoy's true location is usually outside the coverage)."""
    import cv2

    from .tiles import TileStore, build_mosaic

    frag = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frag is None:
        return False
    pose = gt["pose"]
    w, h = gt["image_size"]
    store = TileStore(pred.get("layer", "by_dop"), cache_dir, download=False)
    hgt = 360

    def label(img: np.ndarray, text: str, y: int = 22) -> None:
        # outline as offset copies: a thicker stroke would also widen the glyph spacing
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)):
            color = (255, 255, 255) if dx == dy == 0 else (0, 0, 0)
            cv2.putText(img, text, (8 + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    def panel(lat: float, lon: float, polys: list, title: str):
        diag = math.hypot(w, h) * pose["scale_z15"]
        n = min(24, math.ceil(diag * 1.5 / geo.TILE_SIZE) + 2)
        box = geo.TileBox.centered_on(lon, lat, 15, n)
        m = build_mosaic(store, box, min_coverage=0.0)
        img = np.full((n * geo.TILE_SIZE, n * geo.TILE_SIZE, 3), 128, np.uint8)
        if m is not None:
            img[m.valid] = cv2.cvtColor(m.image, cv2.COLOR_RGB2BGR)[m.valid]
        f = hgt / img.shape[0]
        img = cv2.resize(img, (round(img.shape[1] * f), hgt), interpolation=cv2.INTER_AREA)
        for corners, color, thick in polys:
            pts = np.array([[*box.lonlat_to_pixel(lo, la)] for la, lo in corners]) * f
            cv2.polylines(img, [pts.round().astype(np.int32)], True, color, thick, cv2.LINE_AA)
        label(img, title)
        if m is None or not m.valid.any():
            label(img, "no reference tiles here", hgt // 2)
            label(img, "(outside the coverage)", hgt // 2 + 24)
        return img

    c = gt["center"]
    gt_poly = (
        fragment_corners(c["lat"], c["lon"], pose["angle_deg"], pose["scale_z15"], w, h, pose.get("mirrored", False)),
        (60, 200, 60),
        5,
    )
    polys = [gt_poly]
    top = pred["top"][0] if pred.get("top") else None
    if top:
        sc15 = top["scale"] * 2 ** (15 - top.get("zoom", 15))
        polys.append((fragment_corners(top["lat"], top["lon"], top["angle"], sc15, w, h, False), (60, 60, 230), 2))
    panels = [cv2.resize(frag, (round(frag.shape[1] * hgt / frag.shape[0]), hgt), interpolation=cv2.INTER_AREA)]
    panels.append(panel(c["lat"], c["lon"], polys, "true location" + (" (decoy)" if row.get("decoy") else "")))
    if top and (row["hit_rank"] != 1 or row.get("decoy")):
        panels.append(panel(top["lat"], top["lon"], polys, "top-1"))
    sep = np.full((hgt, 6, 3), 255, np.uint8)
    fig = panels[0]
    for p in panels[1:]:
        fig = np.hstack([fig, sep, p])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), fig))


def _strategy_label(settings: dict) -> str:
    """Strategy of a round's settings; round 0 recorded a level instead ("detailed" = the strategy scan)."""
    if "strategy" in settings:
        s = settings["strategy"]
        return f"strategy `{s['name']}` v{s['version']}"
    return f"level `{settings.get('level')}`"


def _matchers(settings: dict) -> dict:
    """Matcher settings by stage: one entry per stage of 'auto' (settings["stages"]), else {"": matcher}."""
    if "stages" in settings:
        return {name: st["matcher"] for name, st in settings["stages"].items()}
    return {"": settings["matcher"]}


def _compact(params: dict) -> dict:
    """Long lists (angles, scales) as 'first..last (n)' for the report header."""
    return {k: f"{v[0]}..{v[-1]} ({len(v)})" if isinstance(v, list) and len(v) > 4 else v for k, v in params.items()}


def _fmt_ci(t: tuple[int, int, tuple[float, float]]) -> str:
    s, n, (lo, hi) = t
    return f"{s}/{n} ({s / n:.0%}; 95% CI {lo:.0%}–{hi:.0%})" if n else "–"


def _breakdown(rows: list[dict], key: str) -> list[str]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if not r["decoy"]:
            groups.setdefault(str(r.get(key)), []).append(r)
    lines = [f"| {key} | n | Success@1 | Success@10 |", "|---|---|---|---|"]
    for g, rs in sorted(groups.items()):
        s1 = sum(1 for r in rs if r["hit_rank"] == 1)
        s10 = sum(1 for r in rs if r["hit_rank"])
        lines.append(f"| {g} | {len(rs)} | {s1} | {s10} |")
    return lines


def score(
    predictions_path: str | Path,
    gt_bundle_path: str | Path,
    commitment: str | None = None,
    overrides: dict | None = None,
    analysis: bool = True,
    figures: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    out_path: str | Path | None = None,
) -> tuple[Path, dict]:
    """Score a round. Returns the report path and a summary dict."""
    predictions_path = Path(predictions_path)
    preds = json.loads(predictions_path.read_text(encoding="utf-8"))
    if preds.get("schema") != PREDICTIONS_SCHEMA:
        raise ValueError(f"{predictions_path}: not a predictions file")
    commit = check_commitment(gt_bundle_path, commitment)
    if commit["ok"] is False:
        raise RuntimeError(
            f"ground-truth bundle does not match the commitment: sha256 {commit['actual']} != {commit['expected']}"
        )
    bundle = load_gt_bundle(gt_bundle_path)
    if bundle.get("round") != preds["round"]:
        raise ValueError(f"round mismatch: predictions {preds['round']!r}, ground truth {bundle.get('round')!r}")
    overrides = overrides or {}
    by_id = {p["id"]: p for p in preds["cases"]}
    image_dir = Path(preds["manifest"]["path"]).parent
    matchers = _matchers(preds["settings"])
    params = {stage: m["params"] for stage, m in matchers.items()}
    params[None] = next(iter(params.values()))  # cases without strategy_used (round 0, errors)
    ctx = {"image_dir": image_dir, "params": params, "cache_dir": cache_dir}
    out_path = Path(out_path) if out_path else predictions_path.with_name("score.md")
    fig_dir = out_path.parent / "figures"

    rows = []
    for g in bundle["cases"]:
        pred = by_id.get(g["case_id"])
        row = score_case(pred, g, overrides, analysis, ctx)
        if figures and pred and pred.get("status") == "done":
            fp = fig_dir / f"{g['case_id']}.png"
            if render_case_figure(row, pred, g, image_dir / pred["image"], fp, cache_dir):
                row["figure"] = fp.relative_to(out_path.parent).as_posix()
        rows.append(row)
    extra = sorted(set(by_id) - {g["case_id"] for g in bundle["cases"]})
    agg = aggregate(rows)

    L = [f"# Validation round {preds['round']}: score", ""]
    L += [
        f"- Scored: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Predictions: `{predictions_path.as_posix()}` sha256 `{sha256_file(predictions_path)}` "
        f"(created {preds['created']})",
        f"- Tool: maplocate {preds['tool']['version']}, commit `{preds['tool']['git_commit']}`"
        + (" **(dirty working tree)**" if preds["tool"].get("git_dirty") else ""),
        f"- Settings: {_strategy_label(preds['settings'])}, "
        + "; ".join(
            (f"{stage}: " if stage else "") + f"matcher `{m['kind']}` `{json.dumps(_compact(m['params']))}`"
            for stage, m in matchers.items()
        ),
        f"- Ground truth: sha256 `{commit['actual']}` — commitment "
        + ({True: "**verified**", None: "not checked (none given)"}[commit["ok"]]),
    ]
    if overrides:
        L.append(f"- Attribute overrides (round log): `{overrides}`")
    if extra:
        L.append(f"- Predictions without ground truth (ignored): {', '.join(extra)}")
    removed = bundle.get("removed") or []
    if removed:  # maplocate gt remove: before the run, so the round is not silently smaller
        L.append(
            f"- Removed before the run ({len(removed)}): "
            + "; ".join(f"{r['case_id']} ({r.get('date', '?')}: {r.get('reason', '')})" for r in removed)
        )
    corrected = [g["case_id"] for g in bundle["cases"] if g.get("corrections")]
    if corrected:  # maplocate gt correct (or the earlier spikes/fix_gt.py)
        L.append(f"- Attributes corrected before the run ({len(corrected)}): {', '.join(corrected)}")
    bad_img = [r["id"] for r in rows if r["image_ok"] is False]
    if bad_img:
        L.append(f"- **Image hash mismatch** (image changed after capture): {', '.join(bad_img)}")
    L += ["", "## Summary", ""]
    L += [
        f"- Cases: {agg['n']} (+ {agg['n_decoys']} decoys)",
        *(f"- Success@{k}: {_fmt_ci(agg[f'success@{k}'])}" for k in (1, 5, 10)),
    ]
    if agg["error_success_median_m"] is not None:
        L.append(
            f"- Localization error of the successes: median {agg['error_success_median_m']:.0f} m, "
            f"max {agg['error_success_max_m']:.0f} m"
        )
    vm = agg.get("verdict")
    if vm:
        fp, n_found, _ci = vm["found_precision"]
        L.append(
            f"- Verdict: {vm['counts']['found']} found, {vm['counts']['ambiguous']} ambiguous, "
            f'{vm["counts"]["not found"]} not found; "found" correct {_fmt_ci(vm["found_precision"])}; '
            f"recall {vm['found_recall'][0]}/{vm['found_recall'][1]} of the rank-1 cases "
            f"({vm['hits_ambiguous']} ambiguous, {vm['hits_not_found']} not found); "
            f"decoys called found {vm['decoys_found'][0]}/{vm['decoys_found'][1]}"
        )
    fails: dict[str, int] = {}
    for r in rows:
        if not r["decoy"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    L.append("- Outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items())))
    L += [
        "",
        "Failure types (§4.4): **search** = the true pose scores higher than the winner but was not found; "
        "**discrimination** = it scores lower than a false winner but above the scan's p99; "
        "**representation** = it scores at null level (≤ p99 of all window scores).",
        "",
        "## Cases",
        "",
        "| Case | Mode / source / reg. | Scale z15 (group) | Angle | Extent km | Radius m | Hit rank | Error top-1 m | "
        "Angle err | Scale err | Top-1 score | Gap 1–2 | Truth score | p99 | Verdict | Outcome | Time min |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pred = by_id.get(r["id"]) or {}
        st = pred.get("stats") or {}

        def f(v, fmt):
            return "–" if v is None else format(v, fmt)

        L.append(
            f"| {r['id']}{' (decoy)' if r['decoy'] else ''} | {r['mode']} / {r['source']} / {r['registration']} "
            f"| {r['scale_z15']:.3f} ({r['scale_group']}) | {r['angle_gt']:.1f}{' M' if r['mirrored_gt'] else ''} "
            f"| {r['extent_km'][0]:.2f}×{r['extent_km'][1]:.2f} | {r['radius_m']:.0f} | {f(r['hit_rank'], 'd')} "
            f"| {f(r['error_m'], '.0f')} | {f(r['angle_err'], '+.1f')} | {f(r['scale_err'], '+.1%')} "
            f"| {f(r.get('top1_score'), '.3f')} | {f(r.get('gap_1_2'), '.3f')} | {f(r['truth_score'], '.3f')} "
            f"| {f(st.get('p99'), '.3f')} | {_verdict_cell(r)} | {r['failure']} "
            f"| {f((r.get('elapsed_s') or 0) / 60 or None, '.0f')} |"
        )
    L += ["", "## Breakdown", ""]
    for key in ("source", "mode", "registration", "scale_group", "overlays", "land_cover"):
        L += _breakdown(rows, key) + [""]
    figs = [r for r in rows if r.get("figure")]
    if figs:
        L += [
            "## Figures",
            "",
            "Fragment | map around the true location | map around the top-1 (misses and decoys only). "
            "Green: true footprint; red: top-1 footprint; gray: no reference tiles. "
            "The figures contain the fragment and stay local (gitignored).",
            "",
        ]
        for r in figs:
            L += [f"### {r['id']}", "", f"![{r['id']}]({r['figure']})", ""]
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out_path, {"aggregate": agg, "rows": rows, "commitment": commit}

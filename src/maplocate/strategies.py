"""Search strategies: named, versioned choices of which windows and candidates get which matcher stage. The engine
(``engines.py``) is the matcher preset; the strategy decides how it is applied.
A run is identified by the pair, both with their versions.

- ``scan``: every window's top-k coarse candidates are refined (``search.run_search``), as before phase 3.
- ``smart``: S1 coarse stage in every window of the edge map, S2 one global candidate pool (top N after NMS), S3
  refinement of the pool only, S4 ranking and verdict.
- ``detailed``: as ``scan`` (every window's top 3 refined), on the edge map with a finer grid (5°, ≈ 4 % scale
  steps) and the mirrored fragment. Its grid and mirroring are matcher settings
  (``params["matcher"]``), applied on top of the engine and recorded as its overrides.
- ``auto``: ``smart``, then ``detailed`` if ``smart``'s verdict is not "found"; each stage runs as
  that strategy into its own subdirectory.

A strategy composes shared components (window plan, worker pool, the matcher's stages, NMS); it computes nothing
itself (§5.1 there).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import progress
from .geo import TILE_SIZE, TileBox, lonlat_to_tile
from .matchers.template import non_max_suppression
from .results import CsvResultWriter, ResultRecord, read_csv_results
from .search import Candidate, SearchJob, _coarse_work_block, _refine_work, job_map, job_map_blocks, window_block

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Strategy:
    name: str
    version: int
    status: str  # experimental | stable | frozen | deprecated
    since: str
    purpose: str
    needs_edgemap: bool
    params: dict[str, Any] = field(default_factory=dict)

    def resolve(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        unknown = set(overrides) - set(self.params)
        if unknown:
            raise ValueError(
                f"strategy {self.name!r} has no parameters {sorted(unknown)}; known: {sorted(self.params) or 'none'}"
            )
        return {**self.params, **overrides}

    def record(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """For run.json / settings.json / predictions.json."""
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        rec = {
            "name": self.name,
            "version": self.version,
            "status": self.status,
            "params": self.resolve(overrides),
            "overrides": overrides,
        }
        return json.loads(json.dumps(rec, default=str))


# the verdict rule: gap between the best and the best distinct other refined candidate. Calibrated
# 2026-11-15 (§5 there) on 125 development cases and 226 wrong winners: no wrong winner reached a gap of 0.048, so
# "found" from 0.06 (margin 0.012); "ambiguous" from 0.02.
VERDICT_GAP_FOUND = 0.06
VERDICT_CALIBRATION = "2026-11-15"
# the grid of 'detailed': 72 angles, 13 geometric scales 1.0-1.6 (≈ 4 % steps)
ANGLES_5 = tuple(float(a) for a in range(0, 360, 5))
SCALES_4PCT = tuple(round(1.6 ** (i / 12), 4) for i in range(13))
# detailed v3 (2026-11-30): the same 4 % steps down to 0.601, like hybrid v6's range 0.6-1.6 (26 scales):
# auto's fallback must reach the scales smart searched
SCALES_4PCT_WIDE = tuple(round(1.6 ** (i / 12), 4) for i in range(-13, 13))
VERDICT_GAP_AMBIGUOUS = 0.02
# the shear guard (decided 2026-12-11): "found" also needs the winner's ECC shear <= 0.05. Under
# hybrid v6 every correct winner had <= 0.034 and the rule changed no development case; it guards against sheared
# false winners on new kinds of fragments. A winner above it with a "found" gap is reported as "ambiguous".
VERDICT_SHEAR_MAX = 0.05
VERDICT_SHEAR_CALIBRATION = "2026-12-11"
#: the stages of ``auto``: each runs only if the one before did not give "found"
AUTO_STAGES = ("smart", "detailed")

STRATEGIES: dict[str, Strategy] = {
    s.name: s
    for s in (
        Strategy(
            "scan",
            1,
            "stable",
            "2026-11-12",
            "full window scan: the top_k coarse candidates of every window are refined (every run before phase 3)",
            False,
        ),
        Strategy(
            "smart",
            4,  # v4: "found" also needs shear <= 0.05; v3: the calibrated verdict (gap 0.06); v2: the disk filter
            "experimental",
            "2026-12-11",
            "S1 coarse stage in every window of the edge map, S2 global pool of the top N candidates, S3 refinement "
            "of the pool only, S4 ranking and the verdict",
            True,
            {
                "window_filter": "disk",
                "coarse_per_window": 3,
                "pool": 300,
                "verdict_gap_found": VERDICT_GAP_FOUND,
                "verdict_gap_ambiguous": VERDICT_GAP_AMBIGUOUS,
                "verdict_shear_max": VERDICT_SHEAR_MAX,
            },
        ),
        Strategy(
            "detailed",
            4,  # v4: the shear guard (as smart v4); v3: scales 0.601-1.6 (26); v2: its own verdict (S4)
            "experimental",
            "2026-12-11",
            "every window's top 3 refined (as scan) on the edge map, with a 5° / 4 % grid and the mirrored fragment; "
            "the thorough fallback when smart is not sure",
            True,
            {
                "window_filter": "disk",
                "matcher": {"angles": ANGLES_5, "scales": SCALES_4PCT_WIDE, "mirror": True},
                "verdict_gap_found": VERDICT_GAP_FOUND,
                "verdict_gap_ambiguous": VERDICT_GAP_AMBIGUOUS,
                "verdict_shear_max": VERDICT_SHEAR_MAX,
            },
        ),
        Strategy(
            "auto",
            3,  # v3: stages smart v4 / detailed v4 (shear guard); v2: no "found" -> the stage with the better verdict
            "experimental",
            "2026-12-11",
            "smart first; if its verdict is not 'found', detailed; the result is the first 'found', else the "
            "stage with the better verdict (ambiguous before not found, then the larger gap)",
            True,
            {"stages": AUTO_STAGES},
        ),
    )
}
DEFAULT_STRATEGY = "scan"

_VERDICT_RANK = {"found": 2, "ambiguous": 1, "not found": 0}


def auto_pick(stages: dict[str, dict | None]) -> str:
    """The stage whose result ``auto`` reports (``stages``: name -> verdict record, in the order run): the stage
    that said "found", else the one with the better verdict, then the larger gap, then the earlier one. ``auto`` v1
    took the last stage, so a ``detailed`` run that missed the place could replace a right but ambiguous ``smart``
    result."""
    if not stages:
        raise ValueError("auto: no stage was run")

    def key(item):
        i, (_name, v) = item
        v = v or {}
        gap = v.get("gap_1_2")
        return (_VERDICT_RANK.get(v.get("verdict"), -1), gap if gap is not None else float("-inf"), -i)

    return max(enumerate(stages.items()), key=key)[1][0]


def get_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise KeyError(f"unknown strategy {name!r}; known: {', '.join(STRATEGIES)}") from None


def window_footprint(strategy: str, matcher) -> int:
    """The footprint (px) that neighboring windows must overlap by. ``scan`` refines inside the window, so it needs
    the refinement's full rectangle; ``smart`` refines on a box around each pooled candidate, so its windows only
    need to hold the coarse stage's disk (fewer windows)."""
    if strategy == "smart":
        return matcher.coarse.footprint_px()
    return matcher.footprint_px()


#: share of valid pixels below which ``scan`` skips a window (every run before phase 3; kept so that ``base`` + ``scan``
#: reproduces round 0)
SCAN_MIN_COVERAGE = 0.5


def window_min_coverage(strategy: dict, matcher, window_tiles: int) -> float:
    """The share of valid pixels below which a window is skipped. ``scan``: 0.5. ``smart`` (``window_filter`` "disk"):
    the smallest share at which the window can hold one coarse placement at all, i.e. the smallest disk times the
    circle stage's ``min_valid`` (placements with fewer valid pixels are rejected by the matcher anyway). So no
    window that could give a candidate is skipped; a 0.5 share lost fragments at the state border
    (``syn2_007``)."""
    if strategy["params"].get("window_filter") != "disk":
        return SCAN_MIN_COVERAGE
    c = matcher.coarse
    d = min(c.reference.shape[:2]) * min(c.scales)  # the smallest disk's diameter (z15 px)
    return c.min_valid * math.pi * (d / 2) ** 2 / (window_tiles * TILE_SIZE) ** 2


# -- smart ------------------------------------------------------------------------------------------------------------
COARSE_CSV = "coarse.csv"  # S1: the coarse candidates of every window (window = the scan window)
COARSE_DONE = "coarse_done.txt"  # S1: windows done ("x0,y0" per line), also those without a candidate
VERDICT_JSON = "verdict.json"  # S4


def _candidate_record(c: Candidate) -> ResultRecord:
    b = c.window
    lon, lat = b.pixel_to_lonlat(c.gx - b.x0 * TILE_SIZE, c.gy - b.y0 * TILE_SIZE)
    return ResultRecord(
        b.x0, b.y0, b.w, b.h, b.zoom, c.score, c.margin, lon, lat, c.angle, c.scale, c.level, mirrored=c.mirrored
    )


def _record_candidate(r: ResultRecord) -> Candidate:
    fx, fy = lonlat_to_tile(r.lon, r.lat, r.zoom)
    box = TileBox(r.x0, r.y0, r.w, r.h, r.zoom)
    return Candidate(r.score, fx * TILE_SIZE, fy * TILE_SIZE, r.angle, r.scale, r.level, r.margin, box, r.mirrored)


def candidate_pool(cands: list[Candidate], radius_px: float, n: int) -> list[Candidate]:
    """S2: the best ``n`` candidates of all windows, at least ``radius_px`` apart (overlapping windows report the same
    place); the margin is recomputed against the whole pool."""
    by_key = {(c.gx, c.gy, c.angle, c.scale, c.level, c.mirrored): c for c in cands}
    # an NMS peak carries the level as its 6th entry; the mirror flag rides along as its sign (levels are >= 1)
    peaks = [(c.score, c.gx, c.gy, c.angle, c.scale, -c.level if c.mirrored else c.level) for c in by_key.values()]
    out = []
    for m in non_max_suppression(peaks, radius_px, n):
        lv = m.extra["level"]
        c = by_key[(m.x, m.y, m.angle, m.scale, abs(lv), lv < 0)]
        out.append(replace(c, margin=m.margin))
    return out


def distinct(records: list[ResultRecord], radius_px: float) -> list[ResultRecord]:
    """Refined records best first, each at least ``radius_px`` (z15 px) from every better one."""
    out: list[tuple[ResultRecord, float, float]] = []
    for r in sorted(records, key=lambda r: -r.score):
        fx, fy = lonlat_to_tile(r.lon, r.lat, r.zoom)
        x, y = fx * TILE_SIZE, fy * TILE_SIZE
        if all((x - ox) ** 2 + (y - oy) ** 2 > radius_px**2 for _r, ox, oy in out):
            out.append((r, x, y))
    return [r for r, _x, _y in out]


def with_margins(records: list[ResultRecord], radius_px: float) -> list[ResultRecord]:
    """The refined records with margin = score - best refined score farther than ``radius_px`` away."""
    pos = []
    for r in records:
        fx, fy = lonlat_to_tile(r.lon, r.lat, r.zoom)
        pos.append((fx * TILE_SIZE, fy * TILE_SIZE))
    out = []
    for i, r in enumerate(records):
        x, y = pos[i]
        others = [o.score for j, o in enumerate(records) if (pos[j][0] - x) ** 2 + (pos[j][1] - y) ** 2 > radius_px**2]
        out.append(replace(r, margin=r.score - max(others) if others else r.margin))
    return out


def scale_at_edge(scale: float, scales: list[float] | tuple[float, ...] | None) -> bool | None:
    """Whether a match's scale lies within half a grid step of the ends of the searched scales: the true scale may
    then be outside the range. None without a grid."""
    if not scales or len(scales) < 2:
        return None
    s = sorted(scales)
    return bool(scale <= (s[0] + s[1]) / 2 or scale >= (s[-2] + s[-1]) / 2)


def verdict(
    records: list[ResultRecord], radius_px: float, params: dict, scales: list[float] | tuple[float, ...] | None = None
) -> dict:
    """S4: rank the refined candidates (``smart``: the pool; ``detailed``: one per window) and decide
    found / ambiguous / not found by the gap between the best two distinct places (calibrated: VERDICT_CALIBRATION).
    With ``verdict_shear_max`` (smart v4, detailed v4), "found" also needs the winner's ECC shear at most that; a
    winner above it is "ambiguous". Without ECC (shear unknown) only the gap decides."""
    shear_max = params.get("verdict_shear_max")
    rule = {
        "name": "gap" if shear_max is None else "gap+shear",
        "found": params["verdict_gap_found"],
        "ambiguous": params["verdict_gap_ambiguous"],
        "calibrated": VERDICT_CALIBRATION,
    }
    if shear_max is not None:
        rule |= {"shear_max": shear_max, "shear_calibrated": VERDICT_SHEAR_CALIBRATION}
    ranked = distinct(records, radius_px)
    if not ranked:
        return {
            "verdict": "not found",
            "reason": "no refined candidate",
            "n_distinct": 0,
            "rule": rule,
        }
    s = np.array([r.score for r in ranked])
    gap = float(s[0] - s[1]) if len(s) > 1 else math.inf
    rest = s[1:]
    z = float((s[0] - rest.mean()) / rest.std()) if len(rest) > 2 and rest.std() > 0 else math.nan
    if gap >= params["verdict_gap_found"]:
        v = "found"
    elif gap >= params["verdict_gap_ambiguous"]:
        v = "ambiguous"
    else:
        v = "not found"
    best = ranked[0]
    extra = {}
    if shear_max is not None and v == "found":
        if math.isnan(best.shear):
            extra["reason"] = "winner's shear unknown (no ECC): gap only"
        elif best.shear > shear_max:
            v = "ambiguous"
            extra["reason"] = f"gap reaches 'found', but the winner's shear {best.shear:.3f} > {shear_max}"
    return {
        "verdict": v,
        **extra,
        "rule": rule,
        "gap_1_2": round(gap, 5) if math.isfinite(gap) else None,
        "z": round(z, 2) if math.isfinite(z) else None,
        "n_distinct": len(ranked),
        "top_scores": [round(float(v), 5) for v in s[:10]],
        "last_score": round(float(s[-1]), 5),
        "best": {
            "lat": best.lat,
            "lon": best.lon,
            "score": best.score,
            "angle": best.angle,
            "scale": best.scale,
            "level": best.level,
            "shear": None if math.isnan(best.shear) else round(best.shear, 5),
            "mirrored": best.mirrored,
        },
        "scale_at_edge": scale_at_edge(best.scale, scales),
    }


def write_verdict(
    out_csv: Path, radius_px: float, params: dict, scales: list[float] | tuple[float, ...] | None = None
) -> dict:
    """S4 of a per-window strategy (``detailed``): the verdict over ``results.csv`` into ``verdict.json`` beside it."""
    v = verdict(read_csv_results(out_csv), radius_px, params, scales)
    (out_csv.parent / VERDICT_JSON).write_text(json.dumps(v, indent=2), encoding="utf-8")
    log.info("S4: %s (gap %s, z %s)", v["verdict"], v.get("gap_1_2"), v.get("z"))
    return v


def run_smart(
    job: SearchJob,
    windows: list[TileBox],
    out_csv: Path,
    params: dict,
    peak_radius_px: float,
    distinct_radius_px: float,
    workers: int = 1,
    scales: list[float] | tuple[float, ...] | None = None,
) -> dict:
    """The smart strategy (S1–S4) into the run directory of ``out_csv``: ``coarse.csv`` (S1), ``results.csv`` (S3,
    the refined pool; every record's window is the candidate's refinement box), ``verdict.json`` (S4). S1 resumes per
    window; S3 is rerun as a whole if it was interrupted (it takes about a minute). Returns the verdict record."""
    if not job.edgemap:
        raise ValueError("the smart strategy reads the precomputed edge map: give --edgemap")
    run_dir = out_csv.parent
    coarse_csv, done_path, verdict_path = run_dir / COARSE_CSV, run_dir / COARSE_DONE, run_dir / VERDICT_JSON
    if verdict_path.exists():
        log.info("Smart search already done: %s", verdict_path)
        return json.loads(verdict_path.read_text(encoding="utf-8"))

    # S1
    done = set()
    if done_path.exists():
        done = {tuple(int(v) for v in line.split(",")) for line in done_path.read_text().split()}
    todo = [w for w in windows if (w.x0, w.y0) not in done]
    log.info("S1: coarse stage in %d windows (%d already done)", len(todo), len(windows) - len(todo))
    progress.stage("S1", len(todo))
    t0 = time.time()
    n = 0
    with CsvResultWriter(coarse_csv) as w, open(done_path, "a", encoding="utf-8") as fd:
        s1 = partial(_coarse_work_block, params["coarse_per_window"])
        for box, cands in job_map_blocks(job, s1, todo, workers, window_block(len(todo), workers)):
            n += 1
            if cands is None:
                continue
            for c in cands:
                w.write(_candidate_record(c))
            w.flush()
            fd.write(f"{box.x0},{box.y0}\n")
            fd.flush()
            progress.step()
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                log.debug("S1 %d/%d windows, %.0f s, ETA %.1f min", n, len(todo), el, el / n * (len(todo) - n) / 60)
    t_s1 = time.time() - t0

    # S2
    cands = [_record_candidate(r) for r in read_csv_results(coarse_csv)]
    pool = candidate_pool(cands, peak_radius_px, params["pool"])
    log.info(
        "S2: %d coarse candidates -> pool of %d (scores %.3f .. %.3f)",
        len(cands),
        len(pool),
        pool[0].score if pool else math.nan,
        pool[-1].score if pool else math.nan,
    )

    # S3
    progress.stage("S3 refinement", len(pool))
    t1 = time.time()
    out_csv.unlink(missing_ok=True)  # an interrupted S3 is rerun as a whole
    refined = [rec for _c, rec in job_map(job, _refine_work, pool, workers) if rec is not None]
    refined = with_margins(refined, distinct_radius_px)
    with CsvResultWriter(out_csv) as w:
        for rec in sorted(refined, key=lambda r: -r.score):
            w.write(rec)
    t_s3 = time.time() - t1
    log.info("S3: %d candidates refined in %.0f s", len(refined), t_s3)

    # S4
    v = verdict(refined, distinct_radius_px, params, scales)
    v.update(
        {
            "n_windows": len(windows),
            "n_coarse": len(cands),
            "n_pool": len(pool),
            "pool_last_coarse": round(pool[-1].score, 5) if pool else None,
            "n_refined": len(refined),
            "s1_s": round(t_s1, 1),  # this session's S1 time (0 when S1 was already done)
            "s3_s": round(t_s3, 1),
        }
    )
    verdict_path.write_text(json.dumps(v, indent=2), encoding="utf-8")
    log.info("S4: %s (gap %s, z %s)", v["verdict"], v.get("gap_1_2"), v.get("z"))
    return v

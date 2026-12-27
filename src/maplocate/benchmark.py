"""Quick evaluation of a matcher against test cases with known locations.

A full scan of Bavaria takes hours, so matcher changes are evaluated by
comparing the score at the true location with scores of random windows
elsewhere (the "null" distribution). A good matcher puts the true window far
above every null window; the full scan rank is then expected to be ~1.
"""

from __future__ import annotations

import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geo import TileBox, lonlat_to_tile
from .matchers.spec import MatcherSpec
from .results import ResultRecord
from .search import SearchJob, match_window, plan_search_workers, run_search
from .tiles import DEFAULT_CACHE_DIR, TileStore


@dataclass(frozen=True)
class TestCase:
    name: str
    image: Path
    layer: str
    lat: float
    lon: float
    description: str = ""
    #: optional expected results per engine for the regression test: {engine: [score, angle, scale]}
    regression: dict = field(default_factory=dict)


def load_testcases(path: str | Path = "reference_images/testcases.toml") -> dict[str, TestCase]:
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return {
        name: TestCase(
            name=name,
            image=path.parent / d["image"],
            layer=d.get("layer", "by_dop"),
            lat=float(d["lat"]),
            lon=float(d["lon"]),
            description=d.get("description", ""),
            regression=d.get("regression", {}),
        )
        for name, d in data.items()
    }


@dataclass
class BenchmarkResult:
    case: str
    gt: ResultRecord | None
    gt_error_px: float
    null_scores: np.ndarray
    null_max_record: ResultRecord | None
    matcher_info: dict = field(default_factory=dict)  # Matcher.describe(): contrast and levels of the fragment

    @property
    def null_max(self) -> float:
        return float(self.null_scores.max()) if self.null_scores.size else float("nan")

    @property
    def rank(self) -> int | None:
        if self.gt is None:
            return None
        return 1 + int((self.null_scores > self.gt.score).sum())

    @property
    def z(self) -> float:
        if self.gt is None or self.null_scores.size < 2:
            return float("nan")
        return float((self.gt.score - self.null_scores.mean()) / self.null_scores.std())

    def summary(self) -> str:
        if self.gt is None:
            return f"{self.case}: no match at ground truth"
        s = self.null_scores
        return (
            f"{self.case}: GT score={self.gt.score:.3f} margin={self.gt.margin:.3f} "
            f"err={self.gt_error_px:.0f}px angle={self.gt.angle:.0f} scale={self.gt.scale:.2f} | "
            f"null n={s.size} max={self.null_max:.3f} p99={np.percentile(s, 99):.3f} "
            f"mean={s.mean():.3f} | rank={self.rank}/{s.size + 1} z={self.z:.1f} "
            f"gap={self.gt.score - self.null_max:+.3f}" + self._contrast_note()
        )

    def _contrast_note(self) -> str:
        i = self.matcher_info
        if "contrast_p90" not in i:
            return ""
        levels = ",".join(f"{v:g}" for v in i["contrast_levels"])
        return f" | contrast={i['contrast_p90']:.0f} levels={levels} GT level={self.gt.level:g}"


def random_windows(
    area: TileBox, window_tiles: int, n: int, exclude: tuple[float, float] | None, store: TileStore, seed: int = 0
) -> list[TileBox]:
    """``n`` random windows inside ``area`` whose tiles are cached, away from ``exclude`` (tile coords)."""
    rng = random.Random(seed)
    out: list[TileBox] = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        x = rng.randint(area.x0, area.x1 - window_tiles)
        y = rng.randint(area.y0, area.y1 - window_tiles)
        if (
            exclude
            and abs(x + window_tiles / 2 - exclude[0]) < 2 * window_tiles
            and abs(y + window_tiles / 2 - exclude[1]) < 2 * window_tiles
        ):
            continue
        # require all four corner tiles + center to be present (cheap coverage check)
        b = TileBox(x, y, window_tiles, window_tiles, area.zoom)
        probes = [
            (b.x0, b.y0),
            (b.x1 - 1, b.y0),
            (b.x0, b.y1 - 1),
            (b.x1 - 1, b.y1 - 1),
            (x + window_tiles // 2, y + window_tiles // 2),
        ]
        if all(store.get_path(px, py, area.zoom, download=False) for px, py in probes):
            out.append(b)
    return out


def run_benchmark(
    case: TestCase,
    spec: MatcherSpec,
    zoom: int = 15,
    window_tiles: int = 7,
    n_null: int = 100,
    null_area: TileBox | None = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
    workers: int | None = 1,
    seed: int = 0,
    edgemap: str | None = None,
    gpu: bool = False,
) -> BenchmarkResult:
    """GT window against ``n_null`` random cached windows; with ``edgemap`` (directory), all windows are read from the
    precomputed edge map instead of the tiles (the random windows are the same). ``workers`` None: chosen by cores
    and memory (``search.plan_search_workers``)."""
    from .calibration import calibrate_spec

    gt_box = TileBox.centered_on(case.lon, case.lat, zoom, window_tiles)
    if null_area is None:
        from .geo import BAVARIA_BBOX

        null_area = TileBox.from_lonlat_bbox(BAVARIA_BBOX, zoom)
    store_nodl = TileStore(case.layer, cache_dir, download=False)
    windows = random_windows(
        null_area, window_tiles, n_null, lonlat_to_tile(case.lon, case.lat, zoom), store_nodl, seed
    )
    # hybrid v6: the coarse scores calibrated per scale on the random windows (calibration.py)
    spec, calibration = calibrate_spec(spec, case.layer, cache_dir, edgemap, windows)
    matcher = spec.build()
    if edgemap is not None:
        from .edgemap import EdgeMapStore

        gt = match_window(None, matcher, gt_box, edgemap=EdgeMapStore(edgemap))
    else:
        gt = match_window(TileStore(case.layer, cache_dir, download=True), matcher, gt_box)
    err = gt.distance_px(case.lon, case.lat) if gt else float("nan")

    recs: list[ResultRecord] = []
    job = SearchJob(case.layer, cache_dir, False, spec, edgemap=edgemap, gpu=gpu and edgemap is not None)
    # planned after the GT window: the available memory then includes this process's matcher
    plan = plan_search_workers(workers, matcher, window_tiles, edgemap is not None, "OpenCL" if job.gpu else None)
    run_search(job, windows, recs.append, workers=plan.n, progress_every=25)
    scores = np.array([r.score for r in recs])
    top = max(recs, key=lambda r: r.score) if recs else None
    info = matcher.describe() | ({"scale_calibration": calibration} if calibration else {})
    return BenchmarkResult(case.name, gt, err, scores, top, info)

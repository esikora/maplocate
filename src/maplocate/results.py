"""Search result records: CSV I/O and ground-truth ranking."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .geo import TILE_SIZE, lonlat_to_tile


@dataclass
class ResultRecord:
    """Best match inside one search window (window = tile box with top-left x0/y0)."""

    x0: int
    y0: int
    w: int
    h: int
    zoom: int
    score: float
    margin: float = 0.0
    lon: float = math.nan  # position of the reference center
    lat: float = math.nan
    angle: float = 0.0
    scale: float = 1.0
    level: float = 1.0  # fragment contrast level of the match; 1 in older CSVs
    shear: float = math.nan  # ECC shear of the match; nan without ECC and in older CSVs
    mirrored: bool = False  # the match is of the mirrored fragment (engine option ``mirror``); False in older CSVs

    def contains(self, lon: float, lat: float) -> bool:
        fx, fy = lonlat_to_tile(lon, lat, self.zoom)
        return self.x0 <= fx < self.x0 + self.w and self.y0 <= fy < self.y0 + self.h

    def distance_px(self, lon: float, lat: float) -> float:
        """Distance (pixels at ``zoom``) between the matched position and lon/lat."""
        if math.isnan(self.lon):
            return math.inf
        ax, ay = lonlat_to_tile(self.lon, self.lat, self.zoom)
        bx, by = lonlat_to_tile(lon, lat, self.zoom)
        return math.hypot(ax - bx, ay - by) * TILE_SIZE


_FIELDS = [f.name for f in fields(ResultRecord)]


class CsvResultWriter:
    """Appends records to a CSV file (header written once). Flushes every ``flush_every`` records."""

    def __init__(self, path: str | Path, flush_every: int = 50):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        if not new:  # resume: the columns must match, or appended rows would shift
            with open(self.path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != _FIELDS:
                raise ValueError(f"{self.path} has columns {header}, this version writes {_FIELDS}; use a new --out")
        self._f = open(self.path, "a", newline="", encoding="utf-8")  # noqa: SIM115 - closed in close()
        self._w = csv.DictWriter(self._f, fieldnames=_FIELDS)
        if new:
            self._w.writeheader()
        self._n = 0
        self.flush_every = flush_every

    def write(self, rec: ResultRecord) -> None:
        self._w.writerow(asdict(rec))
        self._n += 1
        if self._n % self.flush_every == 0:
            self._f.flush()

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> CsvResultWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _parse(k: str, v: str):
    if k in ("x0", "y0", "w", "h", "zoom"):
        return int(v)
    if k == "mirrored":
        return v == "True"
    return float(v)


def read_csv_results(path: str | Path) -> list[ResultRecord]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(ResultRecord(**{k: _parse(k, v) for k, v in row.items() if k in _FIELDS}))
    return out


def best_per_window(records: Iterable[ResultRecord]) -> list[ResultRecord]:
    best: dict[tuple[int, int, int], ResultRecord] = {}
    for r in records:
        k = (r.x0, r.y0, r.zoom)
        if k not in best or r.score > best[k].score:
            best[k] = r
    return list(best.values())


@dataclass
class GroundTruthRank:
    rank: int | None  # 1-based rank of the best window containing the ground truth (None: not scanned)
    n_windows: int
    score: float | None
    top_score: float
    record: ResultRecord | None


def rank_ground_truth(records: Iterable[ResultRecord], lon: float, lat: float) -> GroundTruthRank:
    """Rank of the best-scoring window that contains lon/lat among all windows."""
    recs = best_per_window(records)
    if not recs:
        return GroundTruthRank(None, 0, None, math.nan, None)
    top = max(r.score for r in recs)
    hits = [r for r in recs if r.contains(lon, lat)]
    if not hits:
        return GroundTruthRank(None, len(recs), None, top, None)
    gt = max(hits, key=lambda r: r.score)
    rank = 1 + sum(1 for r in recs if r.score > gt.score)
    return GroundTruthRank(rank, len(recs), gt.score, top, gt)

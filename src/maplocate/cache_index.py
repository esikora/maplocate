"""Persistent index of the tile cache.

One SQLite database ``<cache_dir>/_index.sqlite`` holds one row per known tile with its status
(``present`` / ``empty`` / ``error``; tiles without a row are ``unknown``). It is built and synced
with ``os.scandir``, one zoom folder at a time (never a recursive walk of the cache), and kept up to
date incrementally by :class:`~maplocate.tiles.TileStore`. Status queries then need no file system
access at all.

The tile files stay the source of truth; ``_empty.txt`` stays readable and is still written.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geo

log = logging.getLogger(__name__)

INDEX_NAME = "_index.sqlite"
EMPTY_LIST_NAME = "_empty.txt"  # same as tiles.EMPTY_LIST_NAME (kept here to avoid an import cycle)
TILE_RE = re.compile(r"^(\d+)_(\d+)\.(jpg|png|dat)$")
BLACK_MAX = 20  # a pixel is "black" (outside the provider's coverage) if its max channel is <= this
PARTIAL_MIN_BLACK = 0.02  # present tiles with more black than this count as partial border tiles
DEFAULT_RATE = 3.0  # tiles/s for download estimates; placeholder until download management (step 4)

# relation of a tile to a region
OUTSIDE, RING, INSIDE = 0, 1, 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tiles (
    layer TEXT NOT NULL,
    zoom INTEGER NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    status TEXT NOT NULL,          -- present | empty | error
    ext TEXT,                      -- present: file extension
    bytes INTEGER,                 -- present: file size
    mtime REAL,                    -- present: file mtime
    black REAL,                    -- present: share of near-black pixels (NULL = not decoded yet)
    corrupt INTEGER,               -- present: 1 if decoding failed, 0 if it worked, NULL = not checked
    resp_bytes INTEGER,            -- empty: size of the server's blank response (NULL if from _empty.txt)
    resp_sha256 TEXT,              -- empty: hash of that response
    err TEXT,                      -- error: HTTP status or exception class and message
    err_kind TEXT,                 -- error: permanent (not retried automatically) | transient
    attempts INTEGER,              -- error: number of failed requests so far
    updated REAL NOT NULL,         -- time of the last change of this row
    PRIMARY KEY (layer, zoom, x, y)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS scans (
    layer TEXT NOT NULL,
    zoom INTEGER NOT NULL,
    scanned REAL NOT NULL,
    seconds REAL NOT NULL,
    n_files INTEGER NOT NULL,
    PRIMARY KEY (layer, zoom)
);
CREATE TABLE IF NOT EXISTS region_masks (
    key TEXT NOT NULL,             -- region name + geometry hash
    zoom INTEGER NOT NULL,
    x0 INTEGER NOT NULL,
    y0 INTEGER NOT NULL,
    w INTEGER NOT NULL,
    h INTEGER NOT NULL,
    rel BLOB NOT NULL,             -- uint8 (h, w): 0 outside, 1 ring, 2 inside
    PRIMARY KEY (key, zoom)
);
"""


# -- region relation ------------------------------------------------------------------------


def decode_tile(data: bytes | Path) -> tuple[float | None, int]:
    """(black fraction, corrupt flag) of a tile image: the share of pixels whose max channel is <= BLACK_MAX."""
    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(data) if isinstance(data, bytes) else data) as img:
            arr = np.asarray(img.convert("RGB"))
        return float((arr.max(axis=2) <= BLACK_MAX).mean()), 0
    except Exception:
        return None, 1


@dataclass
class RegionMask:
    """Relation of every tile in a tile rectangle to a region: OUTSIDE, RING or INSIDE."""

    zoom: int
    x0: int
    y0: int
    rel: np.ndarray  # uint8 (h, w)

    @property
    def needed(self) -> np.ndarray:
        return self.rel != OUTSIDE

    def lookup(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Relation of tiles (x, y); OUTSIDE for tiles beyond the rectangle."""
        h, w = self.rel.shape
        ix, iy = xs - self.x0, ys - self.y0
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.zeros(len(xs), np.uint8)
        out[ok] = self.rel[iy[ok], ix[ok]]
        return out


def region_key(region: geo.Region) -> str:
    return f"{region.name}:{hashlib.sha256(region.geometry.wkb).hexdigest()[:16]}"


def compute_region_mask(region: geo.Region, zoom: int) -> RegionMask:
    """INSIDE: at least one tile corner in the polygon; RING: no corner inside, but a neighbor
    (8-neighborhood) is INSIDE; OUTSIDE otherwise (§4)."""
    import shapely

    box = geo.TileBox.from_lonlat_bbox(region.bbox, zoom)
    x0, y0, w, h = box.x0 - 2, box.y0 - 2, box.w + 4, box.h + 4
    n = 2**zoom
    cx = np.arange(x0, x0 + w + 1, dtype=np.float64)
    cy = np.arange(y0, y0 + h + 1, dtype=np.float64)
    lon = cx / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * cy / n))))
    lon_g, lat_g = np.meshgrid(lon, lat)
    corner_in = shapely.contains_xy(region.geometry, lon_g, lat_g)  # (h+1, w+1)
    corners = corner_in[:-1, :-1].astype(np.uint8) + corner_in[:-1, 1:] + corner_in[1:, :-1] + corner_in[1:, 1:]
    inside = corners > 0
    grown = inside.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(inside, dy, axis=0), dx, axis=1)
    rel = np.where(inside, INSIDE, np.where(grown, RING, OUTSIDE)).astype(np.uint8)
    return RegionMask(zoom, x0, y0, rel)


# -- the index ------------------------------------------------------------------------------


@dataclass
class SyncResult:
    """Differences between a zoom folder and the index (and what a sync changed)."""

    layer: str
    zoom: int
    n_files: int = 0
    n_empty_listed: int = 0
    added: int = 0  # tiles on disk (or in _empty.txt) without a matching row
    changed: int = 0  # rows whose status, size or mtime differ from the disk
    removed: int = 0  # present rows whose file is gone
    skipped: list[str] = field(default_factory=list)  # unexpected file names
    seconds: float = 0.0
    applied: bool = False

    @property
    def in_sync(self) -> bool:
        return not (self.added or self.changed or self.removed)


class CacheIndex:
    """SQLite index of one tile cache directory. Safe to use from several threads and processes."""

    def __init__(self, cache_dir: str | Path, create: bool = True):
        self.cache_dir = Path(cache_dir)
        self.path = self.cache_dir / INDEX_NAME
        if not create and not self.path.exists():
            raise FileNotFoundError(self.path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, timeout=60.0, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(tiles)")}
        if "err_kind" not in cols:  # index created before 2026-11-09 (step 4)
            self._db.execute("ALTER TABLE tiles ADD COLUMN err_kind TEXT")
        self._db.commit()

    @classmethod
    def open_if_exists(cls, cache_dir: str | Path) -> CacheIndex | None:
        return cls(cache_dir) if (Path(cache_dir) / INDEX_NAME).exists() else None

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> CacheIndex:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- incremental updates (TileStore) ----------------------------------------------------
    def _upsert(self, row: dict) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._lock:
            self._db.execute(f"INSERT OR REPLACE INTO tiles ({cols}) VALUES ({marks})", tuple(row.values()))
            self._db.commit()

    def record_present(
        self, layer: str, zoom: int, x: int, y: int, path: Path, decoded: tuple[float | None, int] | None = None
    ) -> None:
        """A tile file was written. ``decoded`` = (black fraction, corrupt flag) if already known, e.g. at download."""
        st = path.stat()
        extra = {"black": decoded[0], "corrupt": decoded[1]} if decoded is not None else {}
        self._upsert(
            {
                **extra,
                "layer": layer,
                "zoom": zoom,
                "x": x,
                "y": y,
                "status": "present",
                "ext": path.suffix.lstrip("."),
                "bytes": st.st_size,
                "mtime": st.st_mtime,
                "updated": time.time(),
            }
        )

    def record_empty(self, layer: str, zoom: int, x: int, y: int, content: bytes | None = None) -> None:
        self._upsert(
            {
                "layer": layer,
                "zoom": zoom,
                "x": x,
                "y": y,
                "status": "empty",
                "resp_bytes": len(content) if content is not None else None,
                "resp_sha256": hashlib.sha256(content).hexdigest() if content is not None else None,
                "updated": time.time(),
            }
        )

    def record_error(
        self, layer: str, zoom: int, x: int, y: int, err: str, attempts: int, kind: str = "transient"
    ) -> None:
        with self._lock:
            row = self._db.execute(
                "SELECT status, attempts FROM tiles WHERE layer=? AND zoom=? AND x=? AND y=?", (layer, zoom, x, y)
            ).fetchone()
        if row and row[0] in ("present", "empty"):
            return  # never downgrade a known tile because of a later failed request
        total = attempts + ((row[1] or 0) if row else 0)
        self._upsert(
            {
                "layer": layer,
                "zoom": zoom,
                "x": x,
                "y": y,
                "status": "error",
                "err": err[:500],
                "err_kind": kind,
                "attempts": total,
                "updated": time.time(),
            }
        )

    def permanent_errors(self, layer: str, zoom: int) -> set[tuple[int, int]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT x, y FROM tiles WHERE layer=? AND zoom=? AND status='error' AND err_kind='permanent'",
                (layer, zoom),
            ).fetchall()
        return {(x, y) for x, y in rows}

    def record_removed(self, layer: str, zoom: int, x: int, y: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM tiles WHERE layer=? AND zoom=? AND x=? AND y=?", (layer, zoom, x, y))
            self._db.commit()

    def set_decoded(self, layer: str, zoom: int, results: list[tuple[int, int, float | None, int]]) -> None:
        """Store black fraction and corrupt flag for decoded tiles: ``(x, y, black, corrupt)``."""
        with self._lock:
            self._db.executemany(
                "UPDATE tiles SET black=?, corrupt=? WHERE layer=? AND zoom=? AND x=? AND y=?",
                [(b, c, layer, zoom, x, y) for x, y, b, c in results],
            )
            self._db.commit()

    # -- sync with the file system ----------------------------------------------------------
    def layers_and_zooms_on_disk(self) -> list[tuple[str, int]]:
        """(layer, zoom) folders in the cache: two ``os.scandir`` levels, no recursion into the tiles."""
        out = []
        if not self.cache_dir.is_dir():
            return out
        with os.scandir(self.cache_dir) as layers:
            for le in layers:
                if not le.is_dir() or le.name.startswith(("_", ".")) or le.name == "edgemaps":
                    continue
                with os.scandir(le.path) as zooms:
                    out += [(le.name, int(ze.name)) for ze in zooms if ze.is_dir() and ze.name.isdigit()]
        return sorted(out)

    def sync(self, layer: str, zoom: int, apply: bool = True) -> SyncResult:
        """Compare ``<cache>/<layer>/<zoom>/`` with the index; with ``apply`` update the index.

        Uses one ``os.scandir`` of the zoom folder (size and mtime come from the directory listing on
        Windows). Decode results (black fraction, corrupt flag) are kept for unchanged files. Error rows
        are kept unless the tile is now present or listed as empty."""
        t0 = time.perf_counter()
        res = SyncResult(layer, zoom)
        d = self.cache_dir / layer / str(zoom)
        disk: dict[tuple[int, int], tuple[str, int, float]] = {}
        listed: set[tuple[int, int]] = set()
        if d.is_dir():
            with os.scandir(d) as it:
                for e in it:
                    m = TILE_RE.match(e.name)
                    if m:
                        st = e.stat()
                        disk[(int(m[1]), int(m[2]))] = (m[3], st.st_size, st.st_mtime)
                    elif e.name == EMPTY_LIST_NAME:
                        for tok in Path(e.path).read_text().split():
                            x, _, y = tok.partition("_")
                            if x.isdigit() and y.isdigit():
                                listed.add((int(x), int(y)))
                    elif not e.name.startswith("_"):
                        res.skipped.append(e.name)
        res.n_files, res.n_empty_listed = len(disk), len(listed)
        with self._lock:
            rows = self._db.execute(
                "SELECT x, y, status, bytes, mtime FROM tiles WHERE layer=? AND zoom=?", (layer, zoom)
            ).fetchall()
        known = {(x, y): (s, b, m) for x, y, s, b, m in rows}
        now = time.time()
        upserts, empties, deletes = [], [], []
        for (x, y), (ext, size, mtime) in disk.items():
            k = known.get((x, y))
            if k is None or k[0] != "present":
                res.added += k is None
                res.changed += k is not None
                upserts.append((layer, zoom, x, y, ext, size, mtime, now))
            elif k[1] != size or abs((k[2] or 0) - mtime) > 1e-3:
                res.changed += 1
                upserts.append((layer, zoom, x, y, ext, size, mtime, now))
        for x, y in listed - disk.keys():
            k = known.get((x, y))
            if k is None or k[0] != "empty":
                res.added += k is None
                res.changed += k is not None
                empties.append((layer, zoom, x, y, now))
        for (x, y), (status, _, _) in known.items():
            if status == "present" and (x, y) not in disk:
                res.removed += 1
                deletes.append((layer, zoom, x, y))
        res.seconds = time.perf_counter() - t0
        if apply:
            with self._lock:
                # a changed or new file resets the decode results
                self._db.executemany(
                    "INSERT OR REPLACE INTO tiles (layer, zoom, x, y, status, ext, bytes, mtime, updated) "
                    "VALUES (?, ?, ?, ?, 'present', ?, ?, ?, ?)",
                    upserts,
                )
                self._db.executemany(
                    "INSERT OR REPLACE INTO tiles (layer, zoom, x, y, status, updated) VALUES (?, ?, ?, ?, 'empty', ?)",
                    empties,
                )
                self._db.executemany("DELETE FROM tiles WHERE layer=? AND zoom=? AND x=? AND y=?", deletes)
                self._db.execute(
                    "INSERT OR REPLACE INTO scans (layer, zoom, scanned, seconds, n_files) VALUES (?, ?, ?, ?, ?)",
                    (layer, zoom, now, res.seconds, res.n_files),
                )
                self._db.commit()
            res.applied = True
        return res

    def is_scanned(self, layer: str, zoom: int) -> bool:
        with self._lock:
            return (
                self._db.execute("SELECT 1 FROM scans WHERE layer=? AND zoom=?", (layer, zoom)).fetchone() is not None
            )

    def ensure_scanned(self, layer: str, zoom: int) -> SyncResult | None:
        """Build the index of a zoom folder on first use (the initial build, §2.2)."""
        if self.is_scanned(layer, zoom):
            return None
        log.info("Indexing %s z%d (first use) ...", layer, zoom)
        return self.sync(layer, zoom)

    # -- decode check -----------------------------------------------------------------------
    def decode_check(
        self, layer: str, zoom: int, only_unchecked: bool = False, progress_every: int = 5000
    ) -> tuple[int, int]:
        """Decode every present tile: store the black fraction and the corrupt flag. Returns (n, n_corrupt).

        Reads every tile file, so on the HDD this takes ≈ 10 ms per tile (≈ 20 min for 110k tiles)."""
        q = "SELECT x, y, ext FROM tiles WHERE layer=? AND zoom=? AND status='present'"
        if only_unchecked:
            q += " AND corrupt IS NULL"
        with self._lock:
            rows = self._db.execute(q, (layer, zoom)).fetchall()
        d = self.cache_dir / layer / str(zoom)
        batch: list[tuple[int, int, float | None, int]] = []
        n_bad = 0
        for i, (x, y, ext) in enumerate(rows, 1):
            black, bad = decode_tile(d / f"{x}_{y}.{ext}")
            batch.append((x, y, black, bad))
            n_bad += bad
            if len(batch) >= 1000:
                self.set_decoded(layer, zoom, batch)
                batch = []
            if progress_every and i % progress_every == 0:
                log.info("%s z%d: decoded %d / %d tiles (%d corrupt)", layer, zoom, i, len(rows), n_bad)
        if batch:
            self.set_decoded(layer, zoom, batch)
        return len(rows), n_bad

    # -- queries ----------------------------------------------------------------------------
    def indexed(self) -> list[tuple[str, int, float, float, int]]:
        """(layer, zoom, scanned time, scan seconds, files) of every indexed zoom folder."""
        with self._lock:
            return self._db.execute(
                "SELECT layer, zoom, scanned, seconds, n_files FROM scans ORDER BY layer, zoom"
            ).fetchall()

    def tiles(self, layer: str, zoom: int) -> dict[str, np.ndarray]:
        """Arrays x, y, status (str), bytes, black (nan = unknown), corrupt (-1 = unchecked)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT x, y, status, COALESCE(bytes, 0), black, COALESCE(corrupt, -1) FROM tiles "
                "WHERE layer=? AND zoom=?",
                (layer, zoom),
            ).fetchall()
        if not rows:
            z = np.zeros(0, np.int64)
            return {"x": z, "y": z, "status": np.zeros(0, "U7"), "bytes": z, "black": np.zeros(0), "corrupt": z}
        x, y, s, b, bl, c = zip(*rows, strict=True)
        return {
            "x": np.array(x, np.int64),
            "y": np.array(y, np.int64),
            "status": np.array(s, "U7"),
            "bytes": np.array(b, np.int64),
            "black": np.array([np.nan if v is None else v for v in bl]),
            "corrupt": np.array(c, np.int64),
        }

    def region_mask(self, region: geo.Region, zoom: int) -> RegionMask:
        """The region relation of all tiles at ``zoom``, computed once and stored in the index.

        Tile rows never depend on a region, so a new boundary file needs no re-sync: its masks are computed on
        first use (seconds), and they replace stored masks of the same region name with another geometry."""
        key = region_key(region)
        with self._lock:
            cur = self._db.execute(
                "DELETE FROM region_masks WHERE zoom=? AND substr(key, 1, length(?))=? AND key<>?",
                (zoom, region.name + ":", region.name + ":", key),
            )
            if cur.rowcount:
                self._db.commit()
            row = self._db.execute(
                "SELECT x0, y0, w, h, rel FROM region_masks WHERE key=? AND zoom=?", (key, zoom)
            ).fetchone()
        if row:
            x0, y0, w, h, blob = row
            return RegionMask(zoom, x0, y0, np.frombuffer(blob, np.uint8).reshape(h, w).copy())
        m = compute_region_mask(region, zoom)
        h, w = m.rel.shape
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO region_masks (key, zoom, x0, y0, w, h, rel) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (key, zoom, m.x0, m.y0, w, h, m.rel.tobytes()),
            )
            self._db.commit()
        return m


# -- status summaries -----------------------------------------------------------------------


@dataclass
class ZoomStatus:
    """Counts of one layer/zoom, overall and (with a region) for the needed tiles."""

    layer: str
    zoom: int
    counts: Counter  # status -> tiles (all indexed tiles)
    bytes_present: int
    n_partial: int | None  # present tiles with black > PARTIAL_MIN_BLACK; None if none decoded
    n_decoded: int
    n_corrupt: int
    by_relation: dict[str, Counter] | None = None  # 'inside' / 'ring' -> status -> tiles (+ 'missing')
    needed: dict[str, int] | None = None  # 'inside' / 'ring' -> number of needed tiles
    outside_present: int = 0

    @property
    def mean_bytes(self) -> float:
        n = self.counts.get("present", 0)
        return self.bytes_present / n if n else 0.0

    def missing(self) -> int:
        if not self.by_relation:
            return 0
        return sum(c.get("missing", 0) for c in self.by_relation.values())

    def complete_fraction(self) -> float | None:
        """Share of the needed tiles that are present or known empty."""
        if not self.needed:
            return None
        n = sum(self.needed.values())
        return (n - self.missing()) / n if n else None


def zoom_status(index: CacheIndex, layer: str, zoom: int, region: geo.Region | None = None) -> ZoomStatus:
    t = index.tiles(layer, zoom)
    present = t["status"] == "present"
    decoded = present & ~np.isnan(t["black"])
    st = ZoomStatus(
        layer,
        zoom,
        Counter(t["status"].tolist()),
        int(t["bytes"][present].sum()),
        int((t["black"][decoded] > PARTIAL_MIN_BLACK).sum()) if decoded.any() else None,
        int(decoded.sum()),
        int((t["corrupt"] == 1).sum()),
    )
    if region is not None:
        mask = index.region_mask(region, zoom)
        rel = mask.lookup(t["x"], t["y"])
        st.by_relation, st.needed = {}, {}
        for name, code in (("inside", INSIDE), ("ring", RING)):
            n_needed = int((mask.rel == code).sum())
            c = Counter(t["status"][rel == code].tolist())
            c["missing"] = n_needed - sum(c.values())
            st.by_relation[name], st.needed[name] = c, n_needed
        st.outside_present = int((present & (rel == OUTSIDE)).sum())
    return st


def drive_info(path: Path) -> str:
    """Free space and drive type of the drive holding ``path``."""
    path = path.resolve()
    try:
        free = shutil.disk_usage(path).free
    except OSError:
        return "drive: unknown"
    kind = ""
    if sys.platform == "win32":
        import ctypes

        names = {2: "removable", 3: "local", 4: "network", 5: "cd-rom", 6: "ram disk"}
        kind = names.get(ctypes.windll.kernel32.GetDriveTypeW(path.anchor), "unknown")
        kind = f", {kind}"
    return f"drive {path.anchor or '/'}{kind}, {free / 1e9:.1f} GB free"


def fmt_bytes(n: float) -> str:
    for unit, f in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= f:
            return f"{n / f:.2f} {unit}" if unit == "GB" else f"{n / f:.1f} {unit}"
    return f"{n:.0f} B"


def fmt_duration(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def format_overview(index: CacheIndex, region: geo.Region | None = None) -> list[str]:
    """One line per indexed layer/zoom, with totals and the drive (§2.5)."""
    head = f"{'layer':<15}{'zoom':>5}{'present':>10}{'partial':>9}{'empty':>9}{'error':>7}{'on disk':>11}{'mean':>9}"
    if region is not None:
        head += f"{'missing':>10}{'complete':>10}"
    lines = [head, "-" * len(head)]
    tot_n = tot_b = 0
    for layer, zoom, *_ in index.indexed():
        s = zoom_status(index, layer, zoom, region)
        part = "?" if s.n_partial is None else f"{s.n_partial}"
        line = (
            f"{layer:<15}{zoom:>5}{s.counts.get('present', 0):>10}{part:>9}{s.counts.get('empty', 0):>9}"
            f"{s.counts.get('error', 0):>7}{fmt_bytes(s.bytes_present):>11}{fmt_bytes(s.mean_bytes):>9}"
        )
        if region is not None:
            cf = s.complete_fraction()
            line += f"{s.missing():>10}{'' if cf is None else f'{cf:.1%}':>10}"
        lines.append(line)
        tot_n += s.counts.get("present", 0)
        tot_b += s.bytes_present
    lines.append("-" * len(head))
    lines.append(f"{'total':<20}{tot_n:>10}{'':>25}{fmt_bytes(tot_b):>11}")
    return lines


def format_detail(s: ZoomStatus, rate: float = DEFAULT_RATE, region_name: str = "") -> list[str]:
    """Status of one layer/zoom against a region (§2.4)."""
    L = [f"{s.layer} z{s.zoom}"]
    c = s.counts
    L.append(
        f"  indexed: {c.get('present', 0)} present, {c.get('empty', 0)} empty, {c.get('error', 0)} error; "
        f"{fmt_bytes(s.bytes_present)} on disk, mean {fmt_bytes(s.mean_bytes)} per tile"
    )
    if s.n_decoded:
        L.append(
            f"  decoded: {s.n_decoded} tiles, {s.n_partial} partial (> {PARTIAL_MIN_BLACK:.0%} black), "
            f"{s.n_corrupt} corrupt"
        )
    else:
        L.append("  decoded: none yet (partial / corrupt unknown; run 'maplocate cache verify --decode')")
    if s.by_relation is None:
        return L
    L.append(f"  region {region_name}: needed = inside + ring")
    L.append(f"    {'':<8}{'needed':>9}{'present':>9}{'empty':>8}{'error':>7}{'missing':>9}{'complete':>10}")
    for name in ("inside", "ring"):
        r, n = s.by_relation[name], s.needed[name]
        done = (n - r["missing"]) / n if n else 1.0
        L.append(
            f"    {name:<8}{n:>9}{r.get('present', 0):>9}{r.get('empty', 0):>8}{r.get('error', 0):>7}"
            f"{r['missing']:>9}{done:>10.1%}"
        )
    if s.outside_present:
        L.append(f"    present outside the region: {s.outside_present}")
    miss = s.missing()
    projected = s.bytes_present + miss * s.mean_bytes
    L.append(
        f"  complete size: ~ {fmt_bytes(projected)}; missing {miss} tiles ~ {fmt_bytes(miss * s.mean_bytes)}, "
        f"~ {fmt_duration(miss / rate) if rate > 0 else '?'} at {rate:g} tiles/s "
        "(upper bound: tiles outside the coverage come back as small blank images)"
    )
    return L


# -- coverage map ---------------------------------------------------------------------------

MAP_COLORS = {  # BGR
    "outside": (255, 255, 255),
    "missing": (40, 40, 40),
    "present": (80, 170, 60),
    "partial": (40, 200, 230),
    "empty": (190, 190, 190),
    "error": (40, 40, 220),
    "corrupt": (200, 40, 200),
}


def coverage_image(index: CacheIndex, layer: str, zoom: int, region: geo.Region | None) -> np.ndarray:
    """One pixel per tile (BGR): present, partial, empty, error, corrupt, missing (needed), outside (§2.6)."""
    t = index.tiles(layer, zoom)
    if region is not None:
        mask = index.region_mask(region, zoom)
        x0, y0 = mask.x0, mask.y0
        h, w = mask.rel.shape
    elif len(t["x"]):
        x0, y0 = int(t["x"].min()), int(t["y"].min())
        w, h = int(t["x"].max()) - x0 + 1, int(t["y"].max()) - y0 + 1
        mask = None
    else:
        return np.full((1, 1, 3), 255, np.uint8)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = MAP_COLORS["outside"]
    if mask is not None:
        img[mask.needed] = MAP_COLORS["missing"]
    ix, iy = t["x"] - x0, t["y"] - y0
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    status = t["status"].astype(object)
    partial = (status == "present") & (t["black"] > PARTIAL_MIN_BLACK)
    status[partial] = "partial"
    status[t["corrupt"] == 1] = "corrupt"
    for name, color in MAP_COLORS.items():
        sel = ok & (status == name)
        img[iy[sel], ix[sel]] = color
    return img

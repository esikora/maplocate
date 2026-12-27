"""Precomputed edge map: the map side of the representation, computed once per block
instead of once per search window.

Phase 3, step 1 (2026-11-12): the block representation, the window source that the matcher reads
(:meth:`~maplocate.matchers.template.CoarseToFineMatcher.match_source`), the block-wise builder and the memmap store.

Layout of an edge-map directory (one per layer, zoom and edge-parameter set, ``EDGEMAP_NAME``)::

    edges_0.125.npy  valid_0.125.npy  edges_0.25.npy  valid_0.25.npy   uint8 memmaps, pixel (0, 0) = tile (x0, y0)
    meta.json                                                          parameters, extent, tool version
    blocks_done.txt                                                    finished blocks "bx,by" (resume)
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import runlog
from .geo import TILE_SIZE, TileBox
from .preprocess import edges, resize, to_gray
from .tiles import TileStore, build_mosaic, fill_invalid, pixel_validity

log = logging.getLogger(__name__)

REP_SCALE = 0.5  # Canny runs here (preprocess.edges, matchers.template.represent)
LEVELS = (0.125, 0.25)  # stored work scales: coarse stage, refinement
CANNY = (30, 90)
BLUR = 2.0
BLOCK = 16  # tiles per block side
MARGIN = 1  # tiles of context around a block (Canny hysteresis, blurs)
FORMAT = 1  # layout version of the directory
EDGEMAP_NAME = "{layer}_z{zoom}_edges_r{rep:g}_c{lo}-{hi}_b{blur:g}_pv1"


def represent_block(
    image: np.ndarray, valid: np.ndarray, levels: tuple[float, ...] = LEVELS, rep_scale: float = REP_SCALE
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Edge representation of a mosaic block, as ``CoarseToFineMatcher(pixel_validity=True)`` computes it per window:
    pixel validity, smooth fill of invalid pixels, gray, Canny at ``rep_scale``, resampled to each level. Returns
    ``{level: (edges uint8, valid uint8 0/1)}``; the edge values (0..255 floats) are rounded to uint8."""
    gray = to_gray(image)
    v = pixel_validity(image, valid, gray)
    rep = edges(resize(fill_invalid(gray, v), rep_scale), CANNY[0], CANNY[1], BLUR)
    v8 = v.astype(np.uint8) * 255
    out = {}
    for ws in levels:
        r = resize(rep, ws / rep_scale)
        out[ws] = (np.clip(r + 0.5, 0, 255).astype(np.uint8), (resize(v8, ws) > 127).astype(np.uint8))
    return out


class RepSource:
    """One search window's view of precomputed representations: ``get(level, x0, y0, x1, y1)`` returns the
    representation (zero outside valid pixels) and the valid mask as float32 for a rectangle given in the window's
    full-resolution pixels. ``reps`` is ``{level: (edges, valid)}`` (arrays or memmaps) whose pixel (0, 0) lies at
    full-resolution ``origin`` relative to the window's top-left corner (≤ 0: the arrays may carry context)."""

    def __init__(self, reps: dict[float, tuple[np.ndarray, np.ndarray]], shape: tuple[int, int], origin=(0, 0)):
        self.reps = reps
        self.shape = shape  # window (height, width) in full-resolution px
        self.origin = origin
        for ws in reps:
            step = 1 / ws
            if abs(step - round(step)) > 1e-9 or origin[0] % round(step) or origin[1] % round(step):
                raise ValueError(f"origin {origin} is not on the pixel grid of level {ws}")

    @staticmethod
    def align(level: float, x: int) -> int:
        """``x`` rounded down to the level's pixel grid (full-resolution px)."""
        step = round(1 / level)
        return x // step * step

    def get(self, level: float, x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
        step = round(1 / level)
        if x0 % step or y0 % step:
            raise ValueError(f"({x0}, {y0}) is not on the pixel grid of level {level}")
        rep, valid = self.reps[level]
        ax0, ay0 = (x0 - self.origin[0]) // step, (y0 - self.origin[1]) // step
        ax1, ay1 = math.ceil((x1 - self.origin[0]) / step), math.ceil((y1 - self.origin[1]) / step)
        v = np.asarray(valid[ay0:ay1, ax0:ax1], np.float32)
        return np.asarray(rep[ay0:ay1, ax0:ax1], np.float32) * v, v


# -- builder and store -------------------------------------------------------------------------------------------------
def edgemap_dir(cache_dir: str | Path, layer: str, zoom: int) -> Path:
    """Default directory of the edge map for ``layer``/``zoom`` with today's parameters: ``<cache>/edgemaps/<name>``."""
    name = EDGEMAP_NAME.format(layer=layer, zoom=zoom, rep=REP_SCALE, lo=CANNY[0], hi=CANNY[1], blur=BLUR)
    return Path(cache_dir) / "edgemaps" / name


def _paths(d: Path, ws: float) -> tuple[Path, Path]:
    return d / f"edges_{ws:g}.npy", d / f"valid_{ws:g}.npy"


@dataclass(frozen=True)
class BuildJob:
    out: str
    layer: str
    cache_dir: str
    extent: TileBox  # tiles covered by the map


@runlog.watched
def _build_block(item: tuple[BuildJob, int, int]) -> tuple[tuple[BuildJob, int, int], bool]:
    """One block: stitch it with its margin, represent it, write the core into the memmaps. False if it has no tile
    (the memmaps are zero, i.e. invalid, there already)."""
    job, bx, by = item
    ext = job.extent
    x0, y0 = ext.x0 + bx * BLOCK, ext.y0 + by * BLOCK
    core = TileBox(x0, y0, min(BLOCK, ext.x1 - x0), min(BLOCK, ext.y1 - y0), ext.zoom)
    ctx = TileBox(core.x0 - MARGIN, core.y0 - MARGIN, core.w + 2 * MARGIN, core.h + 2 * MARGIN, ext.zoom)
    store = TileStore(job.layer, job.cache_dir, download=False)
    mos = build_mosaic(store, ctx, min_coverage=0)
    m0 = MARGIN * TILE_SIZE
    if mos is None or not mos.valid[m0:-m0, m0:-m0].any():
        return item, False
    reps = represent_block(mos.image, mos.valid)
    d = Path(job.out)
    for ws, arrays in reps.items():
        px = round(TILE_SIZE * ws)  # pixels per tile at this level
        m = MARGIN * px
        ys, xs = (core.y0 - ext.y0) * px, (core.x0 - ext.x0) * px
        for arr, path in zip(arrays, _paths(d, ws), strict=True):
            mm = np.load(path, mmap_mode="r+")
            mm[ys : ys + core.h * px, xs : xs + core.w * px] = arr[m : m + core.h * px, m : m + core.w * px]
            mm.flush()
            del mm
    return item, True


def build_edgemap(
    out: str | Path,
    layer: str,
    cache_dir: str | Path,
    extent: TileBox,
    workers: int = 1,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Build (or resume) the edge map of ``extent`` from the tile cache, block by block (``BLOCK`` tiles with a
    ``MARGIN``-tile context). Reads tiles only, never downloads."""
    from .search import pool_map
    from .version import tool_info

    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    meta = {
        "format": FORMAT,
        "layer": layer,
        "zoom": extent.zoom,
        "extent": {"x0": extent.x0, "y0": extent.y0, "w": extent.w, "h": extent.h},
        "levels": list(LEVELS),
        "rep_scale": REP_SCALE,
        "canny": list(CANNY),
        "blur": BLUR,
        "pixel_validity": True,
        "block": BLOCK,
        "margin": MARGIN,
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in meta} != meta:
            raise ValueError(f"{d} holds an edge map with other parameters or extent; use another directory")
    else:
        for ws in LEVELS:
            px = round(TILE_SIZE * ws)
            for path in _paths(d, ws):
                np.lib.format.open_memmap(path, "w+", np.uint8, (extent.h * px, extent.w * px)).flush()
        meta_path.write_text(json.dumps({**meta, "tool": tool_info(), "complete": False}, indent=2), encoding="utf-8")
    done_path = d / "blocks_done.txt"
    done: set[tuple[int, ...]] = set()
    if done_path.exists():
        done = {tuple(int(v) for v in ln.split(",")) for ln in done_path.read_text().split() if ln}
    nbx, nby = math.ceil(extent.w / BLOCK), math.ceil(extent.h / BLOCK)
    items = [(BuildJob(str(d), layer, str(cache_dir), extent), bx, by) for by in range(nby) for bx in range(nbx)]
    items = [it for it in items if (it[1], it[2]) not in done]
    log.info("Edge map %s: %d of %d blocks to build", d.name, len(items), nbx * nby)
    n = len(done)
    results = (_build_block(it) for it in items) if workers <= 1 else pool_map(_build_block, items, workers)
    with open(done_path, "a", encoding="utf-8") as f:
        for (_job, bx, by), _filled in results:
            f.write(f"{bx},{by}\n")
            f.flush()
            n += 1
            if on_progress:
                on_progress(n, nbx * nby)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["complete"] = n >= nbx * nby
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


class EdgeMapStore:
    """Read-only access to a built edge map: :meth:`source` gives the :class:`RepSource` of a search window."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        e = self.meta["extent"]
        self.extent = TileBox(e["x0"], e["y0"], e["w"], e["h"], self.meta["zoom"])
        self.levels = tuple(self.meta["levels"])
        self._mm = {ws: tuple(np.load(p, mmap_mode="r") for p in _paths(self.path, ws)) for ws in self.levels}

    def source(self, box: TileBox) -> RepSource:
        """The window ``box`` (same zoom); parts outside the map are invalid."""
        if box.zoom != self.extent.zoom:
            raise ValueError(f"window zoom {box.zoom} != edge map zoom {self.extent.zoom}")
        ext = self.extent
        reps = {}
        for ws, (rep, valid) in self._mm.items():
            px = round(TILE_SIZE * ws)
            ys, xs = (box.y0 - ext.y0) * px, (box.x0 - ext.x0) * px
            h, w = box.h * px, box.w * px
            if ys >= 0 and xs >= 0 and ys + h <= rep.shape[0] and xs + w <= rep.shape[1]:
                reps[ws] = (rep[ys : ys + h, xs : xs + w], valid[ys : ys + h, xs : xs + w])
                continue
            r, v = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)  # partly outside the map
            y0, x0 = max(ys, 0), max(xs, 0)
            y1, x1 = min(ys + h, rep.shape[0]), min(xs + w, rep.shape[1])
            if y0 < y1 and x0 < x1:
                r[y0 - ys : y1 - ys, x0 - xs : x1 - xs] = rep[y0:y1, x0:x1]
                v[y0 - ys : y1 - ys, x0 - xs : x1 - xs] = valid[y0:y1, x0:x1]
            reps[ws] = (r, v)
        return RepSource(reps, (box.h * TILE_SIZE, box.w * TILE_SIZE))

    def coverage(self, box: TileBox) -> float:
        """Share of valid pixels of ``box`` at the coarse level."""
        _r, v = self.source(box).reps[min(self.levels)]
        return float(np.asarray(v).mean())

"""Register a fragment (e.g. a screenshot) near a known approximate position.

Used by the capture tool to create validation ground truth without clicking point
pairs: the user knows roughly where the screenshot was taken (map link or one click);
the matcher finds the exact pose in a small window around it.

The returned pose uses the conventions of ``tools/fragment_capture/geometry.js``:
world px (cx, cy) at zoom ``zoom``, ``s`` = world px per fragment px, ``angle`` = CCW
rotation map -> fragment (as ``Match.angle``), ``mirrored`` = horizontal flip after rotation.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .engines import CONTRAST_GATE, CONTRAST_LEVELS
from .geo import TILE_SIZE, TileBox, meters_per_pixel
from .matchers.template import CoarseToFineMatcher
from .tiles import DEFAULT_CACHE_DIR, TileStore, build_mosaic

MAX_WINDOW_TILES = 32
# the matcher of the engine 'hybrid' (v6) without its per-scale calibration and small-scale penalty, which a small
# window around a known position does not need: on the real screenshots of r0/r1 as accurate as the old c2f defaults
# and 3-4x faster (2026-12-11)
REGISTER_MATCHER = {
    "coarse": "circle",
    "contrast_levels": CONTRAST_LEVELS,
    "contrast_gate": CONTRAST_GATE,
    "ecc": True,
    "pixel_validity": True,
    "render_once": True,
}


@dataclass
class Registration:
    ok: bool
    zoom: int
    cx: float
    cy: float
    s: float
    angle: float
    mirrored: bool
    score: float
    margin: float
    window_tiles: int
    coverage: float
    elapsed_s: float
    angles: str
    scales: str
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _geometric(lo: float, hi: float, step: float = 1.08) -> list[float]:
    n = max(1, round(math.log(hi / lo) / math.log(step)))
    return [round(lo * (hi / lo) ** (i / n), 4) for i in range(n + 1)]


def search_grid(
    scale_hint_z15: float | None, angle_hint: float | None, scale_tolerance: float = 1.36
) -> tuple[int, list[float], list[float]]:
    """Tile zoom, coarse scales (map px at that zoom per fragment px) and coarse angles.

    With a scale hint the search covers hint / tolerance .. hint * tolerance, at the tile zoom
    (13..16) where the expected scale is closest to 1. Without a hint: z15, scales 0.5..2.0.
    """
    if scale_hint_z15:
        zoom = int(min(16, max(13, round(15 - math.log2(scale_hint_z15)))))
        center = scale_hint_z15 * 2.0 ** (zoom - 15)
        scales = _geometric(center / scale_tolerance, center * scale_tolerance)
    else:
        zoom, scales = 15, _geometric(0.5, 2.0)
    if angle_hint is None:
        angles = [float(a) for a in range(0, 360, 10)]
    else:
        angles = [(angle_hint + d) % 360 for d in (-10.0, 0.0, 10.0)]
    return zoom, scales, angles


def _polish(ref: np.ndarray, mosaic, m):
    """Final fine search (0.5 deg, 1 % scale) on a crop around the match; ground truth needs more than the c2f grid."""
    from .matchers.base import Match
    from .matchers.template import RotScaleTemplateMatcher

    h, w = ref.shape[:2]
    half = int(math.hypot(w, h) * m.scale * 1.05 / 2) + 64
    x0, y0 = max(0, int(m.x) - half), max(0, int(m.y) - half)
    x1, y1 = min(mosaic.image.shape[1], int(m.x) + half), min(mosaic.image.shape[0], int(m.y) + half)
    fine = RotScaleTemplateMatcher(
        ref,
        angles=[(m.angle + d) % 360 for d in np.arange(-2.5, 2.51, 0.5)],
        scales=[m.scale * (1 + k / 100) for k in range(-3, 4)],
        work_scale=0.25,
        rep_scale=0.5,
    )
    peaks = fine.peaks(mosaic.image[y0:y1, x0:x1], mosaic.valid[y0:y1, x0:x1], per_map=1)
    if not peaks:
        return m
    s, x, y, a, sc = max(peaks, key=lambda p: p[0])
    if s < m.score:
        return m
    return Match(score=s, x=x + x0, y=y + y0, angle=a, scale=sc, margin=m.margin)


def register_fragment(
    image_gray: np.ndarray,
    lat: float,
    lon: float,
    layer: str = "by_dop",
    cache_dir: str = DEFAULT_CACHE_DIR,
    scale_hint_z15: float | None = None,
    angle_hint: float | None = None,
    mirrored: bool | None = False,
    scale_tolerance: float = 1.36,
    search_radius_m: float = 1500.0,
    download: bool = True,
) -> Registration:
    """Find the pose of ``image_gray`` near (lat, lon). ``mirrored=None`` tries both orientations."""
    t0 = time.time()
    zoom, scales, angles = search_grid(scale_hint_z15, angle_hint, scale_tolerance)
    h, w = image_gray.shape[:2]
    fine_span = 0.08 * float(np.median(scales))
    footprint = math.hypot(w, h) * max(scales) * 1.1
    radius_px = search_radius_m / meters_per_pixel(lat, zoom)
    n = math.ceil((footprint + 2 * radius_px) / TILE_SIZE) + 1
    desc_a = f"{len(angles)} ({'around ' + format(angle_hint, '.1f') if angle_hint is not None else 'full circle'})"
    desc_s = f"{scales[0]:.3f}..{scales[-1]:.3f} ({len(scales)}) at z{zoom}"
    if n > MAX_WINDOW_TILES:
        return Registration(
            False,
            zoom,
            0,
            0,
            0,
            0,
            False,
            0,
            0,
            n,
            0,
            time.time() - t0,
            desc_a,
            desc_s,
            f"Search window would need {n}x{n} tiles; give a zoom/scale hint or a smaller radius.",
        )
    box = TileBox.centered_on(lon, lat, zoom, n)
    store = TileStore(layer, cache_dir, download=download)  # rate-limited by the downloader
    mosaic = build_mosaic(store, box, min_coverage=0.3)
    if mosaic is None:
        return Registration(
            False,
            zoom,
            0,
            0,
            0,
            0,
            False,
            0,
            0,
            n,
            0,
            time.time() - t0,
            desc_a,
            desc_s,
            "No map tiles available around this position.",
        )
    best = None
    for mir in [False, True] if mirrored is None else [bool(mirrored)]:
        ref = cv2.flip(image_gray, 1) if mir else image_gray
        matcher = CoarseToFineMatcher(
            ref,
            angles=angles,
            scales=scales,
            fine_scale_span=fine_span,
            fine_scale_step=fine_span / 2,
            **REGISTER_MATCHER,
        )
        m = matcher.match(mosaic.image, mosaic.valid)
        if m is not None and (best is None or m.score > best[0].score):
            best = (m, mir)
    if best is None:
        return Registration(
            False,
            zoom,
            0,
            0,
            0,
            0,
            False,
            0,
            0,
            n,
            mosaic.coverage,
            time.time() - t0,
            desc_a,
            desc_s,
            "No placement found.",
        )
    m, mir = best
    m = _polish(cv2.flip(image_gray, 1) if mir else image_gray, mosaic, m)
    return Registration(
        ok=True,
        zoom=zoom,
        cx=box.x0 * TILE_SIZE + m.x,
        cy=box.y0 * TILE_SIZE + m.y,
        s=float(m.scale),
        angle=float(m.angle) % 360,
        mirrored=mir,
        score=float(m.score),
        margin=float(m.margin),
        window_tiles=n,
        coverage=mosaic.coverage,
        elapsed_s=time.time() - t0,
        angles=desc_a,
        scales=desc_s,
    )

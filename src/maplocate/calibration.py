"""Per-fragment calibration of the coarse scores across scales (``hybrid`` v6).

Small templates give higher chance peaks than large ones, so raw NCC peaks of different scales are not comparable:
with scales below 1.0 in the grid, noise at the smallest scale crowds the true pose out of the coarse candidates. The
null statistics of every scale's max map (mean and standard deviation over the placements of random windows) turn a
peak into "standard deviations above that scale's noise", which is comparable across scales: the best chance peak of
a window lies ≈ 4.1–4.7 deviations above the mean at every scale (measured 2026-11-30, §6 there).

The calibration is measured once per fragment and search, in the main process, on a fixed random sample of the
search's own windows (the full plan, so a resumed run gets the same sample), and handed to the workers in the matcher
spec (``scale_calibration``). It is recorded with the run.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import replace

import numpy as np

from .geo import TileBox
from .matchers.spec import MatcherSpec

log = logging.getLogger(__name__)

#: windows sampled for the calibration, their minimum valid share, the sampling seed; at most TRIES × N_WINDOWS
#: windows are read, and with fewer than MIN_WINDOWS good ones the most valid of those read are taken
N_WINDOWS = 24
MIN_VALID = 0.9
MIN_WINDOWS = 4
TRIES = 4
SEED = 0


def needs_calibration(spec: MatcherSpec) -> bool:
    return (
        spec.kind == "c2f"
        and spec.params.get("scale_norm") == "calibrated"
        and spec.params.get("coarse") == "circle"
        and not spec.params.get("scale_calibration")
    )


def _reader(matcher, layer: str, cache_dir: str, edgemap: str | None):
    """``box -> (representation, valid)`` at the coarse work scale, from the edge map or from the cached tiles."""
    coarse = matcher.coarse
    f = coarse.work_scale
    if edgemap is not None:
        from .edgemap import EdgeMapStore

        store = EdgeMapStore(edgemap)

        def read(box: TileBox):
            src = store.source(box)
            return src.get(f, 0, 0, src.shape[1], src.shape[0])

        return read
    from .preprocess import resize, to_gray
    from .tiles import TileStore, build_mosaic

    tiles = TileStore(layer, cache_dir, download=False)

    def read(box: TileBox):
        m = build_mosaic(tiles, box, min_coverage=0)
        rep = coarse._represent(to_gray(m.image))
        valid = (resize(m.valid.astype(np.uint8) * 255, f) > 127).astype(np.float32)
        return rep * valid, valid

    return read


def calibrate_spec(
    spec: MatcherSpec,
    layer: str,
    cache_dir: str,
    edgemap: str | None,
    windows: list[TileBox],
    n: int = N_WINDOWS,
    seed: int = SEED,
) -> tuple[MatcherSpec, dict | None]:
    """``spec`` with its ``scale_calibration`` measured on a sample of ``windows`` (the search's plan), and the
    record of the calibration; ``(spec, None)`` if the spec needs none (another engine, or a calibration given)."""
    if not needs_calibration(spec):
        return spec, None
    if not windows:
        raise ValueError("scale calibration: no windows")
    t0 = time.time()
    matcher = spec.build()  # no calibration yet: raw coarse scores
    read = _reader(matcher, layer, cache_dir, edgemap)
    order = list(range(len(windows)))
    random.Random(seed).shuffle(order)
    good, tried = [], []
    for i in order[: TRIES * n]:
        rep, valid = read(windows[i])
        share = float(valid.mean())
        if share >= MIN_VALID:
            good.append((rep, valid))
            if len(good) >= n:
                break
        elif share > 0:
            tried.append((share, i, (rep, valid)))
    if len(good) < MIN_WINDOWS:  # a small or patchy search area: the most valid windows read
        tried.sort(key=lambda t: (-t[0], t[1]))
        good += [p for _s, _i, p in tried[: MIN_WINDOWS - len(good)]]
    if not good:
        raise RuntimeError("scale calibration: no window with valid pixels")
    stats = matcher.coarse.null_stats(good)
    missing = sorted(set(matcher.coarse.scales) - set(stats))
    if missing:
        raise RuntimeError(f"scale calibration: no placements at scales {missing} (windows too small)")
    table = [[s, round(mu, 6), round(sd, 6)] for s, (mu, sd) in sorted(stats.items())]
    rec = {
        "source": "edgemap" if edgemap is not None else "tiles",
        "windows": len(good),
        "window_tiles": [windows[0].w, windows[0].h],
        "seed": seed,
        "seconds": round(time.time() - t0, 1),
        "scales": table,
    }
    log.info(
        "Scale calibration: %d windows from the %s in %.1f s; std %.3f (scale %s) .. %.3f (scale %s)",
        len(good),
        rec["source"],
        rec["seconds"],
        table[0][2],
        table[0][0],
        table[-1][2],
        table[-1][0],
    )
    return replace(spec, params={**spec.params, "scale_calibration": table}), rec

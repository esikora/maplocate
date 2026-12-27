"""Command line interface: ``maplocate <command> ...`` (run ``maplocate -h``)."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__, geo, locks, progress, runlog
from .config import Config, load_config
from .matchers.spec import MatcherSpec
from .version import tool_info

log = logging.getLogger("maplocate")


def _range(s: str) -> list[float]:
    """``start:stop:step`` (stop exclusive, like range) or comma list."""
    if ":" in s:
        a, b, c = (float(v) for v in s.split(":"))
        return [round(v, 4) for v in np.arange(a, b - 1e-9, c)]
    return [float(v) for v in s.split(",")]


def _add_matcher_args(p: argparse.ArgumentParser) -> None:
    from .engines import DEFAULT_ENGINE, ENGINES

    g = p.add_argument_group("engine ('maplocate engines' lists them)")
    g.add_argument(
        "--engine",
        choices=list(ENGINES),
        default=DEFAULT_ENGINE,
        help=f"named search preset (default {DEFAULT_ENGINE}): "
        + "; ".join(f"{e.name}: {e.purpose.replace('%', '%%')}" for e in ENGINES.values()),
    )
    g = p.add_argument_group("expert overrides of the engine's matcher parameters (recorded as overrides)")
    g.add_argument("--rep", default=None, help="representation (edges, grad, gray)")
    g.add_argument("--angles", default=None, help="rotation angles, start:stop:step or list (engines: 0:360:10)")
    g.add_argument("--scales", default=None, help="map px per reference px (coarse grid), start:stop:step or list")
    g.add_argument("--work-scale", type=float, default=None, help="downsampling of the coarse stage (engines: 0.125)")
    g.add_argument("--rep-scale", type=float, default=None, help="resolution at which edges are computed")
    g.add_argument("--fine-work-scale", type=float, default=None, help="resolution of the refinement")
    g.add_argument("--top-k", type=int, default=None, help="coarse candidates refined per window")
    g.add_argument("--mirror", action="store_true", default=None, help="also search the mirrored fragment")


def _add_strategy_args(p: argparse.ArgumentParser) -> None:
    from .strategies import DEFAULT_STRATEGY, STRATEGIES

    g = p.add_argument_group("strategy ('maplocate engines' lists them)")
    g.add_argument(
        "--strategy",
        choices=list(STRATEGIES),
        default=DEFAULT_STRATEGY,
        help=f"how the engine is applied (default {DEFAULT_STRATEGY}): "
        + "; ".join(f"{s.name}: {s.purpose.replace('%', '%%')}" for s in STRATEGIES.values()),
    )
    g.add_argument("--pool", type=int, default=None, help="smart: candidates refined in S3 (default 300)")


def _strategy(args: argparse.Namespace) -> dict:
    """The strategy record (with overrides); checks that the engine fits and selects the edge map if needed. Its
    ``params["matcher"]`` (if any) are matcher settings that :func:`_spec` applies on top of the engine."""
    from .engines import get_engine
    from .strategies import get_strategy

    engine = get_engine(args.engine).record()
    strat = get_strategy(args.strategy)
    if strat.name == "auto":  # search and validate run its stages themselves
        sys.exit("error: the strategy 'auto' is for search and validate; benchmark smart or detailed instead")
    try:
        rec = strat.record({"pool": getattr(args, "pool", None)} if args.pool is not None else None)
    except ValueError as e:
        sys.exit(f"error: {e}")
    if strat.needs_edgemap:
        if engine["params"].get("coarse") != "circle":
            sys.exit(f"error: strategy {strat.name!r} needs an engine with the circle coarse stage (e.g. hybrid)")
        if not getattr(args, "edgemap", None):
            args.edgemap = "auto"
    unknown = set(rec["params"].get("matcher", {})) - set(engine["params"])
    if unknown:
        sys.exit(f"error: strategy {strat.name!r} sets {sorted(unknown)}, which engine {engine['name']!r} lacks")
    return rec


def _coarse_scales(matcher) -> list[float] | None:
    """The searched scale grid (the coarse stage's, or the matcher's own) for the verdict's ``scale_at_edge``."""
    return getattr(getattr(matcher, "coarse", matcher), "scales", None)


def distinct_radius_px(footprint_px: int, zoom: int) -> float:
    """Two places count as distinct if they are farther apart than this (300 m, at least half the footprint)."""
    return max(300.0 / geo.meters_per_pixel(48.9, zoom), footprint_px / 2)


def _engine_overrides(args: argparse.Namespace) -> dict:
    from .engines import OVERRIDE_OPTIONS

    out = {}
    for opt, param in OVERRIDE_OPTIONS.items():
        v = getattr(args, opt, None)
        if v is None:
            continue
        out[param] = tuple(_range(v)) if param in ("angles", "scales") else v
    return out


GPU_HELP = (
    "circle coarse stage on an OpenCL GPU (OpenCL >= 1.2, >= 1 GB; edge map only; needs 'uv sync --extra gpu'): "
    "auto (default: if available), "
    "on (error if not), off; results equal the CPU's to float32 rounding"
)


def _gpu(args: argparse.Namespace, coarse_kind: str, edgemap: str | None) -> str | None:
    """The GPU device for the coarse stage, or None (CPU): ``--gpu`` resolved; only with the edge map and the circle
    coarse stage."""
    mode = getattr(args, "gpu", "off")
    if mode == "off":
        return None
    if edgemap is None or coarse_kind != "circle":
        if mode == "on":
            sys.exit("error: --gpu on needs --edgemap and an engine with the circle coarse stage")
        return None
    from . import gpu

    if not locks.gpu(mode):  # another process drives the GPU
        return None
    try:
        device = gpu.resolve(mode)
    except RuntimeError as e:
        sys.exit(f"error: {e}")
    if device:
        log.info("Coarse stage on the GPU: %s", device)
    return device


WORKERS_HELP = "worker processes (default: logical cores - 1, fewer if their estimated memory does not fit)"

EDGEMAP_HELP = "read windows from the precomputed edge map (default directory, or a path); 'maplocate edgemap build'"


def _spec(args: argparse.Namespace, image: str, strategy: dict | None = None) -> tuple[MatcherSpec, dict]:
    """Matcher spec of the chosen engine with the strategy's matcher settings and the expert overrides (these win),
    and the engine record for the run's metadata (both kinds appear in its ``overrides``)."""
    from .engines import get_engine

    engine = get_engine(args.engine)
    overrides = {**((strategy or {}).get("params", {}).get("matcher") or {}), **_engine_overrides(args)}
    try:
        return engine.spec(image, overrides), engine.record(overrides)
    except ValueError as e:
        sys.exit(f"error: {e}")


def _edgemap(args: argparse.Namespace, layer: str, zoom: int) -> str | None:
    """The edge-map directory for ``--edgemap`` ('auto' = the default directory in the cache), or None."""
    if not getattr(args, "edgemap", None):
        return None
    from .edgemap import edgemap_dir

    d = edgemap_dir(args.cache, layer, zoom) if args.edgemap == "auto" else Path(args.edgemap)
    meta = d / "meta.json"
    if not meta.exists():
        sys.exit(f"error: no edge map in {d}; build it with 'maplocate edgemap build --layer {layer} --zoom {zoom}'")
    if not json.loads(meta.read_text(encoding="utf-8")).get("complete"):
        log.warning("Edge map %s is incomplete (build interrupted?); unbuilt blocks count as invalid", d)
    return str(d)


# -- commands ----------------------------------------------------------------
def _search_auto(args: argparse.Namespace) -> dict:
    """``--strategy auto``: each stage as its own strategy into ``<run>/<stage>/``, until one says "found"; the
    final verdict and every stage's verdict into ``<run>/verdict.json``."""
    from .strategies import VERDICT_JSON, get_strategy

    auto = get_strategy("auto")
    base = (
        Path(args.out).parent
        if args.out
        else Path(args.runs_dir) / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(args.image).stem}"
    )
    base.mkdir(parents=True, exist_ok=True)
    locks.output(base)
    progress.begin(
        "search",
        1,
        "auto",
        "gpu" if getattr(args, "gpu", "off") != "off" else "cpu",
        args.runs_dir,
        [f"Run: search {Path(args.image).name}, strategy auto (smart, then detailed if not found)"],
    )
    progress.case(Path(args.image).stem)
    stages: dict[str, dict] = {}
    for stage in auto.params["stages"]:
        sub = argparse.Namespace(**vars(args))
        sub.strategy, sub.out = stage, str(base / stage / "results.csv")
        sub.pool = args.pool if stage == "smart" else None  # --pool is smart's
        log.info("auto: stage %s", stage)
        stages[stage] = cmd_search(sub) or {"verdict": None}
        if stages[stage]["verdict"] == "found":
            break
    from .strategies import auto_pick

    final = auto_pick(stages)
    progress.record_timing(args.runs_dir, command="search", strategy="auto", auto_detailed="detailed" in stages)
    progress.case_done()
    rec = {
        "strategy": auto.record(),
        "verdict": stages[final]["verdict"],
        "from": final,
        "stages": stages,
        "tool": tool_info(),
    }
    (base / VERDICT_JSON).write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"auto: {rec['verdict']} (from {final}) -> {base}")
    return rec


def cmd_search(args: argparse.Namespace) -> dict | None:
    """Returns the verdict (``smart``, ``detailed``, ``auto``), None for ``scan``."""
    from .results import CsvResultWriter, read_csv_results
    from .search import SearchJob, auto_step, plan_search_workers, plan_windows

    if args.strategy == "auto":
        return _search_auto(args)
    strategy = _strategy(args)
    spec, engine = _spec(args, args.image, strategy)
    matcher = spec.build()
    from .strategies import window_footprint, window_min_coverage

    step = args.step or auto_step(args.window, window_footprint(strategy["name"], matcher))
    region = geo.Region.from_geojson(args.geojson, args.region) if args.region else None
    bbox = tuple(args.bbox) if args.bbox else (region.bbox if region else geo.BAVARIA_BBOX)
    area = geo.TileBox.from_lonlat_bbox(bbox, args.zoom)
    windows = plan_windows(area, args.window, step, region)

    out = (
        Path(args.out)
        if args.out
        else Path(args.runs_dir) / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(args.image).stem}" / "results.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    locks.output(out.parent)
    from .inputcheck import check_fragment

    input_check = check_fragment(matcher)
    meta_path = out.with_name("run.json")
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8")).get("strategy", {"name": "scan"})["name"]
        if old != strategy["name"]:
            sys.exit(f"error: {out.parent} is a run of the strategy {old!r}; use a new --out")
    all_windows = windows
    edgemap = _edgemap(args, args.layer, args.zoom)
    from .calibration import calibrate_spec

    spec, calibration = calibrate_spec(spec, args.layer, args.cache, edgemap, all_windows)
    device = _gpu(args, matcher.coarse_kind, edgemap)
    workers = plan_search_workers(args.workers, matcher, args.window, edgemap is not None, device)
    own_run = progress.current() is None
    if own_run:
        progress.begin(
            "search",
            1,
            strategy["name"],
            "gpu" if device else "cpu",
            args.runs_dir,
            [
                f"Run: search {Path(args.image).name}, strategy {strategy['name']} v{strategy['version']}, "
                f"engine {engine['name']} v{engine['version']}, {len(windows)} windows of {args.window}x{args.window} "
                f"tiles, {workers.n} CPU worker(s)" + (f" + GPU {device}" if device else "")
            ],
            windows=len(windows),
        )
        progress.case(Path(args.image).stem)
    t_case = time.time()
    if out.exists() and strategy["name"] != "smart":  # scan and detailed: one record per window; resume
        done = {(r.x0, r.y0) for r in read_csv_results(out)}
        windows = [w for w in windows if (w.x0, w.y0) not in done]
        log.info("Resuming: %d windows already done", len(done))
    meta = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "image": str(args.image),
        "layer": args.layer,
        "zoom": args.zoom,
        "window": args.window,
        "step": step,
        "bbox": bbox,
        "region": args.region,
        "footprint_px": matcher.footprint_px(),
        "matcher": matcher.describe(),
        "engine": engine,
        "strategy": strategy,
        "spec": {"kind": spec.kind, "params": spec.params},
        "scale_calibration": calibration,
        "n_windows": len(all_windows),
        "workers": workers.record(),
        "coarse_backend": device or "cpu",
        "paths": args.config.record(),
        "run_log": str(runlog.log_dir()),
        "locks": getattr(args, "lock_state", None),
        "input_check": input_check,
        "tool": tool_info(),
    }
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
    log.info("Searching %d windows (%dx%d tiles, step %d) -> %s", len(windows), args.window, args.window, step, out)
    timing = {
        "command": "search",
        "strategy": strategy["name"],
        "strategy_version": strategy["version"],
        "engine": f"{engine['name']} v{engine['version']}",
        "backend": "gpu" if device else "cpu",
        "workers": workers.n,
        "windows": len(windows),
        "tool": tool_info()["version"],
        "concurrent": bool((getattr(args, "lock_state", None) or {}).get("concurrent")),
    }
    min_cov = window_min_coverage(strategy, matcher, args.window)
    job = SearchJob(args.layer, args.cache, args.download, spec, min_cov, edgemap, gpu=device is not None)
    log.info("Windows with less than %.2f%% valid pixels are skipped", 100 * min_cov)
    if job.edgemap:
        log.info("Reading windows from the edge map %s", job.edgemap)
    if strategy["name"] == "smart":
        from .strategies import run_smart

        v = run_smart(
            job,
            windows,
            out,
            strategy["params"],
            matcher.peak_radius_px,
            distinct_radius_px(matcher.footprint_px(), args.zoom),
            workers=workers.n,
            scales=_coarse_scales(matcher),
        )
        if v.get("s1_s"):  # not when it was read back from a finished run
            progress.record_timing(args.runs_dir, **timing, seconds=round(time.time() - t_case, 1))
        if own_run:
            progress.case_done()
        print(f"Verdict: {v['verdict']}, gap {v.get('gap_1_2')}, z {v.get('z')} -> {out.parent}")
        return v
    from .search import run_search

    with CsvResultWriter(out) as w:
        run_search(job, windows, w.write, workers=workers.n)
    if windows:
        progress.record_timing(args.runs_dir, **timing, seconds=round(time.time() - t_case, 1))
    if own_run:
        progress.case_done()
    if "verdict_gap_found" in strategy["params"]:  # detailed: S4 over its windows
        from .strategies import write_verdict

        v = write_verdict(
            out, distinct_radius_px(matcher.footprint_px(), args.zoom), strategy["params"], _coarse_scales(matcher)
        )
        print(f"Verdict: {v['verdict']}, gap {v.get('gap_1_2')}, z {v.get('z')} -> {out.parent}")
        return v
    return None


def cmd_edgemap(args: argparse.Namespace) -> None:
    from .edgemap import EdgeMapStore, build_edgemap, edgemap_dir

    d = Path(args.out) if args.out else edgemap_dir(args.cache, args.layer, args.zoom)
    if args.edgemap_cmd == "build":
        locks.output(d)
        bbox = tuple(args.bbox) if args.bbox else geo.BAVARIA_BBOX
        extent = geo.TileBox.from_lonlat_bbox(bbox, args.zoom)
        t0 = time.time()

        progress.begin(
            "edgemap build", 1, None, "cpu", args.runs_dir, [f"Run: edge map {d.name}, {extent.w} x {extent.h} tiles"]
        )
        progress.case(d.name)

        def on_blocks(n: int, total: int) -> None:
            r = progress.current()
            if r is not None and r.stage_name != "blocks":
                progress.stage("blocks", total)
            if r is not None:
                r.stage_done = n
                r.emit()
            if n % 20 == 0 or n == total:
                log.debug("%d/%d blocks, %.0f s", n, total, time.time() - t0)

        log.info("Building the edge map of %s (%d x %d tiles) -> %s", bbox, extent.w, extent.h, d)
        from .resources import cpu_workers

        workers = cpu_workers() if args.workers is None else args.workers
        build_edgemap(d, args.layer, args.cache, extent, workers=workers, on_progress=on_blocks)
        progress.case_done()
        print(f"edge map {d} built in {time.time() - t0:.0f} s")
        return
    if not (d / "meta.json").exists():
        sys.exit(f"error: no edge map in {d}")
    st = EdgeMapStore(d)
    m = st.meta
    done = (d / "blocks_done.txt").read_text().split() if (d / "blocks_done.txt").exists() else []
    nb = math.ceil(st.extent.w / m["block"]) * math.ceil(st.extent.h / m["block"])
    size = sum(f.stat().st_size for f in d.iterdir() if f.suffix == ".npy")
    ext = st.extent
    print(d)
    print(
        f"  {m['layer']} z{m['zoom']}, extent x {ext.x0}+{ext.w}, y {ext.y0}+{ext.h} tiles; levels {m['levels']}, "
        f"Canny {m['canny']} at rep scale {m['rep_scale']}, blur {m['blur']}"
    )
    print(
        f"  blocks {len(done)}/{nb}, complete {m.get('complete')}, {size / 1e9:.2f} GB, "
        f"built with {m.get('tool', {}).get('version')}"
    )


def _load_records(path: str):
    from .results import read_csv_results

    if not path.endswith(".csv"):
        sys.exit(f"error: {path} is not a results CSV (the legacy results_*.txt format was removed 2026-11-13)")
    return read_csv_results(path)


def cmd_top(args: argparse.Namespace) -> None:
    from .results import best_per_window

    recs = sorted(best_per_window(_load_records(args.results)), key=lambda r: getattr(r, args.by), reverse=True)
    for i, r in enumerate(recs[: args.n], 1):
        print(
            f"{i:3d}) score={r.score:.3f} margin={r.margin:.3f} window=({r.x0},{r.y0}) "
            f"lat/lon=({r.lat:.5f}, {r.lon:.5f}) angle={r.angle:.0f} scale={r.scale:.2f}"
        )


def cmd_rank(args: argparse.Namespace) -> None:
    from .benchmark import load_testcases
    from .results import rank_ground_truth

    case = load_testcases(args.testcases)[args.case]
    for path in args.results:
        g = rank_ground_truth(_load_records(path), case.lon, case.lat)
        print(f"{path}: rank={g.rank} of {g.n_windows}, gt_score={g.score}, top_score={g.top_score}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """One or more test cases (or 'all' in the test-case file): GT window against random windows."""
    import math

    from .benchmark import load_testcases, run_benchmark

    cases = load_testcases(args.testcases)
    names = list(cases) if args.case == ["all"] else args.case
    unknown = [n for n in names if n not in cases]
    if unknown:
        sys.exit(f"error: unknown test case(s) {unknown}; known: {', '.join(cases)}")
    results = []
    failed: list[str] = []
    device = last_em = None
    for i, name in enumerate(names):
        case = cases[name]
        spec, engine = _spec(args, str(case.image))
        if i == 0:
            print(
                f"engine {engine['name']} v{engine['version']}, "
                f"overrides {json.dumps(engine['overrides'], default=str)}"
            )
            print(json.dumps(spec.params, default=str))
        # the GT window must hold the whole footprint around the truth
        window = max(args.window, math.ceil(spec.build().footprint_px() / geo.TILE_SIZE) + 1)
        t0 = time.time()
        edgemap = _edgemap(args, case.layer, args.zoom)
        device = _gpu(args, spec.params.get("coarse", "rect"), edgemap) if i == 0 or edgemap != last_em else device
        last_em = edgemap
        if i == 0:
            progress.begin(
                "benchmark",
                len(names),
                "benchmark",
                "gpu" if device else "cpu",
                args.runs_dir,
                [
                    f"Run: benchmark of {len(names)} case(s), engine {engine['name']} v{engine['version']}, "
                    f"{args.null} null windows each" + (f", GPU {device}" if device else "")
                ],
                windows=1,
            )
        progress.case(name)
        try:
            res = run_benchmark(
                case,
                spec,
                args.zoom,
                window,
                args.null,
                cache_dir=args.cache,
                workers=args.workers,
                seed=args.seed,
                edgemap=edgemap,
                gpu=device is not None,
            )
        except Exception as e:  # e.g. a worker pool that failed for good: lose this case, not the rest of the set
            log.exception("Case %s failed", name)
            failed.append(name)
            print(f"{name}: FAILED ({type(e).__name__}: {e})", flush=True)
            progress.warn(f"case {name} failed: {type(e).__name__}")
            progress.case_done()
            continue
        progress.record_timing(
            args.runs_dir,
            command="benchmark",
            strategy="benchmark",
            backend="gpu" if device else "cpu",
            windows=1,
            seconds=round(time.time() - t0, 1),
            engine=f"{engine['name']} v{engine['version']}",
            null=args.null,
        )
        progress.case_done()
        results.append(res)
        print(res.summary() + (f" | window {window}" if window != args.window else ""))
        if res.null_max_record and len(names) == 1:
            r = res.null_max_record
            print(f"  best null window: ({r.x0},{r.y0}) lat/lon=({r.lat:.5f}, {r.lon:.5f})")
        print(f"  {time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"failed: {len(failed)} case(s), not counted below: {', '.join(failed)}")
    if len(results) > 1:
        ok = [r for r in results if r.gt is not None]
        r1 = sum(1 for r in ok if r.rank == 1)
        gaps = [r.gt.score - r.null_max for r in ok]
        print(
            f"summary: {len(results)} cases, rank 1: {r1}/{len(results)}, "
            f"gap median {float(np.median(gaps)):+.3f}, min {min(gaps):+.3f}"
            if gaps
            else "summary: no results"
        )


def cmd_render(args: argparse.Namespace) -> None:
    import cv2

    from .tiles import TileStore, build_mosaic

    if args.lat is not None:
        box = geo.TileBox.centered_on(args.lon, args.lat, args.zoom, args.size)
    else:
        box = geo.TileBox(args.x0, args.y0, args.size, args.size, args.zoom)
    m = build_mosaic(TileStore(args.layer, args.cache, args.download), box, min_coverage=0.0)
    if m is None:
        sys.exit("No tiles available")
    from .registry import get_layer
    from .tiles import credit_strip

    credit = get_layer(args.layer).credit()
    img = cv2.cvtColor(m.image, cv2.COLOR_RGB2BGR)
    if not args.no_credit:
        img = credit_strip(img, credit)
    cv2.imwrite(args.out, img)
    print(f"Wrote {args.out} ({box})\nMap: {credit}")


def cmd_preload(args: argparse.Namespace) -> None:
    """Download the missing tiles of a region: needed = inside + ring.

    Skips tiles that are present or known empty, and permanent errors unless --retry-errors. Shows the
    estimate first and asks before large downloads. Stops cleanly when the server keeps failing; a
    rerun resumes (the index records every result)."""
    import dataclasses

    import numpy as np

    from .cache_index import RING, CacheIndex, fmt_duration
    from .downloader import DownloadAborted
    from .registry import get_layer
    from .tiles import TileStore

    region = _cache_region(args)
    if region is None:
        sys.exit("preload needs a region (--region or --bbox)")
    try:
        base = get_layer(args.layer).provider.policy
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    policy = dataclasses.replace(base, rate=args.rate) if args.rate else base
    with CacheIndex(args.cache) as index:
        index.ensure_scanned(args.layer, args.zoom)
        t = index.tiles(args.layer, args.zoom)
        mask = index.region_mask(region, args.zoom)
    skip = {(int(x), int(y)) for x, y, s in zip(t["x"], t["y"], t["status"], strict=True) if s in ("present", "empty")}
    perm = set()
    if not args.retry_errors:
        with CacheIndex(args.cache) as index:
            perm = index.permanent_errors(args.layer, args.zoom)
    rel = mask.rel if not args.no_ring else np.where(mask.rel == RING, 0, mask.rel)
    excluded = skip | perm
    ys, xs = np.nonzero(rel)
    todo = [
        (int(x) + mask.x0, int(y) + mask.y0)
        for y, x in zip(ys, xs, strict=True)
        if (int(x) + mask.x0, int(y) + mask.y0) not in excluded
    ]
    if args.max_requests:
        todo = todo[: args.max_requests]
    n_ring = int(sum(rel[y - mask.y0, x - mask.x0] == RING for x, y in todo))
    print(
        f"{args.layer} z{args.zoom}, region {region.name}: {len(todo)} tiles to request "
        f"({len(todo) - n_ring} inside, {n_ring} ring; {len(perm)} permanent errors skipped), "
        f"~{fmt_duration(len(todo) / policy.rate)} at {policy.rate:g} requests/s"
    )
    if not todo or args.dry_run:
        return
    if len(todo) > args.confirm_above and not args.yes:
        if not sys.stdin.isatty():
            sys.exit(f"more than {args.confirm_above} requests: confirm with --yes")
        if input("Download? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit("cancelled")
    store = TileStore(args.layer, args.cache, download=True, index=True, policy=policy, retry_errors=True)
    n_ok = n_empty = n_fail = 0
    try:
        for i, (x, y) in enumerate(todo, 1):
            if store.get_path(x, y, args.zoom):
                n_ok += 1
            elif store.is_known_empty(x, y, args.zoom):
                n_empty += 1
            else:
                n_fail += 1
            if i % 500 == 0:
                left = (len(todo) - i) / max(store.downloader.rate, 1e-9)
                log.info(
                    "%d/%d tiles (~%s left): %s", i, len(todo), fmt_duration(left), store.downloader.stats.summary()
                )
    except (DownloadAborted, KeyboardInterrupt) as e:
        log.error("Preload stopped: %s", e or "interrupted")
        log.info("%s", store.downloader.stats.summary())
        sys.exit(f"stopped after {n_ok + n_empty + n_fail} tiles; rerun the same command to resume")
    print(f"Done: {n_ok} downloaded, {n_empty} empty, {n_fail} failed. {store.downloader.stats.summary()}")


def cmd_clean_cache(args: argparse.Namespace) -> None:
    """Delete zero-length and blank tile files. Uses one os.scandir per zoom folder (no recursive walk)
    and only decodes small files: a blank 256x256 tile is a few hundred bytes, real tiles are kB."""
    from .cache_index import TILE_RE, CacheIndex
    from .tiles import TileStore, is_blank_image

    small = 4096
    n = 0
    with CacheIndex(args.cache) as index:
        for layer, zoom in index.layers_and_zooms_on_disk():
            store = TileStore(layer, args.cache, index=False)
            d = store.zoom_dir(zoom)
            with os.scandir(d) as it:
                hits = []
                for e in it:
                    m = TILE_RE.match(e.name)
                    if m and e.stat().st_size < small and (e.stat().st_size == 0 or is_blank_image(Path(e.path))):
                        hits.append((int(m[1]), int(m[2]), Path(e.path)))
            for x, y, p in hits:
                print(p)
                n += 1
                if not args.dry_run:
                    p.unlink()
                    store._mark_empty(x, y, zoom)  # remembered, so the tile is not downloaded again
                    index.record_removed(layer, zoom, x, y)
                    index.record_empty(layer, zoom, x, y)
    print(f"{n} empty tiles {'found' if args.dry_run else 'deleted'}")


def _cache_region(args: argparse.Namespace) -> geo.Region | None:
    if args.bbox:
        from shapely.geometry import box as shp_box

        return geo.Region(shp_box(*args.bbox), "bbox")
    if not args.region:
        return None
    return geo.Region.from_geojson(args.geojson, args.region)


def _cache_targets(index, args: argparse.Namespace) -> list[tuple[str, int]]:
    on_disk = index.layers_and_zooms_on_disk()
    targets = [
        (layer, zoom)
        for layer, zoom in on_disk
        if (args.layer is None or layer == args.layer) and (args.zoom is None or zoom == args.zoom)
    ]
    if args.layer is not None and args.zoom is not None and not targets:
        targets = [(args.layer, args.zoom)]
    return targets


def cmd_cache(args: argparse.Namespace) -> None:
    from .cache_index import (
        DEFAULT_RATE,
        CacheIndex,
        coverage_image,
        drive_info,
        fmt_duration,
        format_detail,
        format_overview,
        zoom_status,
    )

    t0 = time.perf_counter()
    region = _cache_region(args) if args.cache_cmd in ("status", "map") else None
    with CacheIndex(args.cache) as index:
        targets = _cache_targets(index, args)
        if args.cache_cmd in ("status", "map"):
            for layer, zoom in targets:
                r = index.ensure_scanned(layer, zoom)
                if r:
                    print(f"indexed {layer} z{zoom}: {r.n_files} files in {r.seconds:.1f} s")

        if args.cache_cmd == "status":
            print(f"Cache {Path(args.cache).resolve()} ({drive_info(Path(args.cache))})")
            if args.layer is None and args.zoom is None:
                if region is not None:
                    print(f"missing / complete: tiles needed for region '{region.name}' (inside + ring)")
                print("\n".join(format_overview(index, region)))
                edge = Path(args.cache) / "edgemaps"
                maps = sorted(e.name for e in os.scandir(edge) if e.is_dir()) if edge.is_dir() else []
                print(f"edge maps: {', '.join(maps) if maps else 'none'}")
            else:
                for layer, zoom in targets:
                    s = zoom_status(index, layer, zoom, region)
                    print("\n".join(format_detail(s, args.rate or DEFAULT_RATE, region.name if region else "")))
            stale = [(layer, z, s) for layer, z, s, *_ in index.indexed() if time.time() - s > 7 * 86400]
            for layer, z, s in stale:
                age = fmt_duration(time.time() - s)
                print(f"note: {layer} z{z} was last scanned {age} ago ('maplocate cache scan')")
        elif args.cache_cmd in ("scan", "verify"):
            apply = args.cache_cmd == "scan" or args.repair
            for layer, zoom in targets:
                r = index.sync(layer, zoom, apply=apply)
                state = "in sync" if r.in_sync else f"+{r.added} new, {r.changed} changed, -{r.removed} removed"
                print(
                    f"{layer} z{zoom}: {r.n_files} files, {r.n_empty_listed} listed empty, {state} "
                    f"({r.seconds:.1f} s){' - index updated' if r.applied and not r.in_sync else ''}"
                )
                if r.skipped:
                    print(f"  unexpected files: {', '.join(r.skipped[:10])}{' ...' if len(r.skipped) > 10 else ''}")
                if args.cache_cmd == "verify" and args.decode:
                    if not r.in_sync and not r.applied:
                        print("  decode check skipped: index not in sync (use --repair)")
                        continue
                    n, bad = index.decode_check(layer, zoom, only_unchecked=args.only_unchecked)
                    print(f"  decoded {n} tiles: {bad} corrupt")
        elif args.cache_cmd == "map":
            import cv2

            if len(targets) != 1:
                sys.exit("cache map needs exactly one --layer and --zoom")
            layer, zoom = targets[0]
            img = coverage_image(index, layer, zoom, region)
            if args.scale > 1:
                img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
            out = args.out or f"coverage_{layer}_z{zoom}.png"
            cv2.imwrite(out, img)
            print(
                f"Wrote {out} ({img.shape[1]}x{img.shape[0]}): green present, yellow partial, gray empty, "
                "red error, magenta corrupt, dark missing (needed), white outside"
            )
    log.debug("cache %s took %.2f s", args.cache_cmd, time.perf_counter() - t0)


def cmd_capture(args: argparse.Namespace) -> None:
    from pathlib import Path

    from .capture_server import DEFAULT_STATIC_DIR, serve

    serve(
        args.host,
        args.port,
        Path(args.static_dir) if args.static_dir else DEFAULT_STATIC_DIR,
        args.cache,
        open_browser=not args.no_browser,
    )


def cmd_validate(args: argparse.Namespace) -> None:
    from .strategies import get_strategy
    from .validation import load_manifest, validate

    man = load_manifest(args.manifest)
    layers = {c.layer for c in man.cases}
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.runs_dir) / "validation" / man.round
    auto = None
    if args.strategy == "auto":  # one config per stage, each in <out>/stages/<stage>
        auto = get_strategy("auto")
        cfgs = []
        for stage in auto.params["stages"]:
            sub = argparse.Namespace(**vars(args))
            sub.strategy, sub.pool = stage, (args.pool if stage == "smart" else None)
            cfgs.append(_validate_config(sub, out_dir / "stages" / stage, layers))
        cfg, fallback, auto = cfgs[0], cfgs[1:], auto.record()
    else:
        cfg, fallback = _validate_config(args, out_dir, layers), []
    try:
        path = validate(
            args.manifest, cfg, only=args.cases.split(",") if args.cases else None, fallback=fallback, auto=auto
        )
    except (RuntimeError, ValueError) as e:
        sys.exit(f"error: {e}")
    print(f"Predictions: {path}")
    print(path.with_name("predictions.sha256.txt").read_text().strip())


def _validate_edgemaps(args: argparse.Namespace, layers: set[str]) -> str | dict[str, str] | None:
    """``validate --edgemap``: without a path one edge map per layer of the manifest (the default directories), so
    cases on several layers run in one round; with a path that one (its layer is checked per case before the run)."""
    if not getattr(args, "edgemap", None):
        return None
    if args.edgemap != "auto":
        return _edgemap(args, "", 15)
    return {layer: _edgemap(args, layer, 15) for layer in sorted(layers)}


def _validate_config(args: argparse.Namespace, out_dir: Path, layers: set[str]):
    from .validation import ValidateConfig

    strategy = _strategy(args)
    spec, engine = _spec(args, "", strategy)
    return ValidateConfig(
        runs_dir=args.runs_dir,
        out_dir=out_dir,
        spec_kind=spec.kind,
        spec_params=spec.params,
        engine={"name": engine["name"], "version": engine["version"], "overrides": engine["overrides"]},
        strategy={k: strategy[k] for k in ("name", "version", "params", "overrides")},
        edgemap=_validate_edgemaps(args, layers),
        min_window=args.min_window,
        region=args.region or None,
        geojson=args.geojson,
        bbox=tuple(args.bbox) if args.bbox else None,
        cache_dir=args.cache,
        download=args.download,
        workers=args.workers,
        allow_dirty=args.allow_dirty,
        gpu=args.gpu,
    )


def cmd_gt(args: argparse.Namespace) -> None:
    from . import gtedit

    bundle = Path(args.bundle)
    try:
        round_name = json.loads(bundle.read_text(encoding="utf-8")).get("round")
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    round_dirs = (
        [Path(d) for d in args.round_dir] if args.round_dir else [Path(args.runs_dir) / "validation" / str(round_name)]
    )
    case_dir = Path(args.case_dir) if args.case_dir else None
    try:
        if args.gt_cmd == "correct":
            sets = {}
            for kv in args.set or []:
                k, sep, v = kv.partition("=")
                if not sep:
                    sys.exit(f"error: --set {kv!r}: expected FIELD=VALUE")
                sets[k.strip()] = v.strip()
            res = gtedit.correct(
                bundle,
                args.case,
                sets=sets,
                decoy=None if args.decoy is None else args.decoy == "yes",
                source=args.source,
                reason=args.reason,
                round_dirs=round_dirs,
                case_dir=case_dir,
                dry_run=args.dry_run,
            )
        else:
            res = gtedit.remove(
                bundle,
                args.cases,
                args.reason,
                manifest_path=args.manifest,
                round_dirs=round_dirs,
                case_dir=case_dir,
                dry_run=args.dry_run,
            )
    except gtedit.GtEditError as e:
        sys.exit(f"error: {e}")
    for ch in res.changes:
        print(ch.line())
    for cid in res.removed:
        print(f"{cid}: removed")
    for n in res.notes:
        print(n)
    for p in res.written:
        print(f"written {p}")
    if res.new_sha256 != res.old_sha256:
        print(f"old commitment: {res.old_sha256}")
        print(f"{'(dry run) ' if args.dry_run else ''}new commitment: {res.new_sha256}  {bundle.name}")
        if not args.dry_run:
            print("Import the bundle into the capture tool (Import round) before exporting this round again.")


def cmd_score(args: argparse.Namespace) -> None:
    from .validation import score

    overrides = {}
    for kv in args.set or []:
        k, _, v = kv.partition("=")
        overrides[k.strip()] = v.strip()
    try:
        report, res = score(
            args.predictions,
            args.ground_truth,
            commitment=args.commitment,
            overrides=overrides,
            analysis=not args.no_analysis,
            figures=not args.no_figures,
            cache_dir=args.cache,
            out_path=args.out,
        )
    except (RuntimeError, ValueError) as e:
        sys.exit(f"error: {e}")
    a = res["aggregate"]
    c = res["commitment"]
    print(f"Commitment: {'verified' if c['ok'] else 'not checked'} (sha256 {c['actual']})")
    for k in (1, 5, 10):
        s, n, (lo, hi) = a[f"success@{k}"]
        print(f"Success@{k}: {s}/{n}" + (f"  (95% CI {lo:.0%}-{hi:.0%})" if n else ""))
    print(f"Report: {report}")


def cmd_regions(args: argparse.Namespace) -> None:
    from . import regions
    from .config import user_data_dir

    if args.regions_cmd == "fetch":
        out = Path(args.out) if args.out else user_data_dir() / "regions"
        gj = regions.fetch_vg250(
            out, user_data_dir() / "downloads" / "vg250", tolerance_m=args.tolerance, keep_download=args.keep_download
        )
        meta = json.loads(gj.with_name(gj.name.removesuffix(".geojson") + ".meta.json").read_text(encoding="utf-8"))
        print(f"Wrote {gj} ({gj.stat().st_size / 1e3:.0f} kB), data status {meta['data_status']}")
        print(f"Attribution: {meta['attribution']}")
        return
    old = geo.Region.from_geojson(args.old, args.region)
    new = geo.Region.from_geojson(args.new, args.region)
    print(
        f"{args.region}: area old {old.geometry.area:.4f}, new {new.geometry.area:.4f} deg^2; "
        f"symmetric difference {old.geometry.symmetric_difference(new.geometry).area / old.geometry.area:.2%}"
    )
    for z in args.zoom:
        diff = regions.compare_masks(old, new, z)
        print(f"z{z}: " + (", ".join(f"{k}: {v}" for k, v in sorted(diff.items())) or "identical"))


def cmd_config(args: argparse.Namespace) -> None:
    from .registry import load_registry

    print("\n".join(args.config.describe()))
    print("\n".join(load_registry().describe()))


def cmd_engines(args: argparse.Namespace) -> None:
    """The registered search engines and strategies."""
    from .engines import DEFAULT_ENGINE, ENGINES
    from .strategies import DEFAULT_STRATEGY, STRATEGIES

    print("Engines (--engine, matcher presets):")
    for e in ENGINES.values():
        default = " (default)" if e.name == DEFAULT_ENGINE else ""
        print(f"{e.name} v{e.version}{default}: {e.status} since {e.since}; matcher {e.matcher}")
        print(f"  {e.purpose}")
        if args.verbose:
            print(f"  params: {json.dumps(e.record()['params'])}")
    print("Strategies (--strategy):")
    for s in STRATEGIES.values():
        default = " (default)" if s.name == DEFAULT_STRATEGY else ""
        em = "; needs the edge map" if s.needs_edgemap else ""
        print(f"{s.name} v{s.version}{default}: {s.status} since {s.since}{em}")
        print(f"  {s.purpose}")
        if args.verbose and s.params:
            print(f"  params: {json.dumps(s.record()['params'])}")


def cmd_gpu(args: argparse.Namespace) -> None:
    """OpenCL platforms and GPUs, the requirements check, the chosen device and its self-test (gpu.py)."""
    from . import gpu

    for line in gpu.report():
        print(line)


def cmd_status(args: argparse.Namespace) -> None:
    """Overview: data locations, region file and its licence, providers, then the cache overview."""
    from .config import region_meta
    from .registry import load_registry

    cfg = args.config
    t = tool_info()
    commit = f", commit {t['git_commit'][:10]}" + (" (dirty)" if t["git_dirty"] else "") if t["git_commit"] else ""
    print(f"maplocate {t['version']}{commit}")
    print(f"config: {cfg.file or 'none'}")
    held = locks.status()
    print(f"locks: {locks.lock_dir()}" + ("" if held else " (none)"))
    for name, state, info in held:
        print(f"  {name}: {state}" + (f", {locks.describe(info)}" if info else ""))
        pj = Path(info.get("run_log", "")) / progress.PROGRESS_JSON if state.startswith("held") else None
        if pj is not None and info.get("run_log") and pj.is_file():
            with contextlib.suppress(OSError, ValueError, KeyError):
                print(f"    progress: {json.loads(pj.read_text(encoding='utf-8'))['line']}")
    regions = cfg["regions"]
    meta = region_meta(regions)
    lic = meta.get("licence", "unknown (no .meta.json)")
    print(f"regions: {regions}\n  licence: {lic}")
    reg = load_registry()
    for lay in reg.layers.values():
        p = lay.provider
        print(
            f"layer {lay.name} ({lay.kind}, {lay.region or '-'}): {p.name}, {p.policy.rate}/s, "
            f"terms checked {p.terms_checked or '-'}"
        )
    print()
    args.cache_cmd, args.layer, args.zoom, args.bbox, args.rate = "status", None, None, None, None
    cmd_cache(args)


def _resolve_paths(args: argparse.Namespace, cfg: Config) -> None:
    """CLI options override the config; afterwards ``args`` holds the resolved paths (as strings)."""
    for key, attr in (("cache_dir", "cache"), ("regions", "geojson"), ("testcases", "testcases")):
        cfg.override(key, getattr(args, attr, None))
    if cfg["providers"] is not None:
        os.environ["MAPLOCATE_PROVIDERS"] = str(cfg["providers"])
    args.config = cfg
    args.cache = str(cfg["cache_dir"])
    args.runs_dir = str(cfg["runs_dir"])
    if hasattr(args, "geojson"):
        args.geojson = str(cfg["regions"])
    if hasattr(args, "testcases"):
        if cfg["testcases"] is None:
            sys.exit("error: no test-case file: pass --testcases or set 'testcases' in maplocate.toml")
        args.testcases = str(cfg["testcases"])


def cmd_synth(args: argparse.Namespace) -> None:
    """Synthetic cases: sample a set (spec + images) or re-render one from its spec."""
    from .synthetic import SynthSet, render_set, sample_set
    from .tiles import TileStore

    if args.synth_cmd == "sample":
        tc = args.config["testcases"]  # default: reference_images/synthetic/<name>, next to the test cases
        base = Path(tc).parent if tc is not None else Path(args.runs_dir)
        out = Path(args.out) if args.out else base / "synthetic" / args.name
        region = geo.Region.from_geojson(args.geojson, args.region) if args.region else None
        sset = sample_set(
            args.name,
            args.n,
            TileStore(args.layer, args.cache, download=False),
            region=region,
            bbox=tuple(args.bbox) if args.bbox else None,
            seed=args.seed,
            angles=tuple(args.angles),
            scales=tuple(args.scales),
            sizes=tuple(args.sizes),
            mirror_rate=args.mirror_rate,
            profile=args.degrade,
            min_structure=args.min_structure,
            max_structure=args.max_structure,
        )
        out.mkdir(parents=True, exist_ok=True)
        spec_path = out / f"{args.name}.cases.toml"
        spec_path.write_text(sset.to_toml(), encoding="utf-8")
        print(f"{len(sset.cases)} cases ({sset.sampling['tries']} locations tried) -> {spec_path}")
    else:
        spec_path = Path(args.spec)
        sset = SynthSet.load(spec_path)
        out = Path(args.out) if args.out else spec_path.parent
    locks.output(out)
    r = render_set(sset, out, args.cache)
    print(
        f"rendered {r['rendered']} images into {r['dir']}"
        + (f"; tiles missing for {r['missing']}" if r["missing"] else "")
    )
    print(f"  benchmark: maplocate benchmark all --testcases {out / 'testcases.toml'}")
    print(
        f"  validate:  maplocate validate {out / f'manifest_{sset.name}.toml'} [--bbox ...]; "
        f"score with {out / f'gt_{sset.name}.json'}"
    )


def cmd_coords(args: argparse.Namespace) -> None:
    if args.kind == "tile2ll":
        lon, lat = geo.tile_to_lonlat(args.a, args.b, args.zoom)
        print(f"lat={lat:.6f} lon={lon:.6f}")
    else:
        fx, fy = geo.lonlat_to_tile(args.b, args.a, args.zoom)
        print(
            f"tile x={int(fx)} y={int(fy)} (fractional {fx:.3f}, {fy:.3f}); "
            f"{geo.meters_per_pixel(args.a, args.zoom):.2f} m/px"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="maplocate", description="Locate an aerial image fragment on WMTS map tiles")
    p.add_argument("--version", action="version", version=f"maplocate {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--cache", default=None, help="tile cache directory (default: see 'maplocate config')")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="scan a region and write per-window best matches to CSV")
    s.add_argument("image")
    s.add_argument("--layer", default="by_dop")
    s.add_argument("--zoom", type=int, default=15)
    s.add_argument("--window", type=int, default=8, help="window size in tiles")
    s.add_argument("--step", type=int, default=None, help="window step in tiles (default: maximal step without gaps)")
    s.add_argument("--region", default="Bayern", help="GeoJSON feature name; '' for none")
    s.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
    s.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    s.add_argument("--out", help="results CSV (existing file = resume)")
    s.add_argument("--download", action="store_true", help="download missing tiles")
    s.add_argument(
        "--workers",
        type=int,
        default=None,
        help=WORKERS_HELP,
    )
    s.add_argument("--gpu", choices=("auto", "on", "off"), default="auto", help=GPU_HELP)
    s.add_argument("--edgemap", nargs="?", const="auto", default=None, help=EDGEMAP_HELP)
    _add_matcher_args(s)
    _add_strategy_args(s)
    _add_run_args(s)
    s.set_defaults(func=cmd_search)

    b = sub.add_parser("benchmark", help="score at ground truth vs random windows")
    b.add_argument("case", nargs="+", help="test case name(s), or 'all' (every case in the test-case file)")
    b.add_argument("--testcases", default=None, help="test-case TOML (default: see 'maplocate config')")
    b.add_argument("--zoom", type=int, default=15)
    b.add_argument("--window", type=int, default=7, help="GT window (tiles); enlarged to the footprint if needed")
    b.add_argument("--null", type=int, default=100, help="number of random windows")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument(
        "--workers",
        type=int,
        default=None,
        help=WORKERS_HELP,
    )
    b.add_argument("--gpu", choices=("auto", "on", "off"), default="auto", help=GPU_HELP)
    b.add_argument("--edgemap", nargs="?", const="auto", default=None, help=EDGEMAP_HELP)
    _add_matcher_args(b)
    _add_run_args(b)
    b.set_defaults(func=cmd_benchmark)

    em = sub.add_parser("edgemap", help="precomputed edge map: build (resumable), status")
    em_sub = em.add_subparsers(dest="edgemap_cmd", required=True)
    for name, help_ in [
        ("build", "build or resume the edge map of a region from the tile cache (no downloads)"),
        ("status", "show an edge map's parameters, extent, progress and size"),
    ]:
        es = em_sub.add_parser(name, help=help_)
        es.add_argument("--layer", default="by_dop")
        es.add_argument("--zoom", type=int, default=15)
        es.add_argument("--out", default=None, help="edge-map directory (default: <cache>/edgemaps/<parameters>)")
        if name == "build":
            es.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
            es.add_argument("--workers", type=int, default=None, help="worker processes (default: cores - 1)")
            _add_run_args(es)
        es.set_defaults(func=cmd_edgemap)

    t = sub.add_parser("top", help="list best windows of a results CSV")
    t.add_argument("results")
    t.add_argument("-n", type=int, default=20)
    t.add_argument("--by", choices=["score", "margin"], default="score")
    t.set_defaults(func=cmd_top)

    r = sub.add_parser("rank", help="rank of the ground-truth window in results files")
    r.add_argument("case")
    r.add_argument("results", nargs="+")
    r.add_argument("--testcases", default=None, help="test-case TOML (default: see 'maplocate config')")
    r.set_defaults(func=cmd_rank)

    rd = sub.add_parser("render", help="save the mosaic of a tile window as an image")
    rd.add_argument("--x0", type=int)
    rd.add_argument("--y0", type=int)
    rd.add_argument("--lat", type=float)
    rd.add_argument("--lon", type=float)
    rd.add_argument("--size", type=int, default=5)
    rd.add_argument("--zoom", type=int, default=15)
    rd.add_argument("--layer", default="by_dop")
    rd.add_argument("--download", action="store_true")
    rd.add_argument("-o", "--out", default="mosaic.jpg")
    rd.add_argument(
        "--no-credit", action="store_true", help="no source note below the image (the data licence asks for one)"
    )
    rd.set_defaults(func=cmd_render)

    pl = sub.add_parser("preload", help="download all tiles of a region into the cache")
    pl.add_argument("--layer", default="by_dop")
    pl.add_argument("--zoom", type=int, default=15)
    pl.add_argument("--region", default="Bayern", help="GeoJSON feature name")
    pl.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
    pl.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    pl.add_argument("--no-ring", action="store_true", help="only tiles with a corner inside the region")
    pl.add_argument("--rate", type=float, default=None, help="requests/s (default: the provider policy, 3)")
    pl.add_argument("--max-requests", type=int, default=0, help="request at most this many tiles in this run")
    pl.add_argument("--retry-errors", action="store_true", help="also retry tiles that failed permanently")
    pl.add_argument("--dry-run", action="store_true", help="only show what would be requested")
    pl.add_argument("--confirm-above", type=int, default=500, help="ask before more requests than this")
    pl.add_argument("--yes", action="store_true", help="do not ask")
    pl.set_defaults(func=cmd_preload)

    c = sub.add_parser("clean-cache", help="delete empty / blank tiles from the cache")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(func=cmd_clean_cache)

    ca = sub.add_parser("cache", help="tile cache index: status, scan, verify, coverage map")
    ca_sub = ca.add_subparsers(dest="cache_cmd", required=True)
    for name, help_ in [
        ("status", "overview of the cache, or one layer/zoom against a region (needed = inside + ring)"),
        ("scan", "build or update the index from the zoom folders (os.scandir; seconds per folder)"),
        ("verify", "compare the index with the zoom folders; --repair updates it, --decode checks every tile"),
        ("map", "coverage map: one pixel per tile"),
    ]:
        cs = ca_sub.add_parser(name, help=help_)
        cs.add_argument("--layer", default=None)
        cs.add_argument("--zoom", type=int, default=None)
        if name in ("status", "map"):
            cs.add_argument("--region", default="Bayern", help="GeoJSON feature name; '' for none")
            cs.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
            cs.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
        if name == "status":
            cs.add_argument("--rate", type=float, default=None, help="download rate (tiles/s) for the estimate")
        if name == "verify":
            cs.add_argument("--repair", action="store_true", help="update the index where it differs")
            cs.add_argument("--decode", action="store_true", help="decode every tile: corrupt flag, black fraction")
            cs.add_argument("--only-unchecked", action="store_true", help="with --decode: skip tiles decoded before")
        if name == "map":
            cs.add_argument("-o", "--out", default=None)
            cs.add_argument("--scale", type=int, default=1, help="pixels per tile")
        cs.set_defaults(func=cmd_cache)

    cp = sub.add_parser("capture", help="start the validation fragment capture tool (local web page)")
    cp.add_argument("--host", default="127.0.0.1")
    cp.add_argument("--port", type=int, default=8765)
    cp.add_argument(
        "--static-dir", default=None, help="directory of the capture page (default: tools/fragment_capture)"
    )
    cp.add_argument("--no-browser", action="store_true", help="do not open a browser")
    cp.set_defaults(func=cmd_capture)

    v = sub.add_parser("validate", help="blind validation: run all cases of a round manifest, write frozen predictions")
    v.add_argument("manifest", help="manifest_<round>.toml (images next to it)")
    v.add_argument("--edgemap", nargs="?", const="auto", default=None, help=EDGEMAP_HELP)
    v.add_argument("--out-dir", default=None, help="default runs/validation/<round>")
    v.add_argument("--min-window", type=int, default=16, help="minimum window size in tiles")
    v.add_argument("--region", default="Bayern", help="GeoJSON feature name; '' for none")
    v.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
    v.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="restrict the scan (tests only)",
    )
    v.add_argument("--download", action="store_true", help="download missing tiles")
    v.add_argument(
        "--workers",
        type=int,
        default=None,
        help=WORKERS_HELP,
    )
    v.add_argument("--gpu", choices=("auto", "on", "off"), default="auto", help=GPU_HELP)
    v.add_argument(
        "--cases", default=None, help="comma-separated case ids (partial run; predictions marked incomplete)"
    )
    v.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (recorded)")
    _add_matcher_args(v)
    _add_strategy_args(v)
    _add_run_args(v)
    v.set_defaults(func=cmd_validate)

    sc = sub.add_parser("score", help="score frozen predictions against the revealed ground-truth bundle")
    sc.add_argument("predictions", help="predictions.json written by 'validate'")
    sc.add_argument("ground_truth", help="gt_<round>.json bundle from the capture tool")
    sc.add_argument("--commitment", default=None, help="expected SHA-256 (hex) or the gt_<round>.sha256.txt file")
    sc.add_argument(
        "--set",
        action="append",
        metavar="ATTR=VALUE",
        help="override a GT attribute for all cases (round log), e.g. overlays=none",
    )
    sc.add_argument("--no-analysis", action="store_true", help="skip the truth-pose score (needs the tile cache)")
    sc.add_argument("--no-figures", action="store_true", help="skip the overlay figures")
    sc.add_argument("--out", default=None, help="report path (default: score.md next to the predictions)")
    sc.set_defaults(func=cmd_score)

    gt = sub.add_parser("gt", help="correct a validation round's ground truth before its run")
    gt_sub = gt.add_subparsers(dest="gt_cmd", required=True)
    gc = gt_sub.add_parser("correct", help="change attributes of a case (not its pose); logged, commitment recomputed")
    gr = gt_sub.add_parser("remove", help="drop invalid cases from the bundle and the manifest, recorded as removed")
    for g_ in (gc, gr):
        g_.add_argument("bundle", help="gt_<round>.json")
        g_.add_argument(
            "--round-dir",
            action="append",
            default=None,
            help="output directory of the round, checked for predictions (default: <runs>/validation/<round>)",
        )
        g_.add_argument(
            "--case-dir", default=None, help="folder of the <id>.gt.json files (default: next to the bundle)"
        )
        g_.add_argument("--dry-run", action="store_true", help="show the changes, write nothing")
        g_.set_defaults(func=cmd_gt)
    gc.add_argument("case", help="case id")
    gc.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="land_cover, season, overlays, notes, imagery_date, source_name or attribution; empty clears",
    )
    gc.add_argument("--decoy", choices=["yes", "no"], default=None)
    gc.add_argument(
        "--source",
        default=None,
        help="screenshot source and its licence: google_maps, google_earth, apple, bing, esri, mapbox, other",
    )
    gc.add_argument("--reason", default=None, help="recorded with the correction")
    gr.add_argument("cases", nargs="+", help="case ids")
    gr.add_argument("--reason", required=True, help="why the case is invalid (recorded; no place names)")
    gr.add_argument("--manifest", default=None, help="default: manifest_<round>.toml next to the bundle")

    st = sub.add_parser("status", help="overview: data locations, regions licence, providers, cache")
    st.add_argument("--region", default="Bayern", help="GeoJSON feature name; '' for none")
    st.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
    st.set_defaults(func=cmd_status)

    rg = sub.add_parser("regions", help="region boundaries: fetch from the official source, compare")
    rg_sub = rg.add_subparsers(dest="regions_cmd", required=True)
    rf = rg_sub.add_parser("fetch", help="download BKG VG250 (one ~70 MB file) and convert the states to GeoJSON")
    rf.add_argument("product", choices=["vg250"])
    rf.add_argument("--out", default=None, help="output folder (default: <user data dir>/regions)")
    rf.add_argument("--tolerance", type=float, default=25.0, help="simplification in metres")
    rf.add_argument("--keep-download", action="store_true", help="keep the downloaded zip and GeoPackage")
    rf.set_defaults(func=cmd_regions)
    rc = rg_sub.add_parser("compare", help="tiles whose inside / ring / outside relation differs between two files")
    rc.add_argument("old")
    rc.add_argument("new")
    rc.add_argument("--region", default="Bayern")
    rc.add_argument("--zoom", type=int, nargs="+", default=[14, 15])
    rc.set_defaults(func=cmd_regions)

    sy = sub.add_parser("synth", help="synthetic test cases from the tile cache (known pose, degraded)")
    sy_sub = sy.add_subparsers(dest="synth_cmd", required=True)
    ss = sy_sub.add_parser("sample", help="draw a new set: spec <name>.cases.toml + images + testcases/manifest/GT")
    ss.add_argument("name", help="set name, e.g. syn1 (also the 'round' of its manifest)")
    ss.add_argument("--n", type=int, default=20)
    ss.add_argument("--seed", type=int, default=0)
    ss.add_argument("--layer", default="by_dop")
    ss.add_argument("--region", default="Bayern", help="GeoJSON feature name; '' for none")
    ss.add_argument("--geojson", default=None, help="region GeoJSON (default: the packaged state boundaries)")
    ss.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    ss.add_argument("--angles", type=float, nargs=2, default=(0.0, 360.0), metavar=("MIN", "MAX"))
    ss.add_argument("--scales", type=float, nargs=2, default=(1.0, 1.6), metavar=("MIN", "MAX"), help="log-uniform")
    ss.add_argument("--sizes", type=int, nargs=2, default=(300, 600), metavar=("MIN", "MAX"), help="long side, px")
    ss.add_argument("--mirror-rate", type=float, default=0.0)
    ss.add_argument("--degrade", default="light", choices=["none", "light", "strong"])
    ss.add_argument(
        "--min-structure", type=float, default=0.3, help="min long-line density of a case (0: keep structureless ones)"
    )
    ss.add_argument(
        "--max-structure", type=float, default=None, help="max long-line density (a set of hard, structureless cases)"
    )
    ss.add_argument("--out", default=None, help="output dir (default: synthetic/<name> next to the test cases)")
    ss.set_defaults(func=cmd_synth)
    sr = sy_sub.add_parser("render", help="(re)render a set from its spec file")
    sr.add_argument("spec", help="<name>.cases.toml")
    sr.add_argument("--out", default=None, help="output directory (default: next to the spec)")
    _add_run_args(sr)
    sr.set_defaults(func=cmd_synth)

    en = sub.add_parser("engines", help="list the search engines (name, version, status, purpose)")
    en.add_argument("-v", "--verbose", action="store_true", help="also the resolved parameters")
    en.set_defaults(func=cmd_engines)

    gp = sub.add_parser("gpu", help="GPU backend: OpenCL devices, requirements check, self-test (--gpu auto|on)")
    gp.set_defaults(func=cmd_gpu)

    cf = sub.add_parser("config", help="show the data locations and where each one comes from")
    cf.set_defaults(func=cmd_config)

    for kind, help_, a, b_ in [
        ("tile2ll", "tile coords -> lat/lon", "x", "y"),
        ("ll2tile", "lat/lon -> tile coords", "lat", "lon"),
    ]:
        k = sub.add_parser(kind, help=help_)
        k.add_argument("a", type=float, metavar=a)
        k.add_argument("b", type=float, metavar=b_)
        k.add_argument("--zoom", type=int, default=15)
        k.set_defaults(func=cmd_coords, kind=kind)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # a Windows console (cp1252) must not crash on e.g. '≈'
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        cfg = load_config()
    except (OSError, ValueError) as e:
        sys.exit(f"error: config: {e}")
    _resolve_paths(args, cfg)
    try:
        if _is_heavy(args):
            # one heavy run per machine, then its log
            locks.configure(args.wait)
            args.lock_state = locks.machine(args.allow_parallel)
            args.run_log = runlog.start(runlog.default_dir(Path(args.runs_dir), args.command))
            locks.annotate_machine(run_log=str(args.run_log.parent))
            log.info("Run log: %s", args.run_log.parent)
        args.func(args)
    except locks.LockHeld as e:
        hint = "; --wait starts after it" + (", --allow-parallel runs anyway" if e.path.name == locks.MACHINE else "")
        sys.exit(f"error: {e}{hint if e.path.name != locks.OUTPUT else ''}")
    finally:
        progress.end()
        locks.release_all()


def _add_run_args(p: argparse.ArgumentParser) -> None:
    """Options of the heavy commands: what to do when another heavy run holds the machine."""
    p.add_argument("--wait", action="store_true", help="wait until another heavy run (or the GPU) is free")
    p.add_argument(
        "--allow-parallel",
        action="store_true",
        help="run although another heavy run is active (timings not comparable; never two writers on one output)",
    )


def _is_heavy(args: argparse.Namespace) -> bool:
    """The commands that run worker pools for minutes to days."""
    return (
        args.command in ("search", "benchmark", "validate")
        or (args.command == "edgemap" and args.edgemap_cmd == "build")
        or (args.command == "synth" and args.synth_cmd == "render")
    )


if __name__ == "__main__":
    main()

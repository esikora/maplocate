"""Sliding-window search of a reference over a region of map tiles."""

from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing
import signal
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from typing import Any

from . import progress, runlog
from .geo import TILE_SIZE, Region, TileBox
from .matchers.base import Match, Matcher
from .matchers.spec import MatcherSpec
from .results import ResultRecord
from .tiles import TileStore, build_mosaic

log = logging.getLogger(__name__)


def auto_step(window_tiles: int, footprint_px: int) -> int:
    """Largest step (tiles) such that consecutive windows overlap by at least the reference footprint."""
    overlap = math.ceil(footprint_px / TILE_SIZE)
    if overlap >= window_tiles:
        raise ValueError(
            f"Window of {window_tiles} tiles is too small for a reference footprint of "
            f"{footprint_px}px ({overlap} tiles); use a window of at least {overlap + 1} tiles"
        )
    return window_tiles - overlap


def plan_windows(
    area: TileBox,
    window_tiles: int,
    step_tiles: int,
    region: Region | None = None,
) -> list[TileBox]:
    """Windows covering ``area`` (row-major), skipping windows that do not touch ``region``."""
    out = []
    for y in range(area.y0, area.y1, step_tiles):
        for x in range(area.x0, area.x1, step_tiles):
            box = TileBox(x, y, window_tiles, window_tiles, area.zoom)
            if region is None or region.intersects_box(box):
                out.append(box)
    return out


def match_window(
    store: TileStore | None, matcher: Matcher, box: TileBox, min_coverage: float = 0.5, edgemap=None
) -> ResultRecord | None:
    """Best match in one window: from the tiles (``store``), or from the precomputed edge map (``edgemap``, an
    :class:`~maplocate.edgemap.EdgeMapStore`; ``min_coverage`` is then the share of valid pixels, not of tiles)."""
    if edgemap is not None:
        if edgemap.coverage(box) < min_coverage:
            return None
        m = matcher.match_source(edgemap.source(box))
    else:
        mosaic = build_mosaic(store, box, min_coverage=min_coverage)
        if mosaic is None:
            return None
        m = matcher.match(mosaic.image, mosaic.valid)
    return None if m is None else match_record(box, m)


#: windows per work item on the edge map: the coarse stage applies each template spectrum to the whole block, so a
#: worker holds the block's spectra instead of a cache of all template spectra
WINDOW_BLOCK = 8


def window_block(n_windows: int, workers: int) -> int:
    """Windows per block: :data:`WINDOW_BLOCK`, fewer for few windows, so that every worker gets about 4 blocks."""
    return max(1, min(WINDOW_BLOCK, n_windows // (4 * max(1, workers))))


def plan_search_workers(requested: int | None, matcher, window_tiles: int, edgemap: bool, gpu: str | None = None):
    """The worker plan (``resources.plan_workers``) for windows of ``window_tiles`` tiles with this matcher: in blocks
    of :data:`WINDOW_BLOCK` on the edge map, one at a time from tiles. Logged together with the GPU worker that runs
    the coarse stage on top of the CPU workers (``gpu``: its device, None for none); the caller records
    ``plan.record()``."""
    from .resources import plan_workers

    block = WINDOW_BLOCK if edgemap else 1
    plan = plan_workers(requested, matcher.memory_mb(window_tiles, block, mosaic=not edgemap))
    log.info("Workers: %s", plan.summary(gpu))
    return plan


def match_windows(
    matcher, edgemap, boxes: list[TileBox], min_coverage: float = 0.5
) -> list[tuple[TileBox, ResultRecord | None]]:
    """:func:`match_window` on the edge map for a block of windows at once (``CoarseToFineMatcher.match_sources``)."""
    ok = [b for b in boxes if edgemap.coverage(b) >= min_coverage]
    found = dict(zip(ok, matcher.match_sources([edgemap.source(b) for b in ok]), strict=True))
    return [(b, None if (m := found.get(b)) is None else match_record(b, m)) for b in boxes]


def match_record(box: TileBox, m) -> ResultRecord:
    """The record of a match ``m`` (box px) found in ``box``."""
    lon, lat = box.pixel_to_lonlat(m.x, m.y)
    level = float(m.extra.get("level", 1.0))
    shear = float(m.extra.get("shear", math.nan))
    mirrored = bool(m.extra.get("mirrored", False))
    return ResultRecord(
        box.x0, box.y0, box.w, box.h, box.zoom, m.score, m.margin, lon, lat, m.angle, m.scale, level, shear, mirrored
    )


@dataclass(frozen=True)
class Candidate:
    """A coarse candidate in global pixel coordinates of its zoom (tile index × 256 + px), for strategies that pool
    the candidates of all windows. ``window`` is the window that produced it."""

    score: float
    gx: float
    gy: float
    angle: float
    scale: float
    level: float
    margin: float
    window: TileBox
    mirrored: bool = False


def coarse_window(matcher, edgemap, box: TileBox, k: int, min_coverage: float = 0.5) -> list[Candidate]:
    """S1: the coarse stage alone in one window of the edge map; up to ``k`` candidates."""
    return coarse_windows(matcher, edgemap, [box], k, min_coverage)[0][1]


def coarse_windows(
    matcher, edgemap, boxes: list[TileBox], k: int, min_coverage: float = 0.5
) -> list[tuple[TileBox, list[Candidate]]]:
    """:func:`coarse_window` for a block of windows at once (``CoarseToFineMatcher.coarse_sources``)."""
    ok = [b for b in boxes if edgemap.coverage(b) >= min_coverage]
    found = dict(zip(ok, matcher.coarse_sources([edgemap.source(b) for b in ok], k), strict=True))
    out = []
    for box in boxes:
        cands = []
        for c in found.get(box, []):
            gx, gy = box.x0 * TILE_SIZE + c.x, box.y0 * TILE_SIZE + c.y
            level, mirrored = float(c.extra.get("level", 1.0)), bool(c.extra.get("mirrored", False))
            cands.append(Candidate(c.score, gx, gy, c.angle, c.scale, level, c.margin, box, mirrored))
        out.append((box, cands))
    return out


def candidate_box(c: Candidate, footprint_px: int, zoom: int, margin_px: int = 64) -> TileBox:
    """The tiles around a candidate that hold its whole refinement crop (half the footprint + a margin)."""
    half = footprint_px / 2 + margin_px
    tx0, ty0 = math.floor((c.gx - half) / TILE_SIZE), math.floor((c.gy - half) / TILE_SIZE)
    tx1, ty1 = math.floor((c.gx + half) / TILE_SIZE) + 1, math.floor((c.gy + half) / TILE_SIZE) + 1
    return TileBox(tx0, ty0, tx1 - tx0, ty1 - ty0, zoom)


def refine_candidate(matcher, edgemap, c: Candidate) -> ResultRecord | None:
    """S3: the matcher's refinement (grid + ECC) of one pooled candidate, on the edge map around it."""
    box = candidate_box(c, matcher.footprint_px(), edgemap.extent.zoom)
    x, y = c.gx - box.x0 * TILE_SIZE, c.gy - box.y0 * TILE_SIZE
    extra = {"level": c.level, "mirrored": c.mirrored}
    cand = Match(score=c.score, x=x, y=y, angle=c.angle, scale=c.scale, margin=c.margin, extra=extra)
    m = matcher.refine(None, None, cand, edgemap.source(box))
    return None if m is None else match_record(box, m)


# -- worker-process plumbing -------------------------------------------------
_worker: tuple[TileStore | None, Matcher, float, Any] | None = None


def _start_correlator():
    """The GPU worker's correlator, closed when the worker exits normally (it waits for its queue and frees the GPU;
    needs "spawn", ``new_pool``)."""
    import atexit

    from .gpu import GpuCorrelator

    correlator = GpuCorrelator()
    atexit.register(correlator.close)
    return correlator


def _init_worker(
    layer: str,
    cache_dir: str,
    download: bool,
    spec: MatcherSpec,
    min_coverage: float,
    share: float = 1.0,
    edgemap: str | None = None,
    gpu: bool = False,
) -> None:
    import cv2

    runlog.attach_worker("gpu" if gpu else "cpu")
    t0 = time.perf_counter()
    cv2.setNumThreads(1)
    global _worker
    if edgemap is not None:
        from .edgemap import EdgeMapStore

        matcher = spec.build()
        if gpu:  # the GPU worker: the circle coarse stage's max over hypotheses on the GPU (gpu.py)
            matcher.use_gpu(_start_correlator())
        _worker = (None, matcher, min_coverage, EdgeMapStore(edgemap))
        log.debug("worker ready in %.1f s (edge map, %s)", time.perf_counter() - t0, "GPU" if gpu else "CPU")
        return
    # share: each worker downloads at its part of the provider rate, so the pool stays at the provider rate
    _worker = (TileStore(layer, cache_dir, download, share=share), spec.build(), min_coverage, None)


@runlog.watched
def _work(box: TileBox) -> tuple[TileBox, ResultRecord | None]:
    assert _worker is not None
    store, matcher, cov, em = _worker
    try:
        return box, match_window(store, matcher, box, cov, em)
    except Exception as e:  # keep the scan alive
        log.warning("Window %s failed: %s", box, e)
        return box, None


@runlog.watched
def _coarse_work(k: int, box: TileBox) -> tuple[TileBox, list[Candidate] | None]:
    """None = the window failed (it is not marked done, so a resumed run tries it again)."""
    assert _worker is not None
    _store, matcher, cov, em = _worker
    try:
        return box, coarse_window(matcher, em, box, k, cov)
    except Exception as e:
        log.warning("Window %s failed: %s", box, e)
        return box, None


def _memory_note(what: str, n: int) -> None:
    """A worker's working set after a block, DEBUG."""
    from .resources import process_memory_mb

    mb = process_memory_mb()
    log.debug("%s of %d windows done, working set %s MB", what, n, "?" if mb is None else f"{mb:.0f}")


@runlog.watched
def _work_block(boxes: tuple[TileBox, ...]) -> tuple[tuple[TileBox, ...], list[tuple[TileBox, ResultRecord | None]]]:
    """A block of windows (edge map); if the block fails, its windows one at a time, so one bad window loses only
    itself."""
    assert _worker is not None
    _store, matcher, cov, em = _worker
    if em is not None:
        try:
            out = match_windows(matcher, em, list(boxes), cov)
            _memory_note("block", len(boxes))
            return boxes, out
        except Exception as e:
            log.warning("Block of %d windows from %s failed (%s); one window at a time", len(boxes), boxes[0], e)
    return boxes, [_work(b) for b in boxes]


@runlog.watched
def _coarse_work_block(k: int, boxes: tuple[TileBox, ...]) -> tuple[tuple[TileBox, ...], list]:
    """S1 for a block of windows; on failure one window at a time (a failed window's None is not marked done)."""
    assert _worker is not None
    _store, matcher, cov, em = _worker
    try:
        out = coarse_windows(matcher, em, list(boxes), k, cov)
        _memory_note("S1 block", len(boxes))
        return boxes, out
    except Exception as e:
        log.warning("Block of %d windows from %s failed (%s); one window at a time", len(boxes), boxes[0], e)
    return boxes, [_coarse_work(k, b) for b in boxes]


@runlog.watched
def _coarse_matches_block(boxes: tuple[TileBox, ...]) -> tuple[tuple[TileBox, ...], list]:
    """The GPU worker's part of :func:`gpu_pipeline`: the coarse candidates (window px) of a block of edge-map
    windows; ``[]`` for a window below the coverage threshold. If the block fails (an OpenCL error, which leaves the
    context unusable, or anything else), the error text instead of the list: the pipeline then runs this block and
    every later one on the CPU workers."""
    assert _worker is not None
    _store, matcher, cov, em = _worker
    try:
        ok = [b for b in boxes if em.coverage(b) >= cov]
        found = dict(zip(ok, matcher.coarse_sources([em.source(b) for b in ok], matcher.top_k), strict=True))
        _memory_note("GPU block", len(boxes))
        return boxes, [(b, found.get(b, [])) for b in boxes]
    except Exception as e:
        log.exception("Block of %d windows from %s failed on the GPU worker", len(boxes), boxes[0])
        return boxes, f"{type(e).__name__}: {e}"


@runlog.watched
def _refine_window_work(item: tuple[TileBox, list[Match]]) -> tuple[TileBox, ResultRecord | None]:
    """A CPU worker's part of :func:`gpu_pipeline`: the window's result from its coarse candidates."""
    assert _worker is not None
    box, cands = item
    _store, matcher, _cov, em = _worker
    try:
        m = matcher.refine_window(em.source(box), cands)
        return box, None if m is None else match_record(box, m)
    except Exception as e:
        log.warning("Window %s failed: %s", box, e)
        return box, None


@runlog.watched
def _refine_work(c: Candidate) -> tuple[Candidate, ResultRecord | None]:
    assert _worker is not None
    _store, matcher, _cov, em = _worker
    try:
        return c, refine_candidate(matcher, em, c)
    except Exception as e:
        log.warning("Candidate %s failed: %s", c, e)
        return c, None


class PoolStalled(Exception):
    """No worker delivered a result for ``stall_timeout`` seconds."""


#: Seconds without any finished window before the pool counts as hung. A window takes seconds from the cache; with
#: downloads at the worker's share of the provider rate (256 tiles, 1 request/s) plus backoff it can take minutes.
STALL_TIMEOUT = 1800.0


def _pool_procs(ex: ProcessPoolExecutor) -> dict[int, Any]:
    """The pool's worker processes by PID (private, but the only handle before 3.14; empty if unavailable)."""
    return dict(getattr(ex, "_processes", None) or {})


def _exit_code(code: int | None, windows: bool = sys.platform == "win32") -> str:
    """A worker's exit code for the log: Windows NTSTATUS codes in hex (0xC0000005 = access violation); on POSIX a
    negative code is the signal that ended the worker (-11 = SIGSEGV)."""
    if code is None:
        return "running"
    if windows:
        return f"0x{code & 0xFFFFFFFF:08X}" if code < 0 or code > 255 else str(code)
    if code < 0:
        try:
            return f"signal {-code} ({signal.Signals(-code).name})"
        except ValueError:
            return f"signal {-code}"
    return str(code)


def describe_workers(procs: dict[int, Any]) -> str:
    """``pid 123 exit 1, pid 456 running``: which workers of a broken pool died, and how.
    On Windows 0xC0000005 is an access violation (a native crash)."""
    parts = []
    for pid, proc in sorted(procs.items()):
        with contextlib.suppress(Exception):
            parts.append(f"pid {pid} exit {_exit_code(proc.exitcode)}")
    return ", ".join(parts) or "no worker known"


def describe_broken(procs: dict[int, Any], timeout: float = 2.0) -> str:
    """:func:`describe_workers` for a pool that reported a dead worker: waits up to ``timeout`` s until one has an exit
    code. The pool notices the death when the worker's pipe closes, which on Linux can come before the OS reports the
    process as ended; without the wait the dead worker could still read "running" (CI, 2026-11-14)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            if any(proc.exitcode is not None for proc in procs.values()):
                break
        time.sleep(0.02)
    return describe_workers(procs)


def _kill_pool(ex: ProcessPoolExecutor, procs: list | None = None) -> None:
    """Stop a pool whose workers may be hung: shutdown() alone would wait for them forever.

    The workers are terminated first; once they are dead, a full shutdown lets the pool's manager thread finish
    before the next pool starts (starting it earlier crashed ~1 in 6 new pools on Windows with WinError 6).
    """
    if procs is None:  # after shutdown(wait=False) the pool has forgotten them: pass them in
        procs = list((getattr(ex, "_processes", None) or {}).values())  # private, but the only handle before 3.14
    for p in procs:
        with contextlib.suppress(Exception):  # already gone
            p.terminate()
    for p in procs:
        p.join(10)
    ex.shutdown(wait=not any(p.is_alive() for p in procs), cancel_futures=True)


#: seconds a pool's workers get to exit at its normal end before they are terminated (they need milliseconds)
CLOSE_TIMEOUT = 30.0
#: seconds into a pool's close after which workers still alive are asked for their stacks (runlog.request_dumps)
DUMP_AFTER_S = 10.0
DUMP_WAIT_S = 2.5  # time the asked workers get to write them


def _ask_for_stacks(procs, why: str) -> None:
    """Workers still alive write their stacks into their logs before they are terminated."""
    alive = [p.pid for p in procs if p.is_alive()]
    asked = runlog.request_dumps(alive)
    if asked:
        log.warning("%s: asked pid %s for their stacks (in their logs)", why, ", ".join(map(str, asked)))
        time.sleep(DUMP_WAIT_S)


def _close_pool(ex: ProcessPoolExecutor, timeout: float = 60.0) -> None:
    """Shut a pool down normally (its workers exit and run their atexit handlers); :func:`_kill_pool` only for
    workers still alive after ``timeout`` seconds.

    Never ``shutdown(wait=True)`` while workers are alive: when a worker died while reading the call queue (the
    ``WinError 6``), the others can no longer read the stop signals, and CPython's
    manager thread retries sending them in an endless busy loop (2026-11-15: a reproduction run hung at 100 % CPU in
    ``shutdown_workers``). Terminating the remaining workers ends that loop."""
    procs_by_pid = _pool_procs(ex)
    procs = list(procs_by_pid.values())
    runlog.heartbeat()  # the hang watchdog stays armed while the pool closes
    ex.shutdown(wait=False)
    t0 = time.monotonic()
    asked = False
    while any(proc.is_alive() for proc in procs) and time.monotonic() - t0 < timeout:
        if not asked and time.monotonic() - t0 >= min(DUMP_AFTER_S, timeout / 2):
            _ask_for_stacks(procs, f"Pool workers have not exited {time.monotonic() - t0:.0f} s after shutdown")
            asked = True
        for proc in procs:
            proc.join(0.1)
    if any(proc.is_alive() for proc in procs):
        log.warning(
            "Pool workers did not exit %.0f s after shutdown (%s); terminated", timeout, describe_workers(procs_by_pid)
        )
        _kill_pool(ex, procs)
    else:
        ex.shutdown(wait=True)  # joins the pool's manager thread


def new_pool(workers: int, **kwargs: Any) -> ProcessPoolExecutor:
    """Every process pool of the tool: workers started fresh ("spawn") on every platform, as on Windows.

    Linux defaults to "fork" before Python 3.14: a forked worker inherits the parent's OpenCL context (the GPU
    self-test runs in the main process), which drivers do not support, and it ends with ``os._exit``, skipping the
    ``atexit`` handlers that close the GPU correlator."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), **kwargs)


def _pool_init(initializer: Callable[..., None] | None, initargs: tuple) -> None:
    """Every pool worker: the pool's own initializer, then the run log (a no-op if the initializer attached it)."""
    if initializer is not None:
        initializer(*initargs)
    runlog.attach_worker()


def pool_map(
    fn: Callable[[Any], tuple[Any, Any]],
    items: list,
    workers: int,
    initializer: Callable[..., None] | None = None,
    initargs: tuple = (),
    stall_timeout: float = STALL_TIMEOUT,
    attempts: int = 5,  # under full CPU load a fresh pool on Windows rarely crashes at start (WinError 6)
) -> Iterator[tuple[Any, Any]]:
    """Yield ``fn(item)`` for all items from a process pool, in completion order. ``fn`` returns ``(item, result)``.

    A crashed worker (BrokenProcessPool) or a stalled pool (no result for ``stall_timeout`` s, e.g. workers frozen
    or killed by standby without the pool noticing, 2026-11-11) restarts the pool for the unfinished items.
    RuntimeError after ``attempts`` failed attempts in a row, only the first of which made progress (a multi-day
    scan may stall more often, so an attempt with progress resets the count).
    """
    pending = list(items)
    failures = 0
    while True:
        finished: set = set()
        ex = new_pool(workers, initializer=_pool_init, initargs=(initializer, initargs))
        procs: dict[int, Any] = {}
        try:
            futs: set[Future] = {ex.submit(fn, it) for it in pending}
            procs.update(_pool_procs(ex))
            log.debug("pool of %d workers for %d items: %s", workers, len(pending), describe_workers(procs))
            runlog.heartbeat()
            while futs:
                done, futs = wait(futs, timeout=stall_timeout, return_when=FIRST_COMPLETED)
                if not done:
                    raise PoolStalled
                for f in done:
                    item, res = f.result()
                    finished.add(item)
                    runlog.heartbeat()
                    yield item, res
            _close_pool(ex, CLOSE_TIMEOUT)  # not shutdown(): it can wait forever (see _close_pool)
            runlog.quiet()
            return
        except (BrokenProcessPool, PoolStalled) as e:
            if isinstance(e, PoolStalled):  # a hung pool: its workers' stacks first
                _ask_for_stacks(list(procs.values()), f"Worker pool stalled ({stall_timeout:.0f} s without a result)")
            _kill_pool(ex)
            pending = [w for w in pending if w not in finished]
            failures = 1 if finished else failures + 1  # an attempt with progress starts a new run of failures
            why = "crashed" if isinstance(e, BrokenProcessPool) else f"stalled ({stall_timeout:.0f} s without a result)"
            log.warning(
                "Worker pool %s (%d in a row; %s); restarting for %d items",
                why,
                failures,
                describe_workers(procs),
                len(pending),
            )
            if failures >= attempts:
                break
        except BaseException:  # the consumer stopped (generator closed, KeyboardInterrupt): do not leave workers
            runlog.quiet()
            _kill_pool(ex)
            raise
    runlog.quiet()
    raise RuntimeError(f"Worker pool failed {attempts} times in a row without progress")


@dataclass
class SearchJob:
    layer: str
    cache_dir: str
    download: bool
    spec: MatcherSpec
    min_coverage: float = 0.5
    edgemap: str | None = None  # directory of a precomputed edge map: windows are read from it, not from tiles
    gpu: bool = False  # coarse stage on a GPU worker (edge map and circle coarse stage only; gpu.py)


def job_map(
    job: SearchJob,
    fn: Callable[[Any], tuple[Any, Any]],
    items: list,
    workers: int = 1,
    stall_timeout: float = STALL_TIMEOUT,
) -> Iterator[tuple[Any, Any]]:
    """``fn(item)`` for all items, in this process (``workers`` ≤ 1) or in the shared worker pool, each worker set up
    with the job's matcher and input (``_init_worker``). ``fn`` is a module-level worker function (or a partial)."""
    if workers <= 1:
        _init_worker(job.layer, job.cache_dir, job.download, job.spec, job.min_coverage, 1.0, job.edgemap)
        yield from map(fn, items)
    else:
        initargs = (job.layer, job.cache_dir, job.download, job.spec, job.min_coverage, 1.0 / workers, job.edgemap)
        yield from pool_map(fn, items, workers, _init_worker, initargs, stall_timeout)


def job_map_blocks(
    job: SearchJob,
    fn: Callable[[tuple], tuple[tuple, list[tuple[Any, Any]]]],
    items: list,
    workers: int = 1,
    block: int = 1,
    stall_timeout: float = STALL_TIMEOUT,
) -> Iterator[tuple[Any, Any]]:
    """As :func:`job_map`, with ``block`` consecutive items per work item: ``fn(tuple of items)`` returns
    ``(that tuple, [(item, result), ...])``; yields ``(item, result)`` per item."""
    blocks = [tuple(items[i : i + block]) for i in range(0, len(items), block)]
    if job.gpu:  # one GPU worker runs all blocks (the smart strategy's S1: the coarse stage alone)
        initargs = (job.layer, job.cache_dir, job.download, job.spec, job.min_coverage, 1.0, job.edgemap, True)
        results = pool_map(fn, blocks, 1, _init_worker, initargs, stall_timeout)
    else:
        results = job_map(job, fn, blocks, workers, stall_timeout)
    for _blk, res in results:
        yield from res


def gpu_pipeline(
    job: SearchJob,
    windows: list[TileBox],
    workers: int = 1,
    stall_timeout: float = STALL_TIMEOUT,
    attempts: int = 5,
) -> Iterator[tuple[TileBox, ResultRecord | None]]:
    """``(window, record)`` for every window, as :func:`job_map_blocks` with :func:`_work_block`, split in two: a
    GPU worker runs the coarse stage of each block of :data:`WINDOW_BLOCK` windows (at most 2 blocks queued), and
    ``workers`` CPU workers refine each window's candidates as they arrive.

    If the GPU worker dies, the remaining blocks run on the CPU workers. If a CPU worker dies (on Windows a fresh
    worker rarely crashes at start with WinError 6), the CPU pool is restarted for its
    unfinished items, at most ``attempts`` times in a row without progress, as in :func:`pool_map`. A stalled pool
    ends the run (resumable)."""
    base = (job.layer, job.cache_dir, job.download, job.spec, job.min_coverage)
    parts = PipelineParts(
        gpu_pool=partial(new_pool, 1, initializer=_init_worker, initargs=(*base, 1.0, job.edgemap, True)),
        cpu_pool=partial(new_pool, workers, initializer=_init_worker, initargs=(*base, 1.0 / workers, job.edgemap)),
        coarse=_coarse_matches_block,
        refine=_refine_window_work,
        block=_work_block,
    )
    blocks = [tuple(windows[i : i + WINDOW_BLOCK]) for i in range(0, len(windows), WINDOW_BLOCK)]
    yield from two_pool_pipeline(blocks, parts, stall_timeout, attempts)


@dataclass
class PipelineParts:
    """The pools and worker functions of :func:`two_pool_pipeline` (separate so tests can run it without a GPU).
    ``coarse(block)`` → ``(block, [(item, candidates or [] / None), ...])``; ``refine((item, candidates))`` →
    ``(item, result)``; ``block(block)`` → ``(block, [(item, result), ...])``, the whole job for a block on a CPU
    worker after the GPU worker died."""

    gpu_pool: Callable[[], ProcessPoolExecutor]
    cpu_pool: Callable[[], ProcessPoolExecutor]
    coarse: Callable[[tuple], tuple]
    refine: Callable[[tuple], tuple]
    block: Callable[[tuple], tuple]


def two_pool_pipeline(
    blocks: Iterable[tuple],
    parts: PipelineParts,
    stall_timeout: float = STALL_TIMEOUT,
    attempts: int = 5,
    gpu_attempts: int = 3,
) -> Iterator[tuple[Any, Any]]:
    """The scheduling of :func:`gpu_pipeline`: ``(item, result)`` for every item of every block, in completion
    order; an item without candidates yields ``(item, None)``.

    A GPU worker that dies or reports a failed block is replaced by a new one (a new process and OpenCL context);
    the failed block runs on the CPU workers, so a block that breaks the GPU cannot take down one worker after
    another, and the worker's other queued blocks go to the new worker. After ``gpu_attempts`` failures in a row
    without a GPU block done in between, the remaining blocks run on the CPU workers."""
    from collections import deque

    blocks = deque(blocks)
    cpu_pool = parts.cpu_pool
    gpu_ex = parts.gpu_pool()
    cpu_ex = cpu_pool()
    gpu_procs: dict[int, Any] = {}
    cpu_procs: dict[int, Any] = {}
    pending: dict[Future, tuple[str, Any]] = {}  # future -> (kind, its block, (window, candidates) or block)
    gpu_ok = True
    failures = 0  # CPU pool restarts in a row without progress
    progress = False
    gpu_failures = 0  # GPU worker failures in a row without a GPU block done
    gpu_progress = False
    suspect: dict[tuple, int] = {}  # block -> how often it was on a GPU worker that died

    def gpu_failed(block: tuple, error: str | None = None, blame: bool = True) -> None:
        """The GPU worker reported ``error`` for ``block``, or it died (``error`` None).

        A reported error names its block: that block runs on the CPU workers. A death does not say which of the
        worker's queued blocks was running, so every one of them goes back to the queue, except a block that was on
        a dying worker before: it runs on the CPU workers (a block that kills GPU workers is tried twice at most).
        ``blame`` False: ``block`` was only being submitted to a pool that had broken before."""
        nonlocal gpu_ex, gpu_procs, gpu_ok, gpu_failures, gpu_progress
        why = f"failed ({error})" if error else f"died ({describe_broken(gpu_procs)})"
        involved = [block] if blame and not error else []
        for f, (k, it) in list(pending.items()):  # the worker's other queued blocks
            if k == "gpu":
                del pending[f]
                involved.append(it)
        to_cpu = [block] if error else []
        for b in involved:
            suspect[b] = suspect.get(b, 0) + 1
            (to_cpu if suspect[b] >= 2 else blocks).append(b)
        if not blame:
            blocks.appendleft(block)
        _close_pool(gpu_ex, timeout=10)  # dead already, or alive with a context that is not reused
        gpu_failures = 1 if gpu_progress else gpu_failures + 1
        gpu_progress = False
        cpu_note = f"; {len(to_cpu)} block(s) on the CPU workers" if to_cpu else ""
        if gpu_failures >= gpu_attempts:
            log.warning(
                "The GPU worker %s (%d in a row); the remaining windows run on the CPU workers", why, gpu_failures
            )
            gpu_ok = False
        else:
            log.warning("The GPU worker %s (%d in a row); a new GPU worker takes over%s", why, gpu_failures, cpu_note)
            gpu_ex, gpu_procs = parts.gpu_pool(), {}
        for b in to_cpu:
            submit_cpu("block", b)

    def submit_cpu(kind: str, item: Any) -> None:
        fn = parts.refine if kind == "refine" else parts.block
        try:
            fut = cpu_ex.submit(fn, item)
        except BrokenProcessPool:  # the pool broke after its last result was read: restart it now
            restart_cpu(kind, item)
            return
        pending[fut] = (kind, item)
        cpu_procs.update(_pool_procs(cpu_ex))

    def feed() -> None:
        while gpu_ok and blocks and sum(1 for k, _ in pending.values() if k == "gpu") < 2:
            b = blocks.popleft()
            try:
                pending[gpu_ex.submit(parts.coarse, b)] = ("gpu", b)
            except BrokenProcessPool:  # the GPU pool broke after its last result was read
                gpu_failed(b, blame=False)
                continue
            gpu_procs.update(_pool_procs(gpu_ex))
        if not gpu_ok:
            while blocks:
                submit_cpu("block", blocks.popleft())

    def restart_cpu(kind: str, item: Any) -> None:
        """The CPU pool broke: a new pool for the item that failed and every other unfinished CPU item."""
        nonlocal cpu_ex, cpu_procs, failures, progress
        redo = [(kind, item)]
        for f, (k, it) in list(pending.items()):
            if k != "gpu":
                del pending[f]
                redo.append((k, it))
        failures = 1 if progress else failures + 1
        log.warning(
            "A CPU worker died (%d in a row; %s); restarting the CPU pool for %d items",
            failures,
            describe_broken({**cpu_procs, **_pool_procs(cpu_ex)}),  # also a worker spawned after the last submit
            len(redo),
        )
        _kill_pool(cpu_ex)
        if failures >= attempts:
            raise RuntimeError(f"CPU worker pool failed {attempts} times in a row without progress")
        progress = False
        cpu_ex, cpu_procs = cpu_pool(), {}
        for k, it in redo:
            submit_cpu(k, it)

    try:
        feed()
        log.info("GPU worker: %s", describe_workers(gpu_procs))
        while pending:
            runlog.heartbeat()
            done, _ = wait(pending, timeout=stall_timeout, return_when=FIRST_COMPLETED)
            if not done:
                raise PoolStalled
            for f in done:
                if f not in pending:  # dropped by a CPU pool restart in this round
                    continue
                kind, item = pending.pop(f)
                if kind == "gpu":
                    try:
                        _boxes, res = f.result()
                    except BrokenProcessPool:
                        gpu_failed(item)
                        continue
                    if isinstance(res, str):  # the block failed on the GPU worker
                        gpu_failed(item, res)
                        continue
                    gpu_progress = True
                    for box, cands in res:
                        if cands:
                            submit_cpu("refine", (box, cands))
                        else:
                            yield box, None
                    continue
                try:
                    r = f.result()
                except BrokenProcessPool:
                    restart_cpu(kind, item)
                    continue
                progress = True
                if kind == "refine":
                    yield r
                else:
                    yield from r[1]
            feed()
    except BaseException:
        runlog.quiet()
        _kill_pool(gpu_ex)
        _kill_pool(cpu_ex)
        raise
    _close_pool(gpu_ex)  # the GPU worker exits normally and frees its context (atexit); killed only if it hangs
    _close_pool(cpu_ex, CLOSE_TIMEOUT)
    runlog.quiet()


def run_search(
    job: SearchJob,
    windows: Iterable[TileBox],
    on_result: Callable[[ResultRecord], None],
    workers: int = 1,
    progress_every: int = 100,
    stall_timeout: float = STALL_TIMEOUT,
) -> int:
    """Match all windows, calling ``on_result`` for each window that produced a match. Returns #windows done.

    With several workers, results arrive in completion order, and a hung pool is restarted (``pool_map``).
    """
    windows = list(windows)
    t0 = time.time()
    done = 0
    progress.stage("windows", len(windows))
    if job.edgemap and job.gpu:  # coarse stage on the GPU worker, refinement on the CPU workers
        results = gpu_pipeline(job, windows, workers, stall_timeout)
    elif job.edgemap:  # blocks of windows
        results = job_map_blocks(job, _work_block, windows, workers, window_block(len(windows), workers), stall_timeout)
    else:
        results = job_map(job, _work, windows, workers, stall_timeout)
    for _, rec in results:
        done += 1
        if rec is not None:
            on_result(rec)
        progress.step()
        if done % progress_every == 0 or done == len(windows):  # the throttled progress line is progress.py's
            el = time.time() - t0
            eta = el / done * (len(windows) - done)
            log.debug("%d/%d windows, %.0fs elapsed, ETA %.0f min", done, len(windows), el, eta / 60)
    return done

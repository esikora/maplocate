"""Progress of a long run: its size and a first estimate at the start, a measured estimate once
data exists, throttled progress lines with time left and end time, and ``progress.json`` for Claude Code and
``maplocate status``.

One :class:`Run` per heavy command (``begin``); the inner loops report through the module functions (``case``,
``stage``, ``step``, ``case_done``), which are no-ops without a run, so library code and tests need no plumbing.

- **Lines** (INFO: console and main log): at most one per :data:`MIN_INTERVAL_S`, at least one per
  :data:`MAX_SILENCE_S` (a timer thread), and one at every case or stage boundary.
- **Estimate:** the expected time per case comes from the timing history ``<runs>/timings.jsonl`` (median seconds
  per window for the same strategy and backend; one line per finished stage, :func:`record_timing`), else from a rough
  guess per strategy; after each finished case the rest is scaled by measured / expected of this run.
- **progress.json** in the run log directory, rewritten atomically with every line.
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import runlog

log = logging.getLogger(__name__)


def _now() -> float:
    return time.time()  # the clock of this module (tests replace it)


MIN_INTERVAL_S = 60.0
MAX_SILENCE_S = 600.0
TIMINGS = "timings.jsonl"
PROGRESS_JSON = "progress.json"
#: seconds per window without history (rough guesses on the development machine, GPU coarse stage; CPU x 3);
#: "benchmark" counts cases (windows=1): one case, its truth window plus the null windows
GUESS_S_PER_WINDOW = {"smart": 0.09, "detailed": 0.75, "scan": 0.4, "benchmark": 30.0}
DEFAULT_WINDOWS = 850  # a 16-tile window plan of Bavaria: 650-1059 windows
#: share of the cases auto sends on to detailed without history (calibration 2026-11-15: 16 of 125)
AUTO_DETAILED_SHARE = 0.13


def fmt_duration(s: float) -> str:
    if not math.isfinite(s):
        return "?"
    s = max(0, round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {sec:02d} s" if m < 10 else f"{m} min"
    return f"{sec} s"


def _clock(t: float) -> str:
    if not math.isfinite(t):
        return "?"
    end = datetime.now() + timedelta(seconds=t)
    return end.strftime("%H:%M") if end.date() == datetime.now().date() else end.strftime("%a %H:%M")


# -- the timing history -------------------------------------------------------------------------------------------
def record_timing(runs_dir: Path | str | None, **rec: Any) -> None:
    """One finished stage of a case: ``strategy``, ``backend`` (``gpu`` / ``cpu``), ``windows``, ``seconds``, and
    whatever else identifies it (engine, workers, tool version). Never fatal."""
    if runs_dir is None:
        return
    try:
        p = Path(runs_dir) / TIMINGS
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"time": datetime.now().isoformat(timespec="seconds"), **rec}
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        log.debug("timing history not written: %s", e)


def history(runs_dir: Path | str | None) -> list[dict]:
    if runs_dir is None:
        return []
    p = Path(runs_dir) / TIMINGS
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


@dataclass
class Rate:
    s_per_window: float
    windows: float
    n: int  # history entries it rests on (0: a guess)

    @property
    def case_s(self) -> float:
        return self.s_per_window * self.windows


def rate(hist: list[dict], strategy: str, backend: str) -> Rate:
    """Seconds per window and windows per case for ``strategy`` on ``backend``: the median of the history, else a
    guess (CPU: 3 x the GPU guess)."""
    same = [h for h in hist if h.get("strategy") == strategy and h.get("backend") == backend and h.get("windows")]
    if same:
        spw = statistics.median(h["seconds"] / h["windows"] for h in same)
        return Rate(spw, statistics.median(h["windows"] for h in same), len(same))
    guess = GUESS_S_PER_WINDOW.get(strategy, 0.4) * (1 if backend == "gpu" else 3)
    return Rate(guess, DEFAULT_WINDOWS, 0)


def auto_share(hist: list[dict]) -> float:
    """The share of auto's cases that went on to detailed, from the history (``auto_detailed`` per auto case)."""
    a = [h["auto_detailed"] for h in hist if "auto_detailed" in h]
    return sum(a) / len(a) if len(a) >= 5 else AUTO_DETAILED_SHARE


# -- the run ----------------------------------------------------------------------------------------------------------
@dataclass
class Run:
    command: str
    n_cases: int
    case_low_s: float  # expected time per case: the low and high end, and the expectation
    case_high_s: float
    case_expected_s: float
    basis: str  # what the estimate rests on, for the start block
    runs_dir: Path | None = None
    started: float = field(default_factory=lambda: _now())
    cases_done: int = 0
    case_id: str | None = None
    case_started: float = 0.0
    stage_name: str | None = None
    stage_total: int = 0
    stage_done: int = 0
    stage_t0: float = 0.0
    scale: float = 1.0  # measured / expected of this run's finished cases
    measured_note: bool = False
    _expected_done: float = 0.0
    _actual_done: float = 0.0
    _last_line: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _timer: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    last_warning: str | None = None

    # estimate ---------------------------------------------------------------------------------------------------------
    def left_s(self) -> tuple[float, float, float]:
        """Seconds left (low, expected, high): the rest of the current case plus the cases still to do."""
        rest_cases = max(0, self.n_cases - self.cases_done - (1 if self.case_id else 0))
        frac = self.stage_done / self.stage_total if self.stage_total else 0.0
        cur = 0.0
        if self.case_id:
            if math.isfinite(self.case_expected_s):  # the case's expectation, minus what it has taken so far
                cur = max(0.0, self.case_expected_s * self.scale - (_now() - self.case_started))
            if self.stage_total and frac > 0.05:  # at least the rest of the stage, at its own rate
                cur = max(cur, (_now() - self.stage_t0) / frac * (1 - frac))
        k = self.scale

        def per(v: float) -> float:
            return rest_cases * v * k if math.isfinite(v) else 0.0

        return cur + per(self.case_low_s), cur + per(self.case_expected_s), cur + per(self.case_high_s)

    def line(self) -> str:
        el = _now() - self.started
        low, exp, high = self.left_s()
        where = ""
        if self.case_id is not None:
            where = f"case {self.cases_done + 1}/{self.n_cases} ({self.case_id}" + (
                f", {self.stage_name}" if self.stage_name else ""
            )
            if self.stage_total:
                where += f" {self.stage_done}/{self.stage_total}"
            where += ") | "
        elif self.n_cases:
            where = f"{self.cases_done}/{self.n_cases} cases | "
        left = fmt_duration(exp) if high - low < 60 else f"{fmt_duration(low)} - {fmt_duration(high)}"
        end = _clock(exp) if high - low < 60 else f"{_clock(low)} - {_clock(high)}"
        return f"[{fmt_duration(el)}] {where}{self.percent():.0f} % done | about {left} left, end ~{end}"

    def percent(self) -> float:
        low, exp, high = self.left_s()
        el = _now() - self.started
        return 100.0 * el / (el + exp) if el + exp > 0 else 0.0

    # output -----------------------------------------------------------------------------------------------------------
    def emit(self, force: bool = False) -> None:
        with self._lock:
            now = _now()
            if not force and now - self._last_line < MIN_INTERVAL_S:
                return
            self._last_line = now
            text = self.line()
        log.info("%s", text)
        self.write_json(text)

    def write_json(self, text: str) -> None:
        d = runlog.log_dir()
        if d is None:
            return
        from .resources import available_memory_mb, process_memory_mb

        low, exp, high = self.left_s()
        rec = {
            "command": self.command,
            "pid": os.getpid(),
            "started": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
            "updated": datetime.now().isoformat(timespec="seconds"),
            "line": text,
            "cases_done": self.cases_done,
            "cases_total": self.n_cases,
            "case": self.case_id,
            "stage": self.stage_name,
            "stage_done": self.stage_done,
            "stage_total": self.stage_total,
            "elapsed_s": round(_now() - self.started),
            "left_s": {"low": round(low), "expected": round(exp), "high": round(high)},
            "end": {"low": _clock(low), "expected": _clock(exp), "high": _clock(high)},
            "percent": round(self.percent(), 1),
            "estimate_basis": self.basis,
            "memory_mb": {"free": _r(available_memory_mb()), "main_process": _r(process_memory_mb())},
            "last_warning": self.last_warning,
        }
        try:
            tmp = d / (PROGRESS_JSON + ".tmp")
            tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
            os.replace(tmp, d / PROGRESS_JSON)
        except OSError as e:
            log.debug("progress.json not written: %s", e)

    def _tick(self) -> None:  # at least one line per MAX_SILENCE_S
        while not self._stop.wait(min(30.0, MAX_SILENCE_S / 4)):
            if _now() - self._last_line >= MAX_SILENCE_S:
                self.emit(force=True)

    def start_timer(self) -> None:
        self._timer = threading.Thread(target=self._tick, name="progress", daemon=True)
        self._timer.start()


def _r(v: float | None) -> int | None:
    return None if v is None else round(v)


_run: Run | None = None


def begin(
    command: str,
    n_cases: int,
    strategy: str | None,
    backend: str,
    runs_dir: Path | str | None,
    describe: list[str] | None = None,
    windows: int | None = None,
) -> Run:
    """Start a run: print its size (``describe``: the lines of the start block) and the first estimate."""
    global _run
    hist = history(runs_dir)
    basis, low, exp, high = _case_estimate(hist, strategy, backend, windows)
    run = Run(command, n_cases, low, high, exp, basis, Path(runs_dir) if runs_dir else None)
    for text in describe or []:
        log.info("%s", text)
    if n_cases and math.isfinite(exp):  # e.g. an edge-map build has no estimate per case, only its blocks' rate
        tl, te, th = (n_cases * low, n_cases * exp, n_cases * high)
        span = fmt_duration(te) if th - tl < 60 else f"{fmt_duration(tl)} - {fmt_duration(th)}"
        ends = _clock(te) if th - tl < 60 else f"{_clock(tl)} - {_clock(th)}"
        log.info("Estimate: %s, end %s (%s)", span, ends, basis)
    _run = run
    run._last_line = _now()
    run.write_json(f"started: {n_cases} case(s)")
    run.start_timer()
    return run


def _case_estimate(hist: list[dict], strategy: str | None, backend: str, windows: int | None):
    if strategy == "auto":
        s, d = rate(hist, "smart", backend), rate(hist, "detailed", backend)
        if windows:
            s.windows = d.windows = windows
        share = auto_share(hist)
        basis = _basis([s, d], "smart, then detailed for an expected " + f"{share:.0%} of the cases")
        return basis, s.case_s, s.case_s + share * d.case_s, s.case_s + d.case_s
    if strategy is None:
        return "no estimate per case", math.nan, math.nan, math.nan
    r = rate(hist, strategy, backend)
    if windows:
        r.windows = windows
    return _basis([r], f"{strategy}, {fmt_duration(r.case_s)} per case"), r.case_s, r.case_s, r.case_s


def _basis(rates: list[Rate], what: str) -> str:
    n = min(r.n for r in rates)
    return what + ("; no history yet: rough guess" if n == 0 else f"; from {n}+ earlier runs on this machine")


def current() -> Run | None:
    return _run


def case(case_id: str) -> None:
    """A case starts."""
    r = _run
    if r is None:
        return
    r.case_id, r.case_started = case_id, _now()
    r.stage_name, r.stage_total, r.stage_done = None, 0, 0
    r.emit(force=True)


def stage(name: str, total: int = 0) -> None:
    """A stage of the current case starts (``total``: its units, e.g. windows; 0 = no units)."""
    r = _run
    if r is None:
        return
    r.stage_name, r.stage_total, r.stage_done = name, total, 0
    r.stage_t0 = _now()
    r.emit(force=True)


def step(n: int = 1) -> None:
    r = _run
    if r is None:
        return
    r.stage_done += n
    r.emit()


def warn(text: str) -> None:
    if _run is not None:
        _run.last_warning = f"{datetime.now():%H:%M:%S} {text}"


def case_done(case_id: str | None = None) -> None:
    """The current case is done: the measured time rescales the estimate of the rest."""
    r = _run
    if r is None:
        return
    took = _now() - r.case_started if r.case_id else 0.0
    if r.case_id and math.isfinite(r.case_expected_s) and r.case_expected_s > 0 and took > 5:
        r._expected_done += r.case_expected_s
        r._actual_done += took
        r.scale = r._actual_done / r._expected_done
    r.cases_done += 1
    r.case_id, r.stage_name, r.stage_total, r.stage_done = None, None, 0, 0
    if not r.measured_note and r.cases_done < r.n_cases and r._actual_done:
        r.measured_note = True
        low, exp, high = r.left_s()
        span = fmt_duration(exp) if high - low < 60 else f"{fmt_duration(low)} - {fmt_duration(high)}"
        log.info(
            "Measured after %d case(s) (%s): about %s left, end ~%s",
            r.cases_done,
            fmt_duration(r._actual_done),
            span,
            _clock(exp) if high - low < 60 else f"{_clock(low)} - {_clock(high)}",
        )
    r.emit(force=True)


def end() -> None:
    global _run
    r = _run
    if r is None:
        return
    r._stop.set()
    r.case_id = None
    text = f"done: {r.cases_done}/{r.n_cases} case(s) in {fmt_duration(_now() - r.started)}"
    log.info("%s", text)
    r.write_json(text)
    _run = None

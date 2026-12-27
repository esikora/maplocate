"""Progress of long runs: estimate, throttled lines, progress.json, the timing history."""

from __future__ import annotations

import json
import logging

import pytest

from maplocate import locks, progress, runlog


class _Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(progress, "_now", c)
    return c


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "maplocate.progress"]


def test_durations_read_well():
    assert progress.fmt_duration(42) == "42 s"
    assert progress.fmt_duration(5 * 60 + 7) == "5 min 07 s"
    assert progress.fmt_duration(25 * 60) == "25 min"
    assert progress.fmt_duration(3 * 3600 + 5 * 60) == "3 h 05 min"


def test_the_estimate_comes_from_the_history(tmp_path):
    for s in (60.0, 70.0, 80.0):  # smart: 0.1 s per window, 700 windows
        progress.record_timing(tmp_path, strategy="smart", backend="gpu", windows=s * 10, seconds=s)
    progress.record_timing(tmp_path, strategy="smart", backend="cpu", windows=100, seconds=99)
    hist = progress.history(tmp_path)
    r = progress.rate(hist, "smart", "gpu")
    assert r.n == 3 and r.s_per_window == pytest.approx(0.1) and r.windows == 700
    guess = progress.rate(hist, "detailed", "gpu")
    assert guess.n == 0 and guess.s_per_window == progress.GUESS_S_PER_WINDOW["detailed"]
    assert progress.rate(hist, "detailed", "cpu").s_per_window == 3 * guess.s_per_window
    basis, low, exp, high = progress._case_estimate(hist, "auto", "gpu", 1000)
    assert low == pytest.approx(100.0) and high == pytest.approx(100 + 750)  # smart only .. smart + detailed
    assert exp == pytest.approx(100 + progress.AUTO_DETAILED_SHARE * 750) and "rough guess" in basis


def test_lines_are_throttled_and_never_silent_long(clock, caplog, tmp_path):
    caplog.set_level(logging.INFO, logger="maplocate.progress")
    progress.begin("search", 2, "smart", "gpu", tmp_path, ["Run: test"])
    progress.case("c1")
    progress.stage("S1", 600)
    n0 = len(_lines(caplog))
    for _ in range(300):  # 300 windows in 30 s: no new line before a minute has passed
        clock.t += 0.1
        progress.step()
    assert len(_lines(caplog)) == n0
    clock.t += 31
    progress.step()
    assert len(_lines(caplog)) == n0 + 1
    line = _lines(caplog)[-1]
    assert "case 1/2 (c1, S1 301/600)" in line and "% done" in line and "left, end ~" in line
    progress.case_done()  # a boundary always gives a line, and the measured estimate replaces the first one
    assert any(t.startswith("Measured after 1 case(s)") for t in _lines(caplog))
    progress.end()
    assert _lines(caplog)[-1].startswith("done: 1/2 case(s)")


def test_the_timer_reports_a_long_silence(clock, caplog, tmp_path, monkeypatch):
    caplog.set_level(logging.INFO, logger="maplocate.progress")
    monkeypatch.setattr(progress, "MAX_SILENCE_S", 0.2)
    run = progress.begin("search", 1, "smart", "gpu", tmp_path)
    progress.case("c1")
    clock.t += 1.0  # nothing reported for longer than MAX_SILENCE_S
    n = len(_lines(caplog))
    run._stop.wait(0.3)
    for _ in range(50):
        if len(_lines(caplog)) > n:
            break
        run._stop.wait(0.05)
    assert len(_lines(caplog)) > n


def test_progress_json_for_claude_code_and_status(tmp_path, clock):
    d = tmp_path / "logs"
    runlog.start(d)
    try:
        locks.machine()
        locks.annotate_machine(run_log=str(d))
        assert locks.read_info(locks.lock_dir() / locks.MACHINE)["run_log"] == str(d)
        progress.begin("validate", 3, "auto", "gpu", tmp_path)
        progress.case("v1")
        progress.stage("smart")
        rec = json.loads((d / progress.PROGRESS_JSON).read_text(encoding="utf-8"))
        assert rec["command"] == "validate" and rec["cases_total"] == 3 and rec["case"] == "v1"
        assert rec["stage"] == "smart" and set(rec["left_s"]) == {"low", "expected", "high"}
        assert rec["memory_mb"]["main_process"] is None or rec["memory_mb"]["main_process"] > 10
    finally:
        progress.end()
        runlog.stop()
        locks.release_all()


def test_without_a_run_the_hooks_are_no_ops():
    assert progress.current() is None
    progress.case("x")
    progress.stage("S1", 10)
    progress.step()
    progress.case_done()
    progress.end()


def test_process_memory_is_known():
    from maplocate.resources import process_memory_mb

    mb = process_memory_mb()
    assert mb is not None and 10 < mb < 10_000


def test_a_run_without_an_estimate_reports_its_units(clock, caplog, tmp_path):
    """edgemap build: no estimate per case; its time left comes from the blocks' own rate once there is one."""
    caplog.set_level(logging.INFO, logger="maplocate.progress")
    progress.begin("edgemap build", 1, None, "cpu", tmp_path, ["Run: edge map"])
    assert not any(t.startswith("Estimate:") for t in _lines(caplog))
    progress.case("em")
    progress.stage("blocks", 100)
    clock.t += 90
    progress.step(10)  # 10 % in 90 s: about 13.5 min left
    line = _lines(caplog)[-1]
    assert "blocks 10/100" in line and "13 min" in line
    progress.end()


def test_a_benchmark_is_estimated_per_case():
    """benchmark counts cases (windows=1): its guess is per case, not 0.4 s per case."""
    basis, low, exp, high = progress._case_estimate([], "benchmark", "gpu", 1)
    assert exp == progress.GUESS_S_PER_WINDOW["benchmark"] and "rough guess" in basis

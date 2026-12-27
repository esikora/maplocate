"""Run logs: a file per process, worker logs, crash dumps, the hang watchdog, the CLI."""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import time

import pytest

from maplocate import runlog


@pytest.fixture
def run_log(tmp_path, monkeypatch):
    monkeypatch.setenv(runlog.ENV_WATCHDOG, "2")  # inherited by the spawned workers
    d = tmp_path / "logs"
    runlog.start(d)
    yield d
    runlog.stop()


def _files(d, role):
    return sorted(d.glob(f"{role}-*.log"))


def _text(d, role):
    return "\n".join(p.read_text(encoding="utf-8") for p in _files(d, role))


# worker functions (module level: the spawned workers import them by name)
def _ok(item: int) -> tuple[int, int]:
    logging.getLogger("maplocate.test").debug("item %d done", item)
    return item, item


def _dies(item: int) -> tuple[int, int]:
    logging.getLogger("maplocate.test").warning("item %d: about to die", item)
    os._exit(3)


def _to_stderr(item: int) -> tuple[int, int]:
    print(f"item {item} on stderr", file=sys.stderr)  # as Python prints an exception that ends a worker process
    return item, item


def _native_crash(item: int) -> tuple[int, int]:
    faulthandler._sigsegv()  # a native access violation, as a crashing driver would cause
    return item, item


@runlog.watched
def _hangs(item: int) -> tuple[int, int]:
    time.sleep(5)  # > the 2 s watchdog: the stacks are dumped while it sleeps
    return item, item


def test_main_log_levels(run_log):
    logging.getLogger("maplocate.test").debug("own debug line")
    logging.getLogger("thirdparty").debug("foreign debug line")
    logging.getLogger("thirdparty").info("foreign info line")
    text = _text(run_log, "main")
    assert "own debug line" in text and "foreign info line" in text and "foreign debug line" not in text
    assert f"[{os.getpid()}] maplocate.test: own debug line" in text  # process and logger in every line


def test_workers_write_their_own_files(run_log):
    from maplocate.search import pool_map

    assert dict(pool_map(_ok, list(range(6)), 2)) == {i: i for i in range(6)}
    text = _text(run_log, "worker")
    assert len(_files(run_log, "worker")) == 2 and "worker started" in text
    assert all(f"item {i} done" in text for i in range(6))


def test_a_dead_worker_is_named_and_its_last_lines_kept(run_log):
    from maplocate.search import pool_map

    with pytest.raises(RuntimeError, match="in a row"):
        list(pool_map(_dies, [1], 1, stall_timeout=60, attempts=2))
    assert "item 1: about to die" in _text(run_log, "worker")
    assert "exit 3" in _text(run_log, "main")  # "Worker pool crashed (...; pid N exit 3)"


def test_a_native_crash_leaves_its_stack(run_log):
    from maplocate.search import pool_map

    with pytest.raises(RuntimeError):
        list(pool_map(_native_crash, [1], 1, stall_timeout=60, attempts=1))
    text = _text(run_log, "worker")
    assert "Fatal Python error" in text or "fatal exception" in text
    assert "_native_crash" in text


def test_the_watchdog_dumps_a_hanging_worker(run_log):
    from maplocate.search import pool_map

    assert dict(pool_map(_hangs, [1], 1, stall_timeout=60)) == {1: 1}
    text = _text(run_log, "worker")
    assert "Timeout" in text and "_hangs" in text  # faulthandler's dump: "Timeout (0:00:02)!" and the stack


def test_without_a_run_log_nothing_is_written(tmp_path):
    assert runlog.log_dir() is None and runlog.ENV_LOG_DIR not in os.environ
    runlog.heartbeat()  # no-ops
    runlog.quiet()
    assert _hangs.__wrapped__(1) == (1, 1)


def test_heavy_commands_start_a_run_log(tmp_path, monkeypatch, capsys):
    """`benchmark` starts the log in <runs>/logs/ and records a case that fails without losing the others."""
    from maplocate import cli

    tc = tmp_path / "cases.toml"
    tc.write_text(
        '[a]\nimage = "a.png"\nlat = 48.13743\nlon = 11.57549\n[b]\nimage = "b.png"\nlat = 48.1\nlon = 11.5\n'
    )

    def boom(case, *a, **k):
        raise RuntimeError(f"pool failed for {case.name}")

    monkeypatch.setenv("MAPLOCATE_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr("maplocate.benchmark.run_benchmark", boom)
    monkeypatch.setattr(cli, "_spec", lambda args, image: (_FakeSpec(), {"name": "x", "version": 1, "overrides": {}}))
    try:
        cli.main(["benchmark", "all", "--testcases", str(tc)])
    finally:
        log_dir = runlog.log_dir()
        runlog.stop()
    out = capsys.readouterr().out
    assert "a: FAILED (RuntimeError: pool failed for a)" in out and "b: FAILED" in out
    assert "failed: 2 case(s)" in out
    assert log_dir is not None and log_dir.parent == tmp_path / "runs" / "logs"
    assert "Case a failed" in _text(log_dir, "main")


class _FakeSpec:
    params: dict = {}

    def build(self):
        class M:
            def footprint_px(self):
                return 100

        return M()


def test_a_workers_stderr_lands_in_its_file(run_log):
    """Python prints an exception that ends a worker (WinError 6 in call_queue.get) to stderr, not to logging."""
    from maplocate.search import pool_map

    assert dict(pool_map(_to_stderr, [7], 1)) == {7: 7}
    assert "item 7 on stderr" in _text(run_log, "worker")


def test_each_command_in_one_process_gets_its_own_main_log(tmp_path):
    """Tests run several commands in one process: each run directory has its main log."""
    a, b = tmp_path / "a", tmp_path / "b"
    try:
        runlog.start(a)
        logging.getLogger("maplocate.test").info("first command")
        runlog.start(b)
        logging.getLogger("maplocate.test").info("second command")
    finally:
        runlog.stop()
    assert "first command" in _text(a, "main") and "second command" not in _text(a, "main")
    assert "second command" in _text(b, "main") and os.environ.get(runlog.ENV_LOG_DIR) is None


def _lingers(item: int) -> tuple[int, int]:
    """Leaves a non-daemon thread behind: the worker cannot exit when the pool closes."""
    import threading

    threading.Thread(target=time.sleep, args=(120,)).start()
    return item, item


def test_stuck_workers_leave_their_stacks_before_they_are_terminated(run_log, monkeypatch, caplog):
    """A pool whose workers do not exit asks them for their stacks, then terminates them."""
    from maplocate import search

    monkeypatch.setattr(search, "CLOSE_TIMEOUT", 6.0)
    monkeypatch.setattr(search, "DUMP_AFTER_S", 1.0)
    t0 = time.monotonic()
    assert dict(search.pool_map(_lingers, [1], 1)) == {1: 1}
    assert time.monotonic() - t0 < 60
    assert "asked pid" in caplog.text and "did not exit 6 s after shutdown" in caplog.text
    text = _text(run_log, "worker")
    assert "--- stacks on request" in text and "--- end of stacks ---" in text
    assert "Thread 0x" in text or "Current thread" in text  # faulthandler's stack format
    assert not list(run_log.glob("dump-*.flag"))  # the request was taken up

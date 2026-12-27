"""Locks against concurrent runs: OS file locks, released however a holder ends."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import types

import pytest

from maplocate import locks

HOLDER = """
import os, sys, time
from maplocate import locks
locks.Lock(sys.argv[1]).acquire(command="holder")
print("held", os.getpid(), flush=True)
time.sleep(float(sys.argv[2]))
"""


class _Holder:
    """A second process that holds the lock at ``path`` for ``seconds``. ``pid`` is the holder itself: on Windows the
    venv's python.exe is a launcher with the interpreter as its child."""

    def __init__(self, path, seconds: float = 60.0) -> None:
        cmd = [sys.executable, "-c", HOLDER, str(path), str(seconds)]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        word, pid = self.proc.stdout.readline().split()
        assert word == "held"
        self.pid = int(pid)

    def kill(self) -> None:
        """A hard kill (TerminateProcess / SIGKILL): no cleanup code runs in the holder."""
        os.kill(self.pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
        self.proc.wait()


_holder = _Holder


@pytest.fixture(autouse=True)
def _release():
    yield
    locks.release_all()
    locks.configure(False)


def test_a_held_lock_refuses_and_names_its_holder(tmp_path):
    path = tmp_path / "x.lock"
    lk = locks.Lock(path)
    lk.acquire(command="first")
    assert locks.is_held(path)
    assert locks.read_info(path)["command"] == "first"  # readable while held (Windows locks are mandatory)
    with pytest.raises(locks.LockHeld, match="first"):
        locks.Lock(path).acquire()
    lk.release()
    assert not locks.is_held(path) and locks.read_info(path) == {}  # a normal release leaves no holder behind
    locks.Lock(path).acquire()


def test_a_killed_holder_releases_its_lock(tmp_path):
    path = tmp_path / "x.lock"
    p = _holder(path)
    try:
        assert locks.is_held(path)
        with pytest.raises(locks.LockHeld, match=f"pid {p.pid} "):
            locks.Lock(path).acquire()
    finally:
        p.kill()
    assert not locks.is_held(path)
    assert locks.read_info(path)["pid"] == p.pid  # the JSON stays: shown as left over
    locks.Lock(path).acquire()


def test_wait_starts_after_the_holder_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(locks, "POLL_S", 0.1)
    path = tmp_path / "x.lock"
    p = _holder(path, seconds=1.5)
    waited = locks.Lock(path).acquire(wait=True)
    p.proc.wait()
    assert waited > 0.5


def test_allow_parallel_runs_beside_the_machine_lock():
    p = _holder(locks.lock_dir() / locks.MACHINE)
    try:
        with pytest.raises(locks.LockHeld):
            locks.machine()
        state = locks.machine(allow_parallel=True)
        assert state == {"concurrent": True, "holder": p.pid}
    finally:
        p.kill()
    assert locks.machine()["concurrent"] is False


def test_a_held_gpu_lets_auto_fall_back_and_on_fail():
    p = _holder(locks.lock_dir() / locks.GPU)
    try:
        assert locks.gpu("auto") is False
        with pytest.raises(locks.LockHeld, match="the GPU"):
            locks.gpu("on")
    finally:
        p.kill()
    assert locks.gpu("auto") is True and locks.gpu("on") is True  # held by this process now


def test_status_shows_held_free_and_left_over_locks():
    d = locks.lock_dir()
    locks.Lock(d / locks.MACHINE).acquire(command="maplocate search a.png")
    p = _holder(d / locks.GPU)
    p.kill()
    st = {name: (state, info) for name, state, info in locks.status()}
    assert st[locks.MACHINE][0] == "held" and st[locks.MACHINE][1]["command"] == "maplocate search a.png"
    assert st[locks.GPU][0].startswith("free (left over")


def test_process_state_uses_the_process_table_for_display_only(monkeypatch):
    fake = types.SimpleNamespace(
        pid_exists=lambda pid: pid in (1, 2),
        Process=lambda pid: types.SimpleNamespace(create_time=lambda: {1: 100.0, 2: 500.0}[pid]),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert locks.process_state({"pid": 1, "process_started": 100.2}) == "running"
    assert locks.process_state({"pid": 2, "process_started": 100.0}) == "not running (PID reused)"
    assert locks.process_state({"pid": 3, "process_started": 100.0}) == "not running"
    monkeypatch.setitem(sys.modules, "psutil", None)  # not installed
    assert locks.process_state({"pid": 1}) == "unknown"


def test_cli_refuses_a_second_heavy_run(capsys):
    from maplocate import cli

    p = _holder(locks.lock_dir() / locks.MACHINE)
    try:
        with pytest.raises(SystemExit, match="--allow-parallel"):
            cli.main(["search", "missing.png"])
    finally:
        p.kill()


def test_cli_output_lock_holds_even_with_allow_parallel(tmp_path):
    from maplocate import cli

    out = tmp_path / "em"
    p = _holder(out / locks.OUTPUT)
    try:
        with pytest.raises(SystemExit, match="output directory"):
            cli.main(["edgemap", "build", "--out", str(out), "--allow-parallel"])
    finally:
        p.kill()
    assert not locks.is_held(locks.lock_dir() / locks.MACHINE)  # the run's own machine lock was released

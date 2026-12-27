"""Locks against concurrent runs.

An OS file lock is the only gate: ``msvcrt.locking`` on Windows, ``fcntl.flock`` elsewhere. The OS releases it when the
process ends, however it ends, so no lock is ever stale. The lock file also holds JSON about the holder (PID, command,
start time) for messages and ``maplocate status`` only; the process table (``psutil``, if installed) is consulted for
display only, never to decide.

- **Machine lock** ``<locks>/compute.lock``: one heavy run per machine (``--wait``, ``--allow-parallel``).
- **Output lock** ``<output dir>/.maplocate.lock``: one writer per output directory, always enforced.
- **GPU lock** ``<locks>/gpu.lock``: one process drives the GPU (``--gpu auto`` falls back to the CPU).

``<locks>`` is ``MAPLOCATE_LOCKS`` or ``<user data dir>/locks``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ENV_DIR = "MAPLOCATE_LOCKS"
MACHINE = "compute.lock"
GPU = "gpu.lock"
OUTPUT = ".maplocate.lock"
#: Windows locks are mandatory: the locked byte lies far beyond the JSON, which stays readable for other processes
_LOCK_OFFSET = 1 << 20
POLL_S = 2.0

_held: dict[Path, Lock] = {}  # this process's locks by path
_wait = False  # --wait of the current command (set by the CLI)


class LockHeld(Exception):
    """Another process holds the lock."""

    def __init__(self, path: Path, holder: dict, what: str = "") -> None:
        self.path, self.holder = path, holder
        super().__init__(f"{what or path} is in use by {describe(holder)}")


def lock_dir() -> Path:
    env = os.environ.get(ENV_DIR)
    if env:
        return Path(env)
    from .config import user_data_dir

    return user_data_dir() / "locks"


def _try_lock(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def _open(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)  # not inherited (PEP 446)


def _process_started(pid: int) -> float | None:
    try:
        import psutil

        return psutil.Process(pid).create_time()
    except Exception:  # no psutil, or no such process
        return None


def read_info(path: Path) -> dict:
    """The holder's JSON ({} if none or unreadable)."""
    try:
        return json.loads(Path(path).read_bytes() or b"{}")
    except (OSError, ValueError):
        return {}


def is_held(path: Path) -> bool:
    """Whether any process (this one too) holds the lock; the lock decides, not the JSON."""
    path = Path(path)
    if not path.exists():
        return False
    fd = _open(path)
    try:
        if _try_lock(fd):
            _unlock(fd)
            return False
        return True
    finally:
        os.close(fd)


def process_state(info: dict) -> str:
    """For display: "running", "not running" (or its PID reused by another process) or "unknown" (no psutil)."""
    pid, started = info.get("pid"), info.get("process_started")
    if pid is None:
        return "unknown"
    try:
        import psutil
    except ImportError:
        return "unknown"
    now = _process_started(pid)
    if now is None or not psutil.pid_exists(pid):
        return "not running"
    if started is not None and abs(now - started) > 1.0:
        return "not running (PID reused)"
    return "running"


def describe(info: dict) -> str:
    if not info:
        return "another process (no details)"
    since = datetime.fromtimestamp(info["started"]).strftime("%Y-%m-%d %H:%M") if "started" in info else "?"
    return f"pid {info.get('pid', '?')} since {since}: {info.get('command', '?')}"


class Lock:
    """One lock file; :meth:`acquire` waits (``wait``) or raises :class:`LockHeld`."""

    def __init__(self, path: Path | str, what: str = "") -> None:
        self.path, self.what = Path(path), what
        self._fd: int | None = None

    def acquire(self, wait: bool = False, **info: Any) -> float:
        """Take the lock; returns the seconds waited."""
        fd = _open(self.path)
        t0, told = time.monotonic(), False
        while not _try_lock(fd):
            holder = read_info(self.path)
            if not wait:
                os.close(fd)
                raise LockHeld(self.path, holder, self.what)
            if not told:
                log.warning("Waiting for %s, in use by %s", self.what or self.path, describe(holder))
                told = True
            time.sleep(POLL_S)
        self._fd = fd
        data = {
            "pid": os.getpid(),
            "process_started": _process_started(os.getpid()),
            "started": time.time(),
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
            **info,
        }
        raw = json.dumps(data, default=str).encode()
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, raw)
        os.ftruncate(fd, len(raw))
        _held[self.path] = self
        waited = time.monotonic() - t0
        if told:
            log.info("Got %s after %.0f s", self.what or self.path, waited)
        return waited

    def update(self, **info: Any) -> None:
        """Add to the held lock's JSON (e.g. the run log directory, once it exists)."""
        if self._fd is None:
            return
        data = {**read_info(self.path), **info}
        raw = json.dumps(data, default=str).encode()
        os.lseek(self._fd, 0, os.SEEK_SET)
        os.write(self._fd, raw)
        os.ftruncate(self._fd, len(raw))

    def release(self) -> None:
        if self._fd is None:
            return
        with contextlib.suppress(OSError):
            os.ftruncate(self._fd, 0)  # the JSON goes with the lock: a left-over file is empty
            _unlock(self._fd)
        os.close(self._fd)
        self._fd = None
        _held.pop(self.path, None)

    def __enter__(self) -> Lock:
        self.acquire(wait=_wait)
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def configure(wait: bool) -> None:
    global _wait
    _wait = wait


def release_all() -> None:
    for lk in list(_held.values()):
        lk.release()


def machine(allow_parallel: bool = False, **info: Any) -> dict:
    """The machine lock for a heavy command; returns the lock state for ``run.json``. With ``allow_parallel`` a held
    lock is only logged (timings are then not comparable)."""
    lk = Lock(lock_dir() / MACHINE, "this machine (another heavy maplocate run)")
    try:
        waited = lk.acquire(wait=_wait and not allow_parallel, kind="machine", **info)
    except LockHeld as e:
        if not allow_parallel:
            raise
        log.warning("Running in parallel to %s (--allow-parallel): timings are not comparable", describe(e.holder))
        return {"concurrent": True, "holder": e.holder.get("pid")}
    return {"concurrent": False, "waited_s": round(waited, 1)}


def annotate_machine(**info: Any) -> None:
    """Add to this process's machine lock JSON (``run_log``: where ``status`` finds the run's progress.json)."""
    lk = _held.get(lock_dir() / MACHINE)
    if lk is not None:
        lk.update(**info)


def output(directory: Path | str, **info: Any) -> None:
    """The output lock of a directory a run writes into; never lifted (a second writer corrupts a resume)."""
    path = Path(directory) / OUTPUT
    if path in _held:
        return
    Lock(path, f"the output directory {directory}").acquire(wait=False, kind="output", **info)


def gpu(mode: str, **info: Any) -> bool:
    """The GPU lock before the GPU is touched: True if this process may use the GPU. Held by another process:
    ``auto`` → False (CPU, with a warning), ``on`` → waits with ``--wait``, else :class:`LockHeld`."""
    path = lock_dir() / GPU
    if path in _held:
        return True
    try:
        Lock(path, "the GPU").acquire(wait=_wait and mode == "on", kind="gpu", **info)
    except LockHeld as e:
        if mode == "on":
            raise
        log.warning("The GPU is in use by %s; the coarse stage runs on the CPU", describe(e.holder))
        return False
    return True


def status() -> list[tuple[str, str, dict]]:
    """``(name, state, holder JSON)`` for the lock files in :func:`lock_dir` (output locks live with their outputs and
    are named in the machine lock's JSON)."""
    d = lock_dir()
    out = []
    for p in sorted(d.glob("*.lock")) if d.is_dir() else []:
        info = read_info(p)
        if is_held(p):
            state = "held" + ("" if (ps := process_state(info)) in ("running", "unknown") else f", holder {ps}")
        else:
            state = "free" + (" (left over from a run that ended abnormally)" if info else "")
        out.append((p.name, state, info))
    return out

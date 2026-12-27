"""Run logs for the heavy commands: one log file per process, crash dumps, hang watchdog.

The main process of a heavy command (``search``, ``benchmark``, ``validate``, ``edgemap build``, ``synth render``)
calls :func:`start` with its log directory. Every worker process it spawns attaches to the same directory
(:func:`attach_worker`, from the pool initializers): the directory is passed on in the environment, which spawned
processes inherit. Each process writes its own file ``<role>-<pid>.log`` (``main``, ``cpu``, ``gpu``, ``worker``), so
a worker that dies abruptly loses nothing that it has logged, and no two processes write to the same file.

- Level: DEBUG from ``maplocate``'s own loggers, INFO and above from everything else (third-party DEBUG output is
  noise). The console keeps its level (INFO, DEBUG with ``-v``); a worker's console shows warnings and errors only,
  as before.
- ``faulthandler`` writes native crashes (access violation, ...) with every thread's stack into the process's file.
- **Stacks on request:** every worker polls for ``dump-<pid>.flag`` in the log directory (:func:`request_dumps`) and
  then writes all its threads' stacks into its file: the pools ask stuck workers before terminating them.
- A worker's ``stderr`` is copied into its file as well: an exception that ends a worker process (e.g. the
  ``WinError 6`` in ``call_queue.get``) is printed by Python to ``stderr``, not logged.
- Watchdog: :func:`watched` work functions and :func:`heartbeat` in the main process arm
  ``faulthandler.dump_traceback_later``; if a work item or the main loop makes no progress for :data:`WATCHDOG_S`,
  every thread's stack is dumped into the file (repeated every :data:`WATCHDOG_S` while it lasts). The run itself
  goes on; the pools' stall timeout decides what happens to it (``search.STALL_TIMEOUT``).
"""

from __future__ import annotations

import faulthandler
import functools
import logging
import os
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO, Any

ENV_LOG_DIR = "MAPLOCATE_RUN_LOG_DIR"  # set by the main process for its workers; not a user setting
DUMP_FLAG = "dump-{pid}.flag"  # a request to a worker: write your stacks (request_dumps)
DUMP_POLL_S = 1.0
ENV_WATCHDOG = "MAPLOCATE_RUN_WATCHDOG_S"  # overrides WATCHDOG_S, for the main process and its workers (tests)
WATCHDOG_S = 600.0  # seconds without progress before the stacks are dumped
FORMAT = "%(asctime)s.%(msecs)03d %(levelname)s %(processName)s[%(process)d] %(name)s: %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"

_file: IO[str] | None = None
_path: Path | None = None
_depth = 0  # nesting of watched calls (a block's fallback calls the per-window work function)
_handler: logging.Handler | None = None
_restore: list[tuple[logging.Handler, int]] = []  # console handler levels before _attach, and the root's


class _Tee:
    """``sys.stderr`` of a worker: writes go to the console as before and into the run log file."""

    def __init__(self, console: IO[str], file: IO[str]) -> None:
        self._console, self._file = console, file

    def write(self, text: str) -> int:
        with _suppress():
            self._file.write(text)
        return self._console.write(text)

    def flush(self) -> None:
        with _suppress():
            self._file.flush()
        self._console.flush()

    def __getattr__(self, name: str) -> Any:  # fileno, encoding, isatty, ... of the console
        return getattr(self._console, name)


def _suppress():
    import contextlib

    return contextlib.suppress(Exception)  # a closed log file must never break the worker's error output


class _OwnDebug(logging.Filter):
    """DEBUG only from maplocate's loggers; INFO and above from all."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.INFO or record.name.startswith("maplocate")


def _attach(log_dir: Path, role: str) -> Path:
    global _file, _path, _handler
    if _file is not None:
        return _path  # type: ignore[return-value]
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{role}-{os.getpid()}.log"
    _file = open(path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - open for the process's lifetime
    _path = path
    handler = logging.StreamHandler(_file)
    handler.setLevel(logging.DEBUG)
    handler.addFilter(_OwnDebug())
    handler.setFormatter(logging.Formatter(FORMAT, DATEFMT))
    root = logging.getLogger()
    _restore.clear()
    _restore.append((root, root.level))  # type: ignore[arg-type]
    for h in root.handlers:  # the console keeps the level the root had (INFO, or DEBUG with -v)
        _restore.append((h, h.level))
        if h.level == logging.NOTSET:
            h.setLevel(root.level or logging.WARNING)
    root.addHandler(handler)
    _handler = handler
    root.setLevel(logging.DEBUG)
    faulthandler.enable(_file, all_threads=True)
    return path


def start(log_dir: Path) -> Path:
    """In the main process of a heavy command: log into ``log_dir`` and let its workers do the same. A process that
    runs several commands (tests) moves to the new directory, so each command's directory has its main log."""
    if _path is not None and _path.parent != Path(log_dir):
        stop()
    os.environ[ENV_LOG_DIR] = str(log_dir)
    path = _attach(log_dir, "main")
    logging.getLogger(__name__).debug("command line: %s", " ".join(sys.argv))
    return path


def stop() -> None:
    """Detach this process from its run log (end of a test; a command's process just exits)."""
    global _file, _path, _handler
    if _file is None:
        return
    faulthandler.cancel_dump_traceback_later()
    faulthandler.disable()
    root = logging.getLogger()
    root.removeHandler(_handler)  # type: ignore[arg-type]
    for obj, level in _restore:
        obj.setLevel(level)
    _restore.clear()
    if isinstance(sys.stderr, _Tee):
        sys.stderr = sys.stderr._console
    _file.close()
    _file = _path = _handler = None
    os.environ.pop(ENV_LOG_DIR, None)


def default_dir(runs_dir: Path, command: str) -> Path:
    return runs_dir / "logs" / f"{datetime.now():%Y%m%d_%H%M%S}_{command}_{os.getpid()}"


def attach_worker(role: str = "worker") -> None:
    """In a worker process (pool initializer): attach to the run log of the main process, if it started one."""
    d = os.environ.get(ENV_LOG_DIR)
    if not d or _file is not None:
        return
    root = logging.getLogger()
    if not root.handlers:  # spawned: no console handler yet; keep warnings on the console, as before
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        root.addHandler(console)
    _attach(Path(d), role)
    if _file is not None and sys.stderr is not None and not isinstance(sys.stderr, _Tee):
        sys.stderr = _Tee(sys.stderr, _file)  # tracebacks that end the process land in the file too
    if _file is not None:
        import threading

        threading.Thread(target=_dump_on_request, args=(Path(d),), name="stack-dump", daemon=True).start()
    logging.getLogger(__name__).debug("worker started (%s)", role)


def _dump_on_request(log_dir: Path) -> None:
    """A worker's thread: write every thread's stack into the file when the flag file appears. Works while the
    worker waits (a blocked queue read lets other threads run); not if it hangs in C code that holds the GIL."""
    import time

    flag = log_dir / DUMP_FLAG.format(pid=os.getpid())
    while True:
        time.sleep(DUMP_POLL_S)
        if not flag.exists() or _file is None:
            continue
        with _suppress():
            flag.unlink()
        with _suppress():
            _file.write(f"--- stacks on request ({datetime.now():%Y-%m-%d %H:%M:%S}) ---\n")
            _file.flush()
            faulthandler.dump_traceback(_file, all_threads=True)
            _file.write("--- end of stacks ---\n")
            _file.flush()


def request_dumps(pids) -> list[int]:
    """In the main process: ask workers to write their stacks into their logs (within :data:`DUMP_POLL_S`). Returns
    the pids asked; none without a run log."""
    d = log_dir()
    if d is None:
        return []
    asked = []
    for pid in pids:
        with _suppress():
            (d / DUMP_FLAG.format(pid=pid)).write_text("", encoding="utf-8")
            asked.append(pid)
    return asked


def log_dir() -> Path | None:
    """This process's run log directory, None without a run log."""
    return _path.parent if _path is not None else None


def heartbeat(seconds: float | None = None) -> None:
    """Progress: (re-)arm the watchdog (default :data:`WATCHDOG_S`, or the environment's ``ENV_WATCHDOG``)."""
    if _file is not None:
        s = seconds if seconds is not None else float(os.environ.get(ENV_WATCHDOG) or WATCHDOG_S)
        faulthandler.dump_traceback_later(s, repeat=True, file=_file)


def quiet() -> None:
    """No more progress expected (the loop ended): disarm the watchdog."""
    if _file is not None:
        faulthandler.cancel_dump_traceback_later()


def watched[F: Callable[..., Any]](fn: F) -> F:
    """A worker's work function: the watchdog runs while it does (stacks dumped if one call takes too long)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _depth
        if _file is None:
            return fn(*args, **kwargs)
        if _depth == 0:
            heartbeat()
        _depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _depth -= 1
            if _depth == 0:
                quiet()

    return wrapper  # type: ignore[return-value]

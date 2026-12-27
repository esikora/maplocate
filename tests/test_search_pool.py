"""pool_map: crashed and hung worker pools are restarted for the unfinished items."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest

# pool_map is imported inside the tests: spawned workers import this module, and maplocate.search pulls in cv2

_marker: Path | None = None


def _init(marker: str) -> None:
    global _marker
    _marker = Path(marker)


def _first_time(item: int, bad: int) -> bool:
    """True once per test run for the bad item (the marker file survives the pool restart)."""
    assert _marker is not None
    if item != bad or _marker.exists():
        return False
    _marker.write_text("x")
    return True


def _hang_once(item: int) -> tuple[int, int]:
    if _first_time(item, 3):
        time.sleep(3600)  # a frozen worker: the pool never hears from it again
    return item, item * item


def _crash_once(item: int) -> tuple[int, int]:
    if _first_time(item, 3):
        os._exit(1)  # a killed worker: BrokenProcessPool
    return item, item * item


def _hang_always(item: int) -> tuple[int, int]:
    time.sleep(3600)
    return item, item


@pytest.mark.parametrize("fn", [_hang_once, _crash_once])
def test_pool_map_restarts_a_stalled_or_crashed_pool(tmp_path, fn):
    from maplocate.search import pool_map

    t = time.perf_counter()
    # the stall timeout must exceed the start of a spawned worker (seconds on Windows, more under load)
    out = dict(pool_map(fn, list(range(8)), 2, _init, (str(tmp_path / "m"),), stall_timeout=15))
    assert out == {i: i * i for i in range(8)}  # every item exactly once, the bad one after the restart
    assert time.perf_counter() - t < 120  # hung worker was killed, not waited for


def test_pool_map_gives_up_without_progress(tmp_path):
    from maplocate.search import pool_map

    with pytest.raises(RuntimeError, match="in a row"):
        list(pool_map(_hang_always, [1, 2], 2, _init, (str(tmp_path / "m"),), stall_timeout=2, attempts=2))


# -- two_pool_pipeline (gpu_pipeline's scheduling) with stand-in workers: no GPU needed ----------------------------
# Items 0..11 in blocks of 4. The "GPU" stage gives every item but 0 a candidate; refining item i gives i * i.
EXPECTED = {i: (None if i == 0 else i * i) for i in range(12)}
BLOCKS = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]


def _coarse(block: tuple, crash: str = "") -> tuple:
    if crash == "die" and _first_time(block[0], 4):
        os._exit(1)  # the GPU worker dies once, at the second block
    if crash == "die always":
        os._exit(1)  # every GPU worker dies at its first block
    if crash == "error" and block[0] == 4:
        return block, "Error: CL_OUT_OF_RESOURCES"  # an OpenCL error in the block: reported, not raised
    assert _marker is not None
    (_marker.parent / f"gpu-{block[0]}").write_text("x")  # this block was done on a GPU worker
    return block, [(i, [i] if i else []) for i in block]


def _refine(item: tuple, crash: str = "") -> tuple:
    i, _cands = item
    if (crash == "once" and _first_time(i, 3)) or crash == "always":
        os._exit(1)  # a CPU worker dies (once, at item 3; or every time)
    return i, i * i


def _block(block: tuple) -> tuple:
    return block, [(i, None if i == 0 else i * i) for i in block]


def _parts(marker: str, gpu_crash: str = "", cpu_crash: str = ""):
    from functools import partial

    from maplocate.search import PipelineParts, new_pool

    pool = partial(new_pool, initializer=_init, initargs=(marker,))  # spawned workers as in gpu_pipeline
    return PipelineParts(
        gpu_pool=partial(pool, 1),
        cpu_pool=partial(pool, 2),
        coarse=partial(_coarse, crash=gpu_crash),
        refine=partial(_refine, crash=cpu_crash),
        block=_block,
    )


@pytest.mark.parametrize(
    ("gpu_crash", "cpu_crash"), [("", ""), ("", "once"), ("die", ""), ("error", ""), ("die always", "")]
)
def test_two_pool_pipeline_survives_a_dead_worker(tmp_path, caplog, gpu_crash, cpu_crash):
    """A dead CPU worker restarts the CPU pool (the SP-12 abort). A failed GPU worker is
    replaced: a block with a reported error runs on the CPU, the others on the new GPU worker; only after 3
    failures in a row does the rest go to the CPU. Every item comes out exactly once; the log names the dead
    worker's exit code."""
    from maplocate.search import two_pool_pipeline

    parts = _parts(str(tmp_path / "m"), gpu_crash, cpu_crash)
    out = list(two_pool_pipeline(BLOCKS, parts, stall_timeout=60))
    assert dict(out) == EXPECTED and len(out) == len(EXPECTED)
    on_gpu = {int(p.name[4:]) for p in tmp_path.glob("gpu-*")}
    if cpu_crash:
        assert "A CPU worker died (1 in a row; " in caplog.text
        # an ended worker is named: the dead one ("exit 1"), or on Linux, where the pool terminates the others at once,
        # possibly only a terminated one ("signal 15"); which one is in the list is timing (CI, 2026-11-15)
        assert re.search(r"pid \d+ exit (1|0x[0-9A-F]+|signal \d+)", caplog.text)
    if gpu_crash in ("", "die", "error"):
        # a death blames no block: all three on the GPU (4 on the new worker); a reported error moves only its block
        assert on_gpu == ({0, 8} if gpu_crash == "error" else {0, 4, 8})
    if gpu_crash == "die":
        assert "The GPU worker died (pid " in caplog.text and "exit 1" in caplog.text
        assert "(1 in a row); a new GPU worker takes over" in caplog.text and "on the CPU workers" not in caplog.text
    if gpu_crash == "error":
        assert (
            "failed (Error: CL_OUT_OF_RESOURCES) (1 in a row); a new GPU worker takes over; 1 block(s)" in caplog.text
        )
    if gpu_crash == "die always":  # three workers die, then the CPU takes over for good
        assert not on_gpu and "(3 in a row); the remaining windows run on the CPU workers" in caplog.text


def test_two_pool_pipeline_gives_up_without_progress(tmp_path):
    from maplocate.search import two_pool_pipeline

    parts = _parts(str(tmp_path / "m"), cpu_crash="always")
    with pytest.raises(RuntimeError, match="2 times in a row"):
        list(two_pool_pipeline(BLOCKS, parts, stall_timeout=60, attempts=2))


def test_pools_spawn_their_workers_on_every_platform():
    """Not "fork" (Linux before 3.14): no inherited OpenCL context, and atexit runs in the workers."""
    from maplocate.search import new_pool

    ex = new_pool(1)
    try:
        assert ex._mp_context.get_start_method() == "spawn"
    finally:
        ex.shutdown()


@pytest.mark.parametrize(
    ("code", "windows", "text"),
    [
        (None, True, "running"),
        (3, True, "3"),
        (-1073741819, True, "0xC0000005"),  # access violation
        (3221225477, True, "0xC0000005"),
        (3, False, "3"),
        (-11, False, "signal 11 (SIGSEGV)"),
        (-200, False, "signal 200"),
    ],
)
def test_exit_codes_read_per_os(code, windows, text):
    from maplocate.search import _exit_code

    assert _exit_code(code, windows) == text


def test_describe_broken_waits_for_the_exit_code():
    """The dead worker's exit code may arrive after the pool reported it broken (Linux): wait for it briefly."""
    import types

    from maplocate.search import describe_broken

    state = {"polls": 0}

    def exitcode():
        state["polls"] += 1
        return 1 if state["polls"] > 5 else None

    dying = type("P", (), {"exitcode": property(lambda self: exitcode())})()
    alive = types.SimpleNamespace(exitcode=None)
    assert describe_broken({1: dying, 2: alive}) == "pid 1 exit 1, pid 2 exit running"
    assert describe_broken({2: alive}, timeout=0.1) == "pid 2 exit running"  # nobody dead: gives up


def _lingers(item: int) -> tuple[int, int]:
    """A task that leaves a non-daemon thread behind: the worker cannot exit at shutdown (as a worker blocked on a
    call queue another worker broke)."""
    import threading
    import time

    threading.Thread(target=time.sleep, args=(120,)).start()
    return item, item


def test_a_pool_whose_workers_do_not_exit_is_closed_in_time(monkeypatch, caplog):
    """The normal end of pool_map waits at most CLOSE_TIMEOUT for the workers, then terminates them (it used to call
    shutdown(), which can wait forever)."""
    import time

    from maplocate import search

    monkeypatch.setattr(search, "CLOSE_TIMEOUT", 2.0)
    t0 = time.monotonic()
    assert dict(search.pool_map(_lingers, [1, 2], 2)) == {1: 1, 2: 2}
    assert time.monotonic() - t0 < 60
    assert "did not exit 2 s after shutdown" in caplog.text

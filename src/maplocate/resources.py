"""How many worker processes fit on this machine: cores and memory.

Each worker builds its own matcher, so memory grows with the number of workers. The default number of workers is
the number of logical cores minus one, reduced so that the workers' estimated memory stays within a share of the
memory that is available when the pool starts. An explicit ``--workers`` is used as given, with a warning when it
does not fit.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from dataclasses import asdict, dataclass

log = logging.getLogger(__name__)

#: share of the available memory the workers may plan for; the rest stays for the main process, the file cache that
#: holds the edge-map pages, and other programs
MEMORY_SHARE = 0.5
#: one worker process before its matcher's own estimate: Python, numpy, OpenCV, the edge-map store and the fine stage
#: (measured 2026-11-13: 0.13 GB private after the imports, 0.31 GB with a built 'detailed' matcher and its fine stage)
WORKER_BASE_MB = 250.0


def cpu_workers() -> int:
    """Logical cores minus one (for the main process and the system), at least one."""
    return max(1, (os.cpu_count() or 2) - 1)


def available_memory_mb() -> float | None:
    """Physical memory available now (MB): Windows ``GlobalMemoryStatusEx``, Linux ``MemAvailable``; None if unknown."""
    try:
        if sys.platform == "win32":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong)
                    for n in (
                        "ullTotalPhys",
                        "ullAvailPhys",
                        "ullTotalPageFile",
                        "ullAvailPageFile",
                        "ullTotalVirtual",
                        "ullAvailVirtual",
                        "ullAvailExtendedVirtual",
                    )
                ]

            st = MemoryStatus()
            st.dwLength = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.ullAvailPhys / 2**20
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, AttributeError):
        pass
    return None


@dataclass(frozen=True)
class WorkerPlan:
    """The number of workers and why: ``limit`` is "cores", "memory" or "requested"."""

    n: int
    requested: int | None
    cores: int
    per_worker_mb: float
    available_mb: float | None
    fit: int | None
    limit: str

    def record(self) -> dict:
        d = asdict(self)
        d["per_worker_mb"] = round(self.per_worker_mb)
        d["available_mb"] = None if self.available_mb is None else round(self.available_mb)
        return d

    def summary(self, gpu: str | None = None) -> str:
        """``3 CPU (cores; ...) + 1 GPU (<device>)``, or ``+ no GPU``: the GPU worker runs the coarse stage on top of
        the CPU workers (search.gpu_pipeline)."""
        avail = "unknown" if self.available_mb is None else f"{self.available_mb / 1024:.1f} GB"
        return (
            f"{self.n} CPU ({self.limit}; {self.cores} by cores, ~{self.per_worker_mb / 1024:.2f} GB each, "
            f"{avail} available) + " + (f"1 GPU ({gpu})" if gpu else "no GPU")
        )


def process_memory_mb() -> float | None:
    """This process's working set (MB): Windows ``GetProcessMemoryInfo``, Linux ``/proc/self/statm``; None if
    unknown."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            c = Counters()
            c.cb = ctypes.sizeof(c)
            k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE  # a pseudo handle: 64 bit, not the default int
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return None
            return c.WorkingSetSize / 2**20
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        return None


def plan_workers(requested: int | None, matcher_mb: float, available_mb: float | None = None) -> WorkerPlan:
    """Workers for a pool whose workers each need ``matcher_mb`` (the matcher's ``memory_mb``) plus the base.
    ``requested`` None: min(cores - 1, what fits in :data:`MEMORY_SHARE` of the available memory), at least 1."""
    per = WORKER_BASE_MB + matcher_mb
    avail = available_memory_mb() if available_mb is None else available_mb
    cores = cpu_workers()
    fit = None if avail is None else max(1, int(MEMORY_SHARE * avail // per))
    if requested is not None:
        n, limit = max(1, requested), "requested"
        if fit is not None and n > fit:
            log.warning(
                "%d workers need ~%.1f GB, more than %.0f%% of the %.1f GB available; at most %d fit "
                "(with fewer workers, or none given, the default adapts)",
                n,
                n * per / 1024,
                100 * MEMORY_SHARE,
                avail / 1024,
                fit,
            )
    elif fit is not None and fit < cores:
        n, limit = fit, "memory"
    else:
        n, limit = cores, "cores"
    return WorkerPlan(n, requested, cores, per, avail, fit, limit)

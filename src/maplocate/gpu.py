"""Optional GPU backend for the circle coarse stage.

The coarse stage's inner loop, the maximum over all hypotheses of the circular correlation of a window with each
template divided by the template's norm, runs as batched FFTs on an OpenCL GPU: ``pyopencl`` for the device and the
kernels, ``reikna`` (pure Python) for the FFTs. reikna's FFTs are complex, so two real templates share one: with
``Z = FFT(t1 + i t2)`` and the window spectrum ``W``, ``IFFT(W conj(Z)) = c1 - i c2`` (``c_j`` the correlation with
``t_j``). Everything else (window spectra for the normalization, peaks, refinement) stays on the CPU. The results
equal the CPU's to float32 rounding (≈ 1e-7), not bit for bit.

Install with ``uv sync --extra gpu``; needs a GPU with OpenCL >= 1.2 and >= 1 GB memory (:func:`check_device`). Without
the packages or without a usable GPU the CPU path is used.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)
# pyopencl logs every kernel build that misses its binary cache at INFO (first run on a machine only)
logging.getLogger("pyopencl").setLevel(logging.WARNING)

#: GPU memory for the working buffers of one chunk of template pairs (4 complex buffers of the window's DFT size)
CHUNK_BUFFER_MB = 256
#: working-buffer sets and FFT plans kept per correlator (one per (pairs, DFT size); a run uses one or two)
MAX_CACHED = 2

_KERNELS = """
#include <pyopencl-complex.h>

// templates (n, d, d) -> pairs (npairs, hh, ww): t[h0 + 2c] + i t[h0 + 2c + 1] at the top-left, zeros elsewhere
__kernel void pad_pairs(__global cfloat_t *out, __global const float *tpl, const int h0, const int n,
                        const int d, const int hh, const int ww) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    float re = 0.0f, im = 0.0f;
    if (x < d && y < d) {
        int a = h0 + 2 * c, b = a + 1;
        if (a < n) re = tpl[((size_t)a * d + y) * d + x];
        if (b < n) im = tpl[((size_t)b * d + y) * d + x];
    }
    out[((size_t)c * hh + y) * ww + x] = cfloat_new(re, im);
}

// prod[c] = win * conj(z[c])
__kernel void mul_conj(__global cfloat_t *prod, __global const cfloat_t *win, __global const cfloat_t *z,
                       const int nk) {
    size_t i = get_global_id(0);
    prod[i] = cfloat_mul(win[i % nk], cfloat_conj(z[i]));
}

// best = max(best, re(corr[c]) * inv[2c], -im(corr[c]) * inv[2c + 1]) over the chunk's pairs
__kernel void pair_max(__global float *best, __global const cfloat_t *corr, __global const float *inv,
                       const int npairs, const int hh, const int ww) {
    int x = get_global_id(0), y = get_global_id(1);
    size_t p = (size_t)y * ww + x;
    float m = best[p];
    for (int c = 0; c < npairs; c++) {
        cfloat_t v = corr[(size_t)c * hh * ww + p];
        m = fmax(m, v.real * inv[2 * c]);
        m = fmax(m, -v.imag * inv[2 * c + 1]);
    }
    best[p] = m;
}
"""


#: Requirements of the GPU backend: the kernels and reikna's FFTs use OpenCL 1.2
#: features only (float32, no double precision); tested on an AMD R9 380 with OpenCL 2.0.
MIN_OPENCL = (1, 2)
MIN_GLOBAL_MEM_MB = 1024  # working buffers (CHUNK_BUFFER_MB) + window spectra + templates, with headroom
MIN_ALLOC_MB = CHUNK_BUFFER_MB // 4  # one of the 4 chunk buffers


def check_device(version: str, global_mem: int, max_alloc: int) -> str | None:
    """Why a GPU with this ``CL_DEVICE_VERSION`` string and memory sizes (bytes) cannot be used, or None."""
    import re

    m = re.match(r"OpenCL (\d+)\.(\d+)", version.strip())
    if not m:
        return f"unknown OpenCL version {version.strip()!r}"
    if (int(m[1]), int(m[2])) < MIN_OPENCL:
        return f"OpenCL {m[1]}.{m[2]} < {MIN_OPENCL[0]}.{MIN_OPENCL[1]}"
    if global_mem < MIN_GLOBAL_MEM_MB * 2**20:
        return f"{global_mem // 2**20} MB GPU memory < {MIN_GLOBAL_MEM_MB} MB"
    if max_alloc < MIN_ALLOC_MB * 2**20:
        return f"max. buffer {max_alloc // 2**20} MB < {MIN_ALLOC_MB} MB"
    return None


#: ``gpu`` (default) or ``all``: ``all`` also accepts CPU OpenCL devices such as PoCL, for tests and CI on machines
#: without a GPU; a CPU device is no faster than the CPU path.
ENV_DEVICES = "MAPLOCATE_OPENCL_DEVICES"


def _device_type(cl):
    kind = os.environ.get(ENV_DEVICES, "gpu").strip().lower()
    if kind not in ("gpu", "all"):
        raise ValueError(f"{ENV_DEVICES}={kind!r}: use 'gpu' or 'all'")
    return cl.device_type.ALL if kind == "all" else cl.device_type.GPU


def _gpus():
    """``(usable OpenCL GPUs, reasons for the others)``; the first usable one is taken."""
    import pyopencl as cl

    kind = _device_type(cl)
    usable, rejected = [], []
    for platform in cl.get_platforms():
        try:
            devices = platform.get_devices(device_type=kind)
        except cl.Error:  # DEVICE_NOT_FOUND: e.g. a CPU-only platform (PoCL) when looking for GPUs
            continue
        for d in devices:
            why = check_device(d.version, d.global_mem_size, d.max_mem_alloc_size)
            (rejected.append(f"{d.name.strip()}: {why}") if why else usable.append(d))
    return usable, rejected


def probe() -> tuple[str | None, str]:
    """``(device, "ok")`` for the first usable OpenCL GPU (:func:`check_device`), or ``(None, reason)``."""
    try:
        import pyopencl as cl
        import reikna  # noqa: F401
    except ImportError as e:
        return None, f"the 'gpu' extra is not installed ({e.name}; uv sync --extra gpu)"
    try:
        usable, rejected = _gpus()
    except cl.Error as e:
        return None, f"no OpenCL platform ({e})"
    if not usable:
        return None, "no usable OpenCL GPU" + (f" ({'; '.join(rejected)})" if rejected else "")
    d = usable[0]
    return f"{d.name.strip()} ({d.platform.name.strip()}, {d.version.strip()})", "ok"


#: Self-test tolerance: the largest deviation from the float64 reference, relative to the largest value
SELF_TEST_TOLERANCE = 1e-4


@dataclass
class SelfTest:
    """Result of :func:`self_test`: the GPU computed a small coarse-stage case like the CPU (or not)."""

    ok: bool
    detail: str  # e.g. "max. rel. error 2.1e-07, 0.62 s" or the error
    seconds: float = 0.0


def self_test() -> SelfTest:
    """A small coarse-stage case on the first usable GPU (:class:`GpuCorrelator`: kernel build, FFT plans, two
    windows, an odd number of templates) against a float64 NumPy reference. Catches drivers that build or run the
    kernels wrongly; about 1 s, most of it compiling. Run once per process (:func:`resolve`)."""
    import time

    t0 = time.perf_counter()
    try:
        rng = np.random.default_rng(15)
        hh, ww, d, n = 96, 128, 40, 7  # n odd: the last template has no partner (NaN factor)
        images = [np.zeros((hh, ww), np.float32) for _ in range(2)]
        for img, (h, w) in zip(images, ((90, 120), (70, 110)), strict=True):
            img[:h, :w] = rng.random((h, w), np.float32)
        tpl = (rng.random((n, d, d), np.float32) - 0.5).astype(np.float32)
        inv = (1 / np.sqrt((tpl.astype(np.float64) ** 2).sum(axis=(1, 2)))).astype(np.float32)
        with GpuCorrelator() as g:  # released before the run's own workers create theirs
            got = g.max_corr(images, tpl, inv)
        err = 0.0
        for img, g in zip(images, got, strict=True):
            fi = np.fft.rfft2(img.astype(np.float64))
            ref = np.full((hh, ww), -np.inf)
            for k in range(n):
                pad = np.zeros((hh, ww))
                pad[:d, :d] = tpl[k]
                c = np.fft.irfft2(fi * np.conj(np.fft.rfft2(pad)), s=(hh, ww))
                ref = np.maximum(ref, c * float(inv[k]))
            if g.shape != ref.shape or not np.all(np.isfinite(g)):
                return SelfTest(False, "wrong shape or non-finite values", time.perf_counter() - t0)
            err = max(err, float(np.abs(g - ref).max() / np.abs(ref).max()))
    except Exception as e:  # a driver or build error is a failed test, not a crash
        return SelfTest(False, f"{type(e).__name__}: {e}", time.perf_counter() - t0)
    dt = time.perf_counter() - t0
    if not err <= SELF_TEST_TOLERANCE:
        return SelfTest(False, f"max. rel. error {err:.1e} > {SELF_TEST_TOLERANCE:.0e}", dt)
    return SelfTest(True, f"max. rel. error {err:.1e}, {dt:.2f} s", dt)


_resolved: dict[str, tuple[str | None, str]] = {}


def resolve(mode: str) -> str | None:
    """``--gpu`` auto | on | off -> the device to use, or None for the CPU: discovery (:func:`probe`), then the
    :func:`self_test` (once per process). ``auto`` falls back to the CPU with the reason logged; ``on`` without a
    usable GPU, or with a failed self-test, is an error."""
    if mode == "off":
        return None
    if mode not in _resolved:
        device, why = probe()
        if device is not None:
            t = self_test()
            if t.ok:
                log.info("GPU self-test passed on %s (%s)", device, t.detail)
            else:
                device, why = None, f"the GPU self-test failed on {device} ({t.detail})"
        _resolved[mode] = (device, why)
    device, why = _resolved[mode]
    if device is None and mode == "on":
        raise RuntimeError(f"--gpu on, but {why}")
    if device is None:  # a failed self-test is worth a warning; a machine without a GPU is not
        log.log(logging.WARNING if "self-test" in why else logging.INFO, "Coarse stage on the CPU: %s", why)
    return device


def report() -> list[str]:
    """``maplocate gpu``: every OpenCL platform and GPU with its check, the chosen device, and the self-test."""
    try:
        from importlib.metadata import version

        import pyopencl as cl
        import reikna  # noqa: F401
    except ImportError as e:
        return [f"GPU backend: not installed ({e.name}; uv sync --extra gpu)", "coarse stage: CPU"]
    out = [f"pyopencl {version('pyopencl')}, reikna {version('reikna')}"]
    out.append(f"requirements: OpenCL >= {MIN_OPENCL[0]}.{MIN_OPENCL[1]}, >= {MIN_GLOBAL_MEM_MB} MB GPU memory")
    try:
        platforms = cl.get_platforms()
    except cl.Error as e:
        return [*out, f"no OpenCL platform ({e})", "coarse stage: CPU"]
    for p in platforms:
        out.append(f"platform: {p.name.strip()} ({p.version.strip()})")
        for d in p.get_devices():
            kind = "GPU" if d.type & cl.device_type.GPU else "CPU" if d.type & cl.device_type.CPU else "other"
            mem = f"{d.global_mem_size // 2**20} MB, {d.max_compute_units} CUs, {d.max_clock_frequency} MHz"
            if d.type & _device_type(cl):  # GPUs; every device with MAPLOCATE_OPENCL_DEVICES=all
                why = check_device(d.version, d.global_mem_size, d.max_mem_alloc_size)
                verdict = "usable" if why is None else f"not usable: {why}"
            else:
                verdict = f"not used (not a GPU; {ENV_DEVICES}=all for tests)"
            out.append(f"  {kind}: {d.name.strip()}, {d.version.strip()}, {mem}: {verdict}")
    device, why = probe()
    if device is None:
        return [*out, f"coarse stage: CPU ({why})"]
    t = self_test()  # the first run on a machine compiles the FFT kernels (≈ 10 s), later runs use pyopencl's cache
    out.append(f"chosen: {device}")
    out.append(f"self-test: {'passed' if t.ok else 'FAILED'} ({t.detail})")
    out.append(f"coarse stage with --gpu auto: {'GPU' if t.ok else 'CPU'}")
    return out


def free_mb(device) -> int | None:
    """Free GPU memory in MB, for the log only. Standard OpenCL has no such query; AMD's extension
    ``cl_amd_device_attribute_query`` has one, and it is asked only if the device lists it. Other vendors: None."""
    try:
        if "cl_amd_device_attribute_query" not in device.extensions.split():
            return None
        return int(device.global_free_memory_amd[0]) // 1024
    except Exception:
        return None


class GpuCorrelator:
    """Max over templates of the normalized circular correlation, per window, on the GPU (one per process).

    Errors of queued commands (out of resources, a driver reset) are raised by pyopencl at the next blocking call,
    the result's ``get()``; afterwards the context is not reused (the GPU worker hands its work to the CPU,
    ``search.two_pool_pipeline``). :meth:`close` (or ``with``) waits for the queue and frees buffers and plans."""

    def __init__(self):
        import pyopencl as cl
        from reikna.cluda import ocl_api

        usable, rejected = _gpus()
        if not usable:
            raise RuntimeError("no usable OpenCL GPU" + (f" ({'; '.join(rejected)})" if rejected else ""))
        self.device = usable[0]  # the same device as probe()
        log.debug(
            "OpenCL context on %s (%s), %s MB free",
            self.device.name.strip(),
            self.device.version.strip(),
            free_mb(self.device) or "?",
        )
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        self.thread = ocl_api().Thread(self.queue)
        prg = cl.Program(self.ctx, _KERNELS).build()
        log.debug("OpenCL kernels built")
        self._pad, self._mul, self._max = (cl.Kernel(prg, n) for n in ("pad_pairs", "mul_conj", "pair_max"))
        self._ffts: dict[tuple[int, int, int], object] = {}
        self._buffers: dict[tuple[int, int, int], tuple] = {}

    def __enter__(self) -> GpuCorrelator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Wait for the queued commands, then free the working buffers and FFT plans (idempotent). The context and
        queue go with the object; an exiting process frees everything anyway, this makes it explicit and early."""
        q = getattr(self, "queue", None)
        if q is None:
            return
        try:
            q.finish()
        except Exception as e:  # a broken context: nothing to wait for
            log.debug("OpenCL queue.finish at close: %s", e)
        for bufs in self._buffers.values():
            for b in bufs:
                b.data.release()
        self._buffers.clear()
        self._ffts.clear()
        log.debug("OpenCL correlator closed, %s MB free", free_mb(self.device) or "?")
        self.queue = self.thread = self.ctx = None

    @staticmethod
    def _bounded(cache: dict) -> None:
        """Make room for one more entry: drop the oldest beyond :data:`MAX_CACHED` (dicts keep insertion order)."""
        while len(cache) >= MAX_CACHED:
            old = cache.pop(next(iter(cache)))
            if isinstance(old, tuple):  # a set of working buffers
                for b in old:
                    b.data.release()

    def _fft(self, batch: int, hh: int, ww: int):
        key = (batch, hh, ww)
        if key not in self._ffts:
            from reikna.fft import FFT

            self._bounded(self._ffts)
            self._ffts[key] = FFT(np.empty((batch, hh, ww), np.complex64), axes=(1, 2)).compile(self.thread)
        return self._ffts[key]

    def upload(self, images: list[np.ndarray]) -> list:
        """The windows' spectra on the GPU (float32 images of one DFT size, zero-padded as ``CircleCoarseMatcher``
        prepares them); computed once per block and used for every scale."""
        import pyopencl.array as cla

        hh, ww = images[0].shape
        fft1 = self._fft(1, hh, ww)
        out = []
        for img in images:
            w = cla.to_device(self.queue, img.astype(np.complex64)[None])
            fw = cla.empty_like(w)
            fft1(fw, w, inverse=0)
            out.append(fw)
        return out

    def start(self, spectra: list, templates: np.ndarray, inv_norms: np.ndarray):
        """Queue ``max_k corr(window, templates[k]) * inv_norms[k]`` for each window (``spectra`` from :meth:`upload`)
        over the full DFT grid (top-left anchored, circular; the caller crops the valid placements) and return a
        function that waits for the result and returns the maps. The GPU works while the caller does CPU work.
        ``templates``: (n, d, d) float32."""
        import pyopencl.array as cla

        q = self.queue
        _b, hh, ww = spectra[0].shape
        n, d = len(templates), templates.shape[1]
        nk = hh * ww
        # pairs per chunk: at most what fits in CHUNK_BUFFER_MB, spread evenly over the chunks (36 pairs = 2 x 18,
        # not 32 + 4 computed as 2 x 32)
        cap = max(1, min(32, CHUNK_BUFFER_MB * 2**20 // (4 * nk * 8)))
        n_pairs = (n + 1) // 2
        pairs = -(-n_pairs // -(-n_pairs // cap))
        fftc = self._fft(pairs, hh, ww)
        key = (pairs, hh, ww)
        if key not in self._buffers:  # reused: the queue is in order
            self._bounded(self._buffers)
            self._buffers[key] = tuple(cla.empty(q, (pairs, hh, ww), np.complex64) for _ in range(4))
        tp, z, prod, corr = self._buffers[key]
        tpl = cla.to_device(q, np.ascontiguousarray(templates, np.float32))
        bests = [cla.empty(q, (hh, ww), np.float32).fill(-np.inf) for _ in spectra]
        for h0 in range(0, n, 2 * pairs):
            npairs = min(pairs, (n - h0 + 1) // 2)
            inv = np.full(2 * pairs, np.nan, np.float32)  # NaN for missing partners: fmax ignores NaN operands
            inv[: min(2 * pairs, n - h0)] = inv_norms[h0 : h0 + 2 * pairs]
            inv_g = cla.to_device(q, inv)
            args = (np.int32(h0), np.int32(n), np.int32(d), np.int32(hh), np.int32(ww))
            self._pad(q, (ww, hh, pairs), None, tp.data, tpl.data, *args)
            fftc(z, tp, inverse=0)
            for fw, best in zip(spectra, bests, strict=True):
                self._mul(q, (pairs * nk,), None, prod.data, fw.data, z.data, np.int32(nk))
                fftc(corr, prod, inverse=1)  # reikna's inverse FFT is normalized
                self._max(q, (ww, hh), None, best.data, corr.data, inv_g.data, np.int32(npairs), *args[3:])
        return lambda: [b.get() for b in bests]

    def max_corr(self, images: list[np.ndarray], templates: np.ndarray, inv_norms: np.ndarray) -> list[np.ndarray]:
        """:meth:`upload` and :meth:`start` in one call, waiting for the maps."""
        return self.start(self.upload(images), templates, inv_norms)()

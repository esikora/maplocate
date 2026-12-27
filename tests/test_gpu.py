"""The optional GPU backend of the circle coarse stage (gpu.py): equal to the CPU path to float32 rounding.

Tests that need a device are marked 'gpu' and skip without the 'gpu' extra or an OpenCL GPU (CI has neither)."""

import json
import math

import cv2
import numpy as np
import pytest
from test_matchers import _field_pattern

from maplocate import geo, gpu
from maplocate.cli import main
from maplocate.results import read_csv_results
from maplocate.tiles import TileStore, build_mosaic

DEVICE, WHY = gpu.probe()


def test_resolve_modes(monkeypatch):
    assert gpu.resolve("off") is None
    monkeypatch.setattr(gpu, "_resolved", {})
    monkeypatch.setattr(gpu, "probe", lambda: (None, "no OpenCL GPU"))
    assert gpu.resolve("auto") is None
    with pytest.raises(RuntimeError, match="no OpenCL GPU"):
        gpu.resolve("on")
    monkeypatch.setattr(gpu, "_resolved", {})  # resolved once per process: start over
    monkeypatch.setattr(gpu, "probe", lambda: ("Some GPU", "ok"))
    monkeypatch.setattr(gpu, "self_test", lambda: gpu.SelfTest(True, "max. rel. error 1e-07"))
    assert gpu.resolve("auto") == "Some GPU"


def test_a_failed_self_test_falls_back_to_the_cpu(monkeypatch, caplog):
    monkeypatch.setattr(gpu, "_resolved", {})
    monkeypatch.setattr(gpu, "probe", lambda: ("Some GPU", "ok"))
    monkeypatch.setattr(gpu, "self_test", lambda: gpu.SelfTest(False, "max. rel. error 3e-01 > 1e-04"))
    assert gpu.resolve("auto") is None
    assert "self-test failed on Some GPU" in caplog.text and "3e-01" in caplog.text
    with pytest.raises(RuntimeError, match="self-test failed on Some GPU"):
        gpu.resolve("on")


def test_report_without_a_usable_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "probe", lambda: (None, "no usable OpenCL GPU"))
    lines = gpu.report()
    assert lines[-1].startswith("coarse stage: CPU")


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
def test_self_test_passes_on_this_gpu():
    t = gpu.self_test()
    assert t.ok, t.detail
    assert "max. rel. error" in t.detail


def test_device_requirements():
    gb, mb = 2**30, 2**20
    assert gpu.check_device("OpenCL 2.0 AMD-APP (3075.13)", 4 * gb, gb) is None
    assert gpu.check_device("OpenCL 1.2 ", gb, 256 * mb) is None
    assert gpu.check_device("OpenCL 3.0 NEO", 8 * gb, 4 * gb) is None
    assert "1.1 < 1.2" in gpu.check_device("OpenCL 1.1 Mesa", 4 * gb, gb)
    assert "512 MB GPU memory" in gpu.check_device("OpenCL 2.0", 512 * mb, 128 * mb)
    assert "max. buffer 32 MB" in gpu.check_device("OpenCL 2.0", 2 * gb, 32 * mb)
    assert "unknown OpenCL version" in gpu.check_device("garbage", 2 * gb, gb)


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
@pytest.mark.parametrize("n", [1, 7, 70])
def test_correlator_equals_the_cpu_loop(n):
    rng = np.random.default_rng(n)
    hh, ww, d = 192, 256, 50
    images = []
    for h, w in ((180, 240), (150, 250)):  # two windows of one DFT size, zero-padded differently
        img = np.zeros((hh, ww), np.float32)
        img[:h, :w] = cv2.GaussianBlur((rng.random((h, w)) > 0.9).astype(np.float32), (0, 0), 1.5)
        images.append(img)
    tpl = (rng.random((n, d, d)) - 0.5).astype(np.float32)  # n odd: the last template has no partner
    inv = (1 / np.sqrt((tpl**2).sum(axis=(1, 2)))).astype(np.float32)
    got = gpu.GpuCorrelator().max_corr(images, tpl, inv)
    for img, g in zip(images, got, strict=True):
        fi, best = cv2.dft(img), np.full((hh, ww), -np.inf, np.float32)
        for k in range(n):
            p = np.zeros((hh, ww), np.float32)
            p[:d, :d] = tpl[k]
            c = cv2.idft(cv2.mulSpectrums(fi, cv2.dft(p), 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
            best = np.maximum(best, c * inv[k])
        np.testing.assert_allclose(g, best, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
def test_coarse_stage_on_the_gpu_gives_the_cpu_candidates():
    """CoarseToFineMatcher with mirroring and contrast levels: the same candidates (poses exactly, scores to 1e-5)."""
    from maplocate.edgemap import RepSource, represent_block
    from maplocate.matchers import CoarseToFineMatcher

    big = _field_pattern(1536, seed=7)
    ref = cv2.flip(big[500:820, 600:940], 1)
    kw = {"angles": range(0, 360, 30), "scales": (0.9, 1.0, 1.1), "coarse": "circle", "mirror": True}
    kw |= {"contrast_levels": (1.0, 1.6), "render_once": True}
    reps = represent_block(big, np.ones(big.shape, bool))
    sources = [RepSource(reps, (1024, 1024), origin=(-256, -256)), RepSource(reps, (1024, 1280), origin=(0, -256))]
    cpu, on_gpu = CoarseToFineMatcher(ref, **kw), CoarseToFineMatcher(ref, **kw)
    on_gpu.use_gpu(gpu.GpuCorrelator())
    a, b = cpu.coarse_sources(sources, 3), on_gpu.coarse_sources(sources, 3)
    for ca, cb in zip(a, b, strict=True):
        assert [(c.x, c.y, c.angle, c.scale, c.extra) for c in ca] == [
            (c.x, c.y, c.angle, c.scale, c.extra) for c in cb
        ]
        assert max(abs(x.score - y.score) for x, y in zip(ca, cb, strict=True)) < 1e-5
    assert a[0][0].extra.get("mirrored")


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
def test_search_and_smart_with_the_gpu_worker_equal_the_cpu(tile_cache, tmp_path):
    """'search --gpu on' (GPU worker + CPU refinement) and 'smart' S1 on the GPU worker give the CPU's results."""
    lat, lon = tile_cache.lat, tile_cache.lon
    box = geo.TileBox.centered_on(lon, lat, 15, 7)
    gray = build_mosaic(TileStore(tile_cache.layer, tile_cache.root), box).gray()
    cx, cy = box.lonlat_to_pixel(lon, lat)
    m = cv2.getRotationMatrix2D((cx, cy), 180.0, 1.0 / 1.3)
    m[0, 2] += 200 - cx
    m[1, 2] += 180 - cy
    img = tmp_path / "frag.png"
    cv2.imwrite(str(img), cv2.warpAffine(gray, m, (400, 360)))
    bbox = [str(v) for v in (lon - 0.04, lat - 0.025, lon + 0.04, lat + 0.025)]
    cache = ["--cache", str(tile_cache.root)]
    main([*cache, "edgemap", "build", "--bbox", *bbox, "--workers", "1"])
    runs = {}
    for strategy in ("scan", "smart"):
        for mode in ("off", "on"):
            out = tmp_path / f"{strategy}_{mode}" / "results.csv"
            args = [*cache, "search", str(img), "--region", "", "--bbox", *bbox, "--out", str(out), "--engine"]
            args += ["hybrid", "--window", "8", "--step", "2", "--scales", "1.15:1.45:0.15", "--workers", "2"]
            main([*args, "--edgemap", "--strategy", strategy, "--gpu", mode])
            meta = json.loads((out.parent / "run.json").read_text(encoding="utf-8"))
            assert (meta["coarse_backend"] == "cpu") == (mode == "off")
            runs[strategy, mode] = sorted(read_csv_results(out), key=lambda r: (r.x0, r.y0, -r.score))
    for strategy in ("scan", "smart"):
        a, b = runs[strategy, "off"], runs[strategy, "on"]
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            assert (x.x0, x.y0, x.angle, x.scale) == (y.x0, y.y0, y.angle, y.scale)
            assert math.isclose(x.score, y.score, abs_tol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
def test_correlator_bounds_its_caches_and_closes():
    """At most MAX_CACHED buffer sets and FFT plans per correlator (oldest freed first); close() waits for the queue,
    frees them and is idempotent (OpenCL review)."""
    rng = np.random.default_rng(1)
    with gpu.GpuCorrelator() as g:
        for hh, ww in ((64, 64), (64, 96), (96, 96)):  # three DFT sizes: three keys
            img = rng.random((hh, ww), np.float32)
            tpl = (rng.random((3, 20, 20)) - 0.5).astype(np.float32)
            g.max_corr([img], tpl, np.ones(3, np.float32))
            assert len(g._buffers) <= gpu.MAX_CACHED and len(g._ffts) <= gpu.MAX_CACHED
        assert (96, 96) in {k[1:] for k in g._buffers}  # the newest kept
    assert g.queue is None and not g._buffers and not g._ffts
    g.close()  # idempotent


def test_free_memory_is_optional():
    """Only the log uses the AMD extension: a device without it (any other vendor) gives None, never an error."""

    class Standard:  # a device as pyopencl shows it, without cl_amd_device_attribute_query
        extensions = "cl_khr_fp64 cl_khr_global_int32_base_atomics"

        @property
        def global_free_memory_amd(self):
            raise AssertionError("must not be queried")

    class Amd:
        extensions = "cl_khr_fp64 cl_amd_device_attribute_query"
        global_free_memory_amd = [4_143_337]  # KB, as the R9 380 reports it

    assert gpu.free_mb(Standard()) is None
    assert gpu.free_mb(Amd()) == 4046


def _gpu_worker_init():
    from maplocate import runlog, search

    runlog.attach_worker("gpu")
    search._start_correlator()


def _noop(item):
    return item, item


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE is None, reason=f"no GPU backend: {WHY}")
def test_the_gpu_worker_closes_its_correlator_at_a_normal_end(tmp_path):
    """The worker is spawned (not forked), so its atexit handler runs: on Linux the real check of search.new_pool."""
    from maplocate import runlog, search

    d = tmp_path / "logs"
    runlog.start(d)
    try:
        ex = search.new_pool(1, initializer=_gpu_worker_init)
        assert ex.submit(_noop, 1).result() == (1, 1)
        search._close_pool(ex)
    finally:
        runlog.stop()
    text = "\n".join(p.read_text(encoding="utf-8") for p in d.glob("gpu-*.log"))
    assert "OpenCL correlator closed" in text


class _FakeError(Exception):
    pass


class _FakePlatform:
    def __init__(self, devices):
        self.devices = devices

    def get_devices(self, device_type):
        found = [d for d in self.devices if device_type == "ALL" or d.kind == device_type]
        if not found:
            raise _FakeError("DEVICE_NOT_FOUND")
        return found


def _fake_device(name, kind):
    import types

    return types.SimpleNamespace(
        name=name, kind=kind, version="OpenCL 3.0 PoCL", global_mem_size=8 << 30, max_mem_alloc_size=2 << 30
    )


@pytest.mark.parametrize(("env", "expected"), [(None, ["Radeon"]), ("gpu", ["Radeon"]), ("all", ["Radeon", "pocl"])])
def test_cpu_opencl_devices_only_on_request(monkeypatch, env, expected):
    """MAPLOCATE_OPENCL_DEVICES=all accepts CPU devices (PoCL in CI); a platform without a GPU is skipped, not fatal."""
    import sys
    import types

    cl = types.SimpleNamespace(
        Error=_FakeError,
        device_type=types.SimpleNamespace(GPU="GPU", ALL="ALL"),
        get_platforms=lambda: [
            _FakePlatform([_fake_device("pocl", "CPU")]),
            _FakePlatform([_fake_device("Radeon", "GPU")]),
        ],
    )
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    if env is None:
        monkeypatch.delenv(gpu.ENV_DEVICES, raising=False)
    else:
        monkeypatch.setenv(gpu.ENV_DEVICES, env)
    usable, rejected = gpu._gpus()
    assert sorted(d.name for d in usable) == sorted(expected) and rejected == []
    monkeypatch.setenv(gpu.ENV_DEVICES, "cpu")
    with pytest.raises(ValueError, match="'gpu' or 'all'"):
        gpu._gpus()

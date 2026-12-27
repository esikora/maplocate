"""Circle coarse stage: the rotated *reference*, cropped to its inscribed disk, correlated with the mosaic via FFT.

Rotating the reference instead of the mosaic needs a mask for the corners; cropping to the inscribed disk makes the
mask the same for every angle, so the normalization terms (local sum and energy of the mosaic under the disk) are
computed once per scale and shared by all angles (measured on a real puzzle fragment: 7.2x faster than the
rectangular coarse stage and, as the coarse stage of the hybrid, at least as discriminative).

Per scale, the correlations of all hypotheses (angles x fragment contrast levels) are reduced to one running maximum;
the local deviation, the validity mask and the clipping are applied once per scale, and the winning angle and level
are recovered exactly at the few peaks. Spectra are packed real spectra (CCS).

Conventions are those of :class:`RotScaleTemplateMatcher`: ``angle`` is the CCW rotation map -> reference, ``x``/``y``
the reference centre in full-resolution mosaic pixels, ``scale`` map px per reference px.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence

import cv2
import numpy as np

from ..preprocess import get_representation, resize, to_gray
from .base import Match, Matcher
from .template import Peak, Rendering, non_max_suppression, represent

Hyp = tuple[float, float]  # (contrast level, angle)


def _dft(a: np.ndarray) -> np.ndarray:
    """Packed real spectrum (CCS): half the work and memory of a full complex spectrum, identical correlations."""
    return cv2.dft(a)


class _Spectra(Mapping):
    """The template spectra of one scale, computed on access: they are not cached (a cache of all of them needed
    1 MiB per hypothesis at 16×16-tile windows, 1.8–5.5 GiB per process for the grid of 'detailed'); blocks of
    windows share each spectrum instead (:meth:`CircleCoarseMatcher.max_maps_many`)."""

    def __init__(self, keys: list, make):
        self._keys, self._make = keys, make

    def __getitem__(self, k):
        return self._make(k)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


def _corr(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Circular cross-correlation from two spectra (top-left anchored)."""
    return cv2.idft(cv2.mulSpectrums(fa, fb, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)


class CircleCoarseMatcher(Matcher):
    """Masked NCC of disk-cropped, rotated reference templates over the mosaic, via FFT.

    ``levels`` are fragment-side contrast levels (Canny threshold divisors, ``edges`` only); the mosaic is always
    represented at level 1. A template's spectrum is computed for the window's DFT size when it is used, once per
    block of windows (:meth:`max_maps_many`); only the mask spectra (one per scale) are kept per window size.
    """

    name = "circle_coarse"

    def __init__(
        self,
        reference: np.ndarray,
        representation: str = "edges",
        angles: Sequence[float] = tuple(range(0, 360, 10)),
        scales: Sequence[float] = (1.0, 1.15, 1.3, 1.45, 1.6),
        work_scale: float = 0.125,
        peak_radius_px: float = 120.0,
        min_valid: float = 0.9,
        rep_scale: float | None = 0.5,
        levels: Sequence[float] = (1.0,),
        render_scale: float | Sequence[float] | None = None,
        scale_norm: Mapping[float, tuple[float, float]] | None = None,
    ):
        """``scale_norm``: ``{scale: (mean, std)}`` of the max maps on random windows (:meth:`null_stats`); peak
        scores then become ``(ncc - mean) / std`` of their scale, so peaks of different scales are comparable (small
        templates give higher chance peaks). None: raw NCC."""
        self.reference = to_gray(reference)
        self.render_scale = render_scale
        self.scale_norm = (
            None if scale_norm is None else {float(k): (float(m), float(sd)) for k, (m, sd) in scale_norm.items()}
        )
        #: optional GPU backend for the max over hypotheses (``gpu.GpuCorrelator``, set per process by
        #: ``CoarseToFineMatcher.use_gpu``); None = the CPU loop
        self.gpu = None
        self._gpu_stacks: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self.representation = representation
        self._rep = get_representation(representation)
        self.rep_scale = max(rep_scale or work_scale, work_scale)
        self.angles = [float(a) for a in angles]
        self.scales = [float(s) for s in scales]
        self.levels = [float(v) for v in levels]
        self.work_scale = work_scale
        self.peak_radius_px = peak_radius_px
        self.min_valid = min_valid
        # scale -> (d, n, {(level, angle): (zero-mean disk template, its norm, its variance)})
        self._templates: dict[float, tuple[int, float, dict[Hyp, tuple[np.ndarray, float, float]]]] = {}
        self._masks: dict[float, np.ndarray] = {}
        # scale -> (hypotheses, (H, d*d) templates divided by their norms): pose recovery at the peaks
        self._stacks: dict[float, tuple[list[Hyp], np.ndarray]] = {}
        renderings = {
            lv: Rendering(self.reference, get_representation(representation, lv), self.rep_scale, render_scale)
            for lv in self.levels
        }
        for s in self.scales:
            per_hyp = {}
            for lv in self.levels:
                t = renderings[lv].at(s, work_scale)
                h, w = t.shape
                d = min(h, w)
                yy, xx = np.mgrid[0:d, 0:d]
                mask = (((xx + 0.5 - d / 2) ** 2 + (yy + 0.5 - d / 2) ** 2) <= (d / 2 - 1) ** 2).astype(np.float32)
                n = float(mask.sum())
                for a in self.angles:
                    m = cv2.getRotationMatrix2D((w / 2, h / 2), -a, 1.0)  # map = R(-a)(reference)
                    m[0, 2] += d / 2 - w / 2
                    m[1, 2] += d / 2 - h / 2
                    r = cv2.warpAffine(t, m, (d, d), flags=cv2.INTER_LINEAR, borderValue=0)
                    t0 = (r - float((r * mask).sum() / n)) * mask
                    energy = float((t0**2).sum())
                    if energy <= 1e-9:  # no edges at this level (flat or very low-contrast fragment): NCC undefined
                        continue
                    per_hyp[(lv, a)] = (t0, math.sqrt(energy), energy / n)
            if not per_hyp:  # nothing to correlate at this scale
                continue
            self._templates[s] = (d, n, per_hyp)
            self._masks[s] = mask
            keys = list(per_hyp)
            self._stacks[s] = (keys, np.stack([per_hyp[k][0].ravel() / (per_hyp[k][1] + 1e-9) for k in keys]))
        self._spectra_cache: dict[tuple[int, int], dict[float, tuple[np.ndarray, dict[Hyp, np.ndarray]]]] = {}

    def _represent(self, img: np.ndarray, scale: float = 1.0) -> np.ndarray:
        return represent(img, self._rep, scale, self.rep_scale, self.work_scale)

    def footprint_px(self) -> int:
        # the disk is rotation invariant: its diameter is the short side of the reference
        return int(math.ceil(min(self.reference.shape[:2]) * max(self.scales)))

    def describe(self) -> dict:
        return {
            "matcher": self.name,
            "representation": self.representation,
            "angles": f"{self.angles[0]}..{self.angles[-1]} ({len(self.angles)})",
            "scales": f"{self.scales[0]}..{self.scales[-1]} ({len(self.scales)})",
            "levels": self.levels,
            "work_scale": self.work_scale,
            "rep_scale": self.rep_scale,
            "render_scale": self.render_scale,
            "scale_norm": self.scale_norm is not None,
        }

    def memory_mb(self, window_tiles: int, block: int = 1, mosaic: bool = True) -> float:
        """Templates and pose stacks, one mask spectrum per scale, and per window of a block (:meth:`max_maps_many`)
        its padded image and 3 spectra, the per-scale terms (≈ 4 maps) and one max map per scale. ``block`` 0: the
        fixed part only (the mirrored stage, which runs after the plain one on the same block)."""
        side = cv2.getOptimalDFTSize(math.ceil(window_tiles * 256 * self.work_scale))
        spectrum = side * side * 4
        templates = sum(t.nbytes for _d, _n, ph in self._templates.values() for t, _a, _b in ph.values())
        templates += sum(st.nbytes for _k, st in self._stacks.values())
        n_scales = len(self._templates)
        per_window = (8 + n_scales) * spectrum
        return (templates + n_scales * spectrum + block * per_window) / 2**20 + super().memory_mb(
            window_tiles, block, mosaic
        )

    def _spectra(self, shape: tuple[int, int]) -> dict[float, tuple[np.ndarray, Mapping[Hyp, np.ndarray]]]:
        if shape not in self._spectra_cache:
            hh, ww = shape
            out = {}
            for s, (d, _n, per_hyp) in self._templates.items():
                if d > hh or d > ww:
                    continue

                def spectrum(t: np.ndarray, d: int = d) -> np.ndarray:
                    pad = np.zeros((hh, ww), np.float32)
                    pad[:d, :d] = t
                    return _dft(pad)

                out[s] = (
                    spectrum(self._masks[s]),
                    # no reference to self: a matcher -> cache -> closure -> matcher cycle kept every case's matcher
                    # alive until the cyclic GC ran
                    _Spectra(list(per_hyp), lambda k, f=spectrum, p=per_hyp: f(p[k][0])),
                )
            self._spectra_cache = {shape: out}  # one window size per run; do not keep stale sizes
        return self._spectra_cache[shape]

    def _prepare(self, mosaic: np.ndarray | None, valid: np.ndarray | None, prepared=None):
        """Mosaic representation (zero outside valid content) padded to the DFT size, and its three spectra.
        ``prepared``: (representation, valid mask) at the work scale, e.g. from the precomputed edge map."""
        if prepared is not None:
            rep, vw = prepared
        else:
            rep = self._represent(to_gray(mosaic))
            vw = (
                np.ones(rep.shape, np.float32)
                if valid is None
                else (resize(valid.astype(np.uint8) * 255, self.work_scale) > 127).astype(np.float32)
            )
        h0, w0 = rep.shape
        hh, ww = cv2.getOptimalDFTSize(h0), cv2.getOptimalDFTSize(w0)
        img = np.zeros((hh, ww), np.float32)
        v = np.zeros((hh, ww), np.float32)
        img[:h0, :w0] = rep * vw
        v[:h0, :w0] = vw
        return img, (h0, w0), _dft(img), _dft(img * img), _dft(v)

    def _scale_terms(self, s: float, fm, fi, fi2, fv, h0: int, w0: int):
        """Per scale: placement grid size and the shared normalization (deviation under the disk, invalid placements).
        None if the disk does not fit."""
        d, n, per_hyp = self._templates[s]
        ny, nx = h0 - d + 1, w0 - d + 1
        if ny <= 0 or nx <= 0:
            return None
        s1 = _corr(fi, fm)[:ny, :nx]
        s2 = _corr(fi2, fm)[:ny, :nx]
        sv = _corr(fv, fm)[:ny, :nx]
        var = np.maximum(s2 - s1 * s1 / n, 0)  # n * local variance under the disk
        # outside real map content or on flat areas NCC is undefined (spurious values near 1); the flatness threshold
        # is that of the level-1 templates, so adding levels does not change which placements are rejected
        tvar = max((v for (lv, _a), (_t, _nm, v) in per_hyp.items() if lv == self.levels[0]), default=None)
        if tvar is None:  # level 1 is flat (very low contrast): the threshold of the levels that remain
            tvar = max(v for _t, _nm, v in per_hyp.values())
        bad = (sv / n < self.min_valid) | (var / n < 1e-3 * max(tvar, 1e-6))
        return d, ny, nx, np.sqrt(var), bad

    def score_maps(
        self,
        mosaic: np.ndarray,
        valid: np.ndarray | None = None,
        angles: Sequence[float] | None = None,
        level: float | None = None,
    ) -> Iterator[tuple[float, float, int, np.ndarray]]:
        """NCC maps ``(scale, angle, d, res)`` of one contrast level (default: the first); ``res[y, x]`` scores the
        disk of diameter ``d`` with its top-left corner at (x, y) in work-scale pixels. Invalid or flat placements are
        -1. Diagnostic API (one map per hypothesis); the search uses :meth:`max_maps`."""
        lv = self.levels[0] if level is None else float(level)
        _img, (h0, w0), fi, fi2, fv = self._prepare(mosaic, valid)
        for s, (fm, fts) in self._spectra(fi.shape[:2]).items():
            terms = self._scale_terms(s, fm, fi, fi2, fv, h0, w0)
            if terms is None:
                continue
            d, ny, nx, sd, bad = terms
            per_hyp = self._templates[s][2]
            for a in self.angles if angles is None else angles:
                if (lv, a) not in per_hyp:  # flat hypothesis
                    continue
                res = _corr(fi, fts[(lv, a)])[:ny, :nx] / (per_hyp[(lv, a)][1] * sd + 1e-9)
                res[bad] = -1.0
                yield s, a, d, np.clip(res, -1, 1).astype(np.float32)

    def max_maps(
        self, mosaic: np.ndarray | None, valid: np.ndarray | None = None, prepared=None
    ) -> Iterator[tuple[float, int, np.ndarray, np.ndarray]]:
        """Per scale ``(scale, d, best, img)``: the NCC maximized over all angles and levels (same placement grid as
        :meth:`score_maps`), and the padded mosaic representation for :meth:`pose_at`."""
        yield from self.max_maps_many([self._prepare(mosaic, valid, prepared)])[0]

    def max_maps_many(self, windows: list) -> list[list[tuple[float, int, np.ndarray, np.ndarray]]]:
        """:meth:`max_maps` of several windows (each from :meth:`_prepare`) at once: per scale, each template spectrum
        is taken (or computed) once and correlated with every window of that DFT size before the next one, so a
        block of windows needs the spectra of the block, not a cache of all template spectra. Per window the operations
        and their order are those of one window alone."""
        out: list[list] = [[] for _ in windows]
        by_shape: dict[tuple[int, int], list[int]] = {}
        for i, (_img, _hw, fi, _fi2, _fv) in enumerate(windows):
            by_shape.setdefault(fi.shape[:2], []).append(i)
        for shape, idx in by_shape.items():
            gpu_windows = None if self.gpu is None else self.gpu.upload([windows[i][0] for i in idx])
            for s, (fm, fts) in self._spectra(shape).items():
                # on the GPU, the max over hypotheses runs while the CPU computes the normalization terms
                pending = None if gpu_windows is None else self.gpu.start(gpu_windows, *self._gpu_stack(s))
                terms = {}
                for i in idx:
                    _img, (h0, w0), fi, fi2, fv = windows[i]
                    t = self._scale_terms(s, fm, fi, fi2, fv, h0, w0)
                    if t is not None:
                        terms[i] = t
                if not terms:
                    if pending is not None:
                        pending()  # drain
                    continue
                per_hyp = self._templates[s][2]
                if pending is not None:  # the same maximum from the GPU (equal to float32 rounding)
                    maps = dict(zip(idx, pending(), strict=True))
                    best = {i: np.ascontiguousarray(maps[i][:ny, :nx]) for i, (_d, ny, nx, _sd, _bad) in terms.items()}
                else:
                    best = {i: np.full((ny, nx), -np.inf, np.float32) for i, (_d, ny, nx, _sd, _bad) in terms.items()}
                    tmp = {i: np.empty((ny, nx), np.float32) for i, (_d, ny, nx, _sd, _bad) in terms.items()}
                    for k, ft in fts.items():
                        inv = 1.0 / per_hyp[k][1]
                        for i, (_d, ny, nx, _sd, _bad) in terms.items():
                            np.multiply(_corr(windows[i][2], ft)[:ny, :nx], inv, out=tmp[i])
                            np.maximum(best[i], tmp[i], out=best[i])
                for i, (d, _ny, _nx, sd, bad) in terms.items():
                    b = best[i]
                    b /= sd + 1e-9
                    b[bad] = -1.0
                    np.clip(b, -1, 1, out=b)
                    out[i].append((s, d, b, windows[i][0]))
        return out

    def _gpu_stack(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        """The templates of scale ``s`` as one (n, d, d) array and their inverse norms, for the GPU."""
        if s not in self._gpu_stacks:
            per_hyp = self._templates[s][2]
            tpl = np.stack([t0 for t0, _norm, _var in per_hyp.values()]).astype(np.float32)
            inv = np.array([1.0 / norm for _t0, norm, _var in per_hyp.values()], np.float32)
            self._gpu_stacks[s] = (tpl, inv)
        return self._gpu_stacks[s]

    def pose_at(self, s: float, img: np.ndarray, x: int, y: int) -> tuple[Hyp, float]:
        """The hypothesis (level, angle) with the largest normalized correlation at placement (x, y) of scale ``s``,
        and that correlation (before dividing by the local deviation): exact, by one dot product per hypothesis."""
        d = self._templates[s][0]
        keys, stack = self._stacks[s]
        c = stack @ img[y : y + d, x : x + d].ravel()
        i = int(np.argmax(c))
        return keys[i], float(c[i])

    def _norm(self, s: float):
        """The score of a raw NCC peak at scale ``s``: itself, or its z against the scale's null statistics."""
        if self.scale_norm is None:
            return lambda v: v
        if s not in self.scale_norm:
            raise ValueError(f"no scale calibration for scale {s}; calibrated: {sorted(self.scale_norm)}")
        mu, sd = self.scale_norm[s]
        return lambda v: (v - mu) / sd

    def null_stats(self, prepared: list, block: int = 8) -> dict[float, tuple[float, float]]:
        """Mean and standard deviation of every scale's max map over the valid placements of the given windows (each
        ``(representation, valid)`` at the work scale), pooled: the calibration of ``scale_norm``."""
        acc: dict[float, list[float]] = {}
        for b0 in range(0, len(prepared), block):
            for maps in self.max_maps_many([self._prepare(None, None, p) for p in prepared[b0 : b0 + block]]):
                for s, _d, res, _img in maps:
                    v = res[res > -1.0].astype(np.float64)
                    a = acc.setdefault(s, [0.0, 0.0, 0.0])
                    a[0] += v.size
                    a[1] += float(v.sum())
                    a[2] += float((v * v).sum())
        out = {}
        for s, (n, s1, s2) in acc.items():
            if n >= 2:
                mu = s1 / n
                out[s] = (mu, math.sqrt(max(s2 / n - mu * mu, 1e-12)))
        return out

    def _peaks_of(self, maps, per_map: int) -> list[Peak]:
        f = self.work_scale
        radius = max(1, int(self.peak_radius_px * f))
        out: list[Peak] = []
        for s, d, res, img in maps:
            norm = self._norm(s)
            for _ in range(per_map):
                _, mx, _, loc = cv2.minMaxLoc(res)
                if mx <= -1.0:
                    break
                (lv, a), _c = self.pose_at(s, img, *loc)
                out.append((float(norm(mx)), (loc[0] + d / 2) / f, (loc[1] + d / 2) / f, float(a), s, lv))
                cv2.circle(res, loc, radius, -1.0, -1)
        return out

    def peaks(
        self, mosaic: np.ndarray | None, valid: np.ndarray | None = None, per_map: int = 5, prepared=None
    ) -> list[Peak]:
        """Top ``per_map`` peaks of every scale's max map, with the winning angle and level (``Peak`` + level)."""
        return self._peaks_of(self.max_maps(mosaic, valid, prepared), per_map)

    def candidates(
        self, mosaic: np.ndarray | None, valid: np.ndarray | None = None, k: int = 5, prepared=None
    ) -> list[Match]:
        """Up to ``k`` best placements at least ``peak_radius_px`` apart."""
        return non_max_suppression(self.peaks(mosaic, valid, per_map=k + 2, prepared=prepared), self.peak_radius_px, k)

    def candidates_many(self, prepared: list, k: int = 5) -> list[list[Match]]:
        """:meth:`candidates` of several windows (each ``(representation, valid)`` at the work scale) in one block."""
        maps = self.max_maps_many([self._prepare(None, None, p) for p in prepared])
        return [non_max_suppression(self._peaks_of(m, k + 2), self.peak_radius_px, k) for m in maps]

    def match(self, mosaic: np.ndarray, valid: np.ndarray | None = None) -> Match | None:
        c = self.candidates(mosaic, valid, k=1)
        return c[0] if c else None

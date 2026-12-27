"""Rotation- and scale-searching template matchers on structural image representations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from ..preprocess import get_representation, gradient_p90, resize, to_gray
from .base import Match, Matcher

# score, x, y (full-res mosaic px), angle, scale[, fragment contrast level (circle coarse stage)]
Peak = tuple[float, ...]


def _rotate_expand(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate ``img`` by ``angle`` deg (CCW) on an expanded canvas. Returns image and the 2x3 forward matrix."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(math.ceil(h * s + w * c)), int(math.ceil(h * c + w * s))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    return out, m


def _box_sum(integral: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Sums over all th x tw windows (top-left indexed, same shape as matchTemplate output)."""
    return integral[th:, tw:] - integral[:-th, tw:] - integral[th:, :-tw] + integral[:-th, :-tw]


def represent(img: np.ndarray, rep_fn, scale: float, rep_scale: float, work_scale: float) -> np.ndarray:
    """Representation of ``img`` resized by ``scale``: computed at ``rep_scale``, then resampled to ``work_scale``.

    Shared by all matchers, so the coarse stages and the refinement see identical edge maps.
    """
    rep = rep_fn(resize(img, scale * rep_scale))
    return resize(rep, work_scale / rep_scale)


def render_scale_of(scales: Sequence[float]) -> float:
    """The fixed scale at which ``render_once`` renders the templates: the geometric mean of the scale range, so
    that resampling to any searched scale changes the size by at most √(max/min) (1.26× for 1.0–1.6)."""
    return round(math.sqrt(min(scales) * max(scales)), 3)


#: scales below this are rendered separately from those at or above it (``hybrid`` v6)
RENDER_SPLIT = 1.0


def render_scales_of(scales: Sequence[float]) -> float | tuple[float, ...]:
    """The render scale(s) of ``render_once``: :func:`render_scale_of` of the scales at or above ``RENDER_SPLIT`` and,
    if the range reaches below it, of the scales below it as a second rendering. A range on one side of the split
    gives the single render scale of before (1.265 for 1.0–1.6), so its results do not change."""
    lo = [s for s in scales if s < RENDER_SPLIT]
    hi = [s for s in scales if s >= RENDER_SPLIT]
    if not lo or not hi:
        return render_scale_of(scales)
    return (render_scale_of(lo), render_scale_of(hi))


class Rendering:
    """The reference's representation at one contrast level (``rep_fn``), for any scale.

    ``render_scale`` None: rendered anew for every scale (resize, then the representation, e.g. Canny), as before
    ``hybrid`` v5. Otherwise rendered once at ``render_scale`` and the representation resampled to each scale: the
    detector's thresholds then no longer decide, scale by scale, which edges survive, so scores are smooth in scale
    (rendering noise of ±0.02 otherwise).
    """

    def __init__(self, img: np.ndarray, rep_fn, rep_scale: float, render_scale: float | Sequence[float] | None = None):
        self.img, self.rep_fn, self.rep_scale, self.render_scale = img, rep_fn, rep_scale, render_scale
        rs = () if render_scale is None else (render_scale,) if np.isscalar(render_scale) else tuple(render_scale)
        # several render scales (a wide scale range, :func:`render_scales_of`): each scale uses the nearest in log
        self._once = {float(r): rep_fn(resize(img, r * rep_scale)) for r in rs}

    def at(self, scale: float, work_scale: float) -> np.ndarray:
        """The representation of the reference resized by ``scale``, at ``work_scale``."""
        if not self._once:
            return represent(self.img, self.rep_fn, scale, self.rep_scale, work_scale)
        r = min(self._once, key=lambda r: abs(math.log(scale / r)))
        return resize(self._once[r], scale * work_scale / (r * self.rep_scale))


def non_max_suppression(peaks: list[Peak], radius: float, k: int) -> list[Match]:
    """Up to ``k`` best peaks at least ``radius`` apart; margin = score - best score elsewhere."""
    peaks = sorted(peaks, key=lambda p: -p[0])
    r2 = radius**2
    kept: list[Peak] = []
    for p in peaks:
        if all((p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 > r2 for q in kept):
            kept.append(p)
            if len(kept) == k:
                break
    out = []
    for p in kept:
        others = [q[0] for q in peaks if (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2 > r2]
        margin = p[0] - (max(others) if others else -1.0)
        extra = {"level": p[5]} if len(p) > 5 else {}
        out.append(Match(score=p[0], x=p[1], y=p[2], angle=p[3], scale=p[4], margin=margin, extra=extra))
    return out


class RotScaleTemplateMatcher(Matcher):
    """Normalized cross-correlation over a grid of rotations and scales.

    Instead of rotating the template (which would need a mask for the corners),
    the *mosaic representation* is rotated for each angle and the unrotated,
    rescaled reference is slid over it, so the full reference content is used.

    ``work_scale`` downsamples both images before matching (speed); edge
    representations survive moderate downsampling well.
    """

    name = "rotscale_template"

    def __init__(
        self,
        reference: np.ndarray,
        representation: str = "edges",
        angles: Sequence[float] = tuple(range(0, 360, 10)),
        scales: Sequence[float] = (1.0,),
        work_scale: float = 0.5,
        peak_radius_px: float = 60.0,
        min_valid: float = 0.9,
        rep_scale: float | None = None,
        level: float = 1.0,
        render_scale: float | None = None,
    ):
        self.reference = to_gray(reference)
        self.representation = representation
        self.render_scale = render_scale
        self._rep = get_representation(representation)
        # fragment contrast level: applies to the reference only, the mosaic is represented at level 1
        self.level = float(level)
        self._ref_rep = get_representation(representation, self.level)
        # resolution at which the representation is computed (then resampled to work_scale);
        # edges computed on a heavily downsampled image differ from the true field geometry
        self.rep_scale = max(rep_scale or work_scale, work_scale)
        self.angles = [float(a) for a in angles]
        self.scales = [float(s) for s in scales]
        self.work_scale = work_scale
        self.peak_radius_px = peak_radius_px
        self.min_valid = min_valid
        # Templates per scale, at working resolution
        rendering = Rendering(self.reference, self._ref_rep, self.rep_scale, render_scale)
        self._templates = [(s, rendering.at(s, self.work_scale)) for s in self.scales]

    def _represent(self, img: np.ndarray, scale: float = 1.0) -> np.ndarray:
        return represent(img, self._rep, scale, self.rep_scale, self.work_scale)

    def prepare(self, mosaic: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Mosaic representation at work scale (zero outside valid pixels) and the valid mask (float32 0/1)."""
        rep = self._represent(to_gray(mosaic))
        if valid is None:
            return rep, np.ones(rep.shape, np.float32)
        valid_w = (resize(valid.astype(np.uint8) * 255, self.work_scale) > 127).astype(np.float32)
        return rep * valid_w, valid_w

    def template(self, scale: float) -> np.ndarray:
        """The reference representation at one of :attr:`scales`."""
        return next(t for s, t in self._templates if s == scale)

    def footprint_px(self) -> int:
        h, w = self.reference.shape[:2]
        # in mosaic space the placed reference is a rotated rectangle, bounded by its diagonal
        return int(math.ceil(math.hypot(w, h) * max(self.scales)))

    def memory_mb(self, window_tiles: int, block: int = 1, mosaic: bool = True) -> float:
        """The mosaic, plus its representation at the work scale, rotated per angle (≈ 8 float maps)."""
        side = window_tiles * 256 * self.work_scale
        return block * 8 * side * side * 4 / 2**20 + super().memory_mb(window_tiles, block, mosaic)

    def describe(self) -> dict:
        return {
            "matcher": self.name,
            "representation": self.representation,
            "angles": f"{self.angles[0]}..{self.angles[-1]} ({len(self.angles)})",
            "scales": f"{self.scales[0]}..{self.scales[-1]} ({len(self.scales)})",
            "work_scale": self.work_scale,
            "rep_scale": self.rep_scale,
            "level": self.level,
        }

    def peaks(
        self,
        mosaic: np.ndarray,
        valid: np.ndarray | None = None,
        angles: Sequence[float] | None = None,
        per_map: int = 2,
        prepared: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[Peak]:
        """Top ``per_map`` peaks of every (angle, scale) correlation map. ``prepared``: :meth:`prepare` of the
        same mosaic, if the caller needs it too."""
        f = self.work_scale
        rep, valid_w = prepared if prepared is not None else self.prepare(mosaic, valid)
        out: list[Peak] = []
        radius = max(1, int(self.peak_radius_px * f))
        for angle in self.angles if angles is None else angles:
            rot, m = _rotate_expand(rep, angle)
            rot_valid, _ = _rotate_expand(valid_w, angle)
            inv = cv2.invertAffineTransform(m)
            sum_v = cv2.integral(rot_valid, sdepth=cv2.CV_64F)
            sum_i, sum_i2 = cv2.integral2(rot, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
            for scale, tmpl in self._templates:
                th, tw = tmpl.shape
                if th > rot.shape[0] or tw > rot.shape[1]:
                    continue
                res = cv2.matchTemplate(rot, tmpl, cv2.TM_CCOEFF_NORMED)
                np.nan_to_num(res, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
                # Reject placements outside real map content and on flat (texture-less) areas,
                # where normalized correlation is undefined and returns spurious values near 1.
                area = th * tw
                frac = _box_sum(sum_v, th, tw) / area
                mean = _box_sum(sum_i, th, tw) / area
                var = _box_sum(sum_i2, th, tw) / area - mean**2
                res[(frac < self.min_valid) | (var < 1e-3 * max(float(tmpl.var()), 1e-6))] = -1.0
                for _ in range(per_map):
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    if mx <= -1.0:
                        break
                    cx, cy = loc[0] + tw / 2, loc[1] + th / 2
                    ox = inv[0, 0] * cx + inv[0, 1] * cy + inv[0, 2]
                    oy = inv[1, 0] * cx + inv[1, 1] * cy + inv[1, 2]
                    out.append((float(mx), ox / f, oy / f, angle, scale))
                    cv2.circle(res, loc, radius, -1.0, -1)
        return out

    def candidates(self, mosaic: np.ndarray, valid: np.ndarray | None = None, k: int = 5) -> list[Match]:
        """Up to ``k`` best placements at least ``peak_radius_px`` apart."""
        return non_max_suppression(self.peaks(mosaic, valid, per_map=3), self.peak_radius_px, k)

    def match(self, mosaic: np.ndarray, valid: np.ndarray | None = None) -> Match | None:
        c = self.candidates(mosaic, valid, k=1)
        return c[0] if c else None


class CoarseToFineMatcher(Matcher):
    """Coarse rotation/scale search at low resolution, then local refinement of the top-k candidates.

    The coarse pass finds candidate placements cheaply (``coarse_work_scale``, coarse
    angle/scale grid). ``coarse`` selects its matcher: ``"rect"`` rotates the mosaic and slides the
    full reference (:class:`RotScaleTemplateMatcher`); ``"circle"`` correlates disk-cropped rotated
    references via FFT (:class:`~maplocate.matchers.circle.CircleCoarseMatcher`, the "hybrid").
    Each candidate is refined on a crop of the mosaic around it at ``fine_work_scale`` with
    fine angle/scale steps around the coarse estimate. With ``ecc``, the grid's best pose is then
    polished by ECC at a continuous pose (:mod:`~maplocate.matchers.ecc`)
    and the score is the exact NCC there; ``extra`` records the grid score and the ECC shear.
    With ``pixel_validity``, the provider's no-data fill inside present tiles is marked invalid
    and all invalid pixels are filled smoothly first, so no artificial edge borders them.
    With ``mirror``, the horizontally flipped reference is searched as well (a second matcher on the
    flipped image): candidates and results carry ``extra["mirrored"]``, and their pose is that of the flipped
    reference, i.e. the fragment is the map rotated by ``angle``, then flipped (the convention of
    ``validation.fragment_corners`` and the capture tool).
    The window's result is the best refined candidate; its margin is measured against the other
    refined candidates.
    """

    name = "coarse_to_fine"

    def __init__(
        self,
        reference: np.ndarray,
        representation: str = "edges",
        angles: Sequence[float] = tuple(range(0, 360, 10)),
        scales: Sequence[float] = (1.0, 1.15, 1.3, 1.45, 1.6),
        coarse_work_scale: float = 0.125,
        coarse_rep_scale: float = 0.5,
        fine_work_scale: float = 0.25,
        top_k: int = 3,
        fine_angle_span: float = 10.0,
        fine_angle_step: float = 2.5,
        fine_scale_span: float = 0.1,
        fine_scale_step: float = 0.05,
        peak_radius_px: float = 120.0,
        min_valid: float = 0.9,
        coarse: str = "rect",
        contrast_levels: Sequence[float] = (1.0,),
        contrast_gate: float | None = None,
        ecc: bool = False,
        pixel_validity: bool = False,
        mirror: bool = False,
        render_once: bool = False,
        scale_norm: str | None = None,
        scale_calibration: Sequence[Sequence[float]] | None = None,
        small_scale_penalty: float = 0.0,
    ):
        """``scale_norm`` "calibrated" (``hybrid`` v6): the circle coarse scores are made comparable across scales by
        the null statistics of each scale, ``scale_calibration`` = ``[[scale, mean, std], ...]`` measured once per
        fragment on random windows (``calibration.py``). Without a calibration the
        coarse scores stay raw NCC; the matcher used to measure the calibration is built that way.
        ``small_scale_penalty`` k (``hybrid`` v6): a refined match at scale < 1 scores its NCC − k·ln(1/scale) (small
        templates reach higher NCC in noise, §6.8 there); ``extra["ncc"]`` keeps the NCC."""
        args = {k: v for k, v in locals().items() if k not in ("self", "reference", "mirror", "__class__")}
        self.reference = to_gray(reference)
        self.mirror = mirror
        # the flipped reference as its own (unmirrored) matcher; its candidates are marked, refined by it
        self._mirrored = CoarseToFineMatcher(cv2.flip(self.reference, 1), **args) if mirror else None
        self.representation = representation
        self.coarse_kind = coarse
        self.ecc = ecc
        self.pixel_validity = pixel_validity
        # fragment contrast: the levels are searched only below the gate. Measured
        # at every search scale from 1.0 up (the range the gate was calibrated on; smaller scales would lower the
        # minimum by the resampling alone), gated in if below at any of them (a false gate-in costs only time).
        gate_scales = [s for s in scales if s >= 1.0] or list(scales)
        self.contrast = min(gradient_p90(self.reference, s * coarse_rep_scale) for s in gate_scales)
        self.contrast_gate = contrast_gate
        gated_in = contrast_gate is None or self.contrast < contrast_gate
        self.levels = tuple(float(v) for v in contrast_levels) if gated_in else (1.0,)
        # one rendering per contrast level for the coarse and the fine templates
        self.render_scale = render_scales_of(scales) if render_once else None
        self.scale_norm = scale_norm
        if scale_norm not in (None, "calibrated"):
            raise ValueError(f"unknown scale_norm {scale_norm!r}; known: calibrated")
        if coarse == "rect" and self.levels != (1.0,):
            raise ValueError("contrast levels need the circle coarse stage")
        if coarse == "rect":
            self.coarse = RotScaleTemplateMatcher(
                self.reference,
                representation,
                angles,
                scales,
                coarse_work_scale,
                peak_radius_px,
                min_valid,
                coarse_rep_scale,
                render_scale=self.render_scale,
            )
        elif coarse == "circle":
            from .circle import CircleCoarseMatcher

            self.coarse = CircleCoarseMatcher(
                self.reference,
                representation,
                angles,
                scales,
                coarse_work_scale,
                peak_radius_px,
                min_valid,
                coarse_rep_scale,
                self.levels,
                render_scale=self.render_scale,
                scale_norm={float(s): (float(m), float(sd)) for s, m, sd in scale_calibration}
                if scale_norm == "calibrated" and scale_calibration
                else None,
            )
        else:
            raise ValueError(f"unknown coarse stage {coarse!r}; known: rect, circle")
        self.fine_work_scale = fine_work_scale
        self.top_k = top_k
        self.fine_angle_offsets = np.arange(-fine_angle_span, fine_angle_span + 1e-9, fine_angle_step)
        self.fine_scale_offsets = np.arange(-fine_scale_span, fine_scale_span + 1e-9, fine_scale_step)
        self.peak_radius_px = peak_radius_px
        self.min_valid = min_valid
        self.max_scale = max(scales) + fine_scale_span
        self.small_scale_penalty = float(small_scale_penalty)
        self._fine: dict[tuple[float, float], RotScaleTemplateMatcher] = {}

    def footprint_px(self) -> int:
        h, w = self.reference.shape[:2]
        return int(math.ceil(math.hypot(w, h) * self.max_scale))

    def memory_mb(self, window_tiles: int, block: int = 1, mosaic: bool = True) -> float:
        """The coarse stage's estimate (the mirrored one adds its fixed part: it runs after the plain one on the same
        block) plus the fine stage's matchers (≈ 50 MB)."""
        mb = self.coarse.memory_mb(window_tiles, block, mosaic) + 50.0
        if self._mirrored is not None:
            mb += self._mirrored.coarse.memory_mb(window_tiles, 0, False)
        return mb

    def describe(self) -> dict:
        return {
            "matcher": self.name,
            "coarse_kind": self.coarse_kind,
            "coarse": self.coarse.describe(),
            "fine_work_scale": self.fine_work_scale,
            "contrast_p90": round(self.contrast, 1),
            "contrast_gate": self.contrast_gate,
            "contrast_levels": list(self.levels),
            "ecc": self.ecc,
            "pixel_validity": self.pixel_validity,
            "mirror": self.mirror,
            "render_scale": self.render_scale,
            "small_scale_penalty": self.small_scale_penalty,
        }

    def _fine_matcher(self, scale: float, level: float = 1.0) -> RotScaleTemplateMatcher:
        key = (round(scale, 3), level)
        if key not in self._fine:
            scales = [round(scale + o, 3) for o in self.fine_scale_offsets if scale + o > 0.2]
            self._fine[key] = RotScaleTemplateMatcher(
                self.reference,
                self.representation,
                angles=(0.0,),
                scales=scales,
                work_scale=self.fine_work_scale,
                peak_radius_px=self.peak_radius_px,
                min_valid=self.min_valid,
                rep_scale=self.coarse.rep_scale,
                level=level,
                render_scale=self.render_scale,
            )
        return self._fine[key]

    def refine(self, mosaic: np.ndarray | None, valid: np.ndarray | None, cand: Match, source=None) -> Match | None:
        """Fine angle/scale search on a crop around a coarse candidate. With ``source`` (a
        :class:`~maplocate.edgemap.RepSource`), the crop's representation is read from it instead of computed from
        ``mosaic``; the crop then starts on the source's pixel grid at the fine work scale."""
        if cand.extra.get("mirrored") and self._mirrored is not None:
            m = self._mirrored.refine(mosaic, valid, cand, source)  # it has no mirror of its own: plain refinement
            if m is not None:
                m.extra["mirrored"] = True
            return m
        h, w = self.reference.shape[:2]
        half = int(math.hypot(w, h) * (cand.scale + self.fine_scale_offsets.max()) / 2) + 48
        height, width = mosaic.shape[:2] if source is None else source.shape
        x0, y0 = max(0, int(cand.x) - half), max(0, int(cand.y) - half)
        if source is not None:
            x0, y0 = source.align(self.fine_work_scale, x0), source.align(self.fine_work_scale, y0)
        x1, y1 = min(width, int(cand.x) + half), min(height, int(cand.y) + half)
        angles = [(cand.angle + o) % 360 for o in self.fine_angle_offsets]
        level = cand.extra.get("level", 1.0)
        fine = self._fine_matcher(cand.scale, level)
        if source is None:
            crop, vcrop = mosaic[y0:y1, x0:x1], None if valid is None else valid[y0:y1, x0:x1]
            prepared = fine.prepare(crop, vcrop)
        else:
            prepared = source.get(self.fine_work_scale, x0, y0, x1, y1)
        peaks = fine.peaks(None, None, angles, per_map=1, prepared=prepared)
        if not peaks:
            return None
        s, x, y, a, sc = max(peaks, key=lambda p: p[0])
        extra = {"coarse_score": cand.score, "level": level}
        if self.ecc:
            s, x, y, a, sc = self._ecc(fine, prepared, s, x, y, a, sc, extra)
        if self.small_scale_penalty and sc < 1.0:
            extra["ncc"] = s
            s -= self.small_scale_penalty * math.log(1.0 / sc)
        return Match(score=s, x=x + x0, y=y + y0, angle=a, scale=sc, margin=cand.margin, extra=extra)

    def _ecc(self, fine, prepared, s, x, y, a, sc, extra):
        """ECC from the grid pose (crop px x, y); returns the exact score and pose, the grid pose if ECC fails."""
        from .ecc import ecc_refine, pose_from_warp, similarity_warp, warp_center, warp_ncc

        f = self.fine_work_scale
        rep, valid_w = prepared
        tmpl = fine.template(sc)
        tsize = (tmpl.shape[1], tmpl.shape[0])
        w0 = similarity_warp(a, 1.0, (x * f, y * f), tsize)
        extra["grid_score"] = s
        w = ecc_refine(tmpl, rep, valid_w, w0)
        score = warp_ncc(tmpl, rep, valid_w, w, self.min_valid) if w is not None else -1.0
        if score <= -1.0:  # ECC failed or left the valid map: the grid pose, scored exactly
            extra["ecc_failed"] = True
            w = w0
            score = warp_ncc(tmpl, rep, valid_w, w0, self.min_valid)
            if score <= -1.0:
                score = s
        angle, rel, shear = pose_from_warp(w)
        cx, cy = warp_center(w, tsize)
        extra["shear"] = shear
        return score, cx / f, cy / f, angle, sc * rel

    def match(self, mosaic: np.ndarray, valid: np.ndarray | None = None) -> Match | None:
        if self.pixel_validity and valid is not None:  # partial border tiles
            from ..tiles import fill_invalid, pixel_validity

            gray = to_gray(mosaic)  # every representation works on gray
            valid = pixel_validity(mosaic, valid, gray)
            mosaic = fill_invalid(gray, valid)
        cands = self._coarse(lambda m: m.coarse.candidates(mosaic, valid, k=self.top_k), self.top_k)
        return self._best([r for c in cands if (r := self.refine(mosaic, valid, c)) is not None])

    def _coarse(self, fn, k: int) -> list[Match]:
        """``fn(matcher)`` -> coarse candidates, for this matcher and (with ``mirror``) the flipped one; the best
        ``k`` of both, at least the peak radius apart. Mirrored candidates are marked."""
        return self._merge_mirrored(fn(self), None if self._mirrored is None else fn(self._mirrored), k)

    def _merge_mirrored(self, cands: list[Match], mirrored: list[Match] | None, k: int) -> list[Match]:
        if mirrored is None:
            return cands
        for c in mirrored:
            c.extra["mirrored"] = True
            cands.append(c)
        cands.sort(key=lambda c: -c.score)
        r2, kept = self.peak_radius_px**2, []
        for c in cands:
            if all((c.x - o.x) ** 2 + (c.y - o.y) ** 2 > r2 for o in kept):
                kept.append(c)
                if len(kept) == k:
                    break
        return kept

    def match_source(self, source) -> Match | None:
        """As :meth:`match`, on precomputed representations (:class:`~maplocate.edgemap.RepSource`, one window of the
        edge map) instead of an RGB mosaic. Needs the circle coarse stage."""
        return self.match_sources([source])[0]

    def match_sources(self, sources: list) -> list[Match | None]:
        """:meth:`match_source` of a block of windows: the coarse stage of all of them at once
        (:meth:`coarse_sources`), then each window's candidates refined in its own window."""
        return [
            self.refine_window(source, cands)
            for source, cands in zip(sources, self.coarse_sources(sources, self.top_k), strict=True)
        ]

    def refine_window(self, source, cands: list[Match]) -> Match | None:
        """The window's result from its coarse candidates: each refined in the window, the best one with its margin
        against the others (the second half of :meth:`match_source`)."""
        return self._best([r for c in cands if (r := self.refine(None, None, c, source)) is not None])

    def use_gpu(self, correlator) -> None:
        """Run the circle coarse stage's max over hypotheses on the GPU (``gpu.GpuCorrelator``), also for the
        mirrored stage. Results equal the CPU's to float32 rounding."""
        if self.coarse_kind != "circle":
            raise ValueError("the GPU backend needs the circle coarse stage")
        self.coarse.gpu = correlator
        if self._mirrored is not None:
            self._mirrored.coarse.gpu = correlator

    def coarse_source(self, source, k: int) -> list[Match]:
        """The coarse stage alone on a :class:`~maplocate.edgemap.RepSource`: up to ``k`` candidates (window px),
        for strategies that refine a global candidate pool instead of every window."""
        return self.coarse_sources([source], k)[0]

    def coarse_sources(self, sources: list, k: int) -> list[list[Match]]:
        """:meth:`coarse_source` of a block of windows: each template spectrum is applied to all of them before the
        next (``CircleCoarseMatcher.candidates_many``); per window the same candidates as one at a time."""
        if self.coarse_kind != "circle":
            raise ValueError("the edge map needs an engine with the circle coarse stage")
        f = self.coarse.work_scale
        prepared = [src.get(f, 0, 0, src.shape[1], src.shape[0]) for src in sources]
        plain = self.coarse.candidates_many(prepared, k)
        if self._mirrored is None:
            return plain
        mirrored = self._mirrored.coarse.candidates_many(prepared, k)
        return [self._merge_mirrored(p, m, k) for p, m in zip(plain, mirrored, strict=True)]

    def _best(self, refined: list[Match]) -> Match | None:
        if not refined:
            return None
        refined.sort(key=lambda m: -m.score)
        best = refined[0]
        r2 = self.peak_radius_px**2
        others = [m.score for m in refined[1:] if (m.x - best.x) ** 2 + (m.y - best.y) ** 2 > r2]
        if others:  # otherwise keep the coarse margin
            best.margin = best.score - max(others)
        return best

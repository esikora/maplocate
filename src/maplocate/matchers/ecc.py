"""ECC refinement of a placement and its exact score at a continuous pose (SP-4).

A placement is a 2x3 affine warp ``W`` from template pixels to pixels of the mosaic representation (both at the fine
work scale), as used by :func:`cv2.warpAffine` with ``WARP_INVERSE_MAP``. ECC (Evangelidis and Psarakis 2008)
maximises the correlation of template and warped image over the six affine parameters by Gauss-Newton steps; the
result is projected back onto a similarity (angle, scale) and the remaining shear is reported, which is small for
true placements and large for most false ones.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

ECC_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-5)
ECC_GAUSS = 5  # Gaussian prefilter size inside findTransformECC
# a refinement that moves further than this from its start has left the basin; keep the start pose then
MAX_ANGLE_STEP = 10.0  # degrees
MAX_SCALE_STEP = 0.15  # relative


def similarity_warp(angle: float, rel_scale: float, center: tuple[float, float], tsize: tuple[int, int]) -> np.ndarray:
    """Warp that places a template of size ``tsize`` (w, h), rotated as the matchers do (the map is rotated CCW by
    ``angle`` into the template frame) and scaled by ``rel_scale``, with its centre at ``center``."""
    a = math.radians(angle)
    lin = rel_scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    t = np.asarray(center, float) - lin @ (np.asarray(tsize, float) / 2)
    return np.column_stack([lin, t])


def pose_from_warp(w: np.ndarray) -> tuple[float, float, float]:
    """(angle deg, relative scale, shear) of an affine warp: the nearest similarity and the singular-value ratio - 1."""
    lin = w[:, :2]
    angle = math.degrees(math.atan2(lin[1, 0] - lin[0, 1], lin[0, 0] + lin[1, 1])) % 360
    sv = np.linalg.svd(lin, compute_uv=False)
    return angle, math.sqrt(abs(float(np.linalg.det(lin)))), float(sv[0] / sv[1] - 1)


def warp_center(w: np.ndarray, tsize: tuple[int, int]) -> tuple[float, float]:
    c = w @ np.array([tsize[0] / 2, tsize[1] / 2, 1.0])
    return float(c[0]), float(c[1])


def warp_ncc(tmpl: np.ndarray, rep: np.ndarray, valid: np.ndarray, w: np.ndarray, min_valid: float) -> float:
    """Pearson correlation of ``tmpl`` and ``rep`` sampled at the warp (TM_CCOEFF_NORMED at a continuous pose); -1
    if less than ``min_valid`` of the placement lies on valid map pixels or the patch is flat."""
    size = (tmpl.shape[1], tmpl.shape[0])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    if cv2.warpAffine(valid, w, size, flags=flags).mean() < min_valid:
        return -1.0
    patch = cv2.warpAffine(rep, w, size, flags=flags)
    a = tmpl.ravel() - tmpl.mean()
    b = patch.ravel() - patch.mean()
    if b.var() < 1e-3 * max(float(a.var()), 1e-6):
        return -1.0
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def ecc_refine(tmpl: np.ndarray, rep: np.ndarray, valid: np.ndarray, w0: np.ndarray) -> np.ndarray | None:
    """Affine ECC from ``w0``; None if it fails or leaves the basin (angle or scale step too large)."""
    try:
        _, w = cv2.findTransformECC(
            tmpl.astype(np.float32),
            rep.astype(np.float32),
            w0.astype(np.float32),
            cv2.MOTION_AFFINE,
            ECC_CRITERIA,
            (valid > 0).astype(np.uint8),
            ECC_GAUSS,
        )
    except cv2.error:
        return None
    w = w.astype(np.float64)
    if not np.all(np.isfinite(w)):
        return None
    a0, s0, _ = pose_from_warp(w0)
    a1, s1, _ = pose_from_warp(w)
    if abs((a1 - a0 + 180) % 360 - 180) > MAX_ANGLE_STEP or abs(s1 / s0 - 1) > MAX_SCALE_STEP:
        return None
    return w

"""Image representations used for matching.

Aerial images of the same place taken years apart differ mostly in field
colors/brightness (crop rotation, season) while the *geometry* - field
boundaries, roads, paths, settlement outlines - stays stable. Representations
that keep only that geometry (edge maps) therefore match much better than raw
gray values. Every representation maps a uint8 gray image to float32.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

Representation = Callable[[np.ndarray], np.ndarray]


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def gray_clahe(img: np.ndarray) -> np.ndarray:
    """Locally contrast-normalized gray values (what the legacy pipeline used)."""
    g = cv2.GaussianBlur(to_gray(img), (0, 0), 1.0)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g).astype(np.float32)


def gradient_magnitude(img: np.ndarray, log: bool = True) -> np.ndarray:
    g = cv2.GaussianBlur(to_gray(img), (0, 0), 1.0).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return np.log1p(mag) if log else mag


def edges(img: np.ndarray, low: int = 30, high: int = 90, blur_sigma: float = 2.0) -> np.ndarray:
    """Canny edges, blurred into a soft edge-density map (tolerant to small misalignment)."""
    g = cv2.GaussianBlur(to_gray(img), (0, 0), 1.0)
    e = cv2.Canny(g, low, high).astype(np.float32)
    return cv2.GaussianBlur(e, (0, 0), blur_sigma) if blur_sigma > 0 else e


def ridge_strength(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Line (ridge/valley) strength in gray levels: the scale-normalized Hessian eigenvalue of largest magnitude
    (both polarities), minus the scale-normalized gradient magnitude, so that step edges, where the gradient is large,
    are suppressed and line centres, where it vanishes, remain."""
    g = cv2.GaussianBlur(to_gray(img).astype(np.float32), (0, 0), sigma)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1, scale=0.5), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1, scale=0.5)
    lxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=1)
    lyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=1)
    lxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=1, scale=0.25)
    root = np.sqrt(((lxx - lyy) / 2) ** 2 + lxy**2)
    lam = np.abs((lxx + lyy) / 2) + root  # |eigenvalue| of largest magnitude
    return sigma**2 * lam - sigma * np.sqrt(gx**2 + gy**2)


def ridges(img: np.ndarray, threshold: float = 6.0, sigma: float = 1.5, blur_sigma: float = 2.0) -> np.ndarray:
    """Thresholded ridge strength as a binary line map, blurred like :func:`edges`."""
    r = (ridge_strength(img, sigma) > threshold).astype(np.float32) * 255
    return cv2.GaussianBlur(r, (0, 0), blur_sigma) if blur_sigma > 0 else r


def edges_ridges(
    img: np.ndarray, low: float = 30, high: float = 90, threshold: float = 6.0, blur_sigma: float = 2.0
) -> np.ndarray:
    """Union of the Canny edges and the ridge lines, blurred: steps and line centres in one soft map."""
    g = cv2.GaussianBlur(to_gray(img), (0, 0), 1.0)
    e = np.maximum(cv2.Canny(g, low, high).astype(np.float32), ridges(img, threshold, blur_sigma=0))
    return cv2.GaussianBlur(e, (0, 0), blur_sigma) if blur_sigma > 0 else e


REPRESENTATIONS: dict[str, Representation] = {
    "gray": gray_clahe,
    "grad": gradient_magnitude,
    "edges": edges,
    "ridges": ridges,
    "edges+ridges": edges_ridges,
}


def get_representation(name: str, level: float = 1.0) -> Representation:
    """The representation ``name``. ``level`` > 1 is a contrast level for the *fragment* (edge and ridge
    representations): the Canny and ridge thresholds are divided by it, which equals a contrast gain before the
    detector without clipping. The map is always represented at level 1."""
    try:
        fn = REPRESENTATIONS[name]
    except KeyError:
        raise ValueError(f"Unknown representation {name!r}; choose from {sorted(REPRESENTATIONS)}") from None
    if level == 1.0:
        return fn
    if name == "edges":
        return partial(edges, low=30 / level, high=90 / level)
    if name == "ridges":
        return partial(ridges, threshold=6.0 / level)
    if name == "edges+ridges":
        return partial(edges_ridges, low=30 / level, high=90 / level, threshold=6.0 / level)
    raise ValueError(f"contrast levels need an edge or ridge representation, not {name!r}")


def gradient_p90(img: np.ndarray, factor: float) -> float:
    """Contrast measure of an image as the edge detector sees it: 90th percentile of the Sobel L1 gradient magnitude
    (what the Canny thresholds compare) after resizing by ``factor`` and the Gaussian blur of :func:`edges`."""
    g = cv2.GaussianBlur(resize(to_gray(img), factor), (0, 0), 1.0)
    mag = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return float(np.percentile(mag, 90))


def resize(img: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1.0:
        return img
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=interp)

"""Matcher interface: locate a reference image inside a map mosaic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Match:
    """Best placement of the reference inside one mosaic.

    ``x``/``y`` are the reference *center* in full-resolution mosaic pixels.
    ``angle`` (deg, counter-clockwise) is the rotation that turns the map into the
    reference orientation; ``scale`` is map pixels per reference pixel.
    ``margin`` is the score minus the best score found elsewhere in the same mosaic
    (a measure of how distinctive the peak is).
    """

    score: float
    x: float
    y: float
    angle: float = 0.0
    scale: float = 1.0
    margin: float = 0.0
    extra: dict = field(default_factory=dict)


class Matcher(ABC):
    """Locates one reference image in map mosaics. Construct once, call :meth:`match` per mosaic."""

    name: str = "matcher"

    @abstractmethod
    def match(self, mosaic: np.ndarray, valid: np.ndarray | None = None) -> Match | None:
        """Find the reference in an RGB or gray uint8 mosaic. None if no placement is possible.

        ``valid`` (bool, same H x W) marks pixels covered by real tiles; placements on missing
        tiles are rejected.
        """

    @abstractmethod
    def footprint_px(self) -> int:
        """Maximum extent (full-res mosaic pixels) that the placed reference can cover.

        Search windows must overlap by at least this much so that no placement is missed.
        """

    def describe(self) -> dict:
        return {"matcher": self.name}

    def memory_mb(self, window_tiles: int, block: int = 1, mosaic: bool = True) -> float:
        """Estimated peak memory (MB) of one worker's matching state, beyond the process itself
        (``resources.WORKER_BASE_MB``), for windows of ``window_tiles`` tiles in blocks of ``block`` windows;
        ``mosaic``: windows are read from tiles (RGB mosaic, gray image, masks: ≈ 8 bytes per full-res pixel),
        not from the edge map. Used to choose the number of workers."""
        return block * (window_tiles * 256) ** 2 * 8 / 2**20 if mosaic else 0.0

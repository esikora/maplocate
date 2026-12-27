"""Tile access (local cache + optional WMTS download) and mosaic building."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .downloader import Downloader, ProviderPolicy
from .geo import TILE_SIZE, TileBox

# Default tile cache, relative to the repo root (renamed from ``cache/`` on 2026-11-09).
DEFAULT_CACHE_DIR = ".tile_cache"

log = logging.getLogger(__name__)

_EXTENSIONS = ("jpg", "png", "dat")
EMPTY_LIST_NAME = "_empty.txt"


def is_blank_image(data: bytes | Path | str) -> bool:
    """True for single-color or fully transparent images (what the server returns outside coverage)."""
    try:
        if not isinstance(data, bytes):
            data = Path(data).read_bytes()
        img = Image.open(BytesIO(data))
        extrema = img.getextrema()
        if isinstance(extrema[0], tuple):
            if all(lo == hi for lo, hi in extrema):
                return True
        elif extrema[0] == extrema[1]:
            return True
        return img.mode in ("RGBA", "LA") and not img.split()[-1].getbbox()
    except Exception:
        return False


class TileStore:
    """Tiles of one layer, cached at ``<cache_dir>/<layer>/<zoom>/<x>_<y>.<ext>``.

    Tiles known to be empty (blank or missing on the server) are recorded in
    ``<cache_dir>/<layer>/<zoom>/_empty.txt`` so they are not requested again.

    If the cache has an index (``<cache_dir>/_index.sqlite``, see :mod:`maplocate.cache_index`),
    every download, empty mark and failed request is also recorded there. ``index=None`` uses the
    index when it exists, ``True`` creates it if needed, ``False`` never touches it. Index failures
    never break tile access.
    """

    def __init__(
        self,
        layer: str = "by_dop",
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        download: bool = False,
        url_template: str | None = None,
        index: bool | None = None,
        policy: ProviderPolicy | None = None,
        share: float = 1.0,
        retry_errors: bool = False,
        downloader: Downloader | None = None,
    ):
        """URL and download policy come from the provider registry (:mod:`maplocate.registry`), looked up
        when the first tile is downloaded; ``url_template`` / ``policy`` override them (``{z}`` is then
        the slippy zoom). ``share``: this process's part of the provider rate (1/workers in a worker pool).
        ``retry_errors``: also request tiles that failed permanently before (recorded in the index)."""
        self.layer = layer
        self.cache_dir = Path(cache_dir)
        self.download = download
        self.url_template = url_template
        self.policy = policy
        self.share = share
        self.retry_errors = retry_errors
        self._downloader = downloader
        self._paths: dict[tuple[int, int, int], Path] = {}
        self._empty: dict[int, set[tuple[int, int]]] = {}
        self._perm_errors: dict[int, set[tuple[int, int]]] = {}
        self._index_mode = index
        self._index = None  # opened lazily, on the first change to record

    # -- cache -------------------------------------------------------------
    def zoom_dir(self, zoom: int) -> Path:
        return self.cache_dir / self.layer / str(zoom)

    def _empty_set(self, zoom: int) -> set[tuple[int, int]]:
        if zoom not in self._empty:
            s: set[tuple[int, int]] = set()
            f = self.zoom_dir(zoom) / EMPTY_LIST_NAME
            if f.exists():
                for line in f.read_text().split():
                    try:  # workers append concurrently, not atomic on Windows: a garbled line is skipped
                        x, y = line.split("_")
                        s.add((int(x), int(y)))
                    except ValueError:
                        log.warning("%s: unreadable line %r skipped", f, line)
            self._empty[zoom] = s
        return self._empty[zoom]

    def _mark_empty(self, x: int, y: int, zoom: int, content: bytes | None = None) -> None:
        self._empty_set(zoom).add((x, y))
        d = self.zoom_dir(zoom)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / EMPTY_LIST_NAME, "a") as f:
            f.write(f"{x}_{y}\n")
        self._record("record_empty", x, y, zoom, content)

    def _record(self, method: str, x: int, y: int, zoom: int, *args) -> None:
        """Forward a change to the cache index, if there is one."""
        if self._index_mode is False:
            return
        try:
            if self._index is None:
                from .cache_index import CacheIndex

                if self._index_mode:
                    self._index = CacheIndex(self.cache_dir)
                else:
                    self._index = CacheIndex.open_if_exists(self.cache_dir)
                if self._index is None:
                    self._index_mode = False
                    return
            getattr(self._index, method)(self.layer, zoom, x, y, *args)
        except Exception as e:  # the index is bookkeeping; a tile access never fails because of it
            log.warning("cache index update failed (%s z%s %s/%s): %s", method, zoom, x, y, e)

    def is_known_empty(self, x: int, y: int, zoom: int) -> bool:
        return (x, y) in self._empty_set(zoom)

    def _perm_error_set(self, zoom: int) -> set[tuple[int, int]]:
        """Tiles that failed permanently before (e.g. HTTP 404), from the index; empty without one."""
        if zoom not in self._perm_errors:
            s: set[tuple[int, int]] = set()
            try:
                from .cache_index import CacheIndex

                idx = CacheIndex.open_if_exists(self.cache_dir) if self._index_mode is not False else None
                if idx is not None:
                    with idx:
                        s = idx.permanent_errors(self.layer, zoom)
            except Exception as e:
                log.warning("could not read errors from the cache index: %s", e)
            self._perm_errors[zoom] = s
        return self._perm_errors[zoom]

    @property
    def downloader(self) -> Downloader:
        if self._downloader is None:
            from .registry import get_layer

            policy = self.policy or get_layer(self.layer).provider.policy
            self._downloader = Downloader(policy, share=self.share)
        return self._downloader

    def cached_path(self, x: int, y: int, zoom: int) -> Path | None:
        key = (x, y, zoom)
        if key in self._paths:
            return self._paths[key]
        d = self.zoom_dir(zoom)
        for ext in _EXTENSIONS:
            p = d / f"{x}_{y}.{ext}"
            if p.exists():
                self._paths[key] = p
                return p
        return None

    # -- access ------------------------------------------------------------
    def tile_url(self, x: int, y: int, zoom: int) -> str:
        if self.url_template is not None:
            return self.url_template.format(layer=self.layer, x=x, y=y, z=zoom)
        from .registry import get_layer

        return get_layer(self.layer).tile_url(x, y, zoom)

    def get_path(self, x: int, y: int, zoom: int, download: bool | None = None) -> Path | None:
        """Path of the cached tile; downloads it first if allowed. None for empty/unavailable tiles."""
        if self.is_known_empty(x, y, zoom):
            return None
        p = self.cached_path(x, y, zoom)
        if p is not None:
            return p
        if not (self.download if download is None else download):
            return None
        if not self.retry_errors and (x, y) in self._perm_error_set(zoom):
            return None
        return self._fetch(x, y, zoom)

    def get_image(self, x: int, y: int, zoom: int) -> Image.Image | None:
        p = self.get_path(x, y, zoom)
        if p is None:
            return None
        img = Image.open(p)
        img.load()
        return img

    def _fetch(self, x: int, y: int, zoom: int) -> Path | None:
        url = self.tile_url(x, y, zoom)
        res = self.downloader.fetch(url)  # rate-limited, classified, retried (downloader.py)
        if res.kind != "ok":
            log.warning("Tile %s/%s/%s not downloaded (%s, %s)", zoom, x, y, res.kind, res.error)
            # Permanent errors are skipped by later runs unless retry_errors; transient ones are retried.
            self._record("record_error", x, y, zoom, res.error or "no content", res.attempts, res.kind)
            if res.kind == "permanent":
                self._perm_error_set(zoom).add((x, y))
            return None
        if not res.content or is_blank_image(res.content):
            log.debug("Empty tile: %s", url)
            self._mark_empty(x, y, zoom, res.content)
            return None
        ctype = res.content_type
        ext = "png" if "png" in ctype else "jpg" if ("jpeg" in ctype or "jpg" in ctype) else "dat"
        d = self.zoom_dir(zoom)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{x}_{y}.{ext}"
        tmp = p.with_name(p.name + ".part")  # atomic: a worker killed mid-write (stall restart) leaves no torn tile
        tmp.write_bytes(res.content)
        os.replace(tmp, p)
        self._paths[(x, y, zoom)] = p
        if self._index_mode is not False:  # black fraction at download time (~1 ms, vs ~330 ms per request)
            from .cache_index import decode_tile

            self._record("record_present", x, y, zoom, p, decode_tile(res.content))
        return p


@dataclass
class Mosaic:
    """Stitched tiles of a :class:`TileBox`; ``image`` is RGB uint8 (H, W, 3), missing tiles are black."""

    box: TileBox
    image: np.ndarray
    valid: np.ndarray  # bool (H, W): pixel covered by a real tile

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def gray(self) -> np.ndarray:
        import cv2

        return cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)


# -- pixel validity of partial border tiles ------------------------------------------
NODATA_MIN_AREA = 64  # px: smaller exact-zero spots are content (deep shadow), not the provider's fill
NODATA_DILATE = 2  # px: covers the JPEG transition between the fill and the content


def pixel_validity(
    image: np.ndarray, valid: np.ndarray, gray: np.ndarray | None = None, tile: int = TILE_SIZE
) -> np.ndarray:
    """``valid`` minus the provider's no-data fill inside present tiles: areas of at least ``NODATA_MIN_AREA`` pixels
    that are exactly 0 in every channel, dilated by ``NODATA_DILATE``. Dark content (water, forest, shadow) is not
    exactly 0 in the JPEG tiles, unlike the fill outside the coverage (measured on the cache, 2026-11-12). ``gray``
    (the image in gray, if the caller has it) is the cheap pre-test: gray 0 is necessary for all channels 0; only
    ``tile`` px blocks that contain gray zeros are analysed in colour."""
    import cv2

    if gray is None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    hb, wb = h // tile, w // tile
    cand = cv2.compare(gray, 0, cv2.CMP_EQ)
    blocks = cand[: hb * tile, : wb * tile].reshape(hb, tile, wb, tile).max(axis=(1, 3)) > 0
    if not blocks.any():
        return valid
    out = valid.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NODATA_DILATE + 1,) * 2)
    pad = NODATA_DILATE
    for by, bx in zip(*np.nonzero(blocks), strict=True):
        y0, x0 = by * tile, bx * tile
        blk = image[y0 : y0 + tile, x0 : x0 + tile]
        z = ((blk.max(axis=2) if blk.ndim == 3 else blk) == 0) & valid[y0 : y0 + tile, x0 : x0 + tile]
        z = z.astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(z, connectivity=8)
        big = np.zeros(n, np.uint8)
        big[1:] = stats[1:, cv2.CC_STAT_AREA] >= NODATA_MIN_AREA
        nodata = big[labels]
        if not nodata.any():
            continue
        # dilate with a margin, so the transition into the neighbouring tile is covered too
        ya, xa = max(0, y0 - pad), max(0, x0 - pad)
        yb, xb = min(h, y0 + tile + pad), min(w, x0 + tile + pad)
        canvas = np.zeros((yb - ya, xb - xa), np.uint8)
        canvas[y0 - ya : y0 - ya + tile, x0 - xa : x0 - xa + tile] = nodata
        out[ya:yb, xa:xb] &= ~cv2.dilate(canvas, k).astype(bool)
    return out


FILL_START_LEVEL = 2  # the fill is computed from 1/4 resolution: the representations work at <= 1/2 anyway


def fill_invalid(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``image`` (uint8, gray or RGB) with invalid pixels replaced by a smooth extension of the valid content
    (push-pull: Gaussian pyramid of valid-weighted means from 1/4 resolution, filled from coarse to fine). Removes the
    artificial step edge between content and the black fill of missing tiles or the provider's no-data area; valid
    pixels are unchanged."""
    import cv2

    if valid.all() or not valid.any():
        return image
    mask = valid.astype(np.uint8)
    num = cv2.bitwise_and(image, image, mask=mask)
    den = mask * np.uint8(255)
    for _ in range(FILL_START_LEVEL):
        num, den = cv2.pyrDown(num), cv2.pyrDown(den)
    num = [num.astype(np.float32)]
    den = [den.astype(np.float32) / 255]
    while min(den[-1].shape[:2]) > 8 and den[-1].min() <= 1e-3:
        num.append(cv2.pyrDown(num[-1]))
        den.append(cv2.pyrDown(den[-1]))

    def mean(n, d):
        d = np.maximum(d, 1e-6)
        return n / (d[..., None] if n.ndim == 3 else d)

    est = mean(num[-1], den[-1])
    empty = den[-1] <= 1e-3  # still no valid pixel nearby (small images): the global mean of the valid content
    if empty.any():
        est[empty] = num[0].sum(axis=(0, 1)) / max(float(den[0].sum()), 1e-6)
    for n, d in zip(reversed(num[:-1]), reversed(den[:-1]), strict=True):
        up = cv2.pyrUp(est, dstsize=(d.shape[1], d.shape[0]))
        a = np.clip(d * 2, 0, 1)
        a = a[..., None] if n.ndim == 3 else a
        est = a * mean(n, d) + (1 - a) * up
    est = np.clip(est + 0.5, 0, 255).astype(np.uint8)
    full = cv2.resize(est, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = image.copy()
    np.copyto(out, full, where=~valid if image.ndim == 2 else ~valid[..., None])
    return out


def build_mosaic(store: TileStore, box: TileBox, min_coverage: float = 0.5) -> Mosaic | None:
    """Stitch the tiles of ``box``. Returns None if less than ``min_coverage`` of the tiles exist."""
    w, h = box.pixel_size
    image = np.zeros((h, w, 3), np.uint8)
    valid = np.zeros((h, w), bool)
    n_ok = 0
    for x, y in box.tiles():
        img = store.get_image(x, y, box.zoom)
        if img is None:
            continue
        arr = np.asarray(img.convert("RGB"))
        if arr.shape[:2] != (TILE_SIZE, TILE_SIZE):
            arr = np.asarray(img.convert("RGB").resize((TILE_SIZE, TILE_SIZE)))
        px, py = (x - box.x0) * TILE_SIZE, (y - box.y0) * TILE_SIZE
        image[py : py + TILE_SIZE, px : px + TILE_SIZE] = arr
        valid[py : py + TILE_SIZE, px : px + TILE_SIZE] = True
        n_ok += 1
    if n_ok == 0 or n_ok / (box.w * box.h) < min_coverage:
        return None
    return Mosaic(box, image, valid)


def credit_strip(bgr: np.ndarray, text: str, size: int = 12) -> np.ndarray:
    """``bgr`` (an image made from map tiles) with a white strip below it that carries ``text``, the source note the
    data licence asks for on every display (``Layer.credit``), wrapped to the image width."""
    from PIL import ImageDraw, ImageFont

    font = None
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):  # with umlauts
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    if font is None:  # Pillow's own fonts lack umlauts: spell them out
        for k, v in {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}.items():
            text = text.replace(k, v)
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1: the fixed bitmap font
            font = ImageFont.load_default()
    h, w = bgr.shape[:2]
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines: list[str] = []
    for word in text.split():
        cand = f"{lines[-1]} {word}" if lines else word
        if lines and probe.textlength(cand, font=font) <= w - 8:
            lines[-1] = cand
        else:
            lines.append(word)
    line_h = size + 4
    strip = Image.new("RGB", (w, line_h * len(lines) + 6), "white")
    draw = ImageDraw.Draw(strip)
    for i, line in enumerate(lines):
        draw.text((4, 3 + i * line_h), line, fill=(60, 60, 60), font=font)
    return np.vstack([bgr, np.asarray(strip)[:, :, ::-1]])

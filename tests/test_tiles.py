from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from maplocate.geo import TileBox
from maplocate.search import auto_step, plan_windows
from maplocate.tiles import TileStore, build_mosaic, is_blank_image


def _write_tile(root: Path, layer: str, z: int, x: int, y: int, value: int) -> None:
    d = root / layer / str(z)
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((256, 256, 3), value, np.uint8)).save(d / f"{x}_{y}.jpg")


def test_build_mosaic_from_cache(tmp_path):
    for x in range(2):
        for y in range(2):
            if (x, y) != (1, 1):
                _write_tile(tmp_path, "by_dop", 15, 100 + x, 200 + y, 50 + 50 * x + 10 * y)
    store = TileStore("by_dop", tmp_path)
    m = build_mosaic(store, TileBox(100, 200, 2, 2, 15))
    assert m is not None and m.image.shape == (512, 512, 3)
    assert m.coverage == pytest.approx(0.75)
    assert m.image[300, 300].sum() == 0  # missing tile is black
    assert build_mosaic(store, TileBox(100, 200, 2, 2, 15), min_coverage=0.9) is None


def test_empty_tile_list_persists(tmp_path):
    store = TileStore("by_dop", tmp_path)
    store._mark_empty(5, 6, 15)
    assert TileStore("by_dop", tmp_path).is_known_empty(5, 6, 15)


def test_empty_tile_list_skips_a_garbled_line(tmp_path):
    """Workers append concurrently (not atomic on Windows): a torn line must not break every later run."""
    d = tmp_path / "by_dop" / "15"
    d.mkdir(parents=True)
    (d / "_empty.txt").write_text("5_6\n7_\n8_9x\n_\n10_11\n")
    store = TileStore("by_dop", tmp_path)
    assert store.is_known_empty(5, 6, 15) and store.is_known_empty(10, 11, 15)
    assert not store.is_known_empty(7, 0, 15)


def test_is_blank_image(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8), (255, 255, 255)).save(p)
    assert is_blank_image(p)


def test_window_planning():
    assert auto_step(8, 700) == 5
    with pytest.raises(ValueError):
        auto_step(3, 900)
    ws = plan_windows(TileBox(0, 0, 10, 10, 15), 4, 3)
    assert {(w.x0, w.y0) for w in ws} == {(x, y) for x in (0, 3, 6, 9) for y in (0, 3, 6, 9)}


@pytest.mark.network
def test_download_tile(tmp_path):
    store = TileStore("by_dop", tmp_path, download=True)
    p = store.get_path(17437, 11371, 15)
    assert p is not None and p.stat().st_size > 0


# -- pixel validity of partial border tiles --------------------------------------------------------------------------
def _border_mosaic():
    """2x2 tiles of textured content; the top-left tile is half no-data (exactly 0), the bottom-right tile has a
    small exactly-black spot (content) and a large dark but nonzero area (water / forest)."""
    rng = np.random.default_rng(0)
    img = (100 + rng.integers(-30, 30, (512, 512, 3))).astype(np.uint8)
    img[:256, :128] = 0  # provider fill inside a present tile
    img[300:305, 300:305] = 0  # 25 px exactly black: content
    img[400:500, 400:500] = rng.integers(1, 20, (100, 100, 3))  # dark, not zero
    return img, np.ones((512, 512), bool)


def test_pixel_validity_masks_only_the_provider_fill():
    from maplocate.tiles import NODATA_DILATE, pixel_validity

    img, valid = _border_mosaic()
    v = pixel_validity(img, valid)
    assert not v[:256, : 128 + NODATA_DILATE].any()  # fill plus the dilated transition
    assert v[:256, 128 + NODATA_DILATE + 1 :].all() and v[256 + NODATA_DILATE + 1 :].all()  # spot, dark area
    assert not v[256 : 256 + NODATA_DILATE, :120].all()  # the dilation also covers the transition below
    clean = img.copy()
    clean[:256, :128] = 90
    assert np.array_equal(pixel_validity(clean, valid), valid)  # only small spots: nothing masked


def test_fill_invalid_removes_the_step_edge():
    import cv2

    from maplocate.tiles import fill_invalid, pixel_validity

    img, valid = _border_mosaic()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    v = pixel_validity(img, valid)
    filled = fill_invalid(gray, v)
    assert np.array_equal(filled[v], gray[v])  # valid pixels unchanged
    assert abs(float(filled[:256, :120].mean()) - float(gray[v].mean())) < 15  # fill near the content's level
    canny = lambda g: cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1), 30, 90)[:256, 100:160]  # noqa: E731
    assert canny(filled).mean() < 0.2 * canny(gray).mean()  # the artificial edge along x = 128 is gone
    missing = valid.copy()
    missing[256:, 256:] = False  # a missing tile, RGB input
    out = fill_invalid(img, missing)
    assert out.shape == img.shape and out[300:, 300:].min() > 50

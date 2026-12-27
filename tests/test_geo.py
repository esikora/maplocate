import pytest

from maplocate.geo import TileBox, lonlat_to_tile, meters_per_pixel, tile_to_lonlat

MUNICH = (11.57549, 48.13743)  # lon, lat: Marienplatz, an arbitrary reference point


def test_roundtrip():
    fx, fy = lonlat_to_tile(*MUNICH, 15)
    lon, lat = tile_to_lonlat(fx, fy, 15)
    assert lon == pytest.approx(MUNICH[0], abs=1e-9)
    assert lat == pytest.approx(MUNICH[1], abs=1e-9)


def test_known_tile():
    fx, fy = lonlat_to_tile(*MUNICH, 15)
    assert (int(fx), int(fy)) == (17437, 11371)


def test_meters_per_pixel():
    assert meters_per_pixel(48.14, 15) == pytest.approx(3.19, abs=0.01)


def test_tilebox_pixel_mapping():
    box = TileBox.centered_on(*MUNICH, 15, 5)
    px, py = box.lonlat_to_pixel(*MUNICH)
    assert 0 <= px < 5 * 256 and 0 <= py < 5 * 256
    lon, lat = box.pixel_to_lonlat(px, py)
    assert (lon, lat) == pytest.approx(MUNICH)
    assert box.contains_tile(*lonlat_to_tile(*MUNICH, 15))


def test_from_bbox_orders_corners():
    box = TileBox.from_lonlat_bbox((8.945, 47.248, 13.909, 50.580), 15)
    assert box.w > 0 and box.h > 0
    assert box.contains_tile(*lonlat_to_tile(*MUNICH, 15))

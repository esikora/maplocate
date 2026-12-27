"""Web-Mercator (slippy map) tile math and geographic regions."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

TILE_SIZE = 256
EARTH_CIRCUMFERENCE_M = 40_075_016.686

# Approximate lon/lat bounding box of Bavaria (SW, NE corner)
BAVARIA_BBOX = (8.945, 47.248, 13.909, 50.580)


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Fractional tile coordinates of a lon/lat position. ``int()`` of them is the tile index."""
    lat_rad = math.radians(lat)
    n = 2**zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    """Lon/lat of a (fractional) tile coordinate. Integer x/y is the tile's top-left corner."""
    n = 2**zoom
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def meters_per_pixel(lat: float, zoom: int) -> float:
    return EARTH_CIRCUMFERENCE_M * math.cos(math.radians(lat)) / (TILE_SIZE * 2**zoom)


@dataclass(frozen=True)
class TileBox:
    """Rectangle of tiles ``[x0, x0+w) x [y0, y0+h)`` at one zoom level."""

    x0: int
    y0: int
    w: int
    h: int
    zoom: int

    @property
    def x1(self) -> int:
        return self.x0 + self.w

    @property
    def y1(self) -> int:
        return self.y0 + self.h

    @property
    def pixel_size(self) -> tuple[int, int]:
        return self.w * TILE_SIZE, self.h * TILE_SIZE

    @classmethod
    def from_lonlat_bbox(cls, bbox: tuple[float, float, float, float], zoom: int) -> TileBox:
        min_lon, min_lat, max_lon, max_lat = bbox
        xa, ya = lonlat_to_tile(min_lon, min_lat, zoom)
        xb, yb = lonlat_to_tile(max_lon, max_lat, zoom)
        x0, x1 = int(min(xa, xb)), int(max(xa, xb))
        y0, y1 = int(min(ya, yb)), int(max(ya, yb))
        return cls(x0, y0, x1 - x0 + 1, y1 - y0 + 1, zoom)

    @classmethod
    def centered_on(cls, lon: float, lat: float, zoom: int, size: int) -> TileBox:
        """``size x size`` tile box whose center is as close as possible to lon/lat."""
        fx, fy = lonlat_to_tile(lon, lat, zoom)
        return cls(round(fx - size / 2), round(fy - size / 2), size, size, zoom)

    def tiles(self) -> Iterator[tuple[int, int]]:
        for y in range(self.y0, self.y1):
            for x in range(self.x0, self.x1):
                yield x, y

    def contains_tile(self, x: float, y: float) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def pixel_to_lonlat(self, px: float, py: float) -> tuple[float, float]:
        """Lon/lat of a pixel position inside the mosaic built from this box."""
        return tile_to_lonlat(self.x0 + px / TILE_SIZE, self.y0 + py / TILE_SIZE, self.zoom)

    def lonlat_to_pixel(self, lon: float, lat: float) -> tuple[float, float]:
        fx, fy = lonlat_to_tile(lon, lat, self.zoom)
        return (fx - self.x0) * TILE_SIZE, (fy - self.y0) * TILE_SIZE

    def center_lonlat(self) -> tuple[float, float]:
        return tile_to_lonlat(self.x0 + self.w / 2, self.y0 + self.h / 2, self.zoom)


class Region:
    """A geographic polygon used to restrict the search (e.g. a federal state)."""

    def __init__(self, geometry: BaseGeometry, name: str = ""):
        self.geometry = geometry
        self.name = name
        self._prepared = prep(geometry)

    @classmethod
    def from_geojson(cls, path: str | Path, name: str) -> Region:
        with open(path, encoding="utf-8") as f:
            gj = json.load(f)
        for feature in gj["features"]:
            if feature.get("properties", {}).get("name") == name:
                return cls(shape(feature["geometry"]), name)
        raise ValueError(f"Feature {name!r} not found in {path}")

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.geometry.bounds

    def contains(self, lon: float, lat: float) -> bool:
        return self._prepared.contains(Point(lon, lat))

    def intersects_box(self, box: TileBox) -> bool:
        """True if any corner or the center of the box lies inside the region."""
        pts = [
            (box.x0, box.y0),
            (box.x1, box.y0),
            (box.x0, box.y1),
            (box.x1, box.y1),
            (box.x0 + box.w / 2, box.y0 + box.h / 2),
        ]
        return any(self.contains(*tile_to_lonlat(x, y, box.zoom)) for x, y in pts)

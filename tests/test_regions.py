"""Region boundaries: inverse UTM, GeoPackage reader, VG250 conversion (on a synthetic GeoPackage). Offline."""

import io
import json
import sqlite3
import struct
import zipfile

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from maplocate import geo, regions


def test_inverse_utm_round_trip_and_reference_values():
    lon = np.array([9.0, 9.0, 11.5, 13.8, 8.97, 10.2])
    lat = np.array([0.0, 48.0, 48.14, 50.5, 47.27, 49.66])
    e, n = regions.lonlat_to_utm(lon, lat)
    assert e[0] == pytest.approx(500000.0) and n[0] == pytest.approx(0.0, abs=1e-6)
    # meridian arc of GRS80 at 48 deg times k0 (independent: numerical integration of M(phi))
    a, f = 6378137.0, 1 / 298.257222101
    e2 = f * (2 - f)
    phi = np.linspace(0, np.radians(48.0), 200001)
    m = a * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5
    arc = float(np.sum((m[1:] + m[:-1]) / 2 * np.diff(phi)))
    assert n[1] == pytest.approx(0.9996 * arc, abs=0.01)
    back_lon, back_lat = regions.utm_to_lonlat(e, n)
    assert np.abs(back_lon - lon).max() < 1e-9 and np.abs(back_lat - lat).max() < 1e-9  # < 0.1 mm


def _gp_blob(geom) -> bytes:
    # GeoPackage header: 'GP', version 0, flags (little endian, envelope type 1 = xy), srs id, envelope, WKB
    minx, miny, maxx, maxy = geom.bounds
    return b"GP" + bytes([0, 0b0000_0011]) + struct.pack("<i4d", 25832, minx, maxx, miny, maxy) + shapely.to_wkb(geom)


def _fake_vg250(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('vg250_lan', 'geom', 'MULTIPOLYGON', 25832)")
    con.execute("CREATE TABLE gpkg_contents (table_name, description)")
    con.execute("INSERT INTO gpkg_contents VALUES ('vg250_lan', '2026-01-01')")
    con.execute("CREATE TABLE vg250_lan (fid INTEGER, AGS TEXT, GEN TEXT, GF INTEGER, BEGINN TEXT, geom BLOB)")
    # Bavaria-like: two adjacent land parts (dissolved into one) and a water part that is dropped
    parts = [
        ("09", "Bayern", 4, box(600000, 5300000, 650000, 5350000)),
        ("09", "Bayern", 4, box(650000, 5300000, 700000, 5350000)),
        ("09", "Bayern", 2, box(500000, 5250000, 520000, 5260000)),
        ("08", "Baden-Württemberg", 4, box(450000, 5300000, 600000, 5350000)),
    ]
    for i, (ags, gen, gf, g) in enumerate(parts):
        con.execute("INSERT INTO vg250_lan VALUES (?,?,?,?,?,?)", (i, ags, gen, gf, "2025-04-12", _gp_blob(g)))
    con.commit()
    con.close()


def test_fetch_vg250_on_a_synthetic_geopackage(tmp_path):
    gpkg = tmp_path / "vg250_01-01.utm32s.gpkg.ebenen" / "DE_VG250.gpkg"
    gpkg.parent.mkdir()
    _fake_vg250(gpkg)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.write(gpkg, "vg250/DE_VG250.gpkg")

    class Resp:
        def __init__(self):
            self.status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, n):
            yield buf.getvalue()

    class Session:
        headers: dict = {}
        calls = 0

        def get(self, url, stream, timeout):
            Session.calls += 1
            return Resp()

    out = regions.fetch_vg250(tmp_path / "out", tmp_path / "dl", tolerance_m=10, session=Session(), keep_download=True)
    assert out.name == "de_states_vg250_2026.geojson" and Session.calls == 1
    gj = json.loads(out.read_text(encoding="utf-8"))
    assert [f["id"] for f in gj["features"]] == ["DE-BW", "DE-BY"]
    by = geo.Region.from_geojson(out, "Bayern")
    assert by.geometry.geom_type == "Polygon"  # the two land parts are dissolved, the water part dropped
    lon0, lat0, lon1, lat1 = by.bbox
    # corners of the dissolved box; latitude varies along a UTM northing line, so take the extremes
    exp_lon, exp_lat = regions.utm_to_lonlat(
        np.array([600000, 700000, 600000, 700000]), np.array([5300000, 5300000, 5350000, 5350000])
    )
    assert (lon0, lat0, lon1, lat1) == pytest.approx(
        (exp_lon.min(), exp_lat.min(), exp_lon.max(), exp_lat.max()), abs=2e-6
    )
    meta = json.loads(out.with_name("de_states_vg250_2026.meta.json").read_text(encoding="utf-8"))
    assert meta["licence"].startswith("dl-de/by-2-0") and meta["data_status"] == "2026-01-01"
    assert "Daten verändert" in meta["change_notice"] and len(meta["source_sha256"]) == 64

    regions.fetch_vg250(tmp_path / "out", tmp_path / "dl", session=Session())  # reuses the kept download ...
    assert Session.calls == 1 and not list((tmp_path / "dl").rglob("*.zip"))  # ... and then deletes it
    assert not list((tmp_path / "dl").rglob("*.gpkg"))

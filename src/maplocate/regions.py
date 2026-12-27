"""Region boundaries from official sources.

``fetch_vg250`` downloads the BKG product VG250 (administrative areas 1:250 000, status 01.01.) as a
GeoPackage in UTM 32 (EPSG:25832), reads the states layer without GDAL (``sqlite3`` + shapely's WKB
reader), reprojects to WGS 84 with an inverse transverse Mercator (Krüger series), simplifies, and writes
a GeoJSON with a ``.meta.json`` sidecar (provenance, licence, attribution, hashes).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import mapping

from . import __version__

log = logging.getLogger(__name__)

VG250_URL = "https://daten.gdz.bkg.bund.de/produkte/vg/vg250_ebenen_0101/aktuell/vg250_01-01.utm32s.gpkg.ebenen.zip"
VG250_PAGE = (
    "https://gdz.bkg.bund.de/index.php/default/verwaltungsgebiete-1-250-000-ebenen-stand-01-01-vg250-ebenen-01-01.html"
)
VG250_LICENCE = "dl-de/by-2-0 (https://www.govdata.de/dl-de/by-2-0)"
VG250_SOURCES = "https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_vg_nuts.pdf"
STATES_LAYER = "vg250_lan"

# AGS (state key) -> ISO 3166-2 code, as in the former boundary file
ISO_BY_AGS = {
    "01": "DE-SH", "02": "DE-HH", "03": "DE-NI", "04": "DE-HB", "05": "DE-NW", "06": "DE-HE", "07": "DE-RP",
    "08": "DE-BW", "09": "DE-BY", "10": "DE-SL", "11": "DE-BE", "12": "DE-BB", "13": "DE-MV", "14": "DE-SN",
    "15": "DE-ST", "16": "DE-TH",
}  # fmt: skip

# --- inverse UTM (ETRS89 / GRS80) ---------------------------------------------------------------------------
_A_GRS80 = 6378137.0
_F_GRS80 = 1 / 298.257222101
_K0 = 0.9996
_E0 = 500000.0


def _tm_constants(a: float = _A_GRS80, f: float = _F_GRS80):
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    beta = (
        n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360,
        n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440,
        17 * n**3 / 480 - 37 * n**4 / 840,
        4397 * n**4 / 161280,
    )
    alpha = (
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180,
        13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440,
        61 * n**3 / 240 - 103 * n**4 / 140,
        49561 * n**4 / 161280,
    )
    delta = (
        2 * n - 2 * n**2 / 3 - 2 * n**3 + 116 * n**4 / 45,
        7 * n**2 / 3 - 8 * n**3 / 5 - 227 * n**4 / 45,
        56 * n**3 / 15 - 136 * n**4 / 35,
        4279 * n**4 / 630,
    )
    return n, big_a, alpha, beta, delta


def utm_to_lonlat(e: np.ndarray, n_: np.ndarray, zone: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Inverse transverse Mercator (Krüger series to n^4, sub-mm in a UTM zone), northern hemisphere."""
    _, big_a, _, beta, delta = _tm_constants()
    xi = np.asarray(n_, float) / (_K0 * big_a)
    eta = (np.asarray(e, float) - _E0) / (_K0 * big_a)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(beta, 1):
        xi_p -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    lat = chi.copy()
    for j, d in enumerate(delta, 1):
        lat += d * np.sin(2 * j * chi)
    lon0 = math.radians(6 * zone - 183)
    lon = lon0 + np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return np.degrees(lon), np.degrees(lat)


def lonlat_to_utm(lon: np.ndarray, lat: np.ndarray, zone: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Forward transverse Mercator (Krüger series); used to test the inverse."""
    n, big_a, alpha, _, _ = _tm_constants()
    phi = np.radians(np.asarray(lat, float))
    dlon = np.radians(np.asarray(lon, float)) - math.radians(6 * zone - 183)
    c = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - c * np.arctanh(c * np.sin(phi)))
    xi_p = np.arctan2(t, np.cos(dlon))
    eta_p = np.arctanh(np.sin(dlon) / np.sqrt(1 + t**2))
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a in enumerate(alpha, 1):
        xi += a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta += a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    return _E0 + _K0 * big_a * eta, _K0 * big_a * xi


# --- GeoPackage ------------------------------------------------------------------------------------------------
_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def gpkg_geometry(blob: bytes):
    """Shapely geometry from a GeoPackage geometry blob (header 'GP' + envelope + WKB)."""
    if blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry blob")
    flags = blob[3]
    env = _ENVELOPE_BYTES[(flags >> 1) & 0b111]
    return shapely.from_wkb(blob[8 + env :])


def read_gpkg_layer(path: Path, table: str) -> tuple[list[dict], int, str]:
    """Rows of a feature table as dicts (geometry decoded), the layer's SRS id and its ``gpkg_contents``
    description (VG250 puts the data status there, e.g. ``2026-01-01``)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        geom_col, srs = con.execute(
            "SELECT column_name, srs_id FROM gpkg_geometry_columns WHERE table_name=?", (table,)
        ).fetchone()
        row = con.execute("SELECT description FROM gpkg_contents WHERE table_name=?", (table,)).fetchone()
        description = (row[0] if row else "") or ""
        cur = con.execute(f'SELECT * FROM "{table}"')
        cols = [c[0] for c in cur.description]
        rows = []
        for r in cur:
            d = dict(zip(cols, r, strict=True))
            d[geom_col] = gpkg_geometry(d[geom_col])
            d["_geometry"] = d.pop(geom_col)
            rows.append(d)
        return rows, srs, description
    finally:
        con.close()


# --- states --------------------------------------------------------------------------------------------------
def states_from_rows(rows: list[dict], tolerance_m: float) -> list[dict]:
    """GeoJSON features (WGS 84) per state: land parts only (GF 4), dissolved, simplified in metres."""
    by_state: dict[str, list] = {}
    names: dict[str, str] = {}
    for r in rows:
        if (
            int(r.get("GF", 4)) != 4
        ):  # GF 4 = land with structure; 1/2 = water (e.g. 'Bayern (Bodensee)'); 3 = land w/o structure
            continue
        ags = str(r["AGS"])[:2]
        by_state.setdefault(ags, []).append(r["_geometry"])
        names[ags] = r["GEN"]
    features = []
    for ags in sorted(by_state):
        g = shapely.union_all(by_state[ags])
        if tolerance_m > 0:
            g = shapely.simplify(g, tolerance_m, preserve_topology=True)

        def to_wgs(xy):
            lon, lat = utm_to_lonlat(xy[:, 0], xy[:, 1])
            return np.column_stack([np.round(lon, 6), np.round(lat, 6)])

        g = shapely.make_valid(shapely.transform(g, to_wgs))
        features.append(
            {
                "type": "Feature",
                "id": ISO_BY_AGS.get(ags, ags),
                "properties": {"id": ISO_BY_AGS.get(ags, ags), "name": names[ags], "ags": ags, "type": "State"},
                "geometry": mapping(g),
            }
        )
    return features


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, session=None) -> Path:
    """One polite download (the tool's User-Agent), streamed to ``dest``; kept if it already exists."""
    if dest.exists():
        log.info("using the downloaded %s", dest)
        return dest
    import requests

    from .downloader import ProviderPolicy

    s = session or requests.Session()
    s.headers["User-Agent"] = ProviderPolicy("bkg").user_agent
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with s.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_vg250(
    out_dir: Path,
    download_dir: Path,
    tolerance_m: float = 25.0,
    url: str = VG250_URL,
    session=None,
    keep_download: bool = False,
) -> Path:
    """Download VG250, convert the states, write ``de_states_vg250_<year>.geojson`` + meta. The download (~70 MB
    zip, ~120 MB GeoPackage) is deleted afterwards unless ``keep_download``; its SHA-256 stays in the meta file."""
    zpath = download(url, download_dir / Path(url).name, session=session)
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".gpkg"))
        target = download_dir / "extracted" / Path(member).name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
    rows, srs, status = read_gpkg_layer(target, STATES_LAYER)
    if srs != 25832:
        raise ValueError(f"{target}: expected EPSG:25832 (UTM 32), got SRS id {srs}")
    year = status[:4] if status[:4].isdigit() else str(date.today().year)
    features = states_from_rows(rows, tolerance_m)
    source_sha256 = _sha256(zpath)
    if not keep_download:
        target.unlink()
        zpath.unlink()
        if not any(target.parent.iterdir()):
            target.parent.rmdir()
        log.info("deleted the download %s", zpath)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"de_states_vg250_{year}"
    gj = out_dir / f"{name}.geojson"
    gj.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    meta = {
        "name": name,
        "content": "German states (Länder), land areas (GF 4) dissolved per state; WGS 84 (EPSG:4326)",
        "product": "BKG VG250 Ebenen, Stand 01.01., layer vg250_lan",
        "product_page": VG250_PAGE,
        "source_url": url,
        "source_sha256": source_sha256,
        "data_status": status or None,
        "downloaded": date.today().isoformat(),
        "licence": VG250_LICENCE,
        "attribution": f"© BKG ({date.today().year}) dl-de/by-2-0, Datenquellen: {VG250_SOURCES}",
        "change_notice": (
            "Daten verändert: Länderflächen zusammengefasst, nach WGS 84 umgerechnet und vereinfacht "
            f"({tolerance_m:g} m)"
        ),
        "simplification_m": tolerance_m,
        "reprojection": "EPSG:25832 -> EPSG:4326, inverse transverse Mercator (Krüger series, maplocate.regions)",
        "tool": f"maplocate {__version__} (maplocate regions fetch vg250)",
        "sha256": _sha256(gj),
    }
    gj.with_name(f"{name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return gj


def compare_masks(old, new, zoom: int) -> dict:
    """Tiles whose relation (inside / ring / outside) differs between two regions at ``zoom``."""
    from .cache_index import INSIDE, OUTSIDE, RING, compute_region_mask

    a, b = compute_region_mask(old, zoom), compute_region_mask(new, zoom)
    x0, y0 = min(a.x0, b.x0), min(a.y0, b.y0)
    x1 = max(a.x0 + a.rel.shape[1], b.x0 + b.rel.shape[1])
    y1 = max(a.y0 + a.rel.shape[0], b.y0 + b.rel.shape[0])
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ra, rb = a.lookup(xs.ravel(), ys.ravel()), b.lookup(xs.ravel(), ys.ravel())
    names = {INSIDE: "inside", RING: "ring", OUTSIDE: "outside"}
    out: dict = {}
    for i, j in zip(ra[ra != rb], rb[ra != rb], strict=True):
        k = f"{names[int(i)]} -> {names[int(j)]}"
        out[k] = out.get(k, 0) + 1
    return out

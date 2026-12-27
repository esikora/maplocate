"""Regenerate the images of README.md (images/) from the local tile cache, the by_dop edge map and a smart run of the
synthetic case syn2_003.

Needs the spec of the synthetic set syn2 (reference_images/synthetic/syn2/syn2.cases.toml, its images rendered with
'maplocate synth render') and a smart run of syn2_003:

    uv run maplocate search reference_images/synthetic/syn2/syn2_003.png --engine hybrid --strategy smart --edgemap \
        --window 16 --out runs/readme_syn2_003/results.csv
    uv run python tools/readme_images.py [runs/readme_syn2_003]

All figures come from this synthetic case: cut from today's orthophoto at a known pose, then strongly degraded.
The puzzle images of the README are not copied into the repository (their origin is unknown); the README embeds
them from the cache listing. The map figures are derived from the Bavarian open data (CC BY 4.0, credit in README.md).
"""

import csv
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np

from maplocate import geo
from maplocate.config import DEFAULT_REGIONS, load_config, package_data
from maplocate.edgemap import EdgeMapStore
from maplocate.matchers.circle import CircleCoarseMatcher
from maplocate.preprocess import edges, resize, to_gray
from maplocate.tiles import TileStore, build_mosaic

R = Path(__file__).resolve().parents[1]
SYN_RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/readme_syn2_003"
SYN_CASE, SYN_DIR = "syn2_003", R / "reference_images/synthetic/syn2"
OUT = R / "images"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = load_config()["cache_dir"]
EM = CACHE / "edgemaps" / "by_dop_z15_edges_r0.5_c30-90_b2_pv1"


def save(name, img, q=85):
    p = OUT / name
    if name.endswith(".jpg"):
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    else:
        cv2.imwrite(str(p), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"{name}: {img.shape[1]}x{img.shape[0]}, {p.stat().st_size // 1024} kB")


def fit(img, width):
    f = width / img.shape[1]
    return cv2.resize(
        img, (width, round(img.shape[0] * f)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    )


def ink(rep, gain=2.0):
    """Edge density as dark lines on white (readable on light and dark pages)."""
    return (255 - np.clip(rep.astype(np.float32) * gain, 0, 255)).astype(np.uint8)


def best_row(path):
    rows = list(csv.DictReader(Path(path).read_text(encoding="utf-8").splitlines()))
    return max(rows, key=lambda r: float(r["score"]))


def overlay(map_rgb, box, frag_gray, lat, lon, angle, scale, mirrored=False):
    """Fragment edges placed on the map at the found pose (red), map in gray."""
    cx, cy = box.lonlat_to_pixel(lon, lat)
    fe = edges(frag_gray)
    if mirrored:
        fe = cv2.flip(fe, 1)
    h, w = fe.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, scale)  # fragment -> map: inverse of map -> fragment
    m[0, 2] += cx - w / 2
    m[1, 2] += cy - h / 2
    H, W = map_rgb.shape[:2]
    e = cv2.warpAffine(fe, m, (W, H))
    a = np.clip(e / 60.0, 0, 1)[..., None]
    base = cv2.cvtColor(cv2.cvtColor(map_rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.array([30, 30, 230], np.float32)
    return (base * (1 - 0.85 * a) + red * 0.85 * a).astype(np.uint8)


spec = tomllib.loads((SYN_DIR / "syn2.cases.toml").read_text(encoding="utf-8"))
truth = next(c for c in spec["case"] if c["id"] == SYN_CASE)

# --- the fragment, its edges, today's map around it, the map's edges, and the found pose as an overlay
frag = cv2.imread(str(SYN_DIR / f"{SYN_CASE}.png"))
gray = to_gray(cv2.cvtColor(frag, cv2.COLOR_BGR2RGB))
save("syn_fragment.jpg", fit(frag, 300))
save("syn_fragment_edges.png", fit(ink(edges(resize(gray, 0.5))), 300))
b = best_row(SYN_RUN / "results.csv")
print("best", b["score"], b["angle"], b["scale"], "truth", truth["angle"], truth["scale"])
box = geo.TileBox.centered_on(truth["lon"], truth["lat"], 15, 5)
mos = build_mosaic(TileStore("by_dop", str(CACHE)), box)
save("syn_map.jpg", fit(cv2.cvtColor(mos.image, cv2.COLOR_RGB2BGR), 400))
rep, _v = EdgeMapStore(EM).source(box).reps[0.25]
save("syn_map_edges.png", fit(ink(np.asarray(rep), 1.6), 400))
ov = overlay(mos.image, box, gray, float(b["lat"]), float(b["lon"]), float(b["angle"]), float(b["scale"]))
save("syn_overlay.jpg", fit(ov, 400))

# --- coarse stage score map in a 7x7-tile window around it: NCC maximized over angles and scales (engine grid)
box7 = geo.TileBox.centered_on(truth["lon"], truth["lat"], 15, 7)
mos7 = build_mosaic(TileStore("by_dop", str(CACHE)), box7)
cm = CircleCoarseMatcher(gray)
ws = cm.work_scale
H, W = round(mos7.image.shape[0] * ws), round(mos7.image.shape[1] * ws)
heat = np.full((H, W), -1.0, np.float32)
for _s, d, best, _img in cm.max_maps(cv2.cvtColor(mos7.image, cv2.COLOR_RGB2GRAY), mos7.valid):
    ny, nx = best.shape
    y0 = x0 = d // 2
    hh, ww = min(ny, H - y0), min(nx, W - x0)
    heat[y0 : y0 + hh, x0 : x0 + ww] = np.maximum(heat[y0 : y0 + hh, x0 : x0 + ww], best[:hh, :ww])
v = np.clip(heat / heat.max(), 0, 1)
col = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
col[heat <= -1] = 40
col = cv2.resize(col, (400, round(400 * H / W)), interpolation=cv2.INTER_NEAREST)
py, px = np.unravel_index(np.argmax(heat), heat.shape)
f = 400 / W
cv2.circle(col, (round(px * f), round(py * f)), 12, (255, 255, 255), 2)
save("syn_coarse_scores.png", col)
yy, xx = np.mgrid[0:H, 0:W]
far = np.hypot(yy - py, xx - px) > 40
print("coarse peak", float(heat.max()), "best elsewhere (> 40 px away):", float(heat[far].max()))

# --- S1 over all of Bavaria: best coarse score per window of the smart run, the truth marked
region = geo.Region.from_geojson(package_data(DEFAULT_REGIONS), "Bayern")
rows = list(csv.DictReader((SYN_RUN / "coarse.csv").read_text(encoding="utf-8").splitlines()))
lon0, lat0, lon1, lat1 = region.bbox
Wb = 620
kx = Wb / (lon1 - lon0)
ky = kx / np.cos(np.radians((lat0 + lat1) / 2))
Hb = round((lat1 - lat0) * ky)
canvas = np.full((Hb + 20, Wb + 20, 3), 255, np.uint8)
P = lambda lo, la: (round(10 + (lo - lon0) * kx), round(10 + (lat1 - la) * ky))  # noqa: E731
geom = region.polygon if hasattr(region, "polygon") else region.geometry
polys = getattr(geom, "geoms", [geom])
sc = np.array([float(r["score"]) for r in rows])
lo_, hi_ = np.percentile(sc, 5), sc.max()
for r in sorted(rows, key=lambda r: float(r["score"])):
    t = (float(r["score"]) - lo_) / (hi_ - lo_)
    c = cv2.applyColorMap(np.array([[int(np.clip(t, 0, 1) * 255)]], np.uint8), cv2.COLORMAP_VIRIDIS)[0, 0]
    cv2.circle(canvas, P(float(r["lon"]), float(r["lat"])), 3 if t < 0.8 else 5, tuple(int(x) for x in c), -1)
for poly in polys:
    pts = np.array([P(x, y) for x, y in poly.exterior.coords], np.int32)
    cv2.polylines(canvas, [pts], True, (60, 60, 60), 1, cv2.LINE_AA)
gx, gy = P(truth["lon"], truth["lat"])
cv2.circle(canvas, (gx, gy), 13, (0, 0, 220), 2, cv2.LINE_AA)
save("syn_bavaria_coarse.png", canvas)

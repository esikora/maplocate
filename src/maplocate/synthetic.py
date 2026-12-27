"""Synthetic test cases: fragments cut from the tile cache at a known pose and degraded (light SP-5).

A set is defined by a small, committable spec file ``<name>.cases.toml`` (every
case's location, pose, size and degradation, plus how it was sampled). The images are rendered from the cache and can
be regenerated from the spec at any time; they are not committed. Rendering writes, next to the images:

- ``testcases.toml``: for ``maplocate benchmark <case>|all --testcases ...``;
- ``manifest_<name>.toml`` and ``gt_<name>.json`` (+ ``.sha256.txt``): for ``maplocate validate`` / ``score``.

Pose conventions are those of :class:`~maplocate.matchers.base.Match` and the capture tool: ``angle`` is the CCW
rotation map -> fragment, ``scale`` map px (at ``zoom``) per fragment px, ``mirrored`` a horizontal flip after the
rotation. Synthetic sets belong to the development set: they may be used for tuning.
Their caveat: no cross-year appearance change, so results are optimistic.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__, geo
from .tiles import TileStore, build_mosaic

SPEC_SCHEMA = "mapmatch-synthetic-cases/1"

# degradation profiles: parameter ranges drawn per case (uniform)
DEGRADE = {
    "none": {},
    "light": {"blur": (0.0, 1.0), "jpeg": (75, 92), "contrast": (0.85, 1.15), "brightness": (-15, 15)},
    "strong": {
        "blur": (0.8, 2.0),
        "jpeg": (40, 70),
        "contrast": (0.6, 1.4),
        "brightness": (-40, 40),
        "noise": (3.0, 8.0),
    },
}


@dataclass
class SynthCase:
    id: str
    lat: float
    lon: float
    angle: float
    scale: float
    width: int
    height: int
    mirrored: bool = False
    layer: str = "by_dop"
    zoom: int = 15
    blur: float = 0.0  # Gaussian sigma, fragment px
    jpeg: int | None = None  # quality; None = lossless
    contrast: float = 1.0
    brightness: float = 0.0
    noise: float = 0.0  # Gaussian sigma, gray levels
    structure: float | None = None  # long-line density of the clean render (structure()), recorded when sampled

    @property
    def image(self) -> str:
        return f"{self.id}.png"


@dataclass
class SynthSet:
    name: str
    cases: list[SynthCase]
    sampling: dict = field(default_factory=dict)  # how the cases were drawn (seed, ranges, profile)

    def to_toml(self) -> str:
        def val(v):
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, str):
                return json.dumps(v)
            if isinstance(v, list | tuple):
                return "[" + ", ".join(val(x) for x in v) + "]"
            if isinstance(v, float):
                return repr(round(v, 7))
            return str(v)

        lines = [
            f"# Synthetic case set {self.name!r} (maplocate.synthetic).",
            "# Regenerate the images with: maplocate synth render <this file>",
            f'schema = "{SPEC_SCHEMA}"',
            f"name = {val(self.name)}",
            "",
            "[sampling]",
        ]
        lines += [f"{k} = {val(v)}" for k, v in self.sampling.items() if v is not None]
        for c in self.cases:
            lines += ["", "[[case]]"]
            lines += [f"{k} = {val(v)}" for k, v in asdict(c).items() if v is not None]
        return "\n".join(lines) + "\n"

    @classmethod
    def load(cls, path: str | Path) -> SynthSet:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != SPEC_SCHEMA:
            raise ValueError(f"{path}: not a synthetic case set (schema {data.get('schema')!r})")
        return cls(data["name"], [SynthCase(**c) for c in data.get("case", [])], data.get("sampling", {}))


# -- rendering -------------------------------------------------------------------------------------------------------
def render_case(store: TileStore, case: SynthCase, degraded: bool = True) -> np.ndarray | None:
    """The fragment as RGB uint8 (``degraded=False``: before the degradation), or None if the tiles around it are not
    all available."""
    w, h, s = case.width, case.height, case.scale
    half = math.ceil(math.hypot(w, h) * s / 2) + 8
    fx, fy = geo.lonlat_to_tile(case.lon, case.lat, case.zoom)
    cx, cy = fx * geo.TILE_SIZE, fy * geo.TILE_SIZE
    x0, y0 = int((cx - half) // geo.TILE_SIZE), int((cy - half) // geo.TILE_SIZE)
    x1, y1 = int((cx + half) // geo.TILE_SIZE) + 1, int((cy + half) // geo.TILE_SIZE) + 1
    box = geo.TileBox(x0, y0, x1 - x0, y1 - y0, case.zoom)
    mos = build_mosaic(store, box, min_coverage=1.0)
    if mos is None or not mos.valid.all():
        return None
    lx, ly = cx - x0 * geo.TILE_SIZE, cy - y0 * geo.TILE_SIZE
    # scale first with an anti-aliasing filter, then rotate 1:1 around the (scaled) centre
    img = cv2.resize(mos.image, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC)
    m = cv2.getRotationMatrix2D((lx / s, ly / s), case.angle, 1.0)
    m[0, 2] += w / 2 - lx / s
    m[1, 2] += h / 2 - ly / s
    frag = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if case.mirrored:
        frag = cv2.flip(frag, 1)
    return degrade(frag, case) if degraded else frag


def degrade(img: np.ndarray, case: SynthCase) -> np.ndarray:
    """Brightness/contrast, blur, noise, then JPEG, deterministic per case id."""
    out = img.astype(np.float32)
    if case.contrast != 1.0 or case.brightness:
        out = (out - 128.0) * case.contrast + 128.0 + case.brightness
    if case.blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), case.blur)
    if case.noise > 0:
        seed = int(hashlib.sha256(case.id.encode()).hexdigest()[:8], 16)
        out = out + np.random.default_rng(seed).normal(0, case.noise, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if case.jpeg:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(case.jpeg)])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_set(sset: SynthSet, out_dir: str | Path, cache_dir: str | Path) -> dict:
    """Render every case into ``out_dir`` and write testcases.toml, the manifest and the GT bundle."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stores: dict[str, TileStore] = {}
    gts, rendered, missing = [], [], []
    for c in sset.cases:
        store = stores.setdefault(c.layer, TileStore(c.layer, cache_dir, download=False))
        img = render_case(store, c)
        if img is None:
            missing.append(c.id)
            continue
        p = out_dir / c.image
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rendered.append(c)
        mpp = c.scale * geo.meters_per_pixel(c.lat, c.zoom)  # ground metres per fragment pixel
        gts.append(
            {
                "case_id": c.id,
                "round": sset.name,
                "image": c.image,
                "image_sha256": _sha256(p),
                "image_size": [c.width, c.height],
                "mode": "synthetic",
                "decoy": False,
                "source": {"provider": f"synthetic:{c.layer}"},
                "center": {"lat": c.lat, "lon": c.lon},
                "pose": {
                    "angle_deg": c.angle,
                    "mirrored": c.mirrored,
                    "scale_z15": c.scale * 2.0 ** (15 - c.zoom),
                    "m_per_px": mpp,
                },
                "capture": {"registration": {"method": "synthetic"}},
                "attributes": {
                    "overlays": "none",
                    "land_cover": None,
                    "degradation": {k: getattr(c, k) for k in ("blur", "jpeg", "contrast", "brightness", "noise")},
                    "structure": c.structure,
                },
            }
        )
    tc = [f"# Synthetic set {sset.name!r}: for 'maplocate benchmark <case>|all --testcases <this file>'"]
    for c in rendered:
        tc += [
            "",
            f"[{c.id}]",
            f'image = "{c.image}"',
            f'layer = "{c.layer}"',
            f"lat = {c.lat!r}",
            f"lon = {c.lon!r}",
            f'description = "synthetic: angle {c.angle:.1f}, scale {c.scale:.3f}, {c.width}x{c.height}'
            f'{", mirrored" if c.mirrored else ""}"',
        ]
    (out_dir / "testcases.toml").write_text("\n".join(tc) + "\n", encoding="utf-8")
    man = [f"# Synthetic set {sset.name!r} (development data, not a blind round)", f'round = "{sset.name}"']
    for c in rendered:
        man += ["", "[[case]]", f'id = "{c.id}"', f'image = "{c.image}"', f'layer = "{c.layer}"']
    (out_dir / f"manifest_{sset.name}.toml").write_text("\n".join(man) + "\n", encoding="utf-8")
    bundle = {
        "schema": "mapmatch-validation-gt-bundle/1",
        "round": sset.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "generator": {"tool": __version__, "sampling": sset.sampling},
        "cases": gts,
    }
    gt_path = out_dir / f"gt_{sset.name}.json"
    gt_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (out_dir / f"gt_{sset.name}.sha256.txt").write_text(f"{_sha256(gt_path)}  {gt_path.name}\n", encoding="utf-8")
    return {"rendered": len(rendered), "missing": missing, "dir": out_dir}


# -- sampling --------------------------------------------------------------------------------------------------------
def _uniform(rng: random.Random, lo: float, hi: float) -> float:
    return lo if lo == hi else rng.uniform(lo, hi)


def edge_density(img: np.ndarray) -> float:
    """Share of Canny edge pixels at full resolution (the first, coarse filter)."""
    return float((cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 50, 150) > 0).mean())


def structure(img: np.ndarray, scale: float, rep_scale: float = 0.5, min_len: float = 15.0) -> float:
    """Long-line density: total length of line segments >= ``min_len`` px (LSD) per 100 px², measured at the
    resolution where the matcher computes its edge map (``rep_scale`` × ``scale`` of the fragment).

    Texture (closed forest, bog, a crop field) gives many short edges, which pass a full-resolution edge-density test
    but vanish in the blurred, downsampled edge map; roads, field borders and buildings give long segments. On ``syn1``
    the one case at null level (``syn1_008``) has 0.12, all others ≥ 0.41; the real fragments of round 0 ≥ 0.89.
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f = rep_scale * scale
    g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    segs = cv2.createLineSegmentDetector().detect(g)[0]
    if segs is None:
        return 0.0
    q = segs.reshape(-1, 4)
    d = np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    return float(d[d >= min_len].sum()) / (g.shape[0] * g.shape[1]) * 100.0


def sample_set(
    name: str,
    n: int,
    store: TileStore,
    region: geo.Region | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    seed: int = 0,
    angles: tuple[float, float] = (0.0, 360.0),
    scales: tuple[float, float] = (1.0, 1.6),
    sizes: tuple[int, int] = (300, 600),
    aspect: tuple[float, float] = (0.75, 1.33),
    mirror_rate: float = 0.0,
    profile: str = "light",
    min_edge_density: float = 0.03,
    min_structure: float = 0.3,
    max_structure: float | None = None,
    max_tries: int | None = None,
) -> SynthSet:
    """``n`` cases at random locations (inside ``region`` / ``bbox``, fully cached, with enough structure) and random
    poses: angle uniform, scale log-uniform, long side uniform in ``sizes``.

    Structure is tested on the clean render (before the degradation, so a strong profile is still tested as such):
    full-resolution edge density >= ``min_edge_density`` and long-line density (:func:`structure`) >=
    ``min_structure``. ``min_structure=0`` keeps structureless cases; ``max_structure`` keeps only cases at or below it
    (a set of hard, structureless cases for the input structure check)."""
    if profile not in DEGRADE:
        raise ValueError(f"unknown degradation profile {profile!r}; known: {', '.join(DEGRADE)}")
    rng = random.Random(seed)
    lon0, lat0, lon1, lat1 = bbox or (region.bbox if region else geo.BAVARIA_BBOX)
    cases: list[SynthCase] = []
    tries = 0
    max_tries = max_tries or 50 * n
    while len(cases) < n and tries < max_tries:
        tries += 1
        lon, lat = rng.uniform(lon0, lon1), rng.uniform(lat0, lat1)
        if region is not None and not region.contains(lon, lat):
            continue
        long_side = rng.randint(*sizes)
        ar = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
        w, h = (long_side, round(long_side / ar)) if ar >= 1 else (round(long_side * ar), long_side)
        prof = {k: _uniform(rng, *r) for k, r in DEGRADE[profile].items()}
        c = SynthCase(
            id=f"{name}_{len(cases) + 1:03d}",
            lat=round(lat, 7),
            lon=round(lon, 7),
            angle=round(_uniform(rng, *angles) % 360.0, 2),
            scale=round(math.exp(rng.uniform(math.log(scales[0]), math.log(scales[1]))), 4),
            width=w,
            height=h,
            mirrored=rng.random() < mirror_rate,
            layer=store.layer,
            blur=round(prof.get("blur", 0.0), 2),
            jpeg=round(prof["jpeg"]) if "jpeg" in prof else None,
            contrast=round(prof.get("contrast", 1.0), 3),
            brightness=round(prof.get("brightness", 0.0), 1),
            noise=round(prof.get("noise", 0.0), 2),
        )
        img = render_case(store, c, degraded=False)
        if img is None or edge_density(img) < min_edge_density:
            continue
        c.structure = round(structure(img, c.scale), 3)
        if c.structure < min_structure or (max_structure is not None and c.structure > max_structure):
            continue
        cases.append(c)
    sampling = {
        "seed": seed,
        "n": n,
        "tries": tries,
        "bbox": [lon0, lat0, lon1, lat1],
        "region": region.name if region else None,
        "angles": list(angles),
        "scales": list(scales),
        "sizes": list(sizes),
        "aspect": list(aspect),
        "mirror_rate": mirror_rate,
        "profile": profile,
        "min_edge_density": min_edge_density,
        "min_structure": min_structure,
        **({"max_structure": max_structure} if max_structure is not None else {}),
        "layer": store.layer,
        "tool": __version__,
    }
    return SynthSet(name, cases, sampling)

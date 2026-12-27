# maplocate

Find where an aerial photo or map fragment was taken, for example the image in a geocaching puzzle. `maplocate`
searches the official open-data maps of **Bavaria** (orthophotos and the topographic map) for the place that matches
the fragment, even if the fragment is from another year or season, rotated by any angle, mirrored, or at an unknown
scale.

<p align="center">
  <img src="https://img.geocaching.com/cache/large/faac49de-f158-48fd-9e9e-8389fe73756e.jpg" width="300"
       alt="Puzzle image Gebiet01: an aerial photo of fields, woods and a village">
  &nbsp;
  <img src="https://img.geocaching.com/cache/large/d7f9e371-dede-4d17-90be-c244be17581c.jpg" width="300"
       alt="Puzzle image Gebiet02: a section of an older topographic map">
  <br>
  <sub>The motivation: the two puzzle images <i>Gebiet01</i> (an aerial photo) and <i>Gebiet02</i> (a section of an
  older topographic map) of the geocache <a href="https://coord.info/GCTAZ0">GCTAZ0</a>, shown from the cache
  listing (images: the cache's listing on geocaching.com; their rights remain with their owners). Where they are,
  and how they are rotated and scaled, is the solution of the puzzle and is not given here. <code>maplocate</code>
  finds both.</sub>
</p>

**Status:** early development (version 0.x). Bavaria only; the command line is still changing.

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) · [Roadmap](#roadmap) ·
[References](#references) · [Licence, data and attributions](#licence-data-and-attributions) ·
[Development](#development-and-contributing)

## Quick start

### 1. Prerequisites

- Windows (tested) or Linux (should work), with [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/)
  (uv installs Python 3.12 and all packages; no system Python needed).
- A CPU with 4 or more cores and at least 8 GB of memory.
- Disk space per map layer: about 1.5 GB (aerial photos) or 3.5 GB (topographic map) of tiles, plus about 2 GB for
  its edge map.
- **Recommended: an SSD** for the tile cache and the edge maps (also for the whole project if it fits). The cache is
  about 115,000 small files per layer; on an HDD every file costs a disk seek. On Windows, also exclude the tile
  cache from the virus scanner's real-time scan: it scans every tile when it is first opened, which costs more than
  reading it. Measured: a 16×16-tile window from an HDD 2.1–2.6 s, from an excluded SSD 0.4 s; building the edge
  map about 5× faster. See step 3 for how to put the cache on another drive.
- Optional: a GPU with **OpenCL 1.2 or newer** and at least 1 GB of memory (AMD, NVIDIA, Intel, also the GPUs built
  into recent CPUs) makes the search 2 to 4 times faster.

### 2. Install

```powershell
git clone https://github.com/esikora/maplocate.git
cd maplocate
uv sync --extra gpu          # or 'uv sync' without the optional GPU support
uv run maplocate --version
uv run maplocate gpu         # is a GPU usable? devices, requirements check, self-test
```

### 3. Configure (optional)

Nothing to do inside the repository: `maplocate.toml` puts the tile cache in `.tile_cache\` and the results in
`runs\`. To keep the tiles elsewhere, edit `cache_dir` in `maplocate.toml`, or pass `--cache <dir>`, or set
`MAPLOCATE_CACHE`. `uv run maplocate config` shows the locations in use and where each comes from.

For example, the cache on an SSD `X:` with the Windows Defender exclusion (the exclusion needs an admin PowerShell):

```powershell
setx MAPLOCATE_CACHE "X:\MapLocateCache\tile_cache"              # new shells use it; 'maplocate config' shows it
Add-MpPreference -ExclusionPath "X:\MapLocateCache\tile_cache"   # admin PowerShell
```

To move an existing cache, copy it (`robocopy <old> <new> /E`) and check the copy with `maplocate cache status` and
`maplocate edgemap status` before you point the tool to it.

### 4. Download the maps

The search runs on a local copy of the map tiles of the Bavarian surveying administration (zoom level 15, about
115,000 tiles per layer; see [Data sources](#data-sources-and-the-download-policy)). Download the layer your fragments
need: the orthophotos `by_dop` for aerial photos, the topographic map `by_amtl_karte` for map sections. The download
is slow on purpose, 3 requests per second to spare the state's server, so it takes about 10 hours per layer; it
resumes where it stopped.

```powershell
uv run maplocate preload --layer by_dop --zoom 15 --dry-run      # what is missing, and how long it takes
uv run maplocate preload --layer by_dop --zoom 15                # aerial photos (for Gebiet01)
uv run maplocate preload --layer by_amtl_karte --zoom 15         # topographic map (for Gebiet02)
```

### 5. Preprocess: build the edge maps

Once per layer, the whole map is reduced to edges and stored (about 25 to 35 minutes per layer, resumable):

```powershell
uv run maplocate edgemap build --layer by_dop
uv run maplocate edgemap build --layer by_amtl_karte
uv run maplocate status                                          # tiles and edge maps present
```

### 6. Locate the puzzle images Gebiet01 and Gebiet02

Save the two images from the cache listing ([GCTAZ0](https://coord.info/GCTAZ0)) into a folder, for example
`puzzles\` (it is not part of the repository):
[Gebiet01](https://img.geocaching.com/cache/large/faac49de-f158-48fd-9e9e-8389fe73756e.jpg) (aerial photo) and
[Gebiet02](https://img.geocaching.com/cache/large/d7f9e371-dede-4d17-90be-c244be17581c.jpg) (older topographic map).

```powershell
# Gebiet01: aerial photo, searched in the orthophotos
uv run maplocate search puzzles\Gebiet01.jpg --engine hybrid --strategy auto --edgemap --window 16 `
    --out runs\gebiet01\results.csv

# Gebiet02: topographic map, searched in the topographic layer
uv run maplocate search puzzles\Gebiet02.jpg --layer by_amtl_karte --engine hybrid --strategy auto --edgemap `
    --window 16 --out runs\gebiet02\results.csv
```

Each search covers all of Bavaria (884 windows). The strategy `auto` first runs the fast `smart` search, about 2 to 3
minutes with a GPU, longer without. It ends with a verdict: **found**, **ambiguous** or **not found** (section 6 of
[How it works](#how-it-works)). If `smart` is not sure, `auto` repeats the search with the thorough `detailed` grid,
which also tries the mirrored fragment and takes about 10 minutes more. The locations are not printed here, since they
are the solution of the geocache; you get them from your own run. Both examples are found by `smart`:

| Example | Verdict | Score | Best other place |
|---|---|---|---|
| Gebiet01 | found | 0.68 | 0.37 |
| Gebiet02 | found | 0.52 | 0.28 |

Only one heavy run (`search`, `benchmark`, `validate`, `edgemap build`, `synth render`) runs at a time: a second one
stops with a message naming the first. `--wait` starts it once the first has ended; `--allow-parallel` runs it anyway
(slower, timings not comparable), but never into the same output folder. `maplocate status` shows what is running.

Inspect the result:

```powershell
uv run maplocate top runs\gebiet01\results.csv -n 10                  # best candidates with lat/lon, angle, scale
uv run maplocate render --lat <lat> --lon <lon> --size 6 -o candidate.jpg   # the map around a candidate
```

The run folder holds `results.csv` (refined candidates), `verdict.json` and `run.json` (every setting, the tool
version and the git commit).

### 7. Your own fragment

Use the same command with your image. Add `--layer by_amtl_karte` for map fragments, widen `--scales` if the scale
may be outside 0.6 to 1.6 map pixels per fragment pixel (zoom 15), and use `--strategy detailed` (finer angles and
scales, also mirrored; several times slower) when the verdict is not clear. Every command has `-h`.

## How it works

### Overview

The approach answers one question: **which place in Bavaria has the same pattern of lines as the fragment?** Colours,
brightness and textures change with year, season, camera and map style. The lines (field boundaries, roads, paths,
streams, settlement outlines) change slowly. So both sides are reduced to edges, and the fragment's edge pattern is
correlated with the map's under every rotation and scale that is plausible.

**Preprocessing**, once per map layer (sections 1 and 2):

```mermaid
flowchart LR
    REG["provider registry<br/>providers.toml<br/>(+ own file via maplocate.toml)"] -.-> DL
    API[/"WMTS tile API<br/>Bayerische<br/>Vermessungsverwaltung"/] --> DL["downloader<br/>maplocate preload<br/>3 req/s, backoff"]
    BKG[/"BKG VG250<br/>administrative areas"/] --> DL
    DL --> TC[("tile cache<br/>~115k tiles per layer")]
    DL --> IDX[("cache index<br/>SQLite")]
    TC -.-> IDX
    TC --> EB["edgemap build<br/>pixel validity, Canny,<br/>blur, 2 resolutions"] --> EM[("edge map<br/>of Bavaria, ~2 GB")]
```

- **Map tiles:** the provider registry (package data, extendable by an own file named in `maplocate.toml`) gives each
  layer's tile URL and the download policy. The downloader fetches the tiles of zoom 15 politely (3 requests per
  second, backoff, stops after repeated errors) into the local tile cache; the cache index (SQLite) records every
  tile's status (present, empty, error) and its relation to Bavaria (inside, border ring, outside), so status
  queries and resumed downloads take seconds instead of walking 115,000 files.
- **State boundaries:** the outline of Bavaria is derived from the BKG's VG250 administrative areas
  (`maplocate regions fetch vg250`: GeoPackage read, UTM to WGS84, simplified) and shipped with the package; it
  decides which tiles are needed and which search windows exist.
- **Edge map:** built from the cached tiles only, never downloading (section 2).


**Search**, per fragment (sections 3 to 6), here with the strategy `smart`:

```mermaid
flowchart LR
    F["fragment image"] --> TPL["edges, contrast check<br/>templates:<br/>324 hypotheses"]
    GJ[("Bavaria outline")] --> WP["window plan<br/>884 windows<br/>16 × 16 tiles"]
    EM[("edge map")] --> S1
    TPL --> S1
    WP --> S1["S1 coarse stage<br/>blocks of 8 windows<br/>GPU or CPU workers<br/>~3 candidates per window"]
    S1 --> S2["S2 global pool<br/>duplicates removed<br/>best 300"]
    S2 --> S3["S3 refinement<br/>CPU workers, 1/4 res.<br/>grid + ECC, exact NCC"]
    EM --> S3
    S3 --> S4["S4 ranking<br/>distinct places<br/>gap and shear"]
```

The run folder holds `coarse.csv` (S1), `results.csv` (S3), `verdict.json` (S4) and `run.json` with every setting,
the tool version and the git commit; an interrupted run resumes from these files.

The figures below show a synthetic test fragment: cut from today's orthophoto at a known place, rotated, scaled and
strongly degraded (blur, colour shift, noise, JPEG). Map figures: see
[attributions](#licence-data-and-attributions).

### 1. Edges instead of colours or keypoints

<table align="center">
  <tr>
    <td><img src="images/syn_fragment.jpg" width="260" alt="A synthetic test fragment: fields, woods and a village"></td>
    <td><img src="images/syn_fragment_edges.png" width="260" alt="Edges of the fragment"></td>
  </tr>
  <tr>
    <td><img src="images/syn_map.jpg" width="260" alt="Today's orthophoto around the fragment's place"></td>
    <td><img src="images/syn_map_edges.png" width="260" alt="Edges of the map around the fragment's place"></td>
  </tr>
</table>

<p align="center"><sub>Top: the fragment and its edges. Bottom: today's orthophoto around its place (5 × 5 tiles, north
up; the fragment is rotated by about 275°, and one of its pixels covers 1.45 map pixels) and the same area in the
precomputed edge map. In a real puzzle image the colours differ completely (another year and season); the outlines of
fields, woods and roads stay.</sub></p>

- **Edges:** gray image, light Gaussian blur, [Canny edge detection](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
  [1] with thresholds 30/90 at half resolution, then a Gaussian blur (σ = 2 px) that turns the thin edges into a
  soft edge density. The blur makes the correlation tolerant to small shifts, to lines drawn a little differently,
  and to the coarse sampling of angles and scales. The thresholds are fixed; a low-contrast fragment gets extra
  contrast levels (section 3).
- **Why not keypoints?** The usual tool for finding one image in another is local features such as SIFT [2]: it
  detects hundreds of distinctive points (corners, blobs) in both images, describes the brightness pattern around
  each, and pairs points whose descriptions are similar. RANSAC [5] then looks for one geometric transformation that
  many of these point pairs agree on; a reliable match needs a dozen or more agreeing pairs. For Gebiet01, even when
  the fragment was compared directly with the map at its true location, only 2 to 3 point pairs agreed, which is no
  more than random pairs produce anywhere. The reason: the descriptors capture the local brightness pattern, and
  that changes completely with crop rotation and season, while the field outlines stay. So the true location could
  not be told apart from others: in the earlier searches over all of Bavaria it ranked between 98th and 5,050th,
  behind textured places such as towns and forests. Plain gray-value correlation fails for the same reason.

### 2. The edge map: computed once

The map side is the same for every search, so it is computed once per layer
(`maplocate edgemap build`) and stored as memory-mapped arrays at 1/8 and 1/4 of the zoom-15 resolution (about 2 GB).
Tiles at the border of Bavaria are only partly filled; a **pixel validity** mask marks the empty parts, so that the
artificial edge between image and empty area never matches. A search then reads windows from disk instead of decoding
and filtering 115,000 tiles.

### 3. Coarse stage: the search grid, evaluated via FFT

The coarse stage tries every combination of the following grid dimensions. One combination of rotation, scale,
contrast level and orientation is a **hypothesis**; the position is not sampled but covered completely.

| Dimension | `smart`, `scan` | `detailed` | When |
|---|---|---|---|
| Position | every pixel at 1/8 resolution (≈ 25 m), in 884 windows | same | always |
| Rotation | 36 angles, 10° steps | 72 angles, 5° steps | always |
| Scale | 9 steps from 0.6 to 1.6 map pixels per fragment pixel (≈ 15 %) | 26 steps (≈ 4 %) | always; `--scales` sets another range |
| Contrast level | 1 | same | levels 1.6 and 2.5 only for a low-contrast fragment (below the table) |
| Orientation | as is | as is and mirrored | `detailed`, or `--mirror` |

That gives 324 hypotheses per window by default (972 with contrast levels) and 3,744 with `detailed` (11,232).

- **Windows:** Bavaria is split into 884 windows of 16 × 16 tiles. Neighbouring windows overlap by the fragment's
  footprint, so no placement is cut off at a window border.
- **Contrast levels:** a dark or hazy fragment gives few Canny edges at the fixed thresholds. If its edge contrast
  (90th percentile of the gradient magnitude) is below a fixed gate, it is also edge-detected with the thresholds
  divided by 1.6 and 2.5, and the best level counts. The map side stays fixed.
- **Scales below 1.0** (screenshots finer than zoom 15) make small templates, and small templates reach high scores
  by chance more easily. So each fragment's coarse scores are calibrated per scale against its scores on random
  windows of the map, and refined scores below scale 1.0 get a small penalty.

<p align="center">
  <img src="images/syn_coarse_scores.png" width="300" alt="Coarse score map with one clear peak">
  &nbsp;
  <img src="images/syn_bavaria_coarse.png" width="300" alt="Best coarse scores over all of Bavaria">
  <br>
  <sub>Left: the coarse score (best over all hypotheses) at every position of the 7 × 7-tile window around the
  fragment's place; one clear peak (0.57 vs 0.46 elsewhere). Right: the best coarse candidates of all 884 windows
  over Bavaria for the same fragment (yellow = high); its true place (red circle) stands out.</sub>
</p>

In each window, the coarse stage runs as follows (details in the points below the diagram):

```mermaid
flowchart LR
    FE["fragment edges"] --> TP["templates<br/>one per hypothesis"] --> FT["FFT"]
    W["window of the<br/>edge map"] --> FW["FFT"]
    FT --> X["multiply,<br/>inverse FFT"]
    FW --> X
    X --> N["normalize:<br/>NCC"] --> MX["max over<br/>hypotheses"] --> P["peaks:<br/>candidates"]
```

- **Templates:** each hypothesis becomes one template: the fragment's edge image, cut to a **disk**, rotated, scaled
  (and mirrored). A disk looks the same under every rotation, so all templates of one scale cover the same area and
  need no individual masks.
- **Correlation:** the score is the **normalized cross-correlation** (NCC, the correlation coefficient) of the
  template with the map under the disk, at every position of the window. Computed directly that is too slow for
  hundreds of templates over 884 windows; with the FFT, one multiplication of spectra gives the correlation at all
  positions at once, and the local mean and variance under the disk come from correlations with the disk mask
  [3; OpenCV: [DFT](https://docs.opencv.org/4.x/d8/d01/tutorial_discrete_fourier_transform.html),
  [template matching](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html)].
  The maximum over all templates per position is kept, and the strongest separate peaks of each window are the
  candidates.
- **Why so coarse:** at 1/8 resolution a fragment of 400 px becomes a disk of only about 30 to 80 px, which keeps the
  FFTs small. The blurred edges make the correlation tolerant enough that the default steps (10°, about 15 % in
  scale) still land close enough to the true pose for the refinement.

### 4. Smart search: one global pool, then refinement

The `smart` strategy runs the coarse stage in every window (S1), keeps the 300 best candidates of all of Bavaria in
one pool, suppressing near-duplicates (S2), and refines only these (S3). The alternative, refining the best 3
candidates of every window (strategy `scan`), refines about 2,600 candidates instead of 300 and takes about 2.5 times
as long.

### 5. Refinement and the exact score

Each candidate is refined at 1/4 resolution: first a small grid around the coarse pose, then the **ECC** algorithm
(enhanced correlation coefficient [4];
[OpenCV `findTransformECC`](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)) optimizes position,
angle and scale continuously, starting from the grid's best pose. The final score is the exact NCC of the fragment's
and the map's edges at the refined pose; it is the number shown in the results.

<p align="center">
  <img src="images/syn_overlay.jpg" width="300" alt="The fragment's edges in red, placed on today's orthophoto">
  <br>
  <sub>The synthetic fragment's edges (red) at the refined pose on today's orthophoto (gray): found within 8 m,
  0.07° and 0.2 % of its true pose.</sub>
</p>

Map fragments work the same way on the topographic layer. *Gebiet02* is in an older map style (black field borders,
blue streams); today's topographic map looks different (beige background, no field borders), and the road and path
network, the streams and the village outline carry the match.

### 6. Verdict

The verdict compares the best refined score with the best **distinct** other place (at least 300 m away): a gap of
at least 0.06 counts as *found*, 0.02 to 0.06 as *ambiguous*, below that as *not found*. "Found" also needs a
plausible geometry: the ECC refinement may shear the fragment a little, and a winner with a shear above 0.05 is
reported as *ambiguous* (correct matches stay well below; wrong places are often strongly sheared). The thresholds are
calibrated on 160 development cases (synthetic sets, the revealed validation rounds, the two puzzles, decoys): no
wrong place reached *found*. `verdict.json` also reports z (how many standard deviations the best score lies above
the other distinct candidates) and whether the winner's scale lies at the edge of the searched range.
Gebiet01: 0.68 against 0.37; Gebiet02: 0.52 against 0.28.

### 7. Speed: blocks, workers and the GPU

- **Blocks of windows:** each template spectrum is computed once per block of 8 windows and applied to all of them,
  instead of once per window; nothing large is cached, so memory stays low.
- **Workers:** the number of worker processes follows the CPU cores and the free memory (one core is left for the
  system).
- **GPU worker:** with a usable GPU, one extra process runs the coarse stage of each block on the GPU
  ([pyopencl](https://documen.tician.de/pyopencl/), FFTs by [reikna](https://github.com/fjarri/reikna); two real
  templates share one complex FFT), and the CPU workers refine the candidates. The results equal the CPU's to
  float32 rounding.

Measured on Gebiet01 over all of Bavaria (3 CPU workers, AMD R9 380), with the earlier scale range 1.0–1.6 (5 scales;
the current 9 scales from 0.6 take longer, `smart` about 2 to 3 minutes with the GPU):

| Strategy | CPU only | With the GPU worker |
|---|---|---|
| `smart` | 184 s | 71 s |
| `scan` | 7.4 min | 3.3 min |
| `detailed` | 34.3 min | 8.4 min |

### 8. How well does it work?

- **Blind validation:** fragments captured by hand from several providers (Esri, EOX, Google and Apple screenshots,
  the state's own orthophotos and maps), with the ground truth kept sealed until the tool's predictions were frozen
  and published.
  - Round 0 (13 fragments at 10° steps and scales 1.0–1.6): 13 of 13 found at rank 1, median position error 6 m.
  - Round 1 (15 fragments: free angles, scales 0.63–1.72, 3 decoys): 9 of 12 at rank 1 (error median 7 m), every
    "found" correct, all 3 decoys "not found". The 3 misses were all finer than the searched scales; the scale range
    was widened to 0.6–1.6 since, and all three are found now (development data after the reveal). Round 2 is next.
- **Synthetic cases** cut from the map at known poses and degraded (six sets, 129 cases, aerial and topographic,
  scales 0.6–1.6, light and strong degradation): with `smart`, the winner is the true place in 112 cases, and 108 of
  these are reported as *found*; over all 160 development cases, 135 of 139 correct winners.
- **Limits:** fragments with little structure (forest, a single large field, water), very small fragments, scales
  outside the searched range, and map styles very different from today's.

## Roadmap

- **Next:** blind validation round 2; a check that warns when a fragment does not fit the chosen layer (aerial photo
  vs map); faster scale handling (a scale estimate from the fragment).
- **Later:** a local graphical interface (`maplocate gui`); a ready-made edge map as a download, so that a new user
  does not need to fetch 115,000 tiles; packaged releases.
- Bavaria stays the only region for now; other regions need another open map service and their own boundaries.

## References

1. J. Canny, "A Computational Approach to Edge Detection", *IEEE Trans. Pattern Analysis and Machine Intelligence*
   8(6), 679–698, 1986. [doi:10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851)
2. D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *International Journal of Computer
   Vision* 60(2), 91–110, 2004. [doi:10.1023/B:VISI.0000029664.99615.94](https://doi.org/10.1023/B:VISI.0000029664.99615.94)
3. J. P. Lewis, "Fast Normalized Cross-Correlation", *Vision Interface*, 1995.
4. G. D. Evangelidis, E. Z. Psarakis, "Parametric Image Alignment Using Enhanced Correlation Coefficient
   Maximization", *IEEE Trans. Pattern Analysis and Machine Intelligence* 30(10), 1858–1865, 2008.
   [doi:10.1109/TPAMI.2008.113](https://doi.org/10.1109/TPAMI.2008.113)
5. M. A. Fischler, R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image
   Analysis and Automated Cartography", *Communications of the ACM* 24(6), 381–395, 1981.
   [doi:10.1145/358669.358692](https://doi.org/10.1145/358669.358692)
6. OpenCV documentation: [Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html),
   [Discrete Fourier Transform](https://docs.opencv.org/4.x/d8/d01/tutorial_discrete_fourier_transform.html),
   [Template Matching](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html),
   [ECC (`findTransformECC`)](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html).
7. Tile coordinates: [OpenStreetMap wiki, Slippy map tilenames](https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames);
   tile service: [OGC Web Map Tile Service (WMTS)](https://www.ogc.org/standard/wmts/);
   map data: [Bavarian open geodata](https://geodaten.bayern.de/opengeodata/).

## Licence, data and attributions

The code is licensed under the **MIT licence** (`LICENSE`). Data has its own terms and is not covered by it.

### Data sources and the download policy

- **Map tiles:** the orthophotos (`by_dop`, layer "Luftbilder Bayern") and the topographic map (`by_amtl_karte`,
  layer "Topographische Karten Bayern") of the **Bayerische Vermessungsverwaltung**, from its open-data WMTS
  ("WMTS Geobasisdaten Bayern", [geodaten.bayern.de/opengeodata](https://geodaten.bayern.de/opengeodata/)). Both are
  open data, free of charge, under **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** (the
  administration's fee list names the licence per product). Commercial and non-commercial use is allowed; every
  display needs the source note below, and derived images need a note that the data was changed.
  - Orthophotos: "© Datenquellen: Bayerische Vermessungsverwaltung, Europäische Union, enthält Copernicus Sentinel-2
    Daten 2018, verarbeitet durch das Bundesamt für Kartographie und Geodäsie (BKG)".
  - Topographic map: "© Datenquellen: Bayerische Vermessungsverwaltung, GeoBasis-DE / BKG 2021/2023 – Daten
    verändert".
  - Usage notes of the service:
    [WMTS_Nutzungshinweise.pdf](https://geodaten.bayern.de/odd/m/3/pdf/WMTS_Nutzungshinweise.pdf); the texts are
    also in `src/maplocate/data/providers.toml`.
- **The tiles are downloaded by you** into your local cache; they are **not part of this repository** and the tool
  does not redistribute them. The download is deliberately polite: 3 requests per second (split across workers),
  backoff on errors and on server pushback (`Retry-After` honoured), no retries of permanent errors, and a stop after
  20 failed tiles in a row. The User-Agent names the tool and its version, nothing personal. Please keep these
  settings: the service is meant for display, and a whole layer is about 115,000 tiles.
- **State boundaries** packaged in `src/maplocate/data/regions/de_states_vg250_2026.geojson`, derived from
  VG250 © GeoBasis-DE / BKG, licence [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0) (provenance in the
  `.meta.json` next to it).

### Images in this README

- `images/` (the synthetic fragment, map views, edge maps, score maps and the overlay) are derived from the
  orthophotos: © Datenquellen: Bayerische Vermessungsverwaltung, Europäische Union, enthält Copernicus Sentinel-2
  Daten 2018, verarbeitet durch das Bundesamt für Kartographie und Geodäsie (BKG); CC BY 4.0; Daten verändert
  (cut out, rotated, scaled, degraded, edge-filtered, overlaid). The outline of Bavaria: © GeoBasis-DE / BKG (VG250),
  dl-de/by-2-0.
- The two puzzle images at the top are **not stored in this repository**: they are displayed from the listing of the
  geocache [GCTAZ0](https://coord.info/GCTAZ0) on geocaching.com, where their owners published them; all rights remain
  with them.

### The fragment capture tool

`tools/fragment_capture/` (a local web page for creating test fragments) shows map tiles of other providers in your
browser: OpenStreetMap, OpenTopoMap, Esri World Imagery, EOX Sentinel-2 cloudless and the Bavarian WMTS. They are
loaded directly from the providers and shown with their attribution; their terms apply to you as the user (for
example the OpenStreetMap tile usage policy, Esri's terms of use, OpenTopoMap CC BY-SA, EOX CC BY-NC-SA 4.0).
Screenshots of commercial maps (Google, Bing, Apple) are for your own local tests only.

## Development and contributing

See **[README-DEV.md](README-DEV.md)**: development setup, tests, benchmarks, project layout, versions and releases,
and how to contribute.

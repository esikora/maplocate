# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

Find where in Bavaria an aerial image or map fragment (for example from a geocaching puzzle) was taken, by matching it
against the Bavarian open-data WMTS (orthophotos `by_dop`, topographic map `by_amtl_karte`; zoom 15). The fragment
never matches 1:1: its imagery is from a different year and season (field colours change completely), and its rotation
and scale are unknown. The method (edge maps, FFT coarse stage, global candidate pool, ECC refinement, verdict) is
described in `README.md`, "How it works"; the development guide is `README-DEV.md`.

**No spoilers:** the two puzzle images shown in the README (Gebiet01, Gebiet02) are the puzzles of the geocache GCTAZ0.
Never write their locations or poses (coordinates, place names, tile numbers, map links or excerpts, rotation, scale)
into code, tests, docs, commit messages or images, and never copy the images into the repository. Tests and examples
use other places (the test fixture: Munich, Marienplatz).

## Commands

The project is managed with **uv** (Python 3.12, src layout, package `maplocate`, entry point `maplocate`). Named
`mapmatch` up to v0.7.0; old config/env names still work for now, file-format IDs keep `mapmatch-...`. Data locations
come from the repo's `maplocate.toml` (cache `.tile_cache/`, `runs/`, `reference_images/testcases.toml`, relative to
that file), found from any subfolder; `--cache` / `MAPLOCATE_CACHE`, `MAPLOCATE_RUNS`, `MAPLOCATE_TESTCASES` override
it. The state boundaries and the provider registry are package data (`src/maplocate/data/`).

```powershell
uv sync --extra gpu                       # venv + deps + dev group (pytest, ruff) + GPU coarse stage (pyopencl, reikna);
                                          # a plain `uv sync` removes the gpu extra again (exact sync)
uv run pytest                             # offline tests: no cache, no network, no repo config needed (tests/conftest.py)
uv run pytest tests/test_matchers.py::test_rotscale_template_finds_crop
uv run pytest -m network                  # tests that download a tile
uv run pytest -m build                    # build sdist + wheel, check the git-derived version (before tagging)
uv run pytest -m regression               # engine regression on the cases of the test-case file with a 'regression' table
uv run ruff check . ; uv run ruff format .
uv run maplocate --version

uv run maplocate benchmark <case> --engine hybrid --edgemap   # GT vs random-window null (rank, z, gap)
uv run maplocate search <img> --engine hybrid --strategy smart --edgemap --window 16 --out runs\x\results.csv
uv run maplocate top|rank|render|preload|clean-cache|ll2tile|tile2ll ...       # see README.md, README-DEV.md
uv run maplocate engines -v                # engines (matcher presets) and strategies (scan, smart, detailed, auto)
uv run maplocate config                    # resolved data locations and their sources; providers
uv run maplocate status                    # overview: config, regions licence, providers, cache, locks
uv run maplocate cache status [--layer by_dop --zoom 15]   # cache index: counts, completeness vs Bavaria (~1 s)
uv run maplocate edgemap build [--workers 3]   # precomputed edge map of Bavaria -> <cache>/edgemaps/ (resumable)
uv run maplocate capture                    # fragment capture tool (local web page + registration API)
uv run maplocate synth sample syn2 --n 20 --seed 2 [--degrade strong]   # synthetic cases -> reference_images/synthetic/
uv run maplocate benchmark all --testcases reference_images\synthetic\syn1\testcases.toml --engine hybrid
uv run maplocate validate <manifest.toml> --workers 3   # blind round -> predictions.json
uv run maplocate score <predictions.json> <gt.json> --commitment <gt.sha256.txt>
uv run maplocate gt correct|remove <dir>\gt_<round>.json ...   # fix GT attributes / drop invalid cases before a run
```

**Evaluating a change:** run `maplocate benchmark` on known cases (the configured test-case file, the synthetic sets).
It prints the score at the true location, the max/p99/mean over random windows, the rank, z and gap. A full scan of
Bavaria takes minutes to hours, so only run one after the benchmark looks good, then check `maplocate rank`.

## Architecture (`src/maplocate/`)

- `geo.py`: slippy-map tile math (`lonlat_to_tile` returns *fractional* coords, and `int()` gives the tile index).
  `TileBox` (rectangle of tiles, mapping between pixel and lon/lat) and `Region` (GeoJSON polygon, e.g. "Bayern").
- `tiles.py`: `TileStore` reads the cache `<cache>/<layer>/<z>/<x>_<y>.<ext>` and optionally downloads from
  `wmtsod7.bayernwolke.de`. Known-empty tiles are listed in `<cache>/<layer>/<z>/_empty.txt`. `build_mosaic(store,
  box)` returns a `Mosaic` with an RGB `image` and a `valid` mask (missing tiles are black and invalid). When the cache
  index exists, `TileStore` also records downloads, empty marks and errors there. `credit_strip` adds the data
  licence's source note below an image (`maplocate render`).
- `version.py`: `tool_info()` (version from the git tag plus commit and dirty flag at run time, for outputs),
  `short_version()` for the User-Agent.
- `config.py`: data locations (CLI > env `MAPLOCATE_*` > `maplocate.toml` > per-user default) and package data
  (`data/regions/*.geojson` with `*.meta.json` provenance).
- `regions.py`: `maplocate regions fetch vg250` (BKG download, GeoPackage read without GDAL, inverse UTM,
  simplification, `.meta.json`) and `regions compare`. The packaged default is
  `data/regions/de_states_vg250_2026.geojson`.
- `registry.py`: provider registry from `data/providers.toml` (URL, zoom offset, download policy, licence, terms,
  per-layer attribution; `Layer.credit()`), merged with a user file (`providers` / `MAPLOCATE_PROVIDERS`).
  `TileStore` takes URL and policy from it.
- `downloader.py`: the polite download policy behind every `TileStore` download: token bucket (3 requests/s, split
  across workers), permanent vs transient errors, backoff with `Retry-After`, pushback handling, abort after 20
  failures in a row. The data is CC BY 4.0: every display needs the layer's attribution (README, "Licence, data and
  attributions").
- `cache_index.py`: SQLite index `<cache>/_index.sqlite` (tile status present / empty / error, size, decode results,
  region relation inside / ring / outside). Synced per zoom folder with `os.scandir`; backs `maplocate cache
  status|scan|verify|map`, `preload` and `clean-cache`.
- `preprocess.py`: image representations, all as uint8 gray → float32: `edges` (blurred Canny, the default), `grad`,
  `gray`.
- `matchers/`: the `Matcher` ABC has `match(mosaic, valid) -> Match(score, x, y, angle, scale, margin)` and
  `footprint_px()`.
  - `RotScaleTemplateMatcher` rotates the **mosaic** representation per angle and slides the rescaled, unrotated
    reference over it with TM_CCOEFF_NORMED. This avoids template masks. Placements that are mostly invalid or flat are
    set to -1, because flat regions give spurious 1.0 scores. `work_scale` downsamples both images first.
  - `MatcherSpec` is a picklable recipe that rebuilds a matcher inside worker processes.
  - `CircleCoarseMatcher` (`circle.py`): disk-cropped rotated reference, NCC via FFT. As
    `CoarseToFineMatcher(coarse="circle")` it is the coarse stage of the `hybrid` engine; the refinement is grid + ECC
    (`ecc.py`).
- `engines.py`: the engine registry (`base` frozen = validation round 0 with the strategy `scan`; `hybrid`, the matcher
  of all later strategies): name, version, status, matcher params; `--engine` on search/benchmark/validate, matcher
  options are recorded overrides. Rules: no copied code; at most 3–4 engines; a frozen engine keeps reproducing its
  round; results-changing edits bump the engine version and run `pytest -m regression`.
- `strategies.py`: the strategy registry (`scan` = refine every window's top 3, `smart` = S1 coarse in every window, S2
  global pool of the top N, S3 refinement of the pool, S4 verdict; `smart` skips only windows that cannot hold one
  coarse disk of valid pixels, `scan` those under 50 %; `detailed` = `scan` with its own matcher settings (5°, 26
  scales, `mirror`) and smart's window filter, plus its own S4; `auto` = `smart`, then `detailed` if `smart` does not
  say "found", into `<run>/smart/`, `<run>/detailed/`). The verdict: found from a gap of 0.06 with a winner shear
  ≤ 0.05, ambiguous from 0.02, calibrated on the development sets. `calibration.py` calibrates a fragment's coarse
  scores per scale; `inputcheck.py` records the fragment's structure and contrast before a search and warns on little
  structure. On the edge map every strategy works in blocks of 8 windows (`search.WINDOW_BLOCK`): the circle stage
  applies each template spectrum to the whole block and caches none. `--workers` defaults to cores − 1, fewer if the
  matchers' estimated memory does not fit (`resources.py`). Engine (matcher preset) and strategy are separate,
  separately versioned choices (`--engine`, `--strategy`). `smart` writes `coarse.csv`, `coarse_done.txt`,
  `results.csv` (refined pool) and `verdict.json` next to each other.
- `gpu.py`: the optional GPU backend of the circle coarse stage: `GpuCorrelator` (pyopencl + reikna, two templates per
  complex FFT), `probe`/`resolve` for `--gpu auto|on|off` (default auto). One GPU worker runs the coarse stage of blocks
  of windows (`search.gpu_pipeline`; `smart` S1), the CPU workers refine. Results equal the CPU's to float32 rounding;
  `run.json` records `coarse_backend`. Tests: `tests/test_gpu.py` (marker `gpu`, skipped without the extra or a
  device).
- `edgemap.py`: the precomputed edge map: `represent_block` (pixel validity, fill, Canny at 0.5, uint8 at 0.125 and
  0.25), `build_edgemap` (16×16-tile blocks with a 1-tile margin into `.npy` memmaps, resumable),
  `EdgeMapStore.source(box)` → `RepSource`, read by `CoarseToFineMatcher.match_source`.
- `search.py`: `plan_windows` (grid over a region) and `auto_step`. The window step is chosen so neighbouring windows
  overlap by the reference footprint, so no placement is cut off. `run_search` runs windows in a
  `ProcessPoolExecutor`; each worker builds its own `TileStore` and matcher.
- `runlog.py`: run logs of the heavy commands: `<runs>/logs/<time>_<command>_<pid>/`, one file per process (`main-`,
  `gpu-`, `cpu-<pid>.log`), `faulthandler` crash dumps and a hang watchdog (`@runlog.watched` on worker functions,
  `heartbeat` in the pool loops). Read these first when a run crashed or hung.
- `locks.py`: OS file locks against concurrent runs: one heavy run per machine (`compute.lock`, `--wait`,
  `--allow-parallel`), one writer per output directory (`.maplocate.lock`), one GPU user (`gpu.lock`); the lock
  decides, the JSON in the file only names the holder; `maplocate status` lists them.
- `progress.py`: progress of long runs: start block with an estimate from `<runs>/timings.jsonl`, throttled progress
  lines, `progress.json` in the run log directory.
- `results.py`: `ResultRecord` (one per window: the best match with its lon/lat), `CsvResultWriter` (appends; an
  existing CSV means the run resumes), and `rank_ground_truth`.
- `benchmark.py`: test-case loading (with the optional `regression` table), plus GT window vs. N random cached windows.
- `synthetic.py`: synthetic cases: fragments cut from the cache at a known pose and degraded; a committed spec
  `<name>.cases.toml` per set, images regenerated (`maplocate synth render`).
- `validation.py`: the blind validation harness. `validate` runs a manifest with frozen settings (resumable, refuses a
  dirty tree) and writes `predictions.json` with the top 10 per case; `score` checks the GT commitment, computes the
  metrics and failure types, and writes `score.md` with figures.
- `gtedit.py`: `maplocate gt correct|remove` corrects GT attributes or removes invalid cases before a round's run. It
  logs the change in the bundle, recomputes the commitment, and refuses once predictions exist.

`Match.angle` is the CCW rotation that turns the map into the reference orientation, and `Match.scale` is map pixels
per reference pixel.

## Tools

- `tools/fragment_capture/`: a local web page (Leaflet plus `geometry.js`), served by `maplocate capture`
  (`capture_server.py`; auto-registration via `register.py`), for creating validation fragments with ground-truth
  JSON. Its pose conventions equal `Match`. Test it with Node for `geometry.js`, and end to end via headless Chrome
  and its `#auto` hook (see its README).
- `tools/readme_images.py`: renders `images/` for README.md from a synthetic case.

## Versioning

- The version comes only from git tags `vX.Y.Z` (hatch-vcs). Never write a version number into `pyproject.toml`,
  `__init__.py`, the User-Agent or anywhere else; use `maplocate.__version__`, `version.short_version()` or
  `version.tool_info()`.
- Every new output file that records results (like `run.json`, `predictions.json`) records `tool_info()`: version,
  git commit, dirty flag.
- Bump rules on 0.x: results change or a user-visible feature → minor; fixes without result changes → patch;
  incompatible CLI / output / edge-map formats → major (1.0 with distribution). Engine, strategy and edge-map versions
  are separate numbers.
- Tags are always **annotated** (`git tag -a vX.Y.Z -m "..."`), set on `main` after a merge, pushed by name; a pushed
  tag is never moved or deleted, a fix gets a new patch version. Before tagging: clean tree and
  `uv run pytest -m "not network"` (includes the `build` tests); afterwards `uv sync --extra gpu`.
- Changes to the build config (`pyproject.toml` build sections, `[tool.uv]`) need the `build` tests too.
- **CI** (GitHub Actions, `.github/workflows/ci.yml`): full history and tags (`fetch-depth: 0`), `uv sync --locked`,
  `ruff check`, `ruff format --check` and `pytest -m "not network"` on Windows and Linux. Never run `network` tests in
  CI (no load on the state server). Without tags the version tests fail in CI on purpose (`CI` env var).

## Git workflow

- **Never commit on `main`.** Before every commit run `git branch --show-current`; on `main`, first create a branch from
  the current `main`: `git switch -c feature/<topic>` (new work, docs) or `bugfix/<topic>` (fixes). Commit on the
  branch as often as it makes sense; its commits are squashed at the merge anyway.
- **Branch pushes:** `git push -u origin <branch>`. A force-push (`--force-with-lease`) is allowed only on your own
  `feature/` or `bugfix/` branch.
- **Merging:** clean tree, `uv run ruff check .` and `uv run pytest -m "not network"` pass on the branch; then
  `git switch main`, `git pull --ff-only`, `git merge --squash <branch>`, one commit whose message summarizes the
  branch, `git push`; then delete the branch: `git branch -D <branch>` (a squash merge leaves it "unmerged" for git)
  and `git push origin --delete <branch>`.
- **`main` is append-only:** never force-push, rewrite, reset or delete it. Never `git push --tags` (pushes every local
  tag).
- **Commit, merge, push and tag** each need the maintainer's go-ahead. Messages end with the Co-Authored-By trailer
  and, like everything pushed, contain no spoilers (Purpose: "No spoilers").

## Tests

Tests must not use the tile cache, the network or the repo config; an autouse guard in `tests/conftest.py` enforces
this (temp working dir, `MAPLOCATE_*` in a temp dir, non-loopback sockets raise). Tests that need tiles take the
`tile_cache` fixture: synthetic z15 `by_dop` tiles at real coordinates around Munich (Marienplatz). Tests that really
download are marked `network`; the only tests that may read the real cache are the opt-in engine regression tests
(marker `regression`, `tests/test_engines.py`), which take their cases and expected values from the configured
test-case file.

## Data on disk (not in git)

- The tile cache (`.tile_cache/` by default, or `MAPLOCATE_CACHE`) holds ~110k z15 tiles per layer and the edge maps
  (`edgemaps/<name>/`, ~2 GB each, rebuildable). **Never delete it**: re-downloading takes days and loads the state
  server. **Do not walk it with generic directory tools** (`find`, `du`, `ls -R`, `Get-ChildItem -Recurse`, the
  Glob/Grep tools, `Path.glob` over a zoom folder): use the cache index (`maplocate cache status`,
  `cache_index.CacheIndex`), `os.scandir` on one zoom folder at a time, or build single tile paths directly
  (`TileStore.cached_path`).
- `runs/`: search outputs (`results.csv` + `run.json` with the settings). Never commit tiles, edge maps, search results
  or third-party screenshots; synthetic images stay local, only their `<name>.cases.toml` spec is committed.

Use `.venv/Scripts/python.exe` (Windows) or `uv run`. No system Python is needed.

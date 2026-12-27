# maplocate: development

How to work on `maplocate`: setup, tests, evaluation, architecture, versions, and how to contribute. The user
documentation, including how the method works, is [README.md](README.md).

## Setup

```powershell
uv sync --extra gpu          # .venv with maplocate (editable), dev tools (pytest, ruff) and the GPU extra
                             # a plain 'uv sync' removes the gpu extra again (exact sync)
uv run maplocate -h
```

Python 3.12, src layout, package `maplocate`, entry point `maplocate`; everything runs through `uv run` (no system
Python needed).

**Data locations** are resolved in this order: command-line option > environment variable > config file > built-in
default. The config file is `$MAPLOCATE_CONFIG`, else the first `maplocate.toml` in the current folder or a parent
(the repository has one), else a per-user `config.toml`. Keys and variables:

| Key | Variable | Default in the repository |
|---|---|---|
| `cache_dir` | `MAPLOCATE_CACHE` | `.tile_cache/` |
| `runs_dir` | `MAPLOCATE_RUNS` | `runs/` |
| `testcases` | `MAPLOCATE_TESTCASES` | `reference_images/testcases.toml` (create it from `testcases.example.toml`) |
| `providers` | `MAPLOCATE_PROVIDERS` | none: the packaged registry only |
| `regions` | | the packaged state boundaries |

`maplocate config` prints the resolved values and their sources. The tool was called `mapmatch` up to v0.7.0; the old
config and variable names still work for now.

## Tests and lint

```powershell
uv run pytest                    # unit tests: offline, no tile cache, no network, no repo config needed
uv run pytest -m build           # build sdist + wheel and check the version (offline, ~15 s)
uv run pytest -m gpu             # GPU backend against the CPU (skipped without the extra or an OpenCL GPU)
uv run pytest -m network         # also downloads a tile (never in CI)
uv run pytest -m regression      # engine regression on your own test cases (needs the tile cache)
uv run ruff check . ; uv run ruff format --check .
```

- **Isolation:** an autouse guard in `tests/conftest.py` keeps the offline tests off the real cache, the network and
  the repo config: the working directory is a temp folder, the `MAPLOCATE_*` variables point there, and socket
  connections to anything but localhost raise.
- **The tile fixture:** tests that need tiles take the `tile_cache` fixture, a synthetic tile cache: a seeded,
  field-like landscape cut into 24 × 24 JPEG tiles of zoom 15 at real tile coordinates around Munich (Marienplatz),
  generated once per test session in a temp folder (about 2 s). So lon/lat ↔ tile conversion, window planning and
  the matchers run unchanged, and no imagery is committed.
- **Regression:** `pytest -m regression` matches every case of the configured test-case file that has a
  `regression` table (`{engine = [score, angle, scale]}`, see `reference_images/testcases.example.toml`) in the
  7 × 7-tile window around its ground truth, with each listed engine. Without such a file it is skipped.

## Evaluating a change

```powershell
uv run maplocate engines -v                                           # engines and strategies with their parameters

# Score at the known location vs. random windows (rank, z, gap); the first check for any matcher change
uv run maplocate benchmark <case> --engine hybrid --edgemap           # a case of the configured test-case file
uv run maplocate benchmark all --engine hybrid --edgemap

# Synthetic cases at known poses: a committed spec per set, the images regenerated from your tile cache
uv run maplocate synth render reference_images\synthetic\syn2\syn2.cases.toml
uv run maplocate benchmark all --testcases reference_images\synthetic\syn2\testcases.toml --engine hybrid
uv run maplocate synth sample mysyn --n 20 --seed 7 --degrade strong   # a new set

# Full search, then the rank of the ground truth
uv run maplocate search <image> --engine hybrid --strategy smart --edgemap --window 16 --out runs\x\results.csv
uv run maplocate rank <case> runs\x\results.csv
```

- **Synthetic sets** (`reference_images/synthetic/syn1` … `syn6`): about 20 cases each, aerial and topographic, light and
  strong degradation, scales 0.6–1.6. Use them to compare changes on the same cases.
- **Blind validation:** `maplocate validate <manifest>` runs a set of fragments with frozen, recorded settings and
  writes `predictions.json` (top 10 per case); `maplocate score` compares it with a ground-truth file whose SHA-256
  was published beforehand. `maplocate capture` starts the capture tool (`tools/fragment_capture/`) that creates
  such fragments with their ground truth. Tune only on development data, never on a round's fragments before its
  reveal.
- **Run logs:** heavy commands (`search`, `benchmark`, `validate`, `edgemap build`, `synth render`) write a run log
  into `runs\logs\<time>_<command>_<pid>\`: one file per process with DEBUG lines, crash dumps and watchdog stack
  dumps. Look there first when a run crashed or hung.
- **Locks:** they also take OS file locks: `compute.lock` and `gpu.lock` in `%LOCALAPPDATA%\maplocate\locks\` (or
  `MAPLOCATE_LOCKS`), `.maplocate.lock` in the output folder; `maplocate status` lists them.
- **Progress:** long runs print their size and an estimated end at the start, then at most one progress line per
  minute; the same is in `progress.json` in the run log folder.

## Tiles, cache and regions

```powershell
uv run maplocate config                                 # data locations and their sources
uv run maplocate status                                 # config, regions licence, providers, cache overview
uv run maplocate cache status --layer by_dop --zoom 15  # cache index: completeness vs Bavaria (~1 s)
uv run maplocate cache verify --repair [--decode]       # re-sync the index; --decode checks every tile (slow)
uv run maplocate cache map --layer by_dop --zoom 15 --scale 2 -o coverage.png
uv run maplocate clean-cache --dry-run
uv run maplocate edgemap status
uv run maplocate regions fetch vg250 --out src/maplocate/data/regions   # yearly boundary update (BKG, ~70 MB)
uv run maplocate regions compare <old.geojson> <new.geojson>
uv run maplocate render --lat 48.13743 --lon 11.57549 --size 6 -o munich.jpg
uv run maplocate ll2tile 48.13743 11.57549
```

The tile cache takes days to download again: **never delete it**, and do not walk it with generic recursive tools
(slow on ~250k files); ask the cache index (`maplocate cache status`) instead.

## Architecture (`src/maplocate/`)

- **Geometry and data:** `geo.py` (slippy-map tile math, `TileBox`, `Region`), `tiles.py` (`TileStore` reads the cache
  `<cache>/<layer>/<z>/<x>_<y>.<ext>` and downloads missing tiles; `build_mosaic` with a validity mask),
  `downloader.py` (the polite download policy), `cache_index.py` (SQLite index of the cache), `registry.py` and
  `data/providers.toml` (providers, layers, terms, attribution), `regions.py` and `data/regions/` (state boundaries),
  `config.py` (data locations).
- **Representation:** `preprocess.py` (edges: Canny plus blur; gradient and gray as alternatives), `edgemap.py` (the
  precomputed edge map of Bavaria as memory-mapped blocks, read through `EdgeMapStore`).
- **Matchers** (`matchers/`): the `Matcher` interface (`match(mosaic, valid) -> Match(score, x, y, angle, scale,
  margin)`); `RotScaleTemplateMatcher` (rotates the map, slides the scaled fragment), `CircleCoarseMatcher` (the
  disk-cropped rotated fragment, NCC via FFT), `CoarseToFineMatcher` (coarse stage, then grid + ECC refinement,
  `ecc.py`); `MatcherSpec` rebuilds a matcher inside worker processes. `Match.angle` is the counter-clockwise rotation
  that turns the map into the fragment's orientation, `Match.scale` is map pixels per fragment pixel.
- **Engines and strategies:** an **engine** (`engines.py`) is a named, versioned matcher preset: `base` (frozen, the
  first validation round) and `hybrid` (the current one). A **strategy** (`strategies.py`) decides which windows and
  candidates get which stage: `scan` (refine every window's top 3), `smart` (S1–S4 with one global pool), `detailed`
  (`scan` with a 5° / 4 % grid and mirroring), `auto` (`smart`, then `detailed` if not "found"). Both are recorded
  with their versions in every run; a change that alters results bumps the version, and a frozen engine keeps
  reproducing its round. Keep the number of engines small (at most 3–4); a new variant is a parameter or a new
  version, not copied code.
- **Verdict** (`strategies.verdict`): the gap between the best and the best distinct other refined place (found from
  0.06, ambiguous from 0.02) and the winner's ECC shear (≤ 0.05 for "found"); `calibration.py` calibrates a
  fragment's coarse scores per scale on random windows; `inputcheck.py` records the fragment's structure and
  contrast and warns on little structure.
- **Running:** `search.py` (window plan, worker pools, blocks of 8 windows on the edge map), `gpu.py` (the optional
  OpenCL coarse stage: one GPU worker, CPU workers refine), `resources.py` (how many workers fit), `runlog.py` (run
  logs, crash dumps, hang watchdog), `locks.py` (one heavy run per machine, one writer per output folder, one GPU
  user), `progress.py` (estimates and progress lines), `results.py` (CSV results).
- **Evaluation:** `benchmark.py` (test cases; ground truth vs random windows), `synthetic.py` (synthetic sets),
  `validation.py` (`validate`, `score`), `gtedit.py` (`gt correct|remove` before a round's run),
  `capture_server.py` and `register.py` (the capture tool's server and auto-registration).
- `cli.py`: the command line; `version.py`: the tool version and git state recorded in every output.

Other folders: `tests/`; `tools/fragment_capture/` (the capture web tool, its own README; `geometry.js` has Node
tests); `tools/readme_images.py` (renders `images/` for README.md from a synthetic case, see the script);
`reference_images/` (the test-case format example and the synthetic set specs); `CLAUDE.md` (guidance for the coding
agent Claude Code, also a compact command overview).

## Versions, releases and CI

The version comes from git tags `vX.Y.Z` (hatch-vcs); it is never written into a file. Use `maplocate.__version__`,
`version.short_version()` (User-Agent) or `version.tool_info()` (version, commit, dirty flag; recorded in every
output file with results). Commits after a tag get a dev version such as `0.8.1.dev3+g1a2b3c4d5`. Bump rules on 0.x:
results change or a user-visible feature → minor; fixes without result changes → patch; incompatible CLI, output or
edge-map formats → minor until 1.0. Engine, strategy and edge-map versions are separate numbers.

```powershell
uv run maplocate --version
uv run pytest -m "not network"                    # before tagging: everything incl. build tests, clean tree
git tag -a v0.9.0 -m "what changed"               # always annotated
git push origin v0.9.0                            # push the tag by name; never --tags, never --force
uv sync --extra gpu                               # refreshes the installed version (keep the gpu extra)
```

CI (GitHub Actions) checks out the full history with tags (`fetch-depth: 0`), installs with `uv sync --locked`, runs
`ruff check`, `ruff format --check` and `pytest -m "not network"` on Windows and Linux, and never runs the `network`
tests. A shallow clone fails the version tests on purpose.

## Contributing

- **Issues and pull requests** are welcome. Keep a pull request to one topic, and describe how you tested it.
- **Branches:** `main` gets no direct commits. Work on a `feature/<topic>` or `bugfix/<topic>` branch from the
  current `main`; it is squashed into a single commit when it is merged (`git merge --squash`), so commit on the
  branch as often as you like. Force-pushes are allowed on your own branch only, never on `main`.
- **Before you open one:** `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` pass. Changes to
  a matcher or an engine come with a benchmark (`maplocate benchmark` on your cases and the synthetic sets) and, if
  results change, a bumped engine version and a passing `pytest -m regression`.
- **Never commit** map tiles, mosaics, edge maps or search results (`runs/`), nor third-party screenshots used as
  fragments. Synthetic images stay local; only their `<name>.cases.toml` spec is committed.
- **Be polite to the tile server:** use the built-in downloader (rate limit, backoff), no parallel bulk downloads,
  no browser User-Agent.
- **No spoilers:** the README's puzzle images are the puzzles of the geocache GCTAZ0. Do not publish their locations,
  rotations or scales (coordinates, place names, tile numbers, map links or excerpts, poses) in issues, pull
  requests, code, tests or docs.
- By contributing you agree that your contribution is licensed under the MIT licence of the project.

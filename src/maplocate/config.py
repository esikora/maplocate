"""Data locations: CLI option > environment variable > config file > built-in default.

The config file is ``$MAPLOCATE_CONFIG``, else the first ``maplocate.toml`` in the current directory or one of its
parents, else the per-user config file. Relative paths in a config file are relative to that file's directory.

The tool was called ``mapmatch`` up to v0.7.0. The old names still work for now: ``$MAPMATCH_*`` when the
``$MAPLOCATE_*`` variable is not set, ``mapmatch.toml`` in a folder without ``maplocate.toml``, and the per-user
``mapmatch`` folders when no ``maplocate`` folder exists.
"""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

APP = "maplocate"
CONFIG_NAME = "maplocate.toml"
LEGACY_APP = "mapmatch"  # the name up to v0.7.0
LEGACY_CONFIG_NAME = "mapmatch.toml"
DEFAULT_REGIONS = "regions/de_states_vg250_2026.geojson"  # BKG VG250, dl-de/by-2-0  # inside the package data folder

# key -> environment variable (or None)
KEYS: dict[str, str | None] = {
    "cache_dir": "MAPLOCATE_CACHE",
    "runs_dir": "MAPLOCATE_RUNS",
    "testcases": "MAPLOCATE_TESTCASES",
    "regions": None,
    "providers": "MAPLOCATE_PROVIDERS",
}


def env_value(env, var: str) -> tuple[str | None, str | None]:
    """``(value, variable name)`` of ``$MAPLOCATE_<X>``, else of the legacy ``$MAPMATCH_<X>``; ``(None, None)``."""
    for name in (var, var.replace("MAPLOCATE_", "MAPMATCH_", 1)):
        if env.get(name):
            return env[name], name
    return None, None


def _app_dir(base: Path) -> Path:
    """``base/maplocate``, or the legacy ``base/mapmatch`` if only that one exists."""
    new, old = base / APP, base / LEGACY_APP
    return old if old.is_dir() and not new.exists() else new


def package_data(rel: str) -> Path:
    """Path of a file in ``maplocate/data`` (an installed wheel is unpacked, so this is a real path)."""
    return Path(str(resources.files("maplocate").joinpath("data", *rel.split("/"))))


def region_meta(path: Path | str) -> dict:
    """The sidecar ``<name>.meta.json`` of a regions GeoJSON (provenance, licence); {} if there is none."""
    import json

    p = Path(path)
    m = p.with_name(p.name.removesuffix(".geojson").removesuffix(".geo.json") + ".meta.json")
    return json.loads(m.read_text(encoding="utf-8")) if m.is_file() else {}


def user_data_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return _app_dir(Path(base))


def user_config_file() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return _app_dir(Path(base)) / "config.toml"


def defaults() -> dict[str, Path | None]:
    data = user_data_dir()
    return {
        "cache_dir": data / "tile_cache",
        "runs_dir": data / "runs",
        "testcases": None,
        "regions": package_data(DEFAULT_REGIONS),
        "providers": None,
    }


def find_config_file(cwd: Path | None = None, env: dict[str, str] | None = None) -> Path | None:
    env = os.environ if env is None else env
    value, var = env_value(env, "MAPLOCATE_CONFIG")
    if value:
        p = Path(value)
        if not p.is_file():
            raise FileNotFoundError(f"{var}={p} does not exist")
        return p
    d = (cwd or Path.cwd()).resolve()
    for folder in (d, *d.parents):
        for name in (CONFIG_NAME, LEGACY_CONFIG_NAME):
            if (folder / name).is_file():
                return folder / name
    u = user_config_file()
    return u if u.is_file() else None


@dataclass
class Config:
    values: dict[str, Path | None] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    file: Path | None = None

    def __getitem__(self, key: str) -> Path | None:
        return self.values[key]

    def override(self, key: str, value: str | Path | None, source: str = "command line") -> None:
        """Set ``key`` from a CLI option (``None`` = not given, keep the resolved value)."""
        if value is not None and value != "":
            self.values[key] = Path(value)
            self.sources[key] = source

    def describe(self) -> list[str]:
        out = [f"config file: {self.file or 'none'}"]
        for k in KEYS:
            v = self.values.get(k)
            out.append(f"  {k:10s} = {v if v is not None else '-'}  ({self.sources.get(k, 'default')})")
        return out

    def record(self) -> dict:
        """For run.json / predictions.json."""
        return {
            "config_file": str(self.file) if self.file else None,
            **{
                k: {"value": str(v) if v is not None else None, "source": self.sources[k]}
                for k, v in self.values.items()
            },
        }


def load_config(cwd: Path | None = None, env: dict[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    cfg = Config(values=defaults(), sources=dict.fromkeys(KEYS, "default"))
    cfg.file = find_config_file(cwd, env)
    if cfg.file:
        with open(cfg.file, "rb") as f:
            data = tomllib.load(f)
        unknown = set(data) - set(KEYS)
        if unknown:
            raise ValueError(f"{cfg.file}: unknown keys {sorted(unknown)}; known: {list(KEYS)}")
        for k, v in data.items():
            p = Path(v)
            cfg.values[k] = p if p.is_absolute() else (cfg.file.parent / p)
            cfg.sources[k] = f"config {cfg.file}"
    for k, var in KEYS.items():
        value, name = env_value(env, var) if var else (None, None)
        if value:
            cfg.values[k] = Path(value)
            cfg.sources[k] = f"env {name}"
    return cfg

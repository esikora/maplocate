"""Data locations: CLI > env > config file > default; package data. Offline."""

import json

import pytest

from maplocate import config, geo
from maplocate.cli import main


def _env(tmp_path, **kw):
    # no MAPLOCATE_* from the developer's shell, and a user config dir that does not exist
    return {"APPDATA": str(tmp_path / "appdata"), "XDG_CONFIG_HOME": str(tmp_path / "xdg"), **kw}


def test_resolution_order(tmp_path, monkeypatch):
    (tmp_path / "repo" / "sub" / "deeper").mkdir(parents=True)
    (tmp_path / "repo" / "maplocate.toml").write_text('cache_dir = "tc"\ntestcases = "ref/cases.toml"\n')
    deeper = tmp_path / "repo" / "sub" / "deeper"

    cfg = config.load_config(cwd=deeper, env=_env(tmp_path))
    assert cfg.file == tmp_path / "repo" / "maplocate.toml"  # found in a parent directory
    assert cfg["cache_dir"] == tmp_path / "repo" / "tc"  # relative to the config file, not the cwd
    assert cfg["testcases"] == tmp_path / "repo" / "ref" / "cases.toml"
    assert cfg.sources["runs_dir"] == "default" and cfg["runs_dir"].name == "runs"
    assert cfg["regions"].name == "de_states_vg250_2026.geojson" and cfg["regions"].is_file()

    cfg = config.load_config(cwd=deeper, env=_env(tmp_path, MAPLOCATE_CACHE=str(tmp_path / "ssd")))
    assert cfg["cache_dir"] == tmp_path / "ssd" and cfg.sources["cache_dir"] == "env MAPLOCATE_CACHE"
    cfg.override("cache_dir", tmp_path / "cli")
    assert cfg["cache_dir"] == tmp_path / "cli" and cfg.sources["cache_dir"] == "command line"
    cfg.override("cache_dir", None)  # option not given: unchanged
    assert cfg["cache_dir"] == tmp_path / "cli"
    cfg = config.load_config(cwd=deeper, env=_env(tmp_path, MAPLOCATE_TESTCASES=str(tmp_path / "private.toml")))
    assert cfg["testcases"] == tmp_path / "private.toml" and cfg.sources["testcases"] == "env MAPLOCATE_TESTCASES"

    other = tmp_path / "elsewhere.toml"
    other.write_text('runs_dir = "r"\n')
    cfg = config.load_config(cwd=deeper, env=_env(tmp_path, MAPLOCATE_CONFIG=str(other)))
    assert cfg.file == other and cfg["runs_dir"] == tmp_path / "r" and cfg.sources["cache_dir"] == "default"

    for var in ("LOCALAPPDATA", "XDG_DATA_HOME"):  # not the developer's own (possibly legacy) data folder
        monkeypatch.setenv(var, str(tmp_path / "localdata"))
    cfg = config.load_config(cwd=tmp_path, env=_env(tmp_path))  # nothing found: per-user defaults
    assert cfg.file is None and cfg["cache_dir"].parts[-2:] == ("maplocate", "tile_cache")

    (tmp_path / "bad.toml").write_text('cache = "x"\n')
    with pytest.raises(ValueError, match="unknown keys"):
        config.load_config(env=_env(tmp_path, MAPLOCATE_CONFIG=str(tmp_path / "bad.toml")))


def test_legacy_names_still_work(tmp_path):
    """The names up to v0.7.0 ('mapmatch'): mapmatch.toml and MAPMATCH_*, each only when the new one is absent."""
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / "mapmatch.toml").write_text('cache_dir = "old"\n')
    cfg = config.load_config(cwd=tmp_path / "repo", env=_env(tmp_path, MAPMATCH_RUNS=str(tmp_path / "r_old")))
    assert cfg.file == tmp_path / "repo" / "mapmatch.toml" and cfg["cache_dir"] == tmp_path / "repo" / "old"
    assert cfg["runs_dir"] == tmp_path / "r_old" and cfg.sources["runs_dir"] == "env MAPMATCH_RUNS"
    (tmp_path / "repo" / "maplocate.toml").write_text('cache_dir = "new"\n')
    env = _env(tmp_path, MAPMATCH_RUNS=str(tmp_path / "r_old"), MAPLOCATE_RUNS=str(tmp_path / "r_new"))
    cfg = config.load_config(cwd=tmp_path / "repo", env=env)
    assert cfg["cache_dir"] == tmp_path / "repo" / "new" and cfg["runs_dir"] == tmp_path / "r_new"
    (tmp_path / "appdata" / "mapmatch").mkdir(parents=True)  # only the legacy per-user folder exists
    assert config._app_dir(tmp_path / "appdata").name == "mapmatch"
    (tmp_path / "appdata" / "maplocate").mkdir()
    assert config._app_dir(tmp_path / "appdata").name == "maplocate"


def test_packaged_regions_load():
    r = geo.Region.from_geojson(config.package_data(config.DEFAULT_REGIONS), "Bayern")
    lon0, lat0, lon1, lat1 = r.bbox
    assert 8.9 < lon0 < 9.0 and 47.2 < lat0 < 47.3 and 13.8 < lon1 < 13.9 and 50.5 < lat1 < 50.6
    assert len(r.geometry.interiors) == 1  # Jungholz (Austria), an exclave inside Bavaria
    path = config.package_data(config.DEFAULT_REGIONS)
    meta = config.region_meta(path)
    assert meta["licence"].startswith("dl-de/by-2-0") and meta["data_status"] == "2026-01-01"
    import hashlib

    assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    names = {f["properties"]["name"] for f in json.loads(path.read_text(encoding="utf-8"))["features"]}
    assert len(names) == 16 and {"Bayern", "Nordrhein-Westfalen", "Baden-Württemberg"} <= names


def test_cli_uses_config(tmp_path, monkeypatch, capsys):
    (tmp_path / "maplocate.toml").write_text('cache_dir = "mycache"\n')
    monkeypatch.chdir(tmp_path)
    for k in ("MAPLOCATE_CACHE", "MAPLOCATE_RUNS", "MAPLOCATE_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    main(["config"])
    out = capsys.readouterr().out
    assert f"cache_dir  = {tmp_path / 'mycache'}" in out and "maplocate.toml" in out
    main(["--cache", str(tmp_path / "x"), "config"])
    assert "(command line)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no test-case file"):
        main(["rank", "mycase", "r.csv"])


def test_status_command(tmp_path, capsys):
    (tmp_path / "tc").mkdir()
    main(["--cache", str(tmp_path / "tc"), "status", "--region", ""])
    out = capsys.readouterr().out
    assert "licence: dl-de/by-2-0" in out and "layer by_dop (aerial, Bayern): bayern_wmts" in out and "edge maps" in out

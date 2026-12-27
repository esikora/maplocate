"""Provider registry: packaged entries, user overrides, TileStore wiring. Offline."""

import pytest

from maplocate.downloader import ProviderPolicy
from maplocate.registry import get_layer, load_registry
from maplocate.tiles import TileStore


def test_packaged_registry_matches_the_old_constants():
    # regression guard: the values that were hard-coded in tiles.py / downloader.py before the registry
    for name in ("by_dop", "by_amtl_karte"):
        lay = get_layer(name)
        assert lay.tile_url(17437, 11371, 15) == f"https://wmtsod7.bayernwolke.de/wmts/{name}/smerc/15/17437/11371"
        assert lay.provider.policy == ProviderPolicy("bayern_wmts")
        assert lay.region == "Bayern" and lay.attribution.startswith("© Datenquellen: Bayerische Vermessungsverwaltung")
    assert TileStore("by_dop").tile_url(1, 2, 15) == "https://wmtsod7.bayernwolke.de/wmts/by_dop/smerc/15/1/2"
    assert TileStore("x", url_template="u/{layer}/{z}/{x}/{y}").tile_url(1, 2, 3) == "u/x/3/1/2"
    with pytest.raises(KeyError, match="known layers: by_amtl_karte, by_dop"):
        get_layer("nope")


def test_credit_names_source_licence_and_changes():
    """The data licence (CC BY 4.0): the layer's attribution, the licence with its link, a change note on derived
    images, once only when the attribution already has one."""
    dop, topo = get_layer("by_dop"), get_layer("by_amtl_karte")
    assert dop.provider.licence == "CC BY 4.0" and dop.provider.licence_url.startswith("https://creativecommons.org/")
    assert dop.credit() == f"{dop.attribution}; CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
    assert dop.credit(changed=True).endswith("; Daten verändert")
    assert topo.credit(changed=True).count("verändert") == 1


def test_render_writes_the_credit_below_the_map(tile_cache, tmp_path, capsys):
    import cv2

    from maplocate.cli import main

    common = ["--cache", str(tile_cache.root), "render", "--lat", str(tile_cache.lat), "--lon", str(tile_cache.lon)]
    main([*common, "--size", "2", "-o", str(tmp_path / "a.png")])
    assert "Map: © Datenquellen: Bayerische Vermessungsverwaltung" in capsys.readouterr().out
    main([*common, "--size", "2", "--no-credit", "-o", str(tmp_path / "b.png")])
    a, b = cv2.imread(str(tmp_path / "a.png")), cv2.imread(str(tmp_path / "b.png"))
    assert b.shape[:2] == (512, 512) and a.shape[1] == 512 and a.shape[0] > 512
    assert (a[512:] < 128).any() and (a[-3:] > 200).all()  # dark text on a white strip


def test_user_file_adds_and_overrides(tmp_path, monkeypatch):
    extra = tmp_path / "providers.toml"
    extra.write_text(
        "[provider.bayern_wmts]\nrate = 1.5\n\n"
        '[provider.nrw]\nurl = "https://example.org/{layer}/EPSG_3857_16/{z}/{x}/{y}"\nzoom_offset = -5\n\n'
        '[layer.nw_dop]\nprovider = "nrw"\nregion = "Nordrhein-Westfalen"\n',
        encoding="utf-8",
    )
    reg = load_registry(extra)
    assert reg.layer("by_dop").provider.policy.rate == 1.5  # one field overridden, the rest kept
    assert reg.layer("by_dop").provider.url.startswith("https://wmtsod7.bayernwolke.de")
    assert reg.layer("nw_dop").tile_url(10, 20, 15) == "https://example.org/nw_dop/EPSG_3857_16/10/10/20"
    monkeypatch.setenv("MAPLOCATE_PROVIDERS", str(extra))
    assert TileStore("nw_dop").downloader.policy.name == "nrw"

    bad = tmp_path / "bad.toml"
    bad.write_text('[layer.q]\nprovider = "missing"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown provider"):
        load_registry(bad)

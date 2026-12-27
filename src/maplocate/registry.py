"""Provider registry: tile providers (URL, zoom mapping, download policy, terms) and layers.

The packaged ``data/providers.toml`` is merged with an optional user file given by ``$MAPLOCATE_PROVIDERS``
(the CLI sets it from the config key ``providers``, so worker processes see it too). The user file can add
providers and layers or override single fields.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import env_value, package_data
from .downloader import ProviderPolicy

ENV_EXTRA = "MAPLOCATE_PROVIDERS"
_POLICY_FIELDS = {f.name for f in dataclasses.fields(ProviderPolicy)} - {"name", "user_agent"}


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    policy: ProviderPolicy
    zoom_offset: int = 0
    capabilities: str = ""
    licence: str = ""
    licence_url: str = ""
    terms: str = ""
    terms_checked: str = ""


@dataclass(frozen=True)
class Layer:
    name: str
    provider: Provider
    region: str | None = None
    kind: str = "aerial"
    description: str = ""
    attribution: str = ""

    def credit(self, changed: bool = False) -> str:
        """The source note for a display of this layer's data: attribution, licence, and a change note for derived
        images (CC BY 4.0 asks for it; the attribution may already contain one)."""
        parts = [self.attribution] if self.attribution else []
        lic = self.provider.licence + (f" ({self.provider.licence_url})" if self.provider.licence_url else "")
        if lic.strip():
            parts.append(lic.strip())
        if changed and "verändert" not in self.attribution:
            parts.append("Daten verändert")
        return "; ".join(parts)

    def tile_url(self, x: int, y: int, zoom: int) -> str:
        return self.provider.url.format(layer=self.name, x=x, y=y, z=zoom + self.provider.zoom_offset)


@dataclass(frozen=True)
class Registry:
    providers: dict[str, Provider]
    layers: dict[str, Layer]
    sources: tuple[str, ...]

    def layer(self, name: str) -> Layer:
        try:
            return self.layers[name]
        except KeyError:
            raise KeyError(f"unknown layer {name!r}; known layers: {', '.join(sorted(self.layers))}") from None

    def describe(self) -> list[str]:
        out = [f"providers: {', '.join(self.sources)}"]
        for p in self.providers.values():
            out.append(f"  {p.name}: {p.url} (rate {p.policy.rate}/s; terms checked {p.terms_checked or '-'})")
        for lay in self.layers.values():
            out.append(f"  layer {lay.name}: {lay.provider.name}, {lay.kind}, region {lay.region or '-'}")
        return out


def _merge(base: dict, extra: dict) -> dict:
    out = {k: dict(v) for k, v in base.items()}
    for k, v in extra.items():
        out.setdefault(k, {}).update(v)
    return out


def build_registry(*tables: tuple[str, dict]) -> Registry:
    raw_p: dict = {}
    raw_l: dict = {}
    for _src, data in tables:
        unknown = set(data) - {"provider", "layer"}
        if unknown:
            raise ValueError(f"{_src}: unknown sections {sorted(unknown)} (expected [provider.*] and [layer.*])")
        raw_p = _merge(raw_p, data.get("provider", {}))
        raw_l = _merge(raw_l, data.get("layer", {}))
    providers = {}
    for name, d in raw_p.items():
        d = dict(d)
        if "url" not in d:
            raise ValueError(f"provider {name!r} has no url")
        policy = ProviderPolicy(name, **{k: d.pop(k) for k in list(d) if k in _POLICY_FIELDS})
        providers[name] = Provider(name=name, policy=policy, **d)
    layers = {}
    for name, d in raw_l.items():
        d = dict(d)
        pname = d.pop("provider", None)
        if pname not in providers:
            raise ValueError(f"layer {name!r}: unknown provider {pname!r}")
        layers[name] = Layer(name=name, provider=providers[pname], **d)
    return Registry(providers, layers, tuple(src for src, _ in tables))


@lru_cache(maxsize=4)
def _load(extra: str | None) -> Registry:
    packaged = package_data("providers.toml")
    tables = [(str(packaged), tomllib.loads(packaged.read_text(encoding="utf-8")))]
    if extra:
        p = Path(extra)
        tables.append((str(p), tomllib.loads(p.read_text(encoding="utf-8"))))
    return build_registry(*tables)


def load_registry(extra: str | Path | None = None) -> Registry:
    """The packaged registry, merged with ``extra`` (default: ``$MAPLOCATE_PROVIDERS``)."""
    if extra is None:
        extra = env_value(os.environ, ENV_EXTRA)[0]
    return _load(str(extra) if extra else None)


def get_layer(name: str) -> Layer:
    return load_registry().layer(name)

"""Search engines: named, versioned matcher presets. The search strategy is a separate,
separately versioned choice (``strategies.py``, §2 there).

An engine composes shared components; it computes nothing itself. Users pick an engine (``--engine``); single
matcher options remain available as expert overrides, which are recorded. Rules (§5 there): names are never reused
for different behaviour, a change that alters results beyond the regression tolerance increments ``version``, old
versions are reproduced from git, at most 3–4 non-deprecated engines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .matchers.spec import MatcherSpec

ANGLES_10 = tuple(float(a) for a in range(0, 360, 10))
SCALES_15PCT = (1.0, 1.15, 1.3, 1.45, 1.6)
# hybrid v6: down to 0.6 in ≈ 15 % steps, for screenshots finer than z15 (round 1: 7 of 15 cases at 0.63-0.82);
# usable only with the calibrated scale normalization of the coarse scores
SCALES_WIDE = (0.6, 0.69, 0.79, 0.9, 1.0, 1.15, 1.3, 1.45, 1.6)
# fragment contrast levels and their gate (gradient p90, min over the search scales)
CONTRAST_LEVELS = (1.0, 1.6, 2.5)
CONTRAST_GATE = 118.0

# CLI option -> matcher parameter (expert overrides); None = not set
OVERRIDE_OPTIONS = {
    "rep": "representation",
    "angles": "angles",
    "scales": "scales",
    "work_scale": "coarse_work_scale",
    "rep_scale": "coarse_rep_scale",
    "fine_work_scale": "fine_work_scale",
    "top_k": "top_k",
    "mirror": "mirror",
}


@dataclass(frozen=True)
class Engine:
    name: str
    version: int
    status: str  # experimental | stable | frozen | deprecated
    since: str  # date of the current status
    purpose: str
    matcher: str  # MatcherSpec.kind
    params: dict[str, Any] = field(default_factory=dict)

    def resolve(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        unknown = set(overrides) - set(self.params)
        if unknown:
            raise ValueError(f"engine {self.name!r} has no parameters {sorted(unknown)}; known: {sorted(self.params)}")
        return {**self.params, **overrides}

    def spec(self, image: str, overrides: dict[str, Any] | None = None) -> MatcherSpec:
        return MatcherSpec(self.matcher, str(image), self.resolve(overrides))

    def record(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """For run.json / settings.json / predictions.json: name, version, fully resolved parameters, overrides."""
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        rec = {
            "name": self.name,
            "version": self.version,
            "status": self.status,
            "matcher": self.matcher,
            "params": self.resolve(overrides),
            "overrides": overrides,
        }
        return json.loads(json.dumps(rec, default=str))  # tuples -> lists, as stored


_C2F = {
    "representation": "edges",
    "angles": ANGLES_10,
    "scales": SCALES_15PCT,
    "coarse_work_scale": 0.125,
    "coarse_rep_scale": 0.5,
    "fine_work_scale": 0.25,
    "top_k": 3,
}

ENGINES: dict[str, Engine] = {
    e.name: e
    for e in (
        Engine(
            "base",
            1,
            "frozen",
            "2026-11-10",
            "the round-0 engine (with the strategy 'scan'): c2f with rect coarse stage (baseline for regressions)",
            "c2f",
            {**_C2F, "coarse": "rect"},
        ),
        Engine(
            "hybrid",
            6,  # v1 (2026-11-10): per-angle peaks, no contrast levels; v2 (2026-11-11): grid refinement only;
            # v3 (2026-11-12): grid + ECC, tile-level validity; v4 (2026-11-12): pixel validity;
            # v5 (2026-11-13): templates rendered once per contrast level (SP-13);
            # v6 (2026-11-30): scales 0.6-1.6, coarse scores calibrated per scale, refined scores
            # below scale 1.0 penalized
            "experimental",
            "2026-11-30",
            "c2f with the circle coarse stage (FFT, max over angles and fragment contrast levels; scales 0.6-1.6, "
            "coarse scores calibrated per scale), grid + ECC refinement scored by the exact NCC (penalized below scale "
            "1.0), pixel-level validity of border tiles; the matcher of every phase-3 strategy",
            "c2f",
            {
                **_C2F,
                "coarse": "circle",
                "contrast_levels": CONTRAST_LEVELS,
                "contrast_gate": CONTRAST_GATE,
                "ecc": True,
                "pixel_validity": True,
                "mirror": False,  # added 2026-11-12, off = v4's results (the strategy 'detailed' turns it on)
                "render_once": True,  # v5
                "scales": SCALES_WIDE,  # v6
                "scale_norm": "calibrated",  # v6: calibration.py
                "small_scale_penalty": 0.2,  # v6: refined score - 0.2 ln(1/scale) below 1.0 (§6.8 there)
            },
        ),
    )
}
DEFAULT_ENGINE = "base"


def get_engine(name: str) -> Engine:
    try:
        return ENGINES[name]
    except KeyError:
        raise KeyError(f"unknown engine {name!r}; known: {', '.join(ENGINES)}") from None

"""Input checks of a fragment before a search: recorded and warned about, never
a refusal.

Measured 2026-11-15 on 125 development cases (§7 there): fragments with little long-line structure are found by
``smart`` mostly anyway (5 of 7 below 0.2), so a low value is a warning that the result may stay ambiguous, not a
prediction; ``auto`` falls back to ``detailed`` by the verdict, not by this check.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

#: long-line density below which the fragment gets a warning
LOW_STRUCTURE = 0.2


def check_fragment(matcher, label: str = "") -> dict:
    """The fragment's measures: long-line density at the search range's render scale (the true scale is unknown),
    the contrast the matcher's gate uses, and whether the structure is low. Logs a warning if it is."""
    import cv2
    import numpy as np

    from .matchers.template import render_scales_of
    from .synthetic import structure

    scales = getattr(getattr(matcher, "coarse", matcher), "scales", None) or [1.3]
    ref = matcher.reference
    rgb = cv2.cvtColor(ref, cv2.COLOR_GRAY2RGB) if ref.ndim == 2 else ref  # the matcher keeps the fragment in gray
    # a wide range (hybrid v6) has two render scales: the one of the scales from 1.0 up, where the threshold was set
    rs = render_scales_of(scales)
    s = round(float(structure(rgb, rs if np.isscalar(rs) else max(rs))), 3)
    out = {
        "structure": s,
        "contrast": round(float(getattr(matcher, "contrast", float("nan"))), 1),
        "low_structure": s < LOW_STRUCTURE,
        "low_structure_below": LOW_STRUCTURE,
    }
    if out["low_structure"]:
        log.warning(
            "%sLittle geometric structure in the fragment (long-line density %.2f < %.2f: forest, field or water?): "
            "the result may stay ambiguous",
            f"[{label}] " if label else "",
            s,
            LOW_STRUCTURE,
        )
    return out

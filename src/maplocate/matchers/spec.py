"""Picklable matcher specification, so matchers can be (re)built inside worker processes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from .base import Matcher


@dataclass(frozen=True)
class MatcherSpec:
    kind: str  # "template" | "c2f"
    reference: str  # image path
    params: dict[str, Any] = field(default_factory=dict)

    def build(self) -> Matcher:
        ref = cv2.imread(str(Path(self.reference)), cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise FileNotFoundError(self.reference)
        if self.kind == "template":
            from .template import RotScaleTemplateMatcher

            return RotScaleTemplateMatcher(ref, **self.params)
        if self.kind == "c2f":
            from .template import CoarseToFineMatcher

            return CoarseToFineMatcher(ref, **self.params)
        raise ValueError(f"Unknown matcher kind {self.kind!r}")

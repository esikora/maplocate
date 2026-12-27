"""Choosing the number of workers by cores and memory (resources.py)."""

import json
import logging

from maplocate import resources
from maplocate.resources import MEMORY_SHARE, WORKER_BASE_MB, plan_workers


def test_default_workers_by_cores_or_by_memory(monkeypatch):
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 8)
    per = WORKER_BASE_MB + 750  # 1000 MB per worker
    roomy = plan_workers(None, 750, available_mb=64000)
    assert (roomy.n, roomy.limit, roomy.cores) == (7, "cores", 7)
    tight = plan_workers(None, 750, available_mb=6000)  # half of 6 GB holds 3 workers of 1 GB
    assert (tight.n, tight.limit, tight.fit) == (int(MEMORY_SHARE * 6000 // per), "memory", 3)
    assert plan_workers(None, 750, available_mb=500).n == 1  # never fewer than one
    monkeypatch.setattr(resources, "available_memory_mb", lambda: None)  # unknown: by cores
    unknown = plan_workers(None, 750)
    assert unknown.n == 7 and unknown.fit is None and unknown.available_mb is None
    json.dumps(tight.record())
    assert "memory" in tight.summary() and "GB" in tight.summary()
    assert tight.summary().endswith("+ no GPU")
    assert tight.summary("Tonga").endswith("+ 1 GPU (Tonga)")


def test_requested_workers_are_kept_with_a_warning_when_they_do_not_fit(caplog):
    with caplog.at_level(logging.WARNING, logger="maplocate.resources"):
        p = plan_workers(4, 750, available_mb=4000)
    assert (p.n, p.limit, p.requested, p.fit) == (4, "requested", 4, 2)
    assert "at most 2 fit" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="maplocate.resources"):
        plan_workers(2, 750, available_mb=4000)
    assert not caplog.text


def test_available_memory_is_known_here():
    mb = resources.available_memory_mb()
    assert mb is None or mb > 100

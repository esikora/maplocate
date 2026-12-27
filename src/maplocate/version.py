"""Tool version and git state for outputs.

The version comes only from git tags ``vX.Y.Z`` (hatch-vcs writes ``_version.py`` at build/install time); it is
never written by hand. Outputs record :func:`tool_info`: the version plus commit and dirty flag read from git at run
time, because the installed version can lag behind uncommitted changes.
"""

from __future__ import annotations

import subprocess
from functools import cache
from pathlib import Path

from . import __version__

PACKAGE_DIR = Path(__file__).resolve().parent


def short_version(version: str = __version__) -> str:
    """``major.minor`` for the User-Agent: 0.2.0 -> 0.2, 0.2.1.dev4+g1a2b3c4 -> 0.2."""
    return ".".join(version.split("+")[0].split(".")[:2])


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


@cache
def source_repo() -> Path | None:
    """The git checkout this package runs from (``<repo>/src/maplocate``), or None for an installed copy."""
    top = _git(["rev-parse", "--show-toplevel"], PACKAGE_DIR)
    if top and (Path(top) / "src" / "maplocate").resolve() == PACKAGE_DIR:
        return Path(top)
    return None


def git_state(repo: str | Path | None = None) -> dict:
    """Commit and dirty flag of the checkout the package runs from (default) or of ``repo``.

    Dirty = uncommitted changes, including new files, in what affects results: the package source and the
    dependency lock (docs and data do not count). Both are None outside a git checkout.
    """
    repo = Path(repo) if repo is not None else source_repo()
    if repo is None:
        return {"commit": None, "dirty": None}
    commit = _git(["rev-parse", "HEAD"], repo)
    status = _git(["status", "--porcelain", "--untracked-files=all", "--", "src", "pyproject.toml", "uv.lock"], repo)
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def tool_info() -> dict:
    """What every output records about the tool: ``{"version", "git_commit", "git_dirty"}``."""
    git = git_state()
    return {"version": __version__, "git_commit": git["commit"], "git_dirty": git["dirty"]}

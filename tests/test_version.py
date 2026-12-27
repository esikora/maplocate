"""Versioning: the version comes from git tags vX.Y.Z via hatch-vcs.

The fast tests run by default. The 'build' tests build sdist and wheel with uv (offline, from the uv cache) and
check that the built version follows the git state; run them with ``uv run pytest -m build`` before tagging, and
in CI on every push.
"""

import importlib.metadata
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from packaging.version import Version

from maplocate import __version__
from maplocate.downloader import ProviderPolicy
from maplocate.version import git_state, short_version, source_repo, tool_info

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def expected_version(dirty: bool | None = None) -> re.Pattern:
    """What hatch-vcs (setuptools-scm, guess-next-dev) must produce for the current checkout.

    Exactly on a tag and clean: the tag (v0.2.0 -> 0.2.0). Otherwise the next patch as a dev release with the
    distance and commit hash, plus the date when tracked files are modified: 0.2.1.dev3+g1a2b3c4d5[.d20261110].
    ``dirty`` None = the actual state of the working tree.
    """
    try:
        desc = _git("describe", "--tags", "--long", "--match", "v[0-9]*")  # v0.2.0-3-g1a2b3c4
    except subprocess.CalledProcessError:
        if os.environ.get("CI"):  # set by GitHub Actions and most CI systems
            pytest.fail("no vX.Y.Z tag reachable from HEAD: CI must check out with full history and tags")
        pytest.skip("no vX.Y.Z tag reachable from HEAD")
    tag, distance, _ = desc.rsplit("-", 2)
    if dirty is None:
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    base = Version(tag[1:])
    if int(distance) == 0 and not dirty:
        return re.compile(re.escape(str(base)))
    head = _git("rev-parse", "HEAD")
    nxt = f"{base.major}.{base.minor}.{base.micro + 1}"
    date = rf"\.d{datetime.now(UTC):%Y%m%d}" if dirty else ""
    return re.compile(rf"{re.escape(nxt)}\.dev{int(distance)}\+g{head[:7]}[0-9a-f]*{date}")


# -- fast ------------------------------------------------------------------------------------------------------------
def test_version_is_valid_and_matches_the_installed_metadata():
    Version(__version__)  # PEP 440
    assert importlib.metadata.version("maplocate") == __version__
    assert __version__ != "0.0.0+unknown", "built without git history; reinstall from the checkout (uv sync)"


def test_installed_version_follows_git():
    if source_repo() is None:
        pytest.skip("not running from a git checkout")
    # uv rebuilds the editable install when commit or tags change ([tool.uv] cache-keys), but not when files are
    # edited, so the installed version may be the clean or the modified form of the current commit
    pats = (expected_version(dirty=False), expected_version(dirty=True))
    assert any(p.fullmatch(__version__) for p in pats), (__version__, [p.pattern for p in pats])


def test_user_agent_carries_major_minor_only():
    assert short_version("0.2.0") == "0.2" and short_version("0.2.1.dev4+g1a2b3c4.d20261110") == "0.2"
    ua = ProviderPolicy("x").user_agent
    assert ua.startswith(f"maplocate/{short_version()} (") and "@" not in ua


def test_tool_info_reads_git_of_the_checkout_not_of_the_working_directory():
    # the conftest guard runs every test in a temp working directory outside the repo
    info = tool_info()
    assert info["version"] == __version__
    if source_repo() is None:
        assert info["git_commit"] is None
        return
    assert info["git_commit"] == _git("rev-parse", "HEAD") and isinstance(info["git_dirty"], bool)
    assert git_state(Path.cwd()) == {"commit": None, "dirty": None}


# -- builds (marker 'build') -----------------------------------------------------------------------------------------
def _uv() -> str:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        pytest.skip("uv not found")
    return uv


def _build(src: Path, out: Path, *args: str) -> None:
    cmd = [_uv(), "build", "--offline", "--out-dir", str(out), *args]
    r = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def _wheel_version(whl: Path) -> tuple[str, str]:
    """(METADATA Version, __version__ in the generated _version.py)."""
    with zipfile.ZipFile(whl) as z:
        meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        version = re.search(r"^Version: (.+)$", z.read(meta).decode(), re.M).group(1).strip()
        code = z.read("maplocate/_version.py").decode()
    return version, re.search(r"__version__ = version = '([^']+)'", code).group(1)


@pytest.mark.build
def test_build_from_the_checkout_carries_the_git_version(tmp_path):
    """sdist from git, then the wheel from the sdist (without git): both must carry the git-derived version."""
    _build(ROOT, tmp_path)
    (sdist,) = tmp_path.glob("*.tar.gz")
    (whl,) = tmp_path.glob("*.whl")
    meta_v, file_v = _wheel_version(whl)
    assert meta_v == file_v
    exp = expected_version()
    assert exp.fullmatch(meta_v), (meta_v, exp.pattern)
    with tarfile.open(sdist) as t:
        names = {n.split("/", 1)[1] for n in t.getnames() if "/" in n}
        pkg = t.extractfile(next(m for m in t.getmembers() if m.name.endswith("/PKG-INFO"))).read().decode()
    assert f"Version: {meta_v}" in pkg
    tops = {n.split("/")[0] for n in names}
    assert tops <= {"src", "tests", "README.md", "LICENSE", "pyproject.toml", "uv.lock", "PKG-INFO", ".gitignore"}, tops
    assert "LICENSE" in tops and "License-Expression: MIT" in pkg
    assert "src/maplocate/data/regions/de_states_vg250_2026.geojson" in names


@pytest.mark.build
def test_build_without_git_history_gets_the_fallback_version(tmp_path):
    src = tmp_path / "src_copy"
    ignore = shutil.ignore_patterns("__pycache__", "_version.py")
    shutil.copytree(ROOT / "src", src / "src", ignore=ignore)
    for f in ("pyproject.toml", "README.md"):
        shutil.copy2(ROOT / f, src / f)
    if subprocess.run(["git", "rev-parse"], cwd=src, capture_output=True).returncode == 0:
        pytest.skip("the temp dir lies inside a git checkout")
    _build(src, tmp_path / "dist", "--wheel")
    (whl,) = (tmp_path / "dist").glob("*.whl")
    assert _wheel_version(whl) == ("0.0.0+unknown", "0.0.0+unknown")

"""Locate an aerial image fragment on WMTS map tiles (Bavarian open-data orthophotos)."""

# The version comes from the git tag (hatch-vcs writes _version.py at build/install time).
try:
    from ._version import __version__
except ImportError:  # running from a source tree that was never built or installed
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("maplocate")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

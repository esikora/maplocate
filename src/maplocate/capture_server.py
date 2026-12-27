"""Local web server for the fragment capture tool (``maplocate capture``).

Serves ``tools/fragment_capture`` over http://127.0.0.1 (map tile servers such as
OpenStreetMap require a Referer, which ``file://`` pages do not send) and offers
``POST /api/register`` for automatic registration of screenshots, and ``GET /api/matcher`` with the scale range the
search covers (the page's scale badge).
"""

from __future__ import annotations

import base64
import functools
import inspect
import json
import logging
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .engines import get_engine
from .matchers.template import CoarseToFineMatcher
from .register import register_fragment
from .tiles import DEFAULT_CACHE_DIR

log = logging.getLogger(__name__)

DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "tools" / "fragment_capture"
MAX_BODY = 40 * 2**20
# the engine whose scale range the capture tool shows: the matcher of every phase-3 strategy (smart, detailed, auto)
CAPTURE_ENGINE = "hybrid"


def matcher_range(engine: str = CAPTURE_ENGINE) -> dict:
    """The scale range (z15 px per fragment px) the engine searches: its coarse scales ``lo``..``hi`` and the
    refinement's reach ``fine`` beyond them. The page's built-in fallback (``MATCHER_SCALES`` in index.html, for
    ``file://``) must equal this; tests/test_capture.py checks it."""
    e = get_engine(engine)
    scales = e.params.get("scales")
    fine = e.params.get("fine_scale_span", inspect.signature(CoarseToFineMatcher).parameters["fine_scale_span"].default)
    return {
        "engine": e.name,
        "version": e.version,
        "lo": round(min(scales), 3),
        "hi": round(max(scales), 3),
        "fine": float(fine),
    }


class _Handler(SimpleHTTPRequestHandler):
    cache_dir = DEFAULT_CACHE_DIR
    lock = threading.Lock()  # one registration at a time (CPU- and disk-bound)

    def log_message(self, fmt: str, *args) -> None:  # route to logging
        log.debug("%s " + fmt, self.address_string(), *args)

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/info"):
            self._json(200, {"server": "maplocate capture", "cache_dir": str(self.cache_dir)})
            return
        if self.path.startswith("/api/matcher"):
            self._json(200, matcher_range())
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/api/register"):
            self._json(404, {"ok": False, "message": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BODY:
                raise ValueError("missing or too large request body")
            req = json.loads(self.rfile.read(length))
            data = req["image"].split(",", 1)[-1]
            img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("cannot decode image")
            mirrored = req.get("mirrored")
            with self.lock:
                reg = register_fragment(
                    img,
                    float(req["lat"]),
                    float(req["lon"]),
                    layer=req.get("layer", "by_dop"),
                    cache_dir=self.cache_dir,
                    scale_hint_z15=req.get("scale_hint_z15"),
                    angle_hint=req.get("angle_hint"),
                    scale_tolerance=float(req.get("scale_tolerance") or 1.36),
                    mirrored=None if mirrored == "both" else bool(mirrored),
                    search_radius_m=float(req.get("search_radius_m", 1500)),
                )
            log.info(
                "register: ok=%s score=%.3f angle=%.1f s=%.3f z%d %.1fs %s",
                reg.ok,
                reg.score,
                reg.angle,
                reg.s,
                reg.zoom,
                reg.elapsed_s,
                reg.message,
            )
            self._json(200, reg.to_dict())
        except Exception as e:  # report to the page instead of dropping the connection
            log.exception("register failed")
            self._json(400, {"ok": False, "message": str(e)})


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    static_dir: Path = DEFAULT_STATIC_DIR,
    cache_dir: str = DEFAULT_CACHE_DIR,
    open_browser: bool = True,
) -> None:
    if not (static_dir / "index.html").exists():
        raise FileNotFoundError(f"{static_dir / 'index.html'} not found (use --static-dir)")
    _Handler.cache_dir = cache_dir
    handler = functools.partial(_Handler, directory=str(static_dir))
    httpd = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/index.html"
    log.info("Fragment capture tool: %s  (Ctrl+C to stop)", url)
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()

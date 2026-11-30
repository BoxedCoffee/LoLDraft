#!/usr/bin/env python3
"""Draft Studio HTTP server: serves the static UI and a small JSON API.

Endpoints
    GET  /                -> static/index.html
    GET  /static/<file>   -> whitelisted UI assets
    GET  /api/boot        -> champion metadata, patches, presets (no statistics)
    POST /api/analyze     -> FastDraftEngine.analyze(...) for a draft
    GET  /healthz         -> "ok"

Everything is same-origin, so no CORS headers are sent. Configure with
STUDIO_HOST (default 127.0.0.1) and PORT (default 8765) environment variables or
the --host/--port flags.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
}
MAX_BODY_BYTES = 16 * 1024

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from engine import FastDraftEngine  # noqa: E402


class StudioHandler(BaseHTTPRequestHandler):
    engine: FastDraftEngine
    boot_json: bytes
    server_version = "DraftStudio/2.0"
    # Socket timeout (seconds) so a stalled client cannot hold a thread forever.
    timeout = 10

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        if os.environ.get("STUDIO_ACCESS_LOG"):
            super().log_message(format, *args)

    def _send(self, status: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            path = "/static/index.html"
        if path == "/healthz":
            self._send(200, b"ok", "text/plain; charset=utf-8")
        elif path == "/api/boot":
            # Not cached: it must always match the app.js served alongside it.
            self._send(200, self.boot_json, "application/json; charset=utf-8")
        elif path.startswith("/static/") and path[len("/static/"):] in STATIC_FILES:
            name = path[len("/static/"):]
            self._send(200, (STATIC_DIR / name).read_bytes(), STATIC_FILES[name])
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/analyze":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(413 if length > MAX_BODY_BYTES else 400, {"error": "invalid request size"})
            return
        try:
            raw = self.rfile.read(length)
        except (TimeoutError, OSError):
            self.close_connection = True
            return
        if len(raw) != length:
            self._send_json(400, {"error": "incomplete request body"})
            return
        try:
            payload = json.loads(raw or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            self._send_json(400, {"error": f"invalid JSON: {type(exc).__name__}"})
            return
        try:
            result = self.engine.analyze(
                blue=payload.get("blue"),
                red=payload.get("red"),
                active_side=str(payload.get("active_side", "blue")),
                active_role=str(payload.get("active_role", "sup")),
                mode=str(payload.get("mode", "")),
                patch=str(payload.get("patch", "")),
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[server] analyze failed: {exc!r}", file=sys.stderr)
            self._send_json(500, {"error": "analysis failed"})
            return
        self._send_json(200, result)


def create_server(host: str = "127.0.0.1", port: int = 8765, engine: FastDraftEngine | None = None) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server. Port 0 picks a free port."""
    engine = engine or FastDraftEngine()
    handler = type("BoundStudioHandler", (StudioHandler,), {
        "engine": engine,
        "boot_json": json.dumps(engine.boot_payload()).encode("utf-8"),
    })
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def start_in_background(host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    server = create_server(host, port)
    threading.Thread(target=server.serve_forever, name="draft-studio", daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the LoL Draft Studio web app.")
    # STUDIO_HOST is namespaced on purpose: some shells (tcsh) and CI runners
    # export a generic HOST set to the machine's hostname.
    parser.add_argument("--host", default=os.environ.get("STUDIO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print("Loading match data and precomputing matchup tables…", flush=True)
    server = create_server(args.host, args.port)
    host, port = server.server_address[:2]
    shown_host = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
    print(f"Ready in {time.perf_counter() - started:.1f}s · {server.RequestHandlerClass.engine.total_matches:,} matches", flush=True)
    print(f"LoL Draft Studio: http://{shown_host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

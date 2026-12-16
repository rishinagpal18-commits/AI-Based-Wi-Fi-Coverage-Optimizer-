"""Standard-library HTTP server for wifi_twin's shared service layer.

Run from the repository root: ``python -m api.server``.
This adapter does not import FastAPI, Pydantic, Uvicorn, or Pillow. The numeric
engine still uses the project's NumPy/SciPy dependencies.
"""
from __future__ import annotations

import json
import logging
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from core.config import configure_logging, load_config, normalize_cors_origins
from services.service import MAX_REQUEST_BYTES, ServiceError, WifiTwinService

_SETTINGS = load_config()
HOST = str(_SETTINGS.get("host", "127.0.0.1"))
PORT = int(_SETTINGS.get("port", 8000))


def _cors_origin_for_request(request_origin: str | None = None) -> str:
    override = os.environ.get("WIFITWIN_CORS_ORIGIN")
    allowed = normalize_cors_origins(override if override is not None else _SETTINGS.get("cors_origin", "*"))
    if "*" in allowed:
        return "*"
    origin = request_origin or ""
    if origin and origin in allowed:
        return origin
    if origin and any(pattern.endswith("*") and origin.startswith(pattern[:-1]) for pattern in allowed):
        return origin
    return allowed[0] if allowed else "*"


class WifiTwinHandler(BaseHTTPRequestHandler):
    server_version = "wifi_twin-stdlib/0.7"

    @property
    def service(self) -> WifiTwinService:
        return self.server.service  # type: ignore[attr-defined,return-value]

    def _send_bytes(self, status: int, payload: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", _cors_origin_for_request(self.headers.get("Origin")))
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", _cors_origin_for_request(self.headers.get("Origin")))
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, *, optional: bool = False) -> Any:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ServiceError(400, "invalid_content_length", "Content-Length must be an integer") from exc
        if length < 0:
            raise ServiceError(400, "invalid_content_length", "Content-Length cannot be negative")
        if length > MAX_REQUEST_BYTES:
            raise ServiceError(413, "request_too_large", f"Request body exceeds {MAX_REQUEST_BYTES} bytes")
        if length == 0:
            if optional:
                return None
            raise ServiceError(400, "empty_body", "Request body must contain a JSON document")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServiceError(400, "invalid_json", "Request body must be valid UTF-8 JSON") from exc

    def _dispatch(self) -> tuple[int, Any]:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        method = self.command.upper()
        if method == "OPTIONS":
            return 204, None
        if method == "GET":
            if path in ("/api/health", "/health"):
                return 200, self.service.health()
            if path == "/api/materials":
                return 200, self.service.materials()
            if path == "/api/presets":
                return 200, self.service.presets()
            if path.startswith("/api/presets/"):
                name = unquote(path.removeprefix("/api/presets/"))
                return 200, self.service.get_preset(name)
            if path == "/api/layouts":
                return 200, self.service.list_layouts()
            if path.startswith("/api/layouts/"):
                layout_id = unquote(path.removeprefix("/api/layouts/"))
                if "/" in layout_id or not layout_id:
                    raise ServiceError(404, "not_found", "No route matches this path")
                return 200, self.service.load_layout(layout_id)
            raise ServiceError(404, "not_found", "No route matches this path")

        if method in ("POST", "PUT", "PATCH"):
            body = self._read_json()
            if path == "/api/predict" and method == "POST":
                return 200, self.service.predict(body)
            if path == "/api/optimize" and method == "POST":
                return 200, self.service.optimize(body)
            if path == "/api/analyze" and method == "POST":
                return 200, self.service.analyze(body)
            if path == "/api/calibrate" and method == "POST":
                return 200, self.service.calibrate(body)
            if path == "/api/layouts" and method == "POST":
                return 201, self.service.save_layout(body, create_only=True)
            if path.startswith("/api/layouts/") and method in ("PUT", "PATCH"):
                layout_id = unquote(path.removeprefix("/api/layouts/"))
                if "/" in layout_id or not layout_id:
                    raise ServiceError(404, "not_found", "No route matches this path")
                # PUT creates or replaces at a caller-chosen stable resource ID.
                return 200, self.service.save_layout(body, layout_id=layout_id, create_only=False)
            raise ServiceError(404, "not_found", "No route matches this path")

        if method == "DELETE" and path.startswith("/api/layouts/"):
            layout_id = unquote(path.removeprefix("/api/layouts/"))
            if "/" in layout_id or not layout_id:
                raise ServiceError(404, "not_found", "No route matches this path")
            return 200, self.service.delete_layout(layout_id)
        raise ServiceError(404, "not_found", "No route matches this path")

    def _handle(self) -> None:
        started = time.perf_counter()
        status = 500
        path = urlparse(self.path).path
        try:
            parsed = urlparse(self.path)
            if self.command.upper() == "POST" and parsed.path.rstrip("/") == "/api/site-report":
                request_body = self._read_json()
                report = self.service.site_report(request_body)
                status = 200
                self._send_bytes(status, report, "application/pdf", "wifi_site_report.pdf")
                return
            status, payload = self._dispatch()
            if status == 204:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", _cors_origin_for_request(self.headers.get("Origin")))
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
                self.end_headers()
            else:
                self._send_json(status, payload)
        except ServiceError as exc:
            status = exc.status_code
            self._send_json(status, exc.to_dict())
        except (ValueError, TypeError) as exc:
            status = 422
            self._send_json(status, {"error": "invalid_request", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - API boundary must return JSON errors
            logging.exception("Unhandled API failure on %s", path)
            status = 500
            self._send_json(status, {"error": "internal_error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logging.info("request method=%s path=%s status=%s elapsed_ms=%.3f", self.command, path, status, elapsed_ms)

    def _handle_optimize_stream(self) -> None:
        started = time.perf_counter()
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except ServiceError as exc:
            self._send_json(exc.status_code, exc.to_dict())
            logging.info("request method=POST path=%s status=%s elapsed_ms=%.3f", path, exc.status_code, (time.perf_counter()-started)*1000)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", _cors_origin_for_request(self.headers.get("Origin")))
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
        self.end_headers()
        status = 200
        def emit(event: str, payload: Any) -> None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
            self.wfile.flush()
        try:
            result = self.service.optimize(body, progress=lambda item: emit("progress", item))
            emit("result", result)
        except ServiceError as exc:
            status = exc.status_code
            emit("error", exc.to_dict())
        except Exception as exc:  # noqa: BLE001 - stream errors remain machine-readable
            logging.exception("Optimization stream failed")
            status = 500
            emit("error", {"error": "optimizer_failed", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            logging.info("request method=POST path=%s status=%s elapsed_ms=%.3f", path, status, (time.perf_counter()-started)*1000)

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path.rstrip("/") == "/api/optimize/stream":
            self._handle_optimize_stream()
        else:
            self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle()

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._handle()

    def log_message(self, fmt: str, *args: Any) -> None:
        logging.info("http %s", fmt % args)


def make_server(host: str = HOST, port: int = PORT, service: WifiTwinService | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), WifiTwinHandler)
    server.daemon_threads = True
    server.service = service or WifiTwinService()  # type: ignore[attr-defined]
    return server


def main() -> None:
    configure_logging(_SETTINGS)
    server = make_server()
    logging.info("wifi_twin stdlib API listening at http://%s:%s", HOST, PORT)
    logging.info("Routes: /api/health, /api/predict, /api/optimize, /api/optimize/stream, /api/analyze, /api/calibrate, /api/site-report, /api/materials, /api/presets, /api/layouts CRUD")
    logging.info("Offline physics fallback enabled; NumPy/SciPy are required for the RF engine.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Stopping wifi_twin API")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

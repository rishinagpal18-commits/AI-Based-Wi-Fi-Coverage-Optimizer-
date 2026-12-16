"""FastAPI adapter over the same framework-free services used by api.server."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
import json
import queue
import threading
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.config import configure_logging, load_config, normalize_cors_origins
from services.service import MAX_REQUEST_BYTES, ServiceError, WifiTwinService


class PredictRequest(BaseModel):
    layout: dict[str, Any] | None = None
    layout_id: str | None = None
    routers: list[dict[str, Any]] | None = None
    engine: Literal["physics", "ai"] = "physics"
    cell_size_m: float = Field(default=0.25, ge=0.05, le=2.0)
    include_png: bool = False
    model_path: str | None = None

    @model_validator(mode="after")
    def require_layout_source(self) -> "PredictRequest":
        if self.layout is None and not self.layout_id:
            raise ValueError("provide either layout or layout_id")
        return self


class OptimizeRequest(BaseModel):
    layout: dict[str, Any] | None = None
    layout_id: str | None = None
    routers: list[dict[str, Any]] | None = None
    router_count: int | None = Field(default=None, ge=1, le=16)
    N: int | None = Field(default=None, ge=1, le=16)
    find_minimum: bool = False
    max_router_count: int = Field(default=6, ge=1, le=16)
    target_coverage_pct: float = Field(default=95.0, gt=0, le=100)
    allowed_zones: list[dict[str, Any]] | None = None
    min_wall_distance_m: float = Field(default=0.30, ge=0, le=5)
    objective_preset: Literal["max_coverage", "balanced", "min_cost"] = "balanced"
    time_budget_s: float = Field(default=10.0, ge=0.1, le=120)
    seed: int = 20261010
    physics_cell_size_m: float = Field(default=0.5, ge=0.1, le=2.0)

    @model_validator(mode="after")
    def require_layout_source(self) -> "OptimizeRequest":
        if self.layout is None and not self.layout_id:
            raise ValueError("provide either layout or layout_id")
        return self


class LayoutRequest(BaseModel):
    """Typed outer envelope for a layout v1 document; service performs full validation."""
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    units: Literal["m"] = "m"
    walls: list[dict[str, Any]]
    routers: list[dict[str, Any]]
    layout_id: str | None = None
    name: str | None = None
    room_labels: list[dict[str, Any]] | None = None
    background_image: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class RequestSizeLimitMiddleware:
    """ASGI request-size guard that buffers no more than MAX_REQUEST_BYTES."""
    def __init__(self, app, max_bytes: int = MAX_REQUEST_BYTES):
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        raw_length = headers.get(b"content-length")
        if raw_length:
            try:
                length = int(raw_length)
            except ValueError:
                await self._reject(send, 400, {"error": "invalid_content_length", "message": "Content-Length must be an integer"})
                return
            if length > self.max_bytes:
                await self._reject(send, 413, {"error": "request_too_large", "message": f"Request body exceeds {self.max_bytes} bytes"})
                return
        chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                await self._reject(send, 413, {"error": "request_too_large", "message": f"Request body exceeds {self.max_bytes} bytes"})
                return
            chunks.append(chunk)
            more = message.get("more_body", False)
        body = b"".join(chunks)
        sent = False

        async def replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            # Do not synthesize a disconnect after the buffered request body.
            # BaseHTTPMiddleware uses receive() to detect client disconnects;
            # a fake disconnect here prematurely cancels StreamingResponse/SSE.
            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(send, status: int, payload: dict[str, Any]):
        import json
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})


_SETTINGS = load_config()
configure_logging(_SETTINGS)
service = WifiTwinService()
app = FastAPI(title="wifi_twin API", version="0.12.0",
              description="Indoor Wi-Fi layout prediction, network analysis, material/preset lookup, and saved-layout CRUD.",
              docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")
env_cors = os.environ.get("WIFITWIN_CORS_ORIGIN")
allowed_origins = normalize_cors_origins(env_cors if env_cors is not None else _SETTINGS.get("cors_origin", "*"))
app.add_middleware(RequestSizeLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)
app.add_middleware(CORSMiddleware,
                   allow_origins=allowed_origins,
                   allow_credentials=False, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["Content-Type", "Authorization"])


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        logging.info("request method=%s path=%s status=%s elapsed_ms=%.3f", request.method, request.url.path, status, (time.perf_counter()-started)*1000)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    details = [{"loc": list(item.get("loc", ())), "msg": item.get("msg", "Invalid value"), "type": item.get("type", "value_error")}
               for item in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "request_validation_error", "message": "Request fields failed validation", "details": details})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    code = "not_found" if exc.status_code == 404 else "http_error"
    message = str(exc.detail) if exc.detail is not None else "HTTP request failed"
    return JSONResponse(status_code=exc.status_code, content={"error": code, "message": message})


@app.post("/api/site-report", tags=["reports"], response_class=Response)
def site_report(payload: dict[str, Any]):
    """Generate a PDF site report; all computation is local and offline."""
    try:
        pdf_data = service.site_report(payload)
        return Response(content=pdf_data, media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="wifi_site_report.pdf"', "Cache-Control": "no-store"})
    except ServiceError:
        raise
    except Exception as exc:
        logging.exception("Site report generation failed")
        raise HTTPException(status_code=500, detail=f"Site report generation failed: {type(exc).__name__}: {exc}") from exc


@app.get("/api/health", tags=["system"])
def health():
    return service.health()


@app.get("/api/materials", tags=["catalog"])
def materials():
    return service.materials()


@app.get("/api/presets", tags=["catalog"])
def presets():
    return service.presets()


@app.get("/api/presets/{name}", tags=["catalog"])
def preset(name: str):
    return service.get_preset(name)


@app.post("/api/predict", tags=["prediction"])
def predict(payload: PredictRequest):
    return service.predict(payload.model_dump(exclude_none=True))


@app.post("/api/optimize", tags=["optimization"])
def optimize(payload: OptimizeRequest):
    return service.optimize(payload.model_dump(exclude_none=True))


@app.post("/api/optimize/stream", tags=["optimization"])
def optimize_stream(payload: OptimizeRequest):
    data = payload.model_dump(exclude_none=True)
    events: queue.Queue = queue.Queue()
    sentinel = object()
    def progress(event: dict[str, Any]) -> None:
        events.put(("progress", event))
    def worker() -> None:
        try:
            events.put(("result", service.optimize(data, progress=progress)))
        except ServiceError as exc:
            events.put(("error", exc.to_dict()))
        except Exception as exc:  # noqa: BLE001
            logging.exception("Optimization stream failed")
            events.put(("error", {"error": "optimizer_failed", "message": f"{type(exc).__name__}: {exc}"}))
        finally:
            events.put(sentinel)
    def body_iterator():
        thread = threading.Thread(target=worker, name="wifi-twin-optimizer", daemon=True)
        thread.start()
        while True:
            item = events.get()
            if item is sentinel:
                break
            event_name, data_item = item
            yield f"event: {event_name}\ndata: {json.dumps(data_item, separators=(',', ':'), allow_nan=False)}\n\n"
    return StreamingResponse(body_iterator(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


@app.post("/api/analyze", tags=["prediction"])
def analyze(payload: PredictRequest):
    return service.analyze(payload.model_dump(exclude_none=True))


@app.get("/api/layouts", tags=["layouts"])
def list_layouts():
    return service.list_layouts()


@app.post("/api/layouts", status_code=201, tags=["layouts"])
def create_layout(payload: LayoutRequest):
    return service.save_layout(payload.model_dump(exclude_none=True), create_only=True)


@app.get("/api/layouts/{layout_id}", tags=["layouts"])
def get_layout(layout_id: str):
    return service.load_layout(layout_id)


@app.put("/api/layouts/{layout_id}", tags=["layouts"])
def replace_layout(layout_id: str, payload: LayoutRequest):
    return service.save_layout(payload.model_dump(exclude_none=True), layout_id=layout_id, create_only=False)


@app.patch("/api/layouts/{layout_id}", tags=["layouts"])
def patch_layout(layout_id: str, payload: LayoutRequest):
    # Layouts are normalized whole documents in v1; PATCH currently replaces the
    # document just like PUT, avoiding ambiguous partial nested wall updates.
    return service.save_layout(payload.model_dump(exclude_none=True), layout_id=layout_id, create_only=False)


@app.delete("/api/layouts/{layout_id}", tags=["layouts"])
def delete_layout(layout_id: str):
    return service.delete_layout(layout_id)


def main() -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("FastAPI mode needs optional dependencies: pip install -r requirements-api.txt") from exc
    uvicorn.run("api.fastapi_app:app", host=os.environ.get("WIFITWIN_HOST", "127.0.0.1"),
                port=int(os.environ.get("WIFITWIN_PORT", "8000")), reload=False)


if __name__ == "__main__":
    main()

@app.post("/api/calibrate", tags=["calibration"])
def calibrate(payload: dict):
    return service.calibrate(payload)

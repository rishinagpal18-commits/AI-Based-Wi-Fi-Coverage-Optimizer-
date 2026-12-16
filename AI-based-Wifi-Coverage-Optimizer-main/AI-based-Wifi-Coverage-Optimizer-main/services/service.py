"""Framework-free wifi_twin application service layer.

HTTP adapters should only parse requests, apply transport limits, call this
service, and serialize the returned Python data. Core prediction dependencies
remain NumPy/SciPy; FastAPI is deliberately not imported here.
"""
from __future__ import annotations

import dataclasses

import base64
import copy
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from core.config import load_config
from core.layout import Layout
from core.network import analyze_network
from core.presets import PRESET_NAMES, load_preset
from core.propagation import predict_multi_router
from core.validation import load_material_library, validate_layout

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUTS_DIR = ROOT / "data" / "layouts"
MAX_GRID_CELLS = int(load_config().get("max_grid_cells", 1_000_000))
MAX_REQUEST_BYTES = 10 * 1024 * 1024
LAYOUT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def _with_fields(obj: Any, **changes: Any) -> Any:
    """Return ``obj`` with fields changed; copies frozen dataclasses, edits namespaces."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **changes)
    for key, value in changes.items():
        setattr(obj, key, value)
    return obj


class ServiceError(Exception):
    """HTTP-adapter-independent error with a stable status and response code."""

    def __init__(self, status_code: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.details is not None:
            result["details"] = self.details
        return result


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _layout_id(value: Any) -> str:
    if not isinstance(value, str) or not LAYOUT_ID_RE.fullmatch(value):
        raise ServiceError(422, "invalid_layout_id", "layout_id must contain 1-80 letters, digits, underscores or hyphens and start with a letter or digit")
    return value


def encode_grid(array: np.ndarray, dtype: str = "float16") -> dict[str, Any]:
    """Serialize a grid as a compact, row-major base64 binary array.

    A typed binary representation avoids thousands of JSON number tokens. The
    returned metadata is sufficient to decode the array with NumPy.
    """
    if dtype == "float16":
        wire = np.asarray(array, dtype="<f2", order="C")
    elif dtype == "uint8":
        wire = np.asarray(array, dtype=np.uint8, order="C")
    elif dtype == "int16":
        wire = np.asarray(array, dtype="<i2", order="C")
    else:
        raise ValueError(f"Unsupported wire grid dtype {dtype!r}")
    return {
        "shape": list(wire.shape),
        "dtype": dtype,
        "order": "C",
        "encoding": "base64",
        "data": base64.b64encode(wire.tobytes(order="C")).decode("ascii"),
    }


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _colorize_rssi_png(rssi_dbm: np.ndarray, *, vmin: float = -95.0, vmax: float = -35.0) -> bytes:
    """Build a small RGB PNG using only Python stdlib + NumPy.

    This is intentionally a simple blue-cyan-yellow-red heatmap; no imaging
    package is required by the fallback server.
    """
    values = np.asarray(rssi_dbm, dtype=np.float32)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("PNG heatmap requires a non-empty 2D grid")
    scaled = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    # Piecewise stops: dark blue -> cyan -> yellow -> red.
    stops = np.asarray([0.0, 0.34, 0.67, 1.0], dtype=np.float32)
    palette = np.asarray([[15, 25, 130], [0, 220, 235], [255, 235, 40], [220, 20, 30]], dtype=np.float32)
    flat = scaled.ravel()
    rgb = np.empty((flat.size, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[:, channel] = np.interp(flat, stops, palette[:, channel]).astype(np.uint8)
    rgb = rgb.reshape(values.shape[0], values.shape[1], 3)
    height, width = values.shape
    scanlines = b"".join(b"\x00" + rgb[row].tobytes(order="C") for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header)
            + _png_chunk(b"IDAT", zlib.compress(scanlines, level=6)) + _png_chunk(b"IEND", b""))


class WifiTwinService:
    """Main use-case layer shared by FastAPI and the standard-library server."""

    def __init__(self, *, layouts_dir: str | Path | None = None, cache_size: int = 16,
                 model_path: str | Path | None = None):
        from core.config import load_config
        settings = load_config()
        self.layouts_dir = Path(layouts_dir or os.environ.get("WIFITWIN_LAYOUTS_DIR", DEFAULT_LAYOUTS_DIR)).resolve()
        self.cache_size = max(0, int(settings.get("cache_size", cache_size))) if cache_size == 16 else max(0, int(cache_size))
        configured_model = model_path if model_path is not None else settings.get("model_path")
        candidate_model = Path(configured_model) if configured_model else None
        if candidate_model is not None and not candidate_model.is_absolute():
            candidate_model = ROOT / candidate_model
        # Respect an explicit caller path (including a missing path, which will
        # yield useful fallback diagnostics). An absent default path leaves the
        # inference adapter free to search its fast/full candidates.
        if model_path is not None:
            self.model_path = str(candidate_model) if candidate_model is not None else None
        else:
            self.model_path = str(candidate_model) if candidate_model is not None and candidate_model.is_file() else None
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._storage_lock = threading.RLock()
        # Every successful saved-layout mutation changes this generation. Cache
        # keys include it so an in-flight prediction from an older layout can
        # never satisfy a request made after the layout changes.
        self._layout_revision = 0

    def validate(self, value: Any) -> dict[str, Any]:
        errors = validate_layout(value)
        if errors:
            raise ServiceError(422, "invalid_layout", "Layout validation failed", errors)
        try:
            layout = Layout.from_dict(value)
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(422, "invalid_layout", str(exc)) from exc
        return {"valid": True, "layout": layout.to_dict(), "layout_id": layout.layout_id}

    def materials(self) -> dict[str, Any]:
        return load_material_library()

    def presets(self) -> dict[str, Any]:
        items = []
        for name in PRESET_NAMES:
            layout = load_preset(name)
            items.append({"name": name, "layout_id": layout.layout_id,
                          "label": layout.name or name, "wall_count": len(layout.walls),
                          "router_count": len(layout.routers)})
        return {"presets": items}

    def get_preset(self, name: str) -> dict[str, Any]:
        if name not in PRESET_NAMES:
            raise ServiceError(404, "preset_not_found", f"Unknown preset {name!r}", {"available": list(PRESET_NAMES)})
        return load_preset(name).to_dict()

    def _layout_path(self, layout_id: str) -> Path:
        safe_id = _layout_id(layout_id)
        return self.layouts_dir / f"{safe_id}.json"

    def list_layouts(self) -> dict[str, Any]:
        self.layouts_dir.mkdir(parents=True, exist_ok=True)
        records = []
        with self._storage_lock:
            paths = sorted(self.layouts_dir.glob("*.json"))
            for path in paths:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    errors = validate_layout(payload)
                    if errors:
                        continue
                    layout = Layout.from_dict(payload)
                    records.append({"layout_id": layout.layout_id or path.stem,
                                    "name": layout.name or path.stem,
                                    "wall_count": len(layout.walls), "router_count": len(layout.routers)})
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
        return {"layouts": records, "count": len(records)}

    def load_layout(self, layout_id: str) -> dict[str, Any]:
        path = self._layout_path(layout_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ServiceError(404, "layout_not_found", f"Layout {layout_id!r} was not found") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ServiceError(500, "layout_storage_error", f"Could not load stored layout {layout_id!r}: {exc}") from exc
        errors = validate_layout(payload)
        if errors:
            raise ServiceError(500, "stored_layout_invalid", "Stored layout failed validation", errors)
        if payload.get("layout_id") != layout_id:
            raise ServiceError(500, "stored_layout_id_mismatch", "Stored layout ID does not match its filename")
        return payload

    def save_layout(self, payload: Any, *, layout_id: str | None = None, create_only: bool = False) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ServiceError(422, "invalid_layout", "Layout body must be a JSON object")
        candidate = copy.deepcopy(payload)
        chosen_id = layout_id or candidate.get("layout_id")
        if chosen_id is None:
            # Local service accepts an id-less layout as a new resource.
            import uuid
            chosen_id = f"layout-{uuid.uuid4().hex[:16]}"
        chosen_id = _layout_id(chosen_id)
        candidate["layout_id"] = chosen_id
        errors = validate_layout(candidate)
        if errors:
            raise ServiceError(422, "invalid_layout", "Layout validation failed", errors)
        try:
            canonical = Layout.from_dict(candidate).to_dict()
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(422, "invalid_layout", str(exc)) from exc
        path = self._layout_path(chosen_id)
        self.layouts_dir.mkdir(parents=True, exist_ok=True)
        with self._storage_lock:
            if create_only and path.exists():
                raise ServiceError(409, "layout_exists", f"Layout {chosen_id!r} already exists")
            temp = path.with_suffix(".json.tmp")
            try:
                temp.write_text(json.dumps(canonical, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                temp.replace(path)
                # Predictions by saved layout_id must reflect changed content.
                self._layout_revision += 1
                with self._cache_lock:
                    self._cache.clear()
            except OSError as exc:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise ServiceError(500, "layout_storage_error", f"Could not save layout: {exc}") from exc
        return canonical

    def delete_layout(self, layout_id: str) -> dict[str, Any]:
        path = self._layout_path(layout_id)
        with self._storage_lock:
            try:
                path.unlink()
            except FileNotFoundError as exc:
                raise ServiceError(404, "layout_not_found", f"Layout {layout_id!r} was not found") from exc
            except OSError as exc:
                raise ServiceError(500, "layout_storage_error", f"Could not delete layout: {exc}") from exc
            self._layout_revision += 1
            with self._cache_lock:
                self._cache.clear()
        return {"deleted": True, "layout_id": layout_id}

    def _resolve_prediction_layout(self, request: Mapping[str, Any]) -> Layout:
        value = request.get("layout")
        layout_id = request.get("layout_id")
        if value is None and layout_id:
            value = self.load_layout(str(layout_id))
        if value is None:
            raise ServiceError(422, "missing_layout", "Provide either a layout object or layout_id")
        if not isinstance(value, dict):
            raise ServiceError(422, "invalid_layout", "layout must be a JSON object")
        candidate = copy.deepcopy(value)
        routers_override = request.get("routers")
        if routers_override is not None:
            if not isinstance(routers_override, list) or not routers_override:
                raise ServiceError(422, "invalid_routers", "routers override must be a non-empty array")
            candidate["routers"] = copy.deepcopy(routers_override)
        errors = validate_layout(candidate)
        if errors:
            raise ServiceError(422, "invalid_layout", "Layout validation failed", errors)
        try:
            layout = Layout.from_dict(candidate)
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(422, "invalid_layout", str(exc)) from exc
        router_ids = [router.id for router in layout.routers]
        if len(set(router_ids)) != len(router_ids):
            raise ServiceError(422, "invalid_routers", "Router IDs must be unique")
        return layout

    def predict(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise ServiceError(422, "invalid_request", "Prediction request must be a JSON object")
        engine = request.get("engine", "physics")
        if engine not in ("physics", "ai"):
            raise ServiceError(422, "invalid_engine", "engine must be 'physics' or 'ai'")
        cell = request.get("cell_size_m", 0.25)
        if isinstance(cell, bool) or not isinstance(cell, (int, float)) or not math.isfinite(float(cell)) or not (0.05 <= float(cell) <= 2.0):
            raise ServiceError(422, "invalid_cell_size", "cell_size_m must be finite and between 0.05 and 2 metres")
        include_png = request.get("include_png", False)
        if not isinstance(include_png, bool):
            raise ServiceError(422, "invalid_include_png", "include_png must be a boolean")

        # Cache canonical request semantics. Output-only flags participate in the
        # key so responses never silently omit a requested PNG. A storage revision
        # additionally prevents stale in-flight calculations from being reused.
        cache_lookup_started = time.perf_counter()
        try:
            with self._storage_lock:
                layout_revision = self._layout_revision
            cache_payload = {
                "request": dict(request),
                "layout_revision": layout_revision,
            }
            cache_key = hashlib.sha256(_stable_json(cache_payload).encode("utf-8")).hexdigest()
        except (TypeError, ValueError) as exc:
            raise ServiceError(422, "invalid_request", f"Request contains non-JSON values: {exc}") from exc
        if self.cache_size:
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    response = copy.deepcopy(cached)
                    response["cache"] = "hit"
                    response["elapsed_ms"] = round((time.perf_counter() - cache_lookup_started) * 1000.0, 3)
                    return response

        started = time.perf_counter()
        layout = self._resolve_prediction_layout(request)
        layout_metadata = layout.to_dict().get("metadata") or {}
        calibration = layout_metadata.get("calibration") or {}
        calibration_parameters = (
            calibration.get("parameters", {})
            if isinstance(calibration, dict) else {}
        )
        if not isinstance(calibration_parameters, dict):
            raise ServiceError(422, "calibration_parameters_invalid",
                               "Stored calibration parameters must be an object")
        # Global calibration parameters are integrated into the physics model.
        # They are intentionally not forced onto ONNX inference, whose learned
        # baseline requires its own separately validated calibration procedure.
        try:
            clutter_exponent = float(calibration_parameters.get("path_loss_exponent", 2.0))
            material_loss_scale = float(calibration_parameters.get("material_loss_scale", 1.0))
            tx_offset_db = float(calibration_parameters.get("tx_offset_db", 0.0))
        except (TypeError, ValueError) as exc:
            raise ServiceError(422, "calibration_parameters_invalid",
                               "Stored calibration parameters must be numeric") from exc
        if (not all(math.isfinite(v) for v in (clutter_exponent, material_loss_scale, tx_offset_db))
                or not 1.2 <= clutter_exponent <= 5.0
                or not 0.0 <= material_loss_scale <= 4.0
                or not -20.0 <= tx_offset_db <= 20.0):
            raise ServiceError(
                422, "calibration_parameters_invalid",
                "Stored calibration parameters are outside their supported bounds",
                {"path_loss_exponent": [1.2, 5.0],
                 "material_loss_scale": [0.0, 4.0],
                 "tx_offset_db": [-20.0, 20.0]},
            )
        if engine == "physics":
            xs = [coord for wall in layout.walls for coord in (wall.start.x, wall.end.x)] + [r.x for r in layout.routers]
            ys = [coord for wall in layout.walls for coord in (wall.start.y, wall.end.y)] + [r.y for r in layout.routers]
            projected_cols = max(1, int(math.ceil((max(xs) - min(xs) + 0.5) / float(cell))))
            projected_rows = max(1, int(math.ceil((max(ys) - min(ys) + 0.5) / float(cell))))
            if projected_rows * projected_cols > MAX_GRID_CELLS:
                raise ServiceError(413, "grid_too_large", f"Requested prediction grid would exceed {MAX_GRID_CELLS:,} cells")
        used_methods: dict[str, str] = {}
        fallback_reasons: list[str] = []
        if engine == "physics":
            propagation = predict_multi_router(
                layout,
                cell_size_m=float(cell),
                shadow_sigma_db=0.0,
                clutter_exponent=clutter_exponent,
                material_loss_scale=material_loss_scale,
                tx_offset_db=tx_offset_db,
            )
            used_methods = {router.id: "physics" for router in layout.routers}
        else:
            # The U-Net has a fixed trained canvas size. ml.inference selects a
            # compatible model resolution and uses the physics fallback if no
            # compatible ONNX model/runtime exists.
            from ml.inference import predict_rssi
            inferred = {}
            failures: list[str] = []
            for router in layout.routers:
                try:
                    result = predict_rssi(layout, router, model_path=request.get("model_path") or self.model_path,
                                          allow_physics_fallback=True)
                except Exception as exc:
                    raise ServiceError(500, "ai_inference_failed", f"AI inference and fallback failed: {type(exc).__name__}: {exc}") from exc
                inferred[router.id] = result
                used_methods[router.id] = result.method
                if result.fallback_reason:
                    failures.append(f"{router.id}: {result.fallback_reason}")
            first = next(iter(inferred.values()))
            expected_shape = first.rssi_dbm.shape
            if any(item.rssi_dbm.shape != expected_shape for item in inferred.values()):
                raise ServiceError(500, "ai_grid_mismatch", "AI results for routers did not align to a common grid")
            if any(item.cell_size_m != first.cell_size_m or not np.array_equal(item.x_coords_m, first.x_coords_m)
                   or not np.array_equal(item.y_coords_m, first.y_coords_m) for item in inferred.values()):
                raise ServiceError(500, "ai_grid_mismatch", "AI coordinate grids for routers did not match")
            stacked = np.stack([inferred[router.id].rssi_dbm for router in layout.routers], axis=0).astype(np.float32)
            best_idx = np.argmax(stacked, axis=0).astype(np.int16)
            strongest = np.max(stacked, axis=0).astype(np.float32)
            origin_x = float(first.x_coords_m[0] - first.cell_size_m / 2.0)
            origin_y = float(first.y_coords_m[0] - first.cell_size_m / 2.0)
            per_router = {
                router.id: SimpleNamespace(rssi_dbm=inferred[router.id].rssi_dbm,
                                           x_coords_m=inferred[router.id].x_coords_m,
                                           y_coords_m=inferred[router.id].y_coords_m)
                for router in layout.routers
            }
            propagation = SimpleNamespace(per_router=per_router, strongest_rssi_dbm=strongest,
                                          best_router_index=best_idx, router_ids=tuple(r.id for r in layout.routers),
                                          cell_size_m=float(first.cell_size_m), origin_x_m=origin_x, origin_y_m=origin_y)
            fallback_reasons = failures
        # If this layout carries survey calibration, apply its saved spatial
        # residual model to each router map before network analysis. Uncertainty
        # is heuristic (not a calibrated probability) and is returned separately.
        residual_model = calibration.get("residual_kriging") if isinstance(calibration, dict) else None
        confidence_db = None
        # Residuals were fitted against the calibrated physics baseline. Applying
        # them to an unrelated AI model would be mathematically inconsistent.
        if engine == "physics" and residual_model:
            try:
                from core.calibration import predict_saved_residual
                xx = next(iter(propagation.per_router.values())).x_coords_m
                yy = next(iter(propagation.per_router.values())).y_coords_m
                correction, confidence_db = predict_saved_residual(residual_model, xx, yy)
                # Physics results are frozen dataclasses, so build corrected
                # copies instead of assigning in place (assignment raised
                # FrozenInstanceError and broke every prediction/PDF report
                # for a calibrated layout).
                corrected_layers = {
                    router_id: _with_fields(layer, rssi_dbm=np.asarray(layer.rssi_dbm, dtype=np.float32)
                                            + correction.astype(np.float32))
                    for router_id, layer in propagation.per_router.items()
                }
                stacked_corrected = np.stack([corrected_layers[rid].rssi_dbm for rid in propagation.router_ids], axis=0)
                propagation = _with_fields(propagation, per_router=corrected_layers,
                                           strongest_rssi_dbm=np.max(stacked_corrected, axis=0).astype(np.float32),
                                           best_router_index=np.argmax(stacked_corrected, axis=0).astype(np.int16))
            except (ValueError, np.linalg.LinAlgError, KeyError) as exc:
                raise ServiceError(500, "calibration_model_invalid", f"Could not apply saved residual correction: {exc}") from exc

        if propagation.strongest_rssi_dbm.size > MAX_GRID_CELLS:
            raise ServiceError(413, "grid_too_large", f"Prediction grid exceeds {MAX_GRID_CELLS:,} cells")

        network = analyze_network(layout, propagation, cell_size_m=float(propagation.cell_size_m))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        layers: dict[str, Any] = {
            "best_server_rssi_dbm": encode_grid(network.best_server_rssi_dbm),
            "per_router_rssi_dbm": encode_grid(network.per_router_rssi_dbm),
            "sinr_db": encode_grid(network.sinr_db),
            "throughput_mbps": encode_grid(network.throughput_mbps),
            "interference_dbm": encode_grid(network.interference_dbm),
            "roaming_overlap": encode_grid(network.roaming_overlap_map, "uint8"),
            "coverage_class": encode_grid(network.coverage_class_map, "uint8"),
            "assignment_index": encode_grid(network.assignment_map, "int16"),
            "best_server_index": encode_grid(network.best_server_index, "int16"),
        }
        grid = {
            "rows": int(network.shape[0]), "cols": int(network.shape[1]),
            "shape": list(network.shape), "cell_size_m": float(network.cell_size_m),
            "origin_x_m": float(network.origin_x_m), "origin_y_m": float(network.origin_y_m),
            "x_min_center_m": float(network.x_coords_m[0]), "y_min_center_m": float(network.y_coords_m[0]),
            "dtype": "float16", "order": "C", "requested_cell_size_m": float(cell),
            "cell_size_source": "request" if engine == "physics" else "layout_and_model_canvas",
            "units": {"best_server_rssi_dbm": "dBm", "sinr_db": "dB", "throughput_mbps": "Mbps"},
        }
        if confidence_db is not None:
            layers["calibration_uncertainty_db"] = encode_grid(confidence_db)
        metrics = network.summary.to_dict()
        metrics.update({
            "median_rssi_dbm": float(np.median(network.best_server_rssi_dbm)),
            "p5_rssi_dbm": float(np.percentile(network.best_server_rssi_dbm, 5)),
            "median_throughput_mbps": float(np.median(network.throughput_mbps)),
            "router_count": len(layout.routers),
            "noise_floor_dbm": float(network.noise_floor_dbm),
            "engine_requested": engine,
            "engine_used": ("ai" if engine == "ai" and any(v == "onnx_unet" for v in used_methods.values()) else ("physics_fallback" if engine == "ai" else "physics")),
            "per_router_methods": used_methods,
        })
        response: dict[str, Any] = {
            "layout_id": layout.layout_id,
            "engine_requested": engine,
            "engine_used": metrics["engine_used"],
            "router_ids": [router.id for router in layout.routers],
            "grid": grid,
            "layers": layers,
            "metrics": metrics,
            "elapsed_ms": round(elapsed_ms, 3),
            "cache": "miss",
        }
        if engine == "ai" and fallback_reasons:
            response["fallback_reasons"] = fallback_reasons
        if include_png:
            png = _colorize_rssi_png(network.best_server_rssi_dbm)
            response["heatmap_png"] = {"mime_type": "image/png", "encoding": "base64",
                                       "width": int(network.shape[1]), "height": int(network.shape[0]),
                                       "data": base64.b64encode(png).decode("ascii")}
        if self.cache_size:
            with self._cache_lock:
                self._cache[cache_key] = copy.deepcopy(response)
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return response

    def site_report(self, request: Mapping[str, Any]) -> bytes:
        """Generate a downloadable PDF report using exactly the normal prediction path."""
        if not isinstance(request, Mapping):
            raise ServiceError(422, "invalid_request", "Site report request must be a JSON object")
        from core.config import load_config
        settings = load_config()
        report_request = dict(request)
        report_request.setdefault("engine", settings.get("default_engine", "physics"))
        report_request.setdefault("cell_size_m", max(0.5, float(settings.get("default_cell_size_m", 0.25))))
        report_request["include_png"] = False
        layout = self._resolve_prediction_layout(report_request)
        report_request["layout"] = layout.to_dict()
        report_request.pop("layout_id", None)
        prediction = self.predict(report_request)
        try:
            from core.site_report import generate_site_report
            return generate_site_report(layout.to_dict(), prediction)
        except (ValueError, KeyError, TypeError, ImportError) as exc:
            raise ServiceError(500, "site_report_failed", f"Could not generate site report: {exc}") from exc

    def calibrate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Fit empirical propagation parameters and attach calibration to a layout."""
        if not isinstance(request, Mapping):
            raise ServiceError(422, "invalid_request", "Calibration request must be an object")
        measurements = request.get("measurements")
        if not isinstance(measurements, list) or len(measurements) < 3:
            raise ServiceError(422, "invalid_measurements", "Provide at least three measurements")
        layout_value = request.get("layout")
        layout_id = request.get("layout_id")
        if layout_value is None and layout_id:
            layout_value = self.load_layout(str(layout_id))
        if not isinstance(layout_value, dict):
            raise ServiceError(422, "missing_layout", "Provide layout or layout_id")
        errors = validate_layout(layout_value)
        if errors:
            raise ServiceError(422, "invalid_layout", "Layout validation failed", errors)
        try:
            from core.calibration import calibrate_layout
            from core.propagation import trace_propagation_wall_loss_db

            parsed_layout = Layout.from_dict(layout_value)
            routers_by_id = {router.id: router for router in parsed_layout.routers}
            normalized_measurements: list[dict[str, Any]] = []

            def finite_number(row: Mapping[str, Any], field: str, default: float | None = None) -> float:
                value = row.get(field, default)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Measurement field {field!r} must be numeric")
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Measurement field {field!r} must be finite")
                return value

            for index, raw in enumerate(measurements):
                if not isinstance(raw, dict):
                    raise ValueError(f"Measurement {index + 1} must be a JSON object")
                row = dict(raw)
                x = finite_number(row, "x")
                y = finite_number(row, "y")
                rssi = finite_number(row, "rssi_dbm")
                if not -120.0 <= rssi <= 0.0:
                    raise ValueError(f"Measurement {index + 1} RSSI must be between -120 and 0 dBm")

                router_id = row.get("router_id")
                if router_id is not None:
                    router = routers_by_id.get(str(router_id))
                    if router is None:
                        raise ValueError(
                            f"Measurement {index + 1} refers to unknown router {router_id!r}"
                        )
                    # Coordinates and radio properties from the selected router
                    # are authoritative for manual map-click measurements.
                    row["band_ghz"] = float(router.band_ghz)
                    row["tx_power_dbm"] = float(router.tx_power_dbm)
                    row["antenna_gain_dbi"] = float(router.antenna_gain_dbi)
                    row["distance_m"] = max(
                        0.5, math.hypot(x - router.x, y - router.y)
                    )
                    row["wall_loss_db"] = trace_propagation_wall_loss_db(
                        parsed_layout,
                        (router.x, router.y),
                        (x, y),
                        band_ghz=router.band_ghz,
                    )
                else:
                    # CSV-imported samples remain supported when the user
                    # supplies measured distance and wall attenuation.
                    row["band_ghz"] = finite_number(row, "band_ghz", 2.4)
                    row["tx_power_dbm"] = finite_number(row, "tx_power_dbm", 20.0)
                    row["antenna_gain_dbi"] = finite_number(row, "antenna_gain_dbi", 0.0)
                    row["distance_m"] = finite_number(row, "distance_m", 1.0)
                    row["wall_loss_db"] = finite_number(row, "wall_loss_db", 0.0)
                    if row["band_ghz"] not in (2.4, 5.0):
                        raise ValueError(f"Measurement {index + 1} band_ghz must be 2.4 or 5 GHz")
                    if row["distance_m"] <= 0:
                        raise ValueError(f"Measurement {index + 1} distance_m must be positive")
                    if row["wall_loss_db"] < 0:
                        raise ValueError(f"Measurement {index + 1} wall_loss_db cannot be negative")

                row["x"] = x
                row["y"] = y
                row["rssi_dbm"] = rssi
                normalized_measurements.append(row)

            result = calibrate_layout(layout_value, normalized_measurements)
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(422, "calibration_failed", str(exc)) from exc
        calibrated_layout = result["layout"]
        result["calibration"] = calibrated_layout.get("metadata", {}).get("calibration", {})
        if request.get("save", False):
            saved = self.save_layout(calibrated_layout, layout_id=layout_id or calibrated_layout.get("layout_id"))
            result["saved_layout"] = saved
        result.pop("layout", None)
        return result

    def optimize(self, request: Mapping[str, Any], *, progress=None) -> dict[str, Any]:
        """Optimize router placement through the framework-free optimizer layer."""
        if not isinstance(request, Mapping):
            raise ServiceError(422, "invalid_request", "Optimization request must be a JSON object")
        try:
            layout = self._resolve_prediction_layout(request)
            from optimizer.engine import optimize_layout
            n_value = request.get("router_count", request.get("N"))
            find_minimum = request.get("find_minimum", False)
            if not isinstance(find_minimum, bool):
                raise ValueError("find_minimum must be a boolean")
            if not find_minimum and n_value is not None and (isinstance(n_value, bool) or not isinstance(n_value, int)):
                raise ValueError("router_count/N must be an integer")
            max_n = request.get("max_router_count", 6)
            if isinstance(max_n, bool) or not isinstance(max_n, int) or not 1 <= max_n <= 16:
                raise ValueError("max_router_count must be an integer between 1 and 16")
            zones = request.get("allowed_zones")
            if zones is not None and (not isinstance(zones, list) or any(not isinstance(z, dict) for z in zones)):
                raise ValueError("allowed_zones must be an array of zone objects")
            result = optimize_layout(
                layout,
                router_count=n_value,
                find_minimum=find_minimum,
                max_router_count=max_n,
                target_coverage_pct=float(request.get("target_coverage_pct", 95.0)),
                allowed_zones=zones,
                min_wall_distance_m=float(request.get("min_wall_distance_m", 0.30)),
                objective_preset=str(request.get("objective_preset", "balanced")),
                time_budget_s=float(request.get("time_budget_s", 10.0)),
                seed=int(request.get("seed", 20261010)),
                physics_cell_size_m=float(request.get("physics_cell_size_m", 0.5)),
                progress=progress,
            )
        except ServiceError:
            raise
        except (ValueError, TypeError, OverflowError) as exc:
            raise ServiceError(422, "invalid_optimization_request", str(exc)) from exc
        result["layout_id"] = layout.layout_id
        return result

    def analyze(self, request: Mapping[str, Any]) -> dict[str, Any]:
        candidate = dict(request)
        candidate["include_png"] = False
        result = self.predict(candidate)
        return {"layout_id": result.get("layout_id"), "engine_requested": result["engine_requested"],
                "engine_used": result["engine_used"], "router_ids": result["router_ids"],
                "grid": result["grid"], "metrics": result["metrics"], "elapsed_ms": result["elapsed_ms"],
                "cache": result["cache"]}

    def health(self) -> dict[str, Any]:
        if self.model_path:
            model_candidates = [Path(self.model_path)]
        else:
            model_candidates = [ROOT / "models" / "wifi_twin_unet.onnx",
                                ROOT / "models" / "fast" / "wifi_twin_fast.onnx",
                                ROOT / "models" / "full" / "wifi_twin_full.onnx"]
        return {"status": "ok", "service": "wifi_twin", "core_engine": "available",
                "offline_mode": True,
                "default_engine": "physics",
                "ai_model_configured": bool(self.model_path),
                "ai_model_file_available": any(path.is_file() for path in model_candidates),
                "physics_fallback_available": True,
                "saved_layouts_dir": str(self.layouts_dir)}

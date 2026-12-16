"""ONNX inference adapter with automatic physics-simulator fallback.

When an ONNX model/runtime is unavailable, returns core.propagation's physics
prediction. Model inputs are direct-ray features; the model predicts nonnegative
excess path loss, then RSSI = free-space RSSI - predicted excess loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from core.layout import Layout, Point, Router, wall_pieces
from core.propagation import (
    PropagationResult, _resolve_router, _load_coefficients, _make_grid, _targets_from_axes,
    _wall_loss_many, free_space_path_loss_db, predict_rssi_grid,
)
from ml.make_dataset import _canvas_geometry


@dataclass(frozen=True, slots=True)
class InferenceResult:
    rssi_dbm: np.ndarray
    x_coords_m: np.ndarray
    y_coords_m: np.ndarray
    cell_size_m: float
    method: str
    elapsed_ms: float
    fallback_reason: str | None = None
    physics_result: PropagationResult | None = None


def _candidate_models() -> list[Path]:
    return [ROOT / "models" / "wifi_twin_unet.onnx",
            ROOT / "models" / "fast" / "wifi_twin_fast.onnx",
            ROOT / "models" / "full" / "wifi_twin_full.onnx"]


def _build_input(layout: Layout, router: Router, *, resolution: int,
                 cell_size_m: float | None = None,
                 bounds: tuple[float, float, float, float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, tuple[float, float, float, float]]:
    if bounds is None:
        derived_cell, derived_bounds = _canvas_geometry(layout, resolution)
        chosen_cell = float(cell_size_m or derived_cell)
        if cell_size_m is not None:
            # Keep the same physical extent while allowing caller-selected grid pitch.
            side = max(derived_bounds[2] - derived_bounds[0], derived_bounds[3] - derived_bounds[1])
            center_x = (derived_bounds[0] + derived_bounds[2]) / 2.0
            center_y = (derived_bounds[1] + derived_bounds[3]) / 2.0
            derived_bounds = (center_x - side / 2.0, center_y - side / 2.0,
                              center_x + side / 2.0 - chosen_cell * 1e-12,
                              center_y + side / 2.0 - chosen_cell * 1e-12)
        bounds = derived_bounds
    else:
        chosen_cell = float(cell_size_m or 0.25)
    x_coords, y_coords, origin_x, origin_y = _make_grid(layout, (router,), chosen_cell, bounds, padding_m=0.0)
    targets = _targets_from_axes(x_coords, y_coords)
    source = np.asarray([router.x, router.y], dtype=np.float64)
    sources = np.broadcast_to(source, targets.shape)
    distance = np.hypot(targets[:, 0] - router.x, targets[:, 1] - router.y).reshape(len(y_coords), len(x_coords))
    loss = _wall_loss_many(sources, targets, wall_pieces(layout), band_ghz=router.band_ghz,
                           coefficients=_load_coefficients(ROOT / "materials.json"),
                           crossing_loss_db=0.0, max_grazing_factor=5.0).reshape(distance.shape)
    position = np.zeros(distance.shape, dtype=np.float32)
    col = int(np.argmin(np.abs(x_coords - router.x)))
    row = int(np.argmin(np.abs(y_coords - router.y)))
    position[row, col] = 1.0
    features = np.stack((loss.astype(np.float32), position, distance.astype(np.float32),
                         np.full(distance.shape, router.band_ghz, dtype=np.float32),
                         np.full(distance.shape, router.tx_power_dbm, dtype=np.float32),
                         np.full(distance.shape, chosen_cell, dtype=np.float32)), axis=0)
    return features.astype(np.float32), x_coords, y_coords, chosen_cell, origin_x, bounds


def predict_rssi(layout: Layout, router: Router | str | None = None, *,
                 model_path: str | Path | None = None, resolution: int | None = None,
                 cell_size_m: float | None = None,
                 bounds: tuple[float, float, float, float] | None = None,
                 device: str = "cpu", allow_physics_fallback: bool = True) -> InferenceResult:
    """Predict one router's RSSI via ONNX, otherwise fall back to physics.

    With no explicit resolution, a found model's static spatial shape is used;
    when no model exists the 128×128 full-mode canvas is used. A fixed-shape
    ONNX export cannot infer a differently shaped grid and will trigger fallback.
    """
    chosen_router = _resolve_router(layout, router)
    started = time.perf_counter()
    if model_path is None:
        candidates = _candidate_models()
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    else:
        path = Path(model_path)
    reason: str | None = None
    session = None
    model_resolution = int(resolution or 128)
    if path.exists():
        try:
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            if device.lower().startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession(str(path), providers=providers)
            shape = session.get_inputs()[0].shape
            if resolution is None and isinstance(shape[2], int) and isinstance(shape[3], int):
                model_resolution = int(shape[2])
            elif isinstance(shape[2], int) and isinstance(shape[3], int) and (model_resolution != shape[2] or model_resolution != shape[3]):
                reason = f"Requested resolution {model_resolution} does not match ONNX model shape {shape[2]}x{shape[3]}"
                session = None
        except Exception as exc:
            reason = f"ONNX Runtime/model load unavailable: {type(exc).__name__}: {exc}"
    else:
        reason = f"Model file not found: {path}"
    if session is not None:
        try:
            features, x_coords, y_coords, cell, _, actual_bounds = _build_input(
                layout, chosen_router, resolution=model_resolution, cell_size_m=cell_size_m, bounds=bounds)
            if isinstance(session.get_inputs()[0].shape[2], int) and features.shape[1:] != tuple(session.get_inputs()[0].shape[1:])[1:]:
                raise ValueError(f"Feature grid {features.shape[1:]} does not match ONNX model spatial shape")
            extra = session.run(["excess_path_loss_db"], {"features": features[None]})[0][0, 0]
            free_space = (chosen_router.tx_power_dbm + chosen_router.antenna_gain_dbi
                          - free_space_path_loss_db(np.maximum(np.hypot(
                              x_coords[None, :] - chosen_router.x,
                              y_coords[:, None] - chosen_router.y), 0.1), chosen_router.band_ghz))
            elapsed = (time.perf_counter() - started) * 1000.0
            return InferenceResult(rssi_dbm=(free_space - extra).astype(np.float32),
                                   x_coords_m=x_coords, y_coords_m=y_coords,
                                   cell_size_m=cell, method="onnx_unet", elapsed_ms=elapsed)
        except Exception as exc:
            reason = f"Model inference failed: {type(exc).__name__}: {exc}"
            session = None
    if not allow_physics_fallback:
        raise RuntimeError(reason or "ONNX model unavailable; physics fallback disabled")
    if bounds is None:
        target_cell, target_bounds = _canvas_geometry(layout, model_resolution)
        target_cell = float(cell_size_m or target_cell)
        if cell_size_m is not None:
            target_bounds = (target_bounds[0], target_bounds[1],
                             target_bounds[0] + model_resolution * target_cell * (1.0 - 1e-12),
                             target_bounds[1] + model_resolution * target_cell * (1.0 - 1e-12))
    else:
        target_cell = float(cell_size_m or 0.25)
        target_bounds = bounds
    physics = predict_rssi_grid(layout, chosen_router, cell_size_m=target_cell, bounds=target_bounds,
                                shadow_sigma_db=0.0)
    elapsed = (time.perf_counter() - started) * 1000.0
    return InferenceResult(rssi_dbm=physics.rssi_dbm, x_coords_m=physics.x_coords_m,
                           y_coords_m=physics.y_coords_m, cell_size_m=physics.cell_size_m,
                           method="physics_fallback", elapsed_ms=elapsed,
                           fallback_reason=reason, physics_result=physics)

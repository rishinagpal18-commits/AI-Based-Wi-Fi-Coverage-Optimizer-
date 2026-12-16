"""Vectorized indoor Wi-Fi propagation model.

The model combines free-space path loss, exact centre-line ray/segment crossings
through the layout's opening-split wall pieces, optional log-distance clutter,
first-order doorway portal paths, and optional seeded correlated shadow fading.

This is a deterministic engineering baseline, not a calibrated RF solver. See
``PROPAGATION.md`` for equations, tunable assumptions, and known simplifications.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from .layout import Layout, Opening, Point, Router, WallPiece, wall_pieces
from .validation import MATERIALS_PATH

_EPS = 1e-10
_VALID_BANDS = (2.4, 5.0)
# These are explicit model guards, not measured environmental constants.
_DEFAULT_PADDING_M = 0.25
_MIN_DISTANCE_M = 0.10
_DEFAULT_MAX_GRAZING_FACTOR = 5.0
_DEFAULT_DOORWAY_PENALTY_DB = 6.0


@dataclass(frozen=True, slots=True)
class DoorwayVirtualSource:
    """A virtual RF source placed at a doorway's centreline midpoint.

    The doorway acts as a first-order portal/reradiation point. This is a path
    approximation rather than a full uniform-theory-of-diffraction solution.
    """
    wall_id: str
    point: Point
    width_m: float


@dataclass(frozen=True, slots=True)
class PropagationResult:
    """One router's RSSI map and useful path diagnostics; arrays are row-major y,x."""
    router_id: str
    band_ghz: float
    cell_size_m: float
    origin_x_m: float
    origin_y_m: float
    rssi_dbm: np.ndarray
    direct_rssi_dbm: np.ndarray
    doorway_routed_rssi_dbm: np.ndarray
    wall_loss_db: np.ndarray
    distance_m: np.ndarray
    x_coords_m: np.ndarray
    y_coords_m: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.rssi_dbm.shape

    @property
    def used_doorway_mask(self) -> np.ndarray:
        """Cells where the best doorway-routed path beats the direct path."""
        return self.doorway_routed_rssi_dbm > self.direct_rssi_dbm


@dataclass(frozen=True, slots=True)
class MultiRouterResult:
    """Per-router RSSI maps plus the strongest single-router RSSI at each cell.

    This wrapper does not add received powers from multiple transmitters. For
    overlapping/co-channel APs, interference and channel-aware combination are
    separate later-stage calculations.
    """
    per_router: dict[str, PropagationResult]
    strongest_rssi_dbm: np.ndarray
    best_router_index: np.ndarray
    router_ids: tuple[str, ...]
    cell_size_m: float
    origin_x_m: float
    origin_y_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.strongest_rssi_dbm.shape

    def best_router_id_at(self, row: int, col: int) -> str:
        return self.router_ids[int(self.best_router_index[row, col])]


def free_space_path_loss_db(distance_m: np.ndarray | float, band_ghz: float, *,
                            minimum_distance_m: float = _MIN_DISTANCE_M) -> np.ndarray:
    """Free-space path loss in dB; distance is metres and band is 2.4 or 5 GHz.

    Formula: 32.44 + 20 log10(distance[m]) + 20 log10(frequency[GHz]).
    A small near-field distance floor avoids a singularity at the router cell.
    """
    _validate_band(band_ghz)
    if not math.isfinite(minimum_distance_m) or minimum_distance_m <= 0:
        raise ValueError("minimum_distance_m must be finite and greater than zero")
    dist = np.maximum(np.asarray(distance_m, dtype=np.float64), minimum_distance_m)
    return 32.44 + 20.0 * np.log10(dist) + 20.0 * math.log10(float(band_ghz))


def discover_doorway_virtual_sources(layout: Layout) -> tuple[DoorwayVirtualSource, ...]:
    """Return one virtual source at the centre of each doorway opening."""
    portals: list[DoorwayVirtualSource] = []
    for wall in layout.walls:
        length = wall.length_m
        if length <= _EPS:
            continue
        dx = (wall.end.x - wall.start.x) / length
        dy = (wall.end.y - wall.start.y) / length
        for opening in wall.openings:
            if opening.kind != "doorway" or opening.width_m <= 0:
                continue
            offset = min(max(opening.offset_m + opening.width_m / 2.0, 0.0), length)
            portals.append(DoorwayVirtualSource(
                wall.id,
                Point(wall.start.x + dx * offset, wall.start.y + dy * offset),
                min(opening.width_m, max(0.0, length - opening.offset_m)),
            ))
    return tuple(portals)


def _validate_band(band_ghz: float) -> None:
    if float(band_ghz) not in _VALID_BANDS:
        raise ValueError("band_ghz must be 2.4 or 5.0")


def _validate_parameters(*, cell_size_m: float, crossing_loss_db: float,
                         max_grazing_factor: float, clutter_exponent: float,
                         doorway_diffraction_loss_db: float, shadow_sigma_db: float,
                         shadow_correlation_m: float, material_loss_scale: float,
                         tx_offset_db: float) -> None:
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("cell_size_m must be finite and greater than zero")
    if not math.isfinite(crossing_loss_db) or crossing_loss_db < 0:
        raise ValueError("crossing_loss_db must be finite and non-negative")
    if not math.isfinite(max_grazing_factor) or max_grazing_factor < 1:
        raise ValueError("max_grazing_factor must be finite and >= 1")
    if not math.isfinite(clutter_exponent) or clutter_exponent <= 0:
        raise ValueError("clutter_exponent must be finite and greater than zero")
    if not math.isfinite(material_loss_scale) or not 0.0 <= material_loss_scale <= 4.0:
        raise ValueError("material_loss_scale must be finite and between 0 and 4")
    if not math.isfinite(tx_offset_db) or not -20.0 <= tx_offset_db <= 20.0:
        raise ValueError("tx_offset_db must be finite and between -20 and 20 dB")
    if not math.isfinite(doorway_diffraction_loss_db) or doorway_diffraction_loss_db < 0:
        raise ValueError("doorway_diffraction_loss_db must be finite and non-negative")
    if not math.isfinite(shadow_sigma_db) or shadow_sigma_db < 0:
        raise ValueError("shadow_sigma_db must be finite and non-negative")
    if not math.isfinite(shadow_correlation_m) or shadow_correlation_m <= 0:
        raise ValueError("shadow_correlation_m must be finite and greater than zero")


def _layout_bounds(layout: Layout, extra_routers: Sequence[Router], padding_m: float) -> tuple[float, float, float, float]:
    xs = [coord for wall in layout.walls for coord in (wall.start.x, wall.end.x)]
    ys = [coord for wall in layout.walls for coord in (wall.start.y, wall.end.y)]
    xs.extend(router.x for router in layout.routers)
    ys.extend(router.y for router in layout.routers)
    xs.extend(router.x for router in extra_routers)
    ys.extend(router.y for router in extra_routers)
    if not xs or not ys:
        raise ValueError("Cannot build a prediction grid without a wall or router coordinate")
    return min(xs) - padding_m, min(ys) - padding_m, max(xs) + padding_m, max(ys) + padding_m


def _make_grid(layout: Layout, extra_routers: Sequence[Router], cell_size_m: float,
               bounds: tuple[float, float, float, float] | None,
               padding_m: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    if bounds is None:
        if not math.isfinite(padding_m) or padding_m < 0:
            raise ValueError("padding_m must be finite and non-negative")
        xmin, ymin, xmax, ymax = _layout_bounds(layout, extra_routers, padding_m)
    else:
        if len(bounds) != 4 or not all(math.isfinite(float(v)) for v in bounds):
            raise ValueError("bounds must be finite (min_x, min_y, max_x, max_y)")
        xmin, ymin, xmax, ymax = map(float, bounds)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("bounds must have positive width and height")
    cols = max(1, int(math.ceil((xmax - xmin) / cell_size_m)))
    rows = max(1, int(math.ceil((ymax - ymin) / cell_size_m)))
    x_coords = xmin + (np.arange(cols, dtype=np.float64) + 0.5) * cell_size_m
    y_coords = ymin + (np.arange(rows, dtype=np.float64) + 0.5) * cell_size_m
    return x_coords, y_coords, xmin, ymin


def _targets_from_axes(x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(x_coords, y_coords)
    return np.column_stack((xx.ravel(), yy.ravel()))


def _cross(ax: np.ndarray | float, ay: np.ndarray | float,
           bx: np.ndarray | float, by: np.ndarray | float) -> np.ndarray | float:
    return ax * by - ay * bx


def _band_key(band_ghz: float) -> str:
    return "2.4" if float(band_ghz) == 2.4 else "5"


def _band_value(mapping: Mapping[str, float] | dict[str, float] | None, band_ghz: float) -> float:
    if not mapping:
        return 0.0
    key = _band_key(band_ghz)
    if key in mapping:
        return float(mapping[key])
    if str(band_ghz) in mapping:
        return float(mapping[str(band_ghz)])
    if "default" in mapping:
        return float(mapping["default"])
    values = list(mapping.values())
    return float(values[0]) if values else 0.0


def _load_coefficients(materials_path: str | Path) -> dict[str, dict[str, float | dict[str, float]]]:
    import json
    payload = json.loads(Path(materials_path).read_text(encoding="utf-8"))
    materials: dict[str, dict[str, float | dict[str, float]]] = {}
    for name, record in payload["materials"].items():
        per_band = record.get("loss_db_per_cm", {})
        surface = record.get("surface_loss_db", {})
        materials[name] = {
            "loss_db_per_cm": {str(band): float(value) for band, value in per_band.items()},
            "surface_loss_db": {str(band): float(value) for band, value in surface.items()} if isinstance(surface, dict) else {},
        }
    return materials


def _wall_loss_many(start_points: np.ndarray, end_points: np.ndarray, pieces: Sequence[WallPiece],
                    *, band_ghz: float, coefficients: dict[str, dict[str, float | dict[str, float]]],
                    crossing_loss_db: float, max_grazing_factor: float,
                    material_loss_scale: float = 1.0) -> np.ndarray:
    """Vectorized attenuation for N independent line segments against wall pieces.

    Endpoint intersections are accepted within a small tolerance so a ray that
    touches a wall junction is not silently dropped. Each wall piece is counted
    once; doorway openings remain absent from ``pieces`` by construction.
    """
    n = int(start_points.shape[0])
    total = np.zeros(n, dtype=np.float64)
    if not pieces or n == 0:
        return total
    sx = end_points[:, 0] - start_points[:, 0]
    sy = end_points[:, 1] - start_points[:, 1]
    ray_length = np.hypot(sx, sy)
    tolerance = 1e-7
    for piece in pieces:
        ax, ay = piece.start.x, piece.start.y
        wx = piece.end.x - ax
        wy = piece.end.y - ay
        wall_length = math.hypot(wx, wy)
        if wall_length <= _EPS:
            continue
        qx = ax - start_points[:, 0]
        qy = ay - start_points[:, 1]
        denom = _cross(sx, sy, wx, wy)
        nonparallel = np.abs(denom) > _EPS
        safe_denom = np.where(nonparallel, denom, 1.0)
        t_ray = _cross(qx, qy, wx, wy) / safe_denom
        u_wall = _cross(qx, qy, sx, sy) / safe_denom
        valid = (
            nonparallel & (ray_length > _EPS)
            & (t_ray >= -tolerance) & (t_ray <= 1.0 + tolerance)
            & (u_wall >= -tolerance) & (u_wall <= 1.0 + tolerance)
        )
        if not np.any(valid):
            continue
        sine_incidence = np.abs(denom) / np.maximum(ray_length * wall_length, _EPS)
        path_factor = np.minimum(max_grazing_factor, 1.0 / np.maximum(sine_incidence, 1e-12))
        material_record = coefficients.get(piece.material, {})
        coeff = _band_value(material_record.get("loss_db_per_cm", {}), band_ghz)
        surface_loss = _band_value(material_record.get("surface_loss_db", {}), band_ghz)
        # A single wall crossing adds one interface term for the barrier, not one
        # term per side. Existing material definitions remain valid.
        material_loss = material_loss_scale * (coeff * (piece.thickness_m * 100.0) + surface_loss) * path_factor
        total += np.where(valid, crossing_loss_db + material_loss, 0.0)
    return total


def trace_propagation_wall_loss_db(layout: Layout, start: Sequence[float], end: Sequence[float], *,
                                   band_ghz: float, materials_path: str | Path = MATERIALS_PATH,
                                   crossing_loss_db: float = 0.0,
                                   max_grazing_factor: float = _DEFAULT_MAX_GRAZING_FACTOR) -> float:
    """Return direct-path wall attenuation using the propagation model's formula.

    Calibration should not use a separate wall-loss formula from prediction.
    This helper intentionally traces the direct segment (not doorway rerouting)
    and shares the same material coefficients and grazing-angle factor as the
    production RSSI grid.
    """
    _validate_band(float(band_ghz))
    if not math.isfinite(crossing_loss_db) or crossing_loss_db < 0:
        raise ValueError("crossing_loss_db must be finite and non-negative")
    if not math.isfinite(max_grazing_factor) or max_grazing_factor < 1:
        raise ValueError("max_grazing_factor must be finite and >= 1")
    start_points = np.asarray([[float(start[0]), float(start[1])]], dtype=np.float64)
    end_points = np.asarray([[float(end[0]), float(end[1])]], dtype=np.float64)
    if not np.isfinite(start_points).all() or not np.isfinite(end_points).all():
        raise ValueError("Segment coordinates must be finite")
    result = _wall_loss_many(
        start_points,
        end_points,
        wall_pieces(layout),
        band_ghz=float(band_ghz),
        coefficients=_load_coefficients(materials_path),
        crossing_loss_db=float(crossing_loss_db),
        max_grazing_factor=float(max_grazing_factor),
        material_loss_scale=1.0,
    )
    return float(result[0])


def _path_loss_db(distance_m: np.ndarray, band_ghz: float, clutter_exponent: float) -> np.ndarray:
    # The baseline FSPL exponent is 2; the log-distance correction contributes
    # additional loss only beyond the 1 m reference distance.
    free_space = free_space_path_loss_db(distance_m, band_ghz)
    clutter_correction = 10.0 * (clutter_exponent - 2.0) * np.log10(np.maximum(distance_m, 1.0))
    return free_space + clutter_correction


def _correlated_shadow_field(shape: tuple[int, int], cell_size_m: float, *,
                             sigma_db: float, correlation_m: float, seed: int | None) -> np.ndarray:
    """Create a zero-mean, approximately Gaussian-correlated dB field."""
    if sigma_db == 0:
        return np.zeros(shape, dtype=np.float64)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(shape)
    sigma_cells = max(correlation_m / cell_size_m, 0.5)
    correlated = gaussian_filter(white, sigma=sigma_cells, mode="reflect")
    # Finite grids otherwise have seed-dependent amplitude; rescale to requested sigma.
    observed_std = float(correlated.std())
    if observed_std > 1e-12:
        correlated = correlated / observed_std
    return correlated * sigma_db


def _resolve_router(layout: Layout, router: Router | str | None) -> Router:
    if isinstance(router, Router):
        return router
    if isinstance(router, str):
        for item in layout.routers:
            if item.id == router:
                return item
        raise KeyError(f"No router with id {router!r} in layout")
    if not layout.routers:
        raise ValueError("Layout has no routers; pass a Router instance explicitly")
    return layout.routers[0]


def predict_rssi_grid(layout: Layout, router: Router | str | None = None, *,
                      cell_size_m: float = 0.25,
                      band_ghz: float | None = None,
                      bounds: tuple[float, float, float, float] | None = None,
                      padding_m: float = _DEFAULT_PADDING_M,
                      crossing_loss_db: float = 0.0,
                      max_grazing_factor: float = _DEFAULT_MAX_GRAZING_FACTOR,
                      clutter_exponent: float = 2.0,
                      material_loss_scale: float = 1.0,
                      tx_offset_db: float = 0.0,
                      doorway_diffraction_loss_db: float = _DEFAULT_DOORWAY_PENALTY_DB,
                      shadow_sigma_db: float = 0.0,
                      shadow_correlation_m: float = 2.0,
                      shadow_seed: int | None = 0,
                      materials_path: str | Path = MATERIALS_PATH) -> PropagationResult:
    """Predict one router's RSSI grid in dBm.

    Parameters marked as heuristics (generic crossing penalty, grazing cap, and
    doorway penalty) are configurable. Defaults avoid adding generic wall loss
    beyond the material coefficient, cap grazing thickness amplification, and
    charge a modest doorway-portal penalty. Correlated shadowing is disabled by
    default (``shadow_sigma_db=0``); set a positive sigma to enable it.
    """
    chosen_router = _resolve_router(layout, router)
    band = chosen_router.band_ghz if band_ghz is None else float(band_ghz)
    _validate_band(band)
    _validate_parameters(cell_size_m=cell_size_m, crossing_loss_db=crossing_loss_db,
                         max_grazing_factor=max_grazing_factor, clutter_exponent=clutter_exponent,
                         doorway_diffraction_loss_db=doorway_diffraction_loss_db,
                         shadow_sigma_db=shadow_sigma_db, shadow_correlation_m=shadow_correlation_m,
                         material_loss_scale=material_loss_scale, tx_offset_db=tx_offset_db)
    x_coords, y_coords, origin_x, origin_y = _make_grid(layout, (chosen_router,), cell_size_m, bounds, padding_m)
    targets = _targets_from_axes(x_coords, y_coords)
    source = np.array([chosen_router.x, chosen_router.y], dtype=np.float64)
    source_points = np.broadcast_to(source, targets.shape)
    delta = targets - source_points
    direct_distance = np.hypot(delta[:, 0], delta[:, 1])
    pieces = wall_pieces(layout)
    coefficients = _load_coefficients(materials_path)
    direct_wall_loss = _wall_loss_many(source_points, targets, pieces, band_ghz=band,
                                       coefficients=coefficients, crossing_loss_db=crossing_loss_db,
                                       max_grazing_factor=max_grazing_factor,
                                       material_loss_scale=material_loss_scale)
    power = float(chosen_router.tx_power_dbm + chosen_router.antenna_gain_dbi + tx_offset_db)
    direct_rssi = power - _path_loss_db(direct_distance, band, clutter_exponent) - direct_wall_loss

    # Each doorway opening becomes a virtual source/portal. The routed path is a
    # two-leg polyline: router -> portal -> target. Both legs pay exact wall losses;
    # the total geometric path pays FSPL/log-distance loss once, plus a tunable
    # doorway diffraction/turning penalty. Max over portals is first-order only.
    best_door_rssi = np.full(targets.shape[0], -np.inf, dtype=np.float64)
    portals = discover_doorway_virtual_sources(layout)
    for portal in portals:
        portal_xy = np.array([portal.point.x, portal.point.y], dtype=np.float64)
        portal_arr = np.broadcast_to(portal_xy, targets.shape)
        first_leg_distance = float(np.hypot(*(source - portal_xy)))
        first_leg_loss = float(_wall_loss_many(source.reshape(1, 2), portal_xy.reshape(1, 2), pieces,
                                               band_ghz=band, coefficients=coefficients,
                                               crossing_loss_db=crossing_loss_db,
                                               max_grazing_factor=max_grazing_factor,
                                               material_loss_scale=material_loss_scale)[0])
        second_leg_delta = targets - portal_arr
        second_leg_distance = np.hypot(second_leg_delta[:, 0], second_leg_delta[:, 1])
        second_leg_loss = _wall_loss_many(portal_arr, targets, pieces, band_ghz=band,
                                          coefficients=coefficients, crossing_loss_db=crossing_loss_db,
                                          max_grazing_factor=max_grazing_factor,
                                          material_loss_scale=material_loss_scale)
        route_distance = first_leg_distance + second_leg_distance
        route_rssi = (power - _path_loss_db(route_distance, band, clutter_exponent) - first_leg_loss -
                      second_leg_loss - doorway_diffraction_loss_db)
        best_door_rssi = np.maximum(best_door_rssi, route_rssi)

    shadow = _correlated_shadow_field((len(y_coords), len(x_coords)), cell_size_m,
                                      sigma_db=shadow_sigma_db, correlation_m=shadow_correlation_m,
                                      seed=shadow_seed).ravel()
    direct_rssi += shadow
    if portals:
        best_door_rssi += shadow
    best_rssi = np.maximum(direct_rssi, best_door_rssi)
    shape = (len(y_coords), len(x_coords))
    return PropagationResult(
        router_id=chosen_router.id, band_ghz=band, cell_size_m=cell_size_m,
        origin_x_m=origin_x, origin_y_m=origin_y,
        rssi_dbm=best_rssi.reshape(shape).astype(np.float32),
        direct_rssi_dbm=direct_rssi.reshape(shape).astype(np.float32),
        doorway_routed_rssi_dbm=best_door_rssi.reshape(shape).astype(np.float32),
        wall_loss_db=direct_wall_loss.reshape(shape).astype(np.float32),
        distance_m=direct_distance.reshape(shape).astype(np.float32),
        x_coords_m=x_coords, y_coords_m=y_coords,
    )


def predict_multi_router(layout: Layout, *, cell_size_m: float = 0.25,
                         bounds: tuple[float, float, float, float] | None = None,
                         padding_m: float = _DEFAULT_PADDING_M,
                         crossing_loss_db: float = 0.0,
                         max_grazing_factor: float = _DEFAULT_MAX_GRAZING_FACTOR,
                         clutter_exponent: float = 2.0,
                         material_loss_scale: float = 1.0,
                         tx_offset_db: float = 0.0,
                         doorway_diffraction_loss_db: float = _DEFAULT_DOORWAY_PENALTY_DB,
                         shadow_sigma_db: float = 0.0,
                         shadow_correlation_m: float = 2.0,
                         shadow_seed: int | None = 0,
                         materials_path: str | Path = MATERIALS_PATH) -> MultiRouterResult:
    """Predict each configured router and return the strongest RSSI per cell.

    The same seeded shadow field is used for all routers so the simulated spatial
    environment remains consistent when comparing router maps.
    """
    if not layout.routers:
        raise ValueError("Layout has no routers")
    names = [router.id for router in layout.routers]
    if len(set(names)) != len(names):
        raise ValueError("Router ids must be unique for multi-router prediction")
    # Resolve a common grid once so every band/router map aligns pixel-for-pixel.
    x_coords, y_coords, origin_x, origin_y = _make_grid(layout, layout.routers, cell_size_m, bounds, padding_m)
    actual_bounds = (origin_x, origin_y,
                     origin_x + len(x_coords) * cell_size_m,
                     origin_y + len(y_coords) * cell_size_m)
    per_router: dict[str, PropagationResult] = {}
    layers: list[np.ndarray] = []
    for idx, item in enumerate(layout.routers):
        next_seed = None if shadow_seed is None else int(shadow_seed) + idx
        result = predict_rssi_grid(
            layout, item, cell_size_m=cell_size_m, bounds=actual_bounds,
            crossing_loss_db=crossing_loss_db, max_grazing_factor=max_grazing_factor,
            clutter_exponent=clutter_exponent, material_loss_scale=material_loss_scale,
            tx_offset_db=tx_offset_db, doorway_diffraction_loss_db=doorway_diffraction_loss_db,
            shadow_sigma_db=shadow_sigma_db, shadow_correlation_m=shadow_correlation_m,
            shadow_seed=next_seed, materials_path=materials_path,
        )
        per_router[item.id] = result
        layers.append(result.rssi_dbm)
    stacked = np.stack(layers, axis=0)
    best_index = np.argmax(stacked, axis=0).astype(np.int16)
    strongest = np.max(stacked, axis=0).astype(np.float32)
    return MultiRouterResult(per_router, strongest, best_index, tuple(names), cell_size_m, origin_x, origin_y)


# Friendly aliases for discoverability and backwards-compatible naming in demos.
predict_router_rssi = predict_rssi_grid
predict_all_routers = predict_multi_router

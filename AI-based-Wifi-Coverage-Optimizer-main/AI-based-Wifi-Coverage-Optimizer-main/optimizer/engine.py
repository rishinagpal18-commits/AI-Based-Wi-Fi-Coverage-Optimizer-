"""Router placement optimization: learned/proposal scores followed by physics verification.

The search builds candidate single-router maps through ``ml.inference``. When a
compatible ONNX model is installed those maps come from the learned residual
model; otherwise ml.inference explicitly falls back to the physics simulator.
The best proposal states are always re-scored on a separate physics grid before
one is selected. This module is an engineering heuristic, not a global optimum
proof except for the small candidate sets used by the benchmark's exhaustive
baseline.
"""
from __future__ import annotations

from dataclasses import replace
import math
import random
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.layout import Layout, Point, Router, detect_rooms, point_in_polygon
from core.network import analyze_network
from core.propagation import predict_multi_router, predict_rssi_grid
from ml.inference import predict_rssi

Progress = Callable[[dict[str, Any]], None]


def _point_segment_distance(px: float, py: float, wall: Any) -> float:
    ax, ay, bx, by = wall.start.x, wall.start.y, wall.end.x, wall.end.y
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    t = 0.0 if den <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / den))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _inside_zone(x: float, y: float, zones: Sequence[Mapping[str, Any]] | None,
                 rooms: Sequence[Any]) -> bool:
    if not zones:
        return any(point_in_polygon((x, y), room.polygon, include_boundary=False) for room in rooms) if rooms else True
    for zone in zones:
        polygon = zone.get("polygon")
        if isinstance(polygon, list) and len(polygon) >= 3:
            normalized = [(float(point["x"]), float(point["y"])) if isinstance(point, Mapping) else (float(point[0]), float(point[1])) for point in polygon]
            if point_in_polygon((x, y), normalized, include_boundary=False):
                return True
        bounds = zone.get("bounds")
        if isinstance(bounds, Mapping):
            if float(bounds.get("x_min", -math.inf)) <= x <= float(bounds.get("x_max", math.inf)) and float(bounds.get("y_min", -math.inf)) <= y <= float(bounds.get("y_max", math.inf)):
                return True
        room_id = zone.get("room_id")
        if room_id is not None:
            match = next((room for room in rooms if room.id == str(room_id)), None)
            if match and point_in_polygon((x, y), match.polygon, include_boundary=False):
                return True
    return False


def legal_position_checker(layout: Layout, *, min_wall_distance_m: float = 0.30,
                           allowed_zones: Sequence[Mapping[str, Any]] | None = None) -> Callable[[float, float], bool]:
    """Return ``is_legal(x, y)`` using exactly the rules of ``candidate_positions``.

    A point is legal when it lies inside a detected room (or the layout bounding
    box when no room is detected), inside an allowed zone, and at least
    ``min_wall_distance_m`` from every wall surface. The fine-tuning step uses
    this so routers can move off the coarse candidate grid without ever
    leaving the legal area.
    """
    xs = [p for wall in layout.walls for p in (wall.start.x, wall.end.x)]
    ys = [p for wall in layout.walls for p in (wall.start.y, wall.end.y)]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    rooms = detect_rooms(layout)
    if rooms:
        polygons = [room.polygon for room in rooms]
    else:
        from core.layout import Point as P
        polygons = [(P(xmin, ymin), P(xmax, ymin), P(xmax, ymax), P(xmin, ymax))]
        rooms = [SimpleNamespace(id="room_1", polygon=polygons[0])]
    walls = list(layout.walls)

    def is_legal(x: float, y: float) -> bool:
        if not any(point_in_polygon((x, y), poly, include_boundary=False) for poly in polygons):
            return False
        if not _inside_zone(x, y, allowed_zones, rooms):
            return False
        return not any(_point_segment_distance(x, y, wall) < min_wall_distance_m + float(wall.thickness_m) / 2 - 1e-9
                       for wall in walls)

    return is_legal


_FINE_TUNE_MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_FINE_TUNE_POWERS = (12.0, 16.0, 20.0, 24.0)


def _legal_channels(band: float) -> tuple[int, ...]:
    return (1, 6, 11) if band == 2.4 else (36, 40, 44, 48, 149, 153, 157, 161)


def fine_tune_routers(layout: Layout, routers: Sequence[Router], *, is_legal: Callable[[float, float], bool],
                      objective_preset: str, physics_cell_size_m: float, deadline: float,
                      steps_m: Sequence[float] = (1.0, 0.5, 0.25), min_separation_m: float = 1.0,
                      relocation_points: Sequence[tuple[float, float]] = ()) -> dict[str, Any]:
    """Physics hill-climb that polishes a finished placement.

    The annealer can only choose from a small, coarse pool of candidate
    positions, so the true best spot is often between two candidates. This
    step repeatedly tries, for every router, a small move in 8 directions, every
    TX power and every legal channel, and keeps the single best change while
    the physics objective improves. Steps shrink 1.0 -> 0.5 -> 0.25 m. It never
    makes the score worse: if nothing helps, the input routers come back.

    Small moves alone can get stuck in a "local best" (every nearby spot is
    worse although a far-away spot is better). So, first, each router in turn
    tries every point in ``relocation_points`` (a legal ~1 m grid) while the
    other routers stay put, and keeps the best one. This repeats until no
    router wants to move, then the small steps polish the result.

    Single-router physics maps are cached at 18 dBm and shifted for other
    powers (RSSI is linear in TX power in this model), so most trials cost only
    one network analysis.
    """
    routers = list(routers)
    reference = predict_multi_router(replace(layout, routers=tuple(routers)), cell_size_m=physics_cell_size_m,
                                     shadow_sigma_db=0.0)
    bounds = (reference.origin_x_m, reference.origin_y_m,
              reference.origin_x_m + reference.strongest_rssi_dbm.shape[1] * physics_cell_size_m,
              reference.origin_y_m + reference.strongest_rssi_dbm.shape[0] * physics_cell_size_m)
    cache: dict[tuple[float, float, float], dict[str, Any]] = {}

    def map_for(router: Router) -> dict[str, Any]:
        key = (round(router.x, 3), round(router.y, 3), float(router.band_ghz))
        item = cache.get(key)
        if item is None:
            base = replace(router, tx_power_dbm=18.0, antenna_gain_dbi=3.0)
            res = predict_rssi_grid(layout, base, cell_size_m=physics_cell_size_m, bounds=bounds, shadow_sigma_db=0.0)
            item = {"rssi": np.asarray(res.rssi_dbm, dtype=np.float32), "x": res.x_coords_m, "y": res.y_coords_m,
                    "cell": float(physics_cell_size_m)}
            cache[key] = item
        offset = (float(router.tx_power_dbm) - 18.0) + (float(router.antenna_gain_dbi) - 3.0)
        return item if abs(offset) < 1e-12 else {**item, "rssi": item["rssi"] + offset}

    def score(candidate: Sequence[Router]) -> float:
        maps = {r.id: map_for(r) for r in candidate}
        prop = _make_propagation(layout, candidate, maps)
        net = analyze_network(replace(layout, routers=tuple(candidate)), prop, cell_size_m=prop.cell_size_m)
        return float(_objective(net, candidate, objective_preset))

    best_score = score(routers)
    start_score = best_score
    trials = 1
    relocations = 0
    moved = bool(relocation_points)
    while moved and time.perf_counter() < deadline:
        moved = False
        for i in range(len(routers)):
            current = routers[i]
            best_option, best_option_score = None, best_score
            for (x, y) in relocation_points:
                if time.perf_counter() >= deadline:
                    break
                if any(j != i and math.hypot(x - other.x, y - other.y) < min_separation_m
                       for j, other in enumerate(routers)):
                    continue
                for power in sorted({current.tx_power_dbm, max(_FINE_TUNE_POWERS)}):
                    option = replace(current, x=float(x), y=float(y), tx_power_dbm=power)
                    value = score(routers[:i] + [option] + routers[i + 1:])
                    trials += 1
                    if value > best_option_score + 1e-9:
                        best_option, best_option_score = option, value
            if best_option is not None:
                routers[i] = best_option
                best_score = best_option_score
                relocations += 1
                moved = True
    for step in steps_m:
        improved = True
        while improved and time.perf_counter() < deadline:
            improved = False
            for i in range(len(routers)):
                current = routers[i]
                options: list[Router] = []
                for dx, dy in _FINE_TUNE_MOVES:
                    x, y = round(current.x + dx * step, 3), round(current.y + dy * step, 3)
                    if not is_legal(x, y):
                        continue
                    if any(j != i and math.hypot(x - other.x, y - other.y) < min_separation_m
                           for j, other in enumerate(routers)):
                        continue
                    options.append(replace(current, x=x, y=y))
                options += [replace(current, tx_power_dbm=p) for p in _FINE_TUNE_POWERS if p != current.tx_power_dbm]
                options += [replace(current, channel=c) for c in _legal_channels(current.band_ghz) if c != current.channel]
                best_option, best_option_score = None, best_score
                for option in options:
                    if time.perf_counter() >= deadline:
                        break
                    trial = routers[:i] + [option] + routers[i + 1:]
                    value = score(trial)
                    trials += 1
                    if value > best_option_score + 1e-9:
                        best_option, best_option_score = option, value
                if best_option is not None:
                    routers[i] = best_option
                    best_score = best_option_score
                    improved = True
            # Loop again at this step size until a full pass finds nothing better.
    return {"routers": routers, "start_score": start_score, "score": best_score, "trials": trials,
            "relocations": relocations,
            "timed_out": time.perf_counter() >= deadline}


def candidate_positions(layout: Layout, *, min_wall_distance_m: float = 0.30,
                        spacing_m: float = 1.25, allowed_zones: Sequence[Mapping[str, Any]] | None = None,
                        max_candidates: int = 24, seed: int = 20261010) -> list[tuple[float, float]]:
    """Return deterministic, legal candidate locations inside detected rooms.

    Room polygons come from the wall graph. If no bounded face is detected,
    the outer bounding rectangle is used as a fallback. All candidates still
    obey the requested centre-line clearance from every wall segment.
    """
    if min_wall_distance_m < 0 or not math.isfinite(min_wall_distance_m):
        raise ValueError("min_wall_distance_m must be finite and non-negative")
    if spacing_m <= 0 or not math.isfinite(spacing_m):
        raise ValueError("spacing_m must be finite and positive")
    if not layout.walls:
        raise ValueError("Layout must contain walls")
    xs = [p for wall in layout.walls for p in (wall.start.x, wall.end.x)]
    ys = [p for wall in layout.walls for p in (wall.start.y, wall.end.y)]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    rooms = detect_rooms(layout)
    if rooms:
        polygons = [room.polygon for room in rooms]
    else:
        from core.layout import Point as P
        polygons = [(P(xmin, ymin), P(xmax, ymin), P(xmax, ymax), P(xmin, ymax))]
        rooms = [SimpleNamespace(id="room_1", polygon=polygons[0])]
    # Start half a cell in from the extreme bounds, then screen every point.
    gx = np.arange(xmin + spacing_m / 2, xmax - spacing_m / 2 + 1e-9, spacing_m)
    gy = np.arange(ymin + spacing_m / 2, ymax - spacing_m / 2 + 1e-9, spacing_m)
    candidates: list[tuple[float, float]] = []
    for y in gy:
        for x in gx:
            if not any(point_in_polygon((float(x), float(y)), poly, include_boundary=False) for poly in polygons):
                continue
            if not _inside_zone(float(x), float(y), allowed_zones, rooms):
                continue
            # Clearance is measured from the physical wall surface, not just
            # its centreline: reserve requested clearance plus half thickness.
            if any(_point_segment_distance(float(x), float(y), wall) < min_wall_distance_m + float(wall.thickness_m) / 2 - 1e-9 for wall in layout.walls):
                continue
            candidates.append((round(float(x), 3), round(float(y), 3)))
    # Dense houses can have hundreds of legal grid points. Farthest-point
    # downsampling gives a spatially distributed pool for the anytime search.
    candidates = sorted(set(candidates), key=lambda item: (item[1], item[0]))
    if len(candidates) > max_candidates:
        rng = random.Random(seed)
        chosen = [candidates[rng.randrange(len(candidates))]]
        remaining = set(candidates) - set(chosen)
        while remaining and len(chosen) < max_candidates:
            next_point = max(remaining, key=lambda point: (min((point[0]-q[0])**2+(point[1]-q[1])**2 for q in chosen), -point[1], -point[0]))
            chosen.append(next_point); remaining.remove(next_point)
        candidates = sorted(chosen, key=lambda item: (item[1], item[0]))
    return candidates


def _default_router(index: int, template: Router | None, x: float, y: float, *, channel: int | None = None,
                    power: float | None = None) -> Router:
    if template is None:
        band, ant_gain, tx, default_channel = 5.0, 3.0, 18.0, 36 + (index % 4) * 4
        rid = f"optimizer-router-{index + 1}"
    else:
        band, ant_gain, tx, default_channel, rid = template.band_ghz, template.antenna_gain_dbi, template.tx_power_dbm, template.channel, template.id
    ch = int(channel if channel is not None else default_channel)
    # Legal 2.4 GHz channels in v1; 5 GHz channel set supported by the schema.
    if band == 2.4:
        legal = (1, 6, 11)
        if ch not in legal: ch = legal[index % len(legal)]
    else:
        legal = (36, 40, 44, 48, 149, 153, 157, 161)
        if ch not in legal: ch = legal[index % len(legal)]
    return Router(rid, float(x), float(y), float(power if power is not None else tx), float(band), ch, float(ant_gain))


def _router_map(layout: Layout, router: Router, cache: dict[tuple[float, float, float], dict[str, Any]],
                base_power_dbm: float = 18.0) -> dict[str, Any]:
    key = (round(router.x, 3), round(router.y, 3), float(router.band_ghz))
    result = cache.get(key)
    if result is None:
        base = replace(router, tx_power_dbm=base_power_dbm, antenna_gain_dbi=3.0)
        inferred = predict_rssi(layout, base, allow_physics_fallback=True)
        result = {"rssi": np.asarray(inferred.rssi_dbm, dtype=np.float32),
                  "x": inferred.x_coords_m, "y": inferred.y_coords_m,
                  "cell": float(inferred.cell_size_m), "method": inferred.method,
                  "fallback_reason": inferred.fallback_reason}
        cache[key] = result
    offset = (float(router.tx_power_dbm) - base_power_dbm) + (float(router.antenna_gain_dbi) - 3.0)
    if abs(offset) < 1e-12:
        return result
    return {**result, "rssi": result["rssi"] + offset}


def _make_propagation(layout: Layout, routers: Sequence[Router], maps: dict[str, dict[str, Any]]) -> SimpleNamespace:
    per_router = {}
    ids = tuple(router.id for router in routers)
    for router in routers:
        item = maps[router.id]
        per_router[router.id] = SimpleNamespace(rssi_dbm=item["rssi"], x_coords_m=item["x"], y_coords_m=item["y"])
    stack = np.stack([per_router[rid].rssi_dbm for rid in ids], axis=0)
    best_index = np.argmax(stack, axis=0).astype(np.int16)
    return SimpleNamespace(per_router=per_router, strongest_rssi_dbm=np.max(stack, axis=0),
                           best_router_index=best_index, router_ids=ids,
                           cell_size_m=float(maps[ids[0]]["cell"]),
                           origin_x_m=float(maps[ids[0]]["x"][0] - maps[ids[0]]["cell"] / 2),
                           origin_y_m=float(maps[ids[0]]["y"][0] - maps[ids[0]]["cell"] / 2))


def _objective(network: Any, routers: Sequence[Router], preset: str) -> float:
    s = network.summary
    coverage = float(s.coverage_percentage)
    p5_component = min(float(s.p5_throughput_mbps) / 25.0, 1.0) * 100.0
    if preset == "max_coverage":
        return 0.92 * coverage + 0.08 * p5_component
    if preset == "min_cost":
        # For a fixed N this prefers lower transmit power and penalizes extra APs
        # when running in find-minimum mode.
        return float(s.health_score) - 7.0 * len(routers) - 0.18 * sum(max(0.0, r.tx_power_dbm - 14.0) for r in routers)
    return 0.55 * coverage + 0.25 * p5_component + 0.20 * float(s.health_score)


def _evaluate(layout: Layout, routers: Sequence[Router], map_cache: dict[tuple[float, float, float], dict[str, Any]],
              *, objective_preset: str, mode: str, physics_cell_size_m: float = 0.5) -> dict[str, Any]:
    candidate_layout = replace(layout, routers=tuple(routers))
    maps: dict[str, dict[str, Any]] = {}
    if mode == "proposal":
        for router in routers:
            maps[router.id] = _router_map(layout, router, map_cache)
        propagation = _make_propagation(candidate_layout, routers, maps)
        actual_methods = {maps[r.id]["method"] for r in routers}
    else:
        propagation = predict_multi_router(candidate_layout, cell_size_m=physics_cell_size_m, shadow_sigma_db=0.0)
        actual_methods = {"physics"}
    network = analyze_network(candidate_layout, propagation, cell_size_m=propagation.cell_size_m)
    return {"score": float(_objective(network, routers, objective_preset)),
            "metrics": network.summary.to_dict(), "network": network,
            "layout": candidate_layout, "methods": sorted(actual_methods)}


def _state_to_routers(state: Sequence[tuple[int, int, int]], positions: Sequence[tuple[float, float]],
                      templates: Sequence[Router | None]) -> list[Router]:
    routers = []
    for i, (pos_index, power_index, channel_index) in enumerate(state):
        x, y = positions[pos_index]
        template = templates[i]
        band = template.band_ghz if template else 5.0
        channels = (1, 6, 11, 14) if band == 2.4 else (36, 40, 44, 48, 149, 153, 157, 161)
        powers = (12.0, 16.0, 20.0, 24.0)
        routers.append(_default_router(i, template, x, y, channel=channels[channel_index % len(channels)], power=powers[power_index]))
    return routers


def optimize_layout(layout: Layout, *, router_count: int | None = None, find_minimum: bool = False,
                    max_router_count: int = 6, target_coverage_pct: float = 95.0,
                    allowed_zones: Sequence[Mapping[str, Any]] | None = None,
                    min_wall_distance_m: float = 0.30, objective_preset: str = "balanced",
                    time_budget_s: float = 10.0, seed: int = 20261010,
                    physics_cell_size_m: float = 0.5, progress: Progress | None = None,
                    max_candidates: int | None = None, fine_tune: bool = True,
                    fine_tune_budget_s: float | None = None) -> dict[str, Any]:
    """Optimize AP locations with greedy seeding + simulated annealing.

    ``time_budget_s`` covers proposal search. The mandatory final physics
    verification of the top three AI-scored candidates is reported separately
    and may extend total wall time slightly beyond the search budget.

    When ``fine_tune`` is on (default), the physics winner is then polished by
    :func:`fine_tune_routers` for at most ``fine_tune_budget_s`` seconds
    (default: 30 % of ``time_budget_s``, clamped to 0.2-4 s). Fine-tuning only
    replaces the winner when the physics score goes up.
    """
    if objective_preset not in ("max_coverage", "balanced", "min_cost"):
        raise ValueError("objective_preset must be max_coverage, balanced, or min_cost")
    if not math.isfinite(time_budget_s) or not (0.1 <= time_budget_s <= 120):
        raise ValueError("time_budget_s must be between 0.1 and 120 seconds")
    if not (0 <= min_wall_distance_m <= 5):
        raise ValueError("min_wall_distance_m must be between 0 and 5 metres")
    if not (0 < target_coverage_pct <= 100):
        raise ValueError("target_coverage_pct must be in (0,100]")
    if not layout.routers:
        raise ValueError("Layout needs at least one router to supply radio defaults")
    if fine_tune_budget_s is None:
        fine_tune_budget_s = max(0.2, min(4.0, 0.3 * float(time_budget_s)))
    if not math.isfinite(fine_tune_budget_s) or fine_tune_budget_s < 0:
        raise ValueError("fine_tune_budget_s must be finite and non-negative")
    is_legal = legal_position_checker(layout, min_wall_distance_m=min_wall_distance_m, allowed_zones=allowed_zones)
    fine_tune_reports: list[dict[str, Any]] = []
    # Full legal ~1 m grid (no downsampling) for fine-tuning's relocation moves.
    relocation_points = (candidate_positions(layout, min_wall_distance_m=min_wall_distance_m, spacing_m=1.0,
                                             allowed_zones=allowed_zones, max_candidates=400, seed=seed)
                         if fine_tune else [])
    if find_minimum:
        counts = list(range(1, max(1, int(max_router_count)) + 1))
    else:
        count = int(router_count if router_count is not None else len(layout.routers))
        if not 1 <= count <= 16:
            raise ValueError("router_count must be between 1 and 16")
        counts = [count]
    started = time.perf_counter()
    deadline = started + float(time_budget_s)
    rng = random.Random(int(seed))
    templates: list[Router | None] = [layout.routers[i] if i < len(layout.routers) else None for i in range(max(counts))]
    pool_cap = int(max_candidates if max_candidates is not None else min(28, max(8, int(time_budget_s * 2.5))))
    pool_cap = max(4, min(64, pool_cap))
    positions = candidate_positions(layout, min_wall_distance_m=min_wall_distance_m, spacing_m=max(0.8, min(2.0, min_wall_distance_m * 4.0 + 0.2)),
                                    allowed_zones=allowed_zones, max_candidates=pool_cap, seed=seed)
    if len(positions) < 2:
        raise ValueError("Could not find at least two valid router placement zones; reduce wall clearance or expand allowed zones")
    map_cache: dict[tuple[float, float, float], dict[str, Any]] = {}
    methods_seen: set[str] = set()
    # Precompute proposal maps evenly across bands while preserving budget for
    # annealing. Maps are cached and reused across router-count trials.
    bands = sorted({(templates[i].band_ghz if templates[i] else 5.0) for i in range(max(counts))})
    precompute_target = started + float(time_budget_s) * (0.25 if find_minimum else 0.48)
    progress_data = {"stage": "proposal-map-cache", "elapsed_s": 0.0, "progress_pct": 0.0,
                     "evaluations": 0, "best_score": None, "proposal_engine_requested": "ai"}
    precompute_positions = list(enumerate(positions))
    rng.shuffle(precompute_positions)
    for pi, (x, y) in precompute_positions:
        for band in bands:
            if time.perf_counter() >= precompute_target and len(map_cache) >= max(4, len(bands) * 3):
                break
            template = next((t for t in templates if t is not None and t.band_ghz == band), None)
            router = _default_router(0, template, x, y, power=18.0)
            item = _router_map(layout, router, map_cache)
            methods_seen.add(item["method"])
        progress_data.update({"elapsed_s": round(time.perf_counter()-started, 3),
                              "progress_pct": min(48.0, 48.0*(pi+1)/len(positions)),
                              "evaluations": len(map_cache), "stage": "proposal-map-cache"})
        if progress: progress(dict(progress_data))
        if time.perf_counter() >= precompute_target and len(map_cache) >= max(4, len(bands) * 3):
            break
    available_positions_by_band: dict[float, list[int]] = {}
    for band in bands:
        available_positions_by_band[band] = [idx for idx, (x, y) in enumerate(positions)
                                             if (round(x, 3), round(y, 3), float(band)) in map_cache]
    positions_by_band = {b: ix for b, ix in available_positions_by_band.items() if ix}
    if not positions_by_band or max(len(ix) for ix in positions_by_band.values()) < 2:
        raise ValueError("Time budget was too short to generate legal proposal maps")

    post_precompute_start = time.perf_counter()
    remaining_search_time = max(0.05, deadline - post_precompute_start)
    per_trial_budget = remaining_search_time / len(counts) if find_minimum else remaining_search_time
    best_final: dict[str, Any] | None = None
    best_trial_results: list[dict[str, Any]] = []
    best_target_reached = False
    chosen_count = counts[-1]
    total_evals = 0
    proposal_scores: list[dict[str, Any]] = []

    for count_index, count in enumerate(counts):
        trial_deadline = min(deadline, post_precompute_start + per_trial_budget * (count_index + 1)) if find_minimum else deadline
        available_for_count = time.perf_counter() < trial_deadline
        # Greedy coverage seeding on the proposal maps. New APs prefer positions
        # that cover currently-uncovered cells at -75 dBm while avoiding crowding.
        state: list[tuple[int, int, int]] = []
        current_best = None
        for ap_index in range(count):
            band = templates[ap_index].band_ghz if templates[ap_index] else 5.0
            avail = positions_by_band.get(float(band), list(range(len(positions))))
            avail = [idx for idx in avail if (round(positions[idx][0], 3), round(positions[idx][1], 3), float(band)) in map_cache]
            if not avail:
                avail = list(positions_by_band.get(bands[0], []))
            ranked = []
            for idx in avail:
                x, y = positions[idx]
                if any(math.hypot(x-positions[old[0]][0], y-positions[old[0]][1]) < 1.25 for old in state):
                    continue
                cache_item = map_cache[(round(x, 3), round(y, 3), float(band))]
                rssi = cache_item["rssi"]
                if current_best is None:
                    base = np.full(rssi.shape, -120.0, dtype=np.float32)
                elif rssi.shape != current_best.shape:
                    # Models should emit consistent canvas geometry; align by
                    # refusing incompatible candidates rather than silently mix grids.
                    continue
                else:
                    base = current_best
                gain = int(np.count_nonzero((rssi >= -75.0) & (base < -75.0)))
                ranked.append((gain, -abs(x), -abs(y), idx))
            if not ranked:
                chosen_idx = avail[ap_index % len(avail)]
            else:
                chosen_idx = max(ranked)[-1]
            power_idx = 1  # 16 dBm initial seed; power is varied during annealing.
            channel_choices = (1, 6, 11, 14) if band == 2.4 else (36, 40, 44, 48, 149, 153, 157, 161)
            channel_idx = ap_index % len(channel_choices)
            state.append((chosen_idx, power_idx, channel_idx))
            x, y = positions[chosen_idx]
            item = map_cache[(round(x, 3), round(y, 3), float(band))]
            adjusted = item["rssi"] + (16.0-18.0)
            current_best = adjusted.copy() if current_best is None else np.maximum(current_best, adjusted)
        if not state:
            raise ValueError("Could not seed optimizer candidate")

        state_cache: dict[tuple[tuple[int, int, int], ...], dict[str, Any]] = {}
        def evaluate(s: Sequence[tuple[int, int, int]], mode: str = "proposal") -> dict[str, Any]:
            nonlocal total_evals
            key = tuple(tuple(item) for item in s)
            if mode == "proposal" and key in state_cache:
                return state_cache[key]
            routers = _state_to_routers(s, positions, templates)
            result = _evaluate(layout, routers, map_cache, objective_preset=objective_preset,
                               mode=mode, physics_cell_size_m=physics_cell_size_m)
            total_evals += 1
            if mode == "proposal":
                state_cache[key] = result
                methods_seen.update(result["methods"])
            return result
        current = list(state)
        current_result = evaluate(current)
        top_states: list[tuple[float, tuple[tuple[int, int, int], ...]]] = [(current_result["score"], tuple(current))]
        best_state, best_result = list(current), current_result
        t_start = time.perf_counter()
        temperature = 5.0
        iteration = 0
        last_emit = 0.0
        while time.perf_counter() < trial_deadline:
            proposal = list(current)
            ri = rng.randrange(count)
            old_pos, old_power, old_channel = proposal[ri]
            band = templates[ri].band_ghz if templates[ri] else 5.0
            allowed_pos = positions_by_band.get(float(band), list(range(len(positions))))
            if not allowed_pos:
                break
            action = rng.randrange(3)
            if action == 0:
                new_pos = rng.choice(allowed_pos)
                if any(j != ri and math.hypot(positions[new_pos][0]-positions[pj][0], positions[new_pos][1]-positions[pj][1]) < 1.0 for j,(pj,_,_) in enumerate(proposal)):
                    iteration += 1; continue
                proposal[ri] = (new_pos, old_power, old_channel)
            elif action == 1:
                proposal[ri] = (old_pos, rng.randrange(4), old_channel)
            else:
                channel_count = 4 if band == 2.4 else 8
                proposal[ri] = (old_pos, old_power, rng.randrange(channel_count))
            proposal_result = evaluate(proposal)
            delta = proposal_result["score"] - current_result["score"]
            temp = max(0.15, temperature * (1.0 - (time.perf_counter() - t_start) / max(0.05, trial_deadline - t_start)))
            if delta >= 0 or rng.random() < math.exp(max(-30.0, delta / temp)):
                current, current_result = proposal, proposal_result
            if proposal_result["score"] > best_result["score"]:
                best_state, best_result = list(proposal), proposal_result
            top_states.append((proposal_result["score"], tuple(proposal)))
            top_states.sort(key=lambda item: item[0], reverse=True)
            dedup = []
            seen = set()
            for score, candidate_state in top_states:
                if candidate_state in seen: continue
                dedup.append((score, candidate_state)); seen.add(candidate_state)
                if len(dedup) >= 5: break
            top_states = dedup
            iteration += 1
            if progress and time.perf_counter() - last_emit >= 0.25:
                last_emit = time.perf_counter()
                progress({"stage": "simulated-annealing", "router_count": count,
                          "elapsed_s": round(time.perf_counter()-started, 3),
                          "progress_pct": min(96.0, 48.0+48.0*min(1.0,(time.perf_counter()-t_start)/max(0.001,trial_deadline-t_start))),
                          "evaluations": total_evals, "iteration": iteration,
                          "best_score": round(float(best_result["score"]), 4),
                          "coverage_percentage": round(float(best_result["metrics"]["coverage_percentage"]), 3),
                          "proposal_engine_requested": "ai", "proposal_engine_used": ("onnx_unet" if "onnx_unet" in methods_seen else "physics_fallback")})
            if time.perf_counter() >= trial_deadline: break
        if not top_states:
            top_states = [(best_result["score"], tuple(best_state))]

        # Physics independently re-scores the three strongest unique proposal states.
        verified: list[dict[str, Any]] = []
        for proposal_score, candidate_state in top_states[:3]:
            candidate_routers = _state_to_routers(candidate_state, positions, templates)
            physics_result = _evaluate(layout, candidate_routers, map_cache, objective_preset=objective_preset,
                                       mode="physics", physics_cell_size_m=physics_cell_size_m)
            verified.append({"proposal_score": float(proposal_score), "physics_score": physics_result["score"],
                             "routers": [r.to_dict() for r in candidate_routers],
                             "metrics": physics_result["metrics"], "physics_method": "physics"})
        if not verified:
            raise RuntimeError("No candidate survived physics verification")
        if find_minimum:
            selected = max(verified, key=lambda item: (item["metrics"]["coverage_percentage"] >= target_coverage_pct,
                                                       item["physics_score"]))
        else:
            selected = max(verified, key=lambda item: item["physics_score"])
        if fine_tune and fine_tune_budget_s > 0:
            # Polish the physics winner off the coarse candidate grid.
            tune_started = time.perf_counter()
            start_routers = [Router.from_dict(r) for r in selected["routers"]]
            tuned = fine_tune_routers(layout, start_routers, is_legal=is_legal, objective_preset=objective_preset,
                                      physics_cell_size_m=physics_cell_size_m,
                                      deadline=tune_started + float(fine_tune_budget_s),
                                      relocation_points=relocation_points)
            report = {"router_count": count, "applied": False, "start_physics_score": float(selected["physics_score"]),
                      "trials": int(tuned["trials"]), "relocations": int(tuned["relocations"]),
                      "timed_out": bool(tuned["timed_out"])}
            if tuned["score"] > selected["physics_score"] + 1e-9:
                # Re-verify with the full multi-router physics call before accepting.
                check = _evaluate(layout, tuned["routers"], map_cache, objective_preset=objective_preset,
                                  mode="physics", physics_cell_size_m=physics_cell_size_m)
                keeps_target = (not find_minimum or
                                check["metrics"]["coverage_percentage"] >= target_coverage_pct
                                or selected["metrics"]["coverage_percentage"] < target_coverage_pct)
                if check["score"] > selected["physics_score"] + 1e-9 and keeps_target:
                    selected = {**selected, "physics_score": check["score"], "metrics": check["metrics"],
                                "routers": [r.to_dict() for r in tuned["routers"]], "fine_tuned": True}
                    report["applied"] = True
            report["final_physics_score"] = float(selected["physics_score"])
            report["elapsed_s"] = round(time.perf_counter() - tune_started, 3)
            fine_tune_reports.append(report)
        best_trial_results.append({"router_count": count, **selected, "verified_candidates": verified})
        best_final = best_trial_results[-1]
        chosen_count = count
        best_target_reached = float(selected["metrics"]["coverage_percentage"]) >= target_coverage_pct
        if progress:
            progress({"stage": "physics-verification", "router_count": count,
                      "elapsed_s": round(time.perf_counter()-started, 3), "progress_pct": 99.0,
                      "evaluations": total_evals, "best_score": round(float(selected["physics_score"]), 4),
                      "coverage_percentage": round(float(selected["metrics"]["coverage_percentage"]), 3),
                      "proposal_engine_requested": "ai", "proposal_engine_used": ("onnx_unet" if "onnx_unet" in methods_seen else "physics_fallback")})
        if find_minimum and best_target_reached:
            break
        if not find_minimum or time.perf_counter() >= deadline:
            break

    if best_final is None:
        raise RuntimeError("Optimizer did not produce a physics-verified candidate")
    before_metrics = None
    if layout.routers:
        try:
            before_prop = predict_multi_router(layout, cell_size_m=physics_cell_size_m, shadow_sigma_db=0.0)
            before_metrics = analyze_network(layout, before_prop, cell_size_m=physics_cell_size_m).summary.to_dict()
        except Exception:
            before_metrics = None
    selected_routers = best_final["routers"]
    explanations = []
    for i, router in enumerate(selected_routers):
        x, y = float(router["x"]), float(router["y"])
        explanations.append({"router_id": router["id"], "position_m": {"x": x, "y": y},
                             "reason": f"Placed at ({x:.2f}, {y:.2f}) m in a legal room zone; channel {router['channel']} and {router['tx_power_dbm']:.0f} dBm were selected by the optimizer" + (" and refined by physics fine-tuning." if best_final.get("fine_tuned") else "."),
                             "verification": "physics re-score"})
    total_elapsed = time.perf_counter() - started
    search_finished_at = time.perf_counter()
    result = {"status": "complete", "seed": int(seed), "objective_preset": objective_preset,
              "find_minimum": bool(find_minimum), "target_coverage_pct": float(target_coverage_pct),
              "target_reached": bool(best_target_reached) if find_minimum else None,
              "router_count": int(chosen_count), "routers": selected_routers,
              "physics_score": float(best_final["physics_score"]), "proposal_score": float(best_final["proposal_score"]),
              "before_metrics": before_metrics, "after_metrics": best_final["metrics"],
              "physics_verified": True, "verified_candidates": best_final["verified_candidates"],
              "per_router_explanations": explanations,
              "proposal_engine_requested": "ai",
              "proposal_engine_used": "onnx_unet" if "onnx_unet" in methods_seen else "physics_fallback",
              "proposal_fallback_note": None if "onnx_unet" in methods_seen else "No usable ONNX model was detected; proposal scoring used the documented physics fallback before independent physics verification.",
              "search_budget_s": float(time_budget_s),
              "search_elapsed_s": round(max(0.0, search_finished_at-started), 3),
              "total_elapsed_s": round(total_elapsed, 3), "evaluations": int(total_evals),
              "candidate_position_count": len(positions), "candidate_map_count": len(map_cache),
              "search_method": "greedy_coverage_seeding+simulated_annealing" + ("+physics_fine_tuning" if fine_tune else ""),
              "fine_tuning": fine_tune_reports,
              "router_count_trials": [{"router_count": trial["router_count"], "coverage_percentage": trial["metrics"]["coverage_percentage"],
                                        "health_score": trial["metrics"]["health_score"]} for trial in best_trial_results]}
    if progress:
        progress({"stage": "complete", "progress_pct": 100.0, "elapsed_s": total_elapsed,
                  "evaluations": total_evals, "coverage_percentage": best_final["metrics"]["coverage_percentage"],
                  "proposal_engine_used": result["proposal_engine_used"]})
    return result

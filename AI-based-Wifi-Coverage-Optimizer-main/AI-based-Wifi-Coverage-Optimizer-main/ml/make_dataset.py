"""Create a deterministic, sharded single-router RSSI dataset.

Windows multiprocessing uses an explicit ``spawn`` context and module-level
workers. The script must be invoked behind its ``__main__`` guard (as below).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.layout import Layout, Router
from core.propagation import predict_rssi_grid
from core.presets import PRESET_NAMES, load_preset
from ml.layout_generator import generate_layout

CHANNEL_NAMES = [
    "wall_loss_db", "router_position", "distance_to_router_m",
    "band_ghz", "tx_power_dbm", "cell_size_m",
]
DEFAULT_OUTPUTS = {"fast": ROOT / "datasets" / "wifi_twin_fast",
                   "full": ROOT / "datasets" / "wifi_twin_full"}
GENERATOR_VERSION = 2


def sample_seed(base_seed: int, index: int) -> int:
    """Derive each sample's seed independently of worker order/count."""
    state = np.random.SeedSequence([int(base_seed), int(index)]).generate_state(1, dtype=np.uint32)
    return int(state[0])


def split_layout_ids(layout_ids: Iterable[str], seed: int) -> dict[str, str]:
    """Assign whole layout groups to 80/10/10 splits, never by pixel/sample.

    Repeated layout IDs (for example multiple router examples from one layout)
    are always assigned to the same split. At least three distinct layout IDs
    are required to guarantee non-empty train, validation, and test partitions.
    """
    unique = sorted(set(str(value) for value in layout_ids))
    if len(unique) < 3:
        raise ValueError("At least three unique layouts are required for train/val/test splits")
    shuffled = np.asarray(unique, dtype=object)
    np.random.default_rng(int(seed)).shuffle(shuffled)
    n = len(unique)
    n_val = max(1, int(round(n * 0.10)))
    n_test = max(1, n - int(round(n * 0.80)) - n_val)
    # Exact 80/10/10 for common target sizes and non-empty partitions for small smoke runs.
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train, n_val, n_test = n - 2, 1, 1
    result: dict[str, str] = {}
    for layout_id in shuffled[:n_train]:
        result[str(layout_id)] = "train"
    for layout_id in shuffled[n_train:n_train + n_val]:
        result[str(layout_id)] = "val"
    for layout_id in shuffled[n_train + n_val:]:
        result[str(layout_id)] = "test"
    return result


def _canvas_geometry(layout: Layout, resolution: int, margin_m: float = 0.30) -> tuple[float, tuple[float, float, float, float]]:
    xs = [coordinate for wall in layout.walls for coordinate in (wall.start.x, wall.end.x)]
    ys = [coordinate for wall in layout.walls for coordinate in (wall.start.y, wall.end.y)]
    if not xs or not ys:
        raise ValueError("Cannot rasterize a layout without walls")
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width, height = max_x - min_x, max_y - min_y
    side_m = max(width, height) + 2.0 * margin_m
    cell_size_m = side_m / int(resolution)
    center_x, center_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    low_x = center_x - side_m / 2.0
    low_y = center_y - side_m / 2.0
    # Build maxima from N * cell_size so the simulator requests exactly N cells.
    bounds = (low_x, low_y, low_x + int(resolution) * cell_size_m * (1.0 - 1e-12),
              low_y + int(resolution) * cell_size_m * (1.0 - 1e-12))
    return float(cell_size_m), bounds


def _one_router_layout(layout: Layout, router: Router) -> Layout:
    return replace(layout, routers=(router,))


def _build_sample(layout: Layout, router: Router, resolution: int, seed: int,
                  *, split: str, source: str = "procedural") -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build features + simulator label for one router in one layout."""
    if resolution < 16:
        raise ValueError("resolution must be at least 16 cells")
    single_router_layout = _one_router_layout(layout, router)
    cell_size_m, bounds = _canvas_geometry(single_router_layout, resolution)
    prediction = predict_rssi_grid(
        single_router_layout, router, cell_size_m=cell_size_m, bounds=bounds,
        # Dataset labels stay deterministic and use the physics engine's default model settings.
        shadow_sigma_db=0.0,
    )
    expected_shape = (int(resolution), int(resolution))
    if prediction.rssi_dbm.shape != expected_shape:
        raise RuntimeError(f"Expected canvas {expected_shape}, got {prediction.rssi_dbm.shape}")

    position_map = np.zeros(expected_shape, dtype=np.float32)
    col = int(np.argmin(np.abs(prediction.x_coords_m - router.x)))
    row = int(np.argmin(np.abs(prediction.y_coords_m - router.y)))
    position_map[row, col] = 1.0
    band_map = np.full(expected_shape, float(router.band_ghz), dtype=np.float32)
    tx_map = np.full(expected_shape, float(router.tx_power_dbm), dtype=np.float32)
    cell_map = np.full(expected_shape, cell_size_m, dtype=np.float32)
    features = np.stack((
        prediction.wall_loss_db.astype(np.float32),
        position_map,
        prediction.distance_m.astype(np.float32),
        band_map,
        tx_map,
        cell_map,
    ), axis=0).astype(np.float32, copy=False)
    labels = prediction.rssi_dbm.astype(np.float32, copy=False)

    # Mask the physical outer floor-plan envelope; padded canvas corners do not
    # contribute to training/evaluation loss. Procedural and preset envelopes are rectangular.
    walls = single_router_layout.walls
    xs_for_mask = [coord for wall in walls for coord in (wall.start.x, wall.end.x)]
    ys_for_mask = [coord for wall in walls for coord in (wall.start.y, wall.end.y)]
    xx, yy = np.meshgrid(prediction.x_coords_m, prediction.y_coords_m)
    mask = ((xx >= min(xs_for_mask)) & (xx <= max(xs_for_mask)) &
            (yy >= min(ys_for_mask)) & (yy <= max(ys_for_mask))).astype(np.float32)

    walls = single_router_layout.walls
    meta = dict(single_router_layout.metadata)
    internal_count = int(meta.get("internal_wall_count", max(0, len(walls) - 4)))
    diagonal_count = int(meta.get("diagonal_internal_wall_count", 0))
    xs = [coord for wall in walls for coord in (wall.start.x, wall.end.x)]
    ys = [coord for wall in walls for coord in (wall.start.y, wall.end.y)]
    sample_meta: dict[str, Any] = {
        "layout_id": single_router_layout.layout_id or f"layout-{seed}",
        "router_id": router.id,
        "sample_seed": int(seed),
        "split": split,
        "source": source,
        "band_ghz": float(router.band_ghz),
        "tx_power_dbm": float(router.tx_power_dbm),
        "antenna_gain_dbi": float(router.antenna_gain_dbi),
        "router_x_m": float(router.x),
        "router_y_m": float(router.y),
        "cell_size_m": cell_size_m,
        "resolution": int(resolution),
        "wall_count": len(walls),
        "internal_wall_count": internal_count,
        "diagonal_internal_wall_count": diagonal_count,
        "room_count": int(meta.get("room_count", 0)),
        "layout_width_m": float(max(xs) - min(xs)),
        "layout_height_m": float(max(ys) - min(ys)),
        "rssi_min_dbm": float(np.min(labels)),
        "rssi_p05_dbm": float(np.percentile(labels, 5)),
        "rssi_median_dbm": float(np.median(labels)),
        "rssi_mean_dbm": float(np.mean(labels)),
        "rssi_max_dbm": float(np.max(labels)),
        "wall_loss_mean_db": float(np.mean(prediction.wall_loss_db)),
        "wall_loss_p95_db": float(np.percentile(prediction.wall_loss_db, 95)),
        "layout_json": single_router_layout.to_json(indent=0).strip(),
    }
    return {"X": features, "y": labels, "mask": mask}, sample_meta


def _write_shard_task(task: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe top-level worker: generate and atomically write one shard."""
    split = str(task["split"])
    resolution = int(task["resolution"])
    output_root = Path(task["output_root"])
    jobs = task["jobs"]
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    for job in jobs:
        layout = generate_layout(int(job["seed"]), layout_id=str(job["layout_id"]))
        sample, meta = _build_sample(layout, layout.routers[0], resolution, int(job["seed"]), split=split)
        features.append(sample["X"])
        targets.append(sample["y"])
        masks.append(sample["mask"])
        metas.append(meta)

    split_dir = output_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    filename = str(task["filename"])
    target_path = split_dir / filename
    temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    arrays = _shard_arrays(features, targets, metas, masks)
    with temp_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp_path.replace(target_path)
    return {"split": split, "filename": f"{split}/{filename}", "sample_count": len(metas),
            "file_bytes": target_path.stat().st_size, "samples": metas}


def _shard_arrays(features: list[np.ndarray], targets: list[np.ndarray], metas: list[dict[str, Any]],
                  masks: list[np.ndarray] | None = None) -> dict[str, np.ndarray]:
    def strings(key: str) -> np.ndarray:
        return np.asarray([str(meta[key]) for meta in metas], dtype=np.str_)
    def floats(key: str) -> np.ndarray:
        return np.asarray([float(meta[key]) for meta in metas], dtype=np.float32)
    def ints(key: str) -> np.ndarray:
        return np.asarray([int(meta[key]) for meta in metas], dtype=np.int64)
    arrays = {
        "X": np.stack(features).astype(np.float32, copy=False),
        "y": np.stack(targets).astype(np.float32, copy=False),
        "layout_id": strings("layout_id"),
        "router_id": strings("router_id"),
        "source": strings("source"),
        "layout_json": strings("layout_json"),
        "sample_seed": ints("sample_seed"),
        "band_ghz": floats("band_ghz"),
        "tx_power_dbm": floats("tx_power_dbm"),
        "antenna_gain_dbi": floats("antenna_gain_dbi"),
        "router_x_m": floats("router_x_m"),
        "router_y_m": floats("router_y_m"),
        "cell_size_m": floats("cell_size_m"),
        "wall_count": ints("wall_count"),
        "internal_wall_count": ints("internal_wall_count"),
        "diagonal_internal_wall_count": ints("diagonal_internal_wall_count"),
        "room_count": ints("room_count"),
        "split": strings("split"),
    }
    if masks is not None:
        arrays["mask"] = np.stack(masks).astype(np.float32, copy=False)
    return arrays


def _generate_ood(root: Path, resolution: int, seed: int) -> list[dict[str, Any]]:
    """Write one OOD group per hand-made preset, with one sample per router."""
    all_meta: list[dict[str, Any]] = []
    out_dir = root / "ood"
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(PRESET_NAMES):
        layout = load_preset(name)
        features: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        metas: list[dict[str, Any]] = []
        for router_index, router in enumerate(layout.routers):
            item_seed = sample_seed(seed, index * 100 + router_index)
            sample, meta = _build_sample(layout, router, resolution, item_seed, split="ood", source=f"handmade_preset:{name}")
            features.append(sample["X"])
            targets.append(sample["y"])
            masks.append(sample["mask"])
            metas.append(meta)
        path = out_dir / f"{name}.npz"
        with path.open("wb") as stream:
            np.savez_compressed(stream, **_shard_arrays(features, targets, metas, masks))
        for meta in metas:
            meta["shard_file"] = f"ood/{name}.npz"
            meta["shard_bytes"] = int(path.stat().st_size)
        all_meta.extend(metas)
    return all_meta


def _percentile_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p05": None, "median": None, "mean": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(array)), "p05": float(np.percentile(array, 5)),
            "median": float(np.median(array)), "mean": float(np.mean(array)),
            "p95": float(np.percentile(array, 95)), "max": float(np.max(array))}


def _aggregate_stats(samples: list[dict[str, Any]], *, resolution: int, seed: int,
                     mode: str, elapsed_seconds: float, shard_results: list[dict[str, Any]],
                     output_root: Path, requested_count: int) -> dict[str, Any]:
    generated = [row for row in samples if row["source"] == "procedural"]
    ood = [row for row in samples if row["source"] != "procedural"]
    split_counts = {split: sum(row["split"] == split for row in generated) for split in ("train", "val", "test")}
    all_files = [path for path in output_root.rglob("*.npz")]
    compressed_bytes = sum(path.stat().st_size for path in all_files)
    # Six input planes + RSSI target + optional/now-standard valid-cell mask.
    raw_bytes = len(samples) * (6 + 1 + 1) * resolution * resolution * np.dtype(np.float32).itemsize
    total_walls = sum(int(row["wall_count"]) for row in generated)
    total_internal = sum(int(row["internal_wall_count"]) for row in generated)
    total_diagonal = sum(int(row["diagonal_internal_wall_count"]) for row in generated)
    report = {
        "dataset_format_version": 1,
        "generator_version": GENERATOR_VERSION,
        "mode": mode,
        "seed": int(seed),
        "resolution": int(resolution),
        "requested_generated_layout_count": int(requested_count),
        "generated_sample_count": len(generated),
        "ood_sample_count": len(ood),
        "ood_layout_count": len({row["layout_id"] for row in ood}),
        "split_counts": split_counts,
        "features": [{"name": "wall_loss_db", "units": "dB", "source": "propagation direct-ray wall-loss diagnostic"},
                     {"name": "router_position", "units": "binary cell indicator", "source": "nearest grid cell to router coordinate"},
                     {"name": "distance_to_router_m", "units": "m"},
                     {"name": "band_ghz", "units": "GHz (constant plane)"},
                     {"name": "tx_power_dbm", "units": "dBm (constant plane)"},
                     {"name": "cell_size_m", "units": "m (constant plane)"}],
        "target": {"name": "rssi_dbm", "units": "dBm", "source": "core.propagation.predict_rssi_grid"},
        "loss_mask": {"name": "mask", "shape": [resolution, resolution], "source": "cell centre lies within the layout's outer wall envelope"},
        "channel_order": CHANNEL_NAMES,
        "input_shape_per_sample": [len(CHANNEL_NAMES), resolution, resolution],
        "target_shape_per_sample": [resolution, resolution],
        "split_method": "group-by-layout-id with seeded shuffle; all samples from one layout stay in one split",
        "ood_method": "hand-made examples/presets only; each router is inferred separately, never combined into a multi-router target",
        "seed_policy": "numpy SeedSequence([base_seed, sample_index]); independent of worker scheduling/count",
        "worker_count_reported_by_cli": None,
        "elapsed_seconds": float(elapsed_seconds),
        "generated_samples_per_second": float(len(generated) / elapsed_seconds) if elapsed_seconds > 0 else None,
        "generated_layout_dimensions_m": _percentile_summary([max(float(row["layout_width_m"]), float(row["layout_height_m"])) for row in generated]),
        "rooms_per_layout": _percentile_summary([float(row["room_count"]) for row in generated]),
        "walls_per_layout": _percentile_summary([float(row["wall_count"]) for row in generated]),
        "diagonal_fraction_of_internal_walls": float(total_diagonal / total_internal) if total_internal else 0.0,
        "wall_count_total": total_walls,
        "internal_wall_count_total": total_internal,
        "diagonal_internal_wall_count_total": total_diagonal,
        "band_sample_counts": {str(band): sum(float(row["band_ghz"]) == band for row in samples) for band in (2.4, 5.0)},
        "tx_power_dbm": _percentile_summary([float(row["tx_power_dbm"]) for row in samples]),
        "cell_size_m": _percentile_summary([float(row["cell_size_m"]) for row in samples]),
        "per_sample_rssi_min_dbm": _percentile_summary([float(row["rssi_min_dbm"]) for row in samples]),
        "per_sample_rssi_p05_dbm": _percentile_summary([float(row["rssi_p05_dbm"]) for row in samples]),
        "per_sample_rssi_median_dbm": _percentile_summary([float(row["rssi_median_dbm"]) for row in samples]),
        "per_sample_rssi_mean_dbm": _percentile_summary([float(row["rssi_mean_dbm"]) for row in samples]),
        "per_sample_rssi_max_dbm": _percentile_summary([float(row["rssi_max_dbm"]) for row in samples]),
        "per_sample_wall_loss_mean_db": _percentile_summary([float(row["wall_loss_mean_db"]) for row in samples]),
        "estimated_raw_tensor_bytes": int(len(samples) * (len(CHANNEL_NAMES) + 1 + 1) * resolution * resolution * 4),
        "actual_compressed_npz_bytes": int(compressed_bytes),
        "approx_compression_ratio_raw_over_compressed": float(raw_bytes / compressed_bytes) if compressed_bytes else None,
        "shard_count": len(all_files),
        "split_group_leakage_check": "passed" if _no_group_leakage(generated) else "FAILED",
        "caveat": "RSSI summaries are aggregated per-sample image statistics; they are not pooled per-pixel percentiles. Labels are from the synthetic propagation model, not measured RF observations.",
    }
    return report


def _no_group_leakage(samples: list[dict[str, Any]]) -> bool:
    seen: dict[str, str] = {}
    for row in samples:
        lid, split = str(row["layout_id"]), str(row["split"])
        if lid in seen and seen[lid] != split:
            return False
        seen[lid] = split
    return True


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    if seconds < 3600:
        return f"{seconds / 60:.1f} minutes"
    return f"{seconds / 3600:.2f} hours"


def estimate_mode(mode: str, *, seed: int, workers: int = 1, pilot_samples: int = 4) -> dict[str, Any]:
    """Measure a small real pilot and linearly extrapolate full-mode time/size."""
    target_count, resolution = ((2000, 64) if mode == "fast" else (20000, 128))
    durations: list[float] = []
    compressed_sizes: list[int] = []
    for index in range(pilot_samples):
        sample_seed_value = sample_seed(seed, index)
        started = time.perf_counter()
        layout = generate_layout(sample_seed_value, layout_id=f"estimate-{seed}-{index:05d}")
        sample, meta = _build_sample(layout, layout.routers[0], resolution, sample_seed_value, split="pilot")
        buffer = io.BytesIO()
        # Include representative metadata in the compressed-size/time pilot.
        np.savez_compressed(
            buffer, X=sample["X"][None, ...], y=sample["y"][None, ...], mask=sample["mask"][None, ...],
            layout_id=np.asarray([meta["layout_id"]], dtype=np.str_),
            router_id=np.asarray([meta["router_id"]], dtype=np.str_),
            layout_json=np.asarray([meta["layout_json"]], dtype=np.str_),
            band_ghz=np.asarray([meta["band_ghz"]], dtype=np.float32),
            tx_power_dbm=np.asarray([meta["tx_power_dbm"]], dtype=np.float32),
            antenna_gain_dbi=np.asarray([meta["antenna_gain_dbi"]], dtype=np.float32),
            router_x_m=np.asarray([meta["router_x_m"]], dtype=np.float32),
            router_y_m=np.asarray([meta["router_y_m"]], dtype=np.float32),
            cell_size_m=np.asarray([meta["cell_size_m"]], dtype=np.float32),
            sample_seed=np.asarray([meta["sample_seed"]], dtype=np.int64),
        )
        durations.append(time.perf_counter() - started)
        compressed_sizes.append(len(buffer.getvalue()))
    median_seconds = float(statistics.median(durations))
    mean_seconds = float(statistics.mean(durations))
    estimate_seconds = mean_seconds * target_count
    raw_bytes = target_count * (len(CHANNEL_NAMES) + 1 + 1) * resolution * resolution * 4
    estimate = {
        "mode": mode,
        "measurement_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "not reported by platform module",
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
        },
        "pilot_samples": pilot_samples,
        "pilot_resolution": resolution,
        "seed": int(seed),
        "pilot_seconds_per_sample": durations,
        "mean_seconds_per_sample": mean_seconds,
        "median_seconds_per_sample": median_seconds,
        "estimated_single_worker_compute_time_seconds": estimate_seconds,
        "estimated_single_worker_compute_time_human": _format_duration(estimate_seconds),
        "requested_workers": int(workers),
        "idealized_time_at_requested_workers_seconds": estimate_seconds / max(1, int(workers)),
        "idealized_time_at_requested_workers_human": _format_duration(estimate_seconds / max(1, int(workers))),
        "idealized_parallel_estimate_caveat": "The workers-divided result is a theoretical lower-bound illustration only; multiprocessing, serialization, storage, CPU/memory bandwidth, and process startup reduce scaling.",
        "estimated_compressed_dataset_bytes_from_pilot": int(statistics.mean(compressed_sizes) * target_count),
        "pilot_compressed_bytes_per_sample": compressed_sizes,
        "estimated_raw_tensor_bytes": int(raw_bytes),
        "method": "wall-clock timing of procedural generation + simulator + single-sample NPZ compression, then linear extrapolation; not a full dataset run",
    }
    return estimate


def _write_stats_markdown(stats: dict[str, Any], path: Path) -> None:
    splits = stats["split_counts"]
    lines = [
        "# Dataset statistics report", "",
        "These statistics were generated from the actual samples written by this run.", "",
        f"- Mode: `{stats['mode']}`", f"- Seed: `{stats['seed']}`",
        f"- Resolution: `{stats['resolution']}×{stats['resolution']}`",
        f"- Generated samples: `{stats['generated_sample_count']}`",
        f"- Hand-made OOD samples: `{stats['ood_sample_count']}` across `{stats['ood_layout_count']}` layouts",
        f"- Elapsed time: `{_format_duration(stats['elapsed_seconds'])}`",
        f"- Throughput: `{stats['generated_samples_per_second']:.3f} generated samples/s`" if stats["generated_samples_per_second"] is not None else "- Throughput: not available",
        f"- Compressed NPZ bytes: `{stats['actual_compressed_npz_bytes']}`",
        f"- Raw float32 tensor bytes (X + y + valid-cell mask; excludes metadata): `{stats['estimated_raw_tensor_bytes']}`",
        "",
        "## Split counts (generated layouts only)", "",
        "| Split | Samples |", "|---|---:|",
        f"| Train | {splits['train']} |", f"| Validation | {splits['val']} |", f"| Test | {splits['test']} |",
        f"| OOD hand-made | {stats['ood_sample_count']} |", "",
        "## Sampling and signal statistics", "",
        f"- Band counts: `{stats['band_sample_counts']}`",
        f"- TX power distribution (dBm): `{stats['tx_power_dbm']}`",
        f"- Cell size distribution (m): `{stats['cell_size_m']}`",
        f"- Rooms per generated layout: `{stats['rooms_per_layout']}`",
        f"- Walls per generated layout: `{stats['walls_per_layout']}`",
        f"- Diagonal share of internal walls: `{stats['diagonal_fraction_of_internal_walls']:.4f}`",
        f"- Distribution of each sample's median RSSI (dBm): `{stats['per_sample_rssi_median_dbm']}`",
        f"- Distribution of each sample's mean RSSI (dBm): `{stats['per_sample_rssi_mean_dbm']}`",
        f"- Distribution of each sample's mean wall loss (dB): `{stats['per_sample_wall_loss_mean_db']}`",
        "",
        "## Leakage and interpretation", "",
        f"- Layout-group leakage check: **{stats['split_group_leakage_check']}**",
        f"- Split method: {stats['split_method']}.",
        f"- OOD method: {stats['ood_method']}.",
        f"- Compression ratio (raw/compressed): `{stats['approx_compression_ratio_raw_over_compressed']}`.",
        f"- Caveat: {stats['caveat']}", "",
        "The labels are simulator outputs, not measured RSSI. OOD preset samples are stored separately and must not be merged into train/validation/test.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def create_dataset(*, mode: str, seed: int, output: Path, workers: int,
                   shard_size: int = 32, samples_override: int | None = None,
                   resolution_override: int | None = None, overwrite: bool = False,
                   include_ood: bool = True) -> dict[str, Any]:
    target_count, resolution = ((2000, 64) if mode == "fast" else (20000, 128))
    if samples_override is not None:
        target_count = int(samples_override)
    if resolution_override is not None:
        resolution = int(resolution_override)
    if target_count < 3:
        raise ValueError("At least 3 generated samples are required for train/val/test splits")
    if resolution < 16:
        raise ValueError("resolution must be at least 16")
    if workers < 1 or shard_size < 1:
        raise ValueError("workers and shard_size must be positive")
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory is non-empty: {output}; choose another --output or pass --overwrite")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    jobs_by_id: dict[str, dict[str, Any]] = {}
    layout_ids: list[str] = []
    for index in range(target_count):
        layout_id = f"generated-{seed:010d}-{index:07d}"
        layout_ids.append(layout_id)
        jobs_by_id[layout_id] = {"index": index, "seed": sample_seed(seed, index), "layout_id": layout_id}
    assignment = split_layout_ids(layout_ids, seed)

    # Group whole layouts by their assigned split, then shard. Each shard is an independent worker task.
    task_args: list[dict[str, Any]] = []
    shard_counter = {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        split_jobs = [jobs_by_id[lid] for lid in layout_ids if assignment[lid] == split]
        for start in range(0, len(split_jobs), shard_size):
            batch = split_jobs[start:start + shard_size]
            shard_index = shard_counter[split]
            shard_counter[split] += 1
            task_args.append({
                "split": split,
                "resolution": resolution,
                "output_root": str(output),
                "filename": f"shard_{shard_index:05d}.npz",
                "jobs": batch,
            })

    shard_results: list[dict[str, Any]] = []
    if workers == 1:
        for index, task in enumerate(task_args, start=1):
            result = _write_shard_task(task)
            shard_results.append(result)
            if index == len(task_args) or index % max(1, math.ceil(len(task_args) / 20)) == 0:
                print(f"Generated shards: {index}/{len(task_args)}", flush=True)
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            futures = {executor.submit(_write_shard_task, task): task for task in task_args}
            done = 0
            for future in as_completed(futures):
                result = future.result()
                shard_results.append(result)
                done += 1
                if done == len(task_args) or done % max(1, math.ceil(len(task_args) / 20)) == 0:
                    print(f"Generated shards: {done}/{len(task_args)}", flush=True)

    sample_summaries = [row for result in shard_results for row in result["samples"]]
    # Split labels are already encoded by the assigned layout groups; assert before writing metadata.
    if not _no_group_leakage(sample_summaries):
        raise RuntimeError("Internal error: a layout ID leaked across splits")
    ood_summaries = _generate_ood(output, resolution, seed + 918273) if include_ood else []
    sample_summaries.extend(ood_summaries)
    elapsed = time.perf_counter() - started

    stats = _aggregate_stats(sample_summaries, resolution=resolution, seed=seed,
                             mode=mode, elapsed_seconds=elapsed, shard_results=shard_results,
                             output_root=output, requested_count=target_count)
    stats["worker_count_reported_by_cli"] = int(workers)
    stats["shard_size"] = int(shard_size)
    stats["include_ood_presets"] = bool(include_ood)
    stats["ood_preset_names"] = list(PRESET_NAMES) if include_ood else []
    stats["generated_split_ratios"] = {key: (value / target_count) for key, value in stats["split_counts"].items()}
    _write_json(output / "dataset_stats.json", stats)
    _write_stats_markdown(stats, output / "dataset_stats.md")

    manifest = {
        "dataset_format_version": 1,
        "generator_version": GENERATOR_VERSION,
        "mode": mode,
        "seed": int(seed),
        "resolution": int(resolution),
        "generated_sample_count": int(target_count),
        "split_counts": stats["split_counts"],
        "ood_sample_count": len(ood_summaries),
        "channel_order": CHANNEL_NAMES,
        "target": "y: simulator RSSI in dBm",
        "mask_array": "mask: valid floor-envelope cells; square canvas padding excluded from training/evaluation loss",
        "shards": [{"file": item["filename"], "split": item["split"],
                    "samples": item["sample_count"], "bytes": item["file_bytes"]}
                   for item in sorted(shard_results, key=lambda r: (r["split"], r["filename"]))],
        "ood_shards": sorted({row["shard_file"] for row in ood_summaries}),
        "stats_file": "dataset_stats.json",
        "statistics_report": "dataset_stats.md",
        "split_group_leakage_check": stats["split_group_leakage_check"],
    }
    _write_json(output / "manifest.json", manifest)
    print(f"Dataset created at: {output}")
    print(f"Generated: {stats['generated_sample_count']} samples; OOD: {stats['ood_sample_count']}; elapsed: {_format_duration(elapsed)}")
    print(f"Split counts: {stats['split_counts']}; compressed NPZ bytes: {stats['actual_compressed_npz_bytes']}")
    print(f"Statistics: {output / 'dataset_stats.md'}")
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="2,000 generated samples at 64x64")
    modes.add_argument("--full", action="store_true", help="20,000 generated samples at 128x128")
    parser.add_argument("--seed", type=int, default=20261010, help="base random seed (default: 20261010)")
    parser.add_argument("--workers", type=int, default=1, help="spawn-safe worker processes (default: 1)")
    parser.add_argument("--shard-size", type=int, default=32, help="samples per compressed NPZ shard")
    parser.add_argument("--output", type=Path, default=None, help="output directory; mode-specific default under datasets/")
    parser.add_argument("--samples", type=int, default=None, help="override sample count for smoke/custom runs")
    parser.add_argument("--size", type=int, default=None, help="override canvas edge length for smoke/custom runs")
    parser.add_argument("--estimate-only", action="store_true", help="measure a four-sample pilot and extrapolate time/storage; do not create a dataset")
    parser.add_argument("--no-ood", action="store_true", help="skip hand-made preset OOD samples (not recommended for release datasets)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing non-empty output directory")
    args = parser.parse_args(argv)
    args.mode = "full" if args.full else "fast"
    if args.output is None:
        args.output = DEFAULT_OUTPUTS[args.mode]
    else:
        args.output = Path(args.output)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.estimate_only:
        if args.samples is not None or args.size is not None:
            raise SystemExit("--estimate-only uses the selected mode's canonical sample count and resolution; omit --samples/--size")
        report = estimate_mode(args.mode, seed=args.seed, workers=args.workers)
        print(json.dumps(report, indent=2))
        print("NOTE: estimates extrapolate a small measured pilot; they are not a full run or a performance guarantee.")
        return 0
    stats = create_dataset(mode=args.mode, seed=args.seed, output=args.output, workers=args.workers,
                           shard_size=args.shard_size, samples_override=args.samples,
                           resolution_override=args.size, overwrite=args.overwrite,
                           include_ood=not args.no_ood)
    return 0 if stats["split_group_leakage_check"] == "passed" else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())

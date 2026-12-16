"""Evaluate a residual-loss model, baselines, OOD presets, and physics timing.

Reports RMSE/MAE/p90 absolute RSSI error in dB and dead-zone classification F1.
The dead-zone threshold is -85 dBm, matching core.network's ``dead`` class.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.layout import Layout, Point, wall_pieces
from core.propagation import predict_rssi_grid, free_space_path_loss_db, _wall_loss_many, _load_coefficients, _make_grid, _targets_from_axes
from ml.make_dataset import _canvas_geometry
from ml.training_data import DEFAULT_DATASETS, NPZShardDataset, free_space_rssi_dbm, iter_records

DEAD_ZONE_THRESHOLD_DBM = -85.0
FIXED_WALL_LOSS_DB = 5.0
P90_HIST_BINS = 12000
P90_MAX_ERROR_DB = 120.0


def _torch_modules():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing. Install with `python -m pip install -r requirements-ml.txt`.") from exc
    from ml.model import ExcessLossUNet
    return torch, ExcessLossUNet


class Metrics:
    """Streaming metrics; p90 uses a 0.01-dB histogram to bound memory use."""
    def __init__(self) -> None:
        self.count = 0
        self.sum_sq = 0.0
        self.sum_abs = 0.0
        self.tp = self.fp = self.fn = 0
        self.hist = np.zeros(P90_HIST_BINS, dtype=np.int64)
        self.overflow = 0

    def update(self, truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> None:
        valid = np.asarray(mask) > 0.5
        t = np.asarray(truth, dtype=np.float64)[valid]
        p = np.asarray(prediction, dtype=np.float64)[valid]
        finite = np.isfinite(t) & np.isfinite(p)
        t, p = t[finite], p[finite]
        if not len(t):
            return
        err = p - t
        absolute = np.abs(err)
        self.count += int(len(t))
        self.sum_sq += float(np.dot(err, err))
        self.sum_abs += float(absolute.sum())
        truth_dead = t < DEAD_ZONE_THRESHOLD_DBM
        pred_dead = p < DEAD_ZONE_THRESHOLD_DBM
        self.tp += int(np.count_nonzero(truth_dead & pred_dead))
        self.fp += int(np.count_nonzero(~truth_dead & pred_dead))
        self.fn += int(np.count_nonzero(truth_dead & ~pred_dead))
        self.overflow += int(np.count_nonzero(absolute >= P90_MAX_ERROR_DB))
        clipped = np.minimum(absolute, np.nextafter(P90_MAX_ERROR_DB, 0.0))
        self.hist += np.histogram(clipped, bins=P90_HIST_BINS, range=(0, P90_MAX_ERROR_DB))[0]

    def result(self) -> dict[str, Any]:
        f1_den = (2 * self.tp + self.fp + self.fn)
        if self.count:
            rank = max(1, int(math.ceil(0.90 * self.count)))
            index = int(np.searchsorted(np.cumsum(self.hist), rank, side="left"))
            p90 = min((index + 1) * P90_MAX_ERROR_DB / P90_HIST_BINS, P90_MAX_ERROR_DB)
        else:
            p90 = None
        return {
            "pixel_count": self.count,
            "rmse_db": math.sqrt(self.sum_sq / self.count) if self.count else None,
            "mae_db": self.sum_abs / self.count if self.count else None,
            "p90_absolute_error_db": p90,
            "dead_zone_threshold_dbm": DEAD_ZONE_THRESHOLD_DBM,
            "dead_zone_f1": (2.0 * self.tp / f1_den) if f1_den else 1.0,
            "dead_zone_tp": self.tp, "dead_zone_fp": self.fp, "dead_zone_fn": self.fn,
            "p90_histogram_bin_width_db": P90_MAX_ERROR_DB / P90_HIST_BINS,
            "absolute_error_ge_120_db_pixels": self.overflow,
        }


def fit_log_distance_baseline(data_dir: Path, seed: int = 20261010, max_samples_per_layout: int = 256) -> dict[str, float]:
    """Fit excess-loss = intercept + slope*log10(max(distance_m, 1)) on train layouts."""
    rng = np.random.default_rng(seed)
    sum_xx = np.zeros((2, 2), dtype=np.float64)
    sum_xy = np.zeros(2, dtype=np.float64)
    used_pixels = 0
    for record in iter_records(data_dir, "train"):
        valid = np.flatnonzero(record.mask.ravel() > 0.5)
        if not len(valid):
            continue
        if len(valid) > max_samples_per_layout:
            valid = rng.choice(valid, max_samples_per_layout, replace=False)
        distance = record.x[2].ravel()[valid]
        extra = record.excess_loss_db.ravel()[valid]
        log_distance = np.log10(np.maximum(distance, 1.0))
        design = np.column_stack((np.ones(len(valid)), log_distance))
        sum_xx += design.T @ design
        sum_xy += design.T @ extra
        used_pixels += len(valid)
    beta = np.linalg.lstsq(sum_xx, sum_xy, rcond=None)[0]
    return {"intercept_db": float(beta[0]), "slope_db_per_log10_m": float(beta[1]),
            "fit_pixels": used_pixels, "distance_floor_m": 1.0}


def wall_crossing_count_map(record) -> np.ndarray:
    """Count exact ray/WallPiece centreline crossings for N-walls × fixed-dB baseline."""
    layout = Layout.from_json(record.layout_json)
    resolution = record.rssi_dbm.shape[0]
    cell_size, bounds = _canvas_geometry(layout, resolution)
    # Reuse the feature canvas's stored cell size to avoid roundoff differences.
    cell_size = float(record.cell_size_m)
    xmin, ymin, xmax, ymax = bounds
    cols = int(round((xmax - xmin) / cell_size))
    rows = int(round((ymax - ymin) / cell_size))
    xcoords = xmin + (np.arange(cols, dtype=np.float64) + 0.5) * cell_size
    ycoords = ymin + (np.arange(rows, dtype=np.float64) + 0.5) * cell_size
    xx, yy = np.meshgrid(xcoords, ycoords)
    targets = np.column_stack((xx.ravel(), yy.ravel()))
    start = np.asarray([record.router_x_m, record.router_y_m], dtype=np.float64)
    sx, sy = targets[:, 0] - start[0], targets[:, 1] - start[1]
    count = np.zeros(len(targets), dtype=np.float32)
    eps = 1e-10
    for piece in wall_pieces(layout):
        ax, ay = piece.start.x, piece.start.y
        wx, wy = piece.end.x - ax, piece.end.y - ay
        qx, qy = ax - start[0], ay - start[1]
        denom = sx * wy - sy * wx
        nonparallel = np.abs(denom) > eps
        safe = np.where(nonparallel, denom, 1.0)
        t = (qx * wy - qy * wx) / safe
        u = (qx * sy - qy * sx) / safe
        hit = nonparallel & (t > eps) & (t < 1.0 - eps) & (u > eps) & (u < 1.0 - eps)
        count += hit.astype(np.float32)
    if count.size != resolution * resolution:
        # Different float roundoff may make the ceil geometry one cell off; the
        # official dataset's square canvas is still exactly N×N, use axes as built.
        xcoords = xmin + (np.arange(resolution, dtype=np.float64) + 0.5) * cell_size
        ycoords = ymin + (np.arange(resolution, dtype=np.float64) + 0.5) * cell_size
        xx, yy = np.meshgrid(xcoords, ycoords)
        targets = np.column_stack((xx.ravel(), yy.ravel()))
        sx, sy = targets[:, 0] - start[0], targets[:, 1] - start[1]
        count = np.zeros(len(targets), dtype=np.float32)
        for piece in wall_pieces(layout):
            ax, ay = piece.start.x, piece.start.y
            wx, wy = piece.end.x - ax, piece.end.y - ay
            qx, qy = ax - start[0], ay - start[1]
            denom = sx * wy - sy * wx
            nonparallel = np.abs(denom) > eps
            safe = np.where(nonparallel, denom, 1.0)
            t = (qx * wy - qy * wx) / safe
            u = (qx * sy - qy * sx) / safe
            count += (nonparallel & (t > eps) & (t < 1.0 - eps) & (u > eps) & (u < 1.0 - eps)).astype(np.float32)
    return count.reshape((resolution, resolution))


def _predict_extra(model, torch, x: np.ndarray, device) -> np.ndarray:
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)).to(device)
        prediction = model(tensor)[0, 0].detach().cpu().numpy().astype(np.float32)
    return prediction


def evaluate_group(model, torch, device, records, *, logfit: dict[str, float], timing_samples: int,
                   count_wall_baseline: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = {name: Metrics() for name in ("unet", "free_space", "fitted_log_distance", "walls_times_fixed_db")}
    model_times: list[float] = []
    physics_times: list[float] = []
    timing_n = 0
    model.eval()
    for record in records:
        fs = free_space_rssi_dbm(record.x, record.antenna_gain_dbi)
        extra_model = _predict_extra(model, torch, record.x, device)
        pred_model = fs - extra_model
        metrics["unet"].update(record.rssi_dbm, pred_model, record.mask)
        metrics["free_space"].update(record.rssi_dbm, fs, record.mask)
        log_extra = np.maximum(logfit["intercept_db"] + logfit["slope_db_per_log10_m"] * np.log10(np.maximum(record.x[2], 1.0)), 0.0)
        metrics["fitted_log_distance"].update(record.rssi_dbm, fs - log_extra, record.mask)
        if count_wall_baseline:
            wall_counts = wall_crossing_count_map(record)
            metrics["walls_times_fixed_db"].update(record.rssi_dbm, fs - wall_counts * FIXED_WALL_LOSS_DB, record.mask)
        if timing_n < timing_samples:
            # Time only model forward pass. Physics time measures a complete
            # vectorized simulator call on the same layout/grid, not feature prep.
            with torch.no_grad():
                tensor = torch.from_numpy(np.ascontiguousarray(record.x[None], dtype=np.float32)).to(device)
                if timing_n == 0:
                    _ = model(tensor)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(3):
                    _ = model(tensor)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                model_times.append((time.perf_counter() - t0) * 1000.0 / 3.0)
            try:
                layout = Layout.from_json(record.layout_json)
                _, bounds = _canvas_geometry(layout, record.rssi_dbm.shape[0])
                t0 = time.perf_counter()
                _ = predict_rssi_grid(layout, router=record.router_id, cell_size_m=record.cell_size_m,
                                      bounds=bounds, shadow_sigma_db=0.0)
                physics_times.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                # Report a missing physics timing as unavailable, not fabricated.
                pass
            timing_n += 1
    timings = {
        "samples_timed": timing_n,
        "unet_forward_ms_median": float(np.median(model_times)) if model_times else None,
        "unet_forward_ms_mean": float(np.mean(model_times)) if model_times else None,
        "physics_simulator_ms_median": float(np.median(physics_times)) if physics_times else None,
        "physics_simulator_ms_mean": float(np.mean(physics_times)) if physics_times else None,
        "timing_scope": "U-Net forward only versus full core.propagation.predict_rssi_grid call; excludes NPZ load and ML input feature construction.",
    }
    return {name: meter.result() for name, meter in metrics.items()}, timings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "evaluation.json")
    parser.add_argument("--timing-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args(argv)
    mode = "full" if args.full else "fast"
    data_dir = args.data_dir or ROOT / DEFAULT_DATASETS[mode]
    if not data_dir.exists():
        parser.error(f"Dataset path not found: {data_dir}")
    torch, ExcessLossUNet = _torch_modules()
    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(device_name)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    base = int(checkpoint.get("base_channels", 8))
    model = ExcessLossUNet(base_channels=base).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logfit = fit_log_distance_baseline(data_dir, seed=args.seed)

    # Entire held-out split + entire hand-made preset OOD split; stored output is streamed.
    test_records = iter_records(data_dir, "test")
    ood_records = list(iter_records(data_dir, "ood"))
    test_metrics, test_timing = evaluate_group(model, torch, device, test_records,
        logfit=logfit, timing_samples=args.timing_samples, count_wall_baseline=True)
    ood_metrics, ood_timing = evaluate_group(model, torch, device, ood_records,
        logfit=logfit, timing_samples=min(args.timing_samples, len(ood_records)), count_wall_baseline=True)
    report = {
        "status": "completed", "checkpoint": str(args.checkpoint.resolve()),
        "data_dir": str(data_dir.resolve()), "device": str(device), "torch_version": str(torch.__version__),
        "seed": int(args.seed), "dead_zone_threshold_dbm": DEAD_ZONE_THRESHOLD_DBM,
        "baselines": {"free_space_only": "zero excess path loss",
                      "fitted_log_distance": "train-fitted intercept + slope*log10(max(distance_m, 1))",
                      "N_walls_times_fixed_dB": f"exact centreline wall crossings × fixed {FIXED_WALL_LOSS_DB:.1f} dB per crossing"},
        "log_distance_fit": logfit,
        "metrics": {"held_out_layouts_test": test_metrics, "handmade_presets_ood": ood_metrics},
        "timings": {"held_out_test": test_timing, "handmade_presets_ood": ood_timing},
        "limitations": ["Labels are synthetic core.propagation simulator outputs, not measured RF observations.",
                        "The room mask excludes rectangular canvas padding; it is not a per-room occupancy map.",
                        "P90 is computed from a 0.01 dB histogram and therefore quantized to the bin width.",
                        "Timing compares the model forward only against a full physics simulator call; online feature construction is not included."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = ["# wifi_twin model evaluation", "", f"- Checkpoint: `{args.checkpoint}`", f"- Device: `{device}`", "",
          "## Held-out generated layouts", "", "| Model/baseline | RMSE (dB) | MAE (dB) | P90 absolute error (dB) | Dead-zone F1 |",
          "|---|---:|---:|---:|---:|"]
    for name, values in test_metrics.items():
        md.append(f"| {name} | {values['rmse_db']:.3f} | {values['mae_db']:.3f} | {values['p90_absolute_error_db']:.3f} | {values['dead_zone_f1']:.4f} |")
    md += ["", "## Hand-made preset OOD test", "", "| Model/baseline | RMSE (dB) | MAE (dB) | P90 absolute error (dB) | Dead-zone F1 |", "|---|---:|---:|---:|---:|"]
    for name, values in ood_metrics.items():
        md.append(f"| {name} | {values['rmse_db']:.3f} | {values['mae_db']:.3f} | {values['p90_absolute_error_db']:.3f} | {values['dead_zone_f1']:.4f} |")
    md += ["", "## Inference timing", "", "```json", json.dumps(report["timings"], indent=2), "```", "",
           "Metrics are against synthetic simulator labels. Do not treat them as real-world RF accuracy."]
    args.output.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "test_metrics": test_metrics,
                      "ood_metrics": ood_metrics, "timings": report["timings"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

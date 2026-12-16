"""Train the compact residual-loss U-Net for wifi_twin.

Examples:
  python -m ml.train --fast --device cpu --seed 20261010
  python -m ml.train --full --device cuda --seed 20261010
  python -m ml.train --smoke-test

The model predicts non-negative excess path loss (dB) relative to free-space
RSSI. Only valid floor-plan envelope cells contribute to the masked loss.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
import time
import traceback
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.training_data import DEFAULT_DATASETS, NPZShardDataset, iter_records


def _torch_modules():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Sampler
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing. Install it with: python -m pip install -r requirements-ml.txt") from exc
    from ml.model import ExcessLossUNet
    return torch, nn, DataLoader, Sampler, ExcessLossUNet


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch, _, _, _, _ = _torch_modules()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def masked_mse(prediction, target, mask):
    torch, _, _, _, _ = _torch_modules()
    weights = mask.to(dtype=prediction.dtype)
    return (((prediction - target) ** 2) * weights).sum() / weights.sum().clamp_min(1.0)


def augment_batch(torch, features, targets, masks, *, enabled: bool):
    """Apply flips/quarter-turn rotations consistently to all raster channels.

    Only exact 90-degree rotations and reflections are used. Distance, wall-loss,
    constant band/TX/cell-size planes, router indicator, target and mask transform
    together; no interpolation or fabricated angles are introduced.
    """
    if not enabled:
        return features, targets, masks
    out_x, out_y, out_m = [], [], []
    # Draw every transform in one tensor to avoid one GPU/CPU sync per random bit.
    choices = torch.randint(0, 2, (features.shape[0], 4), device=features.device).tolist()
    for index, (rotate_bit_a, rotate_bit_b, flip_x_bit, flip_y_bit) in enumerate(choices):
        x, y, mask = features[index], targets[index], masks[index]
        # Two bits select 0/90/180/270 degrees; the other two independently
        # select horizontal and vertical reflections, with one host sync per batch.
        k = int(rotate_bit_a) * 2 + int(rotate_bit_b)
        if k:
            x, y, mask = torch.rot90(x, k, dims=(-2, -1)), torch.rot90(y, k, dims=(-2, -1)), torch.rot90(mask, k, dims=(-2, -1))
        if int(flip_x_bit):
            x, y, mask = torch.flip(x, dims=(-1,)), torch.flip(y, dims=(-1,)), torch.flip(mask, dims=(-1,))
        if int(flip_y_bit):
            x, y, mask = torch.flip(x, dims=(-2,)), torch.flip(y, dims=(-2,)), torch.flip(mask, dims=(-2,))
        out_x.append(x)
        out_y.append(y)
        out_m.append(mask)
    return torch.stack(out_x), torch.stack(out_y), torch.stack(out_m)


class ShardBatchSampler:
    """Yield batches drawn from a single NPZ shard to avoid repeated decompression."""
    def __init__(self, dataset, batch_size: int, seed: int, *, shuffle: bool) -> None:
        self.dataset, self.batch_size, self.seed, self.shuffle = dataset, int(batch_size), int(seed), bool(shuffle)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        group_order = np.arange(len(self.dataset.groups))
        if self.shuffle:
            rng.shuffle(group_order)
        for group_index in group_order:
            group = np.asarray(self.dataset.groups[int(group_index)], dtype=np.int64).copy()
            if self.shuffle:
                rng.shuffle(group)
            for start in range(0, len(group), self.batch_size):
                yield group[start:start + self.batch_size].tolist()

    def __len__(self) -> int:
        return sum(math.ceil(len(group) / self.batch_size) for group in self.dataset.groups)


def _batch_metrics(torch, model, loader, device) -> tuple[float, int]:
    model.eval()
    sum_sq = 0.0
    count = 0
    with torch.no_grad():
        for features, targets, masks in loader:
            features = features.to(device=device, dtype=torch.float32, non_blocking=True)
            targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
            masks = masks.to(device=device, dtype=torch.float32, non_blocking=True)
            pred = model(features)
            squared = ((pred - targets) ** 2) * masks
            sum_sq += float(squared.sum().item())
            count += int(masks.sum().item())
    return (math.sqrt(sum_sq / max(1, count)), count)


def train(*, mode: str, data_dir: Path, output_dir: Path, seed: int,
          epochs: int | None, batch_size: int | None, patience: int,
          device_name: str, loader_workers: int, base_channels: int,
          augment: bool = True) -> dict[str, Any]:
    torch, _, DataLoader, _, ExcessLossUNet = _torch_modules()
    if patience < 1 or loader_workers < 0 or base_channels < 4 or base_channels % 4:
        raise ValueError("patience must be >=1, loader_workers >=0, and base_channels a multiple of 4 >=4")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be >=1")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be >=1")
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset not found at {data_dir}. Generate it first with `python ml/make_dataset.py --{mode} --seed {seed}`")
    if not (data_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Missing {data_dir / 'manifest.json'}; use a dataset from ml/make_dataset.py")
    train_ds = NPZShardDataset(data_dir, "train")
    val_ds = NPZShardDataset(data_dir, "val")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Training and validation splits must both contain samples")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false. Use --device cpu or install a CUDA-enabled PyTorch build.")
    device = torch.device(device_name)
    seed_everything(seed)
    # Small batch and compact base width keep --fast practical on CPU-only laptops.
    if batch_size is None:
        batch_size = 16 if mode == "fast" else 32
    if epochs is None:
        epochs = 25 if mode == "fast" else 60
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    train_sampler = ShardBatchSampler(train_ds, batch_size, seed, shuffle=True)
    val_sampler = ShardBatchSampler(val_ds, batch_size, seed + 101, shuffle=False)
    use_pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=loader_workers,
                              pin_memory=use_pin, persistent_workers=loader_workers > 0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=loader_workers,
                            pin_memory=use_pin, persistent_workers=loader_workers > 0)

    model = ExcessLossUNet(base_channels=base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    best_path = out / "best.pt"
    last_path = out / "last.pt"
    config = {"mode": mode, "seed": int(seed), "base_channels": int(base_channels),
              "input_channels": 6, "resolution": int(json.loads((data_dir / "manifest.json").read_text(encoding="utf-8")).get("resolution", 64)),
              "target": "excess_path_loss_db = max(free_space_rssi_dbm - simulator_rssi_dbm, 0)",
              "channel_order": ["wall_loss_db", "router_position", "distance_to_router_m", "band_ghz", "tx_power_dbm", "cell_size_m"],
              "augmentation": "random flips and 0/90/180/270 degree rotations; spatial planes/target/mask transformed together",
              "masked_loss": "mean squared error over physical outer-envelope mask cells only"}
    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        epoch_loss_sum = 0.0
        epoch_mask_cells = 0
        for features, targets, masks in train_loader:
            features = features.to(device=device, dtype=torch.float32, non_blocking=True)
            targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
            masks = masks.to(device=device, dtype=torch.float32, non_blocking=True)
            features, targets, masks = augment_batch(torch, features, targets, masks, enabled=augment)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = masked_mse(prediction, targets, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            cells = int(masks.sum().item())
            epoch_loss_sum += float(loss.item()) * cells
            epoch_mask_cells += cells
        train_rmse = math.sqrt(epoch_loss_sum / max(1, epoch_mask_cells))
        val_rmse, val_cells = _batch_metrics(torch, model, val_loader, device)
        scheduler.step(val_rmse)
        row = {"epoch": float(epoch), "train_rmse_excess_loss_db": float(train_rmse),
               "val_rmse_excess_loss_db": float(val_rmse), "learning_rate": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        checkpoint = {"model_state_dict": model.state_dict(), "model_version": "wifi-twin-excess-loss-unet-v1",
                      "base_channels": int(base_channels), "input_channels": 6,
                      "epoch": epoch, "val_rmse_excess_loss_db": val_rmse,
                      "seed": int(seed), "mode": mode, "config": config,
                      "history": history, "torch_version": str(torch.__version__)}
        torch.save(checkpoint, last_path)
        if val_rmse < best_val - 1e-5:
            best_val = val_rmse
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
        print(f"epoch {epoch:03d}/{epochs} train_RMSE={train_rmse:.3f} dB val_RMSE={val_rmse:.3f} dB lr={optimizer.param_groups[0]['lr']:.2g}", flush=True)
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch} with val RMSE {best_val:.3f} dB", flush=True)
            break
    elapsed = time.perf_counter() - started
    report = {"status": "completed", "mode": mode, "seed": seed, "dataset_dir": str(data_dir.resolve()),
              "output_dir": str(out), "device": str(device), "torch_version": str(torch.__version__),
              "train_samples": len(train_ds), "validation_samples": len(val_ds),
              "epochs_requested": int(epochs), "epochs_run": len(history), "best_epoch": best_epoch,
              "best_val_rmse_excess_loss_db": float(best_val), "validation_mask_cells": val_cells,
              "elapsed_seconds": elapsed, "history": history, "best_checkpoint": str(best_path),
              "last_checkpoint": str(last_path), "config": config,
              "note": "Synthetic physics-simulator labels; validate on measured sites before real-world use."}
    (out / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "training_report.md").write_text(_report_markdown(report), encoding="utf-8")
    print(f"Best checkpoint: {best_path}\nTraining report: {out / 'training_report.md'}", flush=True)
    return report


def _report_markdown(report: dict[str, Any]) -> str:
    return ("# Training report\n\n"
            f"- Status: {report['status']}\n- Mode: {report['mode']}\n- Device: {report['device']}\n"
            f"- Seed: {report['seed']}\n- Train samples: {report['train_samples']}\n"
            f"- Validation samples: {report['validation_samples']}\n- Epochs run: {report['epochs_run']}\n"
            f"- Best epoch: {report['best_epoch']}\n- Best validation excess-loss RMSE: {report['best_val_rmse_excess_loss_db']:.4f} dB\n"
            f"- Elapsed: {report['elapsed_seconds']:.1f} seconds\n\n"
            "Targets are generated by wifi_twin's propagation simulator, not calibrated measured RF observations.\n")


def run_smoke_test(report_path: Path) -> dict[str, Any]:
    """One-batch training/checkpoint/ONNX/ONNX Runtime roundtrip for user's machine."""
    required = ("torch", "onnx", "onnxruntime")
    versions: dict[str, str] = {}
    missing: list[str] = []
    import importlib.metadata
    for package in required:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"smoke_test": "wifi_twin_ml_smoke_v1", "python": platform.python_version(),
                              "platform": platform.platform(), "package_versions": versions,
                              "missing_packages": missing, "checks": {}, "status": "failed"}
    if missing:
        report["message"] = "Install missing packages with: python -m pip install -r requirements-ml.txt"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Smoke-test report written to: {report_path}")
        return report

    started = time.perf_counter()
    try:
        # Keep all ML imports inside the guarded section: broken package installs
        # should still produce a diagnostic JSON file with the full traceback.
        torch, _, _, _, ExcessLossUNet = _torch_modules()
        import onnx
        import onnxruntime as ort
        from ml.export_onnx import export_checkpoint_to_onnx

        seed_everything(112358)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        model = ExcessLossUNet(base_channels=4).to(device)
        model.train()
        features = torch.zeros((2, 6, 32, 32), dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(torch.arange(32, device=device), torch.arange(32, device=device), indexing="ij")
        features[:, 0] = ((xx + yy) % 8).float() * 1.5
        features[:, 1, 16, 16] = 1.0
        features[:, 2] = torch.sqrt((xx.float() - 16) ** 2 + (yy.float() - 16) ** 2) * 0.25
        features[:, 3] = 2.4
        features[:, 4] = 18.0
        features[:, 5] = 0.25
        target = torch.full((2, 1, 32, 32), 8.0, dtype=torch.float32, device=device)
        mask = torch.ones_like(target)
        mask[:, :, :2, :] = 0
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_mse(model(features), target, mask)
        loss.backward()
        optimizer.step()
        report["checks"]["forward_backward"] = {"status": "passed", "masked_loss": float(loss.item()), "device": str(device)}

        with tempfile.TemporaryDirectory(prefix="wifi_twin_smoke_") as temp:
            temp_path = Path(temp)
            checkpoint_path = temp_path / "smoke.pt"
            torch.save({"model_state_dict": model.state_dict(), "base_channels": 4,
                        "input_channels": 6, "epoch": 1, "mode": "smoke",
                        "config": {"resolution": 32}, "model_version": "wifi-twin-excess-loss-unet-v1"}, checkpoint_path)
            exported = temp_path / "smoke.onnx"
            export_info = export_checkpoint_to_onnx(checkpoint_path, exported, verify=True, sample_size=32)
            checked = onnx.load(str(exported))
            onnx.checker.check_model(checked)
            report["checks"]["checkpoint_roundtrip"] = {"status": "passed", "bytes": checkpoint_path.stat().st_size}
            report["checks"]["onnx_export_and_onnxruntime"] = {"status": "passed", **export_info,
                                                              "onnx_opset": checked.opset_import[0].version,
                                                              "onnxruntime_version": ort.__version__}
        report["status"] = "passed"
        report["elapsed_seconds"] = time.perf_counter() - started
        report["message"] = "Copy this JSON report and the complete console output back into the ChatGPT conversation."
    except Exception as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        report["elapsed_seconds"] = time.perf_counter() - started
        report["message"] = "Paste this report, the full console output, and any displayed traceback back into the ChatGPT conversation."
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Smoke-test report written to: {report_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast", action="store_true", help="train for the 64x64 dataset; CPU-friendly defaults")
    modes.add_argument("--full", action="store_true", help="train for the 128x128 dataset; GPU-friendly defaults")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--loader-workers", type=int, default=0, help="DataLoader workers; use 0 for easiest Windows debugging")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="run one-batch train/checkpoint/ONNX/ORT verification")
    parser.add_argument("--report", type=Path, default=ROOT / "ml_smoke_report.json", help="smoke-test JSON report path")
    args = parser.parse_args(argv)
    args.mode = "full" if args.full else "fast"
    if args.data_dir is None:
        args.data_dir = ROOT / DEFAULT_DATASETS[args.mode]
    if args.output_dir is None:
        args.output_dir = ROOT / "models" / args.mode
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        report = run_smoke_test(args.report)
        return 0 if report.get("status") == "passed" else 2
    report = train(mode=args.mode, data_dir=args.data_dir, output_dir=args.output_dir,
                   seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                   patience=args.patience, device_name=args.device, loader_workers=args.loader_workers,
                   base_channels=args.base_channels, augment=not args.no_augment)
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Export a trained excess-loss U-Net to ONNX and verify with ONNX Runtime.

Example:
  python -m ml.export_onnx --checkpoint models/fast/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _dependencies():
    try:
        import torch
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX export needs torch, onnx, and onnxruntime. Install `requirements-ml.txt`.") from exc
    from ml.model import ExcessLossUNet
    return torch, onnx, ort, ExcessLossUNet


def export_checkpoint_to_onnx(checkpoint_path: str | Path, output_path: str | Path,
                              *, verify: bool = True, sample_size: int | None = None) -> dict[str, Any]:
    torch, onnx, ort, ExcessLossUNet = _dependencies()
    checkpoint_path, output_path = Path(checkpoint_path), Path(output_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    base_channels = int(checkpoint.get("base_channels", 8))
    config = checkpoint.get("config", {})
    size = int(sample_size or config.get("resolution", 128))
    if size < 16 or size % 4:
        raise ValueError("ONNX sample_size must be >=16 and divisible by 4")
    model = ExcessLossUNet(base_channels=base_channels).cpu().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    dummy = torch.zeros((1, 6, size, size), dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(output_path), export_params=True, opset_version=17,
        do_constant_folding=True, input_names=["features"], output_names=["excess_path_loss_db"],
        dynamic_axes={"features": {0: "batch"}, "excess_path_loss_db": {0: "batch"}},
        dynamo=False,
    )
    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    metadata = {
        "model_version": str(checkpoint.get("model_version", "wifi-twin-excess-loss-unet-v1")),
        "target": "nonnegative excess path loss in dB relative to free-space RSSI",
        "input_channels": "wall_loss_db,router_position,distance_to_router_m,band_ghz,tx_power_dbm,cell_size_m",
        "input_shape": f"[batch,6,{size},{size}] (fixed H/W; batch dynamic)",
        "resolution": str(size), "base_channels": str(base_channels),
        "checkpoint": checkpoint_path.name,
    }
    del graph.metadata_props[:]
    for key, value in metadata.items():
        item = graph.metadata_props.add()
        item.key, item.value = key, value
    onnx.save(graph, str(output_path))

    verification: dict[str, Any] = {"verified": False, "max_abs_error": None, "mean_abs_error": None}
    if verify:
        runtime = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(6013)
        inputs = rng.standard_normal((2, 6, size, size)).astype(np.float32)
        # Use plausible channel ranges as well as random spatial patterns.
        inputs[:, 0] = np.abs(inputs[:, 0]) * 8.0
        inputs[:, 1] = 0.0
        inputs[:, 1, size // 2, size // 2] = 1.0
        inputs[:, 2] = np.abs(inputs[:, 2]) * 10.0
        inputs[:, 3] = rng.choice(np.asarray([2.4, 5.0], dtype=np.float32), size=(2, 1, 1))
        inputs[:, 4] = 18.0
        inputs[:, 5] = 0.25
        with torch.no_grad():
            expected = model(torch.from_numpy(inputs)).cpu().numpy()
        actual = runtime.run(["excess_path_loss_db"], {"features": inputs})[0]
        difference = np.abs(expected - actual)
        maximum = float(difference.max())
        mean = float(difference.mean())
        verified = bool(np.allclose(expected, actual, rtol=1e-4, atol=1e-4))
        verification = {"verified": verified, "max_abs_error": maximum, "mean_abs_error": mean,
                        "tolerance": {"rtol": 1e-4, "atol": 1e-4}, "test_input_shape": list(inputs.shape)}
        if not verified:
            raise RuntimeError(f"ONNX Runtime output mismatch (max abs error {maximum:.6g})")
    report = {"status": "completed", "checkpoint": str(checkpoint_path.resolve()),
              "onnx_path": str(output_path.resolve()), "onnx_bytes": output_path.stat().st_size,
              "opset": 17, "metadata": metadata, "verification": verification,
              "onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__,
              "torch_version": str(torch.__version__)}
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=None, help="default: resolution recorded in checkpoint")
    parser.add_argument("--skip-verify", action="store_true", help="export without comparing to ONNX Runtime")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    if args.output is None:
        checkpoint_data = None
        # Inspect the checkpoint's declared mode to pick a descriptive default filename.
        try:
            torch, _, _, _ = _dependencies()
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception:
            pass
        mode = str(checkpoint_data.get("mode", "fast")) if isinstance(checkpoint_data, dict) else "fast"
        args.output = checkpoint.parent / f"wifi_twin_{mode}.onnx"
    report = export_checkpoint_to_onnx(checkpoint, args.output, verify=not args.skip_verify,
                                        sample_size=args.sample_size)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

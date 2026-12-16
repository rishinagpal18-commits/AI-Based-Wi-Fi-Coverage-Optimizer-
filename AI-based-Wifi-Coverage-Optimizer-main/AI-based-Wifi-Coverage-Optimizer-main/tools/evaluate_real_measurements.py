#!/usr/bin/env python3
"""Evaluate a real measurement CSV against the physics model.

This utility deliberately stays lightweight: it does not require a trained ML
model, only the core geometry and the same free-space assumptions used by the
project's propagation engine.

Example:
    python tools/evaluate_real_measurements.py data/measurement_template.csv \
        --layout examples/presets/2bhk.json --router-id router-1 --output reports/measurement_eval.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.layout import Layout


def _first(row: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = row.get(key)
        if value is None or str(value).strip() == "":
            continue
        return value
    return default


def _normalise_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {source} is missing a header row")
        fieldnames = {str(name).strip() for name in reader.fieldnames if name is not None}
        required = {"x", "y", "rssi_dbm"}
        if not required.issubset(fieldnames):
            # Accept the room-survey naming convention used by the project docs.
            if {"x_m", "y_m", "measured_rssi_dbm"}.issubset(fieldnames):
                pass
            else:
                raise ValueError(
                    "CSV must include x/y and rssi_dbm (or x_m/y_m and measured_rssi_dbm)."
                )
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            clean = {}
            for key, value in row.items():
                clean[str(key).strip()] = value.strip() if isinstance(value, str) else value
            x_value = _first(clean, "x_m", "x", "x_coord_m")
            y_value = _first(clean, "y_m", "y", "y_coord_m")
            rssi_value = _first(clean, "rssi_dbm", "measured_rssi_dbm", "rssi")
            if x_value is None or y_value is None or rssi_value is None:
                raise ValueError(f"Row {index} is missing coordinates or RSSI values")
            try:
                x = float(x_value)
                y = float(y_value)
                measured = float(rssi_value)
            except ValueError as exc:  # pragma: no cover - defensive CLI validation
                raise ValueError(f"Row {index} has non-numeric coordinates or RSSI values") from exc
            if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(measured):
                raise ValueError(f"Row {index} contains non-finite coordinates or RSSI values")
            clean["x"] = x
            clean["y"] = y
            clean["rssi_dbm"] = measured
            clean["band_ghz"] = _first(clean, "band_ghz", "band", "frequency_ghz", default=2.4)
            clean["tx_power_dbm"] = _first(clean, "tx_power_dbm", "tx_dbm", default=20.0)
            clean["antenna_gain_dbi"] = _first(clean, "antenna_gain_dbi", "gain_dbi", default=0.0)
            clean["router_id"] = _first(clean, "router_id", "ap_id", "ssid", "access_point", default="router-1")
            clean["distance_m"] = _first(clean, "distance_m", default=None)
            clean["wall_loss_db"] = _first(clean, "wall_loss_db", default=0.0)
            rows.append(clean)
    if not rows:
        raise ValueError(f"CSV {source} has no usable measurement rows")
    return rows


def _router_position(layout: Layout | None, router_id: str | None) -> tuple[float, float] | None:
    if layout is None:
        return None
    router = None
    for candidate in layout.routers:
        if router_id is not None and str(candidate.id) == str(router_id):
            router = candidate
            break
    if router is None and layout.routers:
        router = layout.routers[0]
    if router is None:
        return None
    return float(router.x), float(router.y)


def _free_space_prediction(row: dict[str, Any], router_xy: tuple[float, float] | None = None) -> float:
    x = float(row["x"])
    y = float(row["y"])
    band = float(_first(row, "band_ghz", "band", "frequency_ghz", default=2.4))
    tx_power = float(_first(row, "tx_power_dbm", "tx_dbm", default=20.0))
    gain = float(_first(row, "antenna_gain_dbi", "gain_dbi", default=0.0))
    if router_xy is not None:
        distance = math.hypot(x - router_xy[0], y - router_xy[1])
    else:
        explicit = _first(row, "distance_m", default=None)
        if explicit is not None:
            distance = float(explicit)
        else:
            distance = 1.0
    if distance <= 0:
        distance = 0.5
    wall_loss = float(_first(row, "wall_loss_db", default=0.0))
    path_loss_db = 32.44 + 20.0 * math.log10(distance) + 20.0 * math.log10(band)
    return tx_power + gain - path_loss_db - wall_loss


def summarize(rows: list[dict[str, Any]], layout: Layout | None = None, router_id: str | None = None) -> dict[str, Any]:
    router_xy = _router_position(layout, router_id)
    predictions = []
    measured = []
    errors = []
    for row in rows:
        predicted = _free_space_prediction(row, router_xy=router_xy)
        measured_value = float(row["rssi_dbm"])
        prediction_error = measured_value - predicted
        predictions.append(predicted)
        measured.append(measured_value)
        errors.append(prediction_error)
    array = np.asarray(errors, dtype=np.float64)
    return {
        "sample_count": len(rows),
        "router_id": router_id or rows[0].get("router_id", "router-1"),
        "mean_abs_error_db": float(np.mean(np.abs(array))),
        "rmse_db": float(np.sqrt(np.mean(np.square(array)))),
        "mean_bias_db": float(np.mean(array)),
        "mean_measured_dbm": float(np.mean(np.asarray(measured, dtype=np.float64))),
        "mean_predicted_dbm": float(np.mean(np.asarray(predictions, dtype=np.float64))),
        "errors_db": errors,
        "measured_dbm": measured,
        "predicted_dbm": predictions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate measured RSSI samples against the physics baseline.")
    parser.add_argument("csv", help="CSV file containing survey rows.")
    parser.add_argument("--layout", help="Optional floor-plan JSON file, used to resolve router positions.")
    parser.add_argument("--router-id", default=None, help="Router ID to use when the layout contains multiple APs.")
    parser.add_argument("--output", default=None, help="Optional output JSON path for the summary report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = _normalise_rows(args.csv)
    layout = None
    if args.layout:
        layout = Layout.from_json(args.layout)
    summary = summarize(rows, layout=layout, router_id=args.router_id)
    print(
        f"Evaluated {summary['sample_count']} samples; "
        f"MAE={summary['mean_abs_error_db']:.2f} dB, "
        f"RMSE={summary['rmse_db']:.2f} dB, "
        f"bias={summary['mean_bias_db']:.2f} dB"
    )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary JSON to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

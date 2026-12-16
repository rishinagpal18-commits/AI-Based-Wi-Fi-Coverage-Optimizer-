"""Shared NPZ reader, physical free-space residual target, and room mask."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

CHANNEL_NAMES = ["wall_loss_db", "router_position", "distance_to_router_m",
                 "band_ghz", "tx_power_dbm", "cell_size_m"]
DEFAULT_DATASETS = {"fast": "datasets/wifi_twin_fast", "full": "datasets/wifi_twin_full"}


@dataclass
class SampleRecord:
    x: np.ndarray
    rssi_dbm: np.ndarray
    excess_loss_db: np.ndarray
    mask: np.ndarray
    layout_id: str
    router_id: str
    layout_json: str
    band_ghz: float
    tx_power_dbm: float
    antenna_gain_dbi: float
    router_x_m: float
    router_y_m: float
    cell_size_m: float
    source: str
    split: str


def _keys(shard: Any) -> set[str]:
    return set(shard.files) if hasattr(shard, "files") else set(shard.keys())


def _meta_scalar(shard: Any, key: str, index: int, default: Any) -> Any:
    return shard[key][index].item() if key in _keys(shard) else default


def load_npz_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Decompress every member once; numpy NpzFile does not cache member reads."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def room_mask(layout_json: str, resolution: int, cell_size_m: float) -> np.ndarray:
    """Mask the physical floor-plan bounding rectangle, excluding canvas padding.

    The current procedural generator and built-in presets have rectangular outer
    envelopes. For irregular future envelopes this mask should be upgraded to a
    polygon raster; walls and rooms within this envelope remain in the mask.
    """
    payload = json.loads(layout_json)
    xs = [float(point[axis]) for wall in payload["walls"]
          for point in (wall["start"], wall["end"]) for axis in ("x",)]
    ys = [float(point[axis]) for wall in payload["walls"]
          for point in (wall["start"], wall["end"]) for axis in ("y",)]
    if not xs or not ys:
        return np.ones((resolution, resolution), dtype=np.float32)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    side = max(max_x - min_x, max_y - min_y) + 0.6
    center_x, center_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    low_x, low_y = center_x - side / 2.0, center_y - side / 2.0
    cols = low_x + (np.arange(resolution, dtype=np.float64) + 0.5) * cell_size_m
    rows = low_y + (np.arange(resolution, dtype=np.float64) + 0.5) * cell_size_m
    xx, yy = np.meshgrid(cols, rows)
    return ((xx >= min_x) & (xx <= max_x) & (yy >= min_y) & (yy <= max_y)).astype(np.float32)


def free_space_rssi_dbm(x: np.ndarray, antenna_gain_dbi: float) -> np.ndarray:
    """Free-space RSSI baseline matching core.propagation's FSPL equation."""
    distance = np.maximum(np.asarray(x[2], dtype=np.float64), 0.1)
    band = np.asarray(x[3], dtype=np.float64)
    tx_power = np.asarray(x[4], dtype=np.float64)
    fspl = 32.44 + 20.0 * np.log10(distance) + 20.0 * np.log10(band)
    return (tx_power + float(antenna_gain_dbi) - fspl).astype(np.float32)


def sample_from_arrays(shard: Any, index: int) -> SampleRecord:
    x = np.asarray(shard["X"][index], dtype=np.float32)
    rssi = np.asarray(shard["y"][index], dtype=np.float32)
    layout_json = str(_meta_scalar(shard, "layout_json", index, "{}"))
    layout_id = str(_meta_scalar(shard, "layout_id", index, f"layout-{index}"))
    router_id = str(_meta_scalar(shard, "router_id", index, "router-1"))
    band = float(_meta_scalar(shard, "band_ghz", index, float(x[3, 0, 0])))
    tx = float(_meta_scalar(shard, "tx_power_dbm", index, float(x[4, 0, 0])))
    layout_payload = None
    keys = _keys(shard)
    needs_layout_parse = ("antenna_gain_dbi" not in keys or "router_x_m" not in keys or
                          "router_y_m" not in keys or "mask" not in keys)
    if needs_layout_parse:
        layout_payload = json.loads(layout_json)
    fallback_router = next((r for r in layout_payload.get("routers", []) if str(r.get("id")) == router_id), {}) if layout_payload else {}
    gain = float(_meta_scalar(shard, "antenna_gain_dbi", index, fallback_router.get("antenna_gain_dbi", 0.0)))
    router_x = float(_meta_scalar(shard, "router_x_m", index, fallback_router.get("x", 0.0)))
    router_y = float(_meta_scalar(shard, "router_y_m", index, fallback_router.get("y", 0.0)))
    cell = float(_meta_scalar(shard, "cell_size_m", index, float(x[5, 0, 0])))
    source = str(_meta_scalar(shard, "source", index, "procedural"))
    split = str(_meta_scalar(shard, "split", index, "unknown"))
    fs = free_space_rssi_dbm(x, gain)
    # The target is extra loss beyond free space, not absolute RSSI. Flooring at
    # zero keeps the model's physical output nonnegative; this is documented.
    extra = np.maximum(fs - rssi, 0.0).astype(np.float32)
    if "mask" in keys:
        mask = np.asarray(shard["mask"][index], dtype=np.float32)
    else:
        mask = room_mask(layout_json, rssi.shape[0], cell)
    mask = mask * np.isfinite(rssi).astype(np.float32) * np.isfinite(extra).astype(np.float32)
    return SampleRecord(x=x, rssi_dbm=rssi, excess_loss_db=extra, mask=mask,
                        layout_id=layout_id, router_id=router_id, layout_json=layout_json,
                        band_ghz=band, tx_power_dbm=tx, antenna_gain_dbi=gain,
                        router_x_m=router_x, router_y_m=router_y, cell_size_m=cell,
                        source=source, split=split)


def _manifest_shards(root: Path, split: str) -> list[tuple[Path, int]]:
    manifest_path = root / "manifest.json"
    result: list[tuple[Path, int]] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if split == "ood":
            for relative in manifest.get("ood_shards", []):
                path = root / relative
                if path.exists():
                    # Preset shards are deliberately small; read count from X.
                    with np.load(path, allow_pickle=False) as f:
                        count = int(f["X"].shape[0])
                    result.append((path, count))
        else:
            for item in manifest.get("shards", []):
                if item.get("split") == split:
                    path = root / item["file"]
                    if path.exists():
                        result.append((path, int(item["samples"])))
    if not result:
        pattern = "*.npz" if split == "ood" else f"{split}/*.npz"
        for path in sorted((root / ("ood" if split == "ood" else split)).glob("*.npz")):
            with np.load(path, allow_pickle=False) as f:
                count = int(f["X"].shape[0])
            result.append((path, count))
    if not result:
        raise FileNotFoundError(f"No NPZ shards found for split {split!r} under {root}")
    return result


class NPZShardDataset:
    """Shard-aware dataset with a one-shard cache and locality-aware grouping."""
    def __init__(self, root: str | Path, split: str) -> None:
        self.root = Path(root)
        self.split = split
        self.shards = _manifest_shards(self.root, split)
        self.groups: list[list[int]] = []
        self.index: list[tuple[int, int]] = []
        for shard_index, (_, count) in enumerate(self.shards):
            group: list[int] = []
            for row in range(count):
                group.append(len(self.index))
                self.index.append((shard_index, row))
            self.groups.append(group)
        self._cached_path: Path | None = None
        self._cached_data: dict[str, np.ndarray] | None = None
        self._cached_records: list[SampleRecord] | None = None

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shard_index, row = self.index[item]
        path, count = self.shards[shard_index]
        if self._cached_path != path:
            self._cached_records = None
            self._cached_data = load_npz_arrays(path)
            self._cached_path = path
            self._cached_records = [sample_from_arrays(self._cached_data, i) for i in range(count)]
        assert self._cached_records is not None
        record = self._cached_records[row]
        return record.x, record.excess_loss_db[None, ...], record.mask[None, ...]


def iter_records(root: str | Path, split: str) -> Iterator[SampleRecord]:
    root = Path(root)
    for path, count in _manifest_shards(root, split):
        shard = load_npz_arrays(path)
        for index in range(count):
            yield sample_from_arrays(shard, index)

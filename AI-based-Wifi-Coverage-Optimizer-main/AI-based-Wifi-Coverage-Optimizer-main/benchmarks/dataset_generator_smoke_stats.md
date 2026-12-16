# Dataset statistics report

These statistics were generated from the actual samples written by this run.

- Mode: `fast`
- Seed: `20261010`
- Resolution: `32×32`
- Generated samples: `6`
- Hand-made OOD samples: `12` across `6` layouts
- Elapsed time: `0.1 seconds`
- Throughput: `45.959 generated samples/s`
- Compressed NPZ bytes: `211854`
- Raw tensor bytes (float32 X + y, excludes metadata): `516096`

## Split counts (generated layouts only)

| Split | Samples |
|---|---:|
| Train | 4 |
| Validation | 1 |
| Test | 1 |
| OOD hand-made | 12 |

## Sampling and signal statistics

- Band counts: `{'2.4': 9, '5.0': 9}`
- TX power distribution (dBm): `{'min': 14.31, 'p05': 15.381, 'median': 18.0, 'mean': 17.976111111111113, 'p95': 20.3305, 'max': 20.9}`
- Cell size distribution (m): `{'min': 0.2375, 'p05': 0.290625, 'median': 0.4462796875, 'mean': 0.45588003472222227, 'p95': 0.64375, 'max': 0.64375}`
- Rooms per generated layout: `{'min': 2.0, 'p05': 2.0, 'median': 4.5, 'mean': 4.0, 'p95': 5.75, 'max': 6.0}`
- Walls per generated layout: `{'min': 5.0, 'p05': 5.0, 'median': 7.5, 'mean': 7.0, 'p95': 8.75, 'max': 9.0}`
- Diagonal share of internal walls: `0.1667`
- Distribution of each sample's median RSSI (dBm): `{'min': -57.376434326171875, 'p05': -57.31759605407715, 'median': -44.344505310058594, 'mean': -44.55727269914415, 'p95': -32.539855861663824, 'max': -30.138032913208008}`
- Distribution of each sample's mean RSSI (dBm): `{'min': -55.54714584350586, 'p05': -55.532486534118654, 'median': -45.240699768066406, 'mean': -45.19158384535048, 'p95': -34.12511348724366, 'max': -31.770366668701172}`
- Distribution of each sample's mean wall loss (dB): `{'min': 4.153900146484375, 'p05': 4.302653551101685, 'median': 9.1558518409729, 'mean': 9.786262379752266, 'p95': 16.147574520111085, 'max': 16.214656829833984}`

## Leakage and interpretation

- Layout-group leakage check: **passed**
- Split method: group-by-layout-id with seeded shuffle; all samples from one layout stay in one split.
- OOD method: hand-made examples/presets only; each router is inferred separately, never combined into a multi-router target.
- Compression ratio (raw/compressed): `2.436092780877397`.
- Caveat: RSSI summaries are aggregated per-sample image statistics; they are not pooled per-pixel percentiles. Labels are from the synthetic propagation model, not measured RF observations.

The labels are simulator outputs, not measured RSSI. OOD preset samples are stored separately and must not be merged into train/validation/test.

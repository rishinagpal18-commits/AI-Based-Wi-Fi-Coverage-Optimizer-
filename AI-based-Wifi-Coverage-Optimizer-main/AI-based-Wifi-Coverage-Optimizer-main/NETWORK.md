# Network metrics and interpretation (Step 4)

`core/network.py` derives network-level maps from the per-router RSSI grids returned by `core.propagation.predict_multi_router`. It is an engineering/demo baseline with explicit assumptions, not an 802.11 PHY simulator and not a calibrated throughput predictor.

## API

```python
from core.presets import load_preset
from core.network import analyze_network
from core.propagation import predict_multi_router

layout = load_preset("2bhk")
rssi = predict_multi_router(layout, cell_size_m=0.25)
network = analyze_network(layout, rssi)
print(network.summary.to_dict())
print(network.sinr_db.shape, network.throughput_mbps.shape)
```

If the propagation result is omitted, `analyze_network(layout, cell_size_m=...)` computes it. Grid arrays are row-major (`y, x`) and use the same origin and cell size as the supplied propagation result.

## Output maps

- `per_router_rssi_dbm`: stacked RSSI in dBm, shape `(router, row, column)`.
- `best_server_index` and `best_server_map`: strongest-RSSI router at each cell, regardless of association threshold.
- `assignment_map` and `assignment_id_map`: association choice. If best RSSI is below `min_association_rssi_dbm` (default **-85 dBm**), the cell is unassociated (`-1` / empty ID). This separates “best AP” from “acceptable connection”.
- `best_server_rssi_dbm`: strongest router RSSI in dBm.
- `interference_dbm`: sum of modeled *other-router* interference powers before receiver noise. If there are no interfering APs, the map uses a -300 dBm numeric sentinel for effectively zero power.
- `sinr_db`: strongest-router power divided by (weighted interference + noise), in dB.
- `throughput_mbps`: estimated per-cell downlink rate for the assigned AP. It is 0 at unassociated cells.
- `mcs_index_map`: selected MCS-like index from -1 (below the lowest modeled SINR threshold) through 9.
- `roaming_overlap_map`: boolean potential-roaming zone.
- `coverage_class_map`: `0 dead`, `1 poor`, `2 fair`, `3 good`, `4 excellent`.

## Noise and interference assumptions

The default noise floor is **-94 dBm**, rounded from thermal noise density `-174 dBm/Hz` + `10 log10(20 MHz)` + an assumed **7 dB receiver noise figure**. The noise floor is a nominal model input, not a measured value for a specific router.

RSSI dBm is converted to mW as `10 ** (dBm / 10)` (the scaling is relative to 1 mW). For the serving AP, other AP received powers are multiplied by a nominal channel-overlap coefficient and summed in linear-power units. `SINR = desired_mW / (noise_mW + sum(weight * interferer_mW))`, converted back to dB. Cross-band 2.4/5 GHz APs have zero interference weight.

### 2.4 GHz overlap table

A simple rectangular 20 MHz channel-overlap approximation uses actual channel centre frequencies (channels 1–13 are 5 MHz spaced, and channel 14 is centred at 2484 MHz):

| Centre-frequency separation | Overlap weight |
|---:|---:|
| 0 MHz (same channel) | 1.00 |
| 5 MHz | 0.75 |
| 10 MHz | 0.50 |
| 15 MHz | 0.25 |
| 20 MHz or more | 0.00 |

This is a simplified spectrum-overlap table. Real radios' emission masks, receiver selectivity, channel widths, regulatory domains, and implementation details vary. On **5 GHz**, this MVP treats the same channel as co-channel (weight 1) and all distinct channel numbers as non-overlapping (weight 0); it does not yet validate channel bonding or overlapping 40/80/160 MHz allocations.

> **Important:** SINR is only a proxy for real Wi-Fi interference. It does not simulate CSMA/CA carrier sensing, contention/backoff, airtime fairness, hidden nodes, retries, aggregation, scheduling, or client/AP load. Co-channel APs can reduce real throughput even when a simple SINR estimate looks acceptable, and a high computed SINR does not guarantee high application throughput.

## Throughput estimate: MCS/Shannon hybrid

This MVP assumes one spatial stream and a **20 MHz equivalent channel**. The MCS-like table selects an upper spectral-efficiency envelope, and a Shannon-style limit constrains it:

`eta_effective = min(eta_MCS(SINR), 0.65 * log2(1 + 10 ** (SINR_dB / 10)))`

`throughput_Mbps = min(band_cap_Mbps, 20 * eta_effective)`

| Minimum SINR (dB) | Maximum spectral efficiency (bit/s/Hz) | MCS-like index |
|---:|---:|---:|
| -5 | 0.50 | 0 |
| 0 | 1.00 | 1 |
| 5 | 1.50 | 2 |
| 8 | 2.00 | 3 |
| 11 | 3.00 | 4 |
| 14 | 4.00 | 5 |
| 17 | 4.50 | 6 |
| 20 | 5.00 | 7 |
| 23 | 6.00 | 8 |
| 26 | 6.67 | 9 |

Below -5 dB the MCS-like index is -1 and throughput is 0. For 2.4 GHz, the selected index is capped at 7 and throughput at **65 Mbps**; for 5 GHz, it is capped at 9 and **86.7 Mbps**. These are assumed one-stream 20 MHz caps intended for a stable comparison, not router-specific advertised rates or measured goodput. The hard limits and efficiency factor are editable constants in `core/network.py`.

## Coverage classes

Classes use strongest RSSI, independently of whether the cell is associated:

| Class | RSSI rule |
|---|---|
| Excellent | >= -55 dBm |
| Good | >= -65 and < -55 dBm |
| Fair | >= -75 and < -65 dBm |
| Poor | >= -85 and < -75 dBm |
| Dead | < -85 dBm |

`coverage_percentage` is the percentage of all raster cells with RSSI >= -85 dBm. `dead_area_m2` is dead-cell count times `cell_size_m ** 2`. Grid construction rounds up to whole cells, so total/dead area use full cell area even for any partial grid overhang at the floor-plan boundary. The fifth-percentile and median throughput include all cells, including zero-throughput unassociated/dead cells; this makes dead zones affect reported service statistics. Median SINR is computed over cells with RSSI >= -85 dBm (or the full grid if no cell reaches that threshold).

## Roaming overlap

A cell is marked `True` when at least two routers each have RSSI >= **-67 dBm** and the difference between the strongest and second-strongest RSSI is <= **10 dB**. These defaults are tunable function arguments. The map marks potential signal overlap, not a recommendation that clients roam at that point. Client roaming depends on device drivers, SSID/security configuration, band steering, and vendor policies; this baseline does not model those mechanisms.

## 0–100 WiFi health score

The deterministic heuristic is:

`health = 0.50 * coverage_component + 0.30 * throughput_component + 0.20 * sinr_component`

- `coverage_component = coverage_percentage` (0–100).
- `throughput_component = 100 * clip(p5_throughput_mbps / 25, 0, 1)`; 25 Mbps fifth-percentile rate reaches 100.
- `sinr_component = 100 * clip((median_sinr_db + 5) / 25, 0, 1)`; maps -5 dB to 0 and 20 dB to 100.

The score is clamped to 0–100. The weights and cutoffs are product heuristics, not an industry Wi-Fi quality certification. In strong-signal synthetic layouts it may saturate at 100; inspect the underlying maps and components rather than using the score alone.

## 2BHK comparison chart

`examples/network_comparison/2bhk_one_vs_two.png` compares strongest-server RSSI for one AP and two APs at 0.25 m cells. Both scenarios use 2.4 GHz; the second AP is on channel 6 while the first is on channel 1. Since the default preset's throughput estimate reached its cap in both cases, the visual heatmap uses RSSI (fixed -85 to -25 dBm scale) so spatial differences remain visible. The image and source metrics are generated by:

```bat
python tools\render_network_comparison.py
```

The generated summary values are stored in `benchmarks/network_comparison_2bhk.json` and `NETWORK_COMPARISON.md`. They are deterministic model outputs for the stated assumptions, not a field survey.

## Simplifications and limitations

1. RSSI inputs inherit the Step 3 centre-line wall crossings and doorway virtual-source approximation; no full wave optics or ray tracing.
2. One serving AP is chosen from maximum RSSI; there is no load-aware association, sticky-client logic, 802.11k/v/r, band steering, or minimum-rate roaming policy.
3. Interference is a static linear-power sum weighted by idealized channel overlap; there is no airtime model, CSMA/CA, client count, packet error rate, retransmissions, hidden-node handling, adjacent-channel spectral mask, or time-varying traffic.
4. Throughput is a single-stream 20 MHz MCS/Shannon estimate with fixed band caps. It omits router-specific PHY modes, multi-user MIMO, OFDMA, guard intervals, protocol overhead variation, backhaul, internet access speed, and client capabilities.
5. All modeled cells have equal square area. Partial edge cells and out-of-building cells in the propagation bounds are not polygon-clipped to floor area for summary statistics.
6. The health score, coverage thresholds, roaming thresholds, receiver noise figure, overlap weights, MCS thresholds, and rate caps are adjustable assumptions requiring measured calibration before use for real deployment decisions.

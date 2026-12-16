"""Channel-aware Wi-Fi network maps derived from per-router RSSI grids.

The SINR estimate is a deliberately simple RF interference proxy. It sums
received powers weighted by nominal channel spectral overlap; it does *not*
model carrier sensing, airtime sharing, retransmissions, hidden nodes, or the
CSMA/CA contention behavior of real Wi-Fi networks. See NETWORK.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .layout import Layout, Router
from .propagation import MultiRouterResult, predict_multi_router


@dataclass(frozen=True, slots=True)
class Interferer:
    """Simple external interferer description used as an average-interference estimate."""
    x_m: float
    y_m: float
    eirp_dbm: float
    centre_frequency_mhz: float
    bandwidth_mhz: float
    duty_cycle: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.x_m) or not np.isfinite(self.y_m):
            raise ValueError("Interferer coordinates must be finite")
        if not np.isfinite(self.eirp_dbm):
            raise ValueError("Interferer EIRP must be finite")
        if not np.isfinite(self.centre_frequency_mhz) or self.centre_frequency_mhz <= 0:
            raise ValueError("Interferer centre_frequency_mhz must be finite and positive")
        if not np.isfinite(self.bandwidth_mhz) or self.bandwidth_mhz <= 0:
            raise ValueError("Interferer bandwidth_mhz must be finite and positive")
        if not 0.0 <= self.duty_cycle <= 1.0:
            raise ValueError("Interferer duty_cycle must be between 0 and 1")

# Thermal noise density (-174 dBm/Hz) + 10*log10(20 MHz) + 7 dB receiver NF.
# Rounded to a nominal 20 MHz receiver noise floor, not a field measurement.
DEFAULT_NOISE_FLOOR_DBM = -94.0
DEFAULT_MIN_ASSOCIATION_RSSI_DBM = -85.0

# Class encoding is stable for raster/UI consumers: 0 dead .. 4 excellent.
COVERAGE_CLASSES = ("dead", "poor", "fair", "good", "excellent")
COVERAGE_THRESHOLDS_DBM = {
    "excellent": -55.0,  # >= -55 dBm
    "good": -65.0,       # [-65, -55)
    "fair": -75.0,       # [-75, -65)
    "poor": -85.0,       # [-85, -75)
    # dead: < -85 dBm
}

# IEEE 802.11n HT20, single-stream, long-GI reference rates in Mbps.
# The SINR-to-MCS thresholds are engineering assumptions and must be calibrated
# against the deployed hardware; they are not universal receiver requirements.
HT20_MCS_RATES_MBPS = (6.5, 13.0, 19.5, 26.0, 39.0, 52.0, 58.5, 65.0)
MCS_EFFICIENCY_TABLE: tuple[tuple[float, float], ...] = (
    (-5.0, 0.50), (0.0, 1.00), (5.0, 1.50), (8.0, 2.00), (11.0, 3.00),
    (14.0, 4.00), (17.0, 4.50), (20.0, 5.00),
)

# Assumed one-spatial-stream, 20 MHz peak rates. Caps intentionally vary by
# band: 2.4 GHz tops out at HT MCS7; 5 GHz supports the same HT20 baseline with
# a separate calibration path if a wider channel or additional streams are used.
BAND_THROUGHPUT_CAP_MBPS = {2.4: 65.0, 5.0: 65.0}
SHANNON_EFFICIENCY_FACTOR = 0.65
DEFAULT_MAC_EFFICIENCY = 0.75

# A client has a potential roaming overlap when at least two APs are >= -67 dBm
# and their top-two RSSIs differ by no more than 10 dB. Both are adjustable.
DEFAULT_ROAMING_RSSI_DBM = -67.0
DEFAULT_ROAMING_DELTA_DB = 10.0


def channel_overlap_weight(router_a: Router, router_b: Router) -> float:
    """Return nominal interference weight in [0, 1] for two configured APs.

    Bands must match to interfere in this model. On 2.4 GHz, approximate
    20 MHz rectangular spectral overlap at 5 MHz channel spacing is 1.0, .75,
    .50, .25 for centre separations of 0, 5, 10, 15 MHz; at >=20 MHz it is 0.
    Channel 14 is handled by its 2484 MHz centre frequency. On 5 GHz, distinct
    channel numbers are treated as non-overlapping; same-channel APs are co-channel.
    """
    if float(router_a.band_ghz) != float(router_b.band_ghz):
        return 0.0
    if int(router_a.channel) == int(router_b.channel):
        return 1.0
    if float(router_a.band_ghz) == 5.0:
        return 0.0
    if float(router_a.band_ghz) != 2.4:
        raise ValueError("router band must be 2.4 or 5.0 GHz")
    for router in (router_a, router_b):
        if not 1 <= int(router.channel) <= 14:
            raise ValueError("2.4 GHz channel must be in range 1..14")
    def centre_mhz(channel: int) -> float:
        return 2484.0 if channel == 14 else 2412.0 + 5.0 * (channel - 1)
    separation_mhz = abs(centre_mhz(int(router_a.channel)) - centre_mhz(int(router_b.channel)))
    return float(np.clip((20.0 - separation_mhz) / 20.0, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class NetworkSummary:
    coverage_percentage: float
    dead_area_m2: float
    p5_throughput_mbps: float
    median_throughput_mbps: float
    median_sinr_db: float
    roaming_overlap_percentage: float
    health_score: float
    total_area_m2: float
    coverage_class_percentages: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "coverage_percentage": self.coverage_percentage,
            "dead_area_m2": self.dead_area_m2,
            "p5_throughput_mbps": self.p5_throughput_mbps,
            "median_throughput_mbps": self.median_throughput_mbps,
            "median_sinr_db": self.median_sinr_db,
            "roaming_overlap_percentage": self.roaming_overlap_percentage,
            "health_score": self.health_score,
            "total_area_m2": self.total_area_m2,
            "coverage_class_percentages": dict(self.coverage_class_percentages),
        }


@dataclass(frozen=True, slots=True)
class NetworkResult:
    """Row-major network metric layers. Index -1 means unassociated."""
    router_ids: tuple[str, ...]
    cell_size_m: float
    origin_x_m: float
    origin_y_m: float
    x_coords_m: np.ndarray
    y_coords_m: np.ndarray
    per_router_rssi_dbm: np.ndarray       # (router, row, col)
    best_server_index: np.ndarray         # strongest AP, even below association threshold
    best_server_map: np.ndarray           # router id strings
    assignment_map: np.ndarray            # router index; -1 when below association threshold
    assignment_id_map: np.ndarray         # router id strings; empty string when unassociated
    best_server_rssi_dbm: np.ndarray
    interference_dbm: np.ndarray
    sinr_db: np.ndarray
    throughput_mbps: np.ndarray
    mcs_index_map: np.ndarray
    roaming_overlap_map: np.ndarray       # bool
    coverage_class_map: np.ndarray        # 0 dead, 1 poor, 2 fair, 3 good, 4 excellent
    summary: NetworkSummary
    noise_floor_dbm: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.best_server_rssi_dbm.shape

    @property
    def coverage_class_names(self) -> tuple[str, ...]:
        return COVERAGE_CLASSES


def _mcs_efficiency(sinr_db: np.ndarray, band_ghz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    thresholds = np.asarray([row[0] for row in MCS_EFFICIENCY_TABLE], dtype=np.float64)
    efficiencies = np.asarray([row[1] for row in MCS_EFFICIENCY_TABLE], dtype=np.float64)
    mcs = np.searchsorted(thresholds, sinr_db, side="right") - 1
    maximum_index = min(7, len(HT20_MCS_RATES_MBPS) - 1)
    mcs = np.where(mcs >= 0, np.minimum(mcs, maximum_index), -1)
    efficiency = np.zeros(sinr_db.shape, dtype=np.float64)
    valid = mcs >= 0
    efficiency[valid] = efficiencies[mcs[valid]]
    shannon_efficiency = SHANNON_EFFICIENCY_FACTOR * np.log2(1.0 + np.power(10.0, sinr_db / 10.0))
    effective = np.where(valid, np.minimum(efficiency, shannon_efficiency), 0.0)
    rates = np.asarray(HT20_MCS_RATES_MBPS, dtype=np.float64)
    phy_rate = np.zeros(sinr_db.shape, dtype=np.float64)
    phy_rate[valid] = rates[mcs[valid]]
    return mcs.astype(np.int8), effective, phy_rate


def _spectral_overlap_fraction(frequency_a_mhz: float, bandwidth_a_mhz: float,
                              frequency_b_mhz: float, bandwidth_b_mhz: float) -> float:
    lo = max(frequency_a_mhz - bandwidth_a_mhz / 2.0, frequency_b_mhz - bandwidth_b_mhz / 2.0)
    hi = min(frequency_a_mhz + bandwidth_a_mhz / 2.0, frequency_b_mhz + bandwidth_b_mhz / 2.0)
    if hi <= lo:
        return 0.0
    overlap = hi - lo
    return float(np.clip(overlap / max(min(bandwidth_a_mhz, bandwidth_b_mhz), 1e-9), 0.0, 1.0))


def _router_center_frequency_mhz(router: Router) -> float:
    if float(router.band_ghz) == 2.4:
        if int(router.channel) == 14:
            return 2484.0
        return 2412.0 + 5.0 * (int(router.channel) - 1)
    if float(router.band_ghz) == 5.0:
        return 5000.0 + 5.0 * (int(router.channel) - 36)
    raise ValueError("router band must be 2.4 or 5.0 GHz")


def _health_score(coverage_pct: float, p5_mbps: float, median_sinr_db: float) -> float:
    """0-100 heuristic: 50% coverage, 30% p5 throughput, 20% median SINR.

    Component scores: coverage percentage directly; p5 throughput reaches 100
    at 25 Mbps; median SINR maps -5..20 dB linearly to 0..100. The result is a
    product/demo health index, not an industry Wi-Fi certification metric.
    """
    coverage_component = float(np.clip(coverage_pct, 0.0, 100.0))
    throughput_component = float(np.clip(p5_mbps / 25.0, 0.0, 1.0) * 100.0)
    sinr_component = float(np.clip((median_sinr_db + 5.0) / 25.0, 0.0, 1.0) * 100.0)
    return float(np.clip(0.50 * coverage_component + 0.30 * throughput_component + 0.20 * sinr_component, 0.0, 100.0))


def analyze_network(
    layout: Layout,
    propagation: MultiRouterResult | None = None,
    *,
    cell_size_m: float = 0.25,
    noise_floor_dbm: float = DEFAULT_NOISE_FLOOR_DBM,
    noise_rise_db: float = 0.0,
    min_association_rssi_dbm: float = DEFAULT_MIN_ASSOCIATION_RSSI_DBM,
    roaming_rssi_dbm: float = DEFAULT_ROAMING_RSSI_DBM,
    roaming_max_delta_db: float = DEFAULT_ROAMING_DELTA_DB,
    fade_margin_db: float = 0.0,
    interferers: Sequence[Interferer] | None = None,
    mac_efficiency: float = DEFAULT_MAC_EFFICIENCY,
) -> NetworkResult:
    """Compute best-server/assignment, SINR, throughput, overlap and health maps.

    If ``propagation`` is omitted, ``predict_multi_router`` is called. RSSI maps
    must share a grid and must correspond to routers in ``layout``. RSSI is in
    dBm, noise is in dBm, throughput is in estimated Mbps.
    """
    if not layout.routers:
        raise ValueError("Layout has no routers")
    for name, value in (("noise_floor_dbm", noise_floor_dbm),
                        ("noise_rise_db", noise_rise_db),
                        ("min_association_rssi_dbm", min_association_rssi_dbm),
                        ("roaming_rssi_dbm", roaming_rssi_dbm),
                        ("roaming_max_delta_db", roaming_max_delta_db),
                        ("fade_margin_db", fade_margin_db),
                        ("mac_efficiency", mac_efficiency)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if roaming_max_delta_db < 0:
        raise ValueError("roaming_max_delta_db must be non-negative")
    if not 0.0 <= mac_efficiency <= 1.0:
        raise ValueError("mac_efficiency must be between 0 and 1")
    if cell_size_m <= 0 or not np.isfinite(cell_size_m):
        raise ValueError("cell_size_m must be finite and greater than zero")

    model = propagation or predict_multi_router(layout, cell_size_m=cell_size_m)
    router_by_id = {router.id: router for router in layout.routers}
    if set(model.router_ids) != set(router_by_id):
        raise ValueError("Propagation router ids must match the layout's router ids")
    if len(set(model.router_ids)) != len(model.router_ids):
        raise ValueError("Propagation router ids must be unique")
    ordered_routers = [router_by_id[router_id] for router_id in model.router_ids]
    rssis = np.stack([model.per_router[router_id].rssi_dbm for router_id in model.router_ids], axis=0).astype(np.float64)
    if rssis.ndim != 3 or rssis.shape[1:] != model.strongest_rssi_dbm.shape:
        raise ValueError("Per-router RSSI maps must have the same 2D shape")
    if not np.all(np.isfinite(rssis)):
        raise ValueError("Per-router RSSI maps must contain finite dBm values")

    best_index = np.argmax(rssis, axis=0).astype(np.int16)
    best_rssi = np.max(rssis, axis=0)
    effective_rssi = best_rssi - fade_margin_db
    router_ids_array = np.asarray(model.router_ids, dtype=object)
    best_server_map = router_ids_array[best_index]
    assigned = np.where(effective_rssi >= min_association_rssi_dbm, best_index, -1).astype(np.int16)
    assignment_id_map = np.full(best_rssi.shape, "", dtype=object)
    active = assigned >= 0
    if np.any(active):
        assignment_id_map[active] = router_ids_array[assigned[active]]

    noise_floor_eff_dbm = float(noise_floor_dbm) + float(noise_rise_db)
    noise_mw = 10.0 ** (noise_floor_eff_dbm / 10.0)
    best_signal_mw = 10.0 ** (effective_rssi / 10.0)
    interference_mw = np.zeros(best_rssi.shape, dtype=np.float64)
    for server_idx, server in enumerate(ordered_routers):
        server_cells = best_index == server_idx
        if not np.any(server_cells):
            continue
        local_interference = np.zeros(best_rssi.shape, dtype=np.float64)
        for interferer_idx, interferer in enumerate(ordered_routers):
            if interferer_idx == server_idx:
                continue
            weight = channel_overlap_weight(server, interferer)
            if weight > 0:
                local_interference += (10.0 ** (rssis[interferer_idx] / 10.0)) * weight
        if interferers:
            for external in interferers:
                if float(server.band_ghz) != float(external.centre_frequency_mhz / 1000.0):
                    continue
                router_center = _router_center_frequency_mhz(server)
                overlap = _spectral_overlap_fraction(
                    float(external.centre_frequency_mhz), float(external.bandwidth_mhz),
                    float(router_center), float(20.0),
                )
                if overlap <= 0.0:
                    continue
                power_mw = 10.0 ** (float(external.eirp_dbm) / 10.0)
                local_interference += power_mw * overlap * max(0.0, float(external.duty_cycle))
        interference_mw[server_cells] = local_interference[server_cells]
    denominator_mw = interference_mw + noise_mw
    sinr_db = 10.0 * np.log10(np.maximum(best_signal_mw, 1e-30) / np.maximum(denominator_mw, 1e-30))

    # Use the assigned AP's band to select the assumed MCS ceiling/rate cap.
    throughput = np.zeros(best_rssi.shape, dtype=np.float64)
    mcs_map = np.full(best_rssi.shape, -1, dtype=np.int8)
    for idx, router in enumerate(ordered_routers):
        cells = assigned == idx
        if not np.any(cells):
            continue
        band = float(router.band_ghz)
        if band not in BAND_THROUGHPUT_CAP_MBPS:
            raise ValueError(f"Unsupported router band: {band}")
        mcs, spectral_efficiency, phy_rates = _mcs_efficiency(sinr_db[cells], band)
        mcs_map[cells] = mcs
        estimated_goodput = np.asarray(phy_rates, dtype=np.float64) * mac_efficiency
        throughput[cells] = np.minimum(BAND_THROUGHPUT_CAP_MBPS[band], estimated_goodput)

    if rssis.shape[0] >= 2:
        top_two = np.partition(rssis, kth=rssis.shape[0] - 2, axis=0)[-2:, :, :]
        top_two_sorted = np.sort(top_two, axis=0)
        top = top_two_sorted[1]
        second = top_two_sorted[0]
        roaming_overlap = (second >= roaming_rssi_dbm) & ((top - second) <= roaming_max_delta_db)
    else:
        roaming_overlap = np.zeros(best_rssi.shape, dtype=bool)

    # Class thresholds are based on best RSSI, independently from assignment.
    coverage = np.zeros(best_rssi.shape, dtype=np.int8)
    coverage[effective_rssi >= COVERAGE_THRESHOLDS_DBM["poor"]] = 1
    coverage[effective_rssi >= COVERAGE_THRESHOLDS_DBM["fair"]] = 2
    coverage[effective_rssi >= COVERAGE_THRESHOLDS_DBM["good"]] = 3
    coverage[effective_rssi >= COVERAGE_THRESHOLDS_DBM["excellent"]] = 4

    cell_area = float(model.cell_size_m) ** 2
    total_cells = int(best_rssi.size)
    class_counts = {name: int(np.count_nonzero(coverage == index)) for index, name in enumerate(COVERAGE_CLASSES)}
    class_pct = {name: (100.0 * class_counts[name] / total_cells if total_cells else 0.0) for name in COVERAGE_CLASSES}
    coverage_pct = 100.0 - class_pct["dead"]
    dead_area = class_counts["dead"] * cell_area
    # Percentiles include zero-throughput dead/unassociated cells by design.
    p5 = float(np.percentile(throughput, 5)) if total_cells else 0.0
    median_tput = float(np.median(throughput)) if total_cells else 0.0
    median_sinr = float(np.median(sinr_db[effective_rssi >= COVERAGE_THRESHOLDS_DBM["poor"]])) if np.any(effective_rssi >= COVERAGE_THRESHOLDS_DBM["poor"]) else float(np.median(sinr_db))
    roaming_pct = 100.0 * float(np.mean(roaming_overlap)) if total_cells else 0.0
    score = _health_score(coverage_pct, p5, median_sinr)
    summary = NetworkSummary(
        coverage_percentage=coverage_pct,
        dead_area_m2=float(dead_area),
        p5_throughput_mbps=p5,
        median_throughput_mbps=median_tput,
        median_sinr_db=median_sinr,
        roaming_overlap_percentage=roaming_pct,
        health_score=score,
        total_area_m2=total_cells * cell_area,
        coverage_class_percentages=class_pct,
    )
    interference_dbm = 10.0 * np.log10(np.maximum(interference_mw, 1e-30))
    return NetworkResult(
        router_ids=tuple(model.router_ids), cell_size_m=float(model.cell_size_m),
        origin_x_m=float(model.origin_x_m), origin_y_m=float(model.origin_y_m),
        x_coords_m=model.per_router[model.router_ids[0]].x_coords_m,
        y_coords_m=model.per_router[model.router_ids[0]].y_coords_m,
        per_router_rssi_dbm=rssis.astype(np.float32), best_server_index=best_index,
        best_server_map=best_server_map, assignment_map=assigned, assignment_id_map=assignment_id_map,
        best_server_rssi_dbm=effective_rssi.astype(np.float32), interference_dbm=interference_dbm.astype(np.float32),
        sinr_db=sinr_db.astype(np.float32), throughput_mbps=throughput.astype(np.float32),
        mcs_index_map=mcs_map, roaming_overlap_map=roaming_overlap,
        coverage_class_map=coverage, summary=summary, noise_floor_dbm=float(noise_floor_dbm),
    )


# Alias describing the operation for app integrations.
predict_network_maps = analyze_network

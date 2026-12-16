"""Self-contained PDF Wi-Fi site report generation with no external services."""
from __future__ import annotations

import base64
import io
import math
import textwrap
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

PALETTE = [(15, 25, 130), (0, 220, 235), (255, 235, 40), (220, 20, 30)]


def _grid(encoded: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(encoded, Mapping) or encoded.get("encoding") != "base64":
        raise ValueError("Prediction layer is missing the expected base64 encoding")
    try:
        raw = base64.b64decode(str(encoded["data"]), validate=True)
        shape = tuple(int(v) for v in encoded["shape"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Prediction layer metadata is invalid") from exc
    dtype_names = {"float16": np.dtype("<f2"), "uint8": np.dtype("u1"), "int16": np.dtype("<i2")}
    dtype_name = encoded.get("dtype")
    if dtype_name not in dtype_names or len(shape) != 2 or math.prod(shape) > 1_000_000:
        raise ValueError("Prediction layer shape or dtype is not supported")
    data = np.frombuffer(raw, dtype=dtype_names[dtype_name])
    if data.size != math.prod(shape):
        raise ValueError("Prediction layer byte count does not match its shape")
    return data.reshape(shape).astype(np.float32)


def _heatmap(values: np.ndarray, low: float, high: float) -> Image.Image:
    normal = np.clip((np.asarray(values, dtype=np.float32) - low) / max(high - low, 1e-6), 0, 1)
    stops = np.asarray([0.0, 0.34, 0.67, 1.0], dtype=np.float32)
    rgb = np.stack([np.interp(normal.ravel(), stops, np.asarray([p[i] for p in PALETTE])).reshape(normal.shape) for i in range(3)], axis=-1)
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return image.resize((max(400, image.width * 5), max(300, image.height * 5)), Image.Resampling.NEAREST)


def _bounds(layout: Mapping[str, Any]) -> tuple[float, float, float, float]:
    points: list[tuple[float, float]] = []
    for wall in layout.get("walls", []):
        for end in (wall.get("start", {}), wall.get("end", {})):
            if "x" in end and "y" in end:
                points.append((float(end["x"]), float(end["y"])))
    for router in layout.get("routers", []):
        points.append((float(router["x"]), float(router["y"])))
    if not points:
        raise ValueError("Layout has no walls or routers to draw")
    xs, ys = zip(*points)
    span_x, span_y = max(max(xs) - min(xs), 1.0), max(max(ys) - min(ys), 1.0)
    pad = max(span_x, span_y) * 0.07 + 0.25
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def _draw_header(pdf: canvas.Canvas, title: str, layout: Mapping[str, Any], page: int) -> None:
    width, height = landscape(A4)
    pdf.setFillColor(colors.HexColor("#12243A"))
    pdf.rect(0, height - 48, width, 48, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(28, height - 30, title)
    pdf.setFont("Helvetica", 8)
    pdf.drawRightString(width - 28, height - 29, f"{layout.get('name') or layout.get('layout_id') or 'WiFi site'}  |  Page {page}")
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 7.5)
    pdf.drawString(28, 17, "wifi_twin | Modelled estimates only; confirm with an on-site survey before purchasing or installing equipment.")
    pdf.drawRightString(width - 28, 17, datetime.now(timezone.utc).strftime("Generated %Y-%m-%d %H:%M UTC"))


def _draw_floorplan(pdf: canvas.Canvas, layout: Mapping[str, Any], box: tuple[float, float, float, float]) -> None:
    x, y, width, height = box
    xmin, ymin, xmax, ymax = _bounds(layout)
    scale = min(width / (xmax - xmin), height / (ymax - ymin))
    dw, dh = (xmax - xmin) * scale, (ymax - ymin) * scale
    ox, oy = x + (width - dw) / 2, y + (height - dh) / 2

    def point(p: Mapping[str, Any]) -> tuple[float, float]:
        return ox + (float(p["x"]) - xmin) * scale, oy + (float(p["y"]) - ymin) * scale

    pdf.setFillColor(colors.HexColor("#F8FAFC"))
    pdf.roundRect(x, y, width, height, 8, fill=1, stroke=0)
    pdf.setStrokeColor(colors.HexColor("#D7DEE8"))
    pdf.setLineWidth(0.35)
    for gx in np.arange(math.ceil(xmin), xmax, 1.0):
        px = ox + (gx - xmin) * scale
        pdf.line(px, oy, px, oy + dh)
    for gy in np.arange(math.ceil(ymin), ymax, 1.0):
        py = oy + (gy - ymin) * scale
        pdf.line(ox, py, ox + dw, py)
    for wall in layout.get("walls", []):
        p0, p1 = point(wall["start"]), point(wall["end"])
        material = str(wall.get("material", "drywall")).lower()
        pdf.setStrokeColor(colors.HexColor("#344256" if material not in ("glass", "window") else "#19A8B7"))
        pdf.setLineWidth(max(2.0, min(7.0, float(wall.get("thickness_m", 0.12)) * scale * 1.5)))
        pdf.setLineCap(1)
        pdf.line(p0[0], p0[1], p1[0], p1[1])
    for label in layout.get("room_labels", []):
        px, py = point(label)
        pdf.setFillColor(colors.HexColor("#5B6573"))
        pdf.setFont("Helvetica", 7)
        pdf.drawCentredString(px, py, str(label.get("label", "Room"))[:30])
    for idx, router in enumerate(layout.get("routers", []), start=1):
        px, py = point(router)
        pdf.setFillColor(colors.HexColor("#0C9A79"))
        pdf.circle(px, py, max(5, min(9, scale * 0.2)), fill=1, stroke=0)
        pdf.setFillColor(colors.white)
        pdf.setFont("Helvetica-Bold", 7)
        pdf.drawCentredString(px, py - 2.5, str(idx))
        pdf.setFillColor(colors.HexColor("#17334F"))
        pdf.setFont("Helvetica", 7)
        pdf.drawString(px + 7, py + 6, str(router.get("id", f"Router {idx}"))[:22])


def _draw_metric(pdf: canvas.Canvas, x: float, y: float, w: float, h: float, label: str, value: str, color: str = "#167E77") -> None:
    pdf.setFillColor(colors.HexColor("#F1F5F9"))
    pdf.roundRect(x, y, w, h, 7, fill=1, stroke=0)
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(x + 10, y + h - 16, label)
    pdf.setFillColor(colors.HexColor(color))
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(x + 10, y + 13, value)


def _draw_heatmap(pdf: canvas.Canvas, image: Image.Image, box: tuple[float, float, float, float], title: str, low: float, high: float, unit: str) -> None:
    x, y, w, h = box
    pdf.setFillColor(colors.HexColor("#F8FAFC"))
    pdf.roundRect(x, y, w, h, 8, fill=1, stroke=0)
    pdf.setFillColor(colors.HexColor("#24364B"))
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(x + 12, y + h - 22, title)
    draw_box = (x + 12, y + 36, w - 24, h - 70)
    ix, iy, iw, ih = draw_box
    src_w, src_h = image.size
    scale = min(iw / src_w, ih / src_h)
    dw, dh = src_w * scale, src_h * scale
    raster = io.BytesIO()
    image.save(raster, format="PNG")
    raster.seek(0)
    pdf.drawImage(ImageReader(raster), ix + (iw - dw) / 2, iy + (ih - dh) / 2, dw, dh, preserveAspectRatio=True, mask="auto")
    legend_y = y + 18
    steps = 90
    for i in range(steps):
        t = i / (steps - 1)
        scaled = t * 3
        a = min(2, int(scaled))
        u = scaled - a
        c0, c1 = PALETTE[a], PALETTE[a + 1]
        rgb = tuple(int(c0[k] + (c1[k] - c0[k]) * u) for k in range(3))
        pdf.setFillColor(colors.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255))
        pdf.rect(x + 12 + (w - 24) * i / steps, legend_y, (w - 24) / steps + 0.3, 7, fill=1, stroke=0)
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 7)
    pdf.drawString(x + 12, legend_y - 9, f"{low:g} {unit}")
    pdf.drawRightString(x + w - 12, legend_y - 9, f"{high:g} {unit}")


def _recommendations(layout: Mapping[str, Any], rssi: np.ndarray, grid: Mapping[str, Any]) -> list[str]:
    routers = layout.get("routers", [])
    cell = float(grid["cell_size_m"])
    x0, y0 = float(grid["x_min_center_m"]), float(grid["y_min_center_m"])
    weak = np.argwhere(rssi < -75.0)
    if not weak.size:
        return ["The current model shows no cells below -75 dBm. Verify the prediction using a walk-test; do not infer guaranteed real-world coverage from simulation alone.",
                "Review overlapping coverage and channel reuse if several routers share a band. Place APs in open, central positions when practical."]
    weak_values = rssi[weak[:, 0], weak[:, 1]]
    sorted_indices = np.argsort(weak_values)
    chosen: list[tuple[float, float, float]] = []
    for idx in sorted_indices:
        row, col = weak[int(idx)]
        wx, wy, value = x0 + float(col) * cell, y0 + float(row) * cell, float(rssi[row, col])
        if all(math.hypot(wx - px, wy - py) >= max(2.0, cell * 4) for px, py, _ in chosen):
            chosen.append((wx, wy, value))
        if len(chosen) >= 3:
            break
    out = [f"Model-identified weak zone near ({x:.1f} m, {y:.1f} m): about {value:.1f} dBm. Consider relocating an existing router toward this zone or evaluating an additional AP; re-run after moving it." for x, y, value in chosen]
    if len(routers) > 1:
        out.append("Evaluate channel separation and transmit-power balance to reduce co-channel interference and excessive overlap.")
    out.append("Treat these as heuristic placement candidates, not a globally optimal solution. Check power, cabling, regulations, and on-site measurements before installation.")
    return out


def generate_site_report(layout: Mapping[str, Any], prediction: Mapping[str, Any]) -> bytes:
    """Return a four-page landscape A4 PDF containing floor plan, heatmaps and notes."""
    if not isinstance(layout, Mapping) or not isinstance(prediction, Mapping):
        raise ValueError("Both layout and prediction data are required")
    layers = prediction.get("layers")
    grid = prediction.get("grid")
    metrics = prediction.get("metrics") or {}
    if not isinstance(layers, Mapping) or not isinstance(grid, Mapping) or "best_server_rssi_dbm" not in layers:
        raise ValueError("Prediction response does not contain the required RSSI grid")
    rssi = _grid(layers["best_server_rssi_dbm"])
    throughput = _grid(layers["throughput_mbps"]) if "throughput_mbps" in layers else np.zeros_like(rssi)
    if rssi.shape != (int(grid["rows"]), int(grid["cols"])):
        raise ValueError("Prediction RSSI grid shape does not match metadata")
    finite_rssi = rssi[np.isfinite(rssi)]
    if not finite_rssi.size:
        raise ValueError("Prediction RSSI grid contains no finite values")
    # Auto-scale the lower end to this layout while retaining conventional -95 dBm
    # floor and a 0 dBm display ceiling. This avoids a single saturated colour when
    # the model's full grid happens to sit above the conventional -35 dBm upper bound.
    signal_low = max(-95.0, math.floor(float(np.nanpercentile(finite_rssi, 2)) / 5) * 5)
    signal_high = min(0.0, max(-35.0, math.ceil(float(np.nanpercentile(finite_rssi, 98)) / 5) * 5))
    if signal_high <= signal_low:
        signal_low = max(-95.0, signal_high - 10.0)
    signal_image = _heatmap(rssi, signal_low, signal_high)
    throughput_high = max(10.0, float(np.nanpercentile(throughput, 95)))
    throughput_image = _heatmap(throughput, 0, throughput_high)
    output = io.BytesIO()
    pdf = canvas.Canvas(output, pagesize=landscape(A4), pageCompression=1)
    page_w, page_h = landscape(A4)
    title = "WiFi Site Report"
    layout_name = str(layout.get("name") or layout.get("layout_id") or "Untitled layout")
    layout_meta = layout.get("metadata") or {}
    calibration = layout_meta.get("calibration") if isinstance(layout_meta, Mapping) else None
    calibration = calibration if isinstance(calibration, Mapping) else {}
    model_used = str(prediction.get("engine_used", metrics.get("engine_used", "unknown")))

    # Page 1: floor plan and executive metrics.
    _draw_header(pdf, title, layout, 1)
    pdf.setFillColor(colors.HexColor("#24364B"))
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(28, page_h - 72, layout_name)
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(28, page_h - 87, f"Layout ID: {layout.get('layout_id', 'unsaved')} | Walls: {len(layout.get('walls', []))} | Routers: {len(layout.get('routers', []))} | Model: {model_used}")
    _draw_floorplan(pdf, layout, (28, 45, page_w * 0.58, page_h - 165))
    rx, ry, rw = page_w * 0.62, page_h - 170, page_w * 0.35
    _draw_metric(pdf, rx, ry, rw * 0.48, 62, "Modelled coverage", f"{float(metrics.get('coverage_percentage', 0)):.1f}%")
    _draw_metric(pdf, rx + rw * 0.52, ry, rw * 0.48, 62, "Dead area", f"{float(metrics.get('dead_area_m2', 0)):.1f} mÂ²", "#B45309")
    _draw_metric(pdf, rx, ry - 75, rw * 0.48, 62, "WiFi health heuristic", f"{float(metrics.get('health_score', 0)):.0f}/100")
    _draw_metric(pdf, rx + rw * 0.52, ry - 75, rw * 0.48, 62, "P5 throughput", f"{float(metrics.get('p5_throughput_mbps', 0)):.1f} Mbps", "#2458A6")
    _draw_metric(pdf, rx, ry - 150, rw * 0.48, 62, "Median RSSI", f"{float(metrics.get('median_rssi_dbm', np.median(rssi))):.1f} dBm", "#2458A6")
    _draw_metric(pdf, rx + rw * 0.52, ry - 150, rw * 0.48, 62, "Median throughput", f"{float(metrics.get('median_throughput_mbps', np.median(throughput))):.1f} Mbps")
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(rx, 70, f"Grid: {grid['rows']} Ã— {grid['cols']} at {float(grid['cell_size_m']):.2f} m/cell")
    pdf.drawString(rx, 56, f"Engine requested/used: {prediction.get('engine_requested', model_used)} / {model_used}")
    pdf.showPage()

    # Page 2: RSSI heatmap.
    _draw_header(pdf, "Signal Strength Heatmap", layout, 2)
    _draw_heatmap(pdf, signal_image, (28, 42, page_w - 56, page_h - 115), "Strongest predicted RSSI", signal_low, signal_high, "dBm")
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(40, page_h - 79, "Colour range is auto-scaled to this layout (clipped to -95..0 dBm). About -67 dBm is a common robust-service target; below -75 dBm merits checking.")
    pdf.showPage()

    # Page 3: throughput heatmap and coverage distribution.
    _draw_header(pdf, "Throughput & Coverage", layout, 3)
    _draw_heatmap(pdf, throughput_image, (28, 42, page_w * 0.62, page_h - 115), "Estimated throughput", 0, max(10, float(np.nanpercentile(throughput, 95))), "Mbps")
    dist = metrics.get("coverage_class_percentages") if isinstance(metrics.get("coverage_class_percentages"), Mapping) else {}
    bx = page_w * 0.68
    pdf.setFillColor(colors.HexColor("#24364B"))
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(bx, page_h - 92, "Coverage class distribution")
    labels = [("Excellent", "excellent", "#16836F"), ("Good", "good", "#70B67E"), ("Fair", "fair", "#E6B74C"), ("Poor", "poor", "#E58A46"), ("Dead", "dead", "#D94B55")]
    distribution_bar_w = 190.0
    for i, (label, key, color) in enumerate(labels):
        yy = page_h - 125 - i * 35
        val = float(dist.get(key, 0.0))
        pdf.setFillColor(colors.HexColor("#24364B"))
        pdf.setFont("Helvetica", 8)
        pdf.drawString(bx, yy + 17, label)
        pdf.setFillColor(colors.HexColor("#F1F5F9"))
        pdf.roundRect(bx, yy, distribution_bar_w, 13, 4, fill=1, stroke=0)
        fill_w = distribution_bar_w * min(100.0, max(0.0, val)) / 100.0
        if fill_w > 0:
            pdf.setFillColor(colors.HexColor(color))
            pdf.roundRect(bx, yy, max(4.0, fill_w), 13, 4, fill=1, stroke=0)
        pdf.setFillColor(colors.HexColor("#24364B"))
        pdf.drawRightString(bx + distribution_bar_w + 43, yy + 2, f"{val:.1f}%")
    pdf.setFillColor(colors.HexColor("#526174"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(bx, 75, f"Median SINR proxy: {float(metrics.get('median_sinr_db', 0)):.1f} dB")
    pdf.drawString(bx, 61, f"Roaming overlap: {float(metrics.get('roaming_overlap_percentage', 0)):.1f}%")
    pdf.drawString(bx, 47, "Throughput is a model estimate, not measured internet speed.")
    pdf.showPage()

    # Page 4: Recommendations and trust boundaries.
    _draw_header(pdf, "Recommendations, Assumptions & Confidence", layout, 4)
    pdf.setFillColor(colors.HexColor("#24364B"))
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(30, page_h - 77, "Router and coverage recommendations")
    recommendations = _recommendations(layout, rssi, grid)
    y = page_h - 100
    for index, item in enumerate(recommendations, start=1):
        lines = textwrap.wrap(item, width=104, break_long_words=False, break_on_hyphens=False) or [item]
        pdf.setFillColor(colors.HexColor("#167E77"))
        pdf.circle(38, y + 2, 7, fill=1, stroke=0)
        pdf.setFillColor(colors.white)
        pdf.setFont("Helvetica-Bold", 7)
        pdf.drawCentredString(38, y - 0.5, str(index))
        pdf.setFillColor(colors.HexColor("#344256"))
        pdf.setFont("Helvetica", 8.5)
        for line in lines:
            pdf.drawString(52, y, line)
            y -= 12
        y -= 11
        if y < 230:
            break
    confidence_heading_y = max(205.0, min(365.0, y - 4.0))
    pdf.setFillColor(colors.HexColor("#24364B"))
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(30, confidence_heading_y, "Confidence and assumptions")
    sample_count = calibration.get("measurement_count") or calibration.get("n_measurements")
    if calibration and sample_count:
        conf = f"MODERATE (survey calibration metadata present; {sample_count} samples). The residual uncertainty layer is heuristic, not a calibrated probability."
    else:
        conf = "LOW TO MODERATE (uncalibrated propagation simulation; no independent on-site survey samples attached to this report)."
    paragraphs = [
        f"Confidence: {conf}",
        f"Propagation engine: {model_used}. The report reflects the selected engine and any saved layout calibration.",
        "Walls/materials, router transmit power and antenna gain are assumed to match the floor-plan input. Doors, furniture, people, neighboring networks, interference, device orientation, and dynamic fading may differ in reality.",
        "Coverage is threshold-based; SINR and throughput are simplified model estimates. Real throughput depends on Wi-Fi generation, channel width, client capabilities, congestion, backhaul and internet service.",
        "Placement recommendations are heuristic candidates based on weak simulated cells. They are not a guaranteed optimum or a substitute for a calibrated walk-test.",
    ]
    yy = confidence_heading_y - 17
    for p in paragraphs:
        words = p.split()
        line = ""
        for word in words:
            if len(line) + len(word) + 1 > 150:
                pdf.setFillColor(colors.HexColor("#526174"))
                pdf.setFont("Helvetica", 7.5)
                pdf.drawString(32, yy, line)
                yy -= 11
                line = word
            else:
                line = (line + " " + word).strip()
        if line:
            pdf.setFillColor(colors.HexColor("#526174"))
            pdf.setFont("Helvetica", 7.5)
            pdf.drawString(32, yy, line)
            yy -= 11
        yy -= 4
    pdf.save()
    return output.getvalue()

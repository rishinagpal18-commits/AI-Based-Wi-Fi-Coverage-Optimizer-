"""Generate an offline PDF Wi-Fi site report from a layout JSON document."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import configure_logging, load_config  # noqa: E402
from services.service import ServiceError, WifiTwinService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, help="Path to a wifi_twin layout JSON file")
    parser.add_argument("--output", default="reports/wifi_site_report.pdf", help="Output PDF path")
    parser.add_argument("--engine", choices=("physics", "ai"), default=None)
    parser.add_argument("--cell-size", type=float, default=None, help="Grid cell size in metres (0.05-2.0)")
    args = parser.parse_args()
    settings = load_config()
    configure_logging(settings)
    source = Path(args.layout)
    try:
        layout = json.loads(source.read_text(encoding="utf-8"))
        request = {"layout": layout, "engine": args.engine or settings.get("default_engine", "physics"),
                   "cell_size_m": args.cell_size if args.cell_size is not None else max(0.5, float(settings.get("default_cell_size_m", 0.25)))}
        pdf_data = WifiTwinService().site_report(request)
    except (OSError, json.JSONDecodeError, ServiceError, ValueError) as exc:
        logging.error("Report generation failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(pdf_data)
    logging.info("Wrote PDF report path=%s bytes=%s", output.resolve(), len(pdf_data))
    print(f"PDF report: {output.resolve()} ({len(pdf_data):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

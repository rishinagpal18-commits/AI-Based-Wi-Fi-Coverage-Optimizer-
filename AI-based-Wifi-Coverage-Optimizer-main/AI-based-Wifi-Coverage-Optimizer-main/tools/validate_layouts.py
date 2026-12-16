"""Validate all example JSON layouts using the built-in v1 validator."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.validation import validate_layout  # noqa: E402


def main() -> int:
    # Include generated presets as well as the five original top-level examples.
    paths = sorted((ROOT / "examples").rglob("*.json"))
    failed = 0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_layout(data)
        if errors:
            failed += 1
            print(f"FAIL {path.relative_to(ROOT)}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"OK   {path.relative_to(ROOT)}")
    print(f"Checked {len(paths)} layout(s); failures: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

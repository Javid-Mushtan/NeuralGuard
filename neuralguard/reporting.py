
"""Save experiment results for the local dashboard."""
import json
from pathlib import Path


def save_results(phase, rows, quick=False):
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    suffix = "_quick" if quick else ""
    path = output / f"{phase}{suffix}_results.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {path}")

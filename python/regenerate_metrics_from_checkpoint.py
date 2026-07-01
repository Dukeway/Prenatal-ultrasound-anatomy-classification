#!/usr/bin/env python
"""Regenerate prediction and metric CSV files from completed checkpoint JSONL.

This is an offline repair utility. It does not call any API.
"""

from __future__ import annotations

import json
from pathlib import Path

import run_ultrasound_rag_evaluation as ev


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_root = root / "outputs/rag_evaluation_full"
    raw_path = output_root / "raw_outputs/raw_outputs.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    predictions = ev.load_checkpoint(raw_path)
    output_paths = ev.ensure_output_dirs(output_root)
    config_path = output_root / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    config["regenerated_from_checkpoint"] = str(raw_path)
    ev.write_outputs(output_paths, predictions, config)
    print(f"regenerated_predictions={len(predictions)}")
    print(f"metrics_dir={output_root / 'metrics'}")


if __name__ == "__main__":
    main()

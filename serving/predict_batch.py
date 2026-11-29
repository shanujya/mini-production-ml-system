#!/usr/bin/env python3
"""Production-style CLI: score an unseen CSV and write predictions with IDs."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.drift import score_frame as drift_score  # noqa: E402
from serving.inference import records_to_frame, score_frame  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOG = logging.getLogger("predict_batch")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch churn scoring")
    p.add_argument("--input", required=True, type=Path, help="Unseen CSV path")
    p.add_argument("--output", required=True, type=Path, help="Scored CSV path")
    p.add_argument("--drift-report", type=Path, default=None, help="Optional PSI/KS JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        LOG.error("Input file not found: %s", args.input)
        sys.exit(2)

    LOG.info("Reading %s", args.input)
    raw = pd.read_csv(args.input)
    n = len(raw)
    t0 = time.perf_counter()
    frame = records_to_frame(raw)
    scored = score_frame(frame)
    elapsed = time.perf_counter() - t0
    rps = n / elapsed if elapsed else float("inf")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    LOG.info("Wrote %s rows to %s (%.1f records/sec)", n, args.output, rps)

    if args.drift_report:
        report = drift_score(frame)
        report["n_rows"] = n
        report["records_per_sec"] = rps
        args.drift_report.parent.mkdir(parents=True, exist_ok=True)
        args.drift_report.write_text(__import__("json").dumps(report, indent=2))
        LOG.info("Drift report written to %s alerts=%s", args.drift_report, report["alerts"])


if __name__ == "__main__":
    main()

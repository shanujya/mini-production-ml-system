#!/usr/bin/env python3
"""Download the IBM Telco Customer Churn CSV into data/raw/."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RAW_CSV, RAW_DIR, TELCO_URLS  # noqa: E402


def fetch(dest: Path = RAW_CSV) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in TELCO_URLS:
        try:
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size < 10_000:
                dest.unlink(missing_ok=True)
                raise RuntimeError("Downloaded file is too small")
            print(f"Saved {dest} ({dest.stat().st_size} bytes)")
            return dest
        except Exception as exc:  # noqa: BLE001 — try next mirror
            last_error = exc
            print(f"Failed: {exc}")
    raise RuntimeError(f"Could not download Telco churn CSV: {last_error}")


if __name__ == "__main__":
    fetch()

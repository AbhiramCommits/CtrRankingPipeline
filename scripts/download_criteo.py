#!/usr/bin/env python3
"""Download a sample of the real Criteo click logs, with their real days.

Takes one file from each of the first 21 days of the public Criteo 1TB click
logs (CC BY-NC-SA 4.0) and keeps a random 100,000 rows from it. The data is
not redistributed with this repository.

Usage::

    python scripts/download_criteo.py
    python scripts/run_ingest.py --raw data/raw/criteo.parquet --base-ts "2015-02-15 00:00:00"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctr.data.ingest import DAY_COLUMN
from ctr.data.synthetic import ALL_COLUMNS

logger = logging.getLogger("ctr.criteo")

REPO = "datasets/criteo/CriteoClickLogs"
API = f"https://huggingface.co/api/{REPO}/tree/main"
FILES = f"https://huggingface.co/{REPO}/resolve/main"


def _list(path: str) -> list[dict]:
    with urllib.request.urlopen(f"{API}/{path}", timeout=60) as response:
        return json.load(response)


def to_pipeline_schema(frame: pd.DataFrame, day: int) -> pd.DataFrame:
    """Rename the 40 columns (label, 13 integers, 26 categories) and add the day."""
    if frame.shape[1] != len(ALL_COLUMNS):
        raise ValueError(f"expected {len(ALL_COLUMNS)} columns, got {frame.shape[1]}")
    frame = frame.set_axis(ALL_COLUMNS, axis=1)
    return frame.assign(**{DAY_COLUMN: day})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--rows-per-day", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/raw/criteo.parquet")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folders = sorted(item["path"] for item in _list("data"))[: args.days]
    parts = []
    for day, folder in enumerate(folders):
        source = min(
            item["path"] for item in _list(folder) if item["path"].endswith(".parquet")
        )
        with tempfile.NamedTemporaryFile(suffix=".parquet") as handle:
            urllib.request.urlretrieve(f"{FILES}/{source}", handle.name)
            frame = pd.read_parquet(handle.name)
        frame = frame.sample(n=args.rows_per_day, random_state=args.seed)
        parts.append(to_pipeline_schema(frame, day))
        logger.info("%s: click rate %.4f", folder, parts[-1]["label"].mean())

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    logger.info("wrote %d rows to %s", sum(map(len, parts)), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

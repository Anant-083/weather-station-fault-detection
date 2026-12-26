"""Basic, reusable cleaning helpers for weather station observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def clean_data(frame: pd.DataFrame, timestamp_column: str | None = None) -> pd.DataFrame:
    """Normalize column names, parse an optional timestamp, and remove duplicate rows.

    This deliberately does not impute missing values or alter measurements.
    """
    cleaned = frame.copy()
    cleaned.columns = [str(column).strip().lower().replace(" ", "_") for column in cleaned.columns]
    if timestamp_column:
        normalized = timestamp_column.strip().lower().replace(" ", "_")
        if normalized not in cleaned.columns:
            raise ValueError(f"Timestamp column {timestamp_column!r} not found")
        cleaned[normalized] = pd.to_datetime(cleaned[normalized], errors="coerce", utc=True)
        cleaned = cleaned.sort_values(normalized, kind="stable")
    return cleaned.drop_duplicates().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input CSV file")
    parser.add_argument("output", type=Path, help="Output cleaned CSV file")
    parser.add_argument("--timestamp-column", help="Optional timestamp column name")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean_data(pd.read_csv(args.input), args.timestamp_column).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()


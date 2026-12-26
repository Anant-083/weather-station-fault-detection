"""Inject simple, reproducible synthetic faults into numeric measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def inject_faults(
    frame: pd.DataFrame,
    columns: list[str],
    fraction: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Add a binary ``fault`` label and inject point spikes into selected columns."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing requested columns: {missing}")
    result = frame.copy()
    result["fault"] = 0
    count = int(round(len(result) * fraction))
    if count == 0 or not columns or result.empty:
        return result
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(result), size=min(count, len(result)), replace=False)
    result.loc[result.index[rows], "fault"] = 1
    for column in columns:
        values = pd.to_numeric(result.loc[result.index[rows], column], errors="coerce")
        scale = float(pd.to_numeric(result[column], errors="coerce").std())
        if np.isfinite(scale) and scale > 0:
            result.loc[result.index[rows], column] = values + rng.choice([-1.0, 1.0], len(rows)) * 6 * scale
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--columns", nargs="+", required=True)
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inject_faults(pd.read_csv(args.input), args.columns, args.fraction, args.seed).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()


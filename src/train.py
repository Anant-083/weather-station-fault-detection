"""Fit the final XGBoost fault classifier from labeled training CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier


FEATURES = ["temperature", "humidity", "pressure"]


def train(input_paths: list[Path], model_path: Path, target: str = "fault") -> None:
    """Fit on the supplied training years and save a model bundle."""
    frames = [pd.read_csv(path) for path in input_paths]
    frame = pd.concat(frames, ignore_index=True)
    if target not in frame:
        raise ValueError(f"Target column {target!r} is missing")
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    x = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    positive = int(y.sum())
    negative = len(y) - positive
    model = XGBClassifier(
        n_estimators=350,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=1.0,
        min_child_weight=3,
        reg_lambda=1.0,
        scale_pos_weight=negative / max(positive, 1),
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "target": target}, model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Training CSV files only")
    parser.add_argument("--model", type=Path, default=Path("models/xgboost_fault_classifier.joblib"))
    parser.add_argument("--target", default="fault")
    args = parser.parse_args()
    train(args.inputs, args.model, args.target)


if __name__ == "__main__":
    main()

"""Evaluate a saved classifier once on a supplied final holdout CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate(input_path: Path, model_path: Path, output_path: Path) -> pd.DataFrame:
    """Score every row in the holdout and write aggregate metrics to CSV."""
    frame = pd.read_csv(input_path)
    bundle = joblib.load(model_path)
    target = bundle["target"]
    if target not in frame:
        raise ValueError(f"Target column {target!r} is missing")
    x = frame[bundle["features"]].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    model = bundle["model"]
    predicted = model.predict(x)
    probability = model.predict_proba(x)[:, 1]
    scores = pd.DataFrame([{
        "dataset": input_path.name,
        "rows": len(frame),
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
    }])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path, index=False)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Final labeled holdout CSV")
    parser.add_argument("--model", type=Path, default=Path("models/xgboost_fault_classifier.joblib"))
    parser.add_argument("--output", type=Path, default=Path("results/xgboost_2025_scores.csv"))
    args = parser.parse_args()
    print(evaluate(args.input, args.model, args.output).to_string(index=False))


if __name__ == "__main__":
    main()

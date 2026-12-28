"""Try several settings and score each on five faulty copies of 2024.

Run from the project root:
    python src/experiment.py
Reads data/processed/dumdum_hourly.csv. The 2025 test year is not used.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

SENSORS = ["temperature", "humidity", "pressure"]
SIZES = {"spike": {"temperature": (5, 12), "humidity": (20, 40), "pressure": (5, 12)},
         "drift": {"temperature": (2, 6), "humidity": (8, 25), "pressure": (2, 8)}}
# fault: (number of events, min hours, max hours)
TRAIN_PLAN = {"drift": (12, 48, 168), "stuck": (30, 6, 24), "spike": (60, 1, 1)}
VAL_PLAN = {"drift": (2, 48, 168), "stuck": (8, 6, 24), "spike": (60, 1, 1)}


def add_faults(part, seed, plan):
    """Same method as the notebook."""
    rng = np.random.default_rng(seed)
    out = part.copy()
    out["fault"] = 0
    out["fault_type"] = "normal"
    for kind, (events, low, high) in plan.items():
        done = 0
        while done < events:
            column = str(rng.choice(SENSORS))
            length = int(rng.integers(low, high + 1))
            start = int(rng.integers(0, len(out) - length))
            rows = out.index[start:start + length]
            values = out.loc[rows, column].to_numpy(copy=True)
            if np.isnan(values[0]) or np.isnan(values).mean() > 0.1 or out.loc[rows, "fault"].any():
                continue
            if kind == "stuck":
                new = np.full(length, values[0])
            else:
                size = rng.uniform(*SIZES[kind][column])
                sign = rng.choice([-1, 1])
                if column == "humidity" and not 0 <= np.nanmean(values) + sign * size <= 100:
                    sign = -sign
                ramp = 1 if kind == "spike" else np.linspace(0, 1, length)
                new = values + sign * size * ramp
            if column == "humidity":
                new = new.clip(0, 100)
            out.loc[rows, column] = new
            out.loc[rows, "fault"] = 1
            out.loc[rows, "fault_type"] = kind
            done += 1
    return out


def build(frame, same_hour):
    """Features from the current and earlier hours only."""
    out = frame[SENSORS].copy()
    for name in SENSORS:
        s = frame[name]
        out[f"{name}_change"] = s.diff()
        out[f"{name}_same_for"] = s.groupby((s != s.shift()).cumsum()).cumcount()
        for window in (6, 24, 72, 168):
            roll = s.rolling(window, min_periods=3)
            out[f"{name}_gap_{window}"] = s - roll.mean()
            out[f"{name}_std_{window}"] = roll.std()
        daily = s.rolling(24, min_periods=12).mean()
        out[f"{name}_week_shift"] = daily - daily.shift(168)
        if same_hour:
            past = pd.concat([s.shift(24 * k) for k in range(1, 8)], axis=1)
            out[f"{name}_vs_week"] = s - past.median(axis=1)
            out[f"{name}_vs_week_24h"] = out[f"{name}_vs_week"].rolling(24, min_periods=6).mean()
    out["hour"] = frame.index.hour
    out["month"] = frame.index.month
    return out


def run(label, train_year, val_sets, copies=5, depth=4, same_hour=False):
    train = [add_faults(train_year, seed, TRAIN_PLAN) for seed in range(10, 10 + copies)]
    x = pd.concat([build(c, same_hour) for c in train])
    y = pd.concat([c["fault"] for c in train])
    model = XGBClassifier(
        n_estimators=350, max_depth=depth, learning_rate=0.05, subsample=0.9,
        min_child_weight=3, tree_method="hist", random_state=42,
        scale_pos_weight=(y == 0).sum() / y.sum(),
    )
    model.fit(x, y)
    scores = [model.predict_proba(build(v, same_hour))[:, 1] for v in val_sets]

    truth = np.concatenate([v["fault"] for v in val_sets])
    precision, recall, cuts = precision_recall_curve(truth, np.concatenate(scores))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    cut = cuts[f1[:-1].argmax()]

    rows = []
    for v, p in zip(val_sets, scores):
        flagged = p >= cut
        hit = (flagged & (v["fault"] == 1)).sum()
        pr = hit / max(flagged.sum(), 1)
        rc = hit / v["fault"].sum()
        row = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9)}
        for kind in VAL_PLAN:
            row[kind] = flagged[(v["fault_type"] == kind).to_numpy()].mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    mean = table.mean()
    print(f"{label:22} cut={cut:.2f} " + " ".join(f"{k}={mean[k]:.3f}" for k in table)
          + f" f1_range={table.f1.min():.2f}-{table.f1.max():.2f}", flush=True)


def main():
    hourly = pd.read_csv("data/processed/dumdum_hourly.csv", index_col=0, parse_dates=True)
    train_year = hourly[hourly.index.year == 2023]
    val_sets = [add_faults(hourly[hourly.index.year == 2024], seed, VAL_PLAN) for seed in range(100, 105)]

    run("20 copies", train_year, val_sets, copies=20)
    run("40 copies", train_year, val_sets, copies=40)
    run("20, depth 6", train_year, val_sets, copies=20, depth=6)
    run("20, same hour", train_year, val_sets, copies=20, same_hour=True)
    run("20, depth 6, same hour", train_year, val_sets, copies=20, depth=6, same_hour=True)


if __name__ == "__main__":
    main()
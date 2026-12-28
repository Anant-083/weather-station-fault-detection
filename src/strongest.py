"""Compare stronger setups on 2024, keep the best, then report it on 2025.

Run from the project root (experiment.py must be in src):
    python src/strongest.py
"""

import io
import re
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from experiment import SENSORS, TRAIN_PLAN, VAL_PLAN, add_faults, build

BASE = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"
HOME_ID, HOME = "INU042809-1", (22.65, 88.45)
CACHE = Path("data/raw/neighbour_hourly.csv")
LIMITS = {"temperature": (-5, 50), "humidity": (0, 100), "pressure": (950, 1050)}


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read().decode("utf-8", "replace")


def nearby_stations(text):
    """Station IDs within 200 km, closest first."""
    found = []
    for line in text.splitlines():
        match = re.match(r'"?([A-Z]{2}[A-Z0-9\-]{9})\b[",\s]+(-?\d+\.\d+)[",\s]+(-?\d+\.\d+)', line)
        if not match or match[1][:11] == HOME_ID[:11]:
            continue
        lat, lon = float(match[2]), float(match[3])
        km = 111 * np.hypot(lat - HOME[0], (lon - HOME[1]) * np.cos(np.radians(HOME[0])))
        if km <= 200:
            found.append((km, match[1]))
    return sorted(found)


def hourly_from(text):
    raw = pd.read_csv(io.StringIO(text), sep="|", low_memory=False)
    data = raw[["temperature", "relative_humidity", "altimeter"]].apply(pd.to_numeric, errors="coerce")
    data.columns = SENSORS
    data.index = pd.to_datetime(raw["DATE"])
    for name, (low, high) in LIMITS.items():
        data.loc[~data[name].between(low, high), name] = np.nan
    return data.resample("1h").median()


def neighbour():
    if CACHE.exists():
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)
    try:
        stations = nearby_stations(fetch(f"{BASE}/doc/ghcnh-station-list.csv"))
    except Exception as error:
        print("Could not get the station list:", error)
        return None
    for km, station in stations[:25]:
        try:
            years = [hourly_from(fetch(f"{BASE}/access/by-year/{y}/psv/GHCNh_{station}_{y}.psv"))
                     for y in (2023, 2024, 2025)]
        except Exception:
            continue
        if min(part["temperature"].count() for part in years) < 4000:
            continue
        data = pd.concat(years)
        data.to_csv(CACHE)
        print(f"Neighbour station: {station}, about {km:.0f} km away")
        return data
    print("No nearby station with enough data")
    return None


def features(frame, other):
    x = build(frame, True)
    if other is not None:
        near = other.reindex(frame.index)
        for name in SENSORS:
            gap = frame[name] - near[name]
            usual = gap.rolling(168, min_periods=24).median()
            x[f"{name}_near"] = gap
            x[f"{name}_near_shift"] = gap - usual
            x[f"{name}_near_shift_24h"] = x[f"{name}_near_shift"].rolling(24, min_periods=6).mean()
    return x


def fit(copies, other, keep=None):
    x = pd.concat([features(c, other) for c in copies])
    kind = pd.concat([c["fault_type"] for c in copies])
    if keep:
        rows = kind.isin(["normal", *keep]).to_numpy()
        x, kind = x[rows], kind[rows]
    y = (kind != "normal").astype(int)
    model = XGBClassifier(
        n_estimators=350, max_depth=6, learning_rate=0.05, subsample=0.9,
        min_child_weight=3, tree_method="hist", random_state=42,
        scale_pos_weight=(y == 0).sum() / y.sum(),
    )
    return model.fit(x, y)


def probabilities(models, frame, other, window):
    """One score per model; slow faults are averaged over the last `window` hours."""
    x = features(frame, other)
    scores = [m.predict_proba(x)[:, 1] for m in models]
    if len(scores) == 2:
        scores[1] = pd.Series(scores[1]).rolling(window, min_periods=1).mean().to_numpy()
    return scores


def flag(scores, cuts):
    return np.logical_or.reduce([s >= c for s, c in zip(scores, cuts)])


def f1(flagged, truth):
    return 2 * (flagged & truth).sum() / max(flagged.sum() + truth.sum(), 1)


def best_cuts(scores, truth):
    grid = np.linspace(0.05, 0.99, 48)
    if len(scores) == 1:
        options = [(c,) for c in grid]
    else:
        options = [(a, b) for a in grid for b in grid]
    return max(options, key=lambda cuts: f1(flag(scores, cuts), truth))


def report(flagged, frame):
    truth = (frame["fault"] == 1).to_numpy()
    hit = (flagged & truth).sum()
    row = {"precision": hit / max(flagged.sum(), 1), "recall": hit / truth.sum(), "f1": f1(flagged, truth)}
    for kind in ("spike", "stuck", "drift"):
        row[kind] = flagged[(frame["fault_type"] == kind).to_numpy()].mean()
    return row


def plot(frame, flagged, path):
    truth = (frame["fault"] == 1).to_numpy()
    figure, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    for axis, name in zip(axes, SENSORS):
        axis.plot(frame.index, frame[name], color="0.6", linewidth=0.6)
        for mask, color, label in ((truth & flagged, "green", "caught"),
                                   (truth & ~flagged, "red", "missed"),
                                   (~truth & flagged, "orange", "false alarm")):
            axis.scatter(frame.index[mask], frame[name][mask], s=8, color=color, label=label)
        axis.set_ylabel(name)
    axes[0].legend()
    axes[0].set_title("One faulty copy of 2025 (a fault affects only one of the three sensors)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def main():
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    hourly = pd.read_csv("data/processed/dumdum_hourly.csv", index_col=0, parse_dates=True)
    year = lambda y: hourly[hourly.index.year == y]
    other = neighbour()

    train = [add_faults(year(2023), s, TRAIN_PLAN) for s in range(10, 30)]
    val = [add_faults(year(2024), s, VAL_PLAN) for s in range(100, 105)]
    truth = np.concatenate([(v["fault"] == 1).to_numpy() for v in val])

    best = None
    for near_name, near in [("one station", None)] + ([("with neighbour", other)] if other is not None else []):
        single = [fit(train, near)]
        split = [fit(train, near, ["spike"]), fit(train, near, ["stuck", "drift"])]
        for label, models, windows in (("single model", single, [1]), ("split models", split, [1, 3, 6, 12])):
            for window in windows:
                per_copy = [probabilities(models, v, near, window) for v in val]
                pooled = [np.concatenate([p[i] for p in per_copy]) for i in range(len(models))]
                cuts = best_cuts(pooled, truth)
                score = np.mean([f1(flag(p, cuts), (v["fault"] == 1).to_numpy())
                                 for p, v in zip(per_copy, val)])
                name = f"{near_name}, {label}, smooth {window}h"
                print(f"{name:45} 2024 f1={score:.3f}", flush=True)
                if best is None or score > best["score"]:
                    best = {"score": score, "name": name, "cuts": cuts, "window": window,
                            "near": near, "split": len(models) == 2}

    print("\nBest:", best["name"])
    final_train = [add_faults(year(y), s, TRAIN_PLAN) for y in (2023, 2024) for s in range(10, 20)]
    near = best["near"]
    kinds = [["spike"], ["stuck", "drift"]] if best["split"] else [None]
    models = [fit(final_train, near, k) for k in kinds]

    rows = []
    for seed in range(200, 205):
        copy = add_faults(year(2025), seed, VAL_PLAN)
        flagged = flag(probabilities(models, copy, near, best["window"]), best["cuts"])
        rows.append(report(flagged, copy))
        if seed == 200:
            plot(copy, flagged, "results/faults_2025.png")
    mean = pd.DataFrame(rows).mean()
    print("\nAverage on five copies of 2025")
    print(mean.round(3).to_string())

    joblib.dump({"models": models, "cuts": best["cuts"], "window": best["window"],
                 "uses_neighbour": near is not None}, "models/strongest.joblib", compress=3)
    lines = [f"Best setup on 2024: {best['name']} (F1 {best['score']:.2f}).", "",
             "| Average of five faulty copies of 2025 | Score |", "| --- | ---: |"]
    lines += [f"| {key} | {value:.2f} |" for key, value in mean.items()]
    Path("results/strongest_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

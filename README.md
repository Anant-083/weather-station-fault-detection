# Weather Station Fault Detection

Detecting faulty readings from Automatic Weather Stations (AWS) using machine learning.

**Status:** Baseline XGBoost model trained and evaluated on the 2025 holdout.

## Problem

Weather stations run unattended. A sensor can get stuck, drift or send wrong values, and bad data can affect forecasts and warnings. Simple range checks can miss subtle faults.

This project is based on the Smart India Hackathon 2026 problem statement SIH26073. It is an independent learning project, not a hackathon submission.

## Goal

Using these three readings:

- Temperature (°C)
- Altimeter setting (hPa)
- Relative humidity (%)

the model should flag faulty readings and distinguish sensor problems from real weather events.

## Data

The station data source is NOAA Global Historical Climatology Network hourly (GHCNh), station INU042809. The unchanged yearly source files belong in `data/raw/`. The cleaned hourly data is in `data/processed/`.

Fault labels are synthetic because the source observations do not label sensor faults. The prepared splits contain injected spikes, stuck values and drift:

| Split | Year | Rows | Use |
| --- | ---: | ---: | --- |
| `train.csv` | 2023 | 8,760 | Training |
| `val.csv` | 2024 | 8,784 | Included in final training set |
| `test.csv` | 2025 | 8,760 | Final holdout, evaluated once |

## Method

The XGBoost classifier uses temperature, humidity and pressure readings as features. It was fitted on the combined 2023 and 2024 splits. The 2025 split was held out for final evaluation.

To reproduce the run from the project root:

```powershell
python src/train.py data/processed/train.csv data/processed/val.csv
python src/evaluate.py data/processed/test.csv
```

The saved model bundle is `models/xgboost_fault_classifier.joblib`; the final metric table is `results/xgboost_2025_scores.csv`.

## Final 2025 results

| Metric | Score |
| --- | ---: |
| Accuracy | 0.8632 |
| Precision | 0.1381 |
| Recall | 0.4457 |
| F1 | 0.2108 |
| ROC AUC | 0.6717 |

The low precision means many flagged readings are false alarms. These scores measure detection of the injected fault patterns in this one station and year; they do not establish performance on real, independently labeled sensor faults.

## Limitations

- Faults are simulated, so real-world performance may differ.
- Evaluation covers one station and a single held-out year.
- The model does not yet provide explanations for individual flags.

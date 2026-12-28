# 🌦️ WEATHER STATION FAULT DETECTION

**Machine learning-based sensor fault detection for automatic weather stations**

Detects potentially faulty temperature, humidity and pressure readings using XGBoost, NOAA weather data and synthetic faults.

Inspired by Smart India Hackathon 2026 (SIH26073). This is an independent learning project.

## 🎯 Problem

Weather stations run unattended. A sensor can spike, get stuck or slowly drift, and bad data can affect forecasts and warnings.

## ⚙️ Method

- **Data:** NOAA GHCNh observations for Dum Dum, Kolkata (`INU042809`), 2023 to 2025, resampled to hourly.
- **Faults:** spikes, stuck values and drift are injected, because the source data has no fault labels.
- **Features:** built from current and past readings, such as change, repeat length and gap from recent days.
- **Models:** one XGBoost model for spikes and one for stuck values and drift (scores averaged over 3 hours).
- **Training:** the setup and thresholds were chosen on five faulty copies of 2024, using models trained on faulty copies of 2023. The final models were then retrained on 2023 and 2024.
- **Saved model:** `models/strongest.joblib`.

## 📊 Results on 2025 (average of five faulty copies)

| Metric | Score |
| --- | ---: |
| Precision | 0.92 |
| Recall | 0.46 |
| F1 | 0.61 |
| Spikes caught | 94% |
| Stuck values caught | 65% |
| Drift caught | 23% |

![Caught and missed faults](results/faults_2025.png)

## ⚠️ Limitations

- Drift is mostly missed, and over half of faulty hours go undetected.
- A neighbour station about 164 km away did not improve the 2024 score.
- Faults are simulated and 2025 was looked at more than once, so real performance may differ.

## ▶️ How to Run

```bash
git clone https://github.com/Anant-083/weather-station-fault-detection.git
cd weather-station-fault-detection
pip install -r requirements.txt
```

Run `notebooks/01_explore_data.ipynb` to download and prepare the data, then from the project root:

```bash
python src/strongest.py
```

`src/strongest.py` tries to download a neighbour station automatically for the comparison. `src/find_station.py` is an optional helper that searches for one and shows each step.

## 🛠️ Tech Stack

**Python | XGBoost | Scikit-learn | Pandas | NumPy | Matplotlib | Jupyter Notebook**

## 👨‍💻 Author

**Anant Paul** · https://github.com/Anant-083

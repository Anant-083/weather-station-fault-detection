# 🌦️ WEATHER STATION FAULT DETECTION

**Machine Learning-Based Sensor Fault Detection for Automatic Weather Stations**

A machine learning project that detects potentially faulty weather station readings using **XGBoost**, historical NOAA weather data, and synthetic fault simulation.

Inspired by Smart India Hackathon 2026 (SIH26073). This is an independent learning project.

## 🎯 Problem Statement

Automatic Weather Stations (AWS) sometimes produce incorrect readings due to sensor failures.

Traditional rule-based checks can miss subtle abnormalities or flag genuine weather changes as faults.

Our goal is to develop a system that detects sensor faults while minimizing false alarms.

## ⚙️ Methodology

We implemented a supervised machine learning approach using **XGBoost Classification**.

**1. Data Collection**
- Used NOAA GHCNh hourly weather observations.
- Station: `INU042809`
- Features: Temperature, pressure, and humidity.

**2. Data Preparation**
- Cleaned and organized historical observations.
- Injected three synthetic fault patterns:
  - **Spike:** Sudden abnormal readings.
  - **Stuck:** Unchanging sensor values.
  - **Drift:** Gradual measurement deviation.

**3. Model Training**
- Algorithm: XGBoost Classifier
- Training data: 2023 and 2024
- Testing data: 2025
- Total observations: 26,304

**4. Model Evaluation**
- Evaluated the classifier on the held-out 2025 dataset.
- Measured accuracy, precision, recall, F1 score, and ROC AUC.

## 📊 Results

| Metric | Score |
|--------|------:|
| Accuracy | 86.32% |
| Precision | 13.81% |
| Recall | 44.57% |
| F1 Score | 0.2108 |
| ROC AUC | 0.6717 |

**Observation:** The model provides an initial baseline but still produces many false alarms and misses some injected faults.

## 💡 Our Approach

Instead of relying exclusively on predefined thresholds, we trained a classifier using historical observations with simulated sensor faults.

Key aspects:
- Real historical weather measurements.
- Controlled simulation of different sensor faults.
- Chronological training and testing.
- Transparent reporting of model performance.

This is an experimental baseline, not a claim of superiority over existing systems.

## 🚀 Future Improvements

- [ ] Add time-series features for better fault detection.
- [ ] Improve precision and reduce false alarms.
- [ ] Detect individual fault types more accurately.
- [ ] Compare readings from nearby weather stations.
- [ ] Distinguish genuine weather events from sensor failures.
- [ ] Introduce explainable AI and real-time monitoring.

## 🛠️ Tech Stack

**Python | XGBoost | Scikit-learn | Pandas | NumPy | Jupyter Notebook**

## ▶️ How to Run

Clone the repository:

```bash
git clone https://github.com/Anant-083/weather-station-fault-detection.git
cd weather-station-fault-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

After preparing the required datasets in `data/processed/`, run:

```bash
python src/train.py data/processed/train.csv data/processed/val.csv
python src/evaluate.py data/processed/test.csv
```

**Note:** The datasets are not included in the repository.

## 👨‍💻 Author

**Anant Paul**

GitHub: https://github.com/Anant-083

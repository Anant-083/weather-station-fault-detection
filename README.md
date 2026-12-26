# 🌦️ Weather Station Fault Detection

### Machine Learning-Based Fault Detection for Automatic Weather Stations

An end-to-end machine learning project designed to identify potentially faulty sensor readings from Automatic Weather Stations (AWS).

The project explores how machine learning can help detect abnormal weather observations, including sudden spikes, stuck sensor values, and gradual sensor drift.

**Project Status:** Baseline XGBoost model trained and evaluated on the 2025 holdout dataset.

---

## 📌 Overview

Automatic Weather Stations continuously collect environmental measurements such as temperature, atmospheric pressure, and relative humidity.

However, sensors operating in unattended environments can develop faults that compromise data quality.

Traditional threshold-based validation may detect extreme readings but can struggle with more subtle sensor abnormalities.

This project investigates a machine learning approach to detecting potentially faulty observations.

### Project Objectives

- Identify abnormal sensor readings.
- Detect simulated spikes, stuck values, and sensor drift.
- Evaluate the effectiveness of XGBoost for fault detection.
- Investigate the limitations of machine learning-based sensor validation.
- Explore methods for distinguishing sensor faults from genuine weather variations.

> **Note:** This independent learning project is inspired by Smart India Hackathon 2026 problem statement SIH26073. It is not an official hackathon submission.

---

## 🎯 Problem Statement

Weather monitoring systems depend on reliable observations.

Faulty readings can negatively affect:

- Weather forecasting
- Environmental monitoring
- Early warning systems
- Climate data analysis
- Automated decision-making systems

The challenge is to identify suspicious observations while minimizing false alarms caused by legitimate weather changes.

---

## 🧠 Machine Learning Approach

The project implements an XGBoost classifier for detecting potentially faulty weather observations.

### Input Features

| Feature | Unit | Description |
|---------|------|-------------|
| Temperature | °C | Atmospheric temperature |
| Altimeter Setting | hPa | Atmospheric pressure measurement |
| Relative Humidity | % | Atmospheric moisture level |

### Fault Types

The dataset contains synthetically injected examples of three sensor fault patterns.

**1. Spike Faults**

Sudden abnormal changes in sensor measurements.

**2. Stuck Sensor Faults**

Sensor readings that remain unchanged when variation would normally be expected.

**3. Drift Faults**

Gradual deviations in sensor measurements over time.

---

## 📊 Dataset

### Data Source

**NOAA Global Historical Climatology Network Hourly (GHCNh)**

- Station ID: `INU042809`
- Training period: 2023–2024
- Evaluation period: 2025

The original station observations do not contain independently verified sensor fault labels.

Therefore, synthetic faults were injected into the prepared dataset to support supervised learning.

### Dataset Distribution

| Dataset | Year | Records | Purpose |
|---------|------|---------|---------|
| Training | 2023 | 8,760 | Model training |
| Validation | 2024 | 8,784 | Included in final model fitting |
| Testing | 2025 | 8,760 | Final holdout evaluation |

**Total observations: 26,304**

The 2025 dataset was kept separate from the final training data.

---

## ⚙️ Technology Stack

### Programming Language
- Python

### Machine Learning
- XGBoost
- Scikit-learn

### Data Processing
- Pandas
- NumPy

### Development Tools
- Visual Studio Code
- Jupyter Notebook
- Git and GitHub

---

## 🔄 Project Workflow

The project follows these stages:

1. **Data Collection**
   - Obtain historical hourly weather observations.

2. **Data Preprocessing**
   - Prepare and clean weather measurements.

3. **Synthetic Fault Injection**
   - Introduce simulated spike, stuck, and drift faults.

4. **Feature Preparation**
   - Prepare temperature, pressure, and humidity inputs.

5. **Model Training**
   - Train the XGBoost classifier using 2023 and 2024 data.

6. **Model Evaluation**
   - Evaluate predictions against the 2025 holdout dataset.

7. **Performance Analysis**
   - Examine classification metrics and model limitations.

---

## 📈 Model Performance

### Final Evaluation: 2025 Holdout Dataset

| Evaluation Metric | Score |
|-------------------|-------|
| Accuracy | 86.32% |
| Precision | 13.81% |
| Recall | 44.57% |
| F1 Score | 0.2108 |
| ROC AUC | 0.6717 |

### Results Interpretation

The baseline classifier achieves an accuracy of approximately 86.32%.

However, accuracy alone does not adequately describe fault detection performance.

The model's relatively low precision indicates that many flagged observations are false alarms.

Its recall indicates that the classifier identifies approximately 44.57% of the synthetically labeled faulty observations.

These results demonstrate the limitations of the current baseline and highlight opportunities for further improvement.

**Important:** These metrics represent performance on injected fault patterns from one weather station. They should not be interpreted as validated real-world sensor fault detection performance.

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Anant-083/weather-station-fault-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd weather-station-fault-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Training and Evaluation

The prepared datasets are expected in:

```text
data/processed/
```

### Train the Model

```bash
python src/train.py data/processed/train.csv data/processed/val.csv
```

### Evaluate the Model

```bash
python src/evaluate.py data/processed/test.csv
```

### Generated Artifacts

**Trained Model**

```text
models/xgboost_fault_classifier.joblib
```

**Evaluation Results**

```text
results/xgboost_2025_scores.csv
```

**Note:** Raw and processed datasets are excluded from version control. Reproducing the experiment requires preparing the corresponding datasets locally.

---

## ⚠️ Current Limitations

The current implementation has several important limitations:

- Sensor faults are synthetically generated.
- Evaluation is limited to one weather station.
- Generalization across geographical regions has not been established.
- The classifier has relatively low precision and recall.
- Individual predictions do not currently include explanations.
- Performance on independently verified real-world sensor faults remains unknown.

---

## 🔮 Future Improvements

Potential directions for further development include:

- [ ] Improve precision and recall.
- [ ] Experiment with additional machine learning algorithms.
- [ ] Explore temporal features for detecting gradual sensor drift.
- [ ] Evaluate performance across multiple weather stations.
- [ ] Investigate explainable AI techniques.
- [ ] Develop visualization tools for fault monitoring.
- [ ] Explore real-time fault detection.

---

## 📚 References

- NOAA Global Historical Climatology Network Hourly (GHCNh)
- XGBoost Machine Learning Framework
- Smart India Hackathon 2026, Problem Statement SIH26073

---

## 👨‍💻 Author

**Anant Paul**

GitHub: [@Anant-083](https://github.com/Anant-083)

---

⭐ If you find this project interesting, consider starring the repository.

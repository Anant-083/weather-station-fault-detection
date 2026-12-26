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

The 

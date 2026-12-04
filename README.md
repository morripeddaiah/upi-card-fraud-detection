---
title: SentinelPay Fraud Detection SOC
emoji: 🛡️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# SentinelPay — Real-Time Credit Card & UPI Fraud Detection

A real-time fraud detection and Security Operations Center (SOC) platform combining **supervised ML (`RandomForestClassifier`)**, **unsupervised anomaly detection (`IsolationForest`)**, and **deterministic security rules** to score Credit Card and UPI transactions in milliseconds.

## Features

- **Hybrid ML + Security Rules Scoring**:
  - `RandomForestClassifier` (`class_weight='balanced'`) trained on stratified imbalanced Card & UPI behavioral data.
  - `IsolationForest` trained on legitimate behavior to catch zero-day outliers.
  - Deterministic security checks (PIN/OTP brute-force attempts, 1-hour velocity bursts, impossible travel distance, unrecognized device + spend spike, late-night high-value transactions).
- **Actionable Risk Decisions**: Outputs `APPROVE` (< 35%), `STEP_UP_OTP` (35%–69.9%), or `BLOCK` (>= 70%) with human-readable explanations.
- **Model Evaluation & Explainability**: Tracks ROC-AUC, PR-AUC, Precision, Recall, F1, Confusion Matrix, and top feature importances.
- **SOC Audit Dashboard**: Real-time transaction scorer, live stream simulator, decision/channel filters, and analyst review workflow (`CONFIRMED_FRAUD` / `FALSE_POSITIVE`).

## Tech Stack

- **ML & Data Science**: Python 3.12, `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Backend & Storage**: FastAPI, Pydantic v2, SQLite
- **Frontend**: HTML5, CSS3, Vanilla JS, Chart.js
- **Testing**: Pytest + FastAPI `TestClient`

## Getting Started

```powershell
cd upi-card-fraud-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser (Swagger API docs at `http://127.0.0.1:8000/docs`).

## Running Tests

```powershell
pytest -v
```

# IAM Behavioral Anomaly Detection System

An unsupervised deep learning anomaly detection system for user behavioral analysis within a JVM-based IAM (Identity & Access Management) ecosystem.

## Overview

- **Unsupervised Learning:** Autoencoder trained exclusively on normal behavioral sessions.
- **Symmetric Architecture:** Input (11) -> 32 -> 16 -> Latent (6) -> 16 -> 32 -> Output (11).
- **Linear Output:** Unbounded linear output ensures extreme outliers produce severe reconstruction error.
- **Feature Preprocessing:** Cyclic sine/cosine encoding for `Hour` and `Day of Week`; `log(1+x)` compression for `Geolocation Distance`.
- **Model Segregation:** Separate models for Standard (`model_standard.pt`) and Privileged (`model_privileged.pt`) users.
- **Dynamic Thresholding:** 99th percentile calibration on validation reconstruction errors.
- **Explainability & MDR Compliance:** Per-feature reconstruction error attribution ranking root cause signals.
- **ONNX Deployment:** Exportable to ONNX for JVM microservice execution with sub-100ms latency.

---

## Directory Structure

```
anomaly-finder/
│
├── src/
│   ├── __init__.py
│   ├── model.py              # Autoencoder class definition (32->16->6->16->32)
│   ├── preprocess.py         # Feature engineering (cyclic encoding, scaling)
│   ├── train.py              # Manual PyTorch training loop, threshold calculation
│   └── inference.py          # Multi-model prediction, per-feature error attribution
│
├── admin/
│   ├── __init__.py
│   ├── cli.py                # Admin CLI for single-session scoring
│   ├── api.py                # FastAPI REST endpoint
│   └── config.py             # Thresholds, model paths, environment vars
│
├── models/                   # Model checkpoints and scalers
│   ├── model_standard.pt
│   ├── model_privileged.pt
│   ├── model_standard.onnx
│   ├── model_privileged.onnx
│   ├── scaler_standard.pkl
│   └── scaler_privileged.pkl
│
├── notebooks/                # Interactive exploration & walkthroughs
│   ├── 01_exploration.ipynb  # EDA & cyclic feature transformations
│   ├── 02_training.ipynb     # Autoencoder training & threshold calibration
│   └── 03_dashboard.ipynb    # Admin dashboard & attribution visualization
│
├── outputs/                  # Reports and plots
│   ├── loss_curves.png
│   ├── threshold_report.txt
│   └── anomalies_log.csv
│
├── docs/
│   └── adr/
│       ├── ADR-001-009.md    # Architectural Decision Records 1-9
│       └── ADR-010-Python-Stack.md
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_inference.py
│
├── main.py                   # Full pipeline orchestrator
├── train_privileged.py       # Dedicated privileged model training
├── export_onnx.py            # ONNX export utility
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Full Training & Evaluation Pipeline

```bash
python main.py
```

### 3. Run Admin CLI

```bash
python admin/cli.py --hour 14 --day 2 --geo-distance 15 --duration 1800 --resources 12 --failed-logins 0 --data-transfer 15 --concurrent-sessions 1 --actions 45
```

### 4. Start REST API

```bash
uvicorn admin.api:app --host 0.0.0.0 --port 8000
```

### 5. Run Test Suite

```bash
pytest tests/
```

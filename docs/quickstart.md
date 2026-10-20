# Quickstart Guide

This guide walks through setting up the environment, training the unsupervised autoencoders, running inference via CLI
and REST API, and executing the test suite.

---

## 1. Installation & Environment Setup

Ensure Python 3.10+ (Python 3.12 recommended) is installed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src:.
```

---

## 2. Run Full Training

Execute the end-to-end orchestration pipeline to generate synthetic normal/anomalous session baselines, train the
standard and privileged autoencoders, calibrate 99th percentile thresholds, generate loss plots, and export ONNX models.

```bash
python scripts/train_model.py
```

### Outputs Generated:

- `models/model_standard.pt`, `models/model_privileged.pt`
- `models/model_standard.onnx`, `models/model_privileged.onnx`
- `models/scaler_standard.pkl`, `models/scaler_privileged.pkl`
- `outputs/loss_curves.png`
- `outputs/threshold_report.txt`

---

## 3. Run Admin CLI

Score individual user sessions with on-the-fly reconstruction error attribution and MDR explainability breakdowns.

### Normal Session:

```bash
python -m anomaly_finder.cli.cli --hour 14 --day 2 --geo-distance 15 --duration 1800 --resources 12 --failed-logins 0 --data-transfer 15 --concurrent-sessions 1 --actions 45
```

### Privileged Anomaly Session:

```bash
python -m anomaly_finder.cli.cli --privileged --hour 3 --day 6 --geo-distance 9000 --duration 120 --resources 500 --failed-logins 20 --data-transfer 15000 --actions 800
```

*For complete CLI parameter documentation and JSON output modes, see [docs/cli.md](cli.md).*

---

## 4. Start REST API

Launch the FastAPI microservice for real-time single-session and batch inference.

```bash
uvicorn anomaly_finder.api.api:app --host 0.0.0.0 --port 8000
```

- **Interactive Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Interactive ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

*For complete endpoint specifications, request schemas, and curl examples, see [docs/api.md](api.md).*

---

## 5. Run Test Suite

Execute the unit and integration test suite across preprocessing, model architectures, inference engines, and API
endpoints.

```bash
pytest tests/

pytest --cov-report=html

pytest --cov-report=xml
```

---

## 6. Code Formatting

Format all Python source files and verify compliance using Ruff:

```bash
# Format all files
ruff format .

# Check formatting without modifying files
ruff format --check .
```

## 7. Linting

```bash
# Lint all files
ruff check . 

# Lint only one error type
ruff check --select F401  .   
```

---

## 8. Application Guides

For concrete production integrations (such as Keycloak IAM combined with API gateway/proxy telemetry), see:

- [**Keycloak & IAM Application Guide**](applications/keycloak-iam.md)
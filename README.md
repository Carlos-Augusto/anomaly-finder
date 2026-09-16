# IAM Behavioral Anomaly Detection System

An unsupervised deep learning anomaly detection system for user behavioral analysis within a JVM-based IAM (Identity & Access Management) ecosystem.

---

## Key Highlights

- **Unsupervised Learning:** Autoencoder trained exclusively on normal behavioral sessions (no labeled attack data needed).
- **Symmetric Architecture:** Input (11) -> 32 -> 16 -> Latent (6) -> 16 -> 32 -> Output (11).
- **Linear Output:** Unbounded linear output ensures extreme outliers produce severe reconstruction errors.
- **Feature Preprocessing:** Cyclic sine/cosine encoding for `Hour` and `Day of Week`; `log(1+x)` compression for `Geolocation Distance`.
- **Model Segregation:** Separate models for Standard (`model_standard.pt`) and Privileged (`model_privileged.pt`) users.
- **Dynamic Thresholding:** Calibrated at 99th percentile of validation reconstruction errors.
- **Explainability & MDR Compliance:** Per-feature reconstruction error attribution ranking root cause signals.
- **ONNX Deployment:** Exportable to ONNX for JVM microservice execution with sub-100ms latency.

---

## Documentation

Comprehensive documentation is organized in the [`docs/`](docs/) directory:

| Document                                                               | Description                                                                                                   |
|------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| [**Quickstart Guide**](docs/quickstart.md)                             | Installation, pipeline execution, CLI usage, REST API launch, and testing instructions.                       |
| [**Architecture & System Design**](docs/architecture.md)               | Complete system architecture, autoencoder design rationale, and decision traceability matrix (ADR-000–010).   |
| [**Architectural Decision Records (ADRs)**](docs/adr/)                 | Formal ADR records (ADR-000 Python Stack, ADR 1–9, and ADR-010 Feature Definitions).                          |
| [**REST API Documentation**](docs/api.md)                              | FastAPI endpoint reference, request/response schemas, explainability payloads, and `curl` examples.           |
| [**Admin CLI Guide**](docs/cli.md)                                     | Command-line interface usage, scoring options, terminal reports, and JSON output formats.                     |
| [**Interactive Notebooks**](notebooks/)                                | Jupyter walkthroughs for EDA (`01_exploration`), training (`02_training`), and dashboarding (`03_dashboard`). |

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
│   ├── adr/
│   │   ├── ADR-000-Python-Stack.md
│   │   ├── ADR-001-009.md    # Architectural Decision Records 1-9
│   │   └── ADR-010-Feature-Definitions.md
│   ├── architecture.md       # High-level architecture guide, topology & decision matrix
│   ├── quickstart.md         # Installation, training, CLI, API & testing guide
│   ├── api.md                # REST API endpoints & usage documentation
│   └── cli.md                # Admin CLI documentation & options
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   ├── test_inference.py
│   └── test_api.py
│
├── main.py                   # Full pipeline orchestrator
├── train_privileged.py       # Dedicated privileged model training
├── export_onnx.py            # ONNX export utility
├── requirements.txt
└── README.md
```
